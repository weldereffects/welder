// The link to the Welder ML worker (ml/ in the source tree, ml/ next to the
// executable): a Python process on the GPU machine that runs the AI nodes'
// jobs (LTX IC-LoRAs, Alpha Gen, Gaussian splat and NeRF training,
// MapAnything). Welder and the worker share a directory (the ML home):
//
//   worker.json            the worker's heartbeat
//   queue/<key>            jobs waiting
//   (jobs: <cache folder>/ml-jobs/<key>/, older ones <ml home>/jobs/<key>/: job.json, in/, out/, status.json, result.json, cancel)
//   models/<id>/.complete  downloaded models (registry: ml/strata_ml/models.json)
//   model_paths.json       where the user keeps models (Preferences > ML models)
//   model_dirs.json        the same and the other folders models are looked for in, for the worker
//   venv/                  the Python environment setup-ml makes
//
// A job's key is a hash of everything it depends on, so running a node again
// with the same inputs and settings reuses the finished result.
//
// Frames go both ways as .npy files: float16 (or float32), H x W x C, top row
// first (Welder's images are bottom row first).
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../core/Params.h"
#include "../core/Process.h"

namespace strata::ml {

// UTF-8 strings <-> paths (Windows paths with non-ASCII characters).
inline std::filesystem::path fsPath(const std::string& s) { return std::filesystem::path((const char8_t*)s.c_str()); }
inline std::string pathString(const std::filesystem::path& p) {
    auto u = p.u8string();
    return std::string(u.begin(), u.end());
}

// ------------------------------------------------------------ locations
std::string home();                        // WELDER_ML_HOME, else the one picked in Preferences, else defaultHome()
void setHome(const std::string& dir);      // override (empty = default)
std::string defaultHome();                 // where it is when nothing says otherwise
bool homeFromEnv();                        // WELDER_ML_HOME is set: it decides, whatever Preferences says
// The folder picked in Preferences > ML models ("" = the default). WELDER_ML_HOME wins over it.
void setPreferredHome(const std::string& dir);
// Move over to another ML home: the worker of the old one is let go, and the old one's settings (models folder,
// Hugging Face token, offline mode, ImageGen folders) come along unless the new one has its own. The Python
// environments aren't copied; models left in the old home stay in use from there. False + reason if the folder can't be used.
bool changeHome(const std::string& dir, std::string* err);
void setAppDir(const std::string& exeDir); // where to look for ml/ next to the executable
std::string packageDir();                  // the directory with strata_ml_worker.py ("" if not found)
std::string pythonPath();                  // the venv's python ("" when setup hasn't run)
// An ML home copied from another machine or folder: point its environments at the Python in
// <ml home>/python (Set up ML puts it there). Runs at most once a minute; returns how many it fixed.
int repairEnvironments();
// The Python a uv venv launcher (Windows Scripts\python.exe, given as its bytes) runs; "" when it isn't one.
std::string uvLauncherTarget(const std::string& exe);
// Offline mode (airgapped machines): the worker uses nothing from the network. <ml home>/offline, or
// STRATA_ML_OFFLINE=1 (WELDER_ML_OFFLINE). The worker reads it when it starts.
bool offline();
void setOffline(bool on);

// ------------------------------------------------------------ registry and models
const json& registry();                    // models.json (empty object if missing)
bool modelReady(const std::string& id);
// Where the user keeps models (Preferences > ML models; <ml home>/model_paths.json).
struct ModelPaths {
    std::string dir;                            // the models folder: downloads go to <dir>/<id> ("" = <ml home>/models)
    std::vector<std::string> search;            // more folders to look in
    std::map<std::string, std::string> models;  // one model's own folder, by id: looked in first, and downloaded to
    bool operator==(const ModelPaths& o) const { return dir == o.dir && search == o.search && models == o.models; }
};
ModelPaths modelPaths();
bool setModelPaths(const ModelPaths& p);  // saved at once, for this Welder and the worker; false = couldn't be written
std::string modelsDir();                  // ModelPaths::dir, or <ml home>/models
std::string modelTarget(const std::string& id);  // the folder Download puts this model in
// Models already somewhere below `root`, however they're laid out: folders named after the model or its
// Hugging Face repository, and weight files by name (a models folder shared with other programs). id -> the
// folder to give ModelPaths::models. Models already where Welder looks for them (<root>/<id>) are left out
// when root is one of modelDirs(). A walk of the folder: call it from a thread. `only`: just this model.
std::map<std::string, std::string> findModelsIn(const std::string& root, const std::string& only = "");
// The installed models that sit in <ml home>/models or the Welder folder's models/ while the models folder
// is somewhere else, and moving them there (a rename on the same drive, else copy, check, delete).
std::vector<std::string> modelsToMove();
struct MoveState {
    bool running = false;
    std::string model;               // the one being moved
    uint64_t bytes = 0, total = 0;   // over all of them
    int moved = 0;
    std::string error;               // why the last move stopped, or what it left behind
};
void startMoveModels();
void cancelMoveModels();
MoveState moveState();
// Where models are found: a model's own folder (ModelPaths::models), the models folder, <ml home>/models,
// the Welder folder's models/ (installed by hand: installDir), ModelPaths::search, STRATA_ML_MODELS. A model is ready
// when its folder has every file models.json lists (found by name, at any depth
// below), or a config.json for whole-repository models, or a finished download.
std::string installDir();
std::vector<std::string> modelDirs();
std::string modelLocation(const std::string& id);  // the ready model's folder ("" = not installed)
// <ml home>/model_dirs.json, for the worker. keepJobs: leave the jobs folder an open Welder's worker was told.
void writeModelDirs(bool keepJobs = false);
// Where "install by hand" puts a model: its own folder, the models folder when one is set, else <installDir>/<id>.
std::string handInstallTarget(const std::string& id);
// Makes that folder with a PUT_FILES_HERE.txt naming the files; returns it.
std::string prepareInstallFolder(const std::string& id);
// A model file in this model's folder that isn't one it needs (another version, another format): said
// next to "missing", or a model dropped in just seems not to work (#243). "" = none.
std::string strayModelFile(const std::string& id);
// A model that is code and weights together, partly put in its folder: what is still missing ("" otherwise).
std::string missingParts(const std::string& id);
// A folder, a file or a web page, in the system's own app. False when there's nothing to open it with.
bool openFolder(const std::string& dir);
std::string splatPythonPath();                      // venv-splat's python ("" when not set up)
std::string modelLabel(const std::string& id);
double modelSizeGB(const std::string& id);
std::vector<std::string> icLoraPresets();  // names in the registry's ic_loras, file order
json icLora(const std::string& preset);
std::string hfToken();
void setHfToken(const std::string& t);

// ------------------------------------------------------------ worker
struct WorkerInfo {
    bool online = false;
    double age = 1e9;    // seconds since the last heartbeat
    std::string job;     // running job key
    json packages;       // what the worker found installed
    std::vector<std::string> tasks;
    long long pid = 0;
    bool startedByWelder = false;  // launched by Welder (not by hand): Welder stops it when the last Welder quits
    double loopAge = -1;  // seconds since its main loop last went round (-1: an older worker that doesn't say)
    std::string code;     // the ml folder it runs from ("": a worker from before Welder 0.3.2, which doesn't say)
};
WorkerInfo workerInfo();
// Start the worker in the background (no console window). False + reason if it can't.
bool launchWorker(std::string* err);
// Why the worker this Welder last started stopped before its first heartbeat: the exit code and the last
// lines it printed (worker.log gets Python's own output too). "" while it's starting or once it runs.
std::string workerStartProblem();
// Stop the worker after its current job; with cancelRunning, cancel that job too (the Stop button, quitting).
void stopWorker(bool cancelRunning = false);
// Call now and then (the UI does, a few times a second): ends a worker that ignored a cancel for 15 seconds,
// with the job marked cancelled. Only one Welder started; one run by hand is left alone.
void poll();
void setCancelGrace(double seconds);  // (tests)
// Make sure a worker that can run job `key` is (or will soon be) running: launches one when none is
// online, and stops an idle one that doesn't know the job's task (a worker left running from an older
// Welder, whose ml folder has since been replaced) so the next call launches the new code. Launches are
// at most one a minute. False + reason when a launch fails.
bool ensureWorkerFor(const std::string& key, std::string* err);
// When Welder quits: if this Welder used the worker, Welder started it (not a worker run by hand) and no
// other running Welder is using it, ask it to stop (after the job it's on), so it doesn't keep the
// models' memory once Welder has closed.
void releaseWorker(bool wait = true);  // wait: give it a few seconds, then end its process
// The ML environment was set up from an older requirements.txt than this Welder's (or before setup
// recorded it): "Update ML" (runSetup) installs what's new. Cached for a few seconds.
bool setupOutdated();
// Open a console window running setup-ml (Windows) / run setup-ml.sh in the background (log: <home>/setup.log).
bool runSetup(std::string* err);
// How that background setup is going (Linux, macOS; Windows shows it in its own window).
struct SetupState {
    bool running = false, failed = false;
    std::string last;  // the last line it printed
    std::string log;
};
SetupState setupState();

// ------------------------------------------------------------ jobs
struct JobStatus {
    std::string state;  // "" (no such job), "queued", "running", "done", "error", "cancelled"
    double progress = 0;
    std::string message;
    double time = 0;    // when the worker wrote it (seconds since the epoch; 0 if unknown)
    json detail;        // task-specific live facts (ImageGen: step, steps, batch_index, batch_size, takes_done, preview_seq)
};
std::string jobsDir();  // <cache folder>/ml-jobs
std::string jobDir(const std::string& key);
// Another cache folder that results may be in: one that `welder run --cache-dir` wrote to on a render farm, as
// the comp remembers it (params "ml": {slot: {"cache"}}). A finished result not in this machine's own cache
// folder is looked for there; jobs are never written there.
void addResultFolder(const std::string& cacheRoot);
JobStatus jobStatus(const std::string& key);
// The finished job's result.json (cached; null if not done).
std::shared_ptr<const json> jobResult(const std::string& key);
void queueJob(const std::string& key);
void cancelJob(const std::string& key);
// A job that only needs a JSON (downloads): writes job.json and queues it. Returns the key.
std::string submitSimple(const std::string& task, const json& params, const std::string& key);
// Removes a job directory (and its queue entry).
void removeJob(const std::string& key);
std::string logTail(const std::string& key, int lines);

// ---- one job in a worker of its own (`welder run`, on a render farm): no queue, no waiting worker
// Start a worker for just this job; it ends with it, and stops by itself if this process goes away (a farm
// killing the job). Exit code 0: done, 2: cancelled, else the reason is in the status or the end of `log`.
std::unique_ptr<Process> startJobProcess(const std::string& key, const std::string& log, std::string* err);
// Is a machine working on this job right now? A worker renews <job>/beat every 5 seconds, and `welder run` its
// claim: true as soon as one changes, false after 25 seconds without (it takes that long to say no).
bool jobBeating(const std::string& key);
// Only one `welder run` works on a job at a time, over every machine that shares the cache folder.
class JobClaim {
public:
    // Waits while another machine is on the job (`say` gets a line about it, once per state); a claim left by a
    // machine that died is taken over. The job may be done by the time this returns. Throws if the jobs folder can't be written.
    static std::unique_ptr<JobClaim> take(const std::string& key, const std::function<void(const std::string&)>& say);
    ~JobClaim();
    JobClaim(const JobClaim&) = delete;
    JobClaim& operator=(const JobClaim&) = delete;

private:
    JobClaim() = default;
    struct Impl;
    std::unique_ptr<Impl> d_;
};

// ------------------------------------------------------------ frames
struct NpyImage {
    int w = 0, h = 0, c = 0;
    std::vector<float> data;  // top row first, interleaved
    float at(int x, int y, int ch) const { return data[((size_t)y * w + x) * c + ch]; }
};
// Writes H x W x C floats (top row first) as float16 (half = true) or float32.
bool writeNpy(const std::string& path, const float* data, int w, int h, int c, bool half);
bool readNpy(const std::string& path, NpyImage& out, std::string* err = nullptr);
// A 2-D float32 array (rows x cols).
bool writeNpy2D(const std::string& path, const float* data, int rows, int cols);
// Write a whole file (via a temporary + rename).
bool writeFile(const std::string& path, const std::string& data);
// A finished job's output frame (out/<name>.<frame>.npy), from a small shared LRU cache.
std::shared_ptr<const NpyImage> outputFrame(const std::string& key, const std::string& output, int frame);
// A file a running job rewrites (out/preview.npy): re-read only when it changed on disk; null if there's none.
std::shared_ptr<const NpyImage> liveFrame(const std::string& key, const std::string& rel);
// A JSON file in the job's folder (out/takes.json while it runs); null if missing or unreadable.
json jobFile(const std::string& key, const std::string& rel);

// ------------------------------------------------------------ ImageGen models
// The checkpoints and LoRAs the ImageGen node offers, found in folders the user picks
// (<ml home>/imagegen_dirs.json; by default checkpoints, diffusion_models, unet and loras in the models
// folder, when one is set in Preferences, then the Welder folder's models/checkpoints and models/loras, plus WELDER_CHECKPOINTS / WELDER_LORAS, path lists). A ComfyUI models/
// folder works too: point the lists at its checkpoints (or diffusion_models) and loras.
struct ModelFile {
    std::string name;    // what the menus show and the node stores: the path below its folder, '/'-separated
    std::string path;    // absolute
    bool folder = false; // a Diffusers model folder (model_index.json); else a single .safetensors file
    std::string family;  // a folder's pipeline class ("Flux2Pipeline", "Flux2KleinPipeline", "Flux3...", ...); "" for files
    uint64_t size = 0;   // files only
    int64_t mtime = 0;   // seconds
    // files: what the .safetensors holds, from its header: "transformer" (a diffusion model),
    // "text_encoder", "vae", or "" (couldn't tell: offered as a checkpoint)
    std::string kind;
    std::string stamp() const { return std::to_string(size) + ":" + std::to_string(mtime); }
};
// What a .safetensors file holds, from the tensor names in its header (see ModelFile::kind).
std::string safetensorsKind(const std::string& path);
struct ImageGenDirs {
    std::vector<std::string> checkpoints, loras;
};
ImageGenDirs imageGenDirs();                  // the configured folders (defaults when nothing is configured)
ImageGenDirs imageGenDirsSet();               // only what the user picked (empty lists: on the defaults)
void setImageGenDirs(const ImageGenDirs& d);  // empty lists = back to the defaults
// What's in the folders: checkpoints (Diffusers folders, then single files), LoRAs (.safetensors).
// Cached for a few seconds; `rescan` forces a fresh look.
// Checkpoints are the Diffusers folders and the files that aren't a text encoder or a VAE.
std::vector<ModelFile> checkpoints(bool rescan = false);
// The separate text encoders and VAEs a transformer-only file can run with (ComfyUI's split files):
// such files in the checkpoints folders, and everything in the text_encoders/, clip/ and vae/ folders
// beside or inside each checkpoints folder (ComfyUI's models/ layout).
std::vector<ModelFile> imageGenComponents(bool rescan = false);
std::optional<ModelFile> findComponent(const std::string& nameOrPath);
std::vector<ModelFile> loras(bool rescan = false);
// A stored name (or an absolute path) -> the file; nullopt when it isn't there any more.
std::optional<ModelFile> findCheckpoint(const std::string& nameOrPath);
std::optional<ModelFile> findLora(const std::string& nameOrPath);

}  // namespace strata::ml
