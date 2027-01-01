// strata — command-line renderer.
//
//   welder render <comp.weld> [-f 1-100] [-w Write1,Write2] [-t threads] [--cache-mb N] [-v]
//   welder node   <comp.weld> <NodeName> -o out.exr [-f frame]
//   welder run    <comp.weld> <NodeName>         (an AI node's job, as its Run button does)
//   welder info   <comp.weld>
//   welder nk     <comp.weld> [-o shot.nk]       (a .nk script)
//   welder python <script.py> [--comp shot.weld] [--python exe] [script args...] [-- more script args]
//   welder mcp    [--headless] [--comp shot.weld] [--http port]   (an MCP server: core/Mcp.h)
//   strata types
//   strata ofx-list [plugin paths...]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gpu/Gpu.h"
#include "../core/Brand.h"
#include "../core/CacheDir.h"
#include "../core/Comp.h"
#include "../core/Platform.h"
#include "../core/Engine.h"
#include "../core/FrameList.h"
#include "../core/Mcp.h"
#include "../core/NetPath.h"
#include "../core/NkExport.h"
#include "../core/SafeWrite.h"
#include "../core/ScriptApi.h"
#include "../io/ImageIO.h"
#include "../nodes/GpuBench.h"
#include "../nodes/MLJob.h"
#include "../ofx/OfxHost.h"

using namespace strata;

namespace {

void usage() {
    std::cerr << "welder " STRATA_VERSION " — open-source node-based compositor (headless)\n\n"
                 "usage:\n"
                 "  welder render <comp.weld> [-f 1-100|1-100x2|1,5,9] [-w Write1,..] [-t threads] [--cache-mb N] [--scale 0.5] [-c] [-v] [--no-gpu]\n"
                 "  welder node   <comp.weld> <NodeName> -o out.(exr|dpx|tif|png|jpg) [-f frame]\n"
                 "  welder run    <comp.weld> <AINode> [-f frame] [--job name] [--no-save] [-v]   (an AI node's job, docs/ML.md)\n"
                 "  welder info   <comp.weld>\n"
                 "  welder nk     <comp.weld> [-o shot.nk]   (export to a .nk script)\n"
                 "  welder bench  <comp.weld> <Node> [EditedNode] [-f frame]\n"
                 "  welder gpu-bench [4096x2160] [-t threads]   (everyday nodes: CPU vs GPU)\n"
                 "  welder python <script.py> [--comp shot.weld] [--python exe] [script args...]\n"
                 "  welder mcp    [--headless] [--comp shot.weld] [--http port]   (MCP server for AI clients, docs/MCP.md)\n"
                 "  welder types\n"
                 "  welder ofx-list [dir ...]   (also searches $OFX_PLUGIN_PATH)\n\n"
                 "render, run and node also take --cache-dir <folder> (over WELDER_CACHE_DIR) and --ml-home <folder> (over WELDER_ML_HOME)\n";
}

bool parseRange(const std::string& s, double& a, double& b) {
    auto dash = s.find('-', 1);
    try {
        if (dash == std::string::npos) {
            a = b = std::stod(s);
        } else {
            a = std::stod(s.substr(0, dash));
            b = std::stod(s.substr(dash + 1));
        }
    } catch (...) {
        return false;
    }
    return b >= a;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> r;
    std::stringstream ss(s);
    std::string it;
    while (std::getline(ss, it, sep))
        if (!it.empty()) r.push_back(it);
    return r;
}

// The folders picked in the editor's Preferences (settings.json), for a run that names none: the cache folder and
// the ML folder. Environment variables and the options win over them.
void usePreferences() {
    try {
        std::ifstream in(std::filesystem::path(brand::configDir()) / "settings.json");
        if (!in) return;
        const json j = json::parse(in, nullptr, false);
        if (!j.is_object()) return;
        if (auto it = j.find("cache_dir"); it != j.end() && it->is_string()) setCacheRoot(it->get<std::string>());
        if (auto it = j.find("ml_home"); it != j.end() && it->is_string()) ml::setPreferredHome(it->get<std::string>());
    } catch (const std::exception&) {  // (no settings: the defaults)
    }
}

struct Args {
    std::vector<std::string> pos;
    std::string frames, writes, out;
    int threads = 0;
    long cacheMb = 0;  // 0: from the machine's RAM (platform::renderCacheMB)
    bool verbose = false;
    bool continueOnError = false;  // render: log a failed frame and go on
    double scale = 1.0;            // render: proxy scale
    std::string slot;              // run: which of the node's jobs ("": the first, and what follows it)
    bool save = true;              // run: put the result in the comp file
};

Args parseArgs(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
            return argv[++i];
        };
        if (s == "-f" || s == "--frames") a.frames = next();
        else if (s == "-w" || s == "--write") a.writes = next();
        else if (s == "-o" || s == "--output") a.out = next();
        else if (s == "-t" || s == "--threads") a.threads = std::stoi(next());
        else if (s == "--cache-mb") a.cacheMb = std::stol(next());
        else if (s == "-v" || s == "--verbose") a.verbose = true;
        else if (s == "-c" || s == "--continue") a.continueOnError = true;
        else if (s == "--scale") a.scale = std::stod(next());
        else if (s == "--no-gpu") gpu::setEnabled(false);
        else if (s == "--job") a.slot = next();
        else if (s == "--no-save") a.save = false;
        else if (s == "--cache-dir") brand::setEnv("CACHE_DIR", absolutePath(next()));
        else if (s == "--ml-home") brand::setEnv("ML_HOME", absolutePath(next()));
        else a.pos.push_back(s);
    }
    return a;
}

EngineOptions engineOpts(const Args& a) {
    EngineOptions o;
    o.threads = a.threads;
    o.finalRender = true;  // Precomps read their network copies
    o.cacheBytes = (size_t)(a.cacheMb > 0 ? std::max(16L, a.cacheMb) : platform::renderCacheMB()) << 20;
    return o;
}

std::unique_ptr<Comp> load(const std::string& path) {
    auto comp = Comp::loadFile(path);
    for (auto& w : comp->warnings) std::cerr << "warning: " << w << "\n";
    return comp;
}

int cmdRender(const Args& a) {
    if (a.pos.empty()) { usage(); return 2; }
    auto comp = load(a.pos[0]);
    std::vector<double> frames;
    if (a.frames.empty()) {
        for (double f = comp->firstFrame; f <= comp->lastFrame; f += 1.0) frames.push_back(f);
    } else {
        std::string err;
        if (!parseFrameList(a.frames, frames, &err)) {
            std::cerr << "bad frame range: " << a.frames << " (" << err << ")\n";
            return 2;
        }
    }
    std::vector<Node*> writes;
    if (!a.writes.empty()) {
        for (auto& n : split(a.writes, ',')) {
            Node* w = comp->find(n);
            if (!w || !w->isExecutable()) { std::cerr << "no enabled Write node named " << n << "\n"; return 2; }
            writes.push_back(w);
        }
    } else {
        for (auto& n : comp->nodes)
            if (n->isExecutable() && n->rendersWithWrites()) writes.push_back(n.get());
    }
    if (writes.empty()) { std::cerr << "nothing to render: no Write nodes\n"; return 2; }

    Engine engine(engineOpts(a));
    if (a.scale > 0 && a.scale < 1) engine.setScale(a.scale);
    auto t0 = std::chrono::steady_clock::now();
    for (Node* w : writes) w->beginExecute(engine, frames.front(), frames.back());
    int failed = 0;
    try {
        for (double f : frames) {
            for (Node* w : writes) {
                auto ts = std::chrono::steady_clock::now();
                try {
                    try {
                        w->execute(engine, f);
                    } catch (const std::bad_alloc&) {
                        // out of memory: drop the caches, keep half the tile cache, and render the frame again
                        const size_t now = engine.cacheStats().budget;
                        engine.cache().clear();
                        engine.clearAssembled();
                        engine.setCacheBudget(std::max(size_t(512) << 20, now / 2));
                        for (auto& n : comp->nodes)
                            if (n->type == "Read") n->paramsChanged();
                        std::printf("frame %g: ran short of memory - freed the caches, rendering it again\n", f);
                        std::fflush(stdout);
                        w->execute(engine, f);
                    }
                } catch (const std::exception& e) {
                    if (!a.continueOnError) throw;
                    ++failed;
                    // one line per failure: the editor's frame server reads these
                    std::printf("error frame %g  %s: %s\n", f, w->name.c_str(), e.what());
                    std::fflush(stdout);
                    continue;
                }
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                std::printf("frame %g  %s  %.1f ms\n", f, w->name.c_str(), ms);
                std::fflush(stdout);
            }
            engine.cache().frameDone();
        }
    } catch (...) {
        for (Node* w : writes) {
            try { w->finishExecute(false); } catch (...) {}
        }
        throw;
    }
    for (Node* w : writes) w->finishExecute(true);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto st = engine.cacheStats();
    std::printf("done: %d frame(s) in %.2fs, %d thread(s)%s\n", (int)frames.size(), secs, engine.threads(),
                failed ? (", " + std::to_string(failed) + " failed").c_str() : "");
    if (a.verbose)
        std::printf("cache: %.1f / %.1f MB, %zu tiles, %llu hits, %llu misses, %llu evictions\n", st.bytes / 1048576.0,
                    st.budget / 1048576.0, st.entries, (unsigned long long)st.hits, (unsigned long long)st.misses,
                    (unsigned long long)st.evictions);
    return failed ? 3 : 0;
}

int cmdNode(const Args& a) {
    if (a.pos.size() < 2 || a.out.empty()) { usage(); return 2; }
    auto comp = load(a.pos[0]);
    Node* n = comp->find(a.pos[1]);
    if (!n) { std::cerr << "no node named " << a.pos[1] << "\n"; return 2; }
    double f = comp->firstFrame, dummy;
    if (!a.frames.empty()) parseRange(a.frames, f, dummy);
    Engine engine(engineOpts(a));
    Format fmt = n->format(engine, f);
    ImagePtr img = engine.renderRegion(n, f, fmt.box());
    writeImage(a.out, *img, fmt, WriteOptions{ExrPixelType::Float});
    std::printf("wrote %s (%dx%d, %zu channels) from %s @ %g\n", a.out.c_str(), fmt.width, fmt.height,
                img->channels.size(), n->name.c_str(), f);
    return 0;
}

// ---------------------------------------------------------------- welder run
// One AI node's job from the command line, for a render farm: write the node's inputs, run the job in a
// worker of its own, and save which result the node shows into the comp file. The result itself is in the
// cache folder, so every machine needs the same one (WELDER_CACHE_DIR or --cache-dir).

void line(const std::string& s) {
    std::printf("%s\n", s.c_str());
    std::fflush(stdout);
}

// The AI nodes above n that show nothing here: their job never ran, or its result isn't in this cache folder.
// The job would run on the wrong picture. Returns what's wrong with the first whose result is missing.
std::string checkUpstream(Node* n) {
    std::string missing;
    std::set<Node*> seen{n};
    std::vector<Node*> todo = n->upstream();
    while (!todo.empty()) {
        Node* u = todo.back();
        todo.pop_back();
        if (!u || !seen.insert(u).second) continue;
        for (Node* i : u->upstream()) todo.push_back(i);
        auto* m = dynamic_cast<mlnodes::MLNode*>(u);
        if (!m || m->disabled()) continue;
        const std::string key = m->result("main");
        if (key.empty()) line("warning: " + u->name + ", above " + n->name + ", has no result yet: run it first if this job needs it");
        else if (!ml::jobResult(key) && m->params.str("bake_path", "").empty() && missing.empty())
            missing = u->name + ", above " + n->name + ", has a result that isn't in this machine's cache folder (" + cacheRoot() +
                      "): every machine needs the same WELDER_CACHE_DIR or --cache-dir";
    }
    return missing;
}

// Only one `welder run` rewrites a comp file at a time (nodes of one comp can finish together on several machines).
class CompFileLock {
public:
    explicit CompFileLock(const std::filesystem::path& comp) : dir_(comp.parent_path() / ("." + comp.filename().string() + ".lock")) {
        std::error_code ec;
        for (int i = 0; !std::filesystem::create_directory(dir_, ec); ++i) {
            if (ec && !std::filesystem::exists(dir_)) throw std::runtime_error("can't write in " + comp.parent_path().string() + ": " + ec.message());
            if (i == 300) std::filesystem::remove(dir_, ec);  // 30 s, for a save that takes a moment: left by a machine that died
            if (i > 330) throw std::runtime_error("can't get at " + comp.string() + ": remove " + dir_.string());
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    ~CompFileLock() {
        std::error_code ec;
        std::filesystem::remove(dir_, ec);
    }

private:
    std::filesystem::path dir_;
};

void attachResult(mlnodes::MLNode* m, const std::string& slot, const std::string& key) {
    mlnodes::setJobSlot(m, slot, "job", key);
    mlnodes::setJobSlot(m, slot, "result", key);
    // where it is, for a machine whose own cache folder is another one (the artist's, after a farm's run)
    const auto jobs = ml::fsPath(ml::jobDir(key)).parent_path();
    if (jobs.filename() == "ml-jobs") mlnodes::setJobSlot(m, slot, "cache", netpath::toUnc(absolutePath(ml::pathString(jobs.parent_path()))));
    m->resultAttached(slot, key);
    m->paramsChanged();
}

// Put the result on the node in the comp file as it is on disk now: whoever saved it since the job started
// keeps their changes, and only this node's changed values are written. Returns the comp as saved.
std::unique_ptr<Comp> saveResult(const std::filesystem::path& file, const std::string& node, const std::string& slot, const std::string& key) {
    CompFileLock lock(file);
    json j;
    {
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error("can't open " + file.string());
        in >> j;
    }
    auto comp = Comp::fromJson(j, file.parent_path());
    comp->scriptPath = file.string();
    auto* m = dynamic_cast<mlnodes::MLNode*>(comp->find(node));
    if (!m) throw std::runtime_error("the comp has no AI node named " + node + " any more, so its result wasn't saved in it (it's in " + ml::jobDir(key) + ")");
    const json before = m->params.data;
    attachResult(m, slot, key);
    for (auto& jn : j["nodes"]) {
        if (jn.value("name", "") != node) continue;
        if (!jn.contains("params") || !jn["params"].is_object()) jn["params"] = json::object();
        for (auto& [k, v] : m->params.data.items())
            if (!before.contains(k) || before[k] != v) jn["params"][k] = v;
    }
    std::string err;
    if (!safeWriteFile(file.string(), j.dump(2) + "\n", &err)) throw std::runtime_error("can't save " + file.string() + ": " + err);
    return comp;
}

// The job's progress until its process ends. Returns its exit code.
int watchJob(Process& p, const std::string& key) {
    std::string last;
    for (;;) {
        const bool running = p.running();  // (looked at first: the last status is read after it ended)
        const ml::JobStatus st = ml::jobStatus(key);
        if (st.state == "running") {
            char pct[16];
            std::snprintf(pct, sizeof pct, "%3d%%", (int)(st.progress * 100));
            if (std::string s = std::string(pct) + "  " + st.message; s != last) line(last = s);
        }
        if (!running) return p.exitCode();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

std::string lastLines(const std::string& file, size_t n) {
    std::ifstream f(ml::fsPath(file), std::ios::binary);
    std::vector<std::string> v;
    for (std::string l; std::getline(f, l);) v.push_back(l);
    std::string out;
    for (size_t i = v.size() > n ? v.size() - n : 0; i < v.size(); ++i) out += "  " + v[i] + "\n";
    return out;
}

int cmdRun(const Args& a) {
    if (a.pos.size() != 2) { usage(); return 2; }
    const std::filesystem::path file = absolutePath(a.pos[0]);
    const std::string name = a.pos[1];
    auto comp = load(file.string());
    auto* m = dynamic_cast<mlnodes::MLNode*>(comp->find(name));
    if (!m) {
        std::string have;
        for (auto& n : comp->nodes)
            if (mlnodes::isML(n.get())) have += (have.empty() ? "" : ", ") + n->name;
        std::cerr << (comp->find(name) ? name + " isn't an AI node with a job to run" : "no node named " + name) << " (AI nodes in this comp: "
                  << (have.empty() ? "none" : have) << ")\n";
        return 2;
    }
    double frame = comp->firstFrame;
    if (!a.frames.empty()) {
        double last = 0;
        if (!parseRange(a.frames, frame, last) || last != frame) {
            std::cerr << "-f takes one frame here, for nodes that work on a single one. A node that works on a clip runs its own "
                         "range knob's frames.\n";
            return 2;
        }
    }
    std::string slot = a.slot.empty() ? m->slots().front() : a.slot;
    if (const auto s = m->slots(); std::find(s.begin(), s.end(), slot) == s.end()) {
        std::string have;
        for (auto& x : s) have += (have.empty() ? "" : ", ") + x + " (" + m->slotLabel(x) + ")";
        std::cerr << name << " has no job " << slot << ": it has " << have << "\n";
        return 2;
    }
    if (a.save) CompFileLock check(file);  // a comp that can't be saved: say so now, not after an hour on the GPU
    line("cache folder: " + cacheRoot());
    const auto t0 = std::chrono::steady_clock::now();
    for (bool follow = false; !slot.empty(); follow = true) {
        m->runFrame = frame;
        const std::string what = name + " (" + m->slotLabel(slot) + ")";
        std::string key;
        bool nothing = false;
        {
            Engine engine(engineOpts(a));
            mlnodes::JobPlan plan;
            {
                const mlnodes::JobSpec s = m->spec(slot, engine);
                nothing = s.upToDate;
                if (follow && !nothing && !s.error.empty()) {  // (as in the editor: a follow-up that can't run is left out)
                    line(what + ": skipped, " + s.error);
                    break;
                }
            }
            if (nothing) {
                line(what + ": every frame is done already");
            } else {
                if (std::string why = checkUpstream(m); !why.empty()) throw std::runtime_error(why);
                plan = mlnodes::planJob(*comp, *m, slot, engine);
                key = plan.key;
                line(what + ": frames " + std::to_string(plan.frames.front()) + "-" + std::to_string(plan.frames.back()) + ", job " + key);
                auto claim = ml::JobClaim::take(key, [&](const std::string& s) { line(s); });
                if (ml::jobResult(key)) {
                    line("the cache folder has this result already: using it");
                } else {
                    struct Scratch {
                        std::string dir;
                        ~Scratch() {
                            std::error_code ec;
                            if (!dir.empty()) std::filesystem::remove_all(ml::fsPath(dir), ec);
                        }
                    } scratch{mlnodes::inputScratch(plan, *m, engine)};
                    if (!scratch.dir.empty()) line("the cache folder is on the network: the input frames go to " + scratch.dir);
                    mlnodes::writeJob(
                        plan, name, engine, [&](const std::function<void(Comp*)>& fn) { fn(comp.get()); },
                        [&](int done, int total, const std::string& w) { line(w + " (" + std::to_string(done + 1) + " of " + std::to_string(total) + ")"); },
                        scratch.dir);
                    // the model needs the memory more than the frames kept for reuse
                    engine.cache().clear();
                    engine.clearAssembled();
                    gpu::releaseMemory();
                    const std::string log = a.verbose ? "-" : ml::pathString(ml::fsPath(ml::jobDir(key)) / "worker.log");
                    std::string err;
                    auto p = ml::startJobProcess(key, log, &err);
                    if (!p) throw std::runtime_error(err);
                    line("started the job");
                    const int code = watchJob(*p, key);
                    const ml::JobStatus st = ml::jobStatus(key);
                    if (code != 0 || st.state != "done" || !ml::jobResult(key)) {
                        const bool said = st.state == "error" || st.state == "cancelled";
                        if (!a.verbose) std::cerr << "the end of " << log << ":\n" << lastLines(log, 25);
                        throw std::runtime_error(what + ": " + (said ? st.message : "the worker stopped (exit code " + std::to_string(code) + ")"));
                    }
                    line("100%  " + (st.message.empty() ? std::string("done") : st.message));
                }
            }
        }
        if (!nothing) {
            if (a.save) {
                comp = saveResult(file, name, slot, key);
                m = dynamic_cast<mlnodes::MLNode*>(comp->find(name));
                line("saved in " + file.string());
            } else {
                attachResult(m, slot, key);
                line("not saved in the comp (--no-save): Run on the node in Welder picks up this result");
            }
            // CorridorKey's key folder is written in the background
            bool waited = false;
            while (mlnodes::corridorKeyFolderStatus(m).saving) {
                if (!waited) line("writing the key folder");
                waited = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
            if (const auto ck = mlnodes::corridorKeyFolderStatus(m); !ck.error.empty()) throw std::runtime_error("the key folder: " + ck.error);
        }
        // the job that belongs after this one (TrackMask: Refine edges), unless one was asked for by name
        const std::string ran = slot;
        slot = a.slot.empty() ? m->followUp(slot) : "";
        if (const auto s = m->slots(); slot.empty() && a.slot.empty() && ran == "main" && std::find(s.begin(), s.end(), "refine") != s.end())
            line(name + " (" + m->slotLabel("refine") + "): skipped, the model its mask output needs isn't on this machine (ML folder " +
                 ml::home() + ")");
    }
    std::printf("done in %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}

// Timing: cold render (empty cache) and warm re-render after touching one node,
// at full resolution and at proxy scales. Shows where interactive time goes.
int cmdBench(const Args& a) {
    if (a.pos.size() < 2) { usage(); return 2; }
    auto comp = load(a.pos[0]);
    Node* n = comp->find(a.pos[1]);
    if (!n) { std::cerr << "no node named " << a.pos[1] << "\n"; return 2; }
    Node* touch = a.pos.size() > 2 ? comp->find(a.pos[2]) : nullptr;
    double f = comp->firstFrame, dummy;
    if (!a.frames.empty()) parseRange(a.frames, f, dummy);
    std::printf("%-8s %10s %10s %10s\n", "scale", "cold ms", "warm ms", "edit ms");
    for (double sc : {1.0, 0.5, 0.25}) {
        Engine e(engineOpts(a));
        e.setScale(sc);
        auto time = [&](auto fn) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        Box box = n->format(e, f).box();
        double cold = time([&] { e.renderRegion(n, f, box); });
        double warm = time([&] { e.renderRegion(n, f, box); });
        double edit = 0;
        if (touch) {
            touch->params.data["__bench"] = 1;  // changes its hash, like a knob edit
            touch->paramsChanged();
            e.clearMemo();
            edit = time([&] { e.renderRegion(n, f, box); });
            touch->params.data.erase("__bench");
            e.clearMemo();
        }
        std::printf("%-8g %10.1f %10.1f %10.1f\n", sc, cold, warm, edit);
    }
    return 0;
}

// gpu-bench: see nodes/GpuBench.h (also in the editor: Viewer > Performance).
int cmdGpuBench(const Args& a) {
    GpuBenchOptions o;
    if (!a.pos.empty() && std::sscanf(a.pos[0].c_str(), "%dx%d", &o.width, &o.height) != 2) { usage(); return 2; }
    o.engine = engineOpts(a);
    std::printf("GPU: %s\n%dx%d, RGBA float, tiles of %d (GPU nodes: %d), %d threads\n", gpu::status().c_str(), o.width, o.height,
                o.engine.tileSize, std::max(o.engine.tileSize, gpu::tileSize()), a.threads > 0 ? a.threads : (int)std::thread::hardware_concurrency());
    std::printf("\n%s\n", GpuBenchResult::tableHead().c_str());
    const bool hadGpu = gpu::available();
    o.onRow = [&](const GpuBenchRow& r) {
        std::printf("%s\n", GpuBenchResult::rowText(r, hadGpu).c_str());
        std::fflush(stdout);
    };
    GpuBenchResult res = runGpuBench(o);
    if (res.hadGpu) {
        std::printf("\nthe router (one line per kind of job):\n");
        for (auto& l : res.router) std::printf("  %s\n", l.c_str());
    }
    return 0;
}

int cmdNk(const Args& a) {
    if (a.pos.empty()) { usage(); return 2; }
    // from the file itself: exporting needs no plugins or media
    std::ifstream in(a.pos[0]);
    if (!in) { std::cerr << "cannot open " << a.pos[0] << "\n"; return 1; }
    nk::ExportResult r = nk::exportCompJson(json::parse(in));
    std::string out = a.out;
    if (out.empty()) {
        out = a.pos[0];
        auto dot = out.rfind('.');
        out = (dot == std::string::npos ? out : out.substr(0, dot)) + ".nk";
    }
    std::ofstream f(out, std::ios::binary);
    if (!f) { std::cerr << "cannot write " << out << "\n"; return 1; }
    f << r.text;
    std::printf("%s -> %s: %d nodes, %d without a .nk equivalent (NoOps)\n", a.pos[0].c_str(), out.c_str(), r.nodes, r.placeholders);
    for (auto& w : r.warnings) std::printf("  %s\n", w.c_str());
    return 0;
}

// `welder python`: run a Python script that drives Welder through the welder module
// (tools/python/welder), with no editor. The comp it works on is the one --comp opens, or one
// the script opens or makes itself.
class CliScriptHost : public ScriptHost {
public:
    std::unique_ptr<Comp> c;
    std::unique_ptr<Engine> e;
    Comp* comp() override { return c.get(); }
    void setComp(std::unique_ptr<Comp> n) override {
        e.reset();  // (its caches belong to the old graph)
        c = std::move(n);
        for (auto& w : c->warnings) std::cerr << "warning: " << w << "\n";
    }
    Engine& engine() override {
        if (!e) {
            EngineOptions o;
            o.finalRender = true;
            o.cacheBytes = (size_t)platform::renderCacheMB() << 20;
            e = std::make_unique<Engine>(o);
        }
        return *e;
    }
    void changed(Node*) override { Engine::graphChanged(); }
};

int cmdPython(int argc, char** argv) {
    std::string script, compPath, python;
    std::vector<std::string> args;
    bool rest = false;  // after "--": everything is the script's
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (!rest && s == "--") {
            rest = true;
        } else if (!rest && (s == "--comp" || s == "--python") && i + 1 < argc) {
            (s == "--comp" ? compPath : python) = argv[++i];
        } else if (script.empty()) {
            script = s;
        } else {
            args.push_back(s);  // the script's own arguments
        }
    }
    if (script.empty()) { usage(); return 2; }
    CliScriptHost host;
    if (!compPath.empty()) host.setComp(load(compPath));
    std::string err;
    int code = scripting::runScript(host, script, args, python, &err);
    if (code < 0 && !err.empty()) {
        std::cerr << "error: " << err << "\n";
        return 1;
    }
    return code;
}

// `welder mcp`: an MCP server on stdin / stdout for AI clients. By default it passes tool calls on
// to the editor (its MCP server, Edit > Preferences); --headless (or --comp) works on a comp of
// its own, --http serves that comp over HTTP instead of stdio.
int cmdMcp(int argc, char** argv) {
    std::string compPath;
    bool headless = false;
    int httpPort = -1;
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--headless") headless = true;
        else if (s == "--comp" && i + 1 < argc) compPath = argv[++i], headless = true;
        else if (s == "--http") httpPort = i + 1 < argc && argv[i + 1][0] != '-' ? std::atoi(argv[++i]) : mcp::kDefaultPort, headless = true;
        else { usage(); return 2; }
    }
    if (!headless) return mcp::runStdio(nullptr);
    CliScriptHost host;
    if (!compPath.empty()) host.setComp(load(compPath));
    else host.newComp(0, 0);  // (an empty comp to start from)
    mcp::DirectRunner runner(host);
    if (httpPort < 0) return mcp::runStdio(&runner);
    mcp::Server server(runner);
    mcp::HttpOptions o;
    o.port = httpPort;
    o.token = mcp::loadToken();
    std::string err;
    auto http = mcp::HttpServer::start(o, [&server](const std::string& b) { return server.handleText(b); }, &err);
    if (!http) {
        std::cerr << "error: " << err << "\n";
        return 1;
    }
    std::cerr << "welder mcp: http://127.0.0.1:" << http->port() << "/mcp\n"
              << "  header: Authorization: Bearer <the token in " << mcp::tokenPath() << ">\n";
    for (;;) std::this_thread::sleep_for(std::chrono::seconds(3600));
}

int cmdInfo(const Args& a) {
    if (a.pos.empty()) { usage(); return 2; }
    auto comp = load(a.pos[0]);
    Engine engine;
    std::printf("format %dx%d  frames %g-%g  fps %g  nodes %zu\n", comp->format.width, comp->format.height,
                comp->firstFrame, comp->lastFrame, comp->fps, comp->nodes.size());
    for (auto& n : comp->nodes) {
        std::string ins;
        for (Node* i : n->inputs) ins += (ins.empty() ? "" : ", ") + (i ? i->name : std::string("-"));
        std::printf("  %-20s %-14s [%s]", n->name.c_str(), n->type.c_str(), ins.c_str());
        try {
            Box b = engine.dod(n.get(), comp->firstFrame);
            std::printf("  bbox %d,%d %d,%d", b.x1, b.y1, b.x2, b.y2);
        } catch (const std::exception& e) {
            std::printf("  (error: %s)", e.what());
        }
        std::printf("\n");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    strata::brand::aliasEnv();
    if (argc >= 2 && std::string(argv[1]) == "mcp") mcp::takeStdout();  // (before plugins can print)
    {
        std::string exe = argv[0];
        if (exe.find_first_of("/\\") == std::string::npos)  // typed as just "welder"
            if (std::string p = Process::findInPath(exe); !p.empty()) exe = p;
        ml::setAppDir(std::filesystem::path(absolutePath(exe)).parent_path().string());
    }
    usePreferences();
    registerBuiltinNodes();
    registerOfxPlugins();
    if (argc < 2) { usage(); return 2; }
    std::string cmd = argv[1];
    try {
        if (cmd == "python") return cmdPython(argc, argv);  // (its arguments are the script's)
        if (cmd == "mcp") return cmdMcp(argc, argv);
        Args a = parseArgs(argc, argv, 2);
        if (cmd == "render") return cmdRender(a);
        if (cmd == "node") return cmdNode(a);
        if (cmd == "run") return cmdRun(a);
        if (cmd == "info") return cmdInfo(a);
        if (cmd == "nk") return cmdNk(a);
        if (cmd == "bench") return cmdBench(a);
        if (cmd == "gpu-bench") return cmdGpuBench(a);
        if (cmd == "types") {
            for (auto& t : NodeRegistry::instance().types()) std::printf("%s\n", t.c_str());
            return 0;
        }
        if (cmd == "ofx-list") {
            for (auto& d : a.pos) addOfxSearchPath(d);
            listOfxPlugins(std::cout);
            return 0;
        }
        if (cmd == "-h" || cmd == "--help" || cmd == "help") { usage(); return 0; }
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
