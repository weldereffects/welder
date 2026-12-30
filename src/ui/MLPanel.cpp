// Properties panel section for ML nodes: the worker, the models the node
// needs (with Download buttons), and Run / Cancel with the job's progress.
// Also Preferences > ML models: where models are kept, and every model at once.
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <future>
#include <map>

#include "App.h"
#include "Panels.h"
#include "PanelKit.h"
#include "imgui.h"
#include "ml/ML.h"
#include "nodes/MLNodes.h"
#include "nodes/ai_tracker/OnnxBackend.h"
#include "nodes/ai_tracker/models/TapNextTracker.h"

namespace strata::ui {

namespace {

double nowS() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// File reads are cheap but not free: refresh a few times a second.
const ml::WorkerInfo& worker() {
    static ml::WorkerInfo w;
    static double t = -1;
    if (nowS() - t > 0.5) {
        w = ml::workerInfo();
        t = nowS();
    }
    return w;
}

// When this Welder started: a job error written before then is from an earlier session (maybe an older
// Welder), and is shown as such rather than as what just happened.
const double kSessionStart = (double)std::time(nullptr);

ml::JobStatus jobStatusCached(const std::string& key) {
    static std::map<std::string, std::pair<double, ml::JobStatus>> c;
    auto it = c.find(key);
    if (it != c.end() && nowS() - it->second.first < 0.3) return it->second.second;
    ml::JobStatus s = ml::jobStatus(key);
    c[key] = {nowS(), s};
    return s;
}

// The ready model's folder ("" = not installed); a folder scan, so twice a second at most.
std::string modelLocationCached(const std::string& id) {
    static std::map<std::string, std::pair<double, std::string>> c;
    auto it = c.find(id);
    if (it != c.end() && nowS() - it->second.first < 1.5) return it->second.second;
    std::string r = ml::modelLocation(id);
    c[id] = {nowS(), r};
    return r;
}

const ImVec4 kGood(0.45f, 0.9f, 0.5f, 1), kBad(1, 0.5f, 0.4f, 1), kWarn(1, 0.8f, 0.35f, 1);

void label(const char* t) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s", t);
    ImGui::SameLine(kit::labelWidth());
}

void ensureWorker(App& app) {
    if (worker().online) return;
    std::string err;
    if (!ml::launchWorker(&err)) app.message("ML worker: " + err);
}

#ifdef _WIN32
#define SETUP_WHERE "in its own window"
#else
#define SETUP_WHERE "in the background"
#endif

// Run setup again (it keeps what's installed and adds what this Welder's requirements.txt has that's new).
void updateButton(App& app, const char* id) {
    ImGui::SameLine();
    if (ImGui::SmallButton(id)) {
        std::string err;
        if (worker().online) ml::stopWorker();  // its python.exe and DLLs must be free to update
        if (ml::runSetup(&err)) app.message("ML update started " SETUP_WHERE " (finished steps are kept)");
        else app.message("ML setup: " + err);
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Runs ML setup again " SETUP_WHERE ": it keeps PyTorch and the models and installs\n"
                          "the Python packages this Welder needs. Press Generate / Run again once it's done.");
}

// Setup running in the background (Linux, macOS), or how it ended: it has no window of its own there,
// and nothing said it was running, or that it had stopped.
void setupRow() {
    static ml::SetupState st;
    static double t = -1;
    if (nowS() - t > 1.0) {
        st = ml::setupState();
        t = nowS();
    }
    if (!st.running && !st.failed) return;
    label("ML setup");
    ImGui::TextColored(st.running ? kWarn : kBad, st.running ? "running, this can take a while" : "stopped before it was done");
    ImGui::SameLine();
    if (ImGui::SmallButton("log##setup")) ml::openFolder(st.log);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", st.log.c_str());
    if (!st.last.empty()) {
        label("");
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("%s", st.last.c_str());
        ImGui::PopTextWrapPos();
    }
}

void workerSection(App& app, const std::string& needPkg) {
    const auto& w = worker();
    setupRow();
    if (!ml::pythonPath().empty() && (ml::setupOutdated() ||
                                      (w.online && !needPkg.empty() && needPkg != "gsplat" && w.packages.is_object() &&
                                       !w.packages.value(needPkg, false)))) {
        label("ML packages");
        ImGui::TextColored(kBad, "older than this Welder needs");
        updateButton(app, "Update ML");
    }
    label("worker");
    if (w.online) {
        std::string gpu = w.packages.is_object() ? w.packages.value("gpu", std::string()) : "";
        double vram = w.packages.is_object() ? w.packages.value("vram_gb", 0.0) : 0.0;
        bool cuda = w.packages.is_object() && w.packages.value("cuda", false);
        double cap = w.packages.is_object() ? w.packages.value("vram_limit_gb", 0.0) : 0.0;
        // the GPU backend: cuda, rocm, xpu, directml, mps or cpu (a worker from before backends: cuda or nothing)
        std::string backend = w.packages.is_object() ? w.packages.value("backend", std::string(cuda ? "cuda" : "cpu"))
                                                     : std::string("cpu");
        // AMD on Windows: the AI masking nodes run in the DirectML environment
        const json dml = w.packages.is_object() ? w.packages.value("directml_env", json()) : json();
        std::string dmlGpu = dml.is_object() && dml.contains("gpu") && dml["gpu"].is_string() ? dml["gpu"].get<std::string>() : "";
        const char* via = backend == "rocm" ? " via ROCm" : backend == "xpu" ? " via Intel XPU"
                        : backend == "directml" ? " via DirectML" : backend == "mps" ? " via Metal" : "";
        if (backend != "cpu" && vram > 0 && cap > 0)
            ImGui::TextColored(kGood, "running on %s%s (%.0f GB, limited to %.0f GB)", gpu.c_str(), via, vram, cap);
        else if (backend != "cpu" && vram > 0) ImGui::TextColored(kGood, "running on %s%s (%.0f GB)", gpu.c_str(), via, vram);
        else if (backend != "cpu") ImGui::TextColored(kGood, "running on %s%s", gpu.c_str(), via);
        else if (!dmlGpu.empty())
            ImGui::TextColored(kGood, "AI masking on %s via DirectML; other ML nodes on the CPU", dmlGpu.c_str());
        else ImGui::TextColored(kWarn, "running (no GPU PyTorch can use: CPU only, slow)");
        if (backend == "cpu" && dml.is_object() && dml.contains("error") && ImGui::IsItemHovered())
            ImGui::SetTooltip("The DirectML environment doesn't load:\n%s", dml.value("error", std::string()).c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("stop")) ml::stopWorker(true);  // (its job too, so the GPU is free)
        if (!needPkg.empty() && needPkg != "gsplat" && w.packages.is_object() && !w.packages.value(needPkg, false)) {
            label("");
            const json ckt = w.packages.value("corridorkey_torch", json());
            if (needPkg == "corridorkey_env" && ckt.is_object() && ckt.contains("error")) {
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(kBad, "CorridorKey's environment: %s. Click Update ML to reinstall it.",
                                   ckt.value("error", std::string()).c_str());
                ImGui::PopTextWrapPos();
            } else if (needPkg == "corridorkey_env")
                ImGui::TextColored(kBad, "CorridorKey's Python environment isn't set up: click Update ML");
            else if (needPkg == "geogen_env") {
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(kBad, "GeoGen's Python environment isn't set up: click Update ML (NVIDIA GPUs only)");
                ImGui::PopTextWrapPos();
            }
            else
                ImGui::TextColored(kBad, "the worker's Python has no '%s': click Update ML", needPkg.c_str());
        }
    } else if (ml::pythonPath().empty()) {
        ImGui::TextColored(kWarn, "not set up");
        ImGui::SameLine();
        if (ImGui::SmallButton("Set up ML")) {
            std::string err;
            if (w.online) ml::stopWorker();  // its python.exe and DLLs must be free to update
                if (ml::runSetup(&err)) app.message("ML setup started " SETUP_WHERE " (downloads PyTorch and friends, ~10 GB)");
            else app.message("ML setup: " + err);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Creates a Python environment in %s with PyTorch, LTX, gsplat and MapAnything.\n"
                              "It finds the GPU: NVIDIA (CUDA) runs everything; AMD Radeon (DirectML) and Intel Arc (XPU)\n"
                              "run the AI masking nodes (TrackMask, CorridorKey) on the GPU too. About 10-20 GB of disk\n"
                              "(models are separate).",
                              ml::home().c_str());
    } else {
        ImGui::TextColored(kWarn, "not running");
        ImGui::SameLine();
        if (ImGui::SmallButton("start")) ensureWorker(app);
        // the last start failed: say why (exit code and what Python printed) instead of nothing (#81)
        static double checked = -1e9;
        static std::string why;
        if (ImGui::GetTime() - checked > 0.5) {
            checked = ImGui::GetTime();
            why = ml::workerStartProblem();
        }
        if (!why.empty()) {
            label("");
            ImGui::PushTextWrapPos(0);
            ImGui::TextColored(kBad, "%s", why.c_str());
            ImGui::PopTextWrapPos();
            if (ImGui::SmallButton("copy##workerwhy")) ImGui::SetClipboardText(why.c_str());
        }
    }
    // GaussianSplat trains with gsplat's CUDA kernels from the second environment
    if (needPkg == "gsplat") {
        label("splat env");
        // the worker loads the environment once at start and reports how it went
        const json se = w.online && w.packages.is_object() ? w.packages.value("splat_env", json()) : json();
        auto rerun = [&](const char* id) {
            ImGui::SameLine();
            if (ImGui::SmallButton(id)) {
                std::string err;
                if (w.online) ml::stopWorker();  // its python.exe and DLLs must be free to update
                if (ml::runSetup(&err)) app.message("ML setup started " SETUP_WHERE " (finished steps are kept)");
                else app.message("ML setup: " + err);
            }
        };
        if (!ml::splatPythonPath().empty() && se.is_object() && se.contains("error")) {
            ImGui::TextColored(kBad, "installed but doesn't load");
            rerun("Set up ML##splatfix");
            ImGui::PushTextWrapPos(0);
            ImGui::TextColored(kBad, "%s", se.value("error", std::string()).c_str());
            ImGui::PopTextWrapPos();
            ImGui::TextDisabled("Running Set up ML again updates it (PyTorch 2.4.1); stop and restart the worker after.");
        } else if (!ml::splatPythonPath().empty() && se.is_object() && se.contains("torch")) {
            if (se.contains("gsplat") && se.contains("gsplat_run_error")) {
                ImGui::TextColored(kWarn, "PyTorch %s, gsplat %s loads but its CUDA kernels fail: slow fallback",
                                   se.value("torch", std::string()).c_str(), se.value("gsplat", std::string()).c_str());
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(kBad, "%s", se.value("gsplat_run_error", std::string()).c_str());
                ImGui::PopTextWrapPos();
                rerun("Set up ML##splatk");
            } else if (se.contains("gsplat"))
                ImGui::TextColored(kGood, "working: PyTorch %s, gsplat %s%s", se.value("torch", std::string()).c_str(),
                                   se.value("gsplat", std::string()).c_str(), se.value("cuda", false) ? "" : " (no CUDA)");
            else {
                ImGui::TextColored(kWarn, "PyTorch %s, but gsplat doesn't load: slow fallback", se.value("torch", std::string()).c_str());
                rerun("Set up ML##splatg");
            }
        } else if (!ml::splatPythonPath().empty())
            ImGui::TextColored(kGood, w.online ? "installed (checking it loads...)" : "installed");
        else if (!ml::pythonPath().empty()) {
            ImGui::TextColored(kWarn, "missing: training uses the slow fallback");
            ImGui::SameLine();
            if (ImGui::SmallButton("Set up ML##splat")) {
                std::string err;
                if (w.online) ml::stopWorker();  // its python.exe and DLLs must be free to update
                if (ml::runSetup(&err)) app.message("ML setup started " SETUP_WHERE ": it adds the splat environment");
                else app.message("ML setup: " + err);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Runs setup again; finished steps are kept. It adds %s\\venv-splat\n"
                                  "(Python 3.10, PyTorch 2.4 CUDA 12.4, gsplat 1.5.3).",
                                  ml::home().c_str());
        }
    }
    // Hugging Face token for gated models
    static char tok[256] = {0};
    static std::string loadedFrom;  // the ML folder it was read from (Preferences can change that)
    if (const std::string h = ml::home(); loadedFrom != h) {
        std::snprintf(tok, sizeof tok, "%s", ml::hfToken().c_str());
        loadedFrom = h;
    }
    label("HF token");
    ImGui::SetNextItemWidth(std::min(220.0f, ImGui::GetContentRegionAvail().x - 50));
    ImGui::InputText("##hftok", tok, sizeof(tok), ImGuiInputTextFlags_Password);
    if (ImGui::IsItemDeactivatedAfterEdit()) {
        ml::setHfToken(tok);
        app.message("Hugging Face token saved");
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("A Read token from huggingface.co/settings/tokens, for gated models (LTX).\n"
                          "Accept each model's licence on its Hugging Face page first.");
    // offline mode: airgapped machines (models installed by hand, the ML home copied from a connected machine)
    label("offline");
    bool off = ml::offline();
    if (ImGui::Checkbox("##mloffline", &off)) {
        ml::setOffline(off);
        if (worker().online) ml::stopWorker();  // the worker reads it when it starts: the next job starts a new one
        app.message(off ? "ML offline mode on: nothing is downloaded (install models by hand)"
                        : "ML offline mode off: models can be downloaded again");
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("For machines without internet access: the ML worker never goes to the network\n"
                          "(Hugging Face, GitHub), and Download is turned off. Install models by hand, and\n"
                          "copy the ML home (%s) from a machine where Set up ML has run.",
                          ml::home().c_str());
}

// What Preferences > ML models has already worked out about a model, off the UI thread.
struct ModelStatus {
    std::string where, stray, target;
};

// One model: ready / its download / Download and install by hand. `known`: the row is in Preferences' table,
// which shows the name itself and looked the model up already.
void modelRow(App& app, const std::string& id, const ModelStatus* known = nullptr) {
    ImGui::PushID(id.c_str());
    const json& reg = ml::registry();
    json info = reg.contains("models") && reg["models"].contains(id) ? reg["models"][id] : json::object();
    std::string lbl = info.value("label", id);
    double gb = info.value("size_gb", 0.0);
    std::string key = "download-" + id;
    auto name = [&] {
        if (known) return;
        ImGui::SameLine();
        ImGui::TextUnformatted(lbl.c_str());
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s\n%s\n%s", info.value("repo", std::string()).c_str(),
                              info.value("license", std::string()).c_str(), info.value("license_url", std::string()).c_str());
    };
    std::string where = known ? known->where : modelLocationCached(id);
    if (!where.empty()) {
        ImGui::TextColored(kGood, "ready    ");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("in %s", where.c_str());
        if (ImGui::IsItemClicked()) ml::openFolder(where);
        name();
    } else {
        ml::JobStatus st = jobStatusCached(key);
        if (st.state == "running" || st.state == "queued") {
            ImGui::ProgressBar((float)st.progress, ImVec2(160 * theme().uiScale, 0),
                               st.state == "queued" ? "queued" : st.message.c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("cancel")) ml::cancelJob(key);
            name();
        } else {
            // "manual": weights whose licence we haven't confirmed for redistribution: installed by hand only
            if (info.value("manual", false)) {
                ImGui::TextColored(kWarn, "by hand  ");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Not installed. Welder doesn't download this one itself, because the terms its weights may be\n"
                                      "used under aren't clear: %s.\n"
                                      "It's optional. Its page has the files: read the terms there, then use install by hand.",
                                      info.value("license", std::string()).c_str());
                ImGui::SameLine();
                if (ImGui::SmallButton("page")) ml::openFolder(info.value("license_url", std::string()));
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Opens %s", info.value("license_url", std::string()).c_str());
                ImGui::SameLine();
            } else {
                char b[64];
                std::snprintf(b, sizeof(b), "Download (%.1f GB)", gb);
                const bool off = ml::offline();
                ImGui::BeginDisabled(off);
                if (ImGui::SmallButton(b)) {
                    ml::submitSimple("download", {{"model", id}}, key);
                    ensureWorker(app);
                }
                ImGui::EndDisabled();
                if (off && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("Offline mode is on: install this model by hand.");
                if (info.value("gated", false) && ImGui::IsItemHovered())
                    ImGui::SetTooltip("Gated: accept the licence at %s and set your HF token first.",
                                      info.value("license_url", std::string()).c_str());
                ImGui::SameLine();
            }
            if (ImGui::SmallButton("install by hand")) {
                std::string d = ml::prepareInstallFolder(id);
                if (d.empty()) app.message("couldn't make the folder " + ml::handInstallTarget(id));
                else {
                    const bool opened = ml::openFolder(d);
                    app.message((opened ? "put " : "no file manager found to open it: put ") + lbl + " in " + d +
                                " (PUT_FILES_HERE.txt lists the files)");
                }
            }
            if (ImGui::IsItemHovered()) {
                std::string files;
                for (auto& f : info.value("files", json::array())) files += "\n  " + f.get<std::string>();
                if (info.value("snapshot", false)) files = "\n  the whole repository (keep its folders)";
                if (info.contains("parts")) {
                    for (auto& [pat, what] : info["parts"].items()) files += "\n  " + what.get<std::string>();
                    ImGui::SetTooltip("Opens %s - put there:%s", ml::handInstallTarget(id).c_str(), files.c_str());
                } else
                ImGui::SetTooltip("Opens %s - put the model's files there:%s\nfrom huggingface.co/%s",
                                  ml::handInstallTarget(id).c_str(), files.c_str(), info.value("repo", std::string()).c_str());
            }
            name();
            // a model file put there that isn't the one (another size, another format)
            static std::map<std::string, std::pair<double, std::string>> strays;
            auto& stray = strays[id];
            if (known) stray = {nowS(), known->stray};
            else if (stray.first == 0 || nowS() - stray.first > 1.5) stray = {nowS(), info.contains("parts") ? ml::missingParts(id) : ml::strayModelFile(id)};
            if (info.contains("parts")) {
                if (!stray.second.empty()) {
                    ImGui::PushTextWrapPos(0);
                    ImGui::TextColored(kWarn, "Its folder still needs %s", stray.second.c_str());
                    ImGui::PopTextWrapPos();
                }
            } else if (!stray.second.empty()) {
                std::string files;
                for (auto& f : info.value("files", json::array())) files += (files.empty() ? "" : ", ") + f.get<std::string>();
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(kWarn, "Its folder has %s, but this model needs %s", stray.second.c_str(), files.c_str());
                ImGui::PopTextWrapPos();
            }
            if (st.state == "error") {
                ImGui::PushTextWrapPos(0);
                if (st.time > 0 && st.time < kSessionStart - 5) {
                    // from before this Welder started (maybe an older Welder's worker): say so, dimmed
                    char when[64] = "";
                    std::time_t t = (std::time_t)st.time;
                    if (std::tm* tm = std::localtime(&t)) std::strftime(when, sizeof(when), "%b %d %H:%M", tm);
                    ImGui::TextDisabled("Last try (%s) failed: %s", when, st.message.c_str());
                } else {
                    ImGui::TextColored(kBad, "%s", st.message.c_str());
                }
                ImGui::PopTextWrapPos();
                // a gated model: the two pages the message talks about, one click each
                if (info.value("gated", false) && st.message.find("gated") != std::string::npos) {
                    if (ImGui::SmallButton("Open licence page"))
                        ml::openFolder(info.value("license_url", "https://huggingface.co/" + info.value("repo", std::string())));
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Log in to Hugging Face there and accept the licence for this model.");
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Get a token")) ml::openFolder("https://huggingface.co/settings/tokens");
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Make a token with Read access and paste it into HF token above\n"
                                          "(in the ML worker section). The same token works for every model.");
                }
            }
        }
    }
    ImGui::PopID();
}

// ONNX Runtime's row (the AITracker loads its models through it, in Welder itself): ready, or Download
// (it also comes with each AITracker model's Download).
void onnxRuntimeRow(App& app) {
    ImGui::PushID("onnxruntime");
    static std::string lib;
    static double t = -1;
    if (nowS() - t > 1.5) {  // a folder scan: a few times a second at most
        lib = onnx::findRuntimeLibrary();
        t = nowS();
    }
    const std::string key = "download-onnxruntime";
    auto name = [] {
        ImGui::SameLine();
        ImGui::TextUnformatted("ONNX Runtime 1.32 (runs these models; CUDA build on NVIDIA)");
    };
    if (!lib.empty()) {
        ImGui::TextColored(kGood, "ready    ");
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", lib.c_str());
        name();
    } else {
        ml::JobStatus st = jobStatusCached(key);
        if (st.state == "running" || st.state == "queued") {
            ImGui::ProgressBar((float)st.progress, ImVec2(160 * theme().uiScale, 0),
                               st.state == "queued" ? "queued" : st.message.c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("cancel")) ml::cancelJob(key);
            name();
        } else {
            const bool off = ml::offline();
            ImGui::BeginDisabled(off);
            if (ImGui::SmallButton("Download (0.3 GB)")) {
                ml::submitSimple("onnxruntime", json::object(), key);
                ensureWorker(app);
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip(off ? "Offline mode is on: unpack ONNX Runtime 1.32.0 (the CUDA 12 build for NVIDIA cards)\n"
                                        "so %s holds its library, or set WELDER_ONNXRUNTIME to its folder."
                                      : "ONNX Runtime 1.32.0 from its GitHub releases (the CUDA 12 build when PyTorch\n"
                                        "has CUDA) into %s. Each AITracker model's Download brings it too.",
                                  (ml::home() + "/onnxruntime/lib").c_str());
            name();
            if (st.state == "error") {
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(kBad, "%s", st.message.c_str());
                ImGui::PopTextWrapPos();
            }
        }
    }
    ImGui::PopID();
}

// The "models" heading over a node's models, with the way to all of them.
void modelsHeading(UiState& ui) {
    ImGui::Spacing();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("models");
    ImGui::SameLine();
    drawManageModelsButton(ui);
}

}  // namespace

void drawManageModelsButton(UiState& ui) {
    if (ImGui::SmallButton("Manage models...")) {
        ui.showPrefs = true;
        ui.prefsTab = kPrefsModelsPage;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Preferences > ML models: the folder models are kept in, and every model's download and place");
}

void drawAITrackerML(App& app, UiState& ui, Node* n) {
    ImGui::PushID("aitrackerml");
    ImGui::SeparatorText("ML");
    if (aiHidden()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("%s. What this node already made still renders.", kAIHiddenNote);
        ImGui::PopTextWrapPos();
        ImGui::PopID();
        return;
    }
    if (ml::packageDir().empty()) {
        ImGui::TextColored(kBad, "The ml folder is missing next to Welder: the model downloads need it.");
        ImGui::PopID();
        return;
    }
    // the worker downloads (and, for TAPNext++, converts) the models; tracking itself runs in Welder
    workerSection(app, "");
    modelsHeading(ui);
    const int size = n->params.str("quality", "Fast 256").find("512") != std::string::npos ? 512 : 256;
    modelRow(app, aitrack::tapNextModelId(size));  // the one Quality picks first, then the other
    modelRow(app, aitrack::tapNextModelId(size == 512 ? 256 : 512));
    modelRow(app, "florence2-base-ft");
    modelRow(app, "rtdetr-r18");
    onnxRuntimeRow(app);
    ImGui::PopID();
}

void drawMLWorker(App& app, const std::string& needPkg) { workerSection(app, needPkg); }
void drawMLModelRow(App& app, const std::string& id) { modelRow(app, id); }

void drawMLPanel(App& app, UiState& ui, Node* n) {
    auto* m = dynamic_cast<mlnodes::MLNode*>(n);
    if (!m) return;
    ImGui::PushID("mlpanel");
    ImGui::SeparatorText("ML");
    if (aiHidden()) {
        ImGui::PushTextWrapPos(0);
        ImGui::TextDisabled("%s. What this node already made still renders.", kAIHiddenNote);
        ImGui::PopTextWrapPos();
        ImGui::PopID();
        return;
    }
    if (ml::packageDir().empty()) {
        ImGui::TextColored(kBad, "The ml folder is missing next to Welder: these nodes need it.");
        ImGui::PopID();
        return;
    }
    std::string pkg = n->type == "LTX" || n->type == "AlphaGen" ? "ltx"
                      : n->type == "Reconstruct"                ? "mapanything"
                      : n->type == "Depth"                      ? "einops"
                      : n->type == "TrackMask"                  ? "hydra"
                      : n->type == "GaussianSplat"              ? "gsplat"
                      : n->type == "CorridorKey"                ? "corridorkey_env"
                      : n->type == "GeoGen"                     ? "geogen_env"
                                                                : "";
    workerSection(app, pkg);

    Engine& e = app.uiEngine();
    // models every slot needs
    std::vector<std::string> models;
    std::map<std::string, mlnodes::JobSpec> specs;
    for (auto& slot : m->slots()) {
        specs[slot] = m->spec(slot, e);
        for (auto& id : specs[slot].models)
            if (std::find(models.begin(), models.end(), id) == models.end()) models.push_back(id);
    }
    if (!models.empty()) {
        modelsHeading(ui);
        for (auto& id : models) modelRow(app, id);
    }
    if (n->type == "LTX") {
        json lora = ml::icLora(n->params.str("preset", "Pixel Upscaler x2"));
        std::string note = lora.value("note", std::string());
        if (!note.empty()) {
            ImGui::PushTextWrapPos(0);
            ImGui::TextDisabled("%s", note.c_str());
            ImGui::PopTextWrapPos();
        }
        std::string tmpl = lora.value("prompt", std::string());
        if (!tmpl.empty() && ImGui::SmallButton("use the prompt template")) {
            app.checkpoint();
            std::string name = n->name;
            app.edit([name, tmpl](Comp& c) {
                if (Node* x = c.find(name)) {
                    x->params.data["prompt"] = tmpl;
                    x->paramsChanged();
                }
            });
        }
        if (!tmpl.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tmpl.c_str());
    }

    // run / progress per slot
    MLExportStatus ex = app.mlExportStatus();
    for (auto& slot : m->slots()) {
        ImGui::PushID(slot.c_str());
        ImGui::Spacing();
        const mlnodes::JobSpec& s = specs[slot];
        std::string missing = m->models(s);
        bool exporting = ex.running && ex.node == n->name && ex.slot == slot;
        std::string job = m->job(slot), res = m->result(slot);
        ml::JobStatus st = job.empty() || job == res ? ml::JobStatus{} : jobStatusCached(job);
        bool stale = st.state == "running" && !worker().online;  // the worker died mid-job
        bool busy = exporting || st.state == "queued" || (st.state == "running" && !stale);
        ImGui::BeginDisabled(busy || !s.error.empty() || !missing.empty() || ex.running);
        if (ImGui::Button(m->slotLabel(slot).c_str(), ImVec2(120 * theme().uiScale, 0))) {
            app.startMLJob(n->name, slot);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            if (!s.error.empty()) ImGui::SetTooltip("%s", s.error.c_str());
            else if (!missing.empty()) ImGui::SetTooltip("Download the models first");
            else ImGui::SetTooltip("Frames %d-%d. A finished job with the same inputs and settings is reused.", s.first, s.last);
        }
        ImGui::SameLine();
        if (exporting) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s", ex.label.c_str());
            ImGui::ProgressBar(ex.total ? (float)ex.done / ex.total : 0.0f, ImVec2(-70, 0), b);
            ImGui::SameLine();
            if (ImGui::SmallButton("cancel")) app.cancelMLJob(n->name, slot);
        } else if (ex.failed && ex.node == n->name && ex.slot == slot && (job.empty() || job == res || st.state.empty())) {
            // the job couldn't be written (a frame that doesn't render, the cache disk full, ...): say so here,
            // not only in the message line for a few seconds
            ImGui::PushTextWrapPos(0);
            ImGui::TextColored(kBad, "couldn't start: %s", ex.label.c_str());
            ImGui::PopTextWrapPos();
        } else if (stale) {
            ImGui::TextColored(kWarn, "interrupted at %.0f%%: the worker stopped (start it to resume)", st.progress * 100);
        } else if (st.state == "queued" || st.state == "running") {
            const char* t = st.state == "queued" ? (worker().online ? "waiting for the worker" : "queued (worker not running)")
                                                 : st.message.c_str();
            ImGui::ProgressBar((float)st.progress, ImVec2(-70, 0), t);
            ImGui::SameLine();
            if (ImGui::SmallButton("cancel")) app.cancelMLJob(n->name, slot);
        } else if (!s.error.empty()) {
            ImGui::TextColored(kWarn, "%s", s.error.c_str());
        } else if (st.state == "error") {
            ImGui::PushTextWrapPos(0);
            ImGui::TextColored(kBad, "%s", st.message.c_str());
            ImGui::PopTextWrapPos();
        } else if (st.state == "cancelled") {
            ImGui::TextDisabled("cancelled");
        } else if (!res.empty()) {
            auto r = ml::jobResult(res);
            ImGui::TextColored(kGood, "%s", r ? r->value("message", std::string("done")).c_str() : "done");
            if (r && r->contains("warning") && (*r)["warning"].is_string()) {
                ImGui::PushTextWrapPos(0);
                ImGui::TextColored(kWarn, "%s", (*r)["warning"].get<std::string>().c_str());
                ImGui::PopTextWrapPos();
            }
        } else {
            ImGui::TextDisabled("frames %d-%d", s.first, s.last);
        }
        std::string shown = !job.empty() ? job : res;
        if (!shown.empty() && ImGui::TreeNode("log")) {
            std::string t = ml::logTail(shown, 14);
            ImGui::PushTextWrapPos(0);
            ImGui::TextDisabled("%s", t.empty() ? "(no log yet)" : t.c_str());
            ImGui::PopTextWrapPos();
            ImGui::TextDisabled("%s", ml::jobDir(shown).c_str());
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
    ImGui::PopID();
}

// ------------------------------------------------------------ Preferences > ML models
namespace {

// Everything on the page that needs the disk, looked up on a thread: 40-odd models in folders that may be
// on a network drive would stall the UI.
struct ModelsPage {
    std::map<std::string, ModelStatus> models;
    std::vector<std::string> toMove;
    bool dirThere = true;
    double freeGB = -1;
};
struct ModelsPageState {
    ModelsPage page;
    bool have = false, dirty = true;
    double when = -1e9;
    std::future<ModelsPage> loading;
    // looking for models already in a folder
    std::future<std::map<std::string, std::string>> finding;
    std::string findRoot, findOnly, found;
};
ModelsPageState& modelsPageState() {
    static ModelsPageState s;
    return s;
}

template <class T>
bool futureReady(std::future<T>& f) {
    return f.valid() && f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

void startFind(const std::string& root, const std::string& only = "") {
    auto& st = modelsPageState();
    if (st.finding.valid()) return;
    st.findRoot = root;
    st.findOnly = only;
    st.found.clear();
    st.finding = std::async(std::launch::async, [root, only] { return ml::findModelsIn(root, only); });
}

void refreshModelsPage() {
    auto& st = modelsPageState();
    if (futureReady(st.loading)) {
        st.page = st.loading.get();
        st.have = true;
        st.when = nowS();
    }
    if (futureReady(st.finding)) {
        const auto hits = st.finding.get();
        ml::ModelPaths p = ml::modelPaths();
        for (auto& [id, dir] : hits) p.models[id] = dir;
        if (!hits.empty()) ml::setModelPaths(p);
        if (st.findOnly.empty())
            st.found = hits.empty() ? "No other models found in " + st.findRoot
                       : hits.size() == 1 ? "Found 1 model in " + st.findRoot + ": it's used from where it is"
                                          : "Found " + std::to_string(hits.size()) + " models in " + st.findRoot +
                                                ": they're used from where they are";
        else if (hits.empty())
            st.found = ml::modelLabel(st.findOnly) + " isn't in " + st.findRoot + " yet: Download puts it there";
        st.dirty = true;
    }
    if (!st.loading.valid() && (st.dirty || nowS() - st.when > 2.0)) {
        st.dirty = false;
        st.loading = std::async(std::launch::async, [] {
            ModelsPage pg;
            const json& reg = ml::registry();
            if (reg.contains("models"))
                for (auto& [id, info] : reg["models"].items()) {
                    ModelStatus m;
                    m.where = ml::modelLocation(id);
                    m.target = ml::modelTarget(id);
                    if (m.where.empty()) m.stray = ml::strayModelFile(id), m.stray = m.stray.empty() ? ml::missingParts(id) : m.stray;
                    pg.models[id] = m;
                }
            if (!ml::moveState().running) pg.toMove = ml::modelsToMove();
            std::error_code ec;
            std::filesystem::path d = ml::fsPath(ml::modelsDir());
            pg.dirThere = ml::modelPaths().dir.empty() || std::filesystem::is_directory(d, ec);
            while (!std::filesystem::exists(d, ec) && d.has_parent_path() && d != d.parent_path()) d = d.parent_path();
            const auto sp = std::filesystem::space(d, ec);
            if (!ec) pg.freeGB = sp.available / 1e9;
            return pg;
        });
    }
}

// Which nodes use a model: the groups of the table, in this order.
const char* modelGroup(const std::string& id) {
    auto is = [&](const char* p) { return id.rfind(p, 0) == 0; };
    if (is("flux")) return "ImageGen";
    if (is("ltx") || is("dwpose")) return "LTX, AlphaGen";
    if (is("sam2") || is("owlv2") || is("vitmatte") || is("mematte")) return "TrackMask";
    if (is("corridorkey")) return "CorridorKey";
    if (is("tapnext") || is("florence") || is("rtdetr")) return "AITracker";
    if (is("video-depth") || is("metric-video")) return "Depth";
    if (is("mapanything")) return "Reconstruct";
    if (is("trellis") || is("dinov3") || is("birefnet")) return "GeoGen";
    return "Other";
}
const char* const kModelGroups[] = {"ImageGen", "LTX, AlphaGen", "TrackMask", "CorridorKey", "AITracker",
                                    "Depth",    "Reconstruct",   "GeoGen",    "Other"};

// Preferences is a modal: the folder browser takes its place, and it comes back on this page.
void pickFolder(UiState& ui, const char* title, const std::string& start, std::function<void(const std::string&)> ok) {
    ImGui::CloseCurrentPopup();
    UiState* u = &ui;
    openFolderDialog(ui, title, [u, ok](const std::string& p) {
        ok(p);
        u->showPrefs = true;
        u->prefsTab = kPrefsModelsPage;
    }, start);
}

// Preferences > ML models > ML folder: the Python environments, and the models folder's default place.
void mlFolderBox(App& app, UiState& ui) {
    prefsBox("ML folder");
    ImGui::TextWrapped("Where Set up ML puts the Python environments the AI nodes run in, with their settings and small caches.");
    const std::string dir = ml::home();
    const bool env = ml::homeFromEnv();
    const char* why = env                                          ? "WELDER_ML_HOME is set, so it decides. Unset it to pick the folder here."
                      : ml::moveState().running                    ? "Models are being moved: wait until that's done."
                      : ml::setupState().running                   ? "ML setup is running: wait until it's done."
                      : worker().online && !worker().job.empty()   ? "The ML worker is running a job: wait until it's done."
                                                                   : nullptr;
    auto use = [&app](const std::string& d) {
        if (app.setMlHome(d)) modelsPageState().dirty = true;
    };
    kit::rowLabel("folder");
    static char buf[1024];
    static std::string shown;
    if (shown != dir) {
        std::snprintf(buf, sizeof buf, "%s", dir.c_str());
        shown = dir;
    }
    const float bw = ImGui::CalcTextSize("Browse...").x + ImGui::GetStyle().FramePadding.x * 2;
    ImGui::BeginDisabled(why != nullptr);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw * 3 - ImGui::GetStyle().ItemSpacing.x * 3 - 8);
    ImGui::InputText("##mlhome", buf, sizeof buf);
    if (ImGui::IsItemDeactivatedAfterEdit() && dir != buf) {
        use(buf);
        shown.clear();
    }
    ImGui::SameLine();
    if (ImGui::Button("Browse...##mlhome", ImVec2(bw, 0))) pickFolder(ui, "ML folder", dir, use);
    ImGui::SameLine();
    ImGui::BeginDisabled(app.mlHomeSetting.empty());
    if (ImGui::Button("Default##mlhome", ImVec2(bw, 0))) use("");
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", ml::defaultHome().c_str());
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Open##mlhome", ImVec2(bw, 0))) {
        std::error_code ec;
        std::filesystem::create_directories(ml::fsPath(dir), ec);
        ml::openFolder(dir);
    }
    kit::skipLabel();
    ImGui::PushTextWrapPos(0);
    if (why) ImGui::TextColored(kWarn, "%s", why);
    else if (ml::pythonPath().empty())
        ImGui::TextDisabled("ML isn't set up in this folder yet: use Set up ML below, or copy a whole ML folder from another place here.");
    else ImGui::TextColored(kGood, "ML is set up here");
    ImGui::PopTextWrapPos();
    prefsBoxEnd();
}

bool savePaths(App& app, const ml::ModelPaths& p) {
    modelsPageState().dirty = true;
    if (ml::setModelPaths(p)) return true;
    app.message("error: can't write model_paths.json in " + ml::home());
    return false;
}

void useModelsDir(App& app, const std::string& dir) {
    ml::ModelPaths p = ml::modelPaths();
    if (!dir.empty()) {
        std::error_code ec;
        const std::filesystem::path d = ml::fsPath(dir);
        if (!d.is_absolute()) {
            app.message("error: the models folder needs its whole path: " + dir);
            return;
        }
        std::filesystem::create_directories(d, ec);
        if (ec) {
            app.message("error: can't use " + dir + ": " + ec.message());
            return;
        }
    }
    p.dir = dir;
    if (savePaths(app, p) && !dir.empty()) startFind(dir);
}

// A list of folders with Remove, and Add.... True when `dirs` changed; an added one goes through `add`.
bool folderList(UiState& ui, const char* id, std::vector<std::string>& dirs, const char* title,
                std::function<void(const std::string&)> add) {
    bool changed = false;
    ImGui::PushID(id);
    for (size_t i = 0; i < dirs.size(); ++i) {
        ImGui::PushID((int)i);
        if (ImGui::SmallButton("Remove")) {
            dirs.erase(dirs.begin() + (long)i);
            ImGui::PopID();
            changed = true;
            break;
        }
        ImGui::SameLine();
        ImGui::TextUnformatted(dirs[i].c_str());
        ImGui::PopID();
    }
    if (ImGui::SmallButton("Add folder...")) pickFolder(ui, title, ml::modelsDir(), std::move(add));
    ImGui::PopID();
    return changed;
}

void modelsTable(App& app, UiState& ui) {
    auto& st = modelsPageState();
    const ml::ModelPaths paths = ml::modelPaths();
    static char filter[64] = "";
    static bool installedOnly = false;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 14);
    ImGui::InputTextWithHint("##modelfilter", "filter: name or node", filter, sizeof filter);
    ImGui::SameLine();
    ImGui::Checkbox("Installed only", &installedOnly);
    if (!st.have) {
        ImGui::TextDisabled("looking for models...");
        return;
    }
    auto low = [](std::string s) {
        for (auto& c : s) c = (char)std::tolower((unsigned char)c);
        return s;
    };
    const json& reg = ml::registry();
    for (const char* group : kModelGroups) {
        std::vector<std::string> ids;
        int ready = 0, all = 0;
        for (auto& [id, info] : reg["models"].items()) {
            if (std::strcmp(modelGroup(id), group) != 0) continue;
            const bool in = !st.page.models[id].where.empty();
            ++all;
            ready += in;
            if (installedOnly && !in) continue;
            if (filter[0] && low(ml::modelLabel(id) + " " + id + " " + group).find(low(filter)) == std::string::npos) continue;
            ids.push_back(id);
        }
        if (ids.empty()) continue;
        char head[128];
        std::snprintf(head, sizeof head, "%s   (%d of %d installed)###%s", group, ready, all, group);
        ImGui::SetNextItemOpen(true, ImGuiCond_Once);
        if (filter[0]) ImGui::SetNextItemOpen(true);
        if (!ImGui::TreeNodeEx(head, ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_NoTreePushOnOpen)) continue;
        if (!ImGui::BeginTable(group, 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) continue;
        ImGui::TableSetupColumn("model", ImGuiTableColumnFlags_WidthStretch, 1.25f);
        ImGui::TableSetupColumn("status", ImGuiTableColumnFlags_WidthStretch, 0.95f);
        ImGui::TableSetupColumn("folder", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        for (auto& id : ids) {
            const json& info = reg["models"][id];
            const ModelStatus& ms = st.page.models[id];
            ImGui::PushID(id.c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s", ml::modelLabel(id).c_str());
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("%s\n%.2f GB from huggingface.co/%s\n%s", ml::modelLabel(id).c_str(), ml::modelSizeGB(id),
                                  info.value("repo", std::string()).c_str(), info.value("license", std::string()).c_str());
            ImGui::TableNextColumn();
            modelRow(app, id, &ms);
            ImGui::TableNextColumn();
            const bool own = paths.models.count(id) > 0;
            if (ImGui::SmallButton("Folder...")) {
                const std::string start = own ? paths.models.at(id) : ml::modelsDir();
                pickFolder(ui, "Folder for this model", start, [&app, id](const std::string& p) {
                    ml::ModelPaths q = ml::modelPaths();
                    q.models[id] = p;
                    if (savePaths(app, q)) startFind(p, id);  // (the model may be in a folder inside the one picked)
                });
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Give this model a folder of its own: where it already is, or where Download should put it");
            if (own) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Reset")) {
                    ml::ModelPaths q = ml::modelPaths();
                    q.models.erase(id);
                    savePaths(app, q);
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Use the models folder for it again (its files stay in\n%s)", paths.models.at(id).c_str());
            }
            ImGui::SameLine();
            const std::string& at = ms.where.empty() ? ms.target : ms.where;
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ms.where.empty() ? ImGuiCol_TextDisabled : ImGuiCol_Text));
            // the end of a long path says more than its start
            std::string shown = at;
            const float room = ImGui::GetContentRegionAvail().x;
            while (shown.size() > 8 && ImGui::CalcTextSize(("..." + shown).c_str()).x > room) {
                size_t cut = 1;
                while (cut < shown.size() && ((unsigned char)shown[cut] & 0xC0) == 0x80) ++cut;  // (whole UTF-8 characters)
                shown.erase(0, cut);
            }
            ImGui::TextUnformatted(shown.size() == at.size() ? at.c_str() : ("..." + shown).c_str());
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip(ms.where.empty() ? "Download puts it in\n%s" : "in %s\n(click to open)", at.c_str());
            if (!ms.where.empty() && ImGui::IsItemClicked()) ml::openFolder(at);
            ImGui::PopID();
        }
        ImGui::EndTable();
        if (std::strcmp(group, "AITracker") == 0) onnxRuntimeRow(app);
    }
}

}  // namespace

void drawModelsPrefs(App& app, UiState& ui) {
    refreshModelsPage();
    auto& st = modelsPageState();
    if (ml::packageDir().empty()) {
        ImGui::TextColored(kBad, "The ml folder is missing next to Welder: the AI nodes need it.");
        return;
    }
    const ml::ModelPaths paths = ml::modelPaths();
    const ml::MoveState mv = ml::moveState();
    const bool finding = st.finding.valid();

    mlFolderBox(app, ui);

    prefsBox("Models folder");
    ImGui::TextWrapped("Every AI node downloads its models here and looks for them here first. Changes on this page apply at once.");
    kit::rowLabel("folder");
    {
        const std::string dir = ml::modelsDir();
        static char buf[1024];
        static std::string shownDir;
        if (shownDir != dir) {
            std::snprintf(buf, sizeof buf, "%s", dir.c_str());
            shownDir = dir;
        }
        const float bw = ImGui::CalcTextSize("Browse...").x + ImGui::GetStyle().FramePadding.x * 2;
        ImGui::BeginDisabled(mv.running || finding);
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw * 3 - ImGui::GetStyle().ItemSpacing.x * 3 - 8);
        ImGui::InputText("##modelsdir", buf, sizeof buf);
        if (ImGui::IsItemDeactivatedAfterEdit() && dir != buf) {
            useModelsDir(app, buf);
            shownDir.clear();
        }
        ImGui::SameLine();
        if (ImGui::Button("Browse...##models", ImVec2(bw, 0)))
            pickFolder(ui, "Models folder", dir, [&app](const std::string& p) { useModelsDir(app, p); });
        ImGui::SameLine();
        ImGui::BeginDisabled(paths.dir.empty());
        if (ImGui::Button("Default##models", ImVec2(bw, 0))) useModelsDir(app, "");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s/models", ml::home().c_str());
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Open##models", ImVec2(bw, 0))) {
            std::error_code ec;
            std::filesystem::create_directories(ml::fsPath(dir), ec);
            ml::openFolder(dir);
        }
    }
    if (st.have && !st.page.dirThere) {
        kit::skipLabel();
        ImGui::TextColored(kBad, "This folder can't be found. Is its drive connected?");
    } else if (st.have && st.page.freeGB >= 0) {
        kit::skipLabel();
        ImGui::TextDisabled("%.0f GB free on this drive", st.page.freeGB);
    }
    kit::skipLabel();
    if (finding) ImGui::TextColored(kWarn, "looking for models in %s ...", st.findRoot.c_str());
    else {
        ImGui::BeginDisabled(mv.running);
        if (ImGui::Button("Find models in this folder")) startFind(ml::modelsDir());
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Looks through the folder and its subfolders for models that are already there, however they're\n"
                              "laid out (another program's models folder, say), and uses them from where they are.\n"
                              "Choosing a folder does this by itself; do it again after copying models in.");
        if (!st.found.empty()) {
            kit::skipLabel();
            ImGui::PushTextWrapPos(0);
            ImGui::TextDisabled("%s", st.found.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    if (mv.running) {
        kit::skipLabel();
        char b[160];
        std::snprintf(b, sizeof b, "moving %s   %.1f / %.1f GB", mv.model.c_str(), mv.bytes / 1e9, mv.total / 1e9);
        ImGui::ProgressBar(mv.total ? (float)((double)mv.bytes / mv.total) : 0.0f, ImVec2(ImGui::GetFontSize() * 24, 0), b);
        ImGui::SameLine();
        if (ImGui::SmallButton("cancel##move")) ml::cancelMoveModels();
        st.dirty = true;
    } else {
        if (!st.page.toMove.empty()) {
            double gb = 0;
            std::string names;
            for (auto& id : st.page.toMove) gb += ml::modelSizeGB(id), names += "\n  " + ml::modelLabel(id);
            kit::skipLabel();
            char b[96];
            std::snprintf(b, sizeof b, "Move %d installed model%s here (about %.1f GB)###movemodels", (int)st.page.toMove.size(),
                          st.page.toMove.size() == 1 ? "" : "s", gb);
            const bool busy = !worker().job.empty() && worker().online;
            ImGui::BeginDisabled(busy);
            if (ImGui::Button(b)) ml::startMoveModels();
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip(busy ? "The ML worker is running a job: move them when it's done.%s"
                                       : "They're still in Welder's old folders, and work from there. Moving copies each one,\n"
                                         "checks it, and then deletes the old one:%s",
                                  busy ? "" : names.c_str());
        }
        if (mv.moved > 0 || !mv.error.empty()) {
            kit::skipLabel();
            ImGui::PushTextWrapPos(0);
            if (!mv.error.empty()) ImGui::TextColored(kBad, "%s", mv.error.c_str());
            else ImGui::TextColored(kGood, "%d model%s moved", mv.moved, mv.moved == 1 ? "" : "s");
            ImGui::PopTextWrapPos();
        }
    }
    prefsBoxEnd();

    prefsBox("Worker and Hugging Face account");
    workerSection(app, "");
    prefsBoxEnd();

    prefsBox("Models");
    modelsTable(app, ui);
    prefsBoxEnd();

    prefsBox("Other folders with models");
    ImGui::TextWrapped("Looked in after the models folder, for example a shared network drive. Nothing is downloaded to them.");
    {
        ml::ModelPaths p = paths;
        if (folderList(ui, "search", p.search, "A folder with models", [&app](const std::string& d) {
                ml::ModelPaths q = ml::modelPaths();
                q.search.push_back(d);
                if (savePaths(app, q)) startFind(d);
            }))
            savePaths(app, p);
    }
    prefsBoxEnd();

    prefsBox("ImageGen checkpoints and LoRAs");
    ImGui::TextWrapped("Folders whose files ImageGen's checkpoint and LoRA menus list. With none added here: checkpoints, "
                       "diffusion_models, unet and loras in the models folder.");
    {
        ml::ImageGenDirs set = ml::imageGenDirsSet();
        bool changed = false;
        ImGui::TextDisabled("Checkpoints");
        changed |= folderList(ui, "ckpts", set.checkpoints, "A folder with checkpoints", [](const std::string& d) {
            ml::ImageGenDirs q = ml::imageGenDirsSet();
            q.checkpoints.push_back(d);
            ml::setImageGenDirs(q);
        });
        ImGui::TextDisabled("LoRAs");
        changed |= folderList(ui, "loras", set.loras, "A folder with LoRAs", [](const std::string& d) {
            ml::ImageGenDirs q = ml::imageGenDirsSet();
            q.loras.push_back(d);
            ml::setImageGenDirs(q);
        });
        if (changed) ml::setImageGenDirs(set);
    }
    prefsBoxEnd();
}

}  // namespace strata::ui
