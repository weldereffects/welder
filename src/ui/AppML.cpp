// App: running ML nodes' jobs. The inputs are rendered and written as a job
// for the ML worker (src/ml/ML.h) on a background thread; pollML() attaches
// finished jobs to their nodes.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <thread>

#include "core/Schema.h"
#include "App.h"
#include "gpu/Gpu.h"
#include "ml/ML.h"
#include "nodes/MLJob.h"
#include "nodes/MLNodes.h"

namespace strata::ui {

namespace {

double nowS() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

MLExportStatus App::mlExportStatus() {
    std::lock_guard<std::mutex> l(mlM_);
    return mlStatus_;
}

void App::startMLJob(const std::string& name, const std::string& slot) {
    if (aiHidden()) {
        message(kAIHiddenNote);
        return;
    }
    if (mlExportStatus().running) {
        message("another ML job is still being written");
        return;
    }
    if (ml_.joinable()) ml_.join();
    {
        std::lock_guard<std::mutex> l(mlM_);
        mlStatus_ = {true, name, slot, 0, 0, "preparing"};
    }
    mlCancel_ = false;
    {
        std::shared_lock<std::shared_timed_mutex> cl(compM);
        if (auto* m = dynamic_cast<mlnodes::MLNode*>(node(name))) m->runFrame = frame;
    }
    ml_ = std::thread([this, name, slot] { mlLoop(name, slot); });
}

void App::cancelMLJob(const std::string& name, const std::string& slot) {
    auto st = mlExportStatus();
    if (st.running && st.node == name && st.slot == slot) mlCancel_ = true;
    auto* m = dynamic_cast<mlnodes::MLNode*>(node(name));
    if (!m) return;
    std::string key = m->job(slot);
    if (!key.empty() && key != m->result(slot)) ml::cancelJob(key);
}

void App::mlLoop(std::string name, std::string slot) {
    if (!mlEngine_) {
        EngineOptions o;
        o.cacheBytes = size_t(512) << 20;
        mlEngine_ = std::make_unique<Engine>(o);
    }
    Engine& e = *mlEngine_;
    auto fail = [&](const std::string& msg) {
        std::lock_guard<std::mutex> l(mlM_);
        mlStatus_.running = false;
        mlStatus_.failed = true;
        mlStatus_.label = msg;
        mlMessages_.push_back(name + ": " + msg);
    };
    auto progress = [&](int done, int total, const std::string& label) {
        std::lock_guard<std::mutex> l(mlM_);
        mlStatus_.done = done;
        mlStatus_.total = total;
        mlStatus_.label = label;
    };
    try {
        mlnodes::JobPlan plan;
        {
            std::shared_lock<std::shared_timed_mutex> cl(compM);
            auto* n = dynamic_cast<mlnodes::MLNode*>(comp ? comp->find(name) : nullptr);
            if (!n) throw std::runtime_error("the node is gone");
            plan = mlnodes::planJob(*comp, *n, slot, e);
        }
        const std::string& key = plan.key;
        std::string st = ml::jobStatus(key).state;
        bool alive = (st == "queued" || st == "running") && ml::workerInfo().online;
        if (st == "running" && !alive) {  // `welder run` on a farm machine, with this cache folder?
            progress(0, 0, "checking whether another machine is running it");
            alive = ml::jobBeating(key);
        }
        if (st == "done" || alive) {  // the same job: reuse it
            std::lock_guard<std::mutex> l(mlM_);
            mlAttach_.emplace_back(name, slot, key, st == "done");
            mlStatus_.running = false;
            mlStatus_.label = st == "done" ? "reused the finished result" : "already queued";
            return;
        }
        mlnodes::writeJob(
            plan, name, e,
            [this](const std::function<void(Comp*)>& fn) {
                std::shared_lock<std::shared_timed_mutex> cl(compM);
                fn(comp.get());
            },
            [&](int done, int total, const std::string& what) {
                if (mlCancel_) throw std::runtime_error("cancelled");
                progress(done, total, what);
            });
        ml::queueJob(key);
        std::lock_guard<std::mutex> l(mlM_);
        mlAttach_.emplace_back(name, slot, key, false);
        mlStatus_.running = false;
        mlStatus_.label = "queued";
    } catch (std::exception& ex) {
        fail(ex.what());
    }
}

void App::pollML() {
    std::vector<std::tuple<std::string, std::string, std::string, bool>> att;
    std::vector<std::string> msgs;
    {
        std::lock_guard<std::mutex> l(mlM_);
        att.swap(mlAttach_);
        msgs.swap(mlMessages_);
    }
    for (auto& m : msgs) message(m);
    for (auto& [name, slot, key, done] : att) {
        std::string n = name, s = slot, k = key;
        bool d = done;
        edit([n, s, k, d](Comp& c) {
            Node* x = c.find(n);
            if (!x) return;
            mlnodes::setJobSlot(x, s, "job", k);
            if (d) mlnodes::setJobSlot(x, s, "result", k);
            if (auto* m = dynamic_cast<mlnodes::MLNode*>(x)) {
                m->runSubmitted(s, k);
                if (d) m->resultAttached(s, k);
            }
            x->paramsChanged();
        });
        if (d) requestView();
        if (!d && ml::jobStatus(k).state != "running") {  // (running: a worker has it, here or on another machine)
            std::string err;
            if (!ml::ensureWorkerFor(k, &err)) message("ML worker: " + err);
        }
    }
    // finished jobs (checked a few times a second)
    double t = nowS();
    if (t - mlPollTime_ < 0.4) return;
    mlPollTime_ = t;
    ml::poll();  // (a cancel the worker ignores)
    // A job starting: the model needs the card's memory more than frames kept there for reuse. Past what the
    // card has, the driver pages it, which stalls the job and corrupts the picture on screen (#235).
    if (const ml::WorkerInfo w = ml::workerInfo(); (w.online ? w.job : "") != mlGpuJob_) {
        mlGpuJob_ = w.online ? w.job : "";
        if (!mlGpuJob_.empty()) std::thread([] { gpu::releaseMemory(); }).detach();  // (reads frames back: not on the UI thread)
    }
    if (!comp) return;
    std::vector<std::pair<std::string, std::string>> follow;  // (node, slot) to start once this pass is done
    for (auto& up : comp->nodes) {
        auto* m = dynamic_cast<mlnodes::MLNode*>(up.get());
        if (!m) continue;
        for (auto& slot : m->slots()) {
            std::string k = m->job(slot);
            if (k.empty() || k == m->result(slot)) continue;
            ml::JobStatus st = ml::jobStatus(k);
            if (st.state == "queued") {
                // waiting: a worker that can run it (the one from before an update may have exited or be outdated)
                std::string err;
                static double lastErr = -1e9;
                if (!ml::ensureWorkerFor(k, &err) && t - lastErr > 30) {
                    lastErr = t;
                    message("ML worker: " + err);
                }
            }
            if (st.state == "done") {
                std::string n = m->name, s = slot;
                edit([n, s, k](Comp& c) {
                    Node* x = c.find(n);
                    if (!x) return;
                    mlnodes::setJobSlot(x, s, "result", k);
                    if (auto* m = dynamic_cast<mlnodes::MLNode*>(x)) m->resultAttached(s, k);
                    x->paramsChanged();
                });
                message(m->name + ": " + (st.message.empty() ? "done" : st.message));
                requestView();
                if (std::string fu = m->followUp(slot); !fu.empty()) follow.push_back({m->name, fu});
            } else if ((st.state == "error" || st.state == "cancelled") && !mlReported_.count(k)) {
                mlReported_.insert(k);
                message(m->name + ": " + (st.state == "error" ? st.message : "cancelled"));
            }
        }
    }
    for (auto& [n, s] : follow) {
        auto* m = dynamic_cast<mlnodes::MLNode*>(comp->find(n));
        if (!m) continue;
        const std::vector<std::string> sl = m->slots();
        if (std::find(sl.begin(), sl.end(), s) == sl.end()) continue;
        const mlnodes::JobSpec sp = m->spec(s, uiEngine());
        if (sp.error.empty() && m->models(sp).empty()) startMLJob(n, s);
    }
}

}  // namespace strata::ui
