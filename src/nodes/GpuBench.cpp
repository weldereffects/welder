#include "GpuBench.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <thread>

#include "core/Comp.h"
#include "gpu/Gpu.h"

namespace strata {

std::string GpuBenchResult::tableHead() {
    char b[128];
    std::snprintf(b, sizeof b, "%-34s %10s %10s %10s %8s", "node", "CPU ms", "GPU ms", "auto ms", "GPU x");
    return b;
}

std::string GpuBenchResult::rowText(const GpuBenchRow& r, bool gpu) {
    char b[160];
    if (gpu) std::snprintf(b, sizeof b, "%-34s %10.1f %10.1f %10.1f %7.1fx", r.label.c_str(), r.cpuMs, r.gpuMs, r.autoMs, r.gpuMs > 0 ? r.cpuMs / r.gpuMs : 0.0);
    else std::snprintf(b, sizeof b, "%-34s %10.1f %10s %10s", r.label.c_str(), r.cpuMs, "-", "-");
    return b;
}

std::string GpuBenchResult::text() const {
    std::string t = header + "\n\n" + tableHead() + "\n";
    for (auto& r : rows) t += rowText(r, hadGpu) + "\n";
    if (cancelled) t += "(stopped)\n";
    if (hadGpu && !router.empty()) {
        t += "\nthe router (one line per kind of job):\n";
        for (auto& l : router) t += "  " + l + "\n";
    }
    return t;
}

GpuBenchResult runGpuBench(const GpuBenchOptions& o) {
    const int W = o.width, H = o.height;
    GpuBenchResult res;
    {
        char b[512];
        const int threads = o.engine.threads > 0 ? o.engine.threads : (int)std::thread::hardware_concurrency();
        std::snprintf(b, sizeof b, "GPU: %s\n%dx%d, RGBA float, tiles of %d (GPU nodes: %d), %d threads", gpu::status().c_str(), W, H,
                      o.engine.tileSize, std::max(o.engine.tileSize, gpu::tileSize()), threads);
        res.header = b;
    }
    json tx = json::object();
    tx["keys"] = json::array({json::array({1, 0}), json::array({2, 60})});
    json nodes = json::array({
        {{"name", "Plate"}, {"type", "Noise"}, {"params", {{"size", 40}}}},
        {{"name", "Src"}, {"type", "Grade"}, {"inputs", {"Plate"}}, {"params", {{"multiply", {1.4, 1.1, 0.9, 1}}, {"channels", "rgba"}}}},
        {{"name", "Fg"}, {"type", "Transform"}, {"inputs", {"Src"}}, {"params", {{"translate", {37, -21}}, {"filter", "impulse"}}}},
    });
    struct Case {
        const char* label;
        const char* type;
        json params;
        bool twoInputs = false;
    };
    const std::vector<Case> cases = {
        {"Grade (multiply, offset)", "Grade", {{"multiply", 1.3}, {"offset", 0.02}}},
        {"Grade (with gamma)", "Grade", {{"gamma", {0.8, 1.2, 1.5, 1}}, {"multiply", 1.2}}},
        {"ColorCorrect (ranges)", "ColorCorrect", {{"contrast", 1.2}, {"gamma", 0.9}, {"shadows.gain", 1.1}, {"highlights.saturation", 0.7}}},
        {"Saturation", "Saturation", {{"saturation", 1.4}}},
        {"Gamma", "Gamma", {{"value", 2.2}}},
        {"Merge over", "Merge", {{"operation", "over"}}, true},
        {"Merge screen (video colorspace)", "Merge", {{"operation", "screen"}, {"video_colorspace", true}}, true},
        {"Transform (rotate, cubic)", "Transform", {{"rotate", 7.5}, {"scale", 1.1}}},
        {"Transform (motion blur)", "Transform", {{"translate", json::array({tx, 0})}, {"rotate", 3}, {"motionblur", 1}}},
        {"Blur (size 20)", "Blur", {{"size", 20}}},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        json in = cases[i].twoInputs ? json::array({"Src", "Fg"}) : json::array({"Src"});
        nodes.push_back({{"name", "N" + std::to_string(i)}, {"type", cases[i].type}, {"inputs", in}, {"params", cases[i].params}});
    }
    // a chain of GPU nodes, timed as a whole: with frames kept on the card between them (STRATA_GPU_RESIDENT),
    // only the plate goes up and the result comes back
    nodes.push_back({{"name", "C0"}, {"type", "Grade"}, {"inputs", {"Src"}}, {"params", {{"multiply", 1.2}, {"gamma", 0.9}}}});
    nodes.push_back({{"name", "C1"}, {"type", "Saturation"}, {"inputs", {"C0"}}, {"params", {{"saturation", 0.8}}}});
    nodes.push_back({{"name", "C2"}, {"type", "ColorCorrect"}, {"inputs", {"C1"}}, {"params", {{"contrast", 1.1}, {"shadows.gain", 1.1}}}});
    nodes.push_back({{"name", "C3"}, {"type", "Merge"}, {"inputs", {"C2", "Fg"}}, {"params", {{"operation", "screen"}}}});
    json j = {{"strata", 1}, {"format", {{"width", W}, {"height", H}}}, {"frame_range", {1, 10}}, {"nodes", nodes}};
    auto comp = Comp::fromJson(j, std::filesystem::current_path());
    Engine e(o.engine);
    const double f = 1.5;
    Box box(0, 0, W, H);
    e.renderRegion(comp->find("Src"), f, box);
    e.renderRegion(comp->find("Fg"), f, box);
    // put back whatever the GPU switch and routing were (the editor keeps rendering meanwhile)
    // and what the router had learnt: the comp's jobs go back to being routed by their own timings, and
    // Viewer > Performance doesn't keep listing the benchmark's forced runs (#225)
    struct Restore {
        bool enabled = gpu::enabled();
        gpu::RouteMode mode = gpu::route();
        std::shared_ptr<gpu::RouteState> routes = gpu::saveRoutes();
        bool resident = gpu::residentSetting();
        ~Restore() {
            gpu::setEnabled(enabled);
            gpu::setRoute(mode);
            gpu::setResident(resident);
            gpu::restoreRoutes(routes);
        }
    } restore;
    gpu::resetRoutes();  // (the router lines at the end are this run's)
    const bool hadGpu = gpu::available();
    res.hadGpu = hadGpu;
    int edit = 0;
    auto timeNode = [&](Node* n, Node* from = nullptr) {  // a fresh render of n alone (its inputs are cached), or from `from` down
        if (!from) from = n;
        from->params.data["__bench"] = ++edit;
        from->paramsChanged();
        e.clearMemo();
        auto t0 = std::chrono::steady_clock::now();
        e.renderRegion(n, f, box);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto best = [&](Node* n, Node* from, int runs) {
        double b = 1e30;
        for (int r = 0; r < runs; ++r) b = std::min(b, timeNode(n, from));
        return b;
    };
    // the chain twice: frames kept on the GPU between its nodes, then each node's sent back
    const int total = (int)cases.size() + 2;
    for (int i = 0; i < total; ++i) {
        const bool chain = i >= (int)cases.size();
        const bool kept = i == (int)cases.size();
        if (chain) gpu::setResident(kept);
        const char* label = !chain ? cases[i].label : kept ? "Chain, frames kept on GPU" : "Chain, frames sent back";
        if (o.progress && !o.progress(i, total, label)) {
            res.cancelled = true;
            break;
        }
        Node* n = comp->find(chain ? std::string("C3") : "N" + std::to_string(i));
        Node* from = chain ? comp->find("C0") : nullptr;
        GpuBenchRow row;
        row.label = label;
        gpu::setEnabled(false);
        row.cpuMs = best(n, from, 3);
        gpu::setEnabled(true);
        if (hadGpu) {
            gpu::setRoute(gpu::RouteMode::Gpu);
            timeNode(n, from);  // the first builds the pipeline
            row.gpuMs = best(n, from, 3);
            gpu::setRoute(gpu::RouteMode::Auto);
            timeNode(n, from);  // the router learns on the first tiles
            row.autoMs = best(n, from, 3);
        }
        res.rows.push_back(row);
        if (o.onRow) o.onRow(row);
    }
    if (hadGpu) res.router = gpu::routeSummary();
    return res;
}

}  // namespace strata
