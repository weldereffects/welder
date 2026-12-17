// The GPU benchmark (`welder gpu-bench`, and Viewer > Performance > Run GPU benchmark): everyday
// nodes on a synthetic plate, timed on the CPU, forced onto the GPU, and as the router chooses
// (gpu/Gpu.h), so the GPU paths can be measured on a real card.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "core/Engine.h"

namespace strata {

struct GpuBenchRow {
    std::string label;
    double cpuMs = 0, gpuMs = 0, autoMs = 0;  // gpuMs / autoMs 0 without a GPU
};

struct GpuBenchResult {
    std::string header;  // the GPU, the plate, the threads
    std::vector<GpuBenchRow> rows;
    std::vector<std::string> router;  // the router's lines afterwards
    bool hadGpu = false;
    bool cancelled = false;
    std::string text() const;  // all of it, as `welder gpu-bench` prints it
    static std::string rowText(const GpuBenchRow& r, bool hadGpu);
    static std::string tableHead();
};

struct GpuBenchOptions {
    int width = 4096, height = 2160;
    EngineOptions engine;
    // Before each node: (index, count, label). Return false to stop.
    std::function<bool(int, int, const std::string&)> progress;
    std::function<void(const GpuBenchRow&)> onRow;  // after each node
};

// Runs it (a minute or two at 4K). The GPU switch and routing mode are put back afterwards.
GpuBenchResult runGpuBench(const GpuBenchOptions& o);

}  // namespace strata
