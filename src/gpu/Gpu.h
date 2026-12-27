// GPU compute through Vulkan, for the nodes that are slow on the CPU.
//
// Vulkan is loaded at run time (vulkan-1.dll / libvulkan.so.1), so Welder runs
// the same without it: every GPU path has the CPU code behind it, and any GPU
// failure falls back to the CPU for that call. Kernels are GLSL compute shaders
// compiled to SPIR-V at build time (src/gpu/shaders) and embedded.
//
// A kernel reads and writes storage buffers (set 0, bindings 0.. in the order
// given: inputs, then outputs) and takes up to 128 bytes of push constants.
// run() uploads the inputs, dispatches, and copies the outputs back; several
// threads can run kernels at once (a few job slots, each with its buffers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::gpu {

// The GPU is usable: a Vulkan device was found and set up (first call sets up),
// and it hasn't been switched off (setEnabled / STRATA_GPU=0).
bool available();
// The GPU has 64-bit floats (kernels that need them check this).
bool hasFloat64();
// What the GPU is ("NVIDIA GeForce RTX 4090, Vulkan 1.3"), or why there isn't one.
std::string status();
// The preference: off keeps everything on the CPU.
void setEnabled(bool on);
bool enabled();
// This build has the GPU code (false: built without glslangValidator, so the
// preference can't be switched on and isn't saved).
bool built();

struct In {
    const void* data;
    size_t bytes;
};
struct Out {
    void* data;
    size_t bytes;
};

// Run `kernel` over gx * gy * gz work groups. False (nothing written) when the
// GPU isn't available or the call failed: the caller does the CPU version.
bool run(const char* kernel, const std::vector<In>& in, const std::vector<Out>& out, const void* push, size_t pushBytes,
         uint32_t gx, uint32_t gy, uint32_t gz = 1);

// Several dispatches of one kernel over the same buffers, in one submission (each sees what the
// one before wrote): for iterative solvers, without a round trip per step. A buffer is uploaded
// first when `in` is set and read back at the end when `out` is set (both: the same memory may
// be both); one with neither is GPU scratch, its contents undefined until a dispatch writes it.
class Resident;
using ResidentPtr = std::shared_ptr<Resident>;
struct Buffer {
    const void* in = nullptr;
    void* out = nullptr;
    size_t bytes = 0;
    // GPU-resident frames (below): the buffer's first bytes come from this one, copied on the card,
    // instead of being uploaded from `in`.
    const Resident* from = nullptr;
    // When set, the result stays on the card in a new Resident put here, and nothing is read back:
    // `out` is where its pixels go when someone wants them on the CPU (Resident::host).
    ResidentPtr* keep = nullptr;
};
struct Dispatch {
    unsigned char push[128] = {};
    uint32_t gx = 1, gy = 1, gz = 1;
};
bool runSequence(const char* kernel, const std::vector<Buffer>& buffers, const std::vector<Dispatch>& dispatches);

// GPU-resident frames. A GPU node's output can stay on the card (Buffer::keep), so the next GPU node
// takes it from there (Buffer::from) instead of the CPU reading it back and uploading it again: a
// chain of GPU nodes moves its pixels across once each way, not once per node. The pixels reach the
// CPU only when something there asks (host()). Residents count against the GPU budget; when there
// are too many, the oldest go back to the CPU (spill) and their GPU memory is freed. Off with
// STRATA_GPU_RESIDENT=0.
class Resident {
public:
    ~Resident();
    // Its pixels are in the CPU copy (downloaded now if they weren't); false: the GPU failed, and the
    // CPU copy is unchanged.
    bool host();
    bool onHost() const;
    size_t bytes() const { return bytes_; }
    // The CPU copy is going away (its image is): never write there.
    void detach();

    struct Impl;
    Impl* impl = nullptr;  // (Gpu.cpp)
    size_t bytes_ = 0;
};
bool residentEnabled();
void setResident(bool on);
bool residentSetting();  // (what setResident / STRATA_GPU_RESIDENT asked for, GPU or not)  // (tests: STRATA_GPU_RESIDENT=0 turns it off for good)
// The GPU memory budget, in bytes (STRATA_GPU_BUDGET_MB); returns the old one. For tests.
size_t setBudget(size_t bytes);
// Give back the GPU memory nothing is using right now: frames kept on the card go to the CPU, buffers kept
// for reuse are freed. Called when an ML job starts, which needs the room more (#235).
void releaseMemory();

// Counters, for tests and the status line.
struct Stats {
    uint64_t runs = 0, failures = 0;
    uint64_t uploadBytes = 0, downloadBytes = 0;  // across the bus (residents' copies on the card don't count)
    uint64_t residents = 0, residentBytes = 0, spills = 0;
};
Stats stats();
std::string transferSummary();  // "N frames kept on the card (X MB), Y sent back; Z MB up, W MB down so far"
// GPU memory in use and allowed ("" without a GPU): for the Performance panel. The slots keep to the
// budget (a quarter of the card, at most 2 GB; STRATA_GPU_BUDGET_MB) and, where the driver tells
// (VK_EXT_memory_budget), to what the card has free right now; a job that doesn't fit goes to the CPU.
std::string memoryStatus();

// CPU or GPU, for jobs that only sometimes pay for the trip to the card: cheap per-pixel maths on a
// tile (Grade, Merge, ...), where uploading and reading back can cost more than the sums. Each kind of
// job is timed both ways at first; after that it goes to the side that was faster per element, and
// now and then tries the other again (tile sizes, the comp and the machine's load change).
// STRATA_GPU_ROUTE=gpu / cpu (or setRoute) forces one side, for tests and benchmarks.
enum class RouteMode { Auto, Gpu, Cpu };
void setRoute(RouteMode m);
RouteMode route();

class Routed {
public:
    // `name`: the kind of job (a string literal: it's kept); `variant`: what makes its cost differ
    // (a gamma or not, the merge operation, ...); `work`: the elements (pixels x channels).
    Routed(const char* name, uint64_t variant, size_t work);
    ~Routed();
    Routed(const Routed&) = delete;
    Routed& operator=(const Routed&) = delete;
    // Try the GPU for this one? (False when there's no GPU.)
    bool gpu() const { return gpu_; }
    // The job ran: on the GPU (true), or on the CPU (after gpu() said no, or the GPU call failed:
    // then it isn't timed, the failed attempt is in the time).
    void done(bool onGpu);

private:
    const char* name_;
    uint64_t variant_;
    size_t work_;
    bool gpu_ = false;
    bool probe_ = false;  // one of the first timed jobs (only one runs at a time on each side)
    bool verdict_ = false;  // this job decided the tile's TileVerdict
    double t0_ = 0;
};

// What the router has learnt: one line per kind of job, e.g. "grade/1: GPU 0.21 ms, CPU 2.3 ms
// a tile (GPU 11x), 412 jobs on the GPU, 3 on the CPU". For the Performance panel and gpu-bench.
std::vector<std::string> routeSummary();

// Big tiles for GPU nodes. Every GPU job pays a fixed cost (a submission, a wait, the copies), so
// 256-px tiles left a 4090 spending 90-140 ms a node on that and under 1 ms on the maths. A node that
// sends its work to the GPU renders in tiles this size instead (core/Engine: Engine::tileFor), and
// goes back to the usual size when its work stays on the CPU. STRATA_GPU_TILE=<px> sets it (default
// 1024; 0 = off). 0 when there's no GPU or routing is forced to the CPU.
int tileSize();
// What the router said about the first job of the tile this thread is rendering: whether there was
// a routed job at all, and whether that kind of job should get big tiles (it isn't known to be
// faster on the CPU at that size, and the GPU hasn't been failing it). The engine resets it before
// a tile renders and reads it after (one per thread; a tile rendered inside another keeps its own).
struct TileVerdict {
    bool bigTile = false;  // set by the engine: the tile is a big one (its jobs are timed apart from small tiles')
    bool routed = false;
    bool big = false;
    bool onCard = false;  // the tile's routed job read a frame still on the GPU (kOnCard)
};
// Or'ed into a Routed variant when the job's main input is still on the GPU (gpu::Resident): there
// the GPU side skips the upload and the CPU side pays the readback, so it's timed apart.
constexpr uint64_t kOnCard = 1ull << 62;
TileVerdict& tileVerdict();
void resetRoutes();
// What the router has learnt, kept aside and put back: gpu-bench forces jobs onto each side and
// times a synthetic plate, which isn't what the comp's own jobs should be routed by (#225).
struct RouteState;
std::shared_ptr<RouteState> saveRoutes();
void restoreRoutes(const std::shared_ptr<RouteState>& state);
// Jobs of this kind that ran on the GPU so far (tests).
uint64_t routedGpuJobs(const std::string& name);

}  // namespace strata::gpu
