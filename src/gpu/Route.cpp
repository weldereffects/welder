// The CPU / GPU router (Gpu.h): times each kind of job both ways and sends it where it was faster.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "Gpu.h"

namespace strata::gpu {

namespace {

RouteMode fromEnv() {
    const char* e = std::getenv("STRATA_GPU_ROUTE");
    if (e && std::strcmp(e, "gpu") == 0) return RouteMode::Gpu;
    if (e && std::strcmp(e, "cpu") == 0) return RouteMode::Cpu;
    return RouteMode::Auto;
}
std::atomic<int> gMode{(int)fromEnv()};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Entry {
    double rate[2] = {0, 0};  // seconds per element: CPU, GPU (a running average)
    int samples[2] = {0, 0};
    bool warm = false;        // the first GPU job (it builds the pipeline) isn't timed
    uint64_t calls = 0, jobs[2] = {0, 0};
    double work = 0;          // elements per job, averaged (for the summary)
    int probing[2] = {0, 0};  // timed first jobs still running on each side (one at a time)
    int gpuFails = 0;         // GPU calls that failed (the job fell back to the CPU)
};

std::mutex gM;
std::map<std::pair<std::string, uint64_t>, Entry> gRoutes;

constexpr size_t kMinWork = 4096;  // smaller jobs: always the CPU
constexpr int kProbes = 2;         // timed jobs on each side before choosing
constexpr uint64_t kRecheck = 32;  // then one in this many goes to the slower side
// Jobs from big tiles are timed apart from small tiles' (a big tile pays the GPU's fixed cost once
// for 16 small ones): the same kind of job, this bit set in its variant.
constexpr uint64_t kBigBit = 1ull << 63;
constexpr double kBigMargin = 2.5;  // how much faster per job the GPU must be to keep big tiles

thread_local TileVerdict t_verdict;

int tileFromEnv() {
    if (const char* e = std::getenv("STRATA_GPU_TILE")) return std::max(0, std::atoi(e));
    return 1024;
}
const int gTile = tileFromEnv();

// Should this kind of job get big tiles? (With gM held.) Not when the CPU was faster for it in big
// tiles, nor when the GPU keeps failing it (a job too big for the GPU memory budget, say).
bool bigOk(const char* name, uint64_t variant) {
    const RouteMode m = route();
    if (m == RouteMode::Cpu || gTile <= 0 || !available()) return false;
    if (m == RouteMode::Gpu) return true;
    auto it = gRoutes.find({name, variant | kBigBit});
    if (it == gRoutes.end()) return true;
    const Entry& e = it->second;
    if (e.gpuFails >= 2 && e.gpuFails * 4 > (int)e.jobs[1]) return false;
    // The GPU has to be clearly faster per job: a big tile runs on one thread, while in small tiles
    // the CPU spreads the same work over every core (a 4090 blur was 1.7x faster per big tile on the
    // GPU, and still 34% slower for the frame than small CPU tiles).
    if (e.warm && e.samples[0] >= kProbes && e.samples[1] >= kProbes && e.rate[0] < e.rate[1] * kBigMargin) return false;
    return true;
}

}  // namespace

void setRoute(RouteMode m) { gMode = (int)m; }
RouteMode route() { return (RouteMode)gMode.load(); }

int tileSize() {
    if (gTile <= 0 || route() == RouteMode::Cpu || !available()) return 0;
    return gTile;
}

TileVerdict& tileVerdict() { return t_verdict; }

Routed::Routed(const char* name, uint64_t variant, size_t work) : name_(name), variant_(variant), work_(work) {
    t0_ = now();
    if (t_verdict.bigTile) variant_ |= kBigBit;
    variant = variant_;
    if (!t_verdict.routed) {  // the tile's first routed job speaks for the tile
        t_verdict.routed = true;
        verdict_ = true;
        std::lock_guard<std::mutex> l(gM);
        t_verdict.big = bigOk(name, variant & ~kBigBit);
        t_verdict.onCard = (variant & kOnCard) != 0;
    }
    const RouteMode m = route();
    if (m == RouteMode::Cpu || !available()) return;
    if (m == RouteMode::Gpu) {
        gpu_ = true;
        return;
    }
    if (work < kMinWork) return;
    std::lock_guard<std::mutex> l(gM);
    Entry& e = gRoutes[{name, variant}];
    const uint64_t k = e.calls++;
    if (!e.warm || e.samples[1] < kProbes || e.samples[0] < kProbes) {
        // Still learning. One timed job at a time on each side: with 18 render threads starting
        // together, every thread used to take the GPU before the first GPU time was in, so a kind of
        // job 18x slower there ran a few dozen tiles on it each time. Meanwhile jobs take the CPU
        // (never slower than having no GPU).
        const bool needGpu = !e.warm || e.samples[1] < kProbes;
        if (needGpu && e.probing[1] == 0) gpu_ = true;
        probe_ = gpu_ ? e.probing[1] == 0 : e.probing[0] == 0;
        if (probe_) e.probing[gpu_ ? 1 : 0]++;
        return;
    }
    const bool faster = e.rate[1] < e.rate[0];
    // The further behind the slower side is, the less often it is tried again: a GPU 18x slower than
    // the CPU, tried 1 job in 32, made auto 5-15% slower than the CPU alone (RTX 4090 gpu-bench).
    // Within 2x: 1 in 32; 4x: 1 in 128; 8x: 1 in 512; 16x or more: 1 in 2048.
    const double lo = std::min(e.rate[0], e.rate[1]), hi = std::max(e.rate[0], e.rate[1]);
    const double gap = lo > 0 ? hi / lo : 64.0;
    const uint64_t every = gap < 2 ? kRecheck : kRecheck * (uint64_t)std::clamp(gap * gap / 4, 1.0, 64.0);
    gpu_ = (k % every == every - 1) ? !faster : faster;
}

Routed::~Routed() {
    if (!probe_) return;  // (done() releases a probe; this covers a job that threw)
    std::lock_guard<std::mutex> l(gM);
    Entry& e = gRoutes[{name_, variant_}];
    int& p = e.probing[gpu_ ? 1 : 0];
    if (p > 0) --p;
}

void Routed::done(bool onGpu) {
    const double dt = now() - t0_;
    if (work_ < kMinWork && route() == RouteMode::Auto) return;
    std::lock_guard<std::mutex> l(gM);
    Entry& e = gRoutes[{name_, variant_}];
    if (probe_) {
        int& p = e.probing[gpu_ ? 1 : 0];
        if (p > 0) --p;
        probe_ = false;
    }
    const int side = onGpu ? 1 : 0;
    if (gpu_ && !onGpu) {
        e.gpuFails++;
        if (verdict_ && (variant_ & kBigBit)) t_verdict.big = false;  // too much for the GPU: small tiles again
    }
    e.jobs[side]++;
    e.work += ((double)work_ - e.work) / (double)(e.jobs[0] + e.jobs[1]);
    if (!onGpu && gpu_) return;  // a GPU failure fell back: not a fair CPU time
    if (onGpu && !e.warm) {
        e.warm = true;
        return;
    }
    const double r = dt / (double)std::max<size_t>(work_, 1);
    e.rate[side] = e.samples[side] == 0 ? r : e.rate[side] * 0.75 + r * 0.25;
    e.samples[side]++;
}

std::vector<std::string> routeSummary() {
    std::lock_guard<std::mutex> l(gM);
    std::vector<std::string> r;
    for (auto& [key, e] : gRoutes) {
        if (e.jobs[0] + e.jobs[1] == 0) continue;
        char b[256];
        auto ms = [&](int s) { return e.rate[s] * e.work * 1e3; };
        const bool bigT = (key.second & kBigBit) != 0;
        const bool onC = (key.second & kOnCard) != 0;
        const std::string nm = key.first + (bigT ? " (big tiles)" : "") + (onC ? " (input on the GPU)" : "");
        const unsigned long long var = (unsigned long long)(key.second & ~(kBigBit | kOnCard));
        if (e.samples[0] && e.samples[1])
            std::snprintf(b, sizeof b, "%s/%llu: GPU %.2f ms, CPU %.2f ms a job (GPU %.1fx); %llu on the GPU, %llu on the CPU", nm.c_str(),
                          var, ms(1), ms(0), e.rate[1] > 0 ? e.rate[0] / e.rate[1] : 0.0,
                          (unsigned long long)e.jobs[1], (unsigned long long)e.jobs[0]);
        else
            std::snprintf(b, sizeof b, "%s/%llu: %llu on the GPU, %llu on the CPU", nm.c_str(), var,
                          (unsigned long long)e.jobs[1], (unsigned long long)e.jobs[0]);
        r.push_back(b);
    }
    return r;
}

uint64_t routedGpuJobs(const std::string& name) {
    std::lock_guard<std::mutex> l(gM);
    uint64_t n = 0;
    for (auto& [key, e] : gRoutes)
        if (key.first == name) n += e.jobs[1];
    return n;
}

void resetRoutes() {
    std::lock_guard<std::mutex> l(gM);
    gRoutes.clear();
}

struct RouteState {
    std::map<std::pair<std::string, uint64_t>, Entry> routes;
};

std::shared_ptr<RouteState> saveRoutes() {
    std::lock_guard<std::mutex> l(gM);
    auto s = std::make_shared<RouteState>();
    s->routes = gRoutes;
    for (auto& [k, e] : s->routes) e.probing[0] = e.probing[1] = 0;  // (no job of the old map is still running when it's back)
    return s;
}

void restoreRoutes(const std::shared_ptr<RouteState>& state) {
    if (!state) return;
    std::lock_guard<std::mutex> l(gM);
    gRoutes = state->routes;
}

}  // namespace strata::gpu
