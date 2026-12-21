#include "Memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "Platform.h"

namespace strata::memory {

namespace {

std::mutex& regM() {
    static auto* m = new std::mutex();  // never destroyed: pools in static objects unregister late
    return *m;
}
std::vector<Pool*>& pools() {
    static auto* v = new std::vector<Pool*>();
    return *v;
}
std::mutex trimM;  // one check at a time does the trimming
std::atomic<size_t> gBudget{0};
std::atomic<int64_t> gLastCheck{0};
std::atomic<uint64_t> gChecks{0}, gTrims{0};
std::atomic<size_t> gTrimmed{0};

size_t envMB(const char* name) {
    if (const char* e = std::getenv(name)) {
        const long v = std::atol(e);
        if (v > 0) return (size_t)v << 20;
    }
    return 0;
}

size_t defaultBudget() {
    static const size_t b = [] {
        if (size_t e = envMB("STRATA_RAM_BUDGET_MB")) return e;
        return (size_t)(std::max(2.0, platform::physicalRamGB() * 0.75) * (1u << 30));
    }();
    return b;
}

int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

Pool::Pool(std::string name, Refill refill, std::function<size_t()> bytes, std::function<size_t(size_t)> trim)
    : name_(std::move(name)), refill_(refill), bytes_(std::move(bytes)), trim_(std::move(trim)) {
    std::lock_guard<std::mutex> l(regM());
    pools().push_back(this);
}

Pool::~Pool() {
    std::lock_guard<std::mutex> l(regM());
    auto& v = pools();
    v.erase(std::remove(v.begin(), v.end(), this), v.end());
}

size_t budget() {
    const size_t b = gBudget.load();
    return b ? b : defaultBudget();
}
void setBudget(size_t bytes) { gBudget = bytes; }

size_t keepFree() {
    static const size_t k = [] {
        if (size_t e = envMB("STRATA_RAM_KEEP_FREE_MB")) return e;
        return (size_t)(std::min(3.0, platform::physicalRamGB() * 0.15) * (1u << 30));
    }();
    return k;
}

size_t total() {
    std::lock_guard<std::mutex> l(regM());
    size_t t = 0;
    for (Pool* p : pools()) t += p->bytes();
    return t;
}

size_t check(bool force) {
    const int64_t now = nowMs();
    if (!force) {  // a few times a second at most: the free-RAM query isn't free
        int64_t last = gLastCheck.load();
        if (now - last < 200 || !gLastCheck.compare_exchange_strong(last, now)) return 0;
    } else
        gLastCheck = now;
    std::unique_lock<std::mutex> tl(trimM, std::try_to_lock);
    if (!tl) return 0;  // another thread is trimming
    ++gChecks;
    std::lock_guard<std::mutex> l(regM());  // (pools can't go away meanwhile)
    size_t held = 0;
    for (Pool* p : pools()) held += p->bytes();
    const double freeB = platform::availableRamGB() * (double)(1u << 30);
    size_t want = held > budget() ? held - budget() : 0;
    if (freeB < (double)keepFree()) want = std::max(want, (size_t)((double)keepFree() - freeB));
    if (want == 0) return 0;
    // cheapest to fill again first; among equals, the biggest
    std::vector<Pool*> order = pools();
    std::stable_sort(order.begin(), order.end(), [](Pool* a, Pool* b) {
        if (a->refill() != b->refill()) return a->refill() < b->refill();
        return a->bytes() > b->bytes();
    });
    size_t freed = 0;
    for (Pool* p : order) {
        if (freed >= want) break;
        if (p->bytes() == 0) continue;
        const size_t f = p->trim(want - freed);
        if (f) {
            ++gTrims;
            freed += f;
        }
    }
    gTrimmed += freed;
    if (std::getenv("STRATA_DEBUG_MEMORY"))
        std::fprintf(stderr, "memory: %zu MB held (budget %zu MB), %.0f MB free (keep %zu MB): freed %zu MB of %zu MB\n", held >> 20,
                     budget() >> 20, freeB / (1 << 20), keepFree() >> 20, freed >> 20, want >> 20);
    return freed;
}

std::vector<std::string> summary() {
    std::lock_guard<std::mutex> l(regM());
    // pools of the same name (every Read, every engine) on one line
    std::vector<std::pair<std::string, std::pair<size_t, int>>> rows;
    size_t t = 0;
    for (Pool* p : pools()) {
        const size_t b = p->bytes();
        t += b;
        auto it = std::find_if(rows.begin(), rows.end(), [&](auto& r) { return r.first == p->name(); });
        if (it == rows.end()) rows.push_back({p->name(), {b, 1}});
        else {
            it->second.first += b;
            it->second.second++;
        }
    }
    std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
    std::vector<std::string> r;
    char b[256];
    std::snprintf(b, sizeof b, "caches: %.0f MB of %.0f MB budget; %.0f MB RAM free (keeping %.0f MB)", t / 1048576.0, budget() / 1048576.0,
                  platform::availableRamGB() * 1024, keepFree() / 1048576.0);
    r.push_back(b);
    for (auto& [name, v] : rows) {
        if (v.second > 1) std::snprintf(b, sizeof b, "  %s (%d): %.0f MB", name.c_str(), v.second, v.first / 1048576.0);
        else std::snprintf(b, sizeof b, "  %s: %.0f MB", name.c_str(), v.first / 1048576.0);
        r.push_back(b);
    }
    const Stats s = stats();
    if (s.trims) {
        std::snprintf(b, sizeof b, "  given back under pressure: %.0f MB in %llu trims", s.trimmedBytes / 1048576.0, (unsigned long long)s.trims);
        r.push_back(b);
    }
    return r;
}

Stats stats() { return {gChecks.load(), gTrims.load(), gTrimmed.load()}; }

}  // namespace strata::memory
