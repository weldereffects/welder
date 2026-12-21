// One memory budget for every cache in the process.
//
// Each cache used to keep to its own limit: the engines' tile caches, the large-request images, each
// Read node's decoded files (a tenth of RAM each), the viewer's frames, the GPU's staging buffers. Alone
// each was sensible; together, with a few Reads and a playback cache, they could pass the RAM the
// machine has, and Windows then pages everything out (#210). Now each registers here as a Pool, and
// check() - called as they grow, at most a few times a second - keeps the total within the budget and
// some RAM free for everything else, asking the pools that are cheapest to fill again first.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::memory {

// What a pool costs to fill again, which decides who gives memory back first.
enum class Refill {
    Cheap = 0,    // copies of what other caches hold (assembled images), idle GPU buffers
    Decode = 1,   // decoded files: read and decoded again
    Render = 2,   // rendered tiles: rendered again
    Shown = 3,    // what the viewer plays back: the user sees it go
};

// A cache's entry in the registry. Declare it as the owner's last member, so that it is gone (and no
// check can call it any more: the destructor waits for one in progress) before what it reports on.
class Pool {
public:
    // bytes: what it holds now (called often, keep it cheap). trim: give back about `want` bytes,
    // least useful first, returning what was freed; it must not call check().
    Pool(std::string name, Refill refill, std::function<size_t()> bytes, std::function<size_t(size_t want)> trim);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    const std::string& name() const { return name_; }
    Refill refill() const { return refill_; }
    size_t bytes() const { return bytes_(); }
    size_t trim(size_t want) const { return trim_(want); }

private:
    std::string name_;
    Refill refill_;
    std::function<size_t()> bytes_;
    std::function<size_t(size_t)> trim_;
};

// The most the pools may hold together: STRATA_RAM_BUDGET_MB, else 75% of the installed RAM (at least 2 GB);
// what really protects the machine is keepFree().
size_t budget();
void setBudget(size_t bytes);  // (0: back to the default)
// RAM to leave free for other programs and new allocations: STRATA_RAM_KEEP_FREE_MB, else 3 GB
// (15% of RAM on small machines).
size_t keepFree();

// Over budget, or short of free RAM: trim the pools (cheapest to refill first) until it isn't.
// Rate-limited (`force` skips that); safe from any thread, as long as no pool lock is held.
// Returns the bytes freed.
size_t check(bool force = false);

// Bytes all pools hold, and one line per pool for the Performance panel.
size_t total();
std::vector<std::string> summary();

// Counters (tests and the panel).
struct Stats {
    uint64_t checks = 0, trims = 0;
    size_t trimmedBytes = 0;
};
Stats stats();

}  // namespace strata::memory
