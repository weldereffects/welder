// Tiled, multithreaded, cached render engine.
#pragma once

#include <memory>
#include <string>

#include <vector>

#include <thread>

#include <set>

#include <atomic>
#include <cstdint>
#include <future>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>

#include "Memory.h"
#include "Node.h"

namespace strata {

struct CacheStats {
    size_t bytes = 0;
    size_t budget = 0;
    size_t entries = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
};

// Tile cache with a hard byte budget, keyed by (node hash, tile x, tile y).
// Eviction is GreedyDual-Size: a tile's priority is L + cost / size, where cost
// is what it took to make (its render plus the cached inputs it reused); the
// lowest goes first and L rises to it, so untouched tiles age out. Unlike LRU,
// a 4K pass through a deep comp doesn't flush the costly tiles near the output
// in favour of cheap ones upstream.
class TileCache {
public:
    struct Key {
        uint64_t hash;
        int tx, ty;
        bool operator==(const Key& o) const { return hash == o.hash && tx == o.tx && ty == o.ty; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            return (size_t)hashCombine(hashCombine(k.hash, (uint64_t)(uint32_t)k.tx), (uint64_t)(uint32_t)k.ty);
        }
    };

    explicit TileCache(size_t budgetBytes) { stats_.budget = budgetBytes; }

    ImagePtr get(const Key& k, double* costMs = nullptr);
    bool contains(const Key& k);  // without counting a hit or touching its priority
    void put(const Key& k, ImagePtr img, double costMs = 1.0);
    void clear();
    void setBudget(size_t bytes);  // evicts down to it
    CacheStats stats();
    size_t bytes();
    // Give back about `want` bytes, the least valuable tiles first (memory::check); returns what went.
    size_t trim(size_t want);
    // A render going through frames calls this after each: tiles that neither this frame nor the one before
    // used go, the least valuable first, until at most `keep` bytes are left (0: a quarter of the budget, up to
    // 2 GB, so a loop's frames can still be there). Without it a long render fills the whole budget with frames
    // it never looks at again. Returns the bytes freed.
    size_t frameDone(size_t keep = 0);

private:
    void putLocked(const Key& k, ImagePtr img, double costMs);
    struct Entry {
        ImagePtr img;
        double cost = 0;
        unsigned used = 0;  // the frame (frames_) that made it or last asked for it
        std::multimap<double, Key>::iterator pos;
    };
    double priority(const Entry& e) const;
    std::mutex m_;
    double L_ = 0;
    unsigned frames_ = 0;
    std::multimap<double, Key> order_;  // lowest priority first
    std::unordered_map<Key, Entry, KeyHash> map_;
    CacheStats stats_;
};

struct EngineOptions {
    size_t cacheBytes = size_t(2) << 30;  // 2 GiB
    int tileSize = 256;
    int threads = 0;  // 0 = hardware concurrency
    bool profile = false;  // time each node (profile()): for a render's report
    bool finalRender = false;  // a render (Write / command line / farm), not the editor's viewer: Precomps read their network copy
};

class Engine {
public:
    // The engine driving the current thread's render (set by request/renderRegion).
    // Lets plugin hosts reach the engine from callbacks that carry no context.
    static Engine* current();

    explicit Engine(EngineOptions opts = {});

    // Pull an image covering exactly `box` (zero outside the node's dod).
    ImagePtr request(Node* n, double frame, const Box& box);

    // Render a region of a node using all worker threads (top-level entry point).
    // `only`: just these channels are kept (0 where the node has none), which in a stream with many
    // layers saves holding a whole frame of all of them for the three a node looks at.
    ImagePtr renderRegion(Node* n, double frame, const Box& box, const ChannelSet& only = {});

    // Deep samples covering exactly `box` (none outside the node's dod). A flat node's pixels
    // come back as one sample each (deepFromFlat). Deep tiles have their own cache.
    DeepPtr requestDeep(Node* n, double frame, const Box& box);
    // The same, with the tiles rendered on all worker threads (a Write with deep on).
    DeepPtr renderDeepRegion(Node* n, double frame, const Box& box);
    // What requestDeep's images hold, following bypasses, groups and pass-throughs.
    ChannelSet deepChannels(Node* n, double frame);
    // n gives deep samples of its own (not a flat image made deep): DepthDefocus uses them.
    bool isDeepSource(Node* n, double frame);
    // Every tile of `box` is in the RAM cache (renderRegion would be quick).
    bool isCached(Node* n, double frame, const Box& box);

    // Memoized graph queries.
    Box dod(Node* n, double frame);
    ChannelSet channels(Node* n, double frame);
    uint64_t hash(Node* n, double frame);

    // Only `layer` of these nodes is looked at (the viewer): layers nothing on the way there reads are
    // left out from the Reads on, so they aren't decoded, processed or cached. What's shown doesn't
    // change. Does nothing in a graph with few layers, so there a switch of layer needs no render.
    // Part of the hashes where something is left out. Set it only between renders; {} ends it.
    void focus(const std::vector<Node*>& roots, const std::string& layer, double frame);
    // Something is left out in n or before it.
    bool lean(Node* n, double frame);
    // The channels of n that are right to show for the focus: all of them when nothing is left out.
    ChannelSet shownChannels(Node* n, double frame);
    static constexpr int kFewChannels = 16;  // a Read with no more than this keeps them all

    void clearMemo();
    // The graph changed (an edit, undo, a script opened): every engine's memo of bboxes,
    // channels and hashes is dropped before its next query. Without it an engine that didn't
    // see the edit keeps the old hashes and serves the old version's tiles as current.
    static void graphChanged();
    // Drop the shared large-request images (with the tile cache, when files changed).
    void clearAssembled();

    // Render scale (proxy): 1 = full resolution, 0.5 = half, ... Nodes read it
    // through scale() and scale their spatial parameters; the format, bboxes and
    // pixel coordinates are all in scaled pixels. Part of every cache key, so
    // tiles at different scales live side by side. Set it only between renders.
    void setScale(double s) { scale_ = s > 0 ? s : 1.0; }
    double scale() const { return scale_; }

    // Cooperative cancellation: renders in flight throw RenderCancelled at the
    // next tile. Call resetCancel() before starting new work.
    void cancel() { cancel_ = true; }
    void resetCancel() { cancel_ = false; }
    bool cancelled() const { return cancel_; }
    // Something whole a node made for this render (a frame every tile is cut from): kept until the
    // render is over, whatever else lets go of it. No-op outside renderRegion.
    void keepForRender(const void* owner, std::shared_ptr<const void> what);
    // Inside a node's own loops (a row at a time): stop now if this thread's render was cancelled,
    // so an edit never waits for a slow tile to finish. Does nothing off the engine's threads.
    static void cancelPoint() {
        if (Engine* e = current(); e && e->cancel_.load(std::memory_order_relaxed)) throw RenderCancelled();
    }
    CacheStats cacheStats() { return cache_.stats(); }
    TileCache& cache() { return cache_; }
    int threads() const { return threads_; }
    // With EngineOptions::profile: each node's own render time (ms, not counting its inputs), most first,
    // and how many threads rendered tiles.
    struct NodeTime {
        std::string node;
        double ms = 0;
        int tiles = 0;
    };
    std::vector<NodeTime> profile();
    int profileThreads();  // the most tiles rendering at the same moment
    // Profiling switched on and off while running (the editor's Performance panel), and its
    // totals cleared (per render).
    void setProfile(bool on) { profile_ = on; }
    bool profiling() const { return profile_; }
    void resetProfile();
    // A new tile cache budget (evicting down to it), e.g. after running short of memory.
    void setCacheBudget(size_t bytes);
    int tileSize() const { return tile_; }
    // The tile size n renders in: tileSize(), or a big tile (gpu::tileSize, a multiple of tileSize())
    // for a node whose work goes to the GPU (Node::gpuTileCandidate).
    int tileFor(Node* n, double frame);
    bool finalRender() const { return finalRender_; }

private:
    static constexpr size_t kKeptPerNode = 6;  // of one node's (a temporal node after it reads several frames)
    std::atomic<int> rendering_{0};            // renderRegion calls running (they nest)
    std::mutex keptM_;
    std::map<const void*, std::list<std::shared_ptr<const void>>> kept_;
    DeepPtr deepTile(Node* n, double frame, uint64_t h, int tx, int ty, const Box& dodBox);
    // the node requestDeep really asks (after bypasses, groups, pass-throughs); null = nothing
    Node* deepTarget(Node* n, double& frame);
    struct DeepEntry {
        DeepPtr img;
        std::list<TileCache::Key>::iterator pos;
    };
    std::mutex deepM_;
    std::list<TileCache::Key> deepOrder_;  // most recent first
    std::unordered_map<TileCache::Key, DeepEntry, TileCache::KeyHash> deepCache_;
    size_t deepBytes_ = 0;

    // wait = false: nullptr when another thread is rendering the tile right now. ts: the node's tile
    // size (tileFor), h: its hash (tileKey puts the size in).
    ImagePtr tile(Node* n, double frame, uint64_t h, int tx, int ty, const Box& dodBox, bool wait, int ts);
    uint64_t tileKey(uint64_t h, int ts) const { return ts == tile_ ? h : hashCombine(h, 0xb16'0000ULL + (uint64_t)ts); }
    // Before a big tile renders: its inputs' tiles, on helper threads (one thread would otherwise
    // render them one after another while the threads that want the big tile wait for it).
    void prefetchInputs(Node* n, double frame, const Box& region);
    ImagePtr fromOtherGrid(Node* n, uint64_t h, int tx, int ty, const Box& dodBox, int ts);

    TileCache cache_;
    std::atomic<bool> profile_{false};
    bool finalRender_ = false;
    std::mutex profM_;
    std::map<std::string, std::pair<double, int>> prof_;
    std::atomic<int> active_{0}, peak_{0};
    std::atomic<bool> cancel_{false};
    double scale_ = 1.0;
    int tile_;
    int threads_;

    struct MemoKey {
        const Node* n;
        double f;
        double s;
        bool operator<(const MemoKey& o) const {
            if (n != o.n) return n < o.n;
            if (f != o.f) return f < o.f;
            return s < o.s;
        }
    };
    std::mutex memoM_;
    uint64_t memoGen_ = 0;  // the graph generation the memo is from (guarded by memoM_)
    void checkMemoGen();     // with memoM_ held
    std::map<MemoKey, Box> dodMemo_;
    std::map<MemoKey, ChannelSet> chanMemo_;
    std::map<MemoKey, uint64_t> hashMemo_;

    std::map<MemoKey, bool> leanMemo_;

    // focus(): what each node has to deliver (needOut) and gets (needIn). Empty: everything.
    struct Needs {
        LayerNeed out, in;
        bool operator==(const Needs& o) const = default;
    };
    std::map<const Node*, Needs> needs_;
    std::string focusLayer_;
    std::vector<Node*> focusRoots_;
    uint64_t focusGen_ = 0;
    const LayerNeed* needOf(const Node* n) const;  // of the picture it makes; null: every layer

    std::mutex inflightM_;
    std::unordered_map<TileCache::Key, std::shared_future<ImagePtr>, TileCache::KeyHash> inflight_;

    // Large requests (many tiles: a warp or an analysis reading its whole input)
    // assembled once and shared by every tile that asks, instead of copied per tile.
    struct Assembled {
        uint64_t h;
        Box box;
        ImagePtr img;
    };
    std::mutex asmM_;
    std::list<Assembled> asm_;  // most recent first
    size_t asmBytes_ = 0, asmBudget_ = 0;
    ImagePtr findAssembled(uint64_t h, const Box& box);
    ImagePtr keepAssembled(uint64_t h, const Box& box, ImagePtr img);
    size_t assembledBytes();  // the shared large-request images and the deep tiles
    size_t trimAssembled(size_t want);

    // In the process's memory budget (core/Memory.h); last, so they go first.
    memory::Pool tilePool_;
    memory::Pool asmPool_;
};

}  // namespace strata
