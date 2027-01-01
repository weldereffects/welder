#include "Engine.h"
#include "Memory.h"
#include "gpu/Gpu.h"
#include "Deep.h"

#include <optional>
#include "ThreadBudget.h"
#include "Expr.h"

#include "Comp.h"
#include "Layers.h"
#include "Schema.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>

namespace strata {

// ---------------------------------------------------------------- Node base

Box Node::dod(Engine& e, double frame) {
    Node* in = input(0);
    return in ? e.dod(in, inputTime(0, frame)) : Box();
}

ChannelSet Node::channels(Engine& e, double frame) {
    Node* in = input(0);
    return in ? e.channels(in, inputTime(0, frame)) : rgbaChannels();
}

Format Node::format(Engine& e, double frame) {
    Node* in = input(0);
    if (in) return in->format(e, inputTime(0, frame));
    return scaledFormat(comp ? comp->format : Format(), e.scale());
}

bool Node::timeDependent() const {
    if (params.flag("useLifetime", false)) return true;  // on at some frames, off at others
    for (auto& kv : knobInputs)  // driven knobs may change every frame (a noise, footage)
        if (kv.second) return true;
    if (expr::timeDependent(*this)) return true;  // expressions reading the frame or animated knobs
    for (auto& [k, v] : params.data.items()) {
        if (params::isAnimated(v)) return true;
        if (v.is_array())
            for (auto& e : v)
                if (params::isAnimated(e)) return true;
    }
    return false;
}

uint64_t Node::localHash(double frame) const {
    uint64_t h = hashString(type);
    if (comp) {  // nodes may default to the project format
        h = hashCombine(h, ((uint64_t)(uint32_t)comp->format.width << 32) | (uint32_t)comp->format.height);
        h = hashBytes(&comp->format.pixelAspect, sizeof(double), h);
        // the colour management changes what Read / Write / OCIO nodes produce
        h = hashString(comp->project.ocioConfig, h);
        h = hashString(comp->project.workingSpace, h);
        h = hashString(comp->project.integerSpace, h);
    }
    std::string dump = params.data.dump();
    h = hashString(dump, h);
    // what expressions evaluate to (they may read other nodes' knobs)
    if (dump.find("\"expr\"") != std::string::npos) h = expr::hashValues(*this, frame, h);
    if (timeDependent()) h = hashBytes(&frame, sizeof(frame), h);
    return h;
}

namespace {
thread_local bool t_allowResident = false;  // the next request may return an image still on the GPU
}

void imageToHost(const Image& img) {
    if (img.resident && !img.resident->host()) throw RenderError("the GPU couldn't give back a frame it held (it may have been reset)");
}

void Image::dropResident() {
    if (!resident) return;
    resident->detach();
    resident.reset();
}

// A picture without the layers nobody wants of the node that fetched it (LayerDrop::Through).
static ImagePtr onlyNeeded(const LayerNeed* need, ImagePtr img) {
    if (!need || !img) return img;
    ChannelSet c = need->keep(img->channels);
    if (c.size() == img->channels.size()) return img;
    auto out = std::make_shared<Image>(img->bounds, std::move(c));
    out->copyFrom(*img);
    return out;
}

ImagePtr RenderArgs::fetch(Node* in, const Box& box) const { return fetch(in, box, frame); }
ImagePtr RenderArgs::fetchResident(Node* in, const Box& box) const {
    if (view) return fetch(in, box);
    t_allowResident = true;
    try {
        ImagePtr r = engine.request(in, frame, box);
        t_allowResident = false;
        return onlyNeeded(need, r);
    } catch (...) {
        t_allowResident = false;
        throw;
    }
}
ImagePtr RenderArgs::fetch(Node* in, const Box& box, double atFrame) const {
    return seen(in, onlyNeeded(need, engine.request(in, atFrame, box)));
}

DeepPtr RenderArgs::fetchDeep(Node* in, const Box& box) const { return engine.requestDeep(in, frame, box); }
DeepPtr RenderArgs::fetchDeep(Node* in, const Box& box, double atFrame) const {
    return engine.requestDeep(in, atFrame, box);
}

ChannelSet Node::deepChannels(Engine& e, double frame) { return deepChannelsOf(e.channels(this, frame)); }

NodeRegistry& NodeRegistry::instance() {
    static NodeRegistry r;
    return r;
}

// Node types that were renamed: comps, scripts and clipboard text with the old names load as the new ones.
const std::string& renamedNodeType(const std::string& type) {
    static const std::map<std::string, std::string> renamed = {
        {"IBKColour", "PlateExtend"},   {"IBKGimme", "EdgeKey"},       {"OFlow", "FlowRetime"},
        {"ZDefocus", "DepthDefocus"},   {"VectorGenerator", "MotionVectors"}, {"CornerPin2D", "FourPoint"},
        {"Card3D", "Plane3D"},          {"ScanlineRender", "SceneRender"}, {"BumpBoss", "BumpLight"},
        {"KillOutline", "EdgeClean"},   {"TVIScale", "SmartUpscale"},  {"MinColor", "MatchMin"},
    };
    auto it = renamed.find(type);
    return it != renamed.end() ? it->second : type;
}

std::unique_ptr<Node> NodeRegistry::create(const std::string& type0) const {
    const std::string& type = renamedNodeType(type0);
    auto it = factories_.find(type);
    if (it == factories_.end()) return nullptr;
    auto n = it->second();
    n->type = type;
    return n;
}

std::vector<std::string> NodeRegistry::types() const {
    std::vector<std::string> r;
    for (auto& [k, v] : factories_) r.push_back(k);
    return r;
}

// ---------------------------------------------------------------- TileCache

double TileCache::priority(const Entry& e) const {
    double mb = std::max(1.0, (double)e.img->bytes()) / (1 << 20);
    return L_ + std::max(0.01, e.cost) / std::max(0.05, mb);
}

ImagePtr TileCache::get(const Key& k, double* costMs) {
    std::lock_guard<std::mutex> l(m_);
    auto it = map_.find(k);
    if (it == map_.end()) {
        ++stats_.misses;
        return nullptr;
    }
    Entry& e = it->second;
    order_.erase(e.pos);
    e.used = frames_;
    e.pos = order_.emplace(priority(e), k);  // used again: back to full value
    ++stats_.hits;
    if (costMs) *costMs = e.cost;
    return e.img;
}

bool TileCache::contains(const Key& k) {
    std::lock_guard<std::mutex> l(m_);
    return map_.count(k) > 0;
}

void TileCache::put(const Key& k, ImagePtr img, double costMs) {
    putLocked(k, std::move(img), costMs);
    memory::check();  // (rate-limited) the process's caches together within the RAM budget
}

size_t TileCache::bytes() {
    std::lock_guard<std::mutex> l(m_);
    return stats_.bytes;
}

size_t TileCache::trim(size_t want) {
    std::lock_guard<std::mutex> l(m_);
    size_t freed = 0;
    while (freed < want && !order_.empty()) {  // the least valuable first, as eviction does
        auto low = order_.begin();
        L_ = low->first;
        auto it = map_.find(low->second);
        const size_t b = it->second.img->bytes();
        stats_.bytes -= b;
        freed += b;
        map_.erase(it);
        order_.erase(low);
        ++stats_.evictions;
    }
    stats_.entries = map_.size();
    return freed;
}

size_t TileCache::frameDone(size_t keep) {
    std::lock_guard<std::mutex> l(m_);
    if (!keep) keep = std::min(stats_.budget / 4, size_t(2) << 30);
    size_t freed = 0;
    for (auto o = order_.begin(); o != order_.end() && stats_.bytes > keep;) {
        auto it = map_.find(o->second);
        if (frames_ - it->second.used < 2) {
            ++o;
            continue;
        }
        const size_t b = it->second.img->bytes();
        stats_.bytes -= b;
        freed += b;
        map_.erase(it);
        o = order_.erase(o);
    }
    ++frames_;
    stats_.entries = map_.size();
    return freed;
}

void TileCache::putLocked(const Key& k, ImagePtr img, double costMs) {
    std::lock_guard<std::mutex> l(m_);
    if (map_.count(k)) return;
    size_t b = img->bytes();
    if (b > stats_.budget) return;  // never cache something larger than the whole budget
    Entry e;
    e.img = std::move(img);
    e.cost = costMs;
    e.used = frames_;
    e.pos = order_.emplace(priority(e), k);
    map_.emplace(k, std::move(e));
    stats_.bytes += b;
    while (stats_.bytes > stats_.budget && !order_.empty()) {
        auto low = order_.begin();
        L_ = low->first;
        auto it = map_.find(low->second);
        stats_.bytes -= it->second.img->bytes();
        map_.erase(it);
        order_.erase(low);
        ++stats_.evictions;
    }
    stats_.entries = map_.size();
}

void TileCache::setBudget(size_t bytes) {
    std::lock_guard<std::mutex> l(m_);
    stats_.budget = bytes;
    while (stats_.bytes > stats_.budget && !order_.empty()) {
        auto low = order_.begin();
        auto it = map_.find(low->second);
        stats_.bytes -= it->second.img->bytes();
        map_.erase(it);
        order_.erase(low);
        ++stats_.evictions;
    }
    stats_.entries = map_.size();
}

void TileCache::clear() {
    std::lock_guard<std::mutex> l(m_);
    order_.clear();
    map_.clear();
    L_ = 0;
    stats_.bytes = 0;
    stats_.entries = 0;
}

CacheStats TileCache::stats() {
    std::lock_guard<std::mutex> l(m_);
    stats_.entries = map_.size();
    return stats_;
}

// ---------------------------------------------------------------- Engine

static thread_local Engine* t_engine = nullptr;
Engine* Engine::current() { return t_engine; }

namespace {
struct EngineScope {
    Engine* prev;
    explicit EngineScope(Engine* e) : prev(t_engine) { t_engine = e; }
    ~EngineScope() { t_engine = prev; }
};
}  // namespace

Engine::Engine(EngineOptions o)
    : cache_(o.cacheBytes),
      tile_(o.tileSize),
      tilePool_("render tiles", memory::Refill::Render, [this] { return cache_.bytes(); }, [this](size_t w) { return cache_.trim(w); }),
      asmPool_("shared input images", memory::Refill::Cheap, [this] { return assembledBytes(); }, [this](size_t w) { return trimAssembled(w); }) {
    profile_ = o.profile;
    finalRender_ = o.finalRender;
    asmBudget_ = std::max(size_t(256) << 20, o.cacheBytes / 6);
    threads_ = o.threads > 0 ? o.threads : (int)std::max(1u, std::thread::hardware_concurrency());
}

namespace {
std::atomic<uint64_t> gGraphGen{1};
}

void Engine::graphChanged() { ++gGraphGen; }

void Engine::checkMemoGen() {
    const uint64_t g = gGraphGen.load();
    if (memoGen_ == g) return;
    dodMemo_.clear();
    chanMemo_.clear();
    hashMemo_.clear();
    leanMemo_.clear();
    memoGen_ = g;
}

void Engine::clearMemo() {
    std::lock_guard<std::mutex> l(memoM_);
    dodMemo_.clear();
    chanMemo_.clear();
    hashMemo_.clear();
    leanMemo_.clear();
    focusGen_ = 0;  // (focus() looks at the graph again)
}

// ---------------------------------------------------------------- one layer looked at

namespace {
std::string lowered(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
// Every text in a node's knobs.
void textsIn(const json& v, LayerNeed& n) {
    if (v.is_string()) n.add(v.get_ref<const std::string&>());
    else if (v.is_object())
        for (auto& [k, x] : v.items()) textsIn(x, n);
    else if (v.is_array())
        for (auto& x : v)
            if (!x.is_number()) textsIn(x, n);
}
// ... and in the defaults of the ones that aren't in the comp's file.
const LayerNeed& defaultTexts(const std::string& type) {
    static std::mutex m;
    static std::map<std::string, LayerNeed> known;
    std::lock_guard<std::mutex> l(m);
    auto it = known.find(type);
    if (it == known.end()) {
        LayerNeed n;
        if (const ui::NodeDef* d = ui::nodeDef(type))
            for (auto& k : d->knobs) textsIn(k.def, n);
        it = known.emplace(type, std::move(n)).first;
    }
    return it->second;
}
}  // namespace

void LayerNeed::add(const std::string& text) {
    // words the channel knobs use for things that aren't layers, and one letter (R, A, Z)
    static const std::set<std::string> plain = {"rgb", "rgba", "alpha", "all", "none", "auto", "luminance", "red", "green", "blue"};
    if (text.size() < 2) return;
    std::string t = lowered(text);
    if (!plain.count(t)) names.insert(std::move(t));
}

bool LayerNeed::wants(const std::string& layer) const {
    if (all || layer == "rgba") return true;
    // the ones nodes look for by a fixed name
    static const std::set<std::string> fixed = {"depth", "forward", "backward", "motion", "mask", "stmap", "stabilise"};
    const std::string l = lowered(layer), s = lowered(layers::shortName(layer));
    if (fixed.count(l)) return true;
    if (crypto && l.size() > 2 && std::isdigit((unsigned char)l[l.size() - 1]) && std::isdigit((unsigned char)l[l.size() - 2])) return true;
    // named in full, by its own name without the view layer's, or by what it sits in ("ViewLayer")
    for (auto& t : names)
        if (t.find(s) != std::string::npos || (t.size() < l.size() && l[t.size()] == '.' && l.compare(0, t.size(), t) == 0)) return true;
    return false;
}

ChannelSet LayerNeed::keep(const ChannelSet& cs) const {
    if (all) return cs;
    ChannelSet r;
    std::map<std::string, bool> known;
    bool plain = false;
    for (auto& c : cs) {
        const std::string l = layers::layerOf(c);
        auto it = known.find(l);
        if (it == known.end()) it = known.emplace(l, wants(l)).first;
        if (it->second) r.push_back(c);
        plain = plain || l == "rgba";
    }
    return plain ? r : cs;  // (no main picture: some nodes then take the first channel there is)
}

LayerNeed Node::layersNeeded(const LayerNeed& out) const {
    LayerNeed n = out;
    if (readsAnyLayer()) n.all = true;
    if (n.all) return n;
    n.add(defaultTexts(type));
    textsIn(params.data, n);
    return n;
}

void Engine::focus(const std::vector<Node*>& roots, const std::string& layer, double frame) {
    static const bool off = std::getenv("WELDER_ALL_LAYERS") != nullptr;  // (for comparisons)
    const uint64_t g = gGraphGen.load();
    if (roots == focusRoots_ && layer == focusLayer_ && g == focusGen_) return;
    std::map<const Node*, Needs> needs;
    if (!roots.empty() && !off) {
        // every node on the way to the roots, each after all the ones that read it
        std::vector<Node*> order;
        std::map<Node*, std::vector<Node*>> ups;
        std::vector<std::pair<Node*, size_t>> stack;
        auto open = [&](Node* n) {
            if (!n || ups.count(n)) return;
            std::vector<Node*> u = n->upstream();
            Node* to = nullptr;
            if (n->redirect(*this, frame, to) && to) u.push_back(to);  // (a Precomp's own nodes)
            ups[n] = std::move(u);
            stack.emplace_back(n, 0);
        };
        for (Node* r : roots) {
            open(r);
            while (!stack.empty()) {
                auto& [n, i] = stack.back();
                const auto& u = ups[n];
                if (i < u.size()) open(u[i++]);
                else order.push_back(n), stack.pop_back();
            }
        }
        // Worth it when some node on the way has many channels, wherever they come from: a file, or Shuffles that
        // build layers one by one. Their full counts: asked with the last focus out of the way, or the leaner
        // pictures it makes would turn it off again.
        auto forget = [&] {
            std::lock_guard<std::mutex> l(memoM_);
            chanMemo_.clear();
            hashMemo_.clear();
            leanMemo_.clear();
        };
        const bool had = !needs_.empty();
        std::map<const Node*, Needs> last;
        if (had) {
            std::swap(last, needs_);
            forget();
        }
        bool many = false;
        for (Node* n : order) {  // (upstream first: each one's inputs are known already)
            try {
                many = (int)channels(n, frame).size() > kFewChannels;
            } catch (...) {  // (a missing file: the render reports it)
            }
            if (many) break;
        }
        if (had) {
            std::swap(last, needs_);
            forget();
        }
        if (many) {
            LayerNeed shown;
            shown.add(layer);
            for (Node* r : roots) needs[r].out.add(shown);
            for (auto it = order.rbegin(); it != order.rend(); ++it) {
                Needs& n = needs[*it];
                n.in = (*it)->layersNeeded(n.out);
                const LayerNeed in = n.in;
                for (Node* u : ups[*it])
                    if (u) needs[u].out.add(in);
            }
        }
    }
    focusRoots_ = roots;
    focusLayer_ = layer;
    focusGen_ = g;
    if (needs == needs_) return;
    needs_ = std::move(needs);
    std::lock_guard<std::mutex> l(memoM_);
    chanMemo_.clear();
    hashMemo_.clear();
    leanMemo_.clear();
}

const LayerNeed* Engine::needOf(const Node* n) const {
    if (needs_.empty()) return nullptr;
    const Node::LayerDrop d = n->layerDrop();
    if (d == Node::LayerDrop::No) return nullptr;
    auto it = needs_.find(n);
    if (it == needs_.end()) return nullptr;
    return d == Node::LayerDrop::Through ? &it->second.in : &it->second.out;
}

bool Engine::lean(Node* n, double frame) {
    if (!n || needs_.empty()) return false;
    Node* to = nullptr;
    if (n->redirect(*this, frame, to)) return lean(n->bypassed(frame) ? n->input(0) : to, frame);
    {
        std::lock_guard<std::mutex> l(memoM_);
        checkMemoGen();
        auto it = leanMemo_.find({n, frame, scale_});
        if (it != leanMemo_.end()) return it->second;
    }
    bool r = false;
    if (const LayerNeed* need = needOf(n)) {
        const ChannelSet c = n->channels(*this, frame);
        r = need->keep(c).size() != c.size();
    }
    for (size_t i = 0; i < n->inputs.size() && !r; ++i) r = lean(n->inputs[i], n->inputTime((int)i, frame));
    std::lock_guard<std::mutex> l(memoM_);
    leanMemo_[{n, frame, scale_}] = r;
    return r;
}

ChannelSet Engine::shownChannels(Node* n, double frame) {
    const ChannelSet c = channels(n, frame);
    if (!lean(n, frame)) return c;
    ChannelSet r;  // (another layer that's still there may be missing what a node before would have put in it)
    for (auto& ch : c)
        if (const std::string l = layers::layerOf(ch); l == "rgba" || l == focusLayer_ || ch.rfind(focusLayer_ + ".", 0) == 0) r.push_back(ch);
    return r;
}

Box Engine::dod(Node* n, double frame) {
    if (!n) return Box();
    if (n->bypassed(frame)) return n->input((size_t)n->mainInput()) ? dod(n->input((size_t)n->mainInput()), frame) : Box();
    Node* to = nullptr;
    if (n->redirect(*this, frame, to)) return to ? dod(to, frame) : Box();
    EngineScope scope(this);
    uint64_t g0 = 0;
    {
        std::lock_guard<std::mutex> l(memoM_);
        checkMemoGen();
        g0 = memoGen_;
        auto it = dodMemo_.find({n, frame, scale_});
        if (it != dodMemo_.end()) return it->second;
    }
    Box b = n->dod(*this, frame);
    std::lock_guard<std::mutex> l(memoM_);
    if (memoGen_ == g0 && g0 == gGraphGen.load()) dodMemo_[{n, frame, scale_}] = b;  // not if the graph changed meanwhile
    return b;
}

ChannelSet Engine::channels(Node* n, double frame) {
    if (!n) return rgbaChannels();
    if (n->bypassed(frame)) return n->input((size_t)n->mainInput()) ? channels(n->input((size_t)n->mainInput()), frame) : rgbaChannels();
    Node* to = nullptr;
    if (n->redirect(*this, frame, to)) return to ? channels(to, frame) : rgbaChannels();
    uint64_t g0 = 0;
    {
        std::lock_guard<std::mutex> l(memoM_);
        checkMemoGen();
        g0 = memoGen_;
        auto it = chanMemo_.find({n, frame, scale_});
        if (it != chanMemo_.end()) return it->second;
    }
    ChannelSet c = n->channels(*this, frame);
    if (const LayerNeed* need = needOf(n)) c = need->keep(c);
    std::lock_guard<std::mutex> l(memoM_);
    if (memoGen_ == g0 && g0 == gGraphGen.load()) chanMemo_[{n, frame, scale_}] = c;  // not if the graph changed meanwhile
    return c;
}

std::vector<Engine::NodeTime> Engine::profile() {
    std::lock_guard<std::mutex> l(profM_);
    std::vector<NodeTime> v;
    for (auto& [k, x] : prof_) v.push_back({k, x.first, x.second});
    std::sort(v.begin(), v.end(), [](const NodeTime& a, const NodeTime& b) { return a.ms > b.ms; });
    return v;
}

int Engine::profileThreads() { return peak_.load(); }

void Engine::resetProfile() {
    std::lock_guard<std::mutex> l(profM_);
    prof_.clear();
    peak_ = 0;
}

void Engine::setCacheBudget(size_t bytes) {
    cache_.setBudget(bytes);
    std::lock_guard<std::mutex> l(asmM_);
    asmBudget_ = std::max(size_t(256) << 20, bytes / 6);
    while (asmBytes_ > asmBudget_ && !asm_.empty()) {
        asmBytes_ -= asm_.back().img->bytes();
        asm_.pop_back();
    }
}

uint64_t Engine::hash(Node* n, double frame) {
    if (!n) return 0;
    Node* to = nullptr;
    if (n->redirect(*this, frame, to)) {
        if (n->bypassed(frame)) to = n->input(0);  // a disabled group is its input, as in request()
        return to ? hash(to, frame) : 0x5ca1ab1eULL;
    }
    uint64_t g0 = 0;
    {
        std::lock_guard<std::mutex> l(memoM_);
        checkMemoGen();
        g0 = memoGen_;
        auto it = hashMemo_.find({n, frame, scale_});
        if (it != hashMemo_.end()) return it->second;
    }
    uint64_t h = n->localHash(frame);
    h = hashBytes(&scale_, sizeof(scale_), h);
    for (size_t i = 0; i < n->inputs.size(); ++i) {
        Node* in = n->inputs[i];
        h = hashCombine(h, in ? hash(in, n->inputTime((int)i, frame)) : 0x9e3779b97f4a7c15ULL + i);
    }
    for (auto& [key, in] : n->knobInputs)  // exposed knobs: what drives them
        if (in) h = hashCombine(hashString(key, h), hash(in, frame));
    if (uint64_t ph = n->pastHash(*this, frame)) h = hashCombine(h, ph);
    if (const LayerNeed* need = needOf(n)) {  // which layers it leaves out
        const ChannelSet all = n->channels(*this, frame), kept = need->keep(all);
        if (kept.size() != all.size())
            for (auto& c : kept) h = hashString(c, h ^ 0x1a7e25ULL);
    }
    std::lock_guard<std::mutex> l(memoM_);
    if (memoGen_ == g0 && g0 == gGraphGen.load()) hashMemo_[{n, frame, scale_}] = h;  // not if the graph changed meanwhile
    return h;
}

static inline int floordiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// ---- optional profiler (STRATA_PROFILE=1): exclusive render time per node
namespace {
struct Prof {
    std::mutex m;
    std::map<std::string, std::pair<double, int>> t;  // node -> (ms, tiles)
    bool on = std::getenv("STRATA_PROFILE") != nullptr;
    ~Prof() {
        if (!on || t.empty()) return;
        std::vector<std::pair<double, std::string>> v;
        for (auto& [k, x] : t) v.emplace_back(x.first, k);
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "---- exclusive render time per node (summed over threads)\n");
        for (auto& [ms, k] : v) std::fprintf(stderr, "%10.1f ms  %5d tiles  %s\n", ms, t[k].second, k.c_str());
    }
};
Prof g_prof;
thread_local double t_childMs = 0;
thread_local int t_tileDepth = 0;  // tiles this thread is inside (for counting threads at work)  // time spent rendering upstream tiles inside the current tile
// Cache costs: the stored cost of the last tile() hit, and the reused inputs'
// cost gathered while the current tile renders (area-weighted, see request()).
thread_local double t_hitCost = 0;
thread_local double t_upCost = 0;
}  // namespace

int Engine::tileFor(Node* n, double frame) {
    // a disabled node hands over its input: asked in its input's tiles, the request goes straight
    // through to that input's cached tiles (and frames on the GPU stay there)
    for (int hops = 0; n && hops < 64 && n->bypassed(frame); ++hops) n = n->input((size_t)n->mainInput());
    const int g = gpu::tileSize();
    if (!n || !n->gpuTileCandidate() || g <= tile_) return tile_;
    const int big = (g + tile_ - 1) / tile_ * tile_;  // whole small tiles, so the grids line up
    // A GPU node after a GPU node: in the same big tiles, so its input's frames can stay on the GPU
    // and the router times it with them there (cheap on the GPU, a readback on the CPU) -- until
    // that says the CPU still wins (state 3).
    for (int depth = 0; n && depth < 16; ++depth) {
        const int st = n->gpuTileState.load(std::memory_order_relaxed);
        if (st == 2) return big;
        if (st == 3 || !gpu::residentEnabled()) return tile_;
        Node* in = n->input((size_t)n->mainInput());
        for (int hops = 0; in && hops < 64 && in->bypassed(frame); ++hops) in = in->input((size_t)in->mainInput());
        if (!in || !in->gpuTileCandidate()) return tile_;
        n = in;
    }
    return tile_;
}

void Engine::prefetchInputs(Node* n, double frame, const Box& region) {
    struct Job {
        Node* in;
        double t;
        Box b;
    };
    std::vector<Job> jobs;
    try {
        for (size_t i = 0; i < n->inputs.size(); ++i) {
            Node* in = n->inputs[i];
            if (!in) continue;
            const double t = n->inputTime((int)i, frame);
            const Box b = n->roi(*this, (int)i, region, frame).intersect(dod(in, t));
            if (b.empty()) continue;
            const int ts = tileFor(in, t);
            for (int ty = floordiv(b.y1, ts); ty <= floordiv(b.y2 - 1, ts); ++ty)
                for (int tx = floordiv(b.x1, ts); tx <= floordiv(b.x2 - 1, ts); ++tx)
                    jobs.push_back({in, t, Box(tx * ts, ty * ts, (tx + 1) * ts, (ty + 1) * ts).intersect(b)});
        }
    } catch (const RenderCancelled&) {
        throw;
    } catch (...) {
        return;  // (the render itself will meet whatever went wrong)
    }
    if (jobs.size() < 2) return;
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    auto worker = [&](int) {
        EngineScope scope(this);
        for (;;) {
            const size_t i = next++;
            if (i >= jobs.size() || stop || cancel_) return;
            try {
                t_allowResident = true;  // (only warming the cache: a frame on the GPU can stay there)
                request(jobs[i].in, jobs[i].t, jobs[i].b);  // into the cache: the render's fetch finds it there
            } catch (...) {
                stop = true;  // the render's own fetch reports it
            }
        }
    };
    {
        strata::threads::Helpers helpers(std::min<int>(threads_, (int)jobs.size()) - 1, worker);
        worker(0);
    }
}

ImagePtr Engine::fromOtherGrid(Node* n, uint64_t h, int tx, int ty, const Box& d, int ts) {
    if (!n->gpuTileCandidate() || n->gpuTileState.load(std::memory_order_relaxed) == 0) return nullptr;
    const Box r = Box(tx * ts, ty * ts, (tx + 1) * ts, (ty + 1) * ts).intersect(d);
    if (r.empty()) return nullptr;
    if (ts > tile_) {  // a big tile from the small ones, when they're all there
        const uint64_t k = tileKey(h, tile_);
        const int x0 = floordiv(r.x1, tile_), x1 = floordiv(r.x2 - 1, tile_);
        const int y0 = floordiv(r.y1, tile_), y1 = floordiv(r.y2 - 1, tile_);
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                if (!cache_.contains({k, x, y})) return nullptr;
        std::shared_ptr<Image> out;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                ImagePtr t = cache_.get({k, x, y});
                if (!t) return nullptr;  // evicted meanwhile
                if (!out) out = std::make_shared<Image>(r, t->channels);
                out->copyFrom(*t);
            }
        return out;
    }
    // a small tile out of the big one around it
    int g = gpu::tileSize();
    if (g <= tile_) return nullptr;
    g = (g + tile_ - 1) / tile_ * tile_;
    ImagePtr t = cache_.get({tileKey(h, g), floordiv(r.x1, g), floordiv(r.y1, g)});
    if (!t || t->bounds.intersect(r) != r) return nullptr;
    auto out = std::make_shared<Image>(r, t->channels);
    out->copyFrom(*t);
    return out;
}

ImagePtr Engine::tile(Node* n, double frame, uint64_t h, int tx, int ty, const Box& d, bool wait, int ts) {
    TileCache::Key key{tileKey(h, ts), tx, ty};
    t_hitCost = 0;
    // A GPU node that changed tile size (Engine::tileFor) still has its other size's tiles in the
    // cache: made from those, not rendered again.
    if (n->gpuTileCandidate() && !cache_.contains(key))
        if (ImagePtr other = fromOtherGrid(n, h, tx, ty, d, ts)) {
            cache_.put(key, other, 1.0);
            return other;
        }
    double hc = 0;
    if (auto hit = cache_.get(key, &hc)) {
        t_hitCost = hc;
        return hit;
    }

    std::promise<ImagePtr> promise;
    {
        std::unique_lock<std::mutex> l(inflightM_);
        auto it = inflight_.find(key);
        if (it != inflight_.end()) {
            if (!wait) return nullptr;
            auto fut = it->second;
            l.unlock();
            if (!g_prof.on) return fut.get();  // another thread is rendering this tile
            auto t0 = std::chrono::steady_clock::now();
            ImagePtr r = fut.get();
            double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            t_childMs += w;  // not the caller's own work
            {
                std::lock_guard<std::mutex> pl(g_prof.m);
                auto& e = g_prof.t["(waiting on tiles other threads render)"];
                e.first += w;
                e.second += 1;
            }
            return r;
        }
        inflight_[key] = promise.get_future().share();
    }

    try {
        Box tb(tx * ts, ty * ts, (tx + 1) * ts, (ty + 1) * ts);
        Box r = tb.intersect(d);
        const bool bigTile = ts > tile_;
        if (bigTile) prefetchInputs(n, frame, r);
        auto img = std::make_shared<Image>(r, channels(n, frame));
        RenderArgs args{*this, frame, r};
        if (n->layerDrop() == Node::LayerDrop::Through) args.need = needOf(n);
        // what the router says about this tile's jobs (Node::gpuTileCandidate); a tile rendered
        // inside this one (an input's) keeps its own
        struct Verdict {
            Node* n;
            gpu::TileVerdict saved = gpu::tileVerdict();
            Verdict(Node* node, bool big) : n(node) { gpu::tileVerdict() = {big, false, false, false}; }
            ~Verdict() {
                const gpu::TileVerdict v = gpu::tileVerdict();
                gpu::tileVerdict() = saved;
                if (!n || std::uncaught_exceptions()) return;
                // 3: small even with its input on the GPU (it stops following a GPU input's big tiles)
                int st = v.routed && v.big ? 2 : v.routed && v.onCard ? 3 : 1;
                if (st == 1 && n->gpuTileState.load(std::memory_order_relaxed) == 3) st = 3;
                n->gpuTileState.store(st, std::memory_order_relaxed);
            }
        } verdict(n->gpuTileCandidate() ? n : nullptr, bigTile);
        const double savedUp = t_upCost;
        t_upCost = 0;
        const auto c0 = std::chrono::steady_clock::now();
        const bool prof = profile_;  // (it can be switched while a tile renders)
        if (g_prof.on || prof) {
            double savedChild = t_childMs;
            t_childMs = 0;
            auto t0 = std::chrono::steady_clock::now();
            struct Active {  // threads rendering tiles at once (a tile inside a tile is the same thread)
                std::atomic<int>& a;
                bool outer;
                Active(std::atomic<int>& x, std::atomic<int>& peak) : a(x), outer(t_tileDepth++ == 0) {
                    if (!outer) return;
                    const int now = ++a;
                    int p = peak.load();
                    while (now > p && !peak.compare_exchange_weak(p, now)) {
                    }
                }
                ~Active() {
                    --t_tileDepth;
                    if (outer) --a;
                }
            };
            std::optional<Active> act;
            if (prof) act.emplace(active_, peak_);
            n->render(args, *img);
            double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::string who = n->name + " (" + n->type + ")";
            if (g_prof.on) {
                std::lock_guard<std::mutex> l(g_prof.m);
                auto& e = g_prof.t[who];
                e.first += total - t_childMs;
                e.second += 1;
            }
            if (prof) {
                std::lock_guard<std::mutex> l(profM_);
                auto& e = prof_[who];
                e.first += total - t_childMs;
                e.second += 1;
            }
            t_childMs = savedChild + total;
        } else {
            n->render(args, *img);
        }
        const double cost = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() + t_upCost;
        t_upCost = savedUp;
        t_hitCost = 0;
        ImagePtr result = img;
        cache_.put(key, result, cost);
        promise.set_value(result);
        std::lock_guard<std::mutex> l(inflightM_);
        inflight_.erase(key);
        return result;
    } catch (...) {
        t_upCost = 0;
        promise.set_exception(std::current_exception());
        {
            std::lock_guard<std::mutex> l(inflightM_);
            inflight_.erase(key);
        }
        throw;
    }
}

ImagePtr Engine::request(Node* n, double frame, const Box& box) {
    const bool allowResident = std::exchange(t_allowResident, false);  // (only this request: not the ones it makes)
    EngineScope scope(this);
    if (cancel_) throw RenderCancelled();
    if (!n) return std::make_shared<Image>(box, rgbaChannels());
    if (n->bypassed(frame)) {  // a disabled node passes its main input through (sources give black)
        Node* in = n->input((size_t)n->mainInput());
        if (!in) return std::make_shared<Image>(box, rgbaChannels());
        t_allowResident = allowResident;
        return request(in, frame, box);
    }
    {  // groups: a Group is its Output, a group's Input is the group's input
        Node* to = nullptr;
        if (n->redirect(*this, frame, to)) {
            if (!to) return std::make_shared<Image>(box, rgbaChannels());
            t_allowResident = allowResident;
            return request(to, frame, box);
        }
    }

    int id = n->identityInput(frame);
    if (id >= 0) {
        Node* in = n->input(id);
        if (!in) return std::make_shared<Image>(box, rgbaChannels());
        const LayerNeed* need = needOf(n);
        t_allowResident = allowResident && !need;
        // (what comes out has the channels channels() says, here too)
        return onlyNeeded(need, request(in, n->inputTime(id, frame), box));
    }

    Box d = dod(n, frame);
    Box need = box.intersect(d);
    if (need.empty()) return std::make_shared<Image>(box, channels(n, frame));

    const int ts = tileFor(n, frame);
    uint64_t h = hash(n, frame);
    int tx0 = floordiv(need.x1, ts), tx1 = floordiv(need.x2 - 1, ts);
    int ty0 = floordiv(need.y1, ts), ty1 = floordiv(need.y2 - 1, ts);

    // a reused tile adds its cost in proportion to the part of it used
    auto reused = [&](const ImagePtr& t) {
        if (t_hitCost > 0 && t->bounds.area() > 0)
            t_upCost += t_hitCost * (double)t->bounds.intersect(box).area() / (double)t->bounds.area();
    };
    if (tx0 == tx1 && ty0 == ty1) {
        ImagePtr t = tile(n, frame, h, tx0, ty0, d, true, ts);
        reused(t);
        if (t->bounds == box) {  // exact match: share the cached tile, no copy
            if (!allowResident) imageToHost(*t);  // (on the GPU still: only a GPU node asking takes it so)
            return t;
        }
        auto out = std::make_shared<Image>(box, t->channels);
        out->copyFrom(*t);
        return out;
    }

    // Big requests are shared: every tile of a warp asking for its whole input gets one image.
    const bool big = (size_t)need.area() >= (size_t)6 * tile_ * tile_;
    if (big)
        if (ImagePtr hit = findAssembled(h, box)) return hit;

    // Render the tiles no other thread has taken first, then wait for the rest:
    // threads needing overlapping inputs work side by side instead of queueing.
    auto out = std::make_shared<Image>(box, channels(n, frame));
    std::vector<std::pair<int, int>> busy;
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx) {
            if (ImagePtr t = tile(n, frame, h, tx, ty, d, false, ts)) {
                reused(t);
                out->copyFrom(*t);
            } else
                busy.emplace_back(tx, ty);
        }
    for (auto [tx, ty] : busy) {
        ImagePtr t = tile(n, frame, h, tx, ty, d, true, ts);
        reused(t);
        out->copyFrom(*t);
    }
    if (big) return keepAssembled(h, box, out);
    return out;
}

size_t Engine::assembledBytes() {
    size_t b = 0;
    {
        std::lock_guard<std::mutex> l(asmM_);
        b += asmBytes_;
    }
    std::lock_guard<std::mutex> l(deepM_);
    return b + deepBytes_;
}

size_t Engine::trimAssembled(size_t want) {
    size_t freed = 0;
    {
        std::lock_guard<std::mutex> l(asmM_);
        while (freed < want && !asm_.empty()) {  // the least recently used first
            const size_t b = asm_.back().img->bytes();
            asmBytes_ -= b;
            freed += b;
            asm_.pop_back();
        }
    }
    std::lock_guard<std::mutex> l(deepM_);
    while (freed < want && !deepOrder_.empty()) {
        auto it = deepCache_.find(deepOrder_.back());
        const size_t b = it->second.img->bytes();
        deepBytes_ -= b;
        freed += b;
        deepCache_.erase(it);
        deepOrder_.pop_back();
    }
    return freed;
}

void Engine::clearAssembled() {
    {
        std::lock_guard<std::mutex> l(asmM_);
        asm_.clear();
        asmBytes_ = 0;
    }
    std::lock_guard<std::mutex> l(deepM_);
    deepCache_.clear();
    deepOrder_.clear();
    deepBytes_ = 0;
}

ImagePtr Engine::findAssembled(uint64_t h, const Box& box) {
    std::lock_guard<std::mutex> l(asmM_);
    for (auto it = asm_.begin(); it != asm_.end(); ++it)
        if (it->h == h && it->box == box) {
            asm_.splice(asm_.begin(), asm_, it);
            return it->img;
        }
    return nullptr;
}

// Keep it (or return the one another thread kept first), within a share of the cache budget.
ImagePtr Engine::keepAssembled(uint64_t h, const Box& box, ImagePtr img) {
    std::lock_guard<std::mutex> l(asmM_);
    for (auto& a : asm_)
        if (a.h == h && a.box == box) return a.img;
    const size_t b = img->bytes();
    if (b > asmBudget_) return img;
    asm_.push_front({h, box, img});
    asmBytes_ += b;
    while (asmBytes_ > asmBudget_ && !asm_.empty()) {
        asmBytes_ -= asm_.back().img->bytes();
        asm_.pop_back();
    }
    return img;
}

bool Engine::isCached(Node* n, double frame, const Box& box) {
    if (!n || n->bypassed(frame) || n->identityInput(frame) >= 0) return false;  // passes through: ask upstream's render
    {
        Node* to = nullptr;
        if (n->redirect(*this, frame, to)) return to ? isCached(to, frame, box) : true;
    }
    Box need = box.intersect(dod(n, frame));
    if (need.empty()) return true;
    const int ts = tileFor(n, frame);
    uint64_t h = tileKey(hash(n, frame), ts);
    for (int ty = floordiv(need.y1, ts); ty <= floordiv(need.y2 - 1, ts); ++ty)
        for (int tx = floordiv(need.x1, ts); tx <= floordiv(need.x2 - 1, ts); ++tx)
            if (!cache_.contains({h, tx, ty})) return false;
    return true;
}

void Engine::keepForRender(const void* owner, std::shared_ptr<const void> what) {
    if (!what) return;
    std::shared_ptr<const void> old;  // (let go of after the lock)
    std::lock_guard<std::mutex> l(keptM_);
    if (rendering_ == 0) return;
    auto& k = kept_[owner];
    for (auto it = k.begin(); it != k.end(); ++it)
        if (*it == what) {
            k.splice(k.begin(), k, it);
            return;
        }
    k.push_front(std::move(what));
    if (k.size() > kKeptPerNode) {
        old = std::move(k.back());
        k.pop_back();
    }
}

ImagePtr Engine::renderRegion(Node* n, double frame, const Box& box, const ChannelSet& only) {
    struct Rendering {
        Engine& e;
        explicit Rendering(Engine& en) : e(en) {
            std::lock_guard<std::mutex> l(e.keptM_);
            ++e.rendering_;
        }
        ~Rendering() {
            decltype(e.kept_) done;
            std::lock_guard<std::mutex> l(e.keptM_);
            if (--e.rendering_ == 0) done.swap(e.kept_);
        }
    } rendering(*this);
    auto out = std::make_shared<Image>(box, only.empty() ? channels(n, frame) : only);
    if (!only.empty()) {
        // a file that's in memory whole: straight from there, past the tiles (which hold every channel)
        EngineScope scope(this);
        double f = frame;
        Node* from = n;
        while (from) {
            Node* to = nullptr;
            if (from->bypassed(f)) to = from->input((size_t)from->mainInput());
            else if (from->redirect(*this, f, to)) {
            } else if (const int id = from->identityInput(f); id >= 0) {
                to = from->input(id);
                f = from->inputTime(id, f);
            } else
                break;
            from = to;
        }
        if (cancel_) throw RenderCancelled();
        if (from)
            if (ImagePtr held = from->heldFrame(*this, f, only)) {
                out->copyFrom(*held);
                return out;
            }
    }
    std::vector<Box> tiles;
    const int ts = tileFor(n, frame);  // a GPU node's big tiles: one thread each, not 16 waiting on one
    int tx0 = floordiv(box.x1, ts), tx1 = floordiv(box.x2 - 1, ts);
    int ty0 = floordiv(box.y1, ts), ty1 = floordiv(box.y2 - 1, ts);
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx)
            tiles.push_back(Box(tx * ts, ty * ts, (tx + 1) * ts, (ty + 1) * ts).intersect(box));

    // Threads share one row-major front: a band each would keep twice the
    // upstream tiles alive and thrash the cache at 4K.
    const int nt = std::max(1, std::min<int>(threads_, (int)tiles.size()));
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::exception_ptr err;
    std::mutex errM;
    auto worker = [&](int) {
        EngineScope scope(this);
        for (;;) {
            size_t i = next++;
            if (i >= tiles.size() || stop) return;
            if (cancel_) {
                std::lock_guard<std::mutex> l(errM);
                if (!err) err = std::make_exception_ptr(RenderCancelled());
                stop = true;
                return;
            }
            try {
                ImagePtr t = request(n, frame, tiles[i]);
                out->copyFrom(*t);  // tiles are disjoint, so writes never overlap
            } catch (...) {
                std::lock_guard<std::mutex> l(errM);
                if (!err) err = std::current_exception();
                stop = true;
            }
        }
    };
    {
        strata::threads::Helpers helpers(nt - 1, worker);  // as many as the machine has free (joined at the end of the block)
        worker(0);
    }
    if (err) std::rethrow_exception(err);
    return out;
}

// ---------------------------------------------------------------- deep

Node* Engine::deepTarget(Node* n, double& frame) {
    for (int guard = 0; n && guard < 10000; ++guard) {
        if (n->bypassed(frame)) {
            n = n->input((size_t)n->mainInput());
            continue;
        }
        Node* to = nullptr;
        if (n->redirect(*this, frame, to)) {
            n = to;
            continue;
        }
        const int id = n->identityInput(frame);
        if (id >= 0) {
            Node* in = n->input(id);
            frame = n->inputTime(id, frame);
            n = in;
            continue;
        }
        return n;
    }
    return n;
}

bool Engine::isDeepSource(Node* n, double frame) {
    n = deepTarget(n, frame);
    return n && n->isDeep();
}

ChannelSet Engine::deepChannels(Node* n, double frame) {
    n = deepTarget(n, frame);
    if (!n) return deepChannelsOf(rgbaChannels());
    return n->isDeep() ? n->deepChannels(*this, frame) : deepChannelsOf(channels(n, frame));
}

DeepPtr Engine::deepTile(Node* n, double frame, uint64_t h, int tx, int ty, const Box& dodBox) {
    const TileCache::Key k{h, tx, ty};
    {
        std::lock_guard<std::mutex> l(deepM_);
        auto it = deepCache_.find(k);
        if (it != deepCache_.end()) {
            deepOrder_.splice(deepOrder_.begin(), deepOrder_, it->second.pos);
            return it->second.img;
        }
    }
    const Box region = Box(tx * tile_, ty * tile_, (tx + 1) * tile_, (ty + 1) * tile_).intersect(dodBox);
    auto out = std::make_shared<DeepImage>(region, n->deepChannels(*this, frame));
    RenderArgs args{*this, frame, region};
    const auto t0 = std::chrono::steady_clock::now();
    n->renderDeep(args, *out);
    out->finish();
    if (profile_) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::lock_guard<std::mutex> l(profM_);
        auto& p = prof_[n->name];
        p.first += ms;
        p.second += 1;
    }
    DeepPtr img = out;
    std::lock_guard<std::mutex> l(deepM_);
    if (deepCache_.count(k)) return deepCache_[k].img;  // another thread made it meanwhile
    const size_t budget = std::max(size_t(256) << 20, cache_.stats().budget / 4);
    deepOrder_.push_front(k);
    deepCache_[k] = {img, deepOrder_.begin()};
    deepBytes_ += img->bytes();
    while (deepBytes_ > budget && deepOrder_.size() > 1) {
        auto it = deepCache_.find(deepOrder_.back());
        deepBytes_ -= it->second.img->bytes();
        deepCache_.erase(it);
        deepOrder_.pop_back();
    }
    return img;
}

namespace {
// One image from tiles laid out on the grid (each covering its tile of `box`).
std::shared_ptr<DeepImage> assembleDeep(const Box& box, const ChannelSet& cs, const std::vector<DeepPtr>& tiles, int tile) {
    auto out = std::make_shared<DeepImage>(box, cs);
    if (tiles.empty()) {
        out->finish();
        return out;
    }
    const size_t nc = out->channels.size();
    const int tx0 = floordiv(box.x1, tile), ty0 = floordiv(box.y1, tile);
    const int ntx = floordiv(box.x2 - 1, tile) - tx0 + 1;
    size_t tot = 0;
    for (auto& t : tiles)
        if (t) tot += t->total();
    out->samples.reserve(tot * nc);
    for (int y = box.y1; y < box.y2; ++y)
        for (int x = box.x1; x < box.x2; ++x) {
            const DeepImage* t = tiles[(size_t)(floordiv(y, tile) - ty0) * ntx + (floordiv(x, tile) - tx0)].get();
            const int n = t ? t->count(x, y) : 0;
            float* d = out->newPixel(n);
            if (n) std::memcpy(d, t->sample(x, y), sizeof(float) * n * nc);
        }
    out->finish();
    return out;
}
}  // namespace

DeepPtr Engine::requestDeep(Node* n, double frame, const Box& box) {
    EngineScope scope(this);
    if (cancel_) throw RenderCancelled();
    n = deepTarget(n, frame);
    auto empty = [&](ChannelSet cs) {
        auto e = std::make_shared<DeepImage>(box, std::move(cs));
        e->finish();
        return DeepPtr(e);
    };
    if (!n) return empty(deepChannelsOf(rgbaChannels()));
    if (!n->isDeep()) {
        ImagePtr flat = request(n, frame, box);
        return deepFromFlat(*flat, deepChannelsOf(flat->channels));
    }
    const ChannelSet cs = n->deepChannels(*this, frame);
    const Box d = dod(n, frame);
    const Box need = box.intersect(d);
    if (need.empty()) return empty(cs);
    const uint64_t h = hash(n, frame);
    const int tx0 = floordiv(need.x1, tile_), tx1 = floordiv(need.x2 - 1, tile_);
    const int ty0 = floordiv(need.y1, tile_), ty1 = floordiv(need.y2 - 1, tile_);
    if (tx0 == tx1 && ty0 == ty1) {
        DeepPtr t = deepTile(n, frame, h, tx0, ty0, d);
        if (t->bounds == box && t->channels == cs) return t;
        return DeepImage::crop(*t, box, cs);
    }
    // the tiles on the grid of `box` (null where the request reaches outside the dod)
    const int bx0 = floordiv(box.x1, tile_), bx1 = floordiv(box.x2 - 1, tile_);
    const int by0 = floordiv(box.y1, tile_), by1 = floordiv(box.y2 - 1, tile_);
    std::vector<DeepPtr> tiles((size_t)(bx1 - bx0 + 1) * (by1 - by0 + 1));
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx) {
            DeepPtr t = deepTile(n, frame, h, tx, ty, d);
            tiles[(size_t)(ty - by0) * (bx1 - bx0 + 1) + (tx - bx0)] = t->channels == cs ? t : DeepImage::crop(*t, t->bounds, cs);
        }
    return assembleDeep(box, cs, tiles, tile_);
}

DeepPtr Engine::renderDeepRegion(Node* n, double frame, const Box& box) {
    // warm the deep cache (or, for a flat node, the tile cache) on every thread, then assemble
    std::vector<Box> tiles;
    const int tx0 = floordiv(box.x1, tile_), tx1 = floordiv(box.x2 - 1, tile_);
    const int ty0 = floordiv(box.y1, tile_), ty1 = floordiv(box.y2 - 1, tile_);
    for (int ty = ty0; ty <= ty1; ++ty)
        for (int tx = tx0; tx <= tx1; ++tx)
            tiles.push_back(Box(tx * tile_, ty * tile_, (tx + 1) * tile_, (ty + 1) * tile_).intersect(box));
    std::vector<DeepPtr> parts(tiles.size());
    const int nt = std::max(1, std::min<int>(threads_, (int)tiles.size()));
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::exception_ptr err;
    std::mutex errM;
    auto worker = [&](int) {
        EngineScope scope(this);
        for (;;) {
            size_t i = next++;
            if (i >= tiles.size() || stop) return;
            try {
                if (cancel_) throw RenderCancelled();
                parts[i] = requestDeep(n, frame, tiles[i]);
            } catch (...) {
                std::lock_guard<std::mutex> l(errM);
                if (!err) err = std::current_exception();
                stop = true;
            }
        }
    };
    {
        strata::threads::Helpers helpers(nt - 1, worker);
        worker(0);
    }
    if (err) std::rethrow_exception(err);
    if (parts.size() == 1) return parts[0];
    ChannelSet cs = parts.empty() ? deepChannels(n, frame) : parts[0]->channels;
    return assembleDeep(box, cs, parts, tile_);
}

}  // namespace strata
