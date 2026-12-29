#include "NodeUtils.h"
#include "../core/Comp.h"
#include "../core/Layers.h"
#include "../core/NetPath.h"
#include "../core/Parallel.h"
#include "../gpu/Gpu.h"

#include "../io/MovieIO.h"

#include <chrono>
#include <mutex>
#include <unordered_map>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <regex>
#include <set>

namespace strata {

static void addSel(const std::string& s, const ChannelSet& avail, ChannelSet& out) {
    auto add = [&](const std::string& c) {
        if (channelIndex(out, c) < 0) out.push_back(c);
    };
    if (s == "rgb") { for (auto c : {"R", "G", "B"}) add(c); return; }
    if (s == "rgba") { for (auto c : {"R", "G", "B", "A"}) add(c); return; }
    if (s == "alpha" || s == "a") { add("A"); return; }
    if (s == "all") { for (auto& c : avail) add(c); return; }
    if (s == "none" || s.empty()) return;
    if (s.find('.') != std::string::npos && channelIndex(avail, s) < 0) {  // a layer with a dot in its name (ViewLayer.Depth)?
        const ChannelSet in = layers::channelsIn(avail, s);
        for (auto& c : in) add(c);
        if (!in.empty()) return;
    }
    if (s.find('.') != std::string::npos || s.size() == 1) { add(s); return; }
    // A layer name: every available channel in that layer.
    bool any = false;
    for (auto& c : avail)
        if (c.rfind(s + ".", 0) == 0) { add(c); any = true; }
    if (!any) add(s);
}

ChannelSet parseChannels(const Params& p, const std::string& key, const std::string& def,
                         const ChannelSet& available) {
    ChannelSet out;
    if (!p.has(key)) {
        addSel(def, available, out);
        return out;
    }
    const json& v = p.data[key];
    if (v.is_array()) {
        for (auto& e : v)
            if (e.is_string()) addSel(e.get<std::string>(), available, out);
    } else if (v.is_string()) {
        addSel(v.get<std::string>(), available, out);
    }
    return out;
}

static std::string lowerCase(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

MaskChannel resolveMaskChannel(const ChannelSet& chans, const std::string& setting) {
    MaskChannel r;
    auto pick = [&](const std::string& c) {
        const int i = channelIndex(chans, c);
        if (i >= 0) { r.ch = i; r.name = c; }
        return i >= 0;
    };
    const std::string l = lowerCase(setting);
    const bool isLuma = l == "luminance" || l == "luma" || l == "lum";
    if (isLuma) {
        r.luma = true;
        r.name = "luminance";
        return r;
    }
    if (!l.empty() && l != "auto") {
        pick(resolveChannelName(setting));
        return r;
    }
    if (pick("A")) return r;
    for (const char* y : {"Y", "luminance", "luma"})
        if (pick(y)) return r;
    if (channelIndex(chans, "R") >= 0 && channelIndex(chans, "G") >= 0 && channelIndex(chans, "B") >= 0) {
        r.luma = true;
        r.name = "luminance";
        return r;
    }
    if (pick("R")) return r;
    if (!chans.empty()) pick(chans[0]);
    return r;
}

// Rec.709 luminance, as the viewer's Y channel. (The same numbers in mask_luma.comp.)
constexpr float kLumR = 0.2126f, kLumG = 0.7152f, kLumB = 0.0722f;

MaskPlane maskPlane(const ImagePtr& m, const std::string& setting, bool allowGpu) {
    MaskPlane p;
    if (!m) return p;
    const MaskChannel mc = resolveMaskChannel(m->channels, setting);
    if (!mc.luma) {
        p.img = m;
        p.ch = mc.ch;
        return p;
    }
    auto out = std::make_shared<Image>(m->bounds, ChannelSet{"luminance"});
    p.img = out;
    p.ch = 0;
    const int r = m->ch("R"), g = m->ch("G"), b = m->ch("B"), nc = m->nch();
    const size_t n = (size_t)m->bounds.area();
    if (n == 0) return p;
    // on the GPU for large regions (the router decides when it pays)
    std::optional<gpu::Routed> rt;
    if (allowGpu && nc > 0 && n >= 4096 && n < ((size_t)1 << 31) / (size_t)std::max(1, nc)) rt.emplace("mask_luma", 0, n);
    if (rt && rt->gpu()) {
        struct Push {
            uint32_t n, width, stride;
            int32_t r, g, b;
        } push{(uint32_t)n, 4096, (uint32_t)nc, r, g, b};
        const uint32_t rows = (uint32_t)((n + 4095) / 4096);
        if (gpu::run("mask_luma", {{m->data.data(), m->data.size() * sizeof(float)}}, {{out->data.data(), n * sizeof(float)}}, &push,
                     sizeof push, 4096 / 256, rows)) {
            rt->done(true);
            return p;
        }
    }
    const float* src = m->data.data();
    float* dst = out->data.data();
    parallelFor((long)n, 1 << 14, [&](long i0, long i1) {
        for (long i = i0; i < i1; ++i) {
            const float* px = src + (size_t)i * nc;
            const float vr = r >= 0 ? px[r] : 0.0f, vg = g >= 0 ? px[g] : 0.0f, vb = b >= 0 ? px[b] : 0.0f;
            dst[i] = kLumR * vr + kLumG * vg + kLumB * vb;
        }
    });
    if (rt) rt->done(false);
    return p;
}

MaskPlane nodeMatte(const RenderArgs& a, Node* self, int matteInput, const std::string& setting, const Box& R) {
    const RenderArgs plain{a.engine, a.frame, a.region};  // (the channels by their real names)
    if (matteFromStream(setting)) {
        Node* in = self->input((size_t)self->mainInput());
        return in ? maskPlane(plain.fetch(in, R), setting.substr(3)) : MaskPlane{std::make_shared<Image>(R, ChannelSet{}), -1};
    }
    Node* mk = matteInput >= 0 ? self->input((size_t)matteInput) : nullptr;
    return mk ? maskPlane(plain.fetch(mk, R), setting) : MaskPlane{};
}

EdgeMatte EdgeMatte::of(const RenderArgs& a, Node* self, int matteInput, const Box& R) {
    const std::string setting = self->params.str("matte_channel", "A");
    EdgeMatte m;
    m.invert = self->params.flag("matte_invert", false);
    if (matteFromStream(setting)) {
        const MaskPlane p = nodeMatte(a, self, matteInput, setting, R);
        m.img = p.img, m.ch = p.ch;
    } else if (Node* in = self->input((size_t)matteInput)) {
        m.img = a.fetch(in, R);
        m.ch = m.img->ch(resolveChannelName(setting));
    } else {
        m.img = a.fetch(self->input(0), R);
        m.ch = m.img->ch(self->type == "EdgeClean" ? "A" : resolveChannelName(setting));
    }
    return m;
}

std::vector<float> namedMatte(const RenderArgs& a, Node* self, int matteInput, const std::string& name, const Box& R) {
    const std::string setting = self->params.str(name + "_channel", "auto");
    std::vector<float> m;
    MaskPlane mp;
    if (setting == "auto" || setting.empty()) {
        Node* in = matteInput >= 0 ? self->input((size_t)matteInput) : nullptr;
        if (!in) return m;
        mp.img = a.fetch(in, R);
        mp.ch = mp.img->ch("A") >= 0 ? mp.img->ch("A") : mp.img->ch("R");
    } else {
        mp = nodeMatte(a, self, matteInput, setting, R);
        if (!mp.img) return m;
    }
    const bool inv = self->params.flag(name + "_invert", false);
    m.assign((size_t)R.area(), 0.0f);
    size_t i = 0;
    for (int y = R.y1; y < R.y2; ++y)
        for (int x = R.x1; x < R.x2; ++x, ++i) {
            const float v = std::clamp(mp.img->at(x, y, mp.ch), 0.0f, 1.0f);
            m[i] = inv ? 1.0f - v : v;
        }
    return m;
}

MaskMix MaskMix::setup(RenderArgs& a, Node* self, int maskInput) {
    MaskMix m;
    m.mix = std::clamp(self->params.num("mix", a.frame, 1.0), 0.0, 1.0);
    if (MaskPlane mp = nodeMatte(a, self, maskInput, maskSetting(self), a.region); mp.img) {
        m.mask = mp.img;
        m.maskCh = mp.ch;
        m.invert = self->params.flag("invert_mask", false);
        m.fringe = self->params.flag("fringe", false);
    }
    return m;
}

static inline int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

std::shared_ptr<Image> downsample(const Image& src, double s) {
    int f = std::max(1, (int)std::lround(1.0 / s));
    if (f == 1 || src.bounds.empty()) return std::make_shared<Image>(src);
    const Box& b = src.bounds;
    Box ob(floorDiv(b.x1, f), floorDiv(b.y1, f), floorDiv(b.x2 - 1, f) + 1, floorDiv(b.y2 - 1, f) + 1);
    auto out = std::make_shared<Image>(ob, src.channels);
    const int n = src.nch();
    const float inv = 1.0f / (float)(f * f);
    // output rows in parallel (each reads its own f source rows)
    parallelFor(ob.height(), 8, [&](long r0, long r1) {
        std::vector<float> acc((size_t)ob.width() * n);
        for (int oy = ob.y1 + (int)r0; oy < ob.y1 + (int)r1; ++oy) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int y = std::max(oy * f, b.y1); y < std::min((oy + 1) * f, b.y2); ++y) {
                const float* row = src.row(y);
                for (int x = b.x1; x < b.x2; ++x) {
                    float* a = &acc[(size_t)(floorDiv(x, f) - ob.x1) * n];
                    const float* p = row + (size_t)(x - b.x1) * n;
                    for (int c = 0; c < n; ++c) a[c] += p[c];
                }
            }
            float* o = out->row(oy);
            for (size_t i = 0; i < acc.size(); ++i) o[i] = acc[i] * inv;
        }
    });
    return out;
}

namespace {
std::mutex gStatM;
std::unordered_map<std::string, std::pair<FileStat, std::chrono::steady_clock::time_point>> gStats;
}  // namespace

FileStat fileStat(const std::string& path) {
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> l(gStatM);
        auto it = gStats.find(path);
        if (it != gStats.end() && now - it->second.second < std::chrono::milliseconds(1500)) return it->second.first;
    }
    FileStat st;
    std::error_code ec;
    auto t = std::filesystem::last_write_time(std::filesystem::path(path), ec);
    st.exists = !ec;
    if (!ec) st.mtime = (long long)t.time_since_epoch().count();
    std::lock_guard<std::mutex> l(gStatM);
    if (gStats.size() > 20000) gStats.clear();
    gStats[path] = {st, now};
    return st;
}

void forgetFileStats() {
    std::lock_guard<std::mutex> l(gStatM);
    gStats.clear();
}

std::string expandFramePattern(const std::string& pattern, int frame) {
    // %0Nd / %d
    static const std::regex printfRe("%0?(\\d*)d");
    std::smatch m;
    if (std::regex_search(pattern, m, printfRe)) {
        int width = m[1].length() ? std::stoi(m[1].str()) : 0;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%0*d", width, frame);
        return m.prefix().str() + buf + m.suffix().str();
    }
    // #### (one # per digit)
    static const std::regex hashRe("#+");
    if (std::regex_search(pattern, m, hashRe)) {
        int width = (int)m[0].length();
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%0*d", width, frame);
        return m.prefix().str() + buf + m.suffix().str();
    }
    return pattern;
}

namespace {

// Split a sequence pattern into prefix / suffix around the frame number and
// its padding. False when there is no "#" / "%d" in the file name.
bool splitPattern(const std::string& name, std::string& pre, std::string& suf, int& pad) {
    static const std::regex printfRe("%0?(\\d*)d");
    static const std::regex hashRe("#+");
    std::smatch m;
    if (std::regex_search(name, m, printfRe)) {
        pad = m[1].length() ? std::stoi(m[1].str()) : 1;
    } else if (std::regex_search(name, m, hashRe)) {
        pad = (int)m[0].length();
    } else {
        return false;
    }
    pre = m.prefix().str();
    suf = m.suffix().str();
    return true;
}

}  // namespace

bool sequenceRange(const std::string& pattern, int& first, int& last) {
    namespace fs = std::filesystem;
    fs::path p(pattern);
    std::string pre, suf;
    int pad = 0;
    if (!splitPattern(p.filename().string(), pre, suf, pad)) return false;
    fs::path dir = p.parent_path();
    if (dir.empty()) dir = ".";
    std::error_code ec;
    // (netpath: a network share's root, \\nas\d\, which std::filesystem's is_directory refuses on
    // Windows: every frame dropped from there became a Read of its own, #210)
    if (!netpath::isDirectory(dir.string())) return false;
    if (const std::string ds = dir.string(); netpath::isUncShareRoot(ds) && ds.back() != '/' && ds.back() != '\\') dir = fs::path(ds + "/");
    int lo = INT_MAX, hi = INT_MIN;
    for (auto& e : fs::directory_iterator(dir, ec)) {
        std::string n = e.path().filename().string();
        if (n.size() <= pre.size() + suf.size()) continue;
        if (n.compare(0, pre.size(), pre) != 0 || n.compare(n.size() - suf.size(), suf.size(), suf) != 0) continue;
        std::string mid = n.substr(pre.size(), n.size() - pre.size() - suf.size());
        bool neg = !mid.empty() && mid[0] == '-';
        std::string digits = neg ? mid.substr(1) : mid;
        if (digits.empty() || digits.size() > 9 || (int)mid.size() < pad) continue;
        bool ok = true;
        for (char ch : digits) ok = ok && std::isdigit((unsigned char)ch);
        if (!ok) continue;
        // Unpadded numbers longer than the padding are fine (frame 10000 of ####);
        // shorter or zero-padded-differently ones belong to another sequence.
        if ((int)mid.size() > pad && digits[0] == '0') continue;
        int f = std::stoi(digits) * (neg ? -1 : 1);
        lo = std::min(lo, f);
        hi = std::max(hi, f);
    }
    if (lo > hi) return false;
    first = lo;
    last = hi;
    return true;
}

// `name` in `file`'s folder. (By hand: fs::path rebuilds \\server\share as /server/share, #235.)
static std::string besideFile(const std::string& file, const std::string& name) {
    const std::string g = netpath::genericPath(file);
    const size_t slash = g.rfind('/');
    return slash == std::string::npos ? name : g.substr(0, slash + 1) + name;
}

std::string framePatternOf(const std::string& file) {
    namespace fs = std::filesystem;
    fs::path fp(file);
    std::string stem = fp.stem().string();
    size_t e = stem.size();
    while (e > 0 && std::isdigit((unsigned char)stem[e - 1])) --e;
    const size_t digits = stem.size() - e;
    if (digits == 0 || digits > 9) return "";
    return besideFile(file, stem.substr(0, e) + std::string(digits, '#') + fp.extension().string());
}

int frameNumberOf(const std::string& file) {
    const std::string stem = std::filesystem::path(file).stem().string();
    size_t e = stem.size();
    while (e > 0 && std::isdigit((unsigned char)stem[e - 1])) --e;
    if (e == stem.size() || stem.size() - e > 9) return INT_MIN;
    return std::stoi(stem.substr(e));
}

std::string sequencePatternFor(const std::string& file) {
    namespace fs = std::filesystem;
    // A movie is one file whatever its name ends in: clip_0042.mov stays clip_0042.mov (#225).
    if (movie::isMoviePath(file)) return file;
    fs::path fp(file);
    std::string stem = fp.stem().string();
    size_t e = stem.size();
    while (e > 0 && std::isdigit((unsigned char)stem[e - 1])) --e;
    // Any name ending in a frame number: shot.1001, shot_1001, shot-1001, shot1001, 1001 (#185).
    // Only a number that other files of the same name share makes a sequence (below).
    const size_t digits = stem.size() - e;
    if (digits == 0 || digits > 9) return file;
    std::string pattern = stem.substr(0, e) + std::string(stem.size() - e, '#') + fp.extension().string();
    const std::string full = besideFile(file, pattern);
    int a = 0, b = 0;
    if (!sequenceRange(full, a, b) || a == b) return file;  // a lone numbered file stays a still
    return full;
}

bool updateReadRange(Node* n) {
    if (!n || n->type != "Read" || !n->comp) return false;
    std::string f = n->params.str("file");
    if (f.empty()) return false;
    int a = 0, b = 0;
    if (movie::isMoviePath(f)) {
        try {
            a = 1;
            b = std::max(1, movie::probe(n->comp->resolvePath(f)).frames);
        } catch (const std::exception&) {
            return false;
        }
    } else if (!sequenceRange(n->comp->resolvePath(f), a, b))
        return false;
    n->params.data["first"] = a;
    n->params.data["last"] = b;
    n->params.data["origfirst"] = a;  // Original Range: what's on disk
    n->params.data["origlast"] = b;
    return true;
}

std::optional<std::pair<double, double>> nodeFrameRange(Node* n) {
    std::set<Node*> seen;
    std::function<std::optional<std::pair<double, double>>(Node*)> rec = [&](Node* x) -> std::optional<std::pair<double, double>> {
        if (!x || !seen.insert(x).second) return std::nullopt;
        if (x->type == "Read" && !x->disabled()) {
            if (!x->params.has("first") || !x->params.has("last")) return std::nullopt;
            double a = x->params.num("first", 0), b = x->params.num("last", 0), off = -x->params.num("frame_offset", 0, 0);
            std::string mode = x->params.str("frame_mode", "");
            if (mode == "offset") off = x->params.num("frame", 0, 0);
            else if (mode == "start at") off = x->params.num("frame", 0, a) - a;
            return std::make_pair(a + off, b + off);
        }
        if (!x->disabled()) {  // nodes that set their own range
            const Params& p = x->params;
            if (x->type == "FrameRange") return std::make_pair(p.num("first_frame", 0, 1), p.num("last_frame", 0, 100));
            if (x->type == "TimeClip") {
                const double a = p.num("first", 0, 1), b = p.num("last", 0, 100), s = p.has("frame") ? p.num("frame", 0, a) : a;
                return std::make_pair(s, s + (b - a));
            }
            if (x->type == "Retime") {
                const double inF = p.num("input.first", 0, 1), inL = p.num("input.last", 0, 100), outF = p.num("output.first", 0, inF);
                const double sp = p.num("speed", 0, 1);
                const double outL = p.has("output.last") ? p.num("output.last", 0, inL) : outF + (inL - inF) / (sp == 0 ? 1 : std::fabs(sp));
                return std::make_pair(std::min(outF, outL), std::max(outF, outL));
            }
            if (x->type == "AppendClip") {
                double at = p.num("firstFrame", 0, 1);
                const double start = at, dis = std::max(0.0, p.num("dissolve", 0, 0));
                int n = 0;
                for (Node* in : x->inputs) {
                    if (!in) continue;
                    auto ri = nodeFrameRange(in);  // (fresh: the same clip may come twice)
                    double a = ri ? ri->first : 1, b = ri ? ri->second : 1;
                    if (n++) at -= dis;
                    at += b - a + 1;
                }
                if (n) return std::make_pair(start, at - 1);
            }
        }
        std::optional<std::pair<double, double>> r;
        if (x->type == "Merge" && !x->disabled()) {  // the classic "range from": one input's range (B by default)
            Node* from = x->params.str("range_from", "B") == "A" ? (x->inputs.size() > 1 ? x->inputs[1] : nullptr)
                                                                  : (x->inputs.empty() ? nullptr : x->inputs[0]);
            return rec(from);
        }
        if (x->type == "AutoMatch") return rec(x->input((size_t)x->mainInput()));  // the other input is only measured
        for (int i = 0; i < (int)x->inputs.size(); ++i) {
            if (x->inputLabel(i) == "mask") continue;
            auto ri = rec(x->inputs[i]);
            if (!ri) continue;
            r = r ? std::make_pair(std::min(r->first, ri->first), std::max(r->second, ri->second)) : *ri;
            if (x->disabled()) break;  // a disabled node shows input 0
        }
        if ((x->type == "FlowRetime" || x->type == "RIFE") && !x->disabled()) {
            // the input range the retime reads, stretched by the speed
            const Params& p = x->params;
            if (p.has("input_first") && p.has("input_last"))
                r = std::make_pair(p.num("input_first", 0), std::max(p.num("input_first", 0), p.num("input_last", 0)));
            std::string timing = p.str("timing", "output speed");
            const char* sk = timing == "input speed" ? "input_speed" : "speed";
            if (r && timing != "frame" && !(p.has(sk) && params::isAnimated(p.data[sk]))) {
                double sp = std::fabs(p.num(sk, 0, 0.5));
                if (sp > 1e-6) r->second = r->first + std::floor((r->second - r->first) / sp + 1e-6);
            }
        }
        if (r && x->type == "TimeOffset" && !x->disabled()) {
            double o = x->params.num("offset", 0, 0);
            r->first += o;
            r->second += o;
        }
        return r;
    };
    return rec(n);
}

}  // namespace strata
