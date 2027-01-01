// Read, Write, Constant, CheckerBoard.
#include <set>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <list>
#include <future>
#include <map>
#include <mutex>
#include <optional>

#include "../core/Layers.h"
#include "../color/Color.h"
#include "../color/Hdr.h"
#include "../core/Expr.h"
#include "../core/Memory.h"
#include "../core/Platform.h"
#include "../io/ExrIO.h"
#include "../io/ImageIO.h"
#include "../io/MovieIO.h"
#include "../io/RasterIO.h"
#include "Cryptomatte.h"
#include "DeepNodes.h"
#include "DeepUtil.h"
#include "NodeUtils.h"

namespace strata {

namespace {

// Decoded files a Read keeps (playback reads ahead; a final render needs one or two): 5% of
// RAM, at most 3 GB. A 4.6K float frame is ~230 MB, so a small machine keeps a few.
size_t fileCacheBytes() {
    static const size_t b = [] {
        if (const char* e = std::getenv("STRATA_READ_CACHE_MB")) return (size_t)std::max(64L, std::atol(e)) << 20;
        // About a tenth of RAM, 512 MB to 16 GB. It was 5% up to 3 GB: a temporal node reading 25
        // frames of a 4.6K plate at proxy scale needs ~7 GB here, and below that each frame was
        // decoded again for every tile that asked for it.
        return (size_t)std::clamp(platform::physicalRamGB() * 1024 * 0.1, 512.0, 16384.0) << 20;
    }();
    return b;
}


// ------------------------------------------------------------------ Read
// the classic Read knobs:
//   file (#### or %04d for sequences), proxy (a smaller version, used when the
//   viewer works at a reduced scale), format (the file's size, filled in when a
//   file is picked; for proxies), first / last (Frame Range) with before / after
//   ("hold" | "loop" | "bounce" | "black" | "error"), frame_mode ("expression" |
//   "start at" | "offset") with frame (an expression, or a frame number),
//   origfirst / origlast (Original Range: the frames on disk), missing_frames
//   ("error" | "black" | "checkerboard" | "nearest frame"), colorspace (Input
//   Transform: "default" = float files in the working space, 8/16-bit ones in the
//   project's integer space), premultiplied (convert colour unpremultiplied),
//   raw (no conversion), auto_alpha (alpha = 1 when the file has none).
//   frame_offset (older comps: file frame = frame + offset) still reads.
class ReadNode : public Node {
public:
    int maxInputs() const override { return 0; }
    bool timeDependent() const override {
        std::string f = params.str("file");
        return f.find('#') != std::string::npos || f.find('%') != std::string::npos || movie::isMoviePath(f) ||
               Node::timeDependent();
    }
    bool isMovie() const { return movie::isMoviePath(params.str("file")); }
    void paramsChanged() override {  // reload: decoded files are read again
        forgetFileStats();
        std::lock_guard<std::mutex> l(m_);
        files_.clear();
        evicted_.clear();
        extra_ = 0;
    }
    // Clear Buffers: let the decoded files go too (they were the biggest thing it left behind).
    void clearCaches() override {
        std::lock_guard<std::mutex> l(m_);
        files_.clear();
        evicted_.clear();
        extra_ = 0;
    }

    // The file frame for timeline frame `frame`, or nullopt for "black".
    std::optional<int> fileFrame(double frame) const {
        const int t = (int)std::floor(frame + 0.5);
        const std::string mode = params.str("frame_mode", "");
        double f = t;
        if (mode == "expression") {
            std::string text = params.has("frame") && params.data["frame"].is_string() ? params.str("frame", "") : "";
            if (!text.empty()) {
                std::string err;
                f = expr::eval(text, frame, this, nullptr, t, &err);
                if (!err.empty()) throw RenderError(name + ": frame expression: " + err);
            }
        } else if (mode == "start at") {
            double first = params.num("first", frame, params.num("origfirst", frame, 1));
            f = t - frameValue(frame, first) + first;
        } else if (mode == "offset") {
            f = t - frameValue(frame, 0);
        } else
            f = t + params.num("frame_offset", frame, 0);
        int ff = (int)std::floor(f + 0.5);
        if (params.has("first") && params.has("last")) {
            const int a = (int)params.num("first", frame), b = std::max(a, (int)params.num("last", frame));
            const int len = b - a + 1;
            auto outside = [&](const std::string& m, bool before) -> std::optional<int> {
                if (m == "black") return std::nullopt;
                if (m == "error")
                    throw RenderError(name + ": frame " + std::to_string(ff) + (before ? " is before the first frame" : " is after the last frame"));
                if (m == "loop") return a + (((ff - a) % len) + len) % len;
                if (m == "bounce") {
                    if (len == 1) return a;
                    int p = 2 * (len - 1), k = (((ff - a) % p) + p) % p;
                    return a + (k < len ? k : p - k);
                }
                return before ? a : b;  // hold
            };
            if (ff < a) return outside(params.str("before", "hold"), true);
            if (ff > b) return outside(params.str("after", "hold"), false);
        } else if (params.has("first") && ff < (int)params.num("first", frame)) {
            if (params.str("before", "hold") == "black") return std::nullopt;
            ff = (int)params.num("first", frame);
        }
        if (isMovie() && (!params.has("first") || !params.has("last"))) {  // movie frames are numbered from 1
            int n = 1;
            try {
                n = std::max(1, movie::probe(pathOf(params.str("file"), 1)).frames);
            } catch (const std::exception&) {
            }
            ff = std::clamp(ff, 1, n);
        }
        return ff;
    }

    // The Frame knob as a number (it holds text in the panel, a number from scripts).
    double frameValue(double frame, double def) const {
        if (!params.has("frame")) return def;
        const json& v = params.data["frame"];
        if (v.is_string()) {
            try {
                return std::stod(v.get<std::string>());
            } catch (...) {
                std::string err;
                double r = expr::eval(v.get<std::string>(), frame, this, nullptr, def, &err);
                return err.empty() ? r : def;
            }
        }
        return params.num("frame", frame, def);
    }

    std::string pathOf(const std::string& pattern, int f) const { return comp->resolvePath(expandFramePattern(pattern, f)); }
    std::string path(int f) const { return pathOf(params.str("file"), f); }

    static bool isFloatFile(const std::string& p) { return raster::isFloatFile(p); }
    // The file's colour space ("" = no conversion).
    std::string sourceSpace(const std::string& p) const {
        if (params.flag("raw", false)) return "";
        std::string cs = params.str("colorspace", "default");
        if (cs == "default") cs = isFloatFile(p) ? color::workingOf(comp) : color::defaultIntegerSpace(comp);
        if (cs == color::workingOf(comp)) return isFloatFile(p) ? "" : cs;
        return cs;
    }

    // A missing frame's stand-in for "nearest frame": the closest one on disk.
    std::optional<int> nearestFrame(int ff) const {
        const std::string pat = params.str("file");
        int lo = (int)params.num("origfirst", 0, params.num("first", 0, ff - 500));
        int hi = (int)params.num("origlast", 0, params.num("last", 0, ff + 500));
        for (int d = 1; d <= 2000; ++d) {
            bool any = false;
            for (int g : {ff - d, ff + d}) {
                if (g < lo || g > hi) continue;
                any = true;
                std::error_code ec;
                if (fileStat(pathOf(pat, g)).exists) return g;
            }
            if (!any) break;
        }
        return std::nullopt;
    }

    // the classic checkerboard for missing frames.
    std::shared_ptr<ExrFile> checkerboard() const {
        auto f = std::make_shared<ExrFile>();
        f->format = comp ? comp->format : Format();
        if (params.has("format") && params.data["format"].is_array() && params.data["format"].size() >= 2) {
            f->format.width = params.data["format"][0].get<int>();
            f->format.height = params.data["format"][1].get<int>();
        }
        f->image = std::make_shared<Image>(f->format.box(), rgbaChannels());
        Image& im = *f->image;
        for (int y = 0; y < f->format.height; ++y)
            for (int x = 0; x < f->format.width; ++x) {
                float v = ((x / 64) + (y / 64)) % 2 ? 0.5f : 0.1f;
                float* p = im.px(x, y);
                p[0] = p[1] = p[2] = v;
                p[3] = 1;
            }
        return f;
    }

    // A frame's format, bounds and channels without decoding it, for an EXR on disk (the common
    // case) or a movie: from the headers alone. Asking a big
    // multi-layer EXR sequence for its formats (the timeline's disk cache scan, connecting a
    // noodle, the info panel) decoded every frame and pushed the viewed one out of the cache:
    // constant CPU and network use while idle (#83). Null: ask load() (proxies, other
    // formats, missing frames).
    std::optional<ExrHeader> peek(double frame, double scale) {
        auto ffo = fileFrame(frame);
        if (!ffo) return std::nullopt;
        if (scale < 1.0 && !params.str("proxy", "").empty()) return std::nullopt;
        const std::string p = path(*ffo);
        if (movie::isMoviePath(p)) return peekMovie(p, scale);
        std::string e = std::filesystem::path(p).extension().string();
        for (auto& c : e) c = (char)std::tolower((unsigned char)c);
        if (e != ".exr") return std::nullopt;
        const FileStat st = fileStat(p);
        if (!st.exists) return std::nullopt;
        const std::string hk = p + "@" + std::to_string(st.mtime);
        ExrHeader h;
        bool have = false;
        {
            std::lock_guard<std::mutex> l(m_);
            auto it = headers_.find(hk);
            if (it != headers_.end()) h = it->second, have = true;
        }
        if (!have) {
            try {
                h = readExrHeader(p);
            } catch (...) {
                return std::nullopt;  // load() reports it
            }
            std::lock_guard<std::mutex> l(m_);
            if (headers_.size() > 20000) headers_.clear();
            headers_[hk] = h;
        }
        return finishPeek(std::move(h), scale);
    }
    // A movie's frames all have the file's own size and channels, known once it's open. Asking for
    // them on every frame of playback (channels on the pipes, the info panel) decoded each one: over
    // 200 ms a frame for 4K H.265, on the UI thread (#225).
    std::optional<ExrHeader> peekMovie(const std::string& p, double scale) const {
        if (!fileStat(p).exists) return std::nullopt;
        try {
            const movie::Info i = movie::probe(p);
            if (i.width <= 0 || i.height <= 0) return std::nullopt;
            ExrHeader h;
            h.format.width = i.width, h.format.height = i.height, h.format.pixelAspect = i.aspect;
            h.bounds = h.format.box();
            h.channels = i.alpha ? rgbaChannels() : ChannelSet{"R", "G", "B"};
            return finishPeek(std::move(h), scale);
        } catch (const std::exception&) {
            return std::nullopt;  // load() reports it
        }
    }
    // Auto alpha and the proxy scale, as load() applies them.
    ExrHeader finishPeek(ExrHeader h, double scale) const {
        if (params.flag("auto_alpha", false) && channelIndex(h.channels, "A") < 0) h.channels.push_back("A");
        const int f = std::max(1, (int)std::lround(1.0 / scale));
        if (scale != 1.0) {  // as load() + downsample() give
            h.format = scaledFormat(h.format, scale);
            if (f > 1 && !h.bounds.empty()) {
                auto floorDiv = [](int a, int d) { return a >= 0 ? a / d : -((-a + d - 1) / d); };
                const Box& b = h.bounds;
                h.bounds = Box(floorDiv(b.x1, f), floorDiv(b.y1, f), floorDiv(b.x2 - 1, f) + 1, floorDiv(b.y2 - 1, f) + 1);
            }
        }
        return h;
    }

    // Decoded files (and their proxy-scale copies) are kept for a few frames;
    // the tile cache does the rest.
    // `only`: a file that isn't in the cache is decoded for these channels alone.
    std::shared_ptr<ExrFile> load(double frame, double scale = 1.0, const ChannelSet& only = {}) {
        auto ffo = fileFrame(frame);
        if (!ffo) return nullptr;
        int ff = *ffo;
        // proxy: a smaller file standing in when working below full size
        const std::string proxy = params.str("proxy", "");
        const bool useProxy = scale < 1.0 && !proxy.empty();
        std::string p = useProxy ? pathOf(proxy, ff) : path(ff);
        std::string ms = params.str("missing_frames", "error");
        {
            std::error_code ec;
            if (!fileStat(p).exists) {
                if (ms == "black") return nullptr;
                if (ms == "checkerboard") {
                    auto c = checkerboard();
                    if (scale != 1.0) {
                        auto r = std::make_shared<ExrFile>(*c);
                        r->image = downsample(*c->image, scale);
                        r->format = scaledFormat(c->format, scale);
                        return r;
                    }
                    return c;
                }
                if (ms == "nearest frame") {
                    if (auto g = nearestFrame(ff)) {
                        ff = *g;
                        p = useProxy ? pathOf(proxy, ff) : path(ff);
                    }
                }
                if (!fileStat(p).exists) throw RenderError(name + ": file not found: " + p);
            }
        }
        const bool premult = params.flag("premultiplied", false), autoAlpha = params.flag("auto_alpha", false);
        std::string cs = sourceSpace(p);
        std::string working = color::workingOf(comp);
        std::string key0 = p + "|" + cs + "|" + working + "|" + color::configOf(comp) + (premult ? "|pm" : "") + (autoAlpha ? "|aa" : "");
        const bool mov = movie::isMoviePath(p);
        if (mov) key0 += "#" + std::to_string(ff);
        {  // a file written again (a re-render) must not come back from the cache
            FileStat st = fileStat(p);
            if (st.exists) key0 += "@" + std::to_string(st.mtime);
        }
        std::string key = scale == 1.0 ? key0 : key0 + "@" + std::to_string(scale);
        if (auto hit = cached(key)) return hit;
        if (!only.empty() && !cached(key0)) {
            std::set<std::string> ls;  // (the reader takes whole layers)
            for (auto& c : only) ls.insert(layers::layerOf(c));
            std::string part = "|only";
            for (auto& l : ls) part += ":" + l;
            key0 += part, key += part;
        }
        // Decoded outside the lock, so several frames (playback read-ahead) decode at once;
        // callers wanting the same file wait for the one decode.
        std::shared_ptr<ExrFile> full = once(key0, [&]() -> std::shared_ptr<ExrFile> {
            std::shared_ptr<ExrFile> full;
            ReadOptions o;
            o.raw = cs.empty() || premult;  // premultiplied: convert below, with the colour unpremultiplied
            o.only = only;
            color::TransformPtr t;
            if (!cs.empty()) {
                std::string err;
                t = color::convert(color::configOf(comp), cs, working, &err);
                if (!t) throw RenderError(name + ": " + err);
                if (!premult) o.decode = [t](float* rgb, long n, int stride) { t->apply(rgb, n, stride); };
            }
            if (mov) {
                full = std::make_shared<ExrFile>(fromRaster(*movie::readFrame(p, ff - 1), o));
                try {
                    full->format.pixelAspect = movie::probe(p).aspect;
                } catch (const std::exception&) {
                }
            } else {
                if (std::getenv("STRATA_DEBUG_READS")) std::fprintf(stderr, "read: decoding %s\n", p.c_str());
                full = std::make_shared<ExrFile>(readImage(p, o));
                if (!full->metadata.empty()) crypto::registerMetadata(full->metadata);  // Cryptomatte names
            }
            Image& im = *full->image;
            if (t && premult) {  // unpremultiply, convert, premultiply again
                const int A = im.ch("A");
                if (A >= 0) unpremultRGB(im, A);
                color::apply(*t, im, false);
                if (A >= 0) premultRGB(im, A);
            } else if (t && isFloatFile(p))
                color::apply(*t, im, false);  // EXR / HDR: decode isn't used
            if (autoAlpha && im.ch("A") < 0) {  // no alpha in the file: an opaque one
                ChannelSet cs2 = im.channels;
                cs2.push_back("A");
                auto with = std::make_shared<Image>(im.bounds, cs2);
                with->copyFrom(im);
                const int A = with->ch("A");
                for (int y = im.bounds.y1; y < im.bounds.y2; ++y)
                    for (int x = im.bounds.x1; x < im.bounds.x2; ++x) with->px(x, y)[A] = 1;
                full->image = with;
            }
            return full;
        });
        if (scale == 1.0 && !useProxy) return full;
        return once(key, [&]() -> std::shared_ptr<ExrFile> {
            demote(key0);  // working at a proxy scale: the full file goes first when memory runs short
            if (useProxy) {
                // the proxy stands in for the full image at this scale: fit it to the scaled format
                Format fullFmt = comp ? comp->format : full->format;
                if (params.has("format") && params.data["format"].is_array() && params.data["format"].size() >= 2) {
                    fullFmt.width = params.data["format"][0].get<int>();
                    fullFmt.height = params.data["format"][1].get<int>();
                }
                Format target = scaledFormat(fullFmt, scale);
                auto r = std::make_shared<ExrFile>(*full);
                r->image = resizeTo(*full->image, full->format, target);
                r->format = target;
                return r;
            }
            auto r = std::make_shared<ExrFile>(*full);
            r->image = downsample(*full->image, scale);
            r->format = scaledFormat(full->format, scale);
            return r;
        });
    }

    // A decoded file from the cache (most recent first), or null.
    std::shared_ptr<ExrFile> cached(const std::string& k) {
        std::lock_guard<std::mutex> l(m_);
        for (auto it = files_.begin(); it != files_.end(); ++it)
            if (it->first == k) {
                files_.splice(files_.begin(), files_, it);
                return files_.front().second;
            }
        return nullptr;
    }

    // Move a decoded file to the end of the cache, the first to go.
    void demote(const std::string& k) {
        std::lock_guard<std::mutex> l(m_);
        for (auto it = files_.begin(); it != files_.end(); ++it)
            if (it->first == k) {
                files_.splice(files_.end(), files_, it);
                return;
            }
    }

    // `make` runs once per key at a time: others asking meanwhile wait for its result (or error).
    template <class Make>
    std::shared_ptr<ExrFile> once(const std::string& k, Make&& make) {
        std::shared_future<std::shared_ptr<ExrFile>> wait;
        std::promise<std::shared_ptr<ExrFile>> mine;
        {
            std::lock_guard<std::mutex> l(m_);
            for (auto it = files_.begin(); it != files_.end(); ++it)
                if (it->first == k) {
                    files_.splice(files_.begin(), files_, it);
                    return files_.front().second;
                }
            auto in = inflight_.find(k);
            if (in != inflight_.end()) wait = in->second;
            else inflight_[k] = mine.get_future().share();
        }
        if (wait.valid()) return wait.get();
        std::shared_ptr<ExrFile> r;
        try {
            r = make();
        } catch (...) {
            std::lock_guard<std::mutex> l(m_);
            inflight_.erase(k);
            mine.set_exception(std::current_exception());
            throw;
        }
        {
            std::lock_guard<std::mutex> l(m_);
            inflight_.erase(k);
            files_.emplace_front(k, r);
            const size_t rb = r && r->image ? r->image->bytes() : 0;
            // Decoded again seconds after it was let go: the frames this render reads in turn don't fit
            // (a temporal node over big files), and every tile would decode them all again - a full-size
            // TemporalTracer frame decoded 1,000 files for its 25, for minutes. The budget grows to hold
            // them, while there's memory free.
            const auto now = std::chrono::steady_clock::now();
            if (auto ev = evicted_.find(k); ev != evicted_.end()) {
                // (within seconds: a render thrashing. Playback looping a range comes back to a frame
                // much later, and its own frame cache holds the results anyway.)
                if (now - ev->second < std::chrono::seconds(10)) {
                    const double room = platform::availableRamGB() * (1u << 30) / 2;  // at most half what's free
                    if ((double)(extra_ + rb) < room) extra_ += rb;
                }
                evicted_.erase(ev);
            }
            // Memory getting short (under 3 GB free, as the playback frame cache keeps): give the grown
            // part back, so a temporal render earlier in the session can't hold it for good.
            if (extra_ && platform::availableRamGB() < 3.0) extra_ = 0;
            // keep recent files within a memory budget (several frames ahead during playback)
            size_t bytes = 0, n = 0;
            const size_t budget = fileCacheBytes() + extra_;
            for (auto it = files_.begin(); it != files_.end();) {
                bytes += it->second && it->second->image ? it->second->image->bytes() : 0;
                // (up to 128 entries: a 24-frame trail at proxy scale holds 50 - full and scaled - and
                // the old limit of 32 decoded frames again mid-render however much memory was free)
                if (++n > 2 && (bytes > budget || n > 128)) {
                    if (evicted_.size() > 4096) evicted_.clear();
                    evicted_[it->first] = now;
                    it = files_.erase(it);
                } else
                    ++it;
            }
        }
        mine.set_value(r);
        memory::check();  // (rate-limited) every Read's files, the render caches: within the RAM budget
        return r;
    }

    static void unpremultRGB(Image& im, int A) {
        for (int y = im.bounds.y1; y < im.bounds.y2; ++y)
            for (int x = im.bounds.x1; x < im.bounds.x2; ++x) {
                float* p = im.px(x, y);
                if (p[A] > 1e-8f)
                    for (int c = 0; c < im.nch(); ++c)
                        if (c != A && (im.channels[c] == "R" || im.channels[c] == "G" || im.channels[c] == "B")) p[c] /= p[A];
            }
    }
    static void premultRGB(Image& im, int A) {
        for (int y = im.bounds.y1; y < im.bounds.y2; ++y)
            for (int x = im.bounds.x1; x < im.bounds.x2; ++x) {
                float* p = im.px(x, y);
                for (int c = 0; c < im.nch(); ++c)
                    if (c != A && (im.channels[c] == "R" || im.channels[c] == "G" || im.channels[c] == "B")) p[c] *= p[A];
            }
    }
    // A box / bilinear resize of a whole frame to another format.
    static std::shared_ptr<Image> resizeTo(const Image& src, const Format& from, const Format& to) {
        auto out = std::make_shared<Image>(to.box(), src.channels);
        const double sx = (double)from.width / to.width, sy = (double)from.height / to.height;
        const int n = src.nch();
        for (int y = 0; y < to.height; ++y)
            for (int x = 0; x < to.width; ++x) {
                float* o = out->px(x, y);
                // the source pixels under this one (at least one, bilinear when enlarging)
                double x0 = x * sx, x1 = (x + 1) * sx, y0 = y * sy, y1 = (y + 1) * sy;
                int ix0 = (int)std::floor(x0), ix1 = std::max(ix0 + 1, (int)std::ceil(x1));
                int iy0 = (int)std::floor(y0), iy1 = std::max(iy0 + 1, (int)std::ceil(y1));
                double wsum = 0;
                for (int j = iy0; j < iy1; ++j)
                    for (int i = ix0; i < ix1; ++i) {
                        if (!src.bounds.contains(i, j)) continue;
                        double w = (std::min<double>(i + 1, std::max(x1, x0 + 1)) - std::max<double>(i, x0)) *
                                   (std::min<double>(j + 1, std::max(y1, y0 + 1)) - std::max<double>(j, y0));
                        if (w <= 0) continue;
                        const float* s = src.px(i, j);
                        for (int c = 0; c < n; ++c) o[c] += (float)(w * s[c]);
                        wsum += w;
                    }
                if (wsum > 0)
                    for (int c = 0; c < n; ++c) o[c] = (float)(o[c] / wsum);
            }
        return out;
    }

    Box dod(Engine& e, double frame) override {
        if (auto h = peek(frame, e.scale())) return h->bounds;
        auto f = load(frame, e.scale());
        return f ? f->image->bounds : Box();
    }
    ChannelSet channels(Engine& e, double frame) override {
        if (auto h = peek(frame, e.scale())) return h->channels;
        auto f = load(frame, e.scale());
        return f ? f->image->channels : rgbaChannels();
    }
    Format format(Engine& e, double frame) override {
        Format r = scaledFormat(comp ? comp->format : Format(), e.scale());
        if (auto h = peek(frame, e.scale())) r = h->format;
        else if (auto f = load(frame, e.scale())) r = f->format;
        // files that don't say (PNG, most plates) or say it wrong: the knob (0: as the file has it)
        if (const double par = params.num("pixel_aspect", frame, 0); par > 0.01 && par < 100) r.pixelAspect = par;
        return r;
    }
    // The frame's metadata (#99), as the Metadata tab lists it: input/... facts about the file and,
    // for EXRs, its header attributes as exr/<name> (from the header alone: no pixels are decoded).
    json metadata(double frame) override {
        json md = json::object();
        auto ff = fileFrame(frame);
        if (!ff) return md;
        const std::string p = path(*ff);
        md["input/filename"] = p;
        md["input/frame"] = *ff;
        if (auto h = peek(frame, 1.0)) {
            md["input/width"] = h->format.width;
            md["input/height"] = h->format.height;
            md["input/pixel_aspect"] = h->format.pixelAspect;
            if (h->attributes.is_object())
                for (auto& [k, v] : h->attributes.items()) md["exr/" + k] = v;
        }
        return md;
    }
    json info(Engine& e, double frame) override {
        json j = json::object();
        auto ff = fileFrame(frame);
        if (!ff) return j;
        j["path"] = path(*ff);
        j["file_frame"] = *ff;
        auto f = load(frame, 1.0);
        if (!f) return j;
        j["format"] = {f->format.width, f->format.height};
        j["pixel_aspect"] = f->format.pixelAspect;
        j["bbox"] = {f->image->bounds.x1, f->image->bounds.y1, f->image->bounds.x2, f->image->bounds.y2};
        json md = json::object();  // as the classic Metadata tab lists it
        md["input/filename"] = path(*ff);
        md["input/frame"] = *ff;
        md["input/width"] = f->format.width;
        md["input/height"] = f->format.height;
        md["input/pixel_aspect"] = f->format.pixelAspect;
        if (!f->compression.empty()) md["exr/compression"] = f->compression;
        if (f->deep) md["exr/deep"] = "flattened (samples composited front to back; depth.Z = nearest)";
        {
            std::error_code ec;
            auto sz = std::filesystem::file_size(path(*ff), ec);
            if (!ec) md["input/filesize"] = (long long)sz;
        }
        for (auto& [k, v] : f->metadata) md[(k.find('/') == std::string::npos ? "exr/" : "") + k] = v;
        if (f->attributes.is_object())
            for (auto& [k, v] : f->attributes.items()) md["exr/" + k] = v;
        j["channels"] = f->image->channels;
        j["metadata"] = md;
        (void)e;
        return j;
    }
    uint64_t localHash(double frame) const override {
        uint64_t h = Node::localHash(frame);
        auto ff = fileFrame(frame);
        if (!ff) return hashCombine(h, 0xb1ac);
        std::string p = path(*ff);
        h = hashString(p, h);
        if (movie::isMoviePath(p)) h = hashCombine(h, (uint64_t)*ff);
        FileStat st = fileStat(p);
        if (st.exists) h = hashCombine(h, (uint64_t)st.mtime);
        else h = hashCombine(h, 0x6d697373);  // missing: what it shows depends on missing_frames
        return h;
    }
    LayerDrop layerDrop() const override { return LayerDrop::Named; }
    void render(RenderArgs& a, Image& out) override {
        // most of the file's channels aren't wanted (Engine::focus): only the layers that are get decoded
        ChannelSet some;
        if (auto h = peek(a.frame, 1.0); h && h->channels.size() >= 2 * out.channels.size()) some = out.channels;
        auto f = load(a.frame, a.engine.scale(), some);
        if (f) out.copyFrom(*f->image);
    }
    ImagePtr heldFrame(Engine& e, double frame, const ChannelSet& only) override {
        // A big file with many layers: only the wanted ones are decoded, unless all of it is in the cache.
        // (Smaller files are decoded whole: the frame's own render wants the rest soon, from the cache.)
        ChannelSet some;
        if (auto h = peek(frame, 1.0); h && h->channels.size() >= 3 * (only.size() + 1) &&
                                       (size_t)std::max<long>(0, h->bounds.area()) * h->channels.size() * sizeof(float) * 8 > fileCacheBytes())
            some = only;
        auto f = load(frame, e.scale(), some);
        return f ? f->image : nullptr;
    }

private:
    std::mutex m_;
    std::list<std::pair<std::string, std::shared_ptr<ExrFile>>> files_;
    std::map<std::string, std::shared_future<std::shared_ptr<ExrFile>>> inflight_;
    std::map<std::string, std::chrono::steady_clock::time_point> evicted_;  // recently let go (for extra_)
    size_t extra_ = 0;  // budget added because files were decoded again soon after going
    std::map<std::string, ExrHeader> headers_;  // path@mtime -> what its headers say (peek)

    // In the process's memory budget: under pressure the least recently used files go first (the
    // last two stay: the frame being rendered and the next).
    size_t heldBytes() {
        std::lock_guard<std::mutex> l(m_);
        size_t b = 0;
        for (auto& [k, f] : files_) b += f && f->image ? f->image->bytes() : 0;
        return b;
    }
    size_t trimFiles(size_t want) {
        std::lock_guard<std::mutex> l(m_);
        size_t freed = 0;
        while (freed < want && files_.size() > 2) {
            auto& f = files_.back().second;
            freed += f && f->image ? f->image->bytes() : 0;
            files_.pop_back();
        }
        extra_ = 0;  // (no growing back past what's free)
        return freed;
    }
    memory::Pool pool_{"Read files", memory::Refill::Decode, [this] { return heldBytes(); }, [this](size_t w) { return trimFiles(w); }};
};

// ------------------------------------------------------------------ DeepRead
// Read's file, frame range, missing frames and input transform knobs, plus part (the deep part to
// read, "" = the first). The samples stay samples for deep nodes; everything else sees them
// flattened. Missing frames: "checkerboard" gives black, as a deep checkerboard means nothing.
// Below full resolution (proxy, the viewer's scale) each pixel takes the samples of the one under
// its centre.
class DeepReadNode : public ReadNode {
public:
    bool isDeep() const override { return true; }
    LayerDrop layerDrop() const override { return LayerDrop::No; }
    ImagePtr heldFrame(Engine&, double, const ChannelSet&) override { return nullptr; }
    void paramsChanged() override {
        ReadNode::paramsChanged();
        std::lock_guard<std::mutex> l(dm_);
        frames_.clear();
        dheaders_.clear();
    }

    // The file for `frame`, or "" for black.
    std::string filePath(double frame) const {
        auto ff = fileFrame(frame);
        if (!ff) return "";
        std::string p = path(*ff);
        if (!fileStat(p).exists) {
            const std::string ms = params.str("missing_frames", "error");
            if (ms == "black" || ms == "checkerboard") return "";
            if (ms == "nearest frame")
                if (auto g = nearestFrame(*ff)) p = path(*g);
            if (!fileStat(p).exists) throw RenderError(name + ": file not found: " + p);
        }
        return p;
    }
    std::string keyOf(const std::string& p) const {
        return p + "@" + std::to_string(fileStat(p).mtime) + "|" + params.str("part", "");
    }

    std::optional<DeepExrHeader> header(double frame) {
        const std::string p = filePath(frame);
        if (p.empty()) return std::nullopt;
        const std::string k = keyOf(p);
        {
            std::lock_guard<std::mutex> l(dm_);
            auto it = dheaders_.find(k);
            if (it != dheaders_.end()) return it->second;
        }
        DeepExrHeader h = readDeepExrHeader(p, params.str("part", ""));
        std::lock_guard<std::mutex> l(dm_);
        if (dheaders_.size() > 20000) dheaders_.clear();
        dheaders_[k] = h;
        return h;
    }
    static int factor(double scale) { return std::max(1, (int)std::lround(1.0 / scale)); }
    static Box scaledBox(const Box& b, int f) {
        if (f == 1 || b.empty()) return b;
        auto fd = [](int a, int d) { return a >= 0 ? a / d : -((-a + d - 1) / d); };
        return Box(fd(b.x1, f), fd(b.y1, f), fd(b.x2 - 1, f) + 1, fd(b.y2 - 1, f) + 1);
    }

    // The frame's samples at `scale` (null: black), decoded once and kept for a few frames.
    DeepPtr loadDeep(double frame, double scale) {
        const std::string p = filePath(frame);
        if (p.empty()) return nullptr;
        const std::string cs = sourceSpace(p), working = color::workingOf(comp);
        const std::string key0 = keyOf(p) + "|" + cs + "|" + working + "|" + color::configOf(comp);
        const int f = factor(scale);
        const std::string key = key0 + "@" + std::to_string(f);
        auto find = [&](const std::string& k) -> DeepPtr {
            std::lock_guard<std::mutex> l(dm_);
            for (auto it = frames_.begin(); it != frames_.end(); ++it)
                if (it->first == k) {
                    frames_.splice(frames_.begin(), frames_, it);
                    return frames_.front().second;
                }
            return nullptr;
        };
        auto keep = [&](const std::string& k, DeepPtr d) {
            {
                std::lock_guard<std::mutex> l(dm_);
                frames_.emplace_front(k, d);
                size_t bytes = 0, n = 0;
                for (auto it = frames_.begin(); it != frames_.end();) {
                    bytes += it->second->bytes();
                    if (++n > 2 && (bytes > fileCacheBytes() || n > 8)) it = frames_.erase(it);
                    else ++it;
                }
            }
            memory::check();
        };
        if (DeepPtr hit = find(key)) return hit;
        std::lock_guard<std::mutex> once(loadM_);  // one decode at a time: deep frames are big
        if (DeepPtr hit = find(key)) return hit;
        DeepPtr full = find(key0 + "@1");
        if (!full) {
            DeepExrFile file = readDeepExr(p, params.str("part", ""));
            if (!cs.empty()) {
                std::string err;
                auto t = color::convert(color::configOf(comp), cs, working, &err);
                if (!t) throw RenderError(name + ": " + err);
                convertDeepColour(*file.image, *t);
            }
            full = file.image;
            keep(key0 + "@1", full);
        }
        if (f == 1) return full;
        // each scaled pixel takes the samples under its centre
        const Box sb = scaledBox(full->bounds, f);
        auto r = std::make_shared<DeepImage>(sb, full->channels);
        const size_t nc = r->channels.size();
        for (int y = sb.y1; y < sb.y2; ++y)
            for (int x = sb.x1; x < sb.x2; ++x) {
                const int sx = x * f + f / 2, sy = y * f + f / 2;
                const int n = full->count(sx, sy);
                float* d = r->newPixel(n);
                if (n) std::memcpy(d, full->sample(sx, sy), sizeof(float) * n * nc);
            }
        r->finish();
        keep(key, r);
        return r;
    }

    Box dod(Engine& e, double frame) override {
        auto h = header(frame);
        return h ? scaledBox(h->bounds, factor(e.scale())) : Box();
    }
    ChannelSet deepChannels(Engine&, double frame) override {
        auto h = header(frame);
        return h ? h->channels : deepChannelsOf(rgbaChannels());
    }
    ChannelSet channels(Engine& e, double frame) override { return flatChannelsOf(deepChannels(e, frame)); }
    Format format(Engine& e, double frame) override {
        std::optional<DeepExrHeader> h;
        try {
            h = header(frame);
        } catch (const RenderError&) {
        }
        return scaledFormat(h ? h->format : (comp ? comp->format : Format()), e.scale());
    }
    json info(Engine& e, double frame) override {
        json j = json::object();
        auto ff = fileFrame(frame);
        if (!ff) return j;
        j["path"] = path(*ff);
        j["file_frame"] = *ff;
        auto h = header(frame);
        if (!h) return j;
        j["format"] = {h->format.width, h->format.height};
        j["pixel_aspect"] = h->format.pixelAspect;
        j["bbox"] = {h->bounds.x1, h->bounds.y1, h->bounds.x2, h->bounds.y2};
        j["channels"] = h->channels;
        json md = json::object();
        md["input/filename"] = path(*ff);
        md["input/frame"] = *ff;
        md["input/width"] = h->format.width;
        md["input/height"] = h->format.height;
        md["exr/compression"] = h->compression;
        md["exr/deep_part"] = h->part;
        md["exr/deep_parts"] = h->deepParts;
        if (DeepPtr d = loadDeep(frame, 1.0)) {
            const DeepStats st = deepStats(*d);
            md["deep/samples"] = (long long)st.samples;
            md["deep/max_samples_per_pixel"] = st.maxPerPixel;
            md["deep/depth_range"] = {st.zMin, st.zMax};
        }
        if (h->attributes.is_object())
            for (auto& [k, v] : h->attributes.items()) md["exr/" + k] = v;
        j["metadata"] = md;
        (void)e;
        return j;
    }
    void renderDeep(RenderArgs& a, DeepImage& out) override {
        DeepPtr d = loadDeep(a.frame, a.engine.scale());
        if (!d) return;
        out = std::move(*DeepImage::crop(*d, out.bounds, out.channels));
    }
    void render(RenderArgs& a, Image& out) override { renderDeepFlattened(this, a, out); }

private:
    std::mutex dm_, loadM_;
    std::list<std::pair<std::string, DeepPtr>> frames_;
    std::map<std::string, DeepExrHeader> dheaders_;
    memory::Pool deepPool_{"DeepRead frames", memory::Refill::Decode,
                           [this] {
                               std::lock_guard<std::mutex> l(dm_);
                               size_t b = 0;
                               for (auto& [k, d] : frames_) b += d->bytes();
                               return b;
                           },
                           [this](size_t want) {
                               std::lock_guard<std::mutex> l(dm_);
                               size_t freed = 0;
                               while (freed < want && frames_.size() > 2) {
                                   freed += frames_.back().second->bytes();
                                   frames_.pop_back();
                               }
                               return freed;
                           }};
};

// ------------------------------------------------------------------ Write
// params: file, channels ("all" | "rgba" | "rgb" | list), datatype ("half" |
//         "float"), compression (none rle zips zip piz pxr24 b44 b44a dwaa dwab),
//         dwa_level, data_window ("format" | "bbox"), bit_depth ("default" | 8 |
//         10 | 12 | 16 | "32 float"; DPX / TIFF / PNG), tiff_compression,
//         raw (skip linear->sRGB for 8-bit formats), disable; movies: codec, quality,
//         and for h.264 / h.265 encoder, rate_control, bitrate, h264_profile /
//         h265_profile, encoder_speed, keyframes, hdr with hdr_white / hdr_peak (nits); deep (EXR: the input's deep samples as a
//         deep scanline EXR, see writeDeepFrame)
class WriteNode : public Node {
public:
    int identityInput(double) override { return 0; }
    void render(RenderArgs&, Image&) override {}
    bool isExecutable() const override { return !params.flag("disable", false); }

    void beginExecute(Engine&, double, double) override {
        session_ = true;
        movie_.reset();
    }
    void finishExecute(bool) override {
        session_ = false;
        auto m = std::move(movie_);
        if (m) m->close();
    }

    // the classic file type: picking one sets the file's extension; typing a file
    // with another extension picks its type.
    void paramsChanged() override {
        std::string f = params.str("file"), t = params.str("file_type", "");
        auto dot = f.rfind('.');
        std::string ext = dot == std::string::npos ? "" : f.substr(dot + 1);
        for (auto& ch : ext) ch = (char)std::tolower((unsigned char)ch);
        if (!t.empty() && t != lastType_ && !f.empty()) {
            std::string want = t == "jpeg" ? "jpg" : t == "targa" ? "tga" : t == "tiff" ? "tif" : t;
            if (ext != want && !(t == "tiff" && ext == "tiff") && !(t == "jpeg" && ext == "jpeg"))
                params.data["file"] = (dot == std::string::npos ? f : f.substr(0, dot)) + "." + want;
        } else if (f != lastFile_ && !ext.empty() && params.has("file_type")) {
            std::string ty = ext == "jpg" ? "jpeg" : ext == "tga" ? "targa" : ext == "tif" ? "tiff" : ext;
            params.data["file_type"] = ty;
        }
        lastType_ = params.str("file_type", "");
        lastFile_ = params.str("file");
    }
    void init() override {
        lastType_ = params.str("file_type", "");
        lastFile_ = params.str("file");
    }

    void execute(Engine& e, double frame) override {
        // the classic "limit to range": frames outside it aren't written
        if (params.flag("use_limit", false) &&
            (frame < params.num("first", frame, -1e30) - 1e-9 || frame > params.num("last", frame, 1e30) + 1e-9))
            return;
        Node* in = input(0);
        if (!in) throw RenderError(name + ": no input connected");
        std::string pattern = params.str("file");
        if (pattern.empty()) throw RenderError(name + ": no output file set");
        std::string p = comp->resolvePath(expandFramePattern(pattern, (int)std::floor(frame + 0.5)));
        if (params.flag("deep", false) && writesDeep(p)) {
            writeDeepFrame(this, e, in, frame, p);
            return;
        }

        Format fmt = in->format(e, frame);
        ChannelSet avail = e.channels(in, frame);
        ChannelSet want = parseChannels(params, "channels", "all", avail);
        bool bboxWindow = params.str("data_window", "format") == "bbox";
        ImagePtr img = e.renderRegion(in, frame, bboxWindow ? e.dod(in, frame) : fmt.box());
        Image sel(img->bounds, want);
        sel.copyFrom(*img);

        WriteOptions o;
        std::string bd = params.str("bit_depth", "default");
        o.bitDepth = bd == "default" ? 0 : bd == "32 float" ? 32 : std::atoi(bd.c_str());
        o.tiffCompression = params.str("tiff_compression", "zip");
        o.fps = comp->fps;
        o.exrType = params.str("datatype", "half") == "float" ? ExrPixelType::Float : ExrPixelType::Half;
        o.compression = params.str("compression", "zip");
        o.dwaLevel = (float)params.num("dwa_level", frame, 45.0);
        o.exrBboxDataWindow = params.str("data_window", "format") == "bbox";
        o.raw = params.flag("raw", false);
        {  // timecode from upstream (AddTimeCode), and the rest of the metadata (#99), for the file's header
            const json md = in->metadata(frame);
            if (params.str("metadata", "all") == "all" && md.is_object()) o.metadata = md;
            if (md.is_object() && md.contains("timecode") && md["timecode"].is_string()) {
                o.timecode = md["timecode"].get<std::string>();
                o.timecodeFps = md.value("fps", comp->fps);
            }
        }
        // the file's colour encoding
        auto encodeFor = [&](const std::string& path, Image& im, WriteOptions& wo, const std::string& csKnob) {
            if (wo.raw) return;
            bool fl = writesFloat(path, wo);
            std::string cs = params.str(csKnob, "default");
            std::string working = color::workingOf(comp);
            // an HDR movie with the default Output Transform: Welder encodes PQ / HLG itself. With one picked
            // (a config's own Rec.2100 space, say) or raw data on, the pixels go in as they are and are only tagged.
            const color::Hdr hdr = cs == "default" && movie::isMoviePath(path) ? movieHdr() : color::Hdr::None;
            if (hdr != color::Hdr::None) cs = color::kLinearRec709;
            else if (cs == "default") cs = fl ? working : color::defaultIntegerSpace(comp);
            std::string err;
            auto t = color::convert(color::configOf(comp), working, cs, &err);
            if (!t) throw RenderError(name + ": " + err);
            if (hdr != color::Hdr::None) {
                const double white = std::max(1.0, params.num("hdr_white", frame, 203)), peak = params.num("hdr_peak", frame, 1000);
                wo.encode = [=](float* rgb, long n, int stride) {
                    if (!t->identity) t->apply(rgb, n, stride);
                    color::encodeHdr(hdr, white, peak, rgb, n, stride);
                };
            } else if (fl) color::apply(*t, im, false);
            else wo.encode = [t](float* rgb, long n, int stride) { t->apply(rgb, n, stride); };
        };
        encodeFor(p, sel, o, "colorspace");
        if (movie::isMoviePath(p)) writeMovie(p, sel, fmt, o, frame);
        else writeImage(p, sel, fmt, o);
        if (!session_ && movie_) finishExecute(true);  // a lone frame: a one-frame movie
    }

private:
    std::unique_ptr<movie::Writer> movie_;
    bool session_ = false;

    // deep samples only go to EXR
    static bool writesDeep(const std::string& p) {
        auto dot = p.rfind('.');
        std::string ext = dot == std::string::npos ? "" : p.substr(dot + 1);
        for (auto& ch : ext) ch = (char)std::tolower((unsigned char)ch);
        return ext == "exr";
    }
    std::string lastType_, lastFile_;

    color::Hdr movieHdr() const {
        if (params.str("codec", "prores 422 hq") != "h.265") return color::Hdr::None;
        const std::string h = params.str("hdr", "off");
        return h == "hdr10 (pq)" ? color::Hdr::PQ : h == "hlg" ? color::Hdr::HLG : color::Hdr::None;
    }

    void writeMovie(const std::string& p, const Image& sel, const Format& fmt, const WriteOptions& o, double frame) {
        bool alpha = sel.ch("A") >= 0;
        raster::Raster r = toRaster(sel, fmt, o, alpha, true);
        if (!movie_) {
            std::filesystem::path fp(p);
            if (fp.has_parent_path()) std::filesystem::create_directories(fp.parent_path());
            movie::WriterOptions mo;
            mo.codec = params.str("codec", "prores 422 hq");
            mo.fps = comp->fps;
            mo.quality = (int)params.num("quality", frame, 90);
            mo.encoder = params.str("encoder", "auto");
            mo.rate = params.str("rate_control", "quality");
            mo.bitrate = params.num("bitrate", frame, 20);
            mo.profile = mo.codec == "h.265" ? params.str("h265_profile", "main") : params.str("h264_profile", "high");
            mo.speed = params.str("encoder_speed", "balanced");
            mo.keyframes = (int)params.num("keyframes", frame, 0);
            const color::Hdr hdr = movieHdr();
            mo.hdr = hdr == color::Hdr::PQ ? "pq" : hdr == color::Hdr::HLG ? "hlg" : "off";
            mo.hdrPeak = params.num("hdr_peak", frame, 1000);
            movie_ = std::make_unique<movie::Writer>(p, fmt.width, fmt.height, alpha, mo);
        }
        try {
            movie_->write(r);
        } catch (...) {
            movie_.reset();
            throw;
        }
    }
};

// ------------------------------------------------------------------ Constant
// params: color [r,g,b,a], format [w,h] (defaults to the comp format)
class ConstantNode : public Node {
public:
    int maxInputs() const override { return 0; }
    // Format at full resolution.
    Format baseFormat(double frame) const {
        return formatKnob(params, frame, comp ? comp->format : Format());
    }
    Format format(Engine& e, double frame) override { return scaledFormat(baseFormat(frame), e.scale()); }
    Box dod(Engine& e, double frame) override { return format(e, frame).box(); }
    ChannelSet channels(Engine&, double) override { return rgbaChannels(); }
    void render(RenderArgs& a, Image& out) override {
        auto c = params.vec<4>("color", a.frame, {0, 0, 0, 0});
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* p = out.row(y);
            for (int x = 0; x < out.bounds.width(); ++x)
                for (int k = 0; k < 4; ++k) p[x * 4 + k] = (float)c[k];
        }
    }
};

// ------------------------------------------------------------------ CheckerBoard
// params: size (square size in px), color0, color1, format
class CheckerBoardNode : public ConstantNode {
public:
    void render(RenderArgs& a, Image& out) override {
        const double sc = a.engine.scale();
        double size = std::max(1e-3, params.num("size", a.frame, 64) * sc);
        const double across = size / squareAspect(baseFormat(a.frame));  // (square on the picture as shown)
        auto c0 = params.vec<4>("color0", a.frame, {0.1, 0.1, 0.1, 1});
        auto c1 = params.vec<4>("color1", a.frame, {0.5, 0.5, 0.5, 1});
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* p = out.row(y);
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                bool odd = ((int)std::floor(x / across) + (int)std::floor(y / size)) & 1;
                const auto& c = odd ? c1 : c0;
                for (int k = 0; k < 4; ++k) p[(x - out.bounds.x1) * 4 + k] = (float)c[k];
            }
        }
    }
};

// ------------------------------------------------------------------ Radial
// A soft radial ramp, handy as a mask. params: center [x,y], radius, softness, color
class RadialNode : public ConstantNode {
public:
    void render(RenderArgs& a, Image& out) override {
        const double sc = a.engine.scale();
        Format f = baseFormat(a.frame);  // defaults are in full-resolution units
        auto ctr = params.vec<2>("center", a.frame, {f.width / 2.0, f.height / 2.0});
        ctr[0] *= sc;
        ctr[1] *= sc;
        double r = std::max(1e-6, params.num("radius", a.frame, std::min(f.width, f.height) / 4.0) * sc);
        const double par = squareAspect(f);
        double soft = std::clamp(params.num("softness", a.frame, 1.0), 0.0, 1.0);
        auto c = params.vec<4>("color", a.frame, {1, 1, 1, 1});
        for (int y = out.bounds.y1; y < out.bounds.y2; ++y) {
            float* p = out.row(y);
            for (int x = out.bounds.x1; x < out.bounds.x2; ++x) {
                double dx = (x + 0.5 - ctr[0]) * par, dy = y + 0.5 - ctr[1];
                double d = std::sqrt(dx * dx + dy * dy) / r;
                double inner = 1.0 - soft;
                double v = d <= inner ? 1.0 : d >= 1.0 ? 0.0 : 1.0 - (d - inner) / (1.0 - inner);
                v = v * v * (3 - 2 * v);  // smoothstep falloff
                for (int k = 0; k < 4; ++k) p[(x - out.bounds.x1) * 4 + k] = (float)(c[k] * v);
            }
        }
    }
};

}  // namespace

void registerIONodes() {
    auto& r = NodeRegistry::instance();
    r.add("Read", [] { return std::make_unique<ReadNode>(); });
    r.add("Write", [] { return std::make_unique<WriteNode>(); });
    r.add("DeepRead", [] { return std::make_unique<DeepReadNode>(); });
    r.add("Constant", [] { return std::make_unique<ConstantNode>(); });
    r.add("CheckerBoard", [] { return std::make_unique<CheckerBoardNode>(); });
    r.add("Radial", [] { return std::make_unique<RadialNode>(); });
}

}  // namespace strata
