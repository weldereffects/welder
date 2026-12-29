#include "../core/Layers.h"
#include "../core/Parallel.h"
#include "ExrIO.h"

#include <set>
#include <fstream>
#include <filesystem>
#include <Iex.h>
#include <ImfIO.h>
#include <ImfChannelList.h>
#include <ImfCompression.h>
#include <ImfDeepFrameBuffer.h>
#include <ImfDeepScanLineInputPart.h>
#include <ImfDeepScanLineOutputFile.h>
#include <ImfDeepTiledInputPart.h>
#include <ImfFrameBuffer.h>
#include <ImfHeader.h>
#include <ImfStandardAttributes.h>
#include <ImfFramesPerSecond.h>
#include <ImfTimeCode.h>
#include <ImfStringAttribute.h>
#include <ImfIntAttribute.h>
#include <ImfFloatAttribute.h>
#include <ImfDoubleAttribute.h>
#include <ImfVecAttribute.h>
#include <ImfMatrixAttribute.h>
#include <ImfTimeCodeAttribute.h>
#include <ImfRationalAttribute.h>
#include <ImfStringVectorAttribute.h>
#include <ImfInputPart.h>
#include <ImfMultiPartInputFile.h>
#include <ImfOutputFile.h>
#include <ImfPartType.h>
#include <ImfTileDescriptionAttribute.h>
#include <ImfThreading.h>
#include <half.h>

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <map>
#include <mutex>
#include <thread>

namespace strata {

// ---------------------------------------------------------------- header attributes as metadata (#99)
namespace {
bool layoutAttribute(const std::string& n) {
    static const char* names[] = {"channels", "compression", "dataWindow", "displayWindow", "lineOrder", "pixelAspectRatio",
                                  "screenWindowCenter", "screenWindowWidth", "tiles", "type", "name", "version", "chunkCount",
                                  "dwaCompressionLevel", "zipCompressionLevel", "maxSamplesPerPixel", "view"};
    for (const char* x : names)
        if (n == x) return true;
    return false;
}

json attributesOf(const Imf::Header& h) {
    json out = json::object();
    for (auto it = h.begin(); it != h.end(); ++it) {
        const std::string n = it.name();
        if (layoutAttribute(n)) continue;
        const Imf::Attribute& a = it.attribute();
        if (auto* x = dynamic_cast<const Imf::StringAttribute*>(&a)) out[n] = x->value();
        else if (auto* x = dynamic_cast<const Imf::IntAttribute*>(&a)) out[n] = x->value();
        else if (auto* x = dynamic_cast<const Imf::FloatAttribute*>(&a)) out[n] = x->value();
        else if (auto* x = dynamic_cast<const Imf::DoubleAttribute*>(&a)) out[n] = x->value();
        else if (auto* x = dynamic_cast<const Imf::RationalAttribute*>(&a)) out[n] = double(x->value());
        else if (auto* x = dynamic_cast<const Imf::V2iAttribute*>(&a)) out[n] = {x->value().x, x->value().y};
        else if (auto* x = dynamic_cast<const Imf::V2fAttribute*>(&a)) out[n] = {x->value().x, x->value().y};
        else if (auto* x = dynamic_cast<const Imf::V3iAttribute*>(&a)) out[n] = {x->value().x, x->value().y, x->value().z};
        else if (auto* x = dynamic_cast<const Imf::V3fAttribute*>(&a)) out[n] = {x->value().x, x->value().y, x->value().z};
        else if (auto* x = dynamic_cast<const Imf::M33fAttribute*>(&a)) {
            json m = json::array();
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) m.push_back(x->value()[r][c]);
            out[n] = m;
        } else if (auto* x = dynamic_cast<const Imf::M44fAttribute*>(&a)) {
            json m = json::array();
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) m.push_back(x->value()[r][c]);
            out[n] = m;
        } else if (auto* x = dynamic_cast<const Imf::TimeCodeAttribute*>(&a)) {
            char b[32];
            const Imf::TimeCode& t = x->value();
            std::snprintf(b, sizeof b, "%02d:%02d:%02d:%02d", t.hours(), t.minutes(), t.seconds(), t.frame());
            out[n] = b;
        } else if (auto* x = dynamic_cast<const Imf::StringVectorAttribute*>(&a)) out[n] = x->value();
    }
    return out;
}

void writeAttributes(Imf::Header& h, const json& attrs) {
    if (!attrs.is_object()) return;
    for (auto& [n, v] : attrs.items()) {
        if (n.empty() || layoutAttribute(n) || n == "timeCode" || n == "framesPerSecond") continue;
        try {
            if (v.is_string()) h.insert(n, Imf::StringAttribute(v.get<std::string>()));
            else if (v.is_number_integer()) h.insert(n, Imf::IntAttribute(v.get<int>()));
            else if (v.is_number()) h.insert(n, Imf::FloatAttribute(v.get<float>()));
            else if (v.is_array() && !v.empty() && std::all_of(v.begin(), v.end(), [](const json& e) { return e.is_number(); })) {
                auto f = [&](size_t i) { return v[i].get<float>(); };
                if (v.size() == 2) h.insert(n, Imf::V2fAttribute(Imath::V2f(f(0), f(1))));
                else if (v.size() == 3) h.insert(n, Imf::V3fAttribute(Imath::V3f(f(0), f(1), f(2))));
                else if (v.size() == 9) h.insert(n, Imf::M33fAttribute(Imath::M33f(f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8))));
                else if (v.size() == 16)
                    h.insert(n, Imf::M44fAttribute(Imath::M44f(f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11),
                                                               f(12), f(13), f(14), f(15))));
            } else if (v.is_array() && std::all_of(v.begin(), v.end(), [](const json& e) { return e.is_string(); }))
                h.insert(n, Imf::StringVectorAttribute(v.get<std::vector<std::string>>()));
        } catch (const std::exception&) {  // (a name already used with another type: left as it is)
        }
    }
}
}  // namespace

namespace {

void initThreads() {
    static std::once_flag once;
    std::call_once(once, [] { Imf::setGlobalThreadCount((int)std::max(1u, std::thread::hardware_concurrency())); });
}

const std::map<std::string, Imf::Compression>& compressionMap() {
    static const std::map<std::string, Imf::Compression> m = {
        {"none", Imf::NO_COMPRESSION},     {"rle", Imf::RLE_COMPRESSION},     {"zips", Imf::ZIPS_COMPRESSION},
        {"zip", Imf::ZIP_COMPRESSION},     {"piz", Imf::PIZ_COMPRESSION},     {"pxr24", Imf::PXR24_COMPRESSION},
        {"b44", Imf::B44_COMPRESSION},     {"b44a", Imf::B44A_COMPRESSION},   {"dwaa", Imf::DWAA_COMPRESSION},
        {"dwab", Imf::DWAB_COMPRESSION},   {"htj2k", Imf::HTJ2K32_COMPRESSION}, {"htj2k256", Imf::HTJ2K256_COMPRESSION}};
    return m;
}

std::string compressionName(Imf::Compression c) {
    for (auto& [k, v] : compressionMap())
        if (v == c) return k;
    return "unknown";
}

// Swap image rows top <-> bottom (EXR is y-down, Welder is y-up).
void flipRows(Image& img) {
    const int H = img.bounds.height();
    const size_t rowFloats = (size_t)img.bounds.width() * img.nch();
    parallelFor(H / 2, 16, [&](long i0, long i1) {
        std::vector<float> tmp(rowFloats);
        for (long i = i0; i < i1; ++i) {
            float* a = img.data.data() + (size_t)i * rowFloats;
            float* b = img.data.data() + (size_t)(H - 1 - i) * rowFloats;
            std::memcpy(tmp.data(), a, rowFloats * sizeof(float));
            std::memcpy(a, b, rowFloats * sizeof(float));
            std::memcpy(b, tmp.data(), rowFloats * sizeof(float));
        }
    });
}

}  // namespace

const std::vector<std::string>& exrCompressions() {
    static const std::vector<std::string> v = {"none", "rle", "zips", "zip", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab"};
    return v;
}

// The whole file, read in one go and decoded from memory. Network shares
// answer one large read far faster than the many small ones OpenEXR would
// make, and chunks then decode in parallel without a shared file position.
class MemoryStream : public Imf::IStream {
public:
    MemoryStream(const std::string& path, std::vector<char> data) : Imf::IStream(path.c_str()), d_(std::move(data)) {}
    bool isMemoryMapped() const override { return true; }
    bool read(char c[], int n) override {
        if (n < 0 || pos_ + (uint64_t)n > d_.size()) throw Iex::InputExc("Unexpected end of file.");
        std::memcpy(c, d_.data() + pos_, (size_t)n);
        pos_ += (uint64_t)n;
        return pos_ < d_.size();
    }
    char* readMemoryMapped(int n) override {
        if (n < 0 || pos_ + (uint64_t)n > d_.size()) throw Iex::InputExc("Unexpected end of file.");
        char* p = d_.data() + pos_;
        pos_ += (uint64_t)n;
        return p;
    }
    uint64_t tellg() override { return pos_; }
    void seekg(uint64_t pos) override { pos_ = pos; }
    void clear() override {}
    int64_t size() override { return (int64_t)d_.size(); }
    bool isStatelessRead() const override { return true; }
    int64_t read(void* buf, uint64_t sz, uint64_t offset) override {
        if (offset >= d_.size()) return 0;
        uint64_t n = std::min<uint64_t>(sz, d_.size() - offset);
        std::memcpy(buf, d_.data() + offset, (size_t)n);
        return (int64_t)n;
    }

private:
    std::vector<char> d_;
    uint64_t pos_ = 0;
};

std::vector<char> slurp(const std::string& path) {
    std::filesystem::path p(std::u8string(reinterpret_cast<const char8_t*>(path.data()), path.size()));
    std::ifstream f(p, std::ios::binary);
    if (!f) throw RenderError("cannot open " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n <= 0) throw RenderError("empty file: " + path);
    f.seekg(0);
    std::vector<char> d((size_t)n);
    if (!f.read(d.data(), n)) throw RenderError("cannot read " + path);
    return d;
}

// A deep part, flattened into `img` (rows top-down, laid out from `uni`, as the flat parts are read):
// each pixel's samples sorted front to back by Z and composited over each other (premultiplied, as
// deep images are stored); "Z" becomes the depth of the nearest sample that isn't fully transparent.
void flattenDeepPart(Imf::MultiPartInputFile& in, int p, const std::vector<std::pair<std::string, int>>& chans, const Imath::Box2i& uni, Image& img) {
    const Imf::Header& h = in.header(p);
    const Imath::Box2i dw = h.dataWindow();
    const long w = dw.max.x - dw.min.x + 1, hgt = dw.max.y - dw.min.y + 1;
    if (w <= 0 || hgt <= 0) return;
    const bool tiled = h.type() == Imf::DEEPTILE;
    // what the file holds besides the channels we show: alpha and depth drive the compositing
    std::vector<std::string> names;
    for (auto& c : chans) names.push_back(c.first);
    for (const char* need : {"A", "Z"})
        if (h.channels().findChannel(need) && std::find(names.begin(), names.end(), need) == names.end()) names.push_back(need);
    std::vector<unsigned int> counts((size_t)(w * hgt));
    std::vector<std::vector<float*>> ptrs(names.size(), std::vector<float*>((size_t)(w * hgt), nullptr));
    Imf::DeepFrameBuffer fb;
    // (slices are addressed by absolute pixel position: the base points at pixel (0, 0))
    fb.insertSampleCountSlice(Imf::Slice(Imf::UINT, (char*)(counts.data() - dw.min.x - (long)dw.min.y * w), sizeof(unsigned int),
                                         sizeof(unsigned int) * w));
    for (size_t c = 0; c < names.size(); ++c)
        fb.insert(names[c], Imf::DeepSlice(Imf::FLOAT, (char*)(ptrs[c].data() - dw.min.x - (long)dw.min.y * w), sizeof(float*),
                                           sizeof(float*) * w, sizeof(float)));
    std::unique_ptr<Imf::DeepScanLineInputPart> sp;
    std::unique_ptr<Imf::DeepTiledInputPart> tp;
    if (tiled) {
        tp = std::make_unique<Imf::DeepTiledInputPart>(in, p);
        tp->setFrameBuffer(fb);
        tp->readPixelSampleCounts(0, tp->numXTiles(0) - 1, 0, tp->numYTiles(0) - 1, 0, 0);
    } else {
        sp = std::make_unique<Imf::DeepScanLineInputPart>(in, p);
        sp->setFrameBuffer(fb);
        sp->readPixelSampleCounts(dw.min.y, dw.max.y);
    }
    size_t total = 0;
    for (unsigned int n : counts) total += n;
    std::vector<std::vector<float>> store(names.size(), std::vector<float>(std::max<size_t>(1, total)));
    for (size_t c = 0; c < names.size(); ++c) {
        size_t at = 0;
        for (size_t i = 0; i < counts.size(); ++i) {
            ptrs[c][i] = store[c].data() + at;
            at += counts[i];
        }
    }
    if (tiled) tp->readTiles(0, tp->numXTiles(0) - 1, 0, tp->numYTiles(0) - 1, 0, 0);
    else sp->readPixels(dw.min.y, dw.max.y);

    const int ai = (int)(std::find(names.begin(), names.end(), "A") - names.begin());
    const int zi = (int)(std::find(names.begin(), names.end(), "Z") - names.begin());
    const bool haveA = ai < (int)names.size(), haveZ = zi < (int)names.size();
    const int n = img.nch(), W = img.bounds.width();
    parallelFor(hgt, 8, [&](long y0, long y1) {
        std::vector<int> ord;
        for (long y = y0; y < y1; ++y)
            for (long x = 0; x < w; ++x) {
                const size_t i = (size_t)(y * w + x);
                const int ns = (int)counts[i];
                if (ns == 0) continue;
                ord.resize(ns);
                for (int s = 0; s < ns; ++s) ord[s] = s;
                if (haveZ) std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ptrs[zi][i][a] < ptrs[zi][i][b]; });
                float* px = img.data.data() + ((size_t)(dw.min.y + y - uni.min.y) * W + (dw.min.x + x - uni.min.x)) * n;
                for (size_t c = 0; c < chans.size(); ++c) {
                    const int k = chans[c].second;
                    if (chans[c].first == "Z") {  // the nearest sample that shows
                        float z = 0;
                        for (int s : ord)
                            if (!haveA || ptrs[ai][i][s] > 0) { z = ptrs[c][i][s]; break; }
                        px[k] = z;
                        continue;
                    }
                    float acc = 0, T = 1;
                    for (int s : ord) {
                        acc += T * ptrs[c][i][s];
                        T *= haveA ? std::clamp(1.0f - ptrs[ai][i][s], 0.0f, 1.0f) : 0.0f;
                        if (T <= 0) break;
                    }
                    px[k] = acc;
                }
            }
    });
}

namespace {
// What the headers say: the channels (and where each comes from), the data window union and
// the format. Shared by readExr and readExrHeader so the two always agree.
struct Src {
    int part;
    std::string fileName;
    std::string name;
};
struct Layout {
    ExrFile out;  // format, parts, compression, deep (no image)
    std::vector<Src> srcs;
    std::vector<int> imageParts, deepParts, order;
    Imath::Box2i uni, disp;
    ChannelSet cs, finalCs;
    Box bounds;
    bool lumaOnly = false;
    std::vector<int> beauty;  // no plain R G B, but a layer that is the picture: its channels in `cs`, as R G B (A)
    int added() const { return lumaOnly ? 3 : (int)beauty.size(); }  // channels put before the file's
};

Layout layoutOf(Imf::MultiPartInputFile& in, const std::string& path) {
    Layout L;
    const int nparts = in.parts();
    if (nparts < 1) throw RenderError("EXR has no parts: " + path);
    const Imf::Header& h0 = in.header(0);
    const Imath::Box2i disp = L.disp = h0.displayWindow();

    // Collect channels of every flat image part.
    auto& srcs = L.srcs;
    auto& imageParts = L.imageParts;
    auto& deepParts = L.deepParts;  // deep parts: flattened (front to back) into ordinary channels
    Imath::Box2i& uni = L.uni;  // union of data windows (EXR coordinates)
    bool haveBox = false;
    ExrFile& out = L.out;
    for (int p = 0; p < nparts; ++p) {
        const Imf::Header& h = in.header(p);
        std::string pname = h.hasName() ? h.name() : "";
        out.parts.push_back(pname);
        const bool deep = h.hasType() && Imf::isDeepData(h.type());
        (deep ? deepParts : imageParts).push_back(p);
        const Imath::Box2i dw = h.dataWindow();
        if (!haveBox) {
            uni = dw;
            haveBox = true;
        } else {
            uni.extendBy(dw);
        }
        for (auto it = h.channels().begin(); it != h.channels().end(); ++it) {
            if (it.channel().xSampling != 1 || it.channel().ySampling != 1) continue;  // subsampled (YC) not supported
            std::string ch = it.name();
            if (deep && ch == "ZBack") continue;  // (the back of volume samples: flattening uses the front)
            std::string name = ch;
            bool mainPart = p == 0 || pname.empty() || pname == "rgba" || pname == "rgb";
            if (!mainPart && ch.find('.') == std::string::npos) name = pname + "." + ch;
            if (deep && ch == "Z") name = mainPart ? "depth.Z" : pname + ".depth.Z";  // the nearest sample's depth
            bool dup = false;
            for (auto& s : srcs) dup = dup || s.name == name;
            if (dup) continue;  // a flat part already has it
            srcs.push_back({p, ch, name});
        }
    }
    if (imageParts.empty() && deepParts.empty()) throw RenderError("EXR has no image parts: " + path);
    out.compression = compressionName(in.header(imageParts.empty() ? deepParts[0] : imageParts[0]).compression());
    out.deep = !deepParts.empty();

    // Channel order: R, G, B, A, then everything else as stored.
    ChannelSet& cs = L.cs;
    std::vector<int>& order = L.order;
    for (const char* m : {"R", "G", "B", "A"})
        for (size_t i = 0; i < srcs.size(); ++i)
            if (srcs[i].name == m && channelIndex(cs, m) < 0) {
                cs.push_back(m);
                order.push_back((int)i);
            }
    for (size_t i = 0; i < srcs.size(); ++i)
        if (channelIndex(cs, srcs[i].name) < 0) {
            cs.push_back(srcs[i].name);
            order.push_back((int)i);
        }
    const bool lumaOnly = L.lumaOnly = channelIndex(cs, "R") < 0 && channelIndex(cs, "Y") >= 0;

    out.format.width = disp.max.x - disp.min.x + 1;
    out.format.height = disp.max.y - disp.min.y + 1;
    out.format.pixelAspect = h0.pixelAspectRatio() > 0 ? h0.pixelAspectRatio() : 1.0;

    // Welder coordinates: x - disp.min.x, y = disp.max.y - y_exr.
    L.bounds = Box(uni.min.x - disp.min.x, disp.max.y - uni.max.y, uni.max.x - disp.min.x + 1, disp.max.y - uni.min.y + 1);
    L.finalCs = cs;
    if (lumaOnly) L.finalCs.insert(L.finalCs.begin(), {"R", "G", "B"});
    else if (channelIndex(cs, "R") < 0 && channelIndex(cs, "G") < 0 && channelIndex(cs, "B") < 0) {
        // Blender's multilayer files hold the picture as ViewLayer.Combined only: it is the main one too
        if (const std::string b = layers::beautyLayer(cs); !b.empty()) {
            int at[4] = {-1, -1, -1, -1};
            for (auto& c : layers::channelsIn(cs, b))
                if (const int k = layers::colourRank(c); k < 4) at[k] = channelIndex(cs, c);
            const int n = at[3] >= 0 && channelIndex(cs, "A") < 0 ? 4 : 3;
            L.beauty.assign(at, at + n);
            const ChannelSet main = rgbaChannels();
            L.finalCs.insert(L.finalCs.begin(), main.begin(), main.begin() + n);
        }
    }
    return L;
}
}  // namespace

ExrFile readExr(const std::string& path, const ChannelSet& only) {
    initThreads();
    try {
        MemoryStream stream(path, slurp(path));
        Imf::MultiPartInputFile in(stream, Imf::globalThreadCount());
        Layout L = layoutOf(in, path);
        if (!only.empty() && L.added() == 0 && L.deepParts.empty()) {
            // whole layers: a colour conversion needs all of a layer's red, green and blue
            std::set<std::string> want;
            for (auto& c : only) want.insert(layers::layerOf(c));
            std::vector<int> order;
            ChannelSet cs;
            for (size_t k = 0; k < L.order.size(); ++k)
                if (want.count(layers::layerOf(L.finalCs[k]))) order.push_back(L.order[k]), cs.push_back(L.finalCs[k]);
            if (!cs.empty()) L.order = std::move(order), L.finalCs = std::move(cs);
        }
        const int nparts = in.parts();
        ExrFile out = L.out;
        auto& srcs = L.srcs;
        auto& imageParts = L.imageParts;
        auto& deepParts = L.deepParts;
        auto& order = L.order;
        const Imath::Box2i uni = L.uni;
        const bool lumaOnly = L.lumaOnly;
        const Box bounds = L.bounds;
        const ChannelSet& finalCs = L.finalCs;
        auto img = std::make_shared<Image>(bounds, finalCs);
        const int n = img->nch();
        const int W = bounds.width();
        const int off = L.added();

        // Read each part straight into the interleaved buffer, rows top-down, then flip once.
        for (int p : imageParts) {
            const Imf::Header& h = in.header(p);
            const Imath::Box2i dw = h.dataWindow();
            Imf::FrameBuffer fb;
            for (size_t k = 0; k < order.size(); ++k) {
                const Src& s = srcs[order[k]];
                if (s.part != p) continue;
                char* first = reinterpret_cast<char*>(img->data.data() +
                                                      ((size_t)(dw.min.y - uni.min.y) * W + (dw.min.x - uni.min.x)) * n +
                                                      (k + off));
                fb.insert(s.fileName, Imf::Slice::Make(Imf::FLOAT, first, dw, sizeof(float) * n, sizeof(float) * n * W));
            }
            Imf::InputPart part(in, p);
            part.setFrameBuffer(fb);
            part.readPixels(dw.min.y, dw.max.y);
        }
        for (int p : deepParts) {
            std::vector<std::pair<std::string, int>> chans;  // file channel -> its index in the image
            for (size_t k = 0; k < order.size(); ++k)
                if (srcs[order[k]].part == p) chans.push_back({srcs[order[k]].fileName, (int)(k + off)});
            flattenDeepPart(in, p, chans, uni, *img);
        }
        flipRows(*img);
        if (lumaOnly) {
            int y = img->ch("Y");
            for (size_t i = 0; i < (size_t)bounds.area(); ++i) {
                float* px = img->data.data() + i * n;
                px[0] = px[1] = px[2] = px[y];
            }
        }
        if (!L.beauty.empty())
            parallelFor((long)bounds.area(), 1 << 14, [&](long i0, long i1) {
                for (long i = i0; i < i1; ++i) {
                    float* px = img->data.data() + (size_t)i * n;
                    for (int k = 0; k < off; ++k) px[k] = px[off + L.beauty[(size_t)k]];
                }
            });
        out.image = img;
        out.attributes = attributesOf(in.header(0));
        for (int p = 0; p < nparts; ++p)
            for (auto it = in.header(p).begin(); it != in.header(p).end(); ++it)
                if (auto* sa = dynamic_cast<const Imf::StringAttribute*>(&it.attribute())) out.metadata[it.name()] = sa->value();
        return out;
    } catch (const RenderError&) {
        throw;
    } catch (const std::exception& e) {
        throw RenderError("cannot read EXR " + path + ": " + e.what());
    }
}

ExrHeader readExrHeader(const std::string& path) {
    initThreads();
    try {
        Imf::MultiPartInputFile in(path.c_str(), 1);  // the headers only: no pixels are read
        Layout L = layoutOf(in, path);
        ExrHeader h;
        h.format = L.out.format;
        h.bounds = L.bounds;
        h.channels = L.finalCs;
        h.attributes = attributesOf(in.header(0));
        return h;
    } catch (const RenderError&) {
        throw;
    } catch (const std::exception& e) {
        throw RenderError("cannot read EXR " + path + ": " + e.what());
    }
}

void writeExr(const std::string& path, const Image& src, const Format& fmt, const ExrWriteOptions& o) {
    initThreads();
    auto cit = compressionMap().find(o.compression.empty() ? "zip" : o.compression);
    if (cit == compressionMap().end()) throw RenderError("unknown EXR compression '" + o.compression + "'");
    if (src.channels.empty()) throw RenderError("nothing to write (no channels): " + path);

    // Data window in Welder coordinates, then in EXR coordinates (y-down from the top of the format).
    Box dwS = o.dataWindowFromBbox && !src.bounds.empty() ? src.bounds : Box(0, 0, fmt.width, fmt.height);
    Imath::Box2i disp(Imath::V2i(0, 0), Imath::V2i(fmt.width - 1, fmt.height - 1));
    Imath::Box2i dw(Imath::V2i(dwS.x1, fmt.height - dwS.y2), Imath::V2i(dwS.x2 - 1, fmt.height - 1 - dwS.y1));

    Image buf(dwS, src.channels);
    buf.copyFrom(src);
    flipRows(buf);  // now row 0 is the top (EXR order)

    try {
        Imf::Header h(disp, dw, (float)fmt.pixelAspect);
        h.compression() = cit->second;
        if (!o.timecode.empty()) {
            int hh = 0, mm = 0, ss = 0, ff = 0;
            if (std::sscanf(o.timecode.c_str(), "%d:%d:%d:%d", &hh, &mm, &ss, &ff) == 4)
                Imf::addTimeCode(h, Imf::TimeCode(hh, mm, ss, ff));
        }
        if (o.fps > 0) Imf::addFramesPerSecond(h, Imf::guessExactFps(o.fps));
        writeAttributes(h, o.attributes);
        if (cit->second == Imf::DWAA_COMPRESSION || cit->second == Imf::DWAB_COMPRESSION) h.dwaCompressionLevel() = o.dwaLevel;
        const bool half = o.type == ExrPixelType::Half;
        Imf::PixelType pt = half ? Imf::HALF : Imf::FLOAT;
        Imf::FrameBuffer fb;
        const int n = buf.nch(), W = dwS.width();
        // The library does not convert pixel types on write, so halves are made here.
        std::vector<Imath::half> hbuf;
        if (half) {
            hbuf.resize(buf.data.size());
            for (size_t i = 0; i < buf.data.size(); ++i) hbuf[i] = Imath::half(buf.data[i]);
        }
        for (int c = 0; c < n; ++c) {
            h.channels().insert(buf.channels[c], Imf::Channel(pt));
            if (half)
                fb.insert(buf.channels[c], Imf::Slice::Make(Imf::HALF, hbuf.data() + c, dw, sizeof(Imath::half) * n,
                                                            sizeof(Imath::half) * n * W));
            else
                fb.insert(buf.channels[c], Imf::Slice::Make(Imf::FLOAT, buf.data.data() + c, dw, sizeof(float) * n,
                                                            sizeof(float) * n * W));
        }
        Imf::OutputFile out(path.c_str(), h, Imf::globalThreadCount());
        out.setFrameBuffer(fb);
        out.writePixels(dw.max.y - dw.min.y + 1);
    } catch (const std::exception& e) {
        throw RenderError("cannot write EXR " + path + ": " + e.what());
    }
}

// ---------------------------------------------------------------- deep, as samples

namespace {

// The deep part named `want` ("" = the first), and the names of all of them.
int findDeepPart(Imf::MultiPartInputFile& in, const std::string& want, const std::string& path, std::vector<std::string>& names) {
    int found = -1;
    for (int p = 0; p < in.parts(); ++p) {
        const Imf::Header& h = in.header(p);
        if (!(h.hasType() && Imf::isDeepData(h.type()))) continue;
        const std::string nm = h.hasName() ? h.name() : "";
        names.push_back(nm);
        if (found < 0 && (want.empty() || want == nm)) found = p;
    }
    if (names.empty()) throw RenderError("EXR has no deep data: " + path);
    if (found < 0) throw RenderError("EXR has no deep part named '" + want + "': " + path);
    return found;
}

DeepExrHeader deepHeaderOf(Imf::MultiPartInputFile& in, int p, std::vector<std::string> names) {
    const Imf::Header& h = in.header(p);
    const Imath::Box2i disp = in.header(0).displayWindow(), dw = h.dataWindow();
    DeepExrHeader r;
    r.format.width = disp.max.x - disp.min.x + 1;
    r.format.height = disp.max.y - disp.min.y + 1;
    r.format.pixelAspect = in.header(0).pixelAspectRatio() > 0 ? in.header(0).pixelAspectRatio() : 1.0;
    r.bounds = Box(dw.min.x - disp.min.x, disp.max.y - dw.max.y, dw.max.x - disp.min.x + 1, disp.max.y - dw.min.y + 1);
    ChannelSet first, rest;
    for (auto it = h.channels().begin(); it != h.channels().end(); ++it) {
        if (it.channel().xSampling != 1 || it.channel().ySampling != 1) continue;
        const std::string c = it.name();
        if (c == "Z" || c == "ZBack") continue;
        (c == "R" || c == "G" || c == "B" || c == "A" ? first : rest).push_back(c);
    }
    for (const char* m : {"R", "G", "B", "A"})
        if (channelIndex(first, m) >= 0) r.channels.push_back(m);
    for (auto& c : rest) r.channels.push_back(c);
    for (const char* need : {"A", "Z", "ZBack"})
        if (channelIndex(r.channels, need) < 0) r.channels.push_back(need);
    r.part = h.hasName() ? h.name() : "";
    r.compression = compressionName(h.compression());
    r.deepParts = std::move(names);
    r.attributes = attributesOf(in.header(0));
    return r;
}

}  // namespace

DeepExrHeader readDeepExrHeader(const std::string& path, const std::string& part) {
    initThreads();
    try {
        Imf::MultiPartInputFile in(path.c_str(), 1);
        std::vector<std::string> names;
        const int p = findDeepPart(in, part, path, names);
        return deepHeaderOf(in, p, names);
    } catch (const RenderError&) {
        throw;
    } catch (const std::exception& e) {
        throw RenderError("cannot read EXR " + path + ": " + e.what());
    }
}

DeepExrFile readDeepExr(const std::string& path, const std::string& part) {
    initThreads();
    try {
        MemoryStream stream(path, slurp(path));
        Imf::MultiPartInputFile in(stream, Imf::globalThreadCount());
        std::vector<std::string> names;
        const int p = findDeepPart(in, part, path, names);
        DeepExrFile out;
        out.header = deepHeaderOf(in, p, names);
        const Imf::Header& h = in.header(p);
        const Imath::Box2i dw = h.dataWindow();
        const long w = dw.max.x - dw.min.x + 1, hgt = dw.max.y - dw.min.y + 1;
        auto img = std::make_shared<DeepImage>(out.header.bounds, out.header.channels);
        out.image = img;
        if (w <= 0 || hgt <= 0) {
            img->finish();
            return out;
        }
        const size_t npx = (size_t)(w * hgt);
        // the file's channels we read (some of ours may not be in the file: A, ZBack)
        const int nc = img->nch();
        std::vector<int> inFile(nc, 0);
        for (int c = 0; c < nc; ++c) inFile[c] = h.channels().findChannel(img->channels[c]) != nullptr;
        std::vector<unsigned int> counts(npx);
        std::vector<std::vector<float*>> ptrs(nc);
        Imf::DeepFrameBuffer fb;
        const long base = (long)dw.min.x + (long)dw.min.y * w;  // slices address absolute pixels
        fb.insertSampleCountSlice(Imf::Slice(Imf::UINT, (char*)counts.data() - base * (long)sizeof(unsigned int), sizeof(unsigned int),
                                             sizeof(unsigned int) * w));
        for (int c = 0; c < nc; ++c) {
            if (!inFile[c]) continue;
            ptrs[c].assign(npx, nullptr);
            fb.insert(img->channels[c], Imf::DeepSlice(Imf::FLOAT, (char*)ptrs[c].data() - base * (long)sizeof(float*), sizeof(float*),
                                                       sizeof(float*) * w, sizeof(float)));
        }
        const bool tiled = h.type() == Imf::DEEPTILE;
        std::unique_ptr<Imf::DeepScanLineInputPart> sp;
        std::unique_ptr<Imf::DeepTiledInputPart> tp;
        if (tiled) {
            tp = std::make_unique<Imf::DeepTiledInputPart>(in, p);
            tp->setFrameBuffer(fb);
            tp->readPixelSampleCounts(0, tp->numXTiles(0) - 1, 0, tp->numYTiles(0) - 1, 0, 0);
        } else {
            sp = std::make_unique<Imf::DeepScanLineInputPart>(in, p);
            sp->setFrameBuffer(fb);
            sp->readPixelSampleCounts(dw.min.y, dw.max.y);
        }
        size_t total = 0;
        for (unsigned int n : counts) total += n;
        // channel-major stores the library fills, then interleaved into the image
        std::vector<std::vector<float>> store(nc);
        for (int c = 0; c < nc; ++c) {
            if (!inFile[c]) continue;
            store[c].resize(std::max<size_t>(1, total));
            size_t at = 0;
            for (size_t i = 0; i < npx; ++i) {
                ptrs[c][i] = store[c].data() + at;
                at += counts[i];
            }
        }
        if (tiled) tp->readTiles(0, tp->numXTiles(0) - 1, 0, tp->numYTiles(0) - 1, 0, 0);
        else sp->readPixels(dw.min.y, dw.max.y);

        // Welder's rows run bottom up: row r of the image is file row hgt - 1 - r
        std::vector<size_t> fileStart(npx + 1, 0);  // each file pixel's first sample in the stores
        for (size_t i = 0; i < npx; ++i) fileStart[i + 1] = fileStart[i] + counts[i];
        img->offsets.assign(npx + 1, 0);
        for (long r = 0; r < hgt; ++r) {
            const long fr = hgt - 1 - r;
            for (long x = 0; x < w; ++x) {
                const size_t i = (size_t)(r * w + x);
                img->offsets[i + 1] = img->offsets[i] + counts[(size_t)(fr * w + x)];
            }
        }
        img->samples.assign(total * nc, 0.0f);
        const int A = img->ai, Z = img->zi, ZB = img->zbi;
        parallelFor(hgt, 8, [&](long r0, long r1) {
            for (long r = r0; r < r1; ++r) {
                const long fr = hgt - 1 - r;
                for (long x = 0; x < w; ++x) {
                    const size_t i = (size_t)(r * w + x), fi = (size_t)(fr * w + x);
                    const unsigned int n = counts[fi];
                    float* d = img->samples.data() + (size_t)img->offsets[i] * nc;
                    for (unsigned int k = 0; k < n; ++k, d += nc)
                        for (int c = 0; c < nc; ++c) {
                            if (inFile[c]) d[c] = store[c][fileStart[fi] + k];
                            else if (c == A) d[c] = 1.0f;
                            else if (c == ZB) d[c] = inFile[Z] ? store[Z][fileStart[fi] + k] : 0.0f;
                        }
                    img->sortPixel(i);
                }
            }
        });
        return out;
    } catch (const RenderError&) {
        throw;
    } catch (const std::exception& e) {
        throw RenderError("cannot read EXR " + path + ": " + e.what());
    }
}

const std::vector<std::string>& deepExrCompressions() {
    static const std::vector<std::string> v = {"none", "rle", "zips"};
    return v;
}

void writeDeepExr(const std::string& path, const DeepImage& img, const Format& fmt, const DeepExrWriteOptions& o) {
    initThreads();
    const std::string cname = o.compression.empty() ? "zips" : o.compression;
    const auto& ok = deepExrCompressions();
    if (std::find(ok.begin(), ok.end(), cname) == ok.end())
        throw RenderError("deep EXR compression must be none, rle or zips (not '" + cname + "')");
    const Imf::Compression comp = compressionMap().at(cname);
    if (!img.finished()) throw RenderError("deep image is incomplete: " + path);

    const Box b = img.bounds.empty() ? Box(0, 0, 1, 1) : img.bounds;  // a data window can't be empty
    Imath::Box2i disp(Imath::V2i(0, 0), Imath::V2i(fmt.width - 1, fmt.height - 1));
    Imath::Box2i dw(Imath::V2i(b.x1, fmt.height - b.y2), Imath::V2i(b.x2 - 1, fmt.height - 1 - b.y1));
    const long w = b.width(), hgt = b.height();
    const size_t npx = (size_t)(w * hgt);
    const int nc = img.nch();
    const bool half = o.type == ExrPixelType::Half;

    // file order: rows top down
    std::vector<unsigned int> counts(npx, 0);
    std::vector<size_t> start(npx + 1, 0);
    for (long fr = 0; fr < hgt; ++fr) {
        const int y = b.y2 - 1 - (int)fr;
        for (long x = 0; x < w; ++x) {
            const size_t fi = (size_t)(fr * w + x);
            counts[fi] = (unsigned int)img.count(b.x1 + (int)x, y);
            start[fi + 1] = start[fi] + counts[fi];
        }
    }
    const size_t total = start[npx];
    std::vector<std::vector<float>> fstore(nc);
    std::vector<std::vector<Imath::half>> hstore(nc);
    std::vector<std::vector<char*>> ptrs(nc, std::vector<char*>(npx, nullptr));
    std::vector<int> isHalf(nc, 0);
    for (int c = 0; c < nc; ++c) {
        isHalf[c] = half && c != img.zi && c != img.zbi;
        if (isHalf[c]) hstore[c].resize(std::max<size_t>(1, total));
        else fstore[c].resize(std::max<size_t>(1, total));
    }
    parallelFor(hgt, 8, [&](long r0, long r1) {
        for (long fr = r0; fr < r1; ++fr) {
            const int y = b.y2 - 1 - (int)fr;
            for (long x = 0; x < w; ++x) {
                const size_t fi = (size_t)(fr * w + x);
                const unsigned int n = counts[fi];
                for (int c = 0; c < nc; ++c)
                    ptrs[c][fi] = isHalf[c] ? (char*)(hstore[c].data() + start[fi]) : (char*)(fstore[c].data() + start[fi]);
                if (!n) continue;
                const float* s = img.sample(b.x1 + (int)x, y);
                for (unsigned int k = 0; k < n; ++k, s += nc)
                    for (int c = 0; c < nc; ++c) {
                        if (isHalf[c]) hstore[c][start[fi] + k] = Imath::half(s[c]);
                        else fstore[c][start[fi] + k] = s[c];
                    }
            }
        }
    });

    try {
        Imf::Header h(disp, dw, (float)fmt.pixelAspect);
        h.setType(Imf::DEEPSCANLINE);
        h.compression() = comp;
        writeAttributes(h, o.attributes);
        Imf::DeepFrameBuffer fb;
        const long base = (long)dw.min.x + (long)dw.min.y * w;
        fb.insertSampleCountSlice(Imf::Slice(Imf::UINT, (char*)counts.data() - base * (long)sizeof(unsigned int), sizeof(unsigned int),
                                             sizeof(unsigned int) * w));
        for (int c = 0; c < nc; ++c) {
            const Imf::PixelType pt = isHalf[c] ? Imf::HALF : Imf::FLOAT;
            const size_t es = isHalf[c] ? sizeof(Imath::half) : sizeof(float);
            h.channels().insert(img.channels[c], Imf::Channel(pt));
            fb.insert(img.channels[c], Imf::DeepSlice(pt, (char*)ptrs[c].data() - base * (long)sizeof(char*), sizeof(char*),
                                                      sizeof(char*) * w, es));
        }
        Imf::DeepScanLineOutputFile out(path.c_str(), h, Imf::globalThreadCount());
        out.setFrameBuffer(fb);
        out.writePixels((int)hgt);
    } catch (const std::exception& e) {
        throw RenderError("cannot write EXR " + path + ": " + e.what());
    }
}

}  // namespace strata
