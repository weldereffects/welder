#include "ImageGenNode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <random>

#include "../core/Comp.h"
#include "../core/Engine.h"

namespace strata::imagegen {

using mlnodes::JobSpec;

const char* modeName(Mode m) {
    switch (m) {
        case Mode::Img2Img: return "Img2Img";
        case Mode::Inpaint: return "Inpaint";
        default: return "Txt2Img";
    }
}

const std::vector<AspectPreset>& aspectPresets() {
    static const std::vector<AspectPreset> v = {
        {"1:1", 1024, 1024}, {"4:3", 1184, 880}, {"3:2", 1248, 832}, {"16:9", 1360, 768}, {"21:9", 1568, 672},
        {"3:4", 880, 1184},  {"2:3", 832, 1248}, {"9:16", 768, 1360},
    };
    return v;
}

const std::vector<std::string>& samplers() {
    static const std::vector<std::string> v = {"euler", "euler (stochastic)", "euler (karras)", "euler (beta)", "lcm"};
    return v;
}

int snapSize(double px) {
    int s = (int)std::lround(px / kSizeStep) * kSizeStep;
    return std::clamp(s, kMinSize, kMaxSize);
}

double matchArea(double gb) {
    if (gb <= 0 || gb >= 20) return kMatchArea;
    return gb >= 15 ? 1920.0 * 1088.0 : gb >= 11 ? 1.5e6 : 1024.0 * 1024.0;
}

double cardGB() {
    static std::mutex m;  // (the panel asks every frame, and it's a file)
    static double asked = -1e9, known = 0;
    std::lock_guard<std::mutex> l(m);
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now - asked < 1) return known;
    asked = now;
    const json p = ml::workerInfo().packages;
    auto num = [&](const char* k) { return p.is_object() && p.contains(k) && p[k].is_number() ? p[k].get<double>() : 0.0; };
    const double gb = num("vram_gb"), cap = num("vram_limit_gb");
    return known = cap > 0 && (gb <= 0 || cap < gb) ? cap : gb;
}

std::pair<int, int> matchSize(double w, double h, double area) {
    if (w > 0 && h > 0 && w * h > area) {
        const double s = std::sqrt(area / (w * h));
        w *= s;
        h *= s;
    }
    return {snapSize(w), snapSize(h)};
}

std::vector<LoraEntry> lorasOf(const Params& p) {
    std::vector<LoraEntry> v;
    if (!p.has("loras") || !p.data["loras"].is_array()) return v;
    for (auto& j : p.data["loras"]) {
        if (!j.is_object()) continue;
        LoraEntry e;
        e.enabled = j.value("enabled", true);
        e.file = j.value("file", std::string());
        e.weight = std::clamp(j.value("weight", 1.0), -2.0, 2.0);
        v.push_back(e);
    }
    return v;
}

void setLoras(Params& p, const std::vector<LoraEntry>& rows) {
    json a = json::array();
    for (auto& e : rows) a.push_back({{"enabled", e.enabled}, {"file", e.file}, {"weight", std::clamp(e.weight, -2.0, 2.0)}});
    p.data["loras"] = a;
}

namespace {

// The Diffusers folders ImageGen runs: FLUX.2 [dev] / [klein] ("Flux2...") and FLUX 3 [klein] ("Flux3...").
bool isImageGenFamily(const std::string& family) { return family.rfind("Flux2", 0) == 0 || family.rfind("Flux3", 0) == 0; }

std::vector<Take> takesFrom(const json& arr) {
    std::vector<Take> v;
    if (!arr.is_array()) return v;
    for (auto& t : arr) {
        if (!t.is_object()) continue;
        Take k;
        k.index = t.value("index", (int)v.size());
        k.seed = (uint32_t)t.value("seed", 0LL);
        k.width = t.value("width", 0);
        k.height = t.value("height", 0);
        k.meta = t;
        v.push_back(std::move(k));
    }
    return v;
}

std::string lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

}  // namespace

// ================================================================= state
Mode ImageGenNode::effectiveMode() const {
    const std::string m = params.str("mode", "Auto");
    if (m == "Txt2Img") return Mode::Txt2Img;
    if (m == "Img2Img") return Mode::Img2Img;
    if (m == "Inpaint") return Mode::Inpaint;
    const bool src = input(0) != nullptr || promoted().has_value();
    if (src && input(1)) return Mode::Inpaint;
    return src ? Mode::Img2Img : Mode::Txt2Img;
}

std::optional<std::pair<std::string, int>> ImageGenNode::promoted() const {
    if (!params.has("promoted") || !params.data["promoted"].is_object()) return std::nullopt;
    const json& p = params.data["promoted"];
    std::string key = p.value("job", std::string());
    if (key.empty()) return std::nullopt;
    return std::make_pair(key, p.value("take", 0));
}

std::vector<Take> ImageGenNode::takes(const std::string& key) const {
    auto r = ml::jobResult(takesKey(key));
    return r ? takesFrom(r->value("takes", json())) : std::vector<Take>{};
}

std::vector<Take> ImageGenNode::liveTakes() const {
    std::string k = job("main");
    if (k.empty() || k == result("main")) return {};
    return takesFrom(ml::jobFile(k, "out/takes.json"));
}

std::shared_ptr<const ml::NpyImage> ImageGenNode::takeImage(int index, const std::string& key) const {
    std::string k = takesKey(key);
    if (k.empty() || index < 0) return nullptr;
    return ml::outputFrame(k, "take", index);
}

int ImageGenNode::takeIndex() const {
    int n = (int)takes().size();
    int t = (int)params.num("take", 0, 0);
    return n > 0 ? std::clamp(t, 0, n - 1) : 0;
}

std::optional<int> ImageGenNode::selectedTakeIndex(const std::string& key) const {
    const std::string res = result("main");
    if (res.empty() || (!key.empty() && key != res)) return std::nullopt;
    if (takes().empty()) return std::nullopt;
    return takeIndex();
}

PromotedTake ImageGenNode::promotedTake() const {
    PromotedTake p;
    auto pr = promoted();
    if (!pr) return p;
    p.active = true;
    p.job = pr->first;
    p.index = pr->second;
    for (auto& t : takes(pr->first))
        if (t.index == pr->second) {
            p.seed = t.seed;
            p.found = true;
        }
    return p;
}

std::vector<std::string> ImageGenNode::history() const { return params.strList("history"); }

bool ImageGenNode::running() const {
    std::string k = job("main");
    if (k.empty() || k == result("main")) return false;
    std::string st = ml::jobStatus(k).state;
    return st == "queued" || st == "running";
}

Live ImageGenNode::live() const {
    Live l;
    std::string k = job("main");
    if (k.empty() || k == result("main")) return l;
    ml::JobStatus st = ml::jobStatus(k);
    l.state = st.state;
    l.progress = st.progress;
    l.message = st.message;
    const json& d = st.detail;
    if (d.is_object()) {
        l.step = d.value("step", 0);
        l.steps = d.value("steps", 0);
        l.batchIndex = d.value("batch_index", 0);
        l.batchSize = d.value("batch_size", 0);
        l.takesDone = d.value("takes_done", 0);
        l.previewSeq = d.value("preview_seq", 0);
    }
    return l;
}

std::shared_ptr<const ml::NpyImage> ImageGenNode::livePreview() const {
    std::string k = job("main");
    if (k.empty() || k == result("main")) return nullptr;
    return ml::liveFrame(k, "out/preview.npy");
}

// ================================================================= edits
void ImageGenNode::selectTake(int index, const std::string& key) {
    if (!key.empty() && key != result("main") && ml::jobResult(key)) {
        json& m = params.data["ml"];
        if (!m.is_object()) m = json::object();
        if (!m.contains("main") || !m["main"].is_object()) m["main"] = json::object();
        m["main"]["result"] = key;
        // the job goes along too unless a run is still going: a finished job that isn't the result
        // is what the ML poll attaches as the new result, so an older run picked from Take flicked
        // straight back to the latest (#152)
        const std::string cur = job("main");
        const std::string st = cur.empty() ? std::string() : ml::jobStatus(cur).state;
        if (cur.empty() || (st != "queued" && st != "running")) m["main"]["job"] = key;
    }
    params.data["take"] = std::max(0, index);
}

void ImageGenNode::promoteTake(const std::string& key, int index) {
    if (key.empty()) return;
    params.data["promoted"] = {{"job", key}, {"take", std::max(0, index)}};
    if (params.num("denoise_strength", 0, 0.75) >= 0.999) params.data["denoise_strength"] = kRefineDenoise;
}

void ImageGenNode::clearPromoted() { params.data.erase("promoted"); }

void ImageGenNode::setSize(int width, int height) {
    params.data["width"] = snapSize(width);
    params.data["height"] = snapSize(height);
}

bool ImageGenNode::matchInput(Engine& e) {
    if (auto p = promoted()) {
        for (auto& t : takes(p->first))
            if (t.index == p->second) {
                setSize(t.width, t.height);
                return true;
            }
    }
    Node* in = input(0);
    if (!in) return false;
    Format f = in->format(e, runFrame);
    const double s = e.scale();  // the input's full size, also with proxy on
    const auto [w, h] = matchSize(std::round(f.width * f.pixelAspect / s), std::round(f.height / s), matchArea(cardGB()));
    setSize(w, h);
    return true;
}

void ImageGenNode::addLora(const std::string& file) {
    auto rows = lorasOf(params);
    LoraEntry e;
    e.file = file;
    rows.push_back(e);
    setLoras(params, rows);
}

void ImageGenNode::removeLora(int row) {
    auto rows = lorasOf(params);
    if (row < 0 || row >= (int)rows.size()) return;
    rows.erase(rows.begin() + row);
    setLoras(params, rows);
}

void ImageGenNode::advanceSeed() {
    const std::string mode = params.str("seed_mode", "Increment");
    const int64_t seed = (int64_t)params.num("seed", 0, 0);
    if (mode == "Increment") {
        int64_t n = std::clamp((int)params.num("batch_count", 0, 1), 1, kMaxBatch);
        params.data["seed"] = (seed + n) % 2147483648LL;
    } else if (mode == "Randomize") {
        static std::mt19937 rng{std::random_device{}()};
        params.data["seed"] = (int64_t)std::uniform_int_distribution<int64_t>(0, 2147483647LL)(rng);
    }
}

void ImageGenNode::runSubmitted(const std::string&, const std::string&) { advanceSeed(); }

void ImageGenNode::resultAttached(const std::string&, const std::string& key) {
    std::vector<std::string> h = history();
    h.erase(std::remove(h.begin(), h.end(), key), h.end());
    h.insert(h.begin(), key);
    if ((int)h.size() > kHistory) h.resize(kHistory);
    params.data["history"] = h;
    int n = (int)takes(key).size();
    if ((int)params.num("take", 0, 0) >= n) params.data["take"] = 0;
}

json ImageGenNode::branchParams(const std::string& key, int index) const {
    json p = params.data.is_object() ? params.data : json::object();
    for (const char* k : {"ml", "history", "take", "promoted"}) p.erase(k);
    p["promoted"] = {{"job", key}, {"take", std::max(0, index)}};
    p["mode"] = "Auto";  // a promoted take and no mask: Img2Img
    p["denoise_strength"] = kRefineDenoise;
    p["batch_count"] = params.num("batch_count", 0, 1);
    return p;
}

ImageGenNode* branchTakeToNewNode(Comp& c, ImageGenNode& from, const std::string& key0, int index) {
    const std::string key = key0.empty() ? from.result("main") : key0;
    if (key.empty()) return nullptr;
    auto ts = from.takes(key);
    if (std::none_of(ts.begin(), ts.end(), [&](const Take& t) { return t.index == index; })) return nullptr;
    // below `from`, past anything already hanging under it (the graph runs top to bottom)
    const double x = from.ui.value("x", 0.0);
    double y = from.ui.value("y", 0.0) + 90;
    for (bool moved = true; moved;) {
        moved = false;
        for (auto& n : c.nodes)
            if (n.get() != &from && n->group == from.group && std::fabs(n->ui.value("x", 0.0) - x) < 60 &&
                std::fabs(n->ui.value("y", 0.0) - y) < 40) {
                y += 70;
                moved = true;
            }
    }
    Node* n = c.addNode("ImageGen", from.name + "_take" + std::to_string(index + 1), from.branchParams(key, index),
                        {{"x", std::round(x)}, {"y", std::round(y)}});
    n->group = from.group;  // no source: the take is the source, so Auto runs Img2Img on it
    if (from.input(2)) c.setInput(n, 2, from.input(2));  // the same reference image
    return dynamic_cast<ImageGenNode*>(n);
}

// ================================================================= pixels
Format ImageGenNode::format(Engine& e, double) {
    Format f;
    auto ts = takes();
    int t = takeIndex();
    if (t < (int)ts.size() && ts[t].width > 0 && ts[t].height > 0) {
        f.width = ts[t].width;
        f.height = ts[t].height;
    } else {
        f.width = snapSize(params.num("width", 0, 1024));
        f.height = snapSize(params.num("height", 0, 1024));
    }
    f.pixelAspect = 1.0;
    return scaledFormat(f, e.scale());  // at proxy scale, like every other node (#152: 2K takes showed oversize)
}

void ImageGenNode::render(RenderArgs& a, Image& out) {
    std::fill(out.data.begin(), out.data.end(), 0.0f);
    if (takes().empty()) return;  // nothing generated yet: transparent black at width x height
    int r = out.ch("R"), g = out.ch("G"), b = out.ch("B"), al = out.ch("A");
    fillFromOutput(a, out, "main", "take", {{r, 0}, {g, 1}, {b, 2}, {al, 3}}, takeIndex());
}

json ImageGenNode::info(Engine&, double) {
    json j = {{"mode", modeName(effectiveMode())}};
    auto ts = takes();
    if (!ts.empty()) {
        const Take& t = ts[takeIndex()];
        j["take"] = std::to_string(takeIndex() + 1) + " of " + std::to_string(ts.size());
        j["seed"] = t.seed;
        j["size"] = std::to_string(t.width) + "x" + std::to_string(t.height);
    }
    if (auto r = resultJson("main"); r && r->contains("warnings") && !(*r)["warnings"].empty()) j["warnings"] = (*r)["warnings"];
    return j;
}

std::vector<std::string> ImageGenNode::knobChoices(const std::string& knob) const {
    std::vector<std::string> v;
    if (knob == "checkpoint") {
        for (auto& m : ml::checkpoints())
            if (!m.folder || isImageGenFamily(m.family)) v.push_back(m.name);
    } else if (knob == "base") {
        v.push_back("auto");
        for (auto& m : ml::checkpoints())
            if (m.folder && isImageGenFamily(m.family)) v.push_back(m.name);
    } else if (knob == "text_encoder" || knob == "vae") {
        v.push_back("auto");
        for (auto& m : ml::imageGenComponents())
            if (m.kind == knob) v.push_back(m.name);
    } else if (knob == "lora") {
        for (auto& m : ml::loras()) v.push_back(m.name);
    } else if (knob == "sampler") {
        v = samplers();
    }
    return v;
}

// ================================================================= the job
JobSpec ImageGenNode::spec(const std::string&, Engine&) {
    JobSpec s;
    s.task = "imagegen";
    const int frame = (int)std::lround(runFrame);
    s.first = s.last = frame;
    const Mode mode = effectiveMode();
    auto fail = [&](const std::string& why) {
        if (s.error.empty()) s.error = why;
    };

    json& p = s.params;
    p = json::object();
    // ---- the model
    const std::string ck = params.str("checkpoint", "");
    auto model = ml::findCheckpoint(ck);
    if (ck.empty()) fail("pick a checkpoint (Diffusers FLUX.2 / FLUX 3 folders and .safetensors in the checkpoints folder)");
    else if (!model) fail("checkpoint '" + ck + "' isn't in the checkpoints folder any more");
    else {
        if (model->folder && !isImageGenFamily(model->family))
            fail(ck + " is a " + (model->family.empty() ? std::string("unknown") : model->family) +
                 " model; ImageGen runs FLUX.2 and FLUX 3");
        p["checkpoint"] = model->path;
        p["checkpoint_stamp"] = model->stamp();
        if (!model->folder) {
            // a transformer-only file runs on a Diffusers FLUX.2 folder (its text encoder, VAE, tokenizer),
            // or on separate text encoder and VAE files (ComfyUI's split files)
            const std::string base = params.str("base", "auto");
            json cands = json::array();
            if (base == "auto") {
                for (auto& m : ml::checkpoints())
                    if (m.folder && isImageGenFamily(m.family)) cands.push_back(m.path);
                p["base"] = "auto";
                p["base_candidates"] = cands;
            } else if (auto b = ml::findCheckpoint(base); b && b->folder) {
                p["base"] = b->path;
            } else {
                fail("base model '" + base + "' isn't in the checkpoints folder");
            }
            json parts = json::array();
            bool haveTe = false, haveVae = false;
            for (auto& m : ml::imageGenComponents()) {
                parts.push_back({{"path", m.path}, {"kind", m.kind}, {"stamp", m.stamp()}});
                haveTe |= m.kind == "text_encoder";
                haveVae |= m.kind == "vae";
            }
            p["component_candidates"] = parts;
            for (const char* k : {"text_encoder", "vae"}) {
                const std::string v = params.str(k, "auto");
                if (v == "auto") {
                    p[k] = "auto";
                } else if (auto f = ml::findComponent(v)) {
                    p[k] = f->path;
                    p[std::string(k) + "_stamp"] = f->stamp();
                } else {
                    fail(std::string(k == std::string("vae") ? "VAE" : "text encoder") + " '" + v + "' isn't in the model folders any more");
                }
            }
            const bool split = params.str("text_encoder", "auto") != "auto" || params.str("vae", "auto") != "auto";
            if (base == "auto" && cands.empty() && !split && !(haveTe && haveVae))
                fail(ck + " is a transformer-only file: it needs a text encoder and a VAE (ComfyUI's text_encoders/ and vae/ "
                          "folders, or the checkpoints folder) or the full Diffusers FLUX.2 / FLUX 3 model it was made from");
        }
    }
    p["dtype"] = params.str("dtype", "bf16");
    p["offload"] = params.str("offload", "auto");
    p["vae_tiling"] = params.flag("vae_tiling", false);
    p["prompt_upsampler"] = params.flag("prompt_upsampler", false);  // FLUX 3 only (the worker ignores it otherwise)

    // ---- prompts and sampling
    p["prompt"] = params.str("positive_prompt", "");
    p["negative_prompt"] = params.str("negative_prompt", "");
    p["mode"] = lower(modeName(mode));
    p["width"] = snapSize(params.num("width", frame, 1024));
    p["height"] = snapSize(params.num("height", frame, 1024));
    p["steps"] = std::clamp((int)params.num("steps", frame, 28), 1, 200);
    p["guidance"] = std::clamp(params.num("guidance_scale", frame, 4.0), 0.0, 30.0);
    std::string sampler = params.str("sampler", samplers().front());
    if (std::find(samplers().begin(), samplers().end(), sampler) == samplers().end()) sampler = samplers().front();
    p["sampler"] = sampler;
    p["seed"] = (int64_t)params.num("seed", frame, 0) & 0xFFFFFFFFLL;
    p["batch_count"] = std::clamp((int)params.num("batch_count", frame, 1), 1, kMaxBatch);
    p["denoise"] = std::clamp(params.num("denoise_strength", frame, 0.75), 0.0, 1.0);

    // ---- LoRAs (enabled rows only, resolved to files)
    json loras = json::array();
    for (auto& e : lorasOf(params)) {
        if (!e.enabled || e.file.empty()) continue;
        auto f = ml::findLora(e.file);
        if (!f) {
            fail("LoRA '" + e.file + "' isn't in the LoRAs folder any more");
            continue;
        }
        loras.push_back({{"file", f->path}, {"weight", e.weight}, {"stamp", f->stamp()}});
    }
    p["loras"] = loras;

    // ---- source and mask
    p["fit"] = params.str("fit", "crop");
    p["use_reference"] = params.flag("use_reference", false);
    p["preview_every"] = std::clamp((int)params.num("preview_every", frame, 1), 0, 50);
    p["preview_size"] = std::clamp((int)params.num("preview_size", frame, 512), 64, 1024);
    const bool needSource = mode != Mode::Txt2Img || p["use_reference"].get<bool>();
    if (auto pr = promoted(); pr && needSource) {
        p["source_file"] = ml::jobDir(pr->first) + "/out/take." + std::to_string(pr->second) + ".npy";
        p["source_take"] = pr->first + "#" + std::to_string(pr->second);  // (the file's contents never change)
        if (!ml::outputFrame(pr->first, "take", pr->second)) fail("the promoted take is gone from the ML cache");
    } else if (needSource) {
        s.inputs.push_back({"src", 0, mode != Mode::Txt2Img});
        if (!input(0)) fail(std::string(modeName(mode)) + " needs a source: connect the source input or promote a take");
    }
    if (input(2)) s.inputs.push_back({"ref", 2, true});  // a separate reference image (any mode)
    if (mode == Mode::Inpaint) {
        s.inputs.push_back({"mask", 1, true});
        p["mask_channel"] = params.str("mask_channel", "alpha");
        p["invert_mask"] = params.flag("invert_mask", false);
        p["mask_grow"] = params.num("mask_grow", frame, 8);
        p["mask_feather"] = params.num("mask_feather", frame, 8);
        if (!input(1)) fail("Inpaint needs a mask: connect the mask input");
    }
    return s;
}

}  // namespace strata::imagegen

namespace strata {
void registerImageGenNode() {
    NodeRegistry::instance().add("ImageGen", [] { return std::make_unique<imagegen::ImageGenNode>(); });
}
}  // namespace strata
