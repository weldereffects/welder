// Florence-2 phrase grounding (see FlorenceGrounder.h).
#include "FlorenceGrounder.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <set>

#include "../../../ml/ML.h"

namespace strata::aitrack {

namespace fs = std::filesystem;

std::string findModelFile(const std::string& dir, const std::string& name) {
    if (dir.empty()) return "";
    std::error_code ec;
    const fs::path d = ml::fsPath(dir);
    if (fs::exists(d / name, ec)) return ml::pathString(d / name);
    for (auto it = fs::recursive_directory_iterator(d, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file(ec) && it->path().filename() == name) return ml::pathString(it->path());
    return "";
}

std::string florenceModelDir() {
    if (const char* e = std::getenv("WELDER_FLORENCE_DIR"); e && *e) return e;
    return ml::modelLocation("florence2-base-ft");
}

std::unique_ptr<FlorenceGrounder> FlorenceGrounder::open(const std::string& dir, onnx::Device device, std::string* err) {
    if (dir.empty()) {
        if (err) *err = "Florence-2 isn't installed (download it in the ML panel's model list)";
        return nullptr;
    }
    std::unique_ptr<FlorenceGrounder> g(new FlorenceGrounder);
    const char* names[4] = {"vision_encoder.onnx", "embed_tokens.onnx", "encoder_model.onnx", "decoder_model.onnx"};
    for (int i = 0; i < 4; ++i) {
        g->paths_[i] = findModelFile(dir, names[i]);
        if (g->paths_[i].empty()) {
            if (err) *err = std::string("Florence-2: no ") + names[i] + " in " + dir;
            return nullptr;
        }
    }
    const std::string tj = findModelFile(dir, "tokenizer.json");
    if (tj.empty() || !g->tok_.load(tj, err)) {
        if (err && err->empty()) *err = "Florence-2: no tokenizer.json in " + dir;
        return nullptr;
    }
    g->dev_ = device;
    if (!g->reopen(err)) return nullptr;
    return g;
}

bool FlorenceGrounder::reopen(std::string* err) {
    for (int i = 0; i < 4; ++i) {
        if (s_[i]) continue;
        s_[i] = onnx::Backend::instance().acquire(paths_[i], dev_, err);
        if (!s_[i]) {
            release();
            return false;
        }
    }
    device_ = s_[3]->provider;
    return true;
}

void FlorenceGrounder::release() {
    for (int i = 0; i < 4; ++i) {
        s_[i].reset();
        if (!paths_[i].empty()) onnx::Backend::instance().release(paths_[i]);
    }
}

namespace {

Ort::MemoryInfo cpuMem() { return Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault); }

// Runs `s` and returns its first output (or the one named `want`) as floats with its shape.
bool run1(onnx::Session& s, const std::vector<const char*>& inNames, std::vector<Ort::Value>& ins, const char* want,
          std::vector<float>& out, std::vector<int64_t>& shape, std::string* err) {
    try {
        const char* outName = want ? want : s.outputs[0].c_str();
        auto res = s.session->Run(Ort::RunOptions{nullptr}, inNames.data(), ins.data(), ins.size(), &outName, 1);
        auto info = res[0].GetTensorTypeAndShapeInfo();
        shape = info.GetShape();
        const float* p = res[0].GetTensorData<float>();
        out.assign(p, p + info.GetElementCount());
        return true;
    } catch (const std::exception& e) {
        if (err) *err = std::string("Florence-2 failed: ") + e.what();
        return false;
    }
}

}  // namespace

bool FlorenceGrounder::ground(const std::vector<float>& rgb, const std::string& phrase, std::vector<Grounding>& out, std::string* err) {
    out.clear();
    answer_.clear();
    const int S = kSize;
    if (rgb.size() != (size_t)S * S * 3) {
        if (err) *err = "Florence-2: the frame isn't 768 x 768";
        return false;
    }
    if (!reopen(err)) return false;
    auto mem = cpuMem();
    // ---- the image: CLIP normalization, planar
    std::vector<float> px((size_t)3 * S * S);
    const float mean[3] = {0.485f, 0.456f, 0.406f}, sd[3] = {0.229f, 0.224f, 0.225f};
    for (size_t p = 0; p < (size_t)S * S; ++p)
        for (int c = 0; c < 3; ++c) px[(size_t)c * S * S + p] = (std::clamp(rgb[p * 3 + c], 0.0f, 1.0f) - mean[c]) / sd[c];
    std::vector<float> image;
    std::vector<int64_t> imShape;
    {
        const int64_t shp[4] = {1, 3, S, S};
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<float>(mem, px.data(), px.size(), shp, 4));
        if (!run1(*s_[0], {"pixel_values"}, in, "image_features", image, imShape, err)) return false;
    }
    auto embed = [&](const std::vector<long long>& ids, std::vector<float>& e, std::vector<int64_t>& shp) {
        std::vector<int64_t> v(ids.begin(), ids.end());
        const int64_t s2[2] = {1, (int64_t)v.size()};
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<int64_t>(mem, v.data(), v.size(), s2, 2));
        return run1(*s_[1], {"input_ids"}, in, "inputs_embeds", e, shp, err);
    };
    // ---- the prompt
    const std::vector<long long> prompt = tok_.encode("Locate the phrases in the caption: " + phrase);
    std::vector<float> te;
    std::vector<int64_t> teShape;
    if (!embed(prompt, te, teShape)) return false;
    const int64_t D = imShape.back(), nImg = imShape[1], nTxt = teShape[1], n = nImg + nTxt;
    std::vector<float> encIn(image);
    encIn.insert(encIn.end(), te.begin(), te.end());
    std::vector<int64_t> mask((size_t)n, 1);
    std::vector<float> hidden;
    std::vector<int64_t> hShape;
    {
        const int64_t s3[3] = {1, n, D}, s2[2] = {1, n};
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<int64_t>(mem, mask.data(), mask.size(), s2, 2));
        in.push_back(Ort::Value::CreateTensor<float>(mem, encIn.data(), encIn.size(), s3, 3));
        if (!run1(*s_[2], {"attention_mask", "inputs_embeds"}, in, "last_hidden_state", hidden, hShape, err)) return false;
    }
    // ---- greedy decoding (no_repeat_ngram_size 3, as the model's generation config)
    std::vector<long long> seq = {tok_.eos()};  // decoder_start_token_id = </s>
    const long long eos = tok_.eos();
    for (int step = 0; step < maxTokens; ++step) {
        std::vector<float> de;
        std::vector<int64_t> deShape;
        if (!embed(seq, de, deShape)) return false;
        std::vector<float> logits;
        std::vector<int64_t> lShape;
        const int64_t s3[3] = {1, n, D}, s2[2] = {1, n}, d3[3] = {1, (int64_t)seq.size(), D};
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<int64_t>(mem, mask.data(), mask.size(), s2, 2));
        in.push_back(Ort::Value::CreateTensor<float>(mem, hidden.data(), hidden.size(), s3, 3));
        in.push_back(Ort::Value::CreateTensor<float>(mem, de.data(), de.size(), d3, 3));
        if (!run1(*s_[3], {"encoder_attention_mask", "encoder_hidden_states", "inputs_embeds"}, in, "logits", logits, lShape, err))
            return false;
        const int64_t V = lShape.back();
        const float* last = logits.data() + (size_t)(seq.size() - 1) * V;
        long long next;
        if (seq.size() == 1) next = tok_.bos();  // forced_bos_token_id
        else {
            std::set<long long> banned;  // a 3-gram already in the sequence can't repeat
            if (seq.size() >= 2)
                for (size_t i = 0; i + 2 < seq.size(); ++i)
                    if (seq[i] == seq[seq.size() - 2] && seq[i + 1] == seq.back()) banned.insert(seq[i + 2]);
            next = -1;
            float best = -1e30f;
            for (int64_t v = 0; v < V; ++v)
                if (last[v] > best && !banned.count(v)) best = last[v], next = v;
        }
        seq.push_back(next);
        if (next == eos) break;
    }
    answer_ = tok_.decode(seq);
    out = parseGrounding(seq, tok_.idOf("<loc_0>"), tok_);
    return true;
}

std::vector<Grounding> parseGrounding(const std::vector<long long>& ids, long long locFirst, const BpeTokenizer& tok) {
    std::vector<Grounding> out;
    if (locFirst < 0) return out;
    std::vector<long long> text;
    std::string lastPhrase;
    std::vector<int> locs;
    auto trim = [](std::string s) {
        const size_t a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
    };
    for (long long id : ids) {
        if (id >= locFirst && id < locFirst + 1000) {
            if (locs.empty() && !text.empty()) {
                const std::string p = trim(tok.decode(text, true));
                if (!p.empty()) lastPhrase = p;
                text.clear();
            }
            locs.push_back((int)(id - locFirst));
            if (locs.size() == 4) {
                Grounding g;
                g.phrase = lastPhrase;
                auto q = [](int b) { return (b + 0.5) / 1000.0; };
                g.box = {q(std::min(locs[0], locs[2])), q(std::min(locs[1], locs[3])), q(std::max(locs[0], locs[2])),
                         q(std::max(locs[1], locs[3]))};
                out.push_back(g);
                locs.clear();
            }
            continue;
        }
        locs.clear();
        text.push_back(id);
    }
    return out;
}

bool pickGrounding(const std::vector<Grounding>& g, NormBox& box) {
    if (g.empty()) return false;
    box = g.front().box;
    return true;
}

}  // namespace strata::aitrack
