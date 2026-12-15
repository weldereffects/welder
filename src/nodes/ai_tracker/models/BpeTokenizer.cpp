// Byte-level BPE (see BpeTokenizer.h).
#include "BpeTokenizer.h"

#include <climits>
#include <fstream>
#include <sstream>

#include "../../../core/Params.h"

namespace strata::aitrack {

namespace {

// GPT-2's byte <-> printable-character table: bytes that are printable Latin-1 keep their code
// point; the rest map to 256, 257, ...
const std::vector<std::string>& byteToUnicode() {
    static const std::vector<std::string> t = [] {
        std::vector<int> cps(256, -1);
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            cps[b] = keep ? b : 256 + n++;
        }
        std::vector<std::string> out(256);
        for (int b = 0; b < 256; ++b) {
            const int c = cps[b];
            std::string s;
            if (c < 0x80) s += (char)c;
            else {  // 2-byte UTF-8 (all code points here are < 0x800)
                s += (char)(0xC0 | (c >> 6));
                s += (char)(0x80 | (c & 0x3F));
            }
            out[b] = s;
        }
        return out;
    }();
    return t;
}

const std::unordered_map<std::string, unsigned char>& unicodeToByte() {
    static const std::unordered_map<std::string, unsigned char> m = [] {
        std::unordered_map<std::string, unsigned char> r;
        const auto& t = byteToUnicode();
        for (int b = 0; b < 256; ++b) r[t[b]] = (unsigned char)b;
        return r;
    }();
    return m;
}

// UTF-8 characters of a string.
std::vector<std::string> chars(const std::string& s) {
    std::vector<std::string> v;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        v.push_back(s.substr(i, n));
        i += n;
    }
    return v;
}

bool isLetter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
bool isDigit(unsigned char c) { return c >= '0' && c <= '9'; }
bool isSpace(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

}  // namespace

std::vector<std::string> BpeTokenizer::pretokenize(const std::string& s) {
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    std::vector<std::string> out;
    const size_t n = s.size();
    size_t i = 0;
    auto U = [&](size_t k) { return (unsigned char)s[k]; };
    while (i < n) {
        if (s[i] == '\'') {
            static const char* cont[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
            bool hit = false;
            for (const char* c : cont) {
                const size_t L = std::char_traits<char>::length(c);
                if (s.compare(i, L, c) == 0) {
                    out.push_back(s.substr(i, L));
                    i += L;
                    hit = true;
                    break;
                }
            }
            if (hit) continue;
        }
        size_t j = i;
        const bool sp = s[i] == ' ' && i + 1 < n && !isSpace(U(i + 1));
        if (sp) ++j;
        const unsigned char c = U(j);
        if (!isSpace(c)) {
            size_t k = j;
            if (isLetter(c))
                while (k < n && isLetter(U(k))) ++k;
            else if (isDigit(c))
                while (k < n && isDigit(U(k))) ++k;
            else
                while (k < n && !isSpace(U(k)) && !isLetter(U(k)) && !isDigit(U(k))) ++k;
            out.push_back(s.substr(i, k - i));
            i = k;
            continue;
        }
        // whitespace: a run, leaving the last space for the next word when one follows
        size_t k = i;
        while (k < n && isSpace(U(k))) ++k;
        if (k < n && k - i > 1) --k;
        else if (k < n && k - i == 1) {  // a single whitespace before a word that isn't a plain space (\n, \t)
        }
        out.push_back(s.substr(i, k - i));
        i = k;
    }
    return out;
}

bool BpeTokenizer::load(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "can't read " + path;
        return false;
    }
    json j;
    try {
        j = json::parse(f);
    } catch (const std::exception& e) {
        if (err) *err = path + ": " + e.what();
        return false;
    }
    const json& m = j.value("model", json::object());
    if (m.value("type", std::string()) != "BPE" || !m.contains("vocab") || !m.contains("merges")) {
        if (err) *err = path + " isn't a byte-level BPE tokenizer";
        return false;
    }
    vocab_.clear(), inverse_.clear(), ranks_.clear(), added_.clear(), addedById_.clear();
    for (auto it = m["vocab"].begin(); it != m["vocab"].end(); ++it) {
        const long long id = it.value().get<long long>();
        vocab_[it.key()] = id;
        inverse_[id] = it.key();
    }
    int r = 0;
    for (const json& mg : m["merges"]) {
        std::string a, b;
        if (mg.is_string()) {
            const std::string s = mg.get<std::string>();
            const size_t sp = s.find(' ');
            if (sp == std::string::npos) continue;
            a = s.substr(0, sp), b = s.substr(sp + 1);
        } else if (mg.is_array() && mg.size() == 2) {
            a = mg[0].get<std::string>(), b = mg[1].get<std::string>();
        } else continue;
        ranks_.emplace(std::make_pair(a, b), r++);
    }
    for (const json& a : j.value("added_tokens", json::array())) {
        const std::string c = a.value("content", std::string());
        const long long id = a.value("id", -1LL);
        if (c.empty() || id < 0) continue;
        added_[c] = id;
        addedById_[id] = {c, a.value("special", false)};
    }
    if (added_.count("<s>")) bos_ = added_["<s>"];
    if (added_.count("</s>")) eos_ = added_["</s>"];
    return true;
}

long long BpeTokenizer::idOf(const std::string& t) const {
    if (auto it = added_.find(t); it != added_.end()) return it->second;
    if (auto it = vocab_.find(t); it != vocab_.end()) return it->second;
    return -1;
}

std::vector<std::string> BpeTokenizer::bpe(const std::string& word) const {
    std::vector<std::string> sym = chars(word);
    while (sym.size() > 1) {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            auto it = ranks_.find({sym[i], sym[i + 1]});
            if (it != ranks_.end() && it->second < best) best = it->second, at = i;
        }
        if (best == INT_MAX) break;
        // merge every occurrence of that pair, left to right
        const std::string a = sym[at], b = sym[at + 1];
        std::vector<std::string> next;
        for (size_t i = 0; i < sym.size();) {
            if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) next.push_back(a + b), i += 2;
            else next.push_back(sym[i++]);
        }
        sym.swap(next);
    }
    return sym;
}

std::vector<long long> BpeTokenizer::encode(const std::string& text, bool addSpecial) const {
    std::vector<long long> ids;
    if (addSpecial) ids.push_back(bos_);
    const auto& b2u = byteToUnicode();
    for (const std::string& w : pretokenize(text)) {
        std::string mapped;
        for (unsigned char c : w) mapped += b2u[c];
        for (const std::string& t : bpe(mapped)) {
            auto it = vocab_.find(t);
            if (it != vocab_.end()) ids.push_back(it->second);
            else if (auto u = added_.find("<unk>"); u != added_.end()) ids.push_back(u->second);
        }
    }
    if (addSpecial) ids.push_back(eos_);
    return ids;
}

std::string BpeTokenizer::decode(const std::vector<long long>& ids, bool skipSpecial) const {
    std::string out, pending;  // pending: byte-mapped text not yet turned back into bytes
    const auto& u2b = unicodeToByte();
    auto flush = [&] {
        for (const std::string& c : chars(pending)) {
            auto it = u2b.find(c);
            if (it != u2b.end()) out += (char)it->second;
        }
        pending.clear();
    };
    for (long long id : ids) {
        if (auto a = addedById_.find(id); a != addedById_.end()) {
            flush();
            if (!(skipSpecial && a->second.second)) out += a->second.first;
            continue;
        }
        if (auto it = inverse_.find(id); it != inverse_.end()) pending += it->second;
    }
    flush();
    return out;
}

}  // namespace strata::aitrack
