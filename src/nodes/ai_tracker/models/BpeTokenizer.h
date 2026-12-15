// A byte-level BPE tokenizer (the GPT-2 / RoBERTa / BART kind) read from a Hugging Face
// tokenizer.json: what Florence-2's text side needs, without Python. Encoding wraps the text in
// <s> ... </s> as the RoBERTa post-processor does; decoding turns ids back into text (special and
// added tokens as written, e.g. "<loc_123>").
#pragma once

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::aitrack {

class BpeTokenizer {
public:
    // False with `err` when the file can't be read or isn't a byte-level BPE.
    bool load(const std::string& tokenizerJson, std::string* err);
    bool loaded() const { return !vocab_.empty(); }
    std::vector<long long> encode(const std::string& text, bool addSpecial = true) const;
    std::string decode(const std::vector<long long>& ids, bool skipSpecial = false) const;
    // The id of a token written as is ("<loc_0>", "</s>"); -1 when there's none.
    long long idOf(const std::string& token) const;
    long long bos() const { return bos_; }
    long long eos() const { return eos_; }

    // (tests) the byte-level pre-tokenizer: GPT-2's split, ASCII letters / digits and any
    // non-ASCII byte counting as a letter.
    static std::vector<std::string> pretokenize(const std::string& text);

private:
    std::vector<std::string> bpe(const std::string& word) const;  // word: byte-mapped symbols, UTF-8
    std::unordered_map<std::string, long long> vocab_;
    std::unordered_map<long long, std::string> inverse_;
    std::map<std::pair<std::string, std::string>, int> ranks_;
    std::unordered_map<std::string, long long> added_;
    std::unordered_map<long long, std::pair<std::string, bool>> addedById_;  // content, special
    long long bos_ = 0, eos_ = 2;
};

}  // namespace strata::aitrack
