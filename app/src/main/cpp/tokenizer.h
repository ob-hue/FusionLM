#pragma once
#include "gguf.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    bool init(const GGUF& g, std::string* error);
    std::vector<int32_t> encode(const std::string& text, bool addBos) const;
    std::vector<uint8_t> tokenBytes(int32_t id) const;
    bool isSpecial(int32_t id) const;
    bool isEos(int32_t id) const;

    int32_t bosId = 151643, eosId = 151645, padId = 151643;
    bool addBosDefault = false;
    std::string chatTemplate;
    int vocabSize = 0;

private:
    bool sentencePiece = false;
    bool addSpacePrefix = false;
    std::vector<std::string> tokens;
    std::vector<int32_t> tokenTypes;
    std::unordered_map<std::string, int32_t> tokenToId;
    std::unordered_map<std::string, int> mergeRank;
    std::vector<std::pair<std::string, int32_t>> specials; // sorted by length desc
    std::vector<int32_t> eosIds;
    std::vector<int32_t> byteToCodepoint; // 256 entries
    std::unordered_map<int32_t, uint8_t> codepointToByte;
    mutable std::unordered_map<std::string, std::vector<int32_t>> bpeCache;
    mutable std::unordered_map<std::string, std::vector<int32_t>> spmCache;

    std::vector<std::string> pretokenize(const std::string& text) const;
    std::vector<int32_t> bpe(const std::string& chunk) const;
    std::vector<int32_t> spmBpe(const std::string& normalized) const;
    std::vector<int32_t> encodeSentencePiece(const std::string& text, bool addBos) const;
};

std::string utf8Encode(uint32_t cp);
std::vector<uint32_t> utf8Decode(const std::string& s);
// Extracts complete UTF-8 sequences from pending bytes, leaving an incomplete tail.
std::string takeValidUtf8(std::string& pending);
