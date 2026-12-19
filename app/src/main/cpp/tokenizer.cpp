#include "tokenizer.h"
#include <algorithm>
#include <climits>
#include <cstring>

std::string utf8Encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back((char)cp);
    else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

std::vector<uint32_t> utf8Decode(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = (uint8_t)s[i];
        uint32_t cp; int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c >> 5) == 6 && i + 1 < s.size()) { cp = ((c & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F); n = 2; }
        else if ((c >> 4) == 14 && i + 2 < s.size()) { cp = ((c & 0x0F) << 12) | (((uint8_t)s[i + 1] & 0x3F) << 6) | ((uint8_t)s[i + 2] & 0x3F); n = 3; }
        else if ((c >> 3) == 30 && i + 3 < s.size()) { cp = ((c & 0x07) << 18) | (((uint8_t)s[i + 1] & 0x3F) << 12) | (((uint8_t)s[i + 2] & 0x3F) << 6) | ((uint8_t)s[i + 3] & 0x3F); n = 4; }
        else { cp = c; n = 1; }
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::string takeValidUtf8(std::string& pending) {
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        uint8_t c = (uint8_t)pending[i];
        int need = 0;
        if (c < 0x80) need = 1;
        else if ((c >> 5) == 6) need = 2;
        else if ((c >> 4) == 14) need = 3;
        else if ((c >> 3) == 30) need = 4;
        else { // invalid lead byte: skip
            i++;
            continue;
        }
        if (i + need > pending.size()) break;
        bool valid = true;
        for (int k = 1; k < need; ++k) if (((uint8_t)pending[i + k] & 0xC0) != 0x80) { valid = false; break; }
        if (!valid) { i++; continue; }
        out.append(pending, i, need);
        i += need;
    }
    pending.erase(0, i);
    return out;
}

bool Tokenizer::init(const GGUF& g, std::string* error) {
    tokens.clear(); tokenTypes.clear(); tokenToId.clear(); mergeRank.clear(); specials.clear();
    eosIds.clear(); byteToCodepoint.clear(); codepointToByte.clear(); bpeCache.clear(); spmCache.clear();
    std::string tokenizerModel = g.getString("tokenizer.ggml.model", "gpt2");
    std::string tokenizerPre = g.getString("tokenizer.ggml.pre", "");
    sentencePiece = (tokenizerModel == "llama");
    tokens = g.getStrings("tokenizer.ggml.tokens");
    auto types = g.getInts("tokenizer.ggml.token_type");
    auto merges = g.getStrings("tokenizer.ggml.merges");
    if (tokens.empty() || tokens.size() > 1000000) { if (error) *error = "Tokenizer 词表缺失"; return false; }
    vocabSize = (int)tokens.size();
    tokenTypes.assign(tokens.size(), 1);
    for (size_t i = 0; i < tokens.size() && i < types.size(); ++i) tokenTypes[i] = (int32_t)types[i];
    for (int i = 0; i < vocabSize; ++i) {
        if (!tokens[i].empty()) tokenToId.emplace(tokens[i], i);
        if (tokenTypes[i] == 3 || tokenTypes[i] == 4) specials.emplace_back(tokens[i], i);
    }
    std::sort(specials.begin(), specials.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
    mergeRank.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) mergeRank.emplace(merges[i], (int)i);

    // GPT-2 byte -> unicode codepoint table.
    byteToCodepoint.resize(256);
    std::vector<int> bs;
    for (int i = 33; i <= 126; ++i) bs.push_back(i);
    for (int i = 161; i <= 172; ++i) bs.push_back(i);
    for (int i = 174; i <= 255; ++i) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n); n++; }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        byteToCodepoint[bs[i]] = cs[i];
        codepointToByte[cs[i]] = (uint8_t)bs[i];
    }
    bosId = (int32_t)g.getInt("tokenizer.ggml.bos_token_id", 151643);
    eosId = (int32_t)g.getInt("tokenizer.ggml.eos_token_id", 151645);
    padId = (int32_t)g.getInt("tokenizer.ggml.padding_token_id", 151643);
    int64_t addBosMeta = g.getInt("tokenizer.ggml.add_bos_token", -1);
    if (addBosMeta >= 0) {
        addBosDefault = addBosMeta != 0;
    } else {
        // SentencePiece Llama tokenizers (TinyLlama) and Llama-3 BPE tokenizers
        // default to a leading BOS when the GGUF omits add_bos_token.
        addBosDefault = sentencePiece || tokenizerPre == "llama-bpe";
    }
    addSpacePrefix = sentencePiece && g.getInt("tokenizer.ggml.add_space_prefix", 1) != 0;
    chatTemplate = g.getString("tokenizer.chat_template", "");
    eosIds.clear();
    auto addEos = [&](int32_t id) {
        if (id >= 0 && id < vocabSize && std::find(eosIds.begin(), eosIds.end(), id) == eosIds.end()) eosIds.push_back(id);
    };
    addEos(eosId);
    for (const char* name : {"<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<|endoftext|>"}) {
        auto it = tokenToId.find(name);
        if (it != tokenToId.end()) addEos(it->second);
    }
    return true;
}

bool Tokenizer::isSpecial(int32_t id) const {
    return id < 0 || id >= vocabSize || tokenTypes[id] == 3 || tokenTypes[id] == 4;
}

bool Tokenizer::isEos(int32_t id) const {
    return std::find(eosIds.begin(), eosIds.end(), id) != eosIds.end();
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<std::string> chunks;
    auto isLetter = [](uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    auto isDigit = [](uint8_t c) { return c >= '0' && c <= '9'; };
    auto isSpace = [](uint8_t c) { return c == ' ' || c == '\t'; };
    size_t i = 0;
    while (i < text.size()) {
        uint8_t c = (uint8_t)text[i];
        std::string chunk;
        if (c == '\r' || c == '\n') {
            while (i < text.size() && (text[i] == '\r' || text[i] == '\n')) chunk.push_back(text[i++]);
        } else if (isSpace(c)) {
            while (i < text.size() && isSpace((uint8_t)text[i])) chunk.push_back(text[i++]);
            // A single leading space attaches to the following non-space token (GPT-2 style).
            if (chunk == " " && i < text.size() && text[i] != '\r' && text[i] != '\n' && !isSpace((uint8_t)text[i])) {
                uint8_t d = (uint8_t)text[i];
                if (isLetter(d)) {
                    while (i < text.size() && isLetter((uint8_t)text[i])) chunk.push_back(text[i++]);
                } else if (isDigit(d)) {
                    chunk.push_back(text[i++]);
                } else if (d < 0x80) {
                    while (i < text.size() && (uint8_t)text[i] >= 33 && (uint8_t)text[i] <= 126 && !isLetter((uint8_t)text[i]) && !isDigit((uint8_t)text[i])) chunk.push_back(text[i++]);
                } else {
                    chunk.push_back(text[i++]);
                    while (i < text.size() && ((uint8_t)text[i] & 0xC0) == 0x80) chunk.push_back(text[i++]);
                }
            }
        } else if (isLetter(c)) {
            while (i < text.size() && isLetter((uint8_t)text[i])) chunk.push_back(text[i++]);
        } else if (isDigit(c)) {
            chunk.push_back(text[i++]);
        } else if (c < 0x80) {
            while (i < text.size()) {
                uint8_t d = (uint8_t)text[i];
                if (d < 0x80 && d >= 33 && d <= 126 && !isLetter(d) && !isDigit(d)) chunk.push_back(text[i++]);
                else break;
            }
        } else {
            // One UTF-8 character per chunk for non-ASCII text.
            chunk.push_back(text[i++]);
            while (i < text.size() && ((uint8_t)text[i] & 0xC0) == 0x80) chunk.push_back(text[i++]);
        }
        if (!chunk.empty()) chunks.push_back(std::move(chunk));
    }
    return chunks;
}

std::vector<int32_t> Tokenizer::bpe(const std::string& chunk) const {
    auto cacheIt = bpeCache.find(chunk);
    if (cacheIt != bpeCache.end()) return cacheIt->second;
    // Byte-level encode chunk into unicode symbols.
    std::string encoded;
    for (unsigned char b : chunk) encoded += utf8Encode((uint32_t)byteToCodepoint[b]);
    std::vector<std::string> syms;
    for (uint32_t cp : utf8Decode(encoded)) syms.push_back(utf8Encode(cp));
    std::vector<int32_t> out;
    if (!syms.empty()) {
        while (syms.size() > 1) {
            int bestRank = INT32_MAX; size_t bestPos = (size_t)-1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = mergeRank.find(syms[i] + " " + syms[i + 1]);
                if (it != mergeRank.end() && it->second < bestRank) { bestRank = it->second; bestPos = i; }
            }
            if (bestPos == (size_t)-1) break;
            std::string merged = syms[bestPos] + syms[bestPos + 1];
            std::vector<std::string> next;
            next.reserve(syms.size());
            for (size_t i = 0; i < syms.size();) {
                if (i + 1 < syms.size() && syms[i] == syms[bestPos] && syms[i + 1] == syms[bestPos + 1]) {
                    next.push_back(merged); i += 2;
                } else next.push_back(syms[i++]);
            }
            syms.swap(next);
        }
        for (auto& sym : syms) {
            auto it = tokenToId.find(sym);
            if (it != tokenToId.end()) {
                out.push_back(it->second);
            } else {
                // Byte fallback: convert unicode symbols back to raw bytes.
                std::vector<uint8_t> raw;
                bool ok = true;
                for (uint32_t cp : utf8Decode(sym)) {
                    auto bt = codepointToByte.find(cp);
                    if (bt != codepointToByte.end()) raw.push_back(bt->second);
                    else if (cp < 0x80) raw.push_back((uint8_t)cp);
                    else { ok = false; break; }
                }
                if (ok) {
                    for (uint8_t b : raw) {
                        char buf[16]; snprintf(buf, sizeof(buf), "<0x%02X>", b);
                        auto ft = tokenToId.find(buf);
                        if (ft != tokenToId.end()) out.push_back(ft->second);
                    }
                }
            }
        }
    }
    if (bpeCache.size() < 4096) bpeCache.emplace(chunk, out);
    return out;
}

std::vector<int32_t> Tokenizer::spmBpe(const std::string& normalized) const {
    auto cacheIt = spmCache.find(normalized);
    if (cacheIt != spmCache.end()) return cacheIt->second;
    std::vector<std::string> syms;
    for (uint32_t cp : utf8Decode(normalized)) syms.push_back(utf8Encode(cp));
    std::vector<int32_t> out;
    while (syms.size() > 1) {
        int bestRank = INT32_MAX;
        size_t bestPos = (size_t)-1;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = mergeRank.find(syms[i] + " " + syms[i + 1]);
            if (it != mergeRank.end() && it->second < bestRank) {
                bestRank = it->second;
                bestPos = i;
            }
        }
        if (bestPos == (size_t)-1) break;
        std::string merged = syms[bestPos] + syms[bestPos + 1];
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == syms[bestPos] && syms[i + 1] == syms[bestPos + 1]) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(syms[i++]);
            }
        }
        syms.swap(next);
    }
    for (const auto& sym : syms) {
        auto it = tokenToId.find(sym);
        if (it != tokenToId.end()) {
            out.push_back(it->second);
            continue;
        }
        for (unsigned char b : sym) {
            char buf[16];
            snprintf(buf, sizeof(buf), "<0x%02X>", b);
            auto ft = tokenToId.find(buf);
            if (ft != tokenToId.end()) {
                out.push_back(ft->second);
            } else if (padId >= 0 && padId < vocabSize) {
                out.push_back(padId);
            }
        }
    }
    if (spmCache.size() < 4096) spmCache.emplace(normalized, out);
    return out;
}

std::vector<int32_t> Tokenizer::encodeSentencePiece(const std::string& text, bool addBos) const {
    std::vector<int32_t> out;
    if (addBos) {
        bool hasLeadingBos = false;
        if (bosId >= 0 && bosId < vocabSize) {
            const std::string& bs = tokens[(size_t)bosId];
            hasLeadingBos = !bs.empty() && text.size() >= bs.size() && text.compare(0, bs.size(), bs) == 0;
        }
        if (!hasLeadingBos) out.push_back(bosId);
    }
    std::string normalized;
    bool needPrefix = true;
    auto flush = [&]() {
        if (normalized.empty()) return;
        auto ids = spmBpe(normalized);
        out.insert(out.end(), ids.begin(), ids.end());
        normalized.clear();
    };
    size_t i = 0;
    while (i < text.size()) {
        int matchedId = -1;
        size_t matchedLen = 0;
        if (text[i] == '<') {
            for (const auto& sp : specials) {
                if (sp.first.size() <= text.size() - i && text.compare(i, sp.first.size(), sp.first) == 0) {
                    matchedId = sp.second;
                    matchedLen = sp.first.size();
                    break;
                }
            }
        }
        if (matchedId >= 0) {
            flush();
            out.push_back(matchedId);
            i += matchedLen;
            needPrefix = true;
            continue;
        }
        if (needPrefix) {
            if (addSpacePrefix && text[i] != ' ') normalized += "\xE2\x96\x81"; // U+2581 ▁
            needPrefix = false;
        }
        if (text[i] == ' ') {
            normalized += "\xE2\x96\x81";
            ++i;
        } else {
            normalized.push_back(text[i++]);
        }
    }
    flush();
    return out;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool addBos) const {
    if (sentencePiece) return encodeSentencePiece(text, addBos);
    std::vector<int32_t> out;
    if (addBos) {
        bool hasLeadingBos = false;
        if (bosId >= 0 && bosId < vocabSize) {
            const std::string& bs = tokens[(size_t)bosId];
            hasLeadingBos = !bs.empty() && text.size() >= bs.size() && text.compare(0, bs.size(), bs) == 0;
        }
        if (!hasLeadingBos) out.push_back(bosId);
    }
    size_t i = 0;
    size_t spanStart = 0;
    auto flush = [&](size_t end) {
        if (end <= spanStart) return;
        std::string span = text.substr(spanStart, end - spanStart);
        for (auto& chunk : pretokenize(span)) {
            auto ids = bpe(chunk);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    };
    while (i < text.size()) {
        int matchedId = -1; size_t matchedLen = 0;
        if (text[i] == '<') {
            for (auto& sp : specials) {
                if (sp.first.size() <= text.size() - i && text.compare(i, sp.first.size(), sp.first) == 0) {
                    matchedId = sp.second; matchedLen = sp.first.size(); break;
                }
            }
        }
        if (matchedId >= 0) {
            flush(i);
            out.push_back(matchedId);
            i += matchedLen; spanStart = i;
        } else i++;
    }
    flush(text.size());
    return out;
}

std::vector<uint8_t> Tokenizer::tokenBytes(int32_t id) const {
    std::vector<uint8_t> out;
    if (id < 0 || id >= vocabSize) return out;
    if (tokenTypes[id] == 3 || tokenTypes[id] == 4) return out;
    const std::string& s = tokens[id];
    if ((tokenTypes[id] == 5 || tokenTypes[id] == 6) && s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int a = hex(s[3]), b = hex(s[4]);
        if (a >= 0 && b >= 0) out.push_back((uint8_t)(a * 16 + b));
        return out;
    }
    if (sentencePiece) {
        for (uint32_t cp : utf8Decode(s)) {
            if (cp == 0x2581) out.push_back(' ');
            else {
                std::string u = utf8Encode(cp);
                out.insert(out.end(), u.begin(), u.end());
            }
        }
        return out;
    }
    for (uint32_t cp : utf8Decode(s)) {
        auto it = codepointToByte.find(cp);
        if (it != codepointToByte.end()) out.push_back(it->second);
        else {
            std::string u = utf8Encode(cp);
            out.insert(out.end(), u.begin(), u.end());
        }
    }
    return out;
}
