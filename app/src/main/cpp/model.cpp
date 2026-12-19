#include "model.h"
#include <cmath>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

std::mutex& ropeRegistryMutex() {
    static std::mutex m;
    return m;
}

struct RopeTable {
    bool adjacentPairs = false;
    std::vector<float> invFreq;
};

std::unordered_map<uint64_t, RopeTable>& ropeRegistry() {
    static std::unordered_map<uint64_t, RopeTable> tables;
    return tables;
}

uint64_t ropeKey(float theta, int headDim) {
    uint32_t bits = 0;
    std::memcpy(&bits, &theta, sizeof(bits));
    return ((uint64_t)bits << 32) | (uint32_t)headDim;
}

void registerRopeTable(float theta, int headDim, bool adjacentPairs, const std::vector<float>& invFreq) {
    if (headDim <= 0) return;
    std::lock_guard<std::mutex> lock(ropeRegistryMutex());
    RopeTable table;
    table.adjacentPairs = adjacentPairs;
    table.invFreq = invFreq;
    ropeRegistry()[ropeKey(theta, headDim)] = std::move(table);
}

std::vector<float> llama3InvFreq(float theta, int headDim, float factor, float lowFreqFactor,
                                 float highFreqFactor, float originalCtx) {
    std::vector<float> inv((size_t)(headDim / 2));
    if (factor <= 0.0f || lowFreqFactor <= 0.0f || highFreqFactor <= lowFreqFactor ||
        originalCtx <= 0.0f) {
        return {};
    }
    const double lowWavelen = (double)originalCtx / (double)lowFreqFactor;
    const double highWavelen = (double)originalCtx / (double)highFreqFactor;
    for (int i = 0; i < headDim / 2; ++i) {
        double base = std::pow((double)theta, -2.0 * (double)i / (double)headDim);
        double wavelen = 2.0 * 3.14159265358979323846 / base;
        double scale = 1.0;
        if (wavelen > lowWavelen) {
            scale = 1.0 / (double)factor;
        } else if (wavelen >= highWavelen) {
            double smooth = ((double)originalCtx / wavelen - (double)lowFreqFactor) /
                            ((double)highFreqFactor - (double)lowFreqFactor);
            scale = (1.0 - smooth) / (double)factor + smooth;
        }
        inv[(size_t)i] = (float)(base * scale);
    }
    return inv;
}

} // namespace

const float* halfTable() {
    static float table[65536];
    static bool inited = false;
    if (!inited) {
        for (int i = 0; i < 65536; ++i) table[i] = halfToFloat((uint16_t)i);
        inited = true;
    }
    return table;
}

ModelConfig loadModelConfig(const GGUF& g, int vocabSize) {
    ModelConfig c;
    c.arch = g.getString("general.architecture");
    c.name = g.getString("general.name", "local-model");
    std::string p = c.arch + ".";
    c.nLayers = (int)g.getInt(p + "block_count");
    c.nEmbd = (int)g.getInt(p + "embedding_length");
    c.nFF = (int)g.getInt(p + "feed_forward_length");
    c.nHead = (int)g.getInt(p + "attention.head_count");
    c.nHeadKv = (int)g.getInt(p + "attention.head_count_kv", c.nHead);
    c.headDim = c.nHead > 0 ? c.nEmbd / c.nHead : 0;
    c.ropeTheta = (float)g.getFloat(p + "rope.freq_base", 10000.0);
    c.rmsEps = (float)g.getFloat(p + "attention.layer_norm_rms_epsilon", 1e-6);
    c.ctxTrain = (int)g.getInt(p + "context_length", 2048);
    c.nVocab = vocabSize;
    if (c.arch != "qwen2" && c.arch != "llama") { c.error = "仅支持 Qwen2/Qwen2.5/Llama GGUF，当前: " + c.arch; return c; }
    if (c.nLayers <= 0 || c.nEmbd <= 0 || c.nFF <= 0 || c.nHead <= 0 || c.headDim <= 0 || c.nHeadKv <= 0 || (c.nHead % c.nHeadKv) != 0) {
        c.error = "模型结构参数无效";
        return c;
    }
    c.hasQkvBias = g.tensor("blk.0.attn_q.bias") != nullptr;
    c.hasFFNBias = g.tensor("blk.0.ffn_gate.bias") != nullptr;
    c.tiedOutput = g.tensor("output.weight") == nullptr;
    bool hasRoPE = g.tensor("blk.0.attn_q.weight") != nullptr && g.tensor("blk.0.ffn_gate.weight") != nullptr;
    if (!hasRoPE) { c.error = "模型缺少注意力/前馈张量"; return c; }
    if (g.tensor("token_embd.weight") == nullptr || g.tensor("output_norm.weight") == nullptr) {
        c.error = "模型缺少词嵌入或输出归一化权重"; return c;
    }

    // GGUF does not carry a single canonical RoPE pair layout. Llama / Llama3
    // GGUFs (including the Llama-3.2 Unsloth Q4_0/Q8_0 files and SentencePiece
    // TinyLlama) store Q/K in the adjacent-pair layout, while Qwen2 and SmolLM2
    // GGUFs keep the HuggingFace split-half layout.
    const std::string tokPre = g.getString("tokenizer.ggml.pre", "");
    std::string lowerName = c.name;
    std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(),
                   [](unsigned char ch) { return (char)std::tolower(ch); });
    const bool splitHalfLayout = (c.arch == "qwen2") || (tokPre == "qwen2") || (tokPre == "smollm") ||
                                 (lowerName.find("smollm") != std::string::npos);
    c.ropeLayout = splitHalfLayout ? 0 : 1;

    // Llama-3.2 1B/3B and some other converted GGUFs store the per-dimension
    // inverse-frequency scaling (Llama3 RoPE scaling, factor=32, original
    // context=8192) in rope_freqs.weight instead of rope.scaling metadata.
    // The tensor contains base_frequency / scaled_frequency (>= 1).
    const int ropeDims = (int)g.getInt(p + "rope.dimension_count", c.headDim);
    if (const TensorInfo* rf = g.tensor("rope_freqs.weight")) {
        std::vector<float> factors;
        if ((ropeDims == c.headDim) && tensorToFloat(*rf, g.tensorData(*rf), factors, nullptr) &&
            factors.size() == (size_t)(c.headDim / 2)) {
            std::vector<float> inv((size_t)(c.headDim / 2));
            bool valid = true;
            for (int i = 0; i < c.headDim / 2; ++i) {
                double base = std::pow((double)c.ropeTheta, -2.0 * (double)i / (double)c.headDim);
                if (!(factors[(size_t)i] > 1e-6f)) { valid = false; break; }
                inv[(size_t)i] = (float)(base / (double)factors[(size_t)i]);
            }
            if (valid) {
                c.ropeInvFreq = std::move(inv);
            }
        }
    }
    if (c.ropeInvFreq.empty()) {
        std::string scalingType = g.getString(p + "rope.scaling.type", g.getString("rope.scaling.type", ""));
        bool inferredLlama3 = false;
        if (scalingType.empty() && c.arch == "llama" && (c.headDim == 64 || c.headDim == 128) &&
            std::fabs(c.ropeTheta - 500000.0f) < 1.0f && c.ctxTrain >= 131072) {
            // Llama 3.1/3.2 GGUFs with missing scaling metadata match this
            // rope_theta + 128k context signature (headDim 64 for 1B/3B).
            scalingType = "llama3";
            inferredLlama3 = true;
        }
        if (scalingType == "llama3" || scalingType == "llama3.2") {
            float factor = (float)g.getFloat(p + "rope.scaling.factor", inferredLlama3 ? 32.0 : 8.0);
            float low = (float)g.getFloat(p + "rope.scaling.low_freq_factor", 1.0);
            float high = (float)g.getFloat(p + "rope.scaling.high_freq_factor", 4.0);
            float orig = (float)g.getFloat(p + "rope.scaling.original_context_length",
                                           (double)(inferredLlama3 ? 8192 : 4096));
            auto inv = llama3InvFreq(c.ropeTheta, c.headDim, factor, low, high, orig);
            if (!inv.empty()) {
                c.ropeInvFreq = std::move(inv);
            }
        }
    }
    registerRopeTable(c.ropeTheta, c.headDim, c.ropeLayout == 1, c.ropeInvFreq);
    c.ok = true;
    return c;
}

void rmsnormCpu(const float* in, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)in[i] * in[i];
    float scale = 1.0f / std::sqrt((float)(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = in[i] * scale * w[i];
}

void matvecHalfCpu(const uint16_t* w, const float* x, float* y, int n, int k, const float* bias) {
    const float* tbl = halfTable();
    for (int row = 0; row < n; ++row) {
        const uint16_t* wr = w + (size_t)row * k;
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) sum += tbl[wr[j]] * x[j];
        y[row] = sum + (bias ? bias[row] : 0.0f);
    }
}

void ropeOne(float* vec, int headDim, int pos, float theta) {
    int half = headDim / 2;
    std::lock_guard<std::mutex> lock(ropeRegistryMutex());
    auto it = ropeRegistry().find(ropeKey(theta, headDim));
    const RopeTable* table = it != ropeRegistry().end() ? &it->second : nullptr;
    const bool adjacent = table && table->adjacentPairs;
    const std::vector<float>* custom = table ? &table->invFreq : nullptr;
    for (int i = 0; i < half; ++i) {
        float freq = (custom && i < (int)custom->size())
                         ? (*custom)[(size_t)i]
                         : std::pow(theta, -2.0f * (float)i / (float)headDim);
        float ang = (float)pos * freq;
        float cs = std::cos(ang), sn = std::sin(ang);
        int a = adjacent ? 2 * i : i;
        int b = adjacent ? 2 * i + 1 : i + half;
        float x0 = vec[a], x1 = vec[b];
        vec[a] = x0 * cs - x1 * sn;
        vec[b] = x1 * cs + x0 * sn;
    }
}

void siluMulCpu(const float* gate, const float* up, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}
