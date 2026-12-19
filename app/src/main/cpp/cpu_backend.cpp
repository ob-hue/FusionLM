#include "cpu_backend.h"
#include <cmath>
#include <cstring>

bool CpuBackend::load(const GGUF& g, const ModelConfig& c, int ctx, std::function<void(int)> progress,
                      std::string* error, int threads) {
    cfg = c; ctxLen = ctx;
    pool = std::make_unique<ThreadPool>(threads);
    int E = cfg.nEmbd, I = cfg.nFF, Hq = cfg.nHead, Hkv = cfg.nHeadKv, HD = cfg.headDim;
    int KV = Hkv * HD, Q = Hq * HD;
    if (!loadQuantTensor(g, "token_embd.weight", tokenEmbd, error)) return false;
    if (cfg.tiedOutput) outputWeight = tokenEmbd;
    else if (!loadQuantTensor(g, "output.weight", outputWeight, error)) return false;
    const TensorInfo* on = g.tensor("output_norm.weight");
    if (!on || !tensorToFloat(*on, g.tensorData(*on), outputNorm, error)) {
        if (error && on) *error = "输出归一化权重无效";
        return false;
    }
    if (outputWeight.rows != (uint32_t)cfg.nVocab || tokenEmbd.rows < (uint32_t)cfg.nVocab) {
        if (error) *error = "词表大小与输出权重不一致";
        return false;
    }
    layers.resize(cfg.nLayers);
    for (int l = 0; l < cfg.nLayers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        auto& w = layers[l];
        const TensorInfo* tan = g.tensor(p + "attn_norm.weight");
        const TensorInfo* tfn = g.tensor(p + "ffn_norm.weight");
        if (!tan || !tfn ||
            !tensorToFloat(*tan, g.tensorData(*tan), w.attnNorm, error) ||
            !tensorToFloat(*tfn, g.tensorData(*tfn), w.ffnNorm, error)) {
            if (error && error->empty()) *error = "层归一化权重无效";
            return false;
        }
        bool ok = loadQuantTensor(g, p + "attn_q.weight", w.wq, error)
               && loadQuantTensor(g, p + "attn_k.weight", w.wk, error)
               && loadQuantTensor(g, p + "attn_v.weight", w.wv, error)
               && loadQuantTensor(g, p + "attn_output.weight", w.wo, error)
               && loadQuantTensor(g, p + "ffn_gate.weight", w.wg, error)
               && loadQuantTensor(g, p + "ffn_up.weight", w.wu, error)
               && loadQuantTensor(g, p + "ffn_down.weight", w.wd, error);
        if (!ok) return false;
        w.hasBias = cfg.hasQkvBias;
        if (w.hasBias) {
            const TensorInfo* bq = g.tensor(p + "attn_q.bias");
            const TensorInfo* bk = g.tensor(p + "attn_k.bias");
            const TensorInfo* bv = g.tensor(p + "attn_v.bias");
            if (!bq || !bk || !bv ||
                !tensorToFloat(*bq, g.tensorData(*bq), w.bq, error) ||
                !tensorToFloat(*bk, g.tensorData(*bk), w.bk, error) ||
                !tensorToFloat(*bv, g.tensorData(*bv), w.bv, error)) return false;
        }
        if (w.wq.rows != (uint32_t)Q || w.wq.cols != (uint32_t)E ||
            w.wk.rows != (uint32_t)KV || w.wk.cols != (uint32_t)E ||
            w.wv.rows != (uint32_t)KV || w.wv.cols != (uint32_t)E ||
            w.wo.rows != (uint32_t)E || w.wo.cols != (uint32_t)Q ||
            w.wg.rows != (uint32_t)I || w.wg.cols != (uint32_t)E ||
            w.wu.rows != (uint32_t)I || w.wu.cols != (uint32_t)E ||
            w.wd.rows != (uint32_t)E || w.wd.cols != (uint32_t)I) {
            if (error) *error = "模型张量形状不受支持（需要 Qwen2/Llama 标准 GQA 结构）";
            return false;
        }
        if (progress) progress((l + 1) * 100 / cfg.nLayers);
    }
    kCache.assign((size_t)cfg.nLayers * Hkv * ctxLen * HD, 0.0f);
    vCache.assign((size_t)cfg.nLayers * Hkv * ctxLen * HD, 0.0f);
    x.resize(E); normed.resize(E); q.resize(Q); k.resize(KV); v.resize(KV);
    attnOut.resize(Q); proj.resize(E); gate.resize(I); up.resize(I); act.resize(I);
    scores.resize((size_t)ctxLen);
    return true;
}

void CpuBackend::reset() {}

bool CpuBackend::forward(int token, int pos, bool needLogits, std::vector<float>& outLogits, std::string* error) {
    if (token < 0 || token >= cfg.nVocab) { if (error) *error = "token 越界"; return false; }
    if (pos < 0 || pos >= ctxLen) { if (error) *error = "上下文已满"; return false; }
    if (tokenEmbd.cols != (uint32_t)cfg.nEmbd) { if (error) *error = "词嵌入维度异常"; return false; }
    int E = cfg.nEmbd, I = cfg.nFF, Hq = cfg.nHead, Hkv = cfg.nHeadKv, HD = cfg.headDim, KV = Hkv * HD, Q = Hq * HD;
    float eps = cfg.rmsEps;
    int group = Hq / Hkv;
    float attnScale = 1.0f / std::sqrt((float)HD);
    dequantRowQ(tokenEmbd, (uint32_t)token, x.data());
    for (int l = 0; l < cfg.nLayers; ++l) {
        auto& w = layers[l];
        rmsnormCpu(x.data(), w.attnNorm.data(), normed.data(), E, eps);
        matvecQuant(w.wq, normed.data(), q.data(), pool.get(), w.hasBias ? w.bq.data() : nullptr, &mvScratch);
        matvecQuant(w.wk, normed.data(), k.data(), pool.get(), w.hasBias ? w.bk.data() : nullptr, &mvScratch);
        matvecQuant(w.wv, normed.data(), v.data(), pool.get(), w.hasBias ? w.bv.data() : nullptr, &mvScratch);
        for (int h = 0; h < Hq; ++h) ropeOne(q.data() + (size_t)h * HD, HD, pos, cfg.ropeTheta);
        for (int h = 0; h < Hkv; ++h) ropeOne(k.data() + (size_t)h * HD, HD, pos, cfg.ropeTheta);
        float* kc = kCache.data() + (size_t)l * Hkv * ctxLen * HD;
        float* vc = vCache.data() + (size_t)l * Hkv * ctxLen * HD;
        for (int h = 0; h < Hkv; ++h) {
            memcpy(kc + ((size_t)h * ctxLen + pos) * HD, k.data() + (size_t)h * HD, HD * sizeof(float));
            memcpy(vc + ((size_t)h * ctxLen + pos) * HD, v.data() + (size_t)h * HD, HD * sizeof(float));
        }
        float* scoresPtr = scores.data();
        for (int h = 0; h < Hq; ++h) {
            int kh = h / group;
            const float* qh = q.data() + (size_t)h * HD;
            const float* kbase = kc + (size_t)kh * ctxLen * HD;
            const float* vbase = vc + (size_t)kh * ctxLen * HD;
            float mx = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float* kt = kbase + (size_t)t * HD;
                float dot = 0.0f;
                for (int d = 0; d < HD; ++d) dot += qh[d] * kt[d];
                scoresPtr[t] = dot * attnScale;
                if (scoresPtr[t] > mx) mx = scoresPtr[t];
            }
            float sum = 0.0f;
            for (int t = 0; t <= pos; ++t) { scoresPtr[t] = std::exp(scoresPtr[t] - mx); sum += scoresPtr[t]; }
            float inv = 1.0f / sum;
            float* oh = attnOut.data() + (size_t)h * HD;
            memset(oh, 0, (size_t)HD * sizeof(float));
            for (int t = 0; t <= pos; ++t) {
                float p = scoresPtr[t] * inv;
                const float* vt = vbase + (size_t)t * HD;
                for (int d = 0; d < HD; ++d) oh[d] += p * vt[d];
            }
        }
        matvecQuant(w.wo, attnOut.data(), proj.data(), pool.get(), nullptr, &mvScratch);
        for (int i = 0; i < E; ++i) x[(size_t)i] += proj[(size_t)i];
        rmsnormCpu(x.data(), w.ffnNorm.data(), normed.data(), E, eps);
        matvecQuant(w.wg, normed.data(), gate.data(), pool.get(), nullptr, &mvScratch);
        matvecQuant(w.wu, normed.data(), up.data(), pool.get(), nullptr, &mvScratch);
        siluMulCpu(gate.data(), up.data(), act.data(), I);
        matvecQuant(w.wd, act.data(), proj.data(), pool.get(), nullptr, &mvScratch);
        for (int i = 0; i < E; ++i) x[(size_t)i] += proj[(size_t)i];
    }
    if (needLogits) {
        rmsnormCpu(x.data(), outputNorm.data(), normed.data(), E, eps);
        // matvecQuant writes every output row: no zero-fill or extra copy needed.
        outLogits.resize((size_t)cfg.nVocab);
        matvecQuant(outputWeight, normed.data(), outLogits.data(), pool.get(), nullptr, &mvScratch);
    }
    return true;
}
