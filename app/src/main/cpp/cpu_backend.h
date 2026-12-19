#pragma once
#include "model.h"
#include "quant.h"
#include <functional>
#include <memory>

class CpuBackend {
public:
    bool load(const GGUF& g, const ModelConfig& cfg, int ctxLen, std::function<void(int)> progress,
              std::string* error, int threads = 0);
    void reset();
    bool forward(int token, int pos, bool needLogits, std::vector<float>& logits, std::string* error);
    int contextLength() const { return ctxLen; }
    int threadCount() const { return pool ? pool->size() : 1; }

private:
    struct LayerWeights {
        QTensor wq, wk, wv, wo, wg, wu, wd;
        std::vector<float> attnNorm, ffnNorm, bq, bk, bv;
        bool hasBias = false;
    };
    ModelConfig cfg;
    int ctxLen = 2048;
    QTensor tokenEmbd, outputWeight;
    std::vector<float> outputNorm;
    std::vector<LayerWeights> layers;
    std::vector<float> kCache, vCache; // [layer][nKv][ctx][headDim]
    std::vector<float> x, normed, q, k, v, attnOut, proj, gate, up, act;
    std::vector<float> scores; // reused attention score buffer (size >= ctxLen)
    MatvecScratch mvScratch;   // reused activation-quantization scratch for every layer/head matvec
    std::unique_ptr<ThreadPool> pool;
};
