#pragma once
#include "gguf.h"
#include <string>
#include <vector>

struct ModelConfig {
    std::string arch;
    std::string name;
    int nLayers = 0;
    int nEmbd = 0;
    int nFF = 0;
    int nHead = 0;
    int nHeadKv = 0;
    int headDim = 0;
    int nVocab = 0;
    float ropeTheta = 10000.0f;
    // 0 = split-half pairing (Qwen2 / SmolLM2 GGUF layout), 1 = adjacent
    // even/odd pairing (Llama / Llama-3.2 GGUF layout).
    int ropeLayout = 0;
    // Optional per-pair inverse RoPE frequencies (length == headDim / 2).
    // Populated from GGUF rope_freqs.weight or inferred Llama3 RoPE scaling.
    std::vector<float> ropeInvFreq;
    float rmsEps = 1e-6f;
    int ctxTrain = 32768;
    bool hasQkvBias = false;
    bool hasFFNBias = false;
    bool tiedOutput = false;
    bool ok = false;
    std::string error;
};

ModelConfig loadModelConfig(const GGUF& g, int vocabSize);

struct LayerHostWeights {
    std::vector<uint16_t> wq, wk, wv, wo, wg, wu, wd;
    std::vector<float> bq, bk, bv;
    std::vector<float> attnNorm, ffnNorm;
    std::vector<uint16_t> biasGate, biasUp, biasDown; // optional fp16 (unused for Qwen2)
    bool hasBias = false;
};

// Half-precision float conversion table for fast CPU dots.
const float* halfTable();
void rmsnormCpu(const float* in, const float* w, float* out, int n, float eps);
void matvecHalfCpu(const uint16_t* w, const float* x, float* y, int n, int k, const float* bias = nullptr);
void ropeOne(float* vec, int headDim, int pos, float theta);
void siluMulCpu(const float* gate, const float* up, float* out, int n);
