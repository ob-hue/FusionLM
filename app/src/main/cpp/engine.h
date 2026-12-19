#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include "model.h"
#include "cpu_backend.h"
#include "quant.h"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#ifdef __ANDROID__
#include "vulkan_backend.h"
#include "npu_backend.h"
#include "npu_factory.h"
#endif

using EngineEmit = std::function<void(const std::string& type, const std::string& data)>;

class HybridEngine {
public:
    static std::string probeJson();
    std::string load(const std::string& modelPath, const std::string& optionsJson, EngineEmit emit);
    std::string generate(const std::string& prompt, const std::string& paramsJson, EngineEmit emit);
    void requestStop() { stopFlag.store(true); }
    void reset() { cachedTokens.clear(); }
    std::string infoJson() const;

private:
    GGUF gguf;
    Tokenizer tokenizer;
    ModelConfig cfg;
    std::unique_ptr<CpuBackend> cpu;
    std::unique_ptr<ThreadPool> pool;
    QTensor cpuHeadWeight;
    std::vector<QTensor> npuDown; // CPU down-projection weights for NPU layers
#ifdef __ANDROID__
    std::unique_ptr<VulkanBackend> gpu;
    std::unique_ptr<NpuBackend> npu;
    struct SimNpuLayer { QTensor wg, wu; };
    std::vector<SimNpuLayer> simLayers;
    bool simNpu = false;
#endif
    bool loaded = false;
    bool usingGpu = false;
    bool cpuAssist = false;
    std::string mode = "fusion";
    std::string gpuName, npuStatus, npuVersion, npuDevice, fallbackReason, loadError;
    int requestedNpuLayers = 0;
    int npuStartLayer = 1 << 30;
    int ctxLen = 2048;
    int npuLayersUsed = 0;
    int cpuThreads = 8;
    long long loadMs = 0;
    std::atomic<bool> stopFlag{false};
    // Token ids whose KV entries are valid at positions [0, cachedTokens.size()).
    // Maintained incrementally by generate(); cleared by load()/reset().
    std::vector<int32_t> cachedTokens;

    bool forwardToken(int token, int pos, bool needLogits, std::vector<float>& logits, std::string* error);
};
