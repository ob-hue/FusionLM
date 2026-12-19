#pragma once
#include "model.h"
#include "quant.h"
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct GpuProbeInfo {
    bool available = false;
    std::string deviceName;
    std::string error;
};

class VulkanBackend {
public:
    ~VulkanBackend();
    static GpuProbeInfo probe();
    // firstNpuLayer: first layer whose FFN gate/up is executed by NPU. Layers [firstNpuLayer, nLayers)
    // are handled by the fused callback (NPU gate/up + CPU down+residual) when fusionCpu is true.
    // All large weights are stored as Q4_0 or Q8_0 on the GPU.
    bool load(const GGUF& g, const ModelConfig& cfg, int ctxLen, int firstNpuLayer, bool fusionCpu,
              std::function<void(int)> progress, std::string* error);
    // If needLogits is false the final RMSNorm/LM head are skipped (prefill optimization).
    // cpuHead=true: final RMSNorm runs on GPU, normalized hidden is returned in outNormed for CPU LM head.
    bool forward(int token, int pos, bool needLogits, bool cpuHead,
                 const std::function<bool(int, const float*, const float*, float*)>& cpuLayer,
                 std::vector<float>& outLogits, std::vector<float>& outNormed, std::string* error);
    void reset() {}
    const std::string& gpuName() const { return deviceName; }

private:
    struct Buffer { void* handle = nullptr; void* memory = nullptr; void* mapped = nullptr; size_t size = 0; unsigned memType = 0; };
    struct Pipe { void* dsl = nullptr; void* layout = nullptr; void* pipeline = nullptr; int nBufs = 0; };
    struct LayerGpu {
        bool npu = false;
        uint32_t wqType = 0, wkType = 0, wvType = 0, woType = 0;
        uint32_t wgType = 0, wuType = 0, wdType = 0;
        Buffer attnNorm, ffnNorm, bq, bk, bv;
        Buffer wq, wk, wv, wo, wg, wu, wd;
        Buffer kCache, vCache;
        void* dNormAttn = nullptr; void* dQ = nullptr; void* dK = nullptr; void* dV = nullptr;
        void* dRope = nullptr; void* dKv = nullptr; void* dAttn = nullptr; void* dO = nullptr;
        void* dAdd1 = nullptr; void* dNormFfn = nullptr; void* dGate = nullptr; void* dUp = nullptr;
        void* dSilu = nullptr; void* dDown = nullptr; void* dAdd2 = nullptr;
    };

    bool ready = false;
    std::string deviceName;
    ModelConfig cfg;
    int ctxLen = 2048;
    int firstNpuLayer = 1 << 30;
    bool fusionCpu = false;
    int E = 0, I = 0, Q = 0, KV = 0, HD = 0, Hq = 0, Hkv = 0, V = 0;

    Buffer tokenEmbd, outputWeight, outputNorm, dummyBias, dummyF32;
    Buffer ropeFreq;
    uint32_t tokenEmbdType = 0, outputWeightType = 0;
    Buffer xCur, xTmp, normed, normedFF, q, k, v, attnOut, oOut, gateBuf, upBuf, actBuf, ffnOut, logitsBuf;
    std::vector<LayerGpu> layers;

    void* instance = nullptr; void* phys = nullptr; void* device = nullptr; void* queue = nullptr;
    void* cmdPool = nullptr; void* cmd = nullptr; void* fence = nullptr; void* descPool = nullptr;
    unsigned queueFamily = 0;

    Pipe pRms, pMatvec, pAdd, pSilu, pRope, pKv, pAttn, pEmbed;
    void* embedSet = nullptr;
    void* finalNormSet = nullptr;
    void* finalLmSet = nullptr;
    std::vector<std::pair<void*, void*>> trackedBuffers; // (VkBuffer, VkDeviceMemory)

    bool createBuffer(Buffer& b, size_t bytes, std::string* error);
    bool uploadWeight(const GGUF& g, const std::string& name, Buffer& dst, uint32_t& wtype, std::string* error);
    bool uploadF32(const std::vector<float>& data, Buffer& dst, std::string* error);
    bool uploadF32Tensor(const GGUF& g, const std::string& name, Buffer& dst, std::string* error);
    void* makeSet(const Pipe& p, const std::vector<Buffer*>& buffers);
    bool makePipe(Pipe& p, const uint32_t* spv, size_t spvBytes, int nBufs, uint32_t pushSize, std::string* error);
    bool beginCmd(std::string* error);
    bool submitCmd(std::string* error);
    void barrier();
    void dispatch(const Pipe& p, void* set, uint32_t gx, uint32_t gy, uint32_t gz, const void* pc, uint32_t pcSize);
    void hostWrite(Buffer& b, const void* src, size_t bytes);
    void hostRead(Buffer& b, void* dst, size_t bytes);
};
