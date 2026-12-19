#include "engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <sstream>
#include <thread>

namespace {
long long findJsonInt(const std::string& j, const std::string& key, long long def) {
    std::string pat = "\"" + key + "\"";
    size_t p = j.find(pat);
    if (p == std::string::npos) return def;
    p = j.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    p++;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t')) p++;
    char* endp = nullptr;
    long long v = strtoll(j.c_str() + p, &endp, 10);
    return endp == j.c_str() + p ? def : v;
}
double findJsonDouble(const std::string& j, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    size_t p = j.find(pat);
    if (p == std::string::npos) return def;
    p = j.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    char* endp = nullptr;
    double v = strtod(j.c_str() + p + 1, &endp);
    return endp == j.c_str() + p + 1 ? def : v;
}
std::string findJsonString(const std::string& j, const std::string& key, const std::string& def) {
    std::string pat = "\"" + key + "\"";
    size_t p = j.find(pat);
    if (p == std::string::npos) return def;
    p = j.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    p = j.find('"', p);
    if (p == std::string::npos) return def;
    p++;
    size_t q = j.find('"', p);
    if (q == std::string::npos) return def;
    return j.substr(p, q - p);
}
std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", (unsigned char)c); o += b; }
        else o.push_back(c);
    }
    return o;
}
long long nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int defaultThreads() {
    int hw = (int)std::thread::hardware_concurrency();
    return std::max(1, std::min(hw > 0 ? hw : 4, 8));
}
}

std::string HybridEngine::probeJson() {
    std::ostringstream o;
    bool gpuOk = false, npuOk = false;
    std::string gpuName, gpuErr, npuStatus = "NPU 探测不可用", npuVersion, npuDevice, npuDevices = "无", npuDiagnostics;
    int cores = (int)std::thread::hardware_concurrency();
#ifdef __ANDROID__
    GpuProbeInfo gi = VulkanBackend::probe();
    gpuOk = gi.available; gpuName = gi.deviceName; gpuErr = gi.error;
    std::string statusOut, diagOut;
    auto probe = createBestNpuBackend(&statusOut, &diagOut);
    if (probe && probe->probe()) {
        npuOk = true;
        npuStatus = probe->statusText(); npuVersion = probe->versionText(); npuDevice = probe->deviceText(); npuDevices = probe->devicesText();
        npuDiagnostics = probe->diagnosticsText();
        if (npuDiagnostics.empty()) npuDiagnostics = diagOut;
        if (npuDevices.empty()) npuDevices = "无";
    } else {
        npuOk = false;
        npuStatus = statusOut.empty() ? (probe ? probe->statusText() : "未发现可用的 NPU 后端（MediaTek NeuroPilot / NNAPI 加速器）") : statusOut;
        npuDiagnostics = diagOut;
    }
#else
    gpuErr = "host build（仅 CPU）";
    npuStatus = "host build（仅 CPU）";
#endif
    o << "{\"gpuAvailable\":" << (gpuOk ? "true" : "false")
      << ",\"gpuName\":\"" << jsonEscape(gpuName) << "\",\"gpuError\":\"" << jsonEscape(gpuErr) << "\""
      << ",\"npuAvailable\":" << (npuOk ? "true" : "false") << ",\"npuStatus\":\"" << jsonEscape(npuStatus) << "\""
      << ",\"npuVersion\":\"" << jsonEscape(npuVersion) << "\",\"npuDevice\":\"" << jsonEscape(npuDevice) << "\",\"npuDevices\":\"" << jsonEscape(npuDevices)
      << "\",\"npuDiagnostics\":\"" << jsonEscape(npuDiagnostics) << "\",\"cpuCores\":" << cores
      << ",\"cpuThreads\":" << defaultThreads() << "}";
    return o.str();
}

std::string HybridEngine::infoJson() const {
    std::ostringstream o;
    int gpuLayers = usingGpu ? (mode == "gpu" ? cfg.nLayers : std::max(0, cfg.nLayers - npuLayersUsed)) : 0;
    int attentionLayers = usingGpu ? cfg.nLayers : 0;
    o << "{\"loaded\":" << (loaded ? "true" : "false")
      << ",\"modelName\":\"" << jsonEscape(cfg.name) << "\",\"arch\":\"" << jsonEscape(cfg.arch) << "\""
      << ",\"layers\":" << cfg.nLayers << ",\"embd\":" << cfg.nEmbd << ",\"ffn\":" << cfg.nFF
      << ",\"heads\":" << cfg.nHead << ",\"kvHeads\":" << cfg.nHeadKv << ",\"vocab\":" << cfg.nVocab
      << ",\"context\":" << ctxLen << ",\"mode\":\"" << jsonEscape(mode) << "\""
      << ",\"backend\":\"" << (usingGpu ? "gpu" : "cpu") << "\",\"gpuName\":\"" << jsonEscape(gpuName) << "\""
      << ",\"npuStatus\":\"" << jsonEscape(npuStatus) << "\",\"npuVersion\":\"" << jsonEscape(npuVersion) << "\""
      << ",\"npuDevice\":\"" << jsonEscape(npuDevice) << "\",\"npuLayers\":" << npuLayersUsed
      << ",\"npuStartLayer\":" << npuStartLayer << ",\"gpuLayers\":" << gpuLayers
      << ",\"attentionLayers\":" << attentionLayers << ",\"cpuAssist\":" << (cpuAssist ? "true" : "false")
      << ",\"cpuThreads\":" << (pool ? pool->size() : cpuThreads)
      << ",\"addBos\":" << (tokenizer.addBosDefault ? "true" : "false")
      << ",\"loadMs\":" << loadMs
      << ",\"fallbackReason\":\"" << jsonEscape(fallbackReason) << "\",\"error\":\"" << jsonEscape(loadError) << "\"}";
    return o.str();
}

std::string HybridEngine::load(const std::string& modelPath, const std::string& optionsJson, EngineEmit emit) {
    auto t0 = std::chrono::steady_clock::now();
    loaded = false; stopFlag.store(false);
    cachedTokens.clear();
    loadError.clear(); fallbackReason.clear(); gpuName.clear(); npuStatus = "未启用"; npuVersion.clear(); npuDevice.clear();
    npuLayersUsed = 0; npuStartLayer = 1 << 30; cpuAssist = false; usingGpu = false;
    cpu.reset(); pool.reset(); npuDown.clear(); cpuHeadWeight = QTensor();
#ifdef __ANDROID__
    gpu.reset(); npu.reset();
    simLayers.clear(); simNpu = false;
#endif
    mode = findJsonString(optionsJson, "mode", "fusion");
    if (mode == "hybrid") mode = "fusion";
    if (mode != "fusion" && mode != "gpu" && mode != "cpu") mode = "fusion";
    requestedNpuLayers = (int)findJsonInt(optionsJson, "npuLayers", -1);
    int npuPercent = (int)findJsonInt(optionsJson, "npuPercent", 0);
    bool simNpuRequested = findJsonInt(optionsJson, "simNpu", 0) != 0;
    cpuThreads = (int)findJsonInt(optionsJson, "threads", 0);
    if (cpuThreads <= 0) cpuThreads = defaultThreads();
    if (cpuThreads > 8) cpuThreads = 8;
    ctxLen = (int)findJsonInt(optionsJson, "context", 2048);
    if (ctxLen < 256) ctxLen = 256;
    if (ctxLen > 4096) ctxLen = 4096;
    auto progress = [&](const std::string& msg, int pct) { if (emit) emit("progress", msg + "|" + std::to_string(pct)); };
    auto fail = [&](const std::string& msg) {
        loadError = msg;
        if (emit) emit("error", msg);
        return infoJson();
    };
    progress("读取 GGUF 模型文件…", 3);
    std::string err;
    if (!gguf.load(modelPath, &err)) return fail(err);
    if (!tokenizer.init(gguf, &err)) return fail(err);
    cfg = loadModelConfig(gguf, tokenizer.vocabSize);
    if (!cfg.ok) return fail(cfg.error);
    if (cfg.hasFFNBias) return fail("暂不支持带 FFN bias 的模型");
    if (cfg.arch == "llama" && cfg.nEmbd % 2 != 0) return fail("不支持的嵌入维度");
    if ((cfg.nEmbd % 32) != 0 || (cfg.nFF % 32) != 0 || ((cfg.nHead * cfg.headDim) % 32) != 0 ||
        ((cfg.nHeadKv * cfg.headDim) % 32) != 0 || (cfg.nVocab % 32) != 0) {
        return fail("模型维度需为 32 的倍数（当前量化内核限制）");
    }
    if (requestedNpuLayers < 0) {
        requestedNpuLayers = 0;
        if (mode == "fusion" && npuPercent > 0) {
            requestedNpuLayers = (cfg.nLayers * npuPercent + 50) / 100;
            if (requestedNpuLayers < 1) requestedNpuLayers = 1;
            if (requestedNpuLayers > cfg.nLayers) requestedNpuLayers = cfg.nLayers;
        }
    }
    if (mode != "fusion") requestedNpuLayers = 0;
    progress("模型: " + cfg.name + " · " + std::to_string(cfg.nLayers) + " 层 · CPU " + std::to_string(cpuThreads) + " 线程", 6);
    pool = std::make_unique<ThreadPool>(cpuThreads);

#ifdef __ANDROID__
    bool wantGpu = mode != "cpu";
    bool fusionMode = mode == "fusion";
    bool gpuReady = false;
    std::string lastNpuStatus;
    if (mode == "gpu") npuStatus = "仅 GPU 模式未启用 NPU";
    else if (mode == "cpu") npuStatus = "仅 CPU 模式未启用 NPU";
    if (wantGpu && fusionMode && requestedNpuLayers > 0) {
        if (simNpuRequested) {
            int start = cfg.nLayers - requestedNpuLayers;
            std::vector<SimNpuLayer> built;
            std::vector<QTensor> downs;
            bool ok = true;
            for (int l = start; l < cfg.nLayers; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                SimNpuLayer sl;
                QTensor down;
                if (!loadQuantTensor(gguf, p + "ffn_gate.weight", sl.wg, &err) ||
                    !loadQuantTensor(gguf, p + "ffn_up.weight", sl.wu, &err) ||
                    !loadQuantTensor(gguf, p + "ffn_down.weight", down, &err) ||
                    sl.wg.rows != (uint32_t)cfg.nFF || sl.wg.cols != (uint32_t)cfg.nEmbd ||
                    sl.wu.rows != (uint32_t)cfg.nFF || sl.wu.cols != (uint32_t)cfg.nEmbd ||
                    down.rows != (uint32_t)cfg.nEmbd || down.cols != (uint32_t)cfg.nFF) { ok = false; break; }
                built.push_back(std::move(sl));
                downs.push_back(std::move(down));
            }
            if (ok) {
                simNpu = true; simLayers = std::move(built); npuDown = std::move(downs);
                npuLayersUsed = (int)simLayers.size(); npuStartLayer = start;
                npuStatus = "模拟 NPU（仅用于测试）"; npuDevice = "cpu-sim";
            } else {
                fallbackReason = "模拟 NPU 权重加载失败";
            }
        } else if ((npu = createBestNpuBackend(&lastNpuStatus, nullptr)) && npu->probe()) {
            int maxN = std::min(requestedNpuLayers, cfg.nLayers);
            std::vector<int> built;
            std::vector<QTensor> downs;
            for (int k = 0; k < maxN; ++k) {
                int l = cfg.nLayers - 1 - k;
                progress("编译 NPU 第 " + std::to_string(l + 1) + " 层前馈网络…", 8 + k * 2);
                std::string p = "blk." + std::to_string(l) + ".";
                const TensorInfo* tg = gguf.tensor(p + "ffn_gate.weight");
                const TensorInfo* tu = gguf.tensor(p + "ffn_up.weight");
                QTensor down;
                if (!tg || !tu) { err = "缺少 NPU 层权重"; break; }
                std::vector<uint16_t> wg, wu;
                if (!tensorToHalf(*tg, gguf.tensorData(*tg), wg, &err) || !tensorToHalf(*tu, gguf.tensorData(*tu), wu, &err)) break;
                if (wg.size() != (size_t)cfg.nFF * cfg.nEmbd || wu.size() != (size_t)cfg.nFF * cfg.nEmbd) { err = "NPU 层权重形状不符"; break; }
                if (!npu->buildLayer(l, cfg.nEmbd, cfg.nFF, wg.data(), wu.data(), &err)) break;
                if (!loadQuantTensor(gguf, p + "ffn_down.weight", down, &err) ||
                    down.rows != (uint32_t)cfg.nEmbd || down.cols != (uint32_t)cfg.nFF) {
                    if (err.empty()) err = "CPU 下投影权重形状不符";
                    break;
                }
                built.push_back(l);
                downs.push_back(std::move(down));
            }
            npuLayersUsed = (int)built.size();
            if (npuLayersUsed > 0) {
                npuStartLayer = cfg.nLayers - npuLayersUsed;
                npuDown = std::move(downs);
                std::reverse(npuDown.begin(), npuDown.end()); // ascending layer order
            }
            npuStatus = npu->statusText(); npuVersion = npu->versionText(); npuDevice = npu->deviceText();
            if (npuLayersUsed < requestedNpuLayers) {
                fallbackReason = "已有 " + std::to_string(npuLayersUsed) + "/" + std::to_string(requestedNpuLayers) + " 层编译成功" +
                                 (err.empty() ? "" : "：" + err) + "；其余层回退 GPU/CPU";
            }
            if (npuLayersUsed == 0) npu.reset();
        } else {
            if (npu) { npuStatus = npu->statusText(); npu.reset(); }
            else npuStatus = lastNpuStatus.empty() ? "未发现可用的 NPU 后端（MediaTek NeuroPilot / NNAPI 加速器）" : lastNpuStatus;
            fallbackReason = "NPU 不可用，已切换为 CPU+GPU 联合：" + npuStatus;
        }
    } else if (fusionMode && requestedNpuLayers == 0) {
        npuStatus = "未请求 NPU 层";
    }
    if (wantGpu) {
        progress("初始化 Vulkan GPU（量化权重）…", 12);
        auto vk = std::make_unique<VulkanBackend>();
        std::string gerr;
        int gpuFirstNpu = npuLayersUsed > 0 ? npuStartLayer : cfg.nLayers;
        bool ok = vk->load(gguf, cfg, ctxLen, gpuFirstNpu, fusionMode,
                           [&](int p) { progress("上传量化权重到 GPU " + std::to_string(p) + "%", 18 + p * 74 / 100); }, &gerr);
        if (ok) {
            gpu = std::move(vk); gpuName = gpu->gpuName(); usingGpu = true; gpuReady = true;
        } else {
            fallbackReason = (fallbackReason.empty() ? "" : fallbackReason + "；") + "GPU 初始化失败，已回退 CPU：" + gerr;
            npu.reset(); npuLayersUsed = 0; npuStartLayer = 1 << 30; npuDown.clear(); simLayers.clear(); simNpu = false;
            mode = "cpu";
        }
    }
    if (gpuReady && fusionMode) {
        cpuAssist = true;
        std::string headName = cfg.tiedOutput ? "token_embd.weight" : "output.weight";
        progress("加载 CPU 输出头（Q4_0/Q8_0 量化）…", 94);
        if (!loadQuantTensor(gguf, headName, cpuHeadWeight, &err) ||
            cpuHeadWeight.rows != (uint32_t)cfg.nVocab || cpuHeadWeight.cols != (uint32_t)cfg.nEmbd) {
            return fail("CPU 输出头加载失败：" + (err.empty() ? "词表维度不符" : err));
        }
        progress("CPU 协同已就绪", 96);
    }
    if (!gpuReady) {
        progress("加载 CPU 量化后端…", 20);
        cpu = std::make_unique<CpuBackend>();
        if (!cpu->load(gguf, cfg, ctxLen, [&](int p) { progress("转换/加载 CPU 权重 " + std::to_string(p) + "%", 20 + p * 72 / 100); }, &err, cpuThreads)) {
            cpu.reset(); return fail(err);
        }
        usingGpu = false; cpuAssist = true; mode = "cpu";
    }
#else
    progress("加载 CPU 量化后端…", 20);
    cpu = std::make_unique<CpuBackend>();
    if (!cpu->load(gguf, cfg, ctxLen, [&](int p) { progress("加载 CPU 权重 " + std::to_string(p) + "%", 20 + p * 72 / 100); }, &err, cpuThreads)) {
        cpu.reset(); return fail(err);
    }
    usingGpu = false; cpuAssist = true; mode = "cpu";
    npuStatus = "host CPU 测试构建";
#endif
    gguf.releaseData();
    loaded = true;
    loadMs = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    progress("模型已就绪", 100);
    return infoJson();
}

bool HybridEngine::forwardToken(int token, int pos, bool needLogits, std::vector<float>& logits, std::string* error) {
    if (usingGpu) {
#ifdef __ANDROID__
        auto fused = [&](int layer, const float* hidden, const float* residual, float* outX) -> bool {
            int idx = layer - npuStartLayer;
            if (idx < 0 || idx >= (int)npuDown.size()) { if (error) *error = "NPU/CPU 融合层索引无效"; return false; }
            const int E = cfg.nEmbd, I = cfg.nFF;
            std::vector<float> act((size_t)I);
            if (simNpu) {
                if (idx >= (int)simLayers.size()) { if (error) *error = "模拟 NPU 层索引无效"; return false; }
                const auto& sl = simLayers[(size_t)idx];
                std::vector<float> g((size_t)I), u((size_t)I);
                matvecQuant(sl.wg, hidden, g.data(), pool.get());
                matvecQuant(sl.wu, hidden, u.data(), pool.get());
                siluMulCpu(g.data(), u.data(), act.data(), I);
            } else {
                if (!npu) { if (error) *error = "NPU 未初始化"; return false; }
                if (!npu->runLayer(layer, hidden, act.data(), error)) return false;
            }
            std::vector<float> proj((size_t)E);
            matvecQuant(npuDown[(size_t)idx], act.data(), proj.data(), pool.get());
            for (int i = 0; i < E; ++i) outX[i] = residual[i] + proj[(size_t)i];
            return true;
        };
        std::vector<float> normed;
        if (!gpu->forward(token, pos, needLogits, cpuAssist, fused, logits, normed, error)) return false;
        if (needLogits && cpuAssist) {
            if (normed.size() != (size_t)cfg.nEmbd) { if (error) *error = "CPU 输出头输入维度异常"; return false; }
            logits.assign((size_t)cfg.nVocab, 0.0f);
            matvecQuant(cpuHeadWeight, normed.data(), logits.data(), pool.get(), nullptr);
        }
        return true;
#else
        if (error) *error = "GPU 不可用";
        return false;
#endif
    }
    if (!cpu) { if (error) *error = "CPU 后端未加载"; return false; }
    return cpu->forward(token, pos, needLogits, logits, error);
}

std::string HybridEngine::generate(const std::string& prompt, const std::string& paramsJson, EngineEmit emit) {
    auto tStart = std::chrono::steady_clock::now();
    if (!loaded) {
        std::string r = "{\"ok\":false,\"error\":\"模型尚未加载\"}";
        if (emit) emit("error", "模型尚未加载");
        return r;
    }
    stopFlag.store(false);
    int maxTokens = (int)findJsonInt(paramsJson, "maxTokens", 256);
    if (maxTokens < 1) maxTokens = 1;
    if (maxTokens > 2048) maxTokens = 2048;
    double temperature = findJsonDouble(paramsJson, "temperature", 0.7);
    double topP = findJsonDouble(paramsJson, "topP", 0.8);
    int topK = (int)findJsonInt(paramsJson, "topK", 20);
    double repeatPenalty = findJsonDouble(paramsJson, "repetitionPenalty", 1.1);
    long long seed = findJsonInt(paramsJson, "seed", -1);
    bool prefixCache = findJsonInt(paramsJson, "prefixCache", 1) != 0;
    bool resetCache = findJsonInt(paramsJson, "resetCache", 0) != 0;
    std::string err;
#ifdef __ANDROID__
    if (usingGpu && gpu) gpu->reset();
#endif
    if (!usingGpu && cpu) cpu->reset();
    if (resetCache) cachedTokens.clear();
    std::vector<int32_t> inputIds = tokenizer.encode(prompt, tokenizer.addBosDefault);
    if (inputIds.empty()) {
        if (emit) emit("error", "提示词编码为空");
        return "{\"ok\":false,\"error\":\"提示词编码为空\"}";
    }
    if ((int)inputIds.size() >= ctxLen - 4) {
        std::string msg = "上下文不足：提示词已有 " + std::to_string(inputIds.size()) + " tokens，请清空对话或缩短输入";
        if (emit) emit("error", msg);
        return "{\"ok\":false,\"error\":\"" + jsonEscape(msg) + "\"}";
    }
    // Longest common prefix between the new prompt and the KV cache contents.
    // Always re-forward at least the last prompt token so logits are produced for sampling.
    size_t cacheReused = 0;
    if (prefixCache) {
        size_t maxReuse = inputIds.size() - 1;
        if (cachedTokens.size() < maxReuse) maxReuse = cachedTokens.size();
        while (cacheReused < maxReuse && cachedTokens[cacheReused] == inputIds[cacheReused]) ++cacheReused;
    }
    std::vector<float> logits;
    auto tPrompt0 = std::chrono::steady_clock::now();
    size_t promptComputed = 0;
    int pos = (int)cacheReused;
    cachedTokens.resize(cacheReused);
    bool promptStopped = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (attempt > 0) {
            // Reuse attempt failed: drop the possibly dirty cache and recompute the whole prompt
            // from position 0. Each forward writes KV[pos] before attention reads [0..pos], so an
            // ascending re-forward overwrites stale entries before they can be attended to even
            // though the backend reset() is a no-op.
            cachedTokens.clear();
            logits.clear();
            cacheReused = 0;
            promptComputed = 0;
            promptStopped = false;
            pos = 0;
            err.clear();
        }
        bool failed = false;
        while ((size_t)pos < inputIds.size()) {
            if (stopFlag.load()) { promptStopped = true; break; }
            bool need = ((size_t)pos + 1 == inputIds.size());
            if (!forwardToken(inputIds[(size_t)pos], pos, need, logits, &err)) { failed = true; break; }
            cachedTokens.push_back(inputIds[(size_t)pos]);
            pos++;
            promptComputed++;
        }
        if (!failed) break;
        if (attempt == 0 && cacheReused > 0) continue; // fall back to full recompute from pos 0
        cachedTokens.clear();
        if (emit) emit("error", err);
        return "{\"ok\":false,\"error\":\"" + jsonEscape(err) + "\",\"cacheReused\":" + std::to_string(cacheReused) +
               ",\"promptComputed\":" + std::to_string(promptComputed) + "}";
    }
    if (promptStopped) {
        // Prompt was interrupted before completion: keep the cache conservative.
        cachedTokens.clear();
    }
    auto tPrompt1 = std::chrono::steady_clock::now();
    double promptMs = std::chrono::duration<double, std::milli>(tPrompt1 - tPrompt0).count();
    std::mt19937_64 rng;
    if (seed < 0) { std::random_device rd; rng.seed(((uint64_t)rd() << 32) ^ rd() ^ (uint64_t)nowMs()); }
    else rng.seed((uint64_t)seed);
    std::vector<int32_t> history = inputIds;
    std::vector<int32_t> generated;
    std::string pendingBytes;
    bool firstToken = true;
    double ttftMs = 0;
    int stopReason = 0; // 0=eos, 1=length, 2=user stop, 3=ctx
    if (promptStopped) stopReason = 2;
    while (!promptStopped && (int)generated.size() < maxTokens) {
        if (stopFlag.load()) { stopReason = 2; break; }
        if (pos >= ctxLen) { stopReason = 3; break; }
        if (logits.size() != (size_t)cfg.nVocab) { err = "logits 维度异常"; break; }
        if (repeatPenalty > 1.0) {
            int start = (int)history.size() > 256 ? (int)history.size() - 256 : 0;
            for (int i = start; i < (int)history.size(); ++i) {
                int id = history[i];
                if (id >= 0 && id < (int)logits.size()) logits[id] = logits[id] > 0 ? (float)(logits[id] / repeatPenalty) : (float)(logits[id] * repeatPenalty);
            }
        }
        int best = 0;
        if (temperature <= 0.01) {
            best = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        } else {
            int k = std::max(1, std::min(topK, (int)logits.size()));
            std::vector<int> idx(logits.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
            float mx = logits[idx[0]];
            std::vector<double> probs(k);
            double sum = 0;
            for (int i = 0; i < k; ++i) { probs[i] = std::exp((logits[idx[i]] - mx) / temperature); sum += probs[i]; }
            double cum = 0, r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            best = idx[0];
            for (int i = 0; i < k; ++i) {
                cum += probs[i] / sum;
                if (r <= cum || i == k - 1) { best = idx[i]; break; }
                if (cum >= topP) { best = idx[i]; break; }
            }
        }
        if (tokenizer.isEos(best)) { stopReason = 0; break; }
        if (tokenizer.isSpecial(best)) {
            if (pos >= ctxLen) break;
            if (!forwardToken(best, pos, true, logits, &err)) { cachedTokens.clear(); break; }
            cachedTokens.push_back(best);
            pos++; history.push_back(best); continue;
        }
        generated.push_back(best);
        history.push_back(best);
        if (firstToken) {
            ttftMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
            firstToken = false;
        }
        auto bytes = tokenizer.tokenBytes(best);
        pendingBytes.append(bytes.begin(), bytes.end());
        std::string text = takeValidUtf8(pendingBytes);
        if (!text.empty() && emit) emit("token", text);
        if ((int)generated.size() >= maxTokens) { stopReason = 1; break; }
        if (pos >= ctxLen) { stopReason = 3; break; }
        if (!forwardToken(best, pos, true, logits, &err)) {
            cachedTokens.clear();
            if (emit) emit("error", err);
            return "{\"ok\":false,\"error\":\"" + jsonEscape(err) + "\",\"cacheReused\":" + std::to_string(cacheReused) +
                   ",\"promptComputed\":" + std::to_string(promptComputed) + "}";
        }
        cachedTokens.push_back(best);
        pos++;
    }
    double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    double decodeMs = std::max(1.0, totalMs - ttftMs);
    double tps = generated.empty() ? 0.0 : (generated.size() - 1) / (decodeMs / 1000.0);
    if (generated.size() == 1) tps = 1000.0 / std::max(1.0, totalMs - ttftMs + 1.0);
    int gpuLayers = usingGpu ? (mode == "gpu" ? cfg.nLayers : std::max(0, cfg.nLayers - npuLayersUsed)) : 0;
    std::ostringstream o;
    o << "{\"ok\":true,\"stopped\":" << (stopReason == 2 ? "true" : "false")
      << ",\"stopReason\":" << stopReason
      << ",\"promptTokens\":" << inputIds.size() << ",\"genTokens\":" << generated.size()
      << ",\"cacheReused\":" << cacheReused << ",\"promptComputed\":" << promptComputed
      << ",\"promptMs\":" << (long long)promptMs << ",\"ttftMs\":" << (long long)ttftMs
      << ",\"totalMs\":" << (long long)totalMs << ",\"tokPerSec\":" << (long long)std::llround(tps)
      << ",\"backend\":\"" << (usingGpu ? "gpu" : "cpu") << "\",\"mode\":\"" << jsonEscape(mode) << "\""
      << ",\"npuLayers\":" << npuLayersUsed << ",\"gpuLayers\":" << gpuLayers
      << ",\"cpuAssist\":" << (cpuAssist ? "true" : "false") << ",\"cpuThreads\":" << (pool ? pool->size() : cpuThreads) << "}";
    return o.str();
}
