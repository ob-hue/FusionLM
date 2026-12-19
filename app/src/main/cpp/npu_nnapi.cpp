#include "npu_nnapi.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace {

// ---------------------------------------------------------------------------
// Minimal NNAPI ABI mirror (stable NDK ABI, see <android/NeuralNetworks.h>).
//
// We deliberately do not include/call the NDK NNAPI declarations directly:
// device enumeration and createForDevices/compute are API 29+ while FusionLM
// builds for android28. Every entry point is resolved with dlopen/dlsym, so
// no -lneuralnetworks is needed and a missing runtime degrades gracefully.
// ---------------------------------------------------------------------------
struct NnModel;
struct NnDevice;
struct NnCompilation;
struct NnExecution;

struct NnOperandType {
    int32_t type;
    uint32_t dimensionCount;
    const uint32_t* dimensions;
    float scale;
    int32_t zeroPoint;
};

constexpr int32_t kNnTensorFloat16 = 8;       // ANEURALNETWORKS_TENSOR_FLOAT16
constexpr int32_t kNnTensorInt32 = 4;         // ANEURALNETWORKS_TENSOR_INT32
constexpr int32_t kNnFullyConnected = 9;      // ANEURALNETWORKS_FULLY_CONNECTED
constexpr int32_t kNnDeviceAccelerator = 4;   // ANEURALNETWORKS_DEVICE_ACCELERATOR
constexpr int64_t kNnFeatureLevel3 = 29;      // ANEURALNETWORKS_FEATURE_LEVEL_3

using FnGetDeviceCount = int (*)(uint32_t* numDevices);
using FnGetDevice = int (*)(uint32_t devIndex, NnDevice** device);
using FnDeviceGetName = int (*)(const NnDevice* device, const char** name);
using FnDeviceGetType = int (*)(const NnDevice* device, int32_t* type);
using FnDeviceGetVersion = int (*)(const NnDevice* device, const char** version);
using FnDeviceGetFeatureLevel = int (*)(const NnDevice* device, int64_t* featureLevel);

using FnModelCreate = int (*)(NnModel** model);
using FnModelAddOperand = int (*)(NnModel* model, const NnOperandType* type);
using FnModelSetOperandValue = int (*)(NnModel* model, int32_t index, const void* buffer, size_t length);
using FnModelAddOperation = int (*)(NnModel* model, int32_t type, uint32_t inputCount, const uint32_t* inputs,
                                    uint32_t outputCount, const uint32_t* outputs);
using FnModelIdentifyIO = int (*)(NnModel* model, uint32_t inputCount, const uint32_t* inputs,
                                  uint32_t outputCount, const uint32_t* outputs);
using FnModelFinish = int (*)(NnModel* model);
using FnGetSupportedOps = int (*)(const NnModel* model, const NnDevice* const* devices,
                                  uint32_t numDevices, bool* supportedOps);
using FnModelFree = void (*)(NnModel* model);

using FnCompCreateForDevices = int (*)(NnModel* model, const NnDevice* const* devices, uint32_t numDevices,
                                       NnCompilation** compilation);
using FnCompFinish = int (*)(NnCompilation* compilation);
using FnCompFree = void (*)(NnCompilation* compilation);

using FnExecCreate = int (*)(NnCompilation* compilation, NnExecution** execution);
using FnExecSetInput = int (*)(NnExecution* execution, int32_t index, const NnOperandType* type,
                               const void* buffer, size_t length);
using FnExecSetOutput = int (*)(NnExecution* execution, int32_t index, const NnOperandType* type,
                                void* buffer, size_t length);
using FnExecCompute = int (*)(NnExecution* execution);
using FnExecFree = void (*)(NnExecution* execution);

#if defined(__ANDROID__)
template <typename T>
void loadOptional(void* lib, const char* name, T& fn) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
}

template <typename T>
void loadRequired(void* lib, const char* name, T& fn, std::string& missing) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) {
        if (!missing.empty()) missing += ", ";
        missing += name;
    }
}
#endif

const char* deviceTypeName(int32_t type) {
    switch (type) {
        case 0: return "UNKNOWN";
        case 1: return "OTHER";
        case 2: return "CPU";
        case 3: return "GPU";
        case 4: return "ACCELERATOR";
        default: return "UNKNOWN";
    }
}

std::string featureLevelText(int64_t level) {
    if (level >= 1000000) return "FL" + std::to_string(level - 1000000);
    if (level >= 27 && level <= 31) return "FL" + std::to_string(level - 26);
    return "FL?";
}

const char* resultCodeName(int rc) {
    switch (rc) {
        case 0: return "NO_ERROR";
        case 1: return "OUT_OF_MEMORY";
        case 2: return "INCOMPLETE";
        case 3: return "UNEXPECTED_NULL";
        case 4: return "BAD_DATA";
        case 5: return "OP_FAILED";
        case 6: return "BAD_STATE";
        case 7: return "UNMAPPABLE";
        case 8: return "OUTPUT_INSUFFICIENT_SIZE";
        case 9: return "UNAVAILABLE_DEVICE";
        case 10: return "MISSED_DEADLINE_TRANSIENT";
        case 11: return "MISSED_DEADLINE_PERSISTENT";
        case 12: return "RESOURCE_EXHAUSTED_TRANSIENT";
        case 13: return "RESOURCE_EXHAUSTED_PERSISTENT";
        case 14: return "DEAD_OBJECT";
        default: return "UNKNOWN";
    }
}

std::string callFailure(const char* fn, int rc) {
    if (rc == 0) return std::string(fn) + " 返回空句柄";
    return std::string(fn) + " 失败 (rc=" + std::to_string(rc) + " " + resultCodeName(rc) + ")";
}

std::string joinNames(const std::vector<std::string>& names) {
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) out += ", ";
        out += names[i];
    }
    return out;
}

void setError(std::string* error, const std::string& message) {
    if (error) *error = message;
}

}  // namespace

// Private implementation: keeps the NNAPI ABI and function pointers out of the
// header. Layers live in an unordered_map (node-based), so Layer addresses and
// the weight/input/output buffers owned by each Layer stay stable.
struct NnaPiNpu::Impl {
    struct Layer {
        NnModel* model = nullptr;
        NnCompilation* comp = nullptr;
        int H = 0;
        int I = 0;
        // NNAPI setOperandValue stores the pointer for values larger than 128
        // bytes, so these weight/bias buffers must outlive the compiled model.
        std::vector<uint16_t> gateW;
        std::vector<uint16_t> upW;
        std::vector<uint16_t> bias;
        // Reusable I/O buffers for runLayer (one inference at a time).
        std::vector<uint16_t> input;
        std::vector<uint16_t> gateOut;
        std::vector<uint16_t> upOut;
        bool failureLogged = false;
    };

    void* lib = nullptr;
    NnDevice* target = nullptr;
    int64_t targetFeatureLevel = 0;
    bool probed = false;
    bool available = false;
    std::string status = "NNAPI 未探测";
    std::string version;
    std::string targetDevice;
    std::string allDevices;
    std::string diagnostics;
    std::unordered_map<int, Layer> layers;

    FnGetDeviceCount getDeviceCount = nullptr;
    FnGetDevice getDevice = nullptr;
    FnDeviceGetName deviceGetName = nullptr;
    FnDeviceGetType deviceGetType = nullptr;
    FnDeviceGetVersion deviceGetVersion = nullptr;
    FnDeviceGetFeatureLevel deviceGetFeatureLevel = nullptr;

    FnModelCreate modelCreate = nullptr;
    FnModelAddOperand modelAddOperand = nullptr;
    FnModelSetOperandValue modelSetOperandValue = nullptr;
    FnModelAddOperation modelAddOperation = nullptr;
    FnModelIdentifyIO modelIdentifyIO = nullptr;
    FnModelFinish modelFinish = nullptr;
    FnGetSupportedOps getSupportedOps = nullptr;
    FnModelFree modelFree = nullptr;

    FnCompCreateForDevices compCreateForDevices = nullptr;
    FnCompFinish compFinish = nullptr;
    FnCompFree compFree = nullptr;

    FnExecCreate execCreate = nullptr;
    FnExecSetInput execSetInput = nullptr;
    FnExecSetOutput execSetOutput = nullptr;
    FnExecCompute execCompute = nullptr;
    FnExecFree execFree = nullptr;

    void appendDiag(const std::string& line) {
        if (!diagnostics.empty() && diagnostics.back() != '\n') diagnostics.push_back('\n');
        diagnostics += line;
        diagnostics.push_back('\n');
    }

    void freeLayerResources(Layer& layer) {
        // Execution handles are created/freed per runLayer call; only the
        // compilation and model are long-lived. Free compilation first.
        if (layer.comp && compFree) {
            compFree(layer.comp);
            layer.comp = nullptr;
        }
        if (layer.model && modelFree) {
            modelFree(layer.model);
            layer.model = nullptr;
        }
    }

    void clearLayers() {
        for (auto& kv : layers) freeLayerResources(kv.second);
        layers.clear();
    }
};

NnaPiNpu::NnaPiNpu() : impl(std::make_unique<Impl>()) {}

NnaPiNpu::~NnaPiNpu() {
    if (!impl) return;
    impl->clearLayers();
#if defined(__ANDROID__)
    if (impl->lib) {
        dlclose(impl->lib);
        impl->lib = nullptr;
    }
#endif
}

void NnaPiNpu::clear() {
    if (impl) impl->clearLayers();
}

bool NnaPiNpu::hasLayer(int layer) const {
    return impl && impl->layers.find(layer) != impl->layers.end();
}

std::string NnaPiNpu::statusText() const { return impl->status; }
std::string NnaPiNpu::versionText() const { return impl->version; }
std::string NnaPiNpu::deviceText() const { return impl->targetDevice; }
std::string NnaPiNpu::devicesText() const { return impl->allDevices; }
std::string NnaPiNpu::diagnosticsText() const { return impl->diagnostics; }

bool NnaPiNpu::probe() {
    Impl& im = *impl;
    if (im.probed) return im.available;
    im.probed = true;
    im.available = false;

#if !defined(__ANDROID__)
    im.status = "Android NNAPI 仅在 Android 设备上可用";
    im.diagnostics = im.status + "\n";
    return false;
#else
    std::ostringstream diag;
    dlerror();
    void* h = dlopen("libneuralnetworks.so", RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        const char* e = dlerror();
        const std::string msg = e ? e : "dlopen 失败";
        im.status = "Android NNAPI 运行库无法加载: " + msg;
        im.diagnostics = "dlopen(libneuralnetworks.so) 失败: " + msg + "\n";
        return false;
    }
    diag << "libneuralnetworks.so -> 已加载\n";

    std::string missing;
    // API 29 device enumeration + device properties (required).
    loadRequired(h, "ANeuralNetworks_getDeviceCount", im.getDeviceCount, missing);
    loadRequired(h, "ANeuralNetworks_getDevice", im.getDevice, missing);
    loadRequired(h, "ANeuralNetworksDevice_getName", im.deviceGetName, missing);
    loadRequired(h, "ANeuralNetworksDevice_getType", im.deviceGetType, missing);
    loadOptional(h, "ANeuralNetworksDevice_getVersion", im.deviceGetVersion);
    loadOptional(h, "ANeuralNetworksDevice_getFeatureLevel", im.deviceGetFeatureLevel);

    // Model construction (API 27).
    loadRequired(h, "ANeuralNetworksModel_create", im.modelCreate, missing);
    loadRequired(h, "ANeuralNetworksModel_addOperand", im.modelAddOperand, missing);
    loadRequired(h, "ANeuralNetworksModel_setOperandValue", im.modelSetOperandValue, missing);
    loadRequired(h, "ANeuralNetworksModel_addOperation", im.modelAddOperation, missing);
    loadRequired(h, "ANeuralNetworksModel_identifyInputsAndOutputs", im.modelIdentifyIO, missing);
    loadRequired(h, "ANeuralNetworksModel_finish", im.modelFinish, missing);
    loadRequired(h, "ANeuralNetworksModel_free", im.modelFree, missing);
    loadOptional(h, "ANeuralNetworksModel_getSupportedOperationsForDevices", im.getSupportedOps);

    // Explicit-device compilation (API 29).
    loadRequired(h, "ANeuralNetworksCompilation_createForDevices", im.compCreateForDevices, missing);
    loadRequired(h, "ANeuralNetworksCompilation_finish", im.compFinish, missing);
    loadRequired(h, "ANeuralNetworksCompilation_free", im.compFree, missing);

    // Execution (create/setInput/setOutput/free API 27, compute API 29).
    loadRequired(h, "ANeuralNetworksExecution_create", im.execCreate, missing);
    loadRequired(h, "ANeuralNetworksExecution_setInput", im.execSetInput, missing);
    loadRequired(h, "ANeuralNetworksExecution_setOutput", im.execSetOutput, missing);
    loadRequired(h, "ANeuralNetworksExecution_compute", im.execCompute, missing);
    loadRequired(h, "ANeuralNetworksExecution_free", im.execFree, missing);

    if (!missing.empty()) {
        im.status = "libneuralnetworks.so 缺少必要符号: " + missing;
        diag << "缺少必要符号: " << missing << "\n";
        dlclose(h);
        im.diagnostics = diag.str();
        return false;
    }
    diag << "API 符号解析成功（设备枚举/构图/编译/执行）\n";

    uint32_t count = 0;
    int rc = im.getDeviceCount(&count);
    if (rc != 0) {
        im.status = "NNAPI 设备枚举失败: " + callFailure("ANeuralNetworks_getDeviceCount", rc);
        diag << im.status << "\n";
        dlclose(h);
        im.diagnostics = diag.str();
        return false;
    }
    diag << "设备枚举: " << count << " 个\n";

    std::vector<std::string> names;
    NnDevice* chosen = nullptr;
    std::string chosenName;
    std::string chosenVersion = "UNKNOWN";
    int64_t chosenFl = -1;
    uint32_t chosenIndex = 0;

    for (uint32_t i = 0; i < count; ++i) {
        NnDevice* dev = nullptr;
        const int rcDev = im.getDevice(i, &dev);
        if (rcDev != 0 || !dev) {
            diag << "  [" << i << "] getDevice 失败: " << callFailure("ANeuralNetworks_getDevice", rcDev) << "\n";
            continue;
        }
        const char* namePtr = nullptr;
        const int rcName = im.deviceGetName(dev, &namePtr);
        const std::string nm = (rcName == 0 && namePtr && namePtr[0]) ? std::string(namePtr) : std::string("?");
        int32_t type = -1;
        const int rcType = im.deviceGetType(dev, &type);

        std::string ver = "UNKNOWN";
        if (im.deviceGetVersion) {
            const char* vp = nullptr;
            if (im.deviceGetVersion(dev, &vp) == 0 && vp && vp[0]) ver = vp;
        }
        int64_t fl = -1;
        if (im.deviceGetFeatureLevel) {
            if (im.deviceGetFeatureLevel(dev, &fl) != 0) fl = -1;
        }

        names.push_back(nm);
        diag << "  [" << i << "] " << nm << "：类型="
             << (rcType == 0 ? deviceTypeName(type) : "?") << "(" << (rcType == 0 ? type : -1)
             << ")，版本=" << ver;
        if (fl > 0) diag << "，" << featureLevelText(fl);
        diag << "\n";

        // Only dedicated ML accelerator devices are eligible. Never select the
        // NNAPI CPU/GPU/reference drivers as an "NPU".
        if (!chosen && rcType == 0 && type == kNnDeviceAccelerator) {
            chosen = dev;
            chosenName = nm;
            chosenVersion = ver;
            chosenFl = fl;
            chosenIndex = i;
        }
    }

    im.allDevices = names.empty() ? "无" : joinNames(names);
    if (!chosen) {
        if (count == 0) {
            im.status = "未发现 NNAPI 设备";
        } else if (names.empty()) {
            im.status = "未发现 NNAPI 加速器（设备不可读）";
        } else {
            im.status = "未发现 NNAPI 加速器（仅发现: " + im.allDevices + "；需要 ACCELERATOR 类型设备）";
        }
        diag << im.status << "\n";
        dlclose(h);
        im.diagnostics = diag.str();
        return false;
    }

    im.lib = h;
    im.target = chosen;
    im.targetFeatureLevel = chosenFl;
    im.targetDevice = chosenName;
    std::string version = chosenVersion.empty() ? "UNKNOWN" : chosenVersion;
    if (chosenFl > 0) version += " / " + featureLevelText(chosenFl);
    im.version = version;
    im.available = true;
    im.status = "Android NNAPI 加速器就绪（" + chosenName + "）";
    diag << "选中加速器: [" << chosenIndex << "] " << chosenName << "（" << im.version << "）\n";
    im.diagnostics = diag.str();
    return true;
#endif
}

bool NnaPiNpu::buildLayer(int layer, int H, int I, const uint16_t* gateW, const uint16_t* upW, std::string* error) {
    Impl& im = *impl;
    if (!im.available) {
        setError(error, "NNAPI 未就绪: " + im.status);
        return false;
    }
    if (H <= 0 || I <= 0) {
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层维度无效");
        return false;
    }
    if (!gateW || !upW) {
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层权重为空");
        return false;
    }
    const size_t h = static_cast<size_t>(H);
    const size_t i = static_cast<size_t>(I);
    if (h > SIZE_MAX / i) {
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层维度溢出");
        return false;
    }
    const size_t weightCount = i * h;
    if (weightCount > SIZE_MAX / sizeof(uint16_t) || i > SIZE_MAX / sizeof(uint16_t)) {
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层缓冲区大小溢出");
        return false;
    }
    // FP16 tensors need NNAPI feature level 3 (Android 10). Device_getFeatureLevel
    // is optional; when it is available and reports an older level, fail with a
    // clear diagnostic so the engine can fall back before a cryptic compile error.
    if (im.targetFeatureLevel > 0 && im.targetFeatureLevel < kNnFeatureLevel3) {
        const std::string msg = "NNAPI 第 " + std::to_string(layer) + " 层：设备特性级别 " +
                                featureLevelText(im.targetFeatureLevel) + " 低于 FP16 FULLY_CONNECTED 所需的 FL3";
        im.appendDiag("[buildLayer " + std::to_string(layer) + "] " + msg);
        setError(error, msg);
        return false;
    }

    // Build directly in its map slot so the weight buffers handed to
    // setOperandValue keep stable addresses for the lifetime of the model.
    Impl::Layer& L = im.layers[layer];
    im.freeLayerResources(L);
    L = Impl::Layer{};
    L.H = H;
    L.I = I;
    try {
        L.gateW.assign(gateW, gateW + weightCount);
        L.upW.assign(upW, upW + weightCount);
        L.bias.assign(i, 0);
        L.input.assign(h, 0);
        L.gateOut.assign(i, 0);
        L.upOut.assign(i, 0);
    } catch (const std::exception&) {
        im.freeLayerResources(L);
        im.layers.erase(layer);
        const std::string msg = "NNAPI 第 " + std::to_string(layer) + " 层权重/缓冲区内存不足";
        im.appendDiag("[buildLayer " + std::to_string(layer) + "] " + msg);
        setError(error, msg);
        return false;
    }

    auto fail = [&](const std::string& what) -> bool {
        const std::string msg = "NNAPI 第 " + std::to_string(layer) + " 层 " + what;
        im.appendDiag("[buildLayer " + std::to_string(layer) + "] " + what);
        im.freeLayerResources(L);
        im.layers.erase(layer);
        setError(error, msg);
        return false;
    };

    // Operands mirror NeuronNpu's graph:
    //   0 input FP16 [1,H]      1 gateW FP16 [I,H]   2 gate bias FP16 [I]
    //   3 activation INT32     4 gateOut FP16 [1,I] 5 upW FP16 [I,H]
    //   6 up bias FP16 [I]      7 upOut FP16 [1,I]
    // FULLY_CONNECTED weights are [num_units, input_size] = [I,H].
    const uint32_t dIn[2] = {1u, static_cast<uint32_t>(H)};
    const uint32_t dOut[2] = {1u, static_cast<uint32_t>(I)};
    const uint32_t dW[2] = {static_cast<uint32_t>(I), static_cast<uint32_t>(H)};
    const uint32_t dB[1] = {static_cast<uint32_t>(I)};
    const NnOperandType tIn{kNnTensorFloat16, 2, dIn, 0.0f, 0};
    const NnOperandType tW{kNnTensorFloat16, 2, dW, 0.0f, 0};
    const NnOperandType tB{kNnTensorFloat16, 1, dB, 0.0f, 0};
    const NnOperandType tAct{kNnTensorInt32, 0, nullptr, 0.0f, 0};
    const NnOperandType tOut{kNnTensorFloat16, 2, dOut, 0.0f, 0};

    int rc = im.modelCreate(&L.model);
    if (rc != 0 || !L.model) return fail(callFailure("ANeuralNetworksModel_create", rc));

    rc = im.modelAddOperand(L.model, &tIn);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(input)", rc));
    rc = im.modelAddOperand(L.model, &tW);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(gateW)", rc));
    rc = im.modelAddOperand(L.model, &tB);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(gateBias)", rc));
    rc = im.modelAddOperand(L.model, &tAct);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(activation)", rc));
    rc = im.modelAddOperand(L.model, &tOut);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(gateOut)", rc));
    rc = im.modelAddOperand(L.model, &tW);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(upW)", rc));
    rc = im.modelAddOperand(L.model, &tB);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(upBias)", rc));
    rc = im.modelAddOperand(L.model, &tOut);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperand(upOut)", rc));

    const size_t weightBytes = weightCount * sizeof(uint16_t);
    const size_t biasBytes = i * sizeof(uint16_t);
    rc = im.modelSetOperandValue(L.model, 1, L.gateW.data(), weightBytes);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_setOperandValue(gateW)", rc));
    rc = im.modelSetOperandValue(L.model, 2, L.bias.data(), biasBytes);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_setOperandValue(gateBias)", rc));
    const int32_t actNone = 0;  // ANEURALNETWORKS_FUSED_NONE
    rc = im.modelSetOperandValue(L.model, 3, &actNone, sizeof(actNone));
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_setOperandValue(activation)", rc));
    rc = im.modelSetOperandValue(L.model, 5, L.upW.data(), weightBytes);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_setOperandValue(upW)", rc));
    rc = im.modelSetOperandValue(L.model, 6, L.bias.data(), biasBytes);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_setOperandValue(upBias)", rc));

    const uint32_t inGate[4] = {0, 1, 2, 3};
    const uint32_t outGate[1] = {4};
    rc = im.modelAddOperation(L.model, kNnFullyConnected, 4, inGate, 1, outGate);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperation(gate)", rc));
    const uint32_t inUp[4] = {0, 5, 6, 3};
    const uint32_t outUp[1] = {7};
    rc = im.modelAddOperation(L.model, kNnFullyConnected, 4, inUp, 1, outUp);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_addOperation(up)", rc));

    const uint32_t modelIn[1] = {0};
    const uint32_t modelOut[2] = {4, 7};
    rc = im.modelIdentifyIO(L.model, 1, modelIn, 2, modelOut);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_identifyInputsAndOutputs", rc));
    rc = im.modelFinish(L.model);
    if (rc != 0) return fail(callFailure("ANeuralNetworksModel_finish", rc));

    const NnDevice* devices[1] = {im.target};
    // Optional pre-flight: give a clear diagnostic when the selected accelerator
    // does not actually support both FP16 FULLY_CONNECTED operations.
    if (im.getSupportedOps) {
        bool supported[2] = {false, false};
        const int qrc = im.getSupportedOps(L.model, devices, 1, supported);
        if (qrc == 0) {
            im.appendDiag("[buildLayer " + std::to_string(layer) + "] 设备支持检查: gate=" +
                          (supported[0] ? "是" : "否") + ", up=" + (supported[1] ? "是" : "否"));
            if (!supported[0] || !supported[1]) {
                return fail("所选 NNAPI 加速器不支持该 FP16 FULLY_CONNECTED 图（gate=" +
                            std::string(supported[0] ? "支持" : "不支持") + ", up=" +
                            std::string(supported[1] ? "支持" : "不支持") + "）");
            }
        } else {
            im.appendDiag("[buildLayer " + std::to_string(layer) + "] getSupportedOperationsForDevices 调用失败: " +
                          callFailure("ANeuralNetworksModel_getSupportedOperationsForDevices", qrc) +
                          "，继续尝试编译");
        }
    }

    rc = im.compCreateForDevices(L.model, devices, 1, &L.comp);
    if (rc != 0 || !L.comp) return fail(callFailure("ANeuralNetworksCompilation_createForDevices", rc));
    rc = im.compFinish(L.comp);
    if (rc != 0) return fail(callFailure("ANeuralNetworksCompilation_finish", rc));

    // Validate that the finished compilation can create an execution, so
    // execution-creation failures are caught here (engine falls back on a
    // buildLayer failure) rather than in the first token's runLayer.
    // The execution is then freed: NNAPI executions are single-use before FL5,
    // and a reusable execution (FL5+) must not be modified between computations,
    // so runLayer creates a fresh execution for every new input buffer.
    NnExecution* probeExec = nullptr;
    rc = im.execCreate(L.comp, &probeExec);
    if (rc != 0 || !probeExec) {
        if (probeExec) im.execFree(probeExec);
        return fail(callFailure("ANeuralNetworksExecution_create", rc));
    }
    im.execFree(probeExec);

    {
        std::ostringstream line;
        line << "[buildLayer " << layer << "] H=" << H << " I=" << I
             << "，FP16 双输出图编译成功（持有两份 FP16 权重共 "
             << (2 * (weightBytes / (1024 * 1024))) << " MB）";
        im.appendDiag(line.str());
    }
    if (error) error->clear();
    return true;
}

bool NnaPiNpu::runLayer(int layer, const float* hiddenIn, float* actOut, std::string* error) {
    Impl& im = *impl;
    if (!im.available) {
        setError(error, "NNAPI 未就绪: " + im.status);
        return false;
    }
    if (!hiddenIn || !actOut) {
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层输入/输出为空");
        return false;
    }
    auto it = im.layers.find(layer);
    if (it == im.layers.end()) {
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层未编译");
        return false;
    }
    Impl::Layer& L = it->second;
    const size_t h = static_cast<size_t>(L.H);
    const size_t i = static_cast<size_t>(L.I);

    for (size_t k = 0; k < h; ++k) L.input[k] = floatToHalf(hiddenIn[k]);

    auto logRunFailure = [&](const std::string& what) {
        // Log only the first runtime failure per layer to keep diagnostics bounded.
        if (!L.failureLogged) {
            L.failureLogged = true;
            im.appendDiag("[runLayer " + std::to_string(layer) + "] " + what);
        }
    };

    // Fresh execution per call: executions are single-use before NNAPI FL5 and
    // reusable executions cannot be modified between computations (setInput on
    // a completed reusable execution is invalid), so each token needs its own.
    NnExecution* exec = nullptr;
    int rc = im.execCreate(L.comp, &exec);
    if (rc != 0 || !exec) {
        if (exec) im.execFree(exec);
        const std::string what = callFailure("ANeuralNetworksExecution_create", rc);
        logRunFailure(what);
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层执行失败: " + what);
        return false;
    }

    const char* failedFn = nullptr;
    rc = im.execSetInput(exec, 0, nullptr, L.input.data(), L.input.size() * sizeof(uint16_t));
    if (rc != 0) failedFn = "ANeuralNetworksExecution_setInput";
    if (!failedFn) {
        rc = im.execSetOutput(exec, 0, nullptr, L.gateOut.data(), L.gateOut.size() * sizeof(uint16_t));
        if (rc != 0) failedFn = "ANeuralNetworksExecution_setOutput(gate)";
    }
    if (!failedFn) {
        rc = im.execSetOutput(exec, 1, nullptr, L.upOut.data(), L.upOut.size() * sizeof(uint16_t));
        if (rc != 0) failedFn = "ANeuralNetworksExecution_setOutput(up)";
    }
    if (!failedFn) {
        rc = im.execCompute(exec);
        if (rc != 0) failedFn = "ANeuralNetworksExecution_compute";
    }
    im.execFree(exec);

    if (failedFn) {
        const std::string what = callFailure(failedFn, rc);
        logRunFailure(what);
        setError(error, "NNAPI 第 " + std::to_string(layer) + " 层执行失败: " + what);
        return false;
    }

    // Same FP32 SwiGLU post-processing as NeuronNpu (gate/up outputs are FP16).
    for (size_t k = 0; k < i; ++k) {
        const float g = halfToFloat(L.gateOut[k]);
        const float u = halfToFloat(L.upOut[k]);
        actOut[k] = (g / (1.0f + std::exp(-g))) * u;
    }
    if (error) error->clear();
    return true;
}
