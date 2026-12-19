#include "npu_neuron.h"
#include "model.h"
#include <dlfcn.h>
#include <cmath>
#include <cstring>
#include <sstream>

namespace {
struct NeuronOperandType {
    int32_t type;
    uint32_t dimCount;
    const uint32_t* dims;
    float scale;
    int32_t zeroPoint;
};
struct NeuronVersion { uint8_t major, minor, patch; };
constexpr int32_t N_FLOAT16 = 8;
constexpr int32_t N_INT32 = 1;
constexpr int32_t N_FULLY_CONNECTED = 9;
constexpr int32_t N_NO_ERROR = 0;
constexpr int32_t N_FLOAT32 = 0;

template <typename T> static T loadSym(void* h, const char* name) {
    return (T)dlsym(h, name);
}
}

NeuronNpu::~NeuronNpu() { clear(); }

void NeuronNpu::clear() {
    if (fnExecDelete) for (auto& kv : layers) if (kv.second.exec) ((int(*)(void*))fnExecDelete)(kv.second.exec);
    if (fnCompDelete) for (auto& kv : layers) if (kv.second.comp) ((int(*)(void*))fnCompDelete)(kv.second.comp);
    if (fnModelDelete) for (auto& kv : layers) if (kv.second.model) ((int(*)(void*))fnModelDelete)(kv.second.model);
    layers.clear();
}

bool NeuronNpu::probe() {
    if (lib) return available;
    const char* candidates[] = {
        "libneuronusdk_adapter.mtk.so",
        "libneuronusdk_adapter.10.mtk.so",
        "libneuronusdk_adapter.9.mtk.so",
        "libneuronusdk_adapter.mtk.so.5",
        "libneuronusdk_adapter.7.mtk.so",
        "libneuronusdk_adapter.6.mtk.so",
        "libneuronusdk_adapter.5.mtk.so",
        "libneuronusdk_adapter.so",
        "libneuronservice_adapter.mtk.so",
        "libneuron_runtime_mtk.so",
        "libneuron_adapter_mgvi.so",
        "libneuron_adapter.so",
        "libneuron_runtime.so",
        "libneuron_runtime.8.so",
        "libneuron_runtime.9.so",
        "libneuron_runtime.10.so",
        "libneuron_runtime.7.so",
    };
    std::ostringstream diag;
    std::string firstErr, lastIssue;
    for (const char* name : candidates) {
        dlerror();
        void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        if (!h) {
            const char* e = dlerror();
            std::string msg = e ? e : "dlopen 失败";
            diag << name << " -> " << msg << "\n";
            if (firstErr.empty()) firstErr = std::string(name) + ": " + msg;
            continue;
        }
        void* getCount = dlsym(h, "Neuron_getDeviceCount");
        void* getDev = dlsym(h, "Neuron_getDevice");
        void* getName = dlsym(h, "NeuronDevice_getName");
        void* create = dlsym(h, "NeuronModel_create");
        if (!getCount || !getDev || !getName || !create) {
            diag << name << " -> 已打开，但缺少 Neuron 设备/构图符号\n";
            lastIssue = "Neuron 库已打开，但缺少设备枚举/构图符号";
            dlclose(h);
            continue;
        }
        auto l_getCount = reinterpret_cast<int(*)(uint32_t*)>(getCount);
        uint32_t count = 0;
        int rcCount = l_getCount(&count);
        if (rcCount != 0 || count == 0) {
            diag << name << " -> 已打开，Neuron_getDeviceCount rc=" << rcCount << " count=" << count << "\n";
            lastIssue = "Neuron 库已打开，但设备枚举失败 (rc=" + std::to_string(rcCount) + ")";
            dlclose(h);
            continue;
        }
        auto l_getDev = reinterpret_cast<int(*)(uint32_t, void**)>(getDev);
        auto l_getName = reinterpret_cast<int(*)(const void*, const char**)>(getName);
        void* mdla = nullptr; std::string mdlaName; std::ostringstream all;
        for (uint32_t i = 0; i < count; ++i) {
            void* d = nullptr; const char* nm = "?";
            if (l_getDev(i, &d) == 0 && l_getName(d, &nm) == 0) {
                if (i) all << ", ";
                all << nm;
                if (!mdla && strstr(nm, "mdla")) { mdla = d; mdlaName = nm; }
            }
        }
        if (!mdla) {
            diag << name << " -> 已打开，未发现 mtk-mdla（设备: " << all.str() << "）\n";
            lastIssue = "Neuron 已加载，但未发现 MDLA 设备（可用: " + all.str() + "）";
            dlclose(h);
            continue;
        }
        lib = h; target = mdla; targetDevice = mdlaName; allDevices = all.str();
        fnGetDeviceCount = getCount; fnGetDevice = getDev; fnDeviceGetName = getName; fnModelCreate = create;
        auto getVersion = loadSym<int(*)(NeuronVersion*)>(lib, "Neuron_getVersion");
        version.clear();
        if (getVersion) {
            NeuronVersion v{0,0,0};
            if (getVersion(&v) == 0) version = std::to_string(v.major) + "." + std::to_string(v.minor) + "." + std::to_string(v.patch);
        }
        diag << name << " -> OK，版本 " << (version.empty() ? "?" : version) << "，设备: " << allDevices << "\n";
        diagnostics = diag.str();
        break;
    }
    if (!lib) {
        available = false;
        diagnostics = diag.str();
        if (!lastIssue.empty()) status = lastIssue + "（详见「关于 → 硬件诊断」）";
        else if (!firstErr.empty()) status = "Neuron 适配库无法加载（已声明 uses-native-library）: " + firstErr + "（详见「关于 → 硬件诊断」）";
        else status = "未找到 MediaTek Neuron 运行库";
        return false;
    }
    fnModelAddOperand = dlsym(lib, "NeuronModel_addOperand");
    fnModelSetOperandValue = dlsym(lib, "NeuronModel_setOperandValue");
    fnModelAddOperation = dlsym(lib, "NeuronModel_addOperation");
    fnModelIdentifyIO = dlsym(lib, "NeuronModel_identifyInputsAndOutputs");
    fnModelFinish = dlsym(lib, "NeuronModel_finish");
    fnCompCreate = dlsym(lib, "NeuronCompilation_createForDevices");
    fnCompFinish = dlsym(lib, "NeuronCompilation_finish");
    fnExecCreate = dlsym(lib, "NeuronExecution_create");
    fnExecSetInput = dlsym(lib, "NeuronExecution_setInput");
    fnExecSetOutput = dlsym(lib, "NeuronExecution_setOutput");
    fnExecCompute = dlsym(lib, "NeuronExecution_compute");
    fnModelDelete = dlsym(lib, "NeuronModel_delete");
    fnCompDelete = dlsym(lib, "NeuronCompilation_delete");
    fnExecDelete = dlsym(lib, "NeuronExecution_delete");
    if (!fnModelAddOperand || !fnModelSetOperandValue || !fnModelAddOperation || !fnModelIdentifyIO || !fnModelFinish ||
        !fnCompCreate || !fnCompFinish || !fnExecCreate || !fnExecSetInput || !fnExecSetOutput || !fnExecCompute) {
        status = "Neuron 适配库缺少构图/执行符号（详见「关于 → 硬件诊断」）"; available = false; return false;
    }
    available = true;
    status = "MediaTek NeuroPilot 就绪";
    return true;
}

bool NeuronNpu::buildLayer(int layer, int H, int I, const uint16_t* gateW, const uint16_t* upW, std::string* error) {
    if (!available) { if (error) *error = "NPU 未就绪"; return false; }
    if (H <= 0 || I <= 0) { if (error) *error = "NPU 维度无效"; return false; }
    hidden = H; inter = I;
    auto l_addOperand = (int(*)(void*, const NeuronOperandType*))fnModelAddOperand;
    auto l_setVal = (int(*)(void*, int32_t, const void*, size_t))fnModelSetOperandValue;
    auto l_addOp = (int(*)(void*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*))fnModelAddOperation;
    auto l_identify = (int(*)(void*, uint32_t, const uint32_t*, uint32_t, const uint32_t*))fnModelIdentifyIO;
    auto l_finish = (int(*)(void*))fnModelFinish;
    auto l_compCreate = (int(*)(void*, const void* const*, uint32_t, void**))fnCompCreate;
    auto l_compFinish = (int(*)(void*))fnCompFinish;
    auto l_createModel = (int(*)(void**))fnModelCreate;
    auto l_execCreate = (int(*)(void*, void**))fnExecCreate;

    Layer L;
    auto fail = [&](const char* what, int rc) {
        if (error) *error = std::string("NPU 第 ") + std::to_string(layer) + " 层 " + what + " 失败 (rc=" + std::to_string(rc) + ")";
        if (L.exec && fnExecDelete) ((int(*)(void*))fnExecDelete)(L.exec);
        if (L.comp && fnCompDelete) ((int(*)(void*))fnCompDelete)(L.comp);
        if (L.model && fnModelDelete) ((int(*)(void*))fnModelDelete)(L.model);
        return false;
    };
    int rc = l_createModel(&L.model);
    if (rc != N_NO_ERROR) return fail("NeuronModel_create", rc);
    static const uint32_t dIn[2] = {1, (uint32_t)H};
    static const uint32_t dOut[2] = {1, (uint32_t)I};
    // NNAPI/Neuron FULLY_CONNECTED weights are [num_units, input_size] = [I, H].
    uint32_t dW[2] = {(uint32_t)I, (uint32_t)H};
    uint32_t dB[1] = {(uint32_t)I};
    NeuronOperandType tIn{N_FLOAT16, 2, dIn, 0, 0};
    NeuronOperandType tW{N_FLOAT16, 2, dW, 0, 0};
    NeuronOperandType tB{N_FLOAT16, 1, dB, 0, 0};
    NeuronOperandType tAct{N_INT32, 0, nullptr, 0, 0};
    NeuronOperandType tOut{N_FLOAT16, 2, dOut, 0, 0};
    L.bias.assign((size_t)I, 0);
    if ((rc = l_addOperand(L.model, &tIn)) != 0) return fail("addOperand(input)", rc);
    if ((rc = l_addOperand(L.model, &tW)) != 0) return fail("addOperand(wg)", rc);
    if ((rc = l_addOperand(L.model, &tB)) != 0) return fail("addOperand(bg)", rc);
    if ((rc = l_addOperand(L.model, &tAct)) != 0) return fail("addOperand(act)", rc);
    if ((rc = l_addOperand(L.model, &tOut)) != 0) return fail("addOperand(gate)", rc);
    if ((rc = l_setVal(L.model, 1, gateW, (size_t)I * H * 2)) != 0) return fail("setOperandValue(gateW)", rc);
    if ((rc = l_setVal(L.model, 2, L.bias.data(), (size_t)I * 2)) != 0) return fail("setOperandValue(bias)", rc);
    int32_t actNone = 0;
    if ((rc = l_setVal(L.model, 3, &actNone, sizeof(actNone))) != 0) return fail("setOperandValue(act)", rc);
    if ((rc = l_addOperand(L.model, &tW)) != 0) return fail("addOperand(wu)", rc);
    if ((rc = l_addOperand(L.model, &tB)) != 0) return fail("addOperand(bu)", rc);
    if ((rc = l_addOperand(L.model, &tOut)) != 0) return fail("addOperand(up)", rc);
    if ((rc = l_setVal(L.model, 5, upW, (size_t)I * H * 2)) != 0) return fail("setOperandValue(upW)", rc);
    if ((rc = l_setVal(L.model, 6, L.bias.data(), (size_t)I * 2)) != 0) return fail("setOperandValue(bias2)", rc);
    uint32_t inG[4] = {0, 1, 2, 3}, outG[1] = {4};
    if ((rc = l_addOp(L.model, N_FULLY_CONNECTED, 4, inG, 1, outG)) != 0) return fail("addOperation(gate)", rc);
    uint32_t inU[4] = {0, 5, 6, 3}, outU[1] = {7};
    if ((rc = l_addOp(L.model, N_FULLY_CONNECTED, 4, inU, 1, outU)) != 0) return fail("addOperation(up)", rc);
    uint32_t modelIn[1] = {0}, modelOut[2] = {4, 7};
    if ((rc = l_identify(L.model, 1, modelIn, 2, modelOut)) != 0) return fail("identifyInputsAndOutputs", rc);
    if ((rc = l_finish(L.model)) != 0) return fail("NeuronModel_finish", rc);
    const void* devs[1] = {target};
    if ((rc = l_compCreate(L.model, devs, 1, &L.comp)) != 0) return fail("createForDevices", rc);
    if ((rc = l_compFinish(L.comp)) != 0) return fail("NeuronCompilation_finish", rc);
    if ((rc = l_execCreate(L.comp, &L.exec)) != 0) return fail("NeuronExecution_create", rc);
    L.in.assign((size_t)H, 0);
    L.gate.assign((size_t)I, 0);
    L.up.assign((size_t)I, 0);
    layers[layer] = std::move(L);
    return true;
}

bool NeuronNpu::runLayer(int layer, const float* hiddenIn, float* actOut, std::string* error) {
    auto it = layers.find(layer);
    if (it == layers.end()) { if (error) *error = "NPU 层未编译"; return false; }
    Layer& L = it->second;
    for (int i = 0; i < hidden; ++i) L.in[(size_t)i] = floatToHalf(hiddenIn[i]);
    auto l_setIn = (int(*)(void*, int32_t, const void*, const void*, size_t))fnExecSetInput;
    auto l_setOut = (int(*)(void*, int32_t, const void*, void*, size_t))fnExecSetOutput;
    auto l_compute = (int(*)(void*))fnExecCompute;
    int rc = l_setIn(L.exec, 0, nullptr, L.in.data(), L.in.size() * 2);
    if (rc == 0) rc = l_setOut(L.exec, 0, nullptr, L.gate.data(), L.gate.size() * 2);
    if (rc == 0) rc = l_setOut(L.exec, 1, nullptr, L.up.data(), L.up.size() * 2);
    if (rc == 0) rc = l_compute(L.exec);
    if (rc != 0) { if (error) *error = "NPU 执行失败 (rc=" + std::to_string(rc) + ")"; return false; }
    for (int i = 0; i < inter; ++i) {
        float g = halfToFloat(L.gate[(size_t)i]);
        float u = halfToFloat(L.up[(size_t)i]);
        actOut[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    return true;
}
