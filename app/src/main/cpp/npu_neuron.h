#pragma once
#include "npu_backend.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// Direct MediaTek NeuroPilot (Neuron) access. Works on Dimensity 9500s (mt6991)
// where libneuron* is exposed as a public system library.
class NeuronNpu : public NpuBackend {
public:
    ~NeuronNpu() override;
    bool probe() override;
    bool isAvailable() const { return available; }
    std::string statusText() const override { return status; }
    std::string versionText() const override { return version; }
    std::string deviceText() const override { return targetDevice; }
    std::string devicesText() const override { return allDevices; }
    std::string diagnosticsText() const override { return diagnostics; }
    bool buildLayer(int layer, int hidden, int inter, const uint16_t* gateW, const uint16_t* upW, std::string* error) override;
    bool runLayer(int layer, const float* hidden, float* actOut, std::string* error) override;
    bool hasLayer(int layer) const { return layers.find(layer) != layers.end(); }
    void clear();

private:
    void* lib = nullptr;
    void* target = nullptr;
    bool available = false;
    std::string status = "NPU 未探测";
    std::string version, targetDevice, allDevices;
    std::string diagnostics;
    int hidden = 0, inter = 0;

    struct Layer {
        void* model = nullptr;
        void* comp = nullptr;
        void* exec = nullptr;
        std::vector<uint16_t> in, gate, up, bias;
    };
    std::unordered_map<int, Layer> layers;

    void* fnGetDeviceCount = nullptr;
    void* fnGetDevice = nullptr;
    void* fnDeviceGetName = nullptr;
    void* fnModelCreate = nullptr;
    void* fnModelAddOperand = nullptr;
    void* fnModelSetOperandValue = nullptr;
    void* fnModelAddOperation = nullptr;
    void* fnModelIdentifyIO = nullptr;
    void* fnModelFinish = nullptr;
    void* fnCompCreate = nullptr;
    void* fnCompFinish = nullptr;
    void* fnExecCreate = nullptr;
    void* fnExecSetInput = nullptr;
    void* fnExecSetOutput = nullptr;
    void* fnExecCompute = nullptr;
    void* fnModelDelete = nullptr;
    void* fnCompDelete = nullptr;
    void* fnExecDelete = nullptr;
};
