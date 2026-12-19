#pragma once
#include "npu_backend.h"
#include <memory>

// Generic Android NNAPI accelerator backend for FFN Gate/Up offload.
//
// All NNAPI entry points are resolved dynamically from libneuralnetworks.so
// with dlopen/dlsym (see npu_nnapi.cpp). The device enumeration and
// createForDevices/compute APIs are only public since API 29, while this
// project's native build targets API 28, so no NNAPI symbols are referenced at
// link time and no extra link library is required.
//
// probe() accepts only devices whose ANeuralNetworksDevice_getType() is
// ANEURALNETWORKS_DEVICE_ACCELERATOR (4); CPU/GPU/OTHER/UNKNOWN devices are
// never selected. When only CPU/GPU drivers exist probe() returns false.
class NnaPiNpu : public NpuBackend {
public:
    NnaPiNpu();
    ~NnaPiNpu() override;
    NnaPiNpu(const NnaPiNpu&) = delete;
    NnaPiNpu& operator=(const NnaPiNpu&) = delete;

    bool probe() override;
    std::string statusText() const override;
    std::string versionText() const override;
    std::string deviceText() const override;
    std::string devicesText() const override;
    std::string diagnosticsText() const override;
    bool buildLayer(int layer, int H, int I, const uint16_t* gateW, const uint16_t* upW, std::string* error) override;
    bool runLayer(int layer, const float* hiddenIn, float* actOut, std::string* error) override;

    bool hasLayer(int layer) const;
    void clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
