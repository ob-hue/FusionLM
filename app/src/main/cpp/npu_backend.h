#pragma once
#include <cstdint>
#include <string>

// Common interface for NPU backends that offload the FFN Gate/Up projections
// of a transformer layer. Implementations own their compiled layers and keep
// backend state across load/generation until destroyed or clear() is called.
// Like the existing NeuronNpu, implementations are not required to be
// thread-safe: build/run one layer at a time from the inference thread.
class NpuBackend {
public:
    virtual ~NpuBackend() = default;

    // Load the vendor runtime and select an accelerator device. Must return
    // false (without throwing or crashing) when the runtime/driver is missing.
    virtual bool probe() = 0;

    virtual std::string statusText() const = 0;
    virtual std::string versionText() const = 0;
    virtual std::string deviceText() const = 0;
    virtual std::string devicesText() const = 0;
    virtual std::string diagnosticsText() const = 0;

    // Build a dual-output FFN graph for one transformer layer:
    //   gateOut[I] = FP16(hidden[H]) * gateW[I,H]^T
    //   upOut[I]   = FP16(hidden[H]) * upW[I,H]^T
    // gateW and upW are row-major FP16 [I,H] (the NNAPI/Neuron
    // FULLY_CONNECTED layout: [num_units, input_size]).
    virtual bool buildLayer(int layer, int H, int I, const uint16_t* gateW, const uint16_t* upW, std::string* error) = 0;

    // Run the compiled layer: convert hiddenIn[H] to FP16, execute the gate/up
    // graph, then compute SwiGLU(gate, up) in FP32 on the CPU into actOut[I].
    virtual bool runLayer(int layer, const float* hiddenIn, float* actOut, std::string* error) = 0;
};
