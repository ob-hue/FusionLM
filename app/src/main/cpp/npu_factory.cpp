#include "npu_factory.h"
#include "npu_nnapi.h"

#if defined(__ANDROID__)
#include "npu_neuron.h"
#endif

namespace {
std::string combinedDiagnostics(const std::string& neuronStatus, const std::string& neuronDiag,
                                const std::string& nnapiStatus, const std::string& nnapiDiag) {
    std::string out = "=== MediaTek Neuron ===\n";
    out += neuronStatus;
    out += "\n";
    if (!neuronDiag.empty()) {
        out += neuronDiag;
        if (neuronDiag.back() != '\n') out += "\n";
    }
    out += "=== Android NNAPI ===\n";
    out += nnapiStatus;
    out += "\n";
    if (!nnapiDiag.empty()) {
        out += nnapiDiag;
        if (nnapiDiag.back() != '\n') out += "\n";
    }
    return out;
}
}  // namespace

std::unique_ptr<NpuBackend> createBestNpuBackend() {
    return createBestNpuBackend(nullptr, nullptr);
}

std::unique_ptr<NpuBackend> createBestNpuBackend(std::string* statusOut, std::string* diagnosticsOut) {
    std::string neuronStatus, neuronDiag;

#if defined(__ANDROID__)
    {
        auto neuron = std::make_unique<NeuronNpu>();
        const bool ok = neuron->probe();
        neuronStatus = neuron->statusText();
        neuronDiag = neuron->diagnosticsText();
        if (ok) {
            // Preserve the existing MediaTek behaviour and diagnostics verbatim.
            if (statusOut) *statusOut = neuronStatus;
            if (diagnosticsOut) *diagnosticsOut = neuronDiag;
            return neuron;
        }
    }
#else
    neuronStatus = "非 Android 构建未启用 MediaTek Neuron";
#endif

    std::string nnapiStatus, nnapiDiag;
    {
        auto nnapi = std::make_unique<NnaPiNpu>();
        const bool ok = nnapi->probe();
        nnapiStatus = nnapi->statusText();
        nnapiDiag = nnapi->diagnosticsText();
        if (ok) {
            if (statusOut) *statusOut = nnapiStatus;
            if (diagnosticsOut) *diagnosticsOut = combinedDiagnostics(neuronStatus, neuronDiag, nnapiStatus, nnapiDiag);
            return nnapi;
        }
    }

    if (statusOut) {
        *statusOut = "未发现可用 NPU（MediaTek Neuron: " + neuronStatus + "；Android NNAPI: " + nnapiStatus + "）";
    }
    if (diagnosticsOut) {
        *diagnosticsOut = combinedDiagnostics(neuronStatus, neuronDiag, nnapiStatus, nnapiDiag);
    }
    return nullptr;
}
