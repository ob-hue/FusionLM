#pragma once
#include "npu_backend.h"
#include <memory>
#include <string>

// Creates and probes the best available NPU backend:
//   1. MediaTek NeuroPilot (NeuronNpu) — keeps the existing MediaTek path.
//   2. Generic Android NNAPI accelerator (NnaPiNpu) — for Qualcomm Hexagon
//      and other non-MediaTek accelerators exposed through NNAPI.
// Returns nullptr when neither backend is usable.
std::unique_ptr<NpuBackend> createBestNpuBackend();

// Same as above, but also reports human-readable status and diagnostics.
// On failure the status mentions both candidates and diagnostics contains the
// probe log of both, so the caller can surface why NPU was skipped. On
// success they match the selected backend (diagnostics additionally records
// why MediaTek Neuron was skipped when NNAPI was selected). Either output
// pointer may be null.
std::unique_ptr<NpuBackend> createBestNpuBackend(std::string* statusOut, std::string* diagnosticsOut);
