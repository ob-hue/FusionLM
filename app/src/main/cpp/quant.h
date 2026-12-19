#pragma once
#include "gguf.h"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// A compute-ready weight matrix stored in Q4_0 or Q8_0 blocks (32 values per block).
// All large matrices are normalized to these two formats so CPU / GPU / NPU can share
// one loader: GGUF F16/F32/Q4_1/Q4_K/Q6_K tensors are converted to Q8_0 once.
struct QTensor {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t type = 0; // GGML_TYPE_Q4_0 or GGML_TYPE_Q8_0
    std::vector<uint8_t> data;

    bool empty() const { return rows == 0 || cols == 0 || data.empty(); }
    size_t rowBytes() const;
};

size_t qTensorRowBytes(uint32_t type, uint32_t cols);
bool loadQuantTensor(const GGUF& g, const std::string& name, QTensor& out, std::string* error);
bool quantizeTensor(const TensorInfo& t, const uint8_t* src, QTensor& out, std::string* error);
void quantizeF32ToQ8_0(const float* src, uint64_t n, std::vector<uint8_t>& out);
void dequantRowQ(const QTensor& w, uint32_t row, float* out);

// Reusable scratch for the per-call Q8 activation quantization in matvecQuant.
// The calling thread fills it before ThreadPool::parallelFor; worker threads
// only ever read the buffers through the reference captured by the row lambda.
// (Never look up a separate thread_local inside a worker: it would be uninitialized.)
struct MatvecScratch {
    std::vector<int8_t> xq;    // blocks * 32: quantized activation
    std::vector<float> xd;     // blocks: activation scale
    std::vector<int32_t> xsum; // blocks: sum of quantized activation (Q4 x86 offset trick)
    std::vector<int16_t> xq16; // blocks * 32: xq widened to int16 (Q8 x86 madd path)
    void ensure(int blocks);
};

void matvecQuant(const QTensor& w, const float* x, float* y, class ThreadPool* pool, const float* bias = nullptr);
// Caller-owned scratch overload (no allocation once warmed up).
void matvecQuant(const QTensor& w, const float* x, float* y, class ThreadPool* pool, const float* bias,
                 MatvecScratch* scratch);

// Small persistent thread pool (main thread participates, so size() includes the caller).
class ThreadPool {
public:
    explicit ThreadPool(int threads = 0);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    int size() const { return n; }
    // fn(chunkBegin, chunkEnd); total elements are split into at most size() chunks.
    void parallelFor(int total, const std::function<void(int, int)>& fn);
    // Scratch owned by the pool and filled by the calling thread for pool-wide matvecs
    // (used by HybridEngine's CPU head / NPU down-projection paths).
    MatvecScratch& matvecScratch() { return scratch; }

private:
    int n = 1;
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv;
    std::condition_variable doneCv;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> generation{0};
    std::atomic<int> remaining{0};
    const std::function<void(int, int)>* currentFn = nullptr;
    int taskTotal = 0;
    int taskChunks = 0;
    MatvecScratch scratch;

    void workerLoop(int id);
};
