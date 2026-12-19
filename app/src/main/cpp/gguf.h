#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

enum GgmlType : uint32_t {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14,
};

struct MetaValue {
    uint32_t type = 0;
    int64_t i = 0;
    double f = 0;
    std::string s;
    std::vector<int64_t> ints;
    std::vector<std::string> strs;
    std::vector<double> floats;
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint64_t nelements = 1;
};

inline uint64_t ggmlTypeSize(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32: return 4;
        case GGML_TYPE_F16: return 2;
        case GGML_TYPE_Q4_0: return 18;
        case GGML_TYPE_Q4_1: return 20;
        case GGML_TYPE_Q8_0: return 34;
        case GGML_TYPE_Q4_K: return 144;
        case GGML_TYPE_Q6_K: return 210;
        default: return 0;
    }
}

inline uint64_t ggmlTypeBlock(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16: return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q8_0: return 32;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K: return 256;
        default: return 0;
    }
}

struct GGUF {
    GGUF() = default;
    ~GGUF();
    GGUF(const GGUF&) = delete;
    GGUF& operator=(const GGUF&) = delete;
    std::vector<uint8_t> data;
    const uint8_t* mapped = nullptr;
    size_t mappedSize = 0;
    uint64_t dataOffset = 0;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, int> tensorIndex;
    std::unordered_map<std::string, MetaValue> meta;

    bool load(const std::string& path, std::string* error);
    void releaseData();
    const TensorInfo* tensor(const std::string& name) const;
    const uint8_t* base() const { return mapped ? mapped : data.data(); }
    size_t size() const { return mapped ? mappedSize : data.size(); }
    const uint8_t* tensorData(const TensorInfo& t) const { return base() + dataOffset + t.offset; }
    int64_t getInt(const std::string& key, int64_t def = 0) const;
    double getFloat(const std::string& key, double def = 0) const;
    std::string getString(const std::string& key, const std::string& def = "") const;
    std::vector<std::string> getStrings(const std::string& key) const;
    std::vector<int64_t> getInts(const std::string& key) const;
    std::vector<double> getFloats(const std::string& key) const;
};

// Convert one GGML tensor (F32/F16/Q4_0/Q4_1/Q8_0/Q4_K/Q6_K) into IEEE fp16/fp32 values, row-major.
bool tensorToHalf(const TensorInfo& t, const uint8_t* src, std::vector<uint16_t>& out, std::string* error);
bool tensorToFloat(const TensorInfo& t, const uint8_t* src, std::vector<float>& out, std::string* error);
float halfToFloat(uint16_t h);
uint16_t floatToHalf(float f);
