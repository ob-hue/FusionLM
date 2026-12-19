#include "gguf.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

static bool readFileAll(const std::string& path, std::vector<uint8_t>& out, std::string* error) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { if (error) *error = "无法打开模型文件"; return false; }
    fseek(f, 0, SEEK_END);
    long long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); if (error) *error = "模型文件为空"; return false; }
    out.resize((size_t)sz);
    size_t got = fread(out.data(), 1, out.size(), f);
    fclose(f);
    if (got != out.size()) { if (error) *error = "模型文件读取不完整"; return false; }
    return true;
}

GGUF::~GGUF() { releaseData(); }

void GGUF::releaseData() {
    if (mapped) {
#if !defined(_WIN32)
        munmap((void*)mapped, mappedSize);
#endif
        mapped = nullptr;
        mappedSize = 0;
    }
    std::vector<uint8_t>().swap(data);
    tensors.clear();
    tensorIndex.clear();
    meta.clear();
}

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <typename T> T read() {
        if (!ok || (size_t)(end - p) < sizeof(T)) { ok = false; return T(); }
        T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string str() {
        uint64_t n = read<uint64_t>();
        if (!ok || (uint64_t)(end - p) < n || n > (1ull << 30)) { ok = false; return ""; }
        std::string s((const char*)p, (size_t)n); p += n; return s;
    }
};

static bool readMetaValue(Reader& r, uint32_t type, MetaValue& out, int depth = 0) {
    out.type = type;
    if (depth > 3) return false;
    switch (type) {
        case 0: out.i = r.read<uint8_t>(); break;
        case 1: out.i = r.read<int8_t>(); break;
        case 2: out.i = r.read<uint16_t>(); break;
        case 3: out.i = r.read<int16_t>(); break;
        case 4: out.i = r.read<uint32_t>(); break;
        case 5: out.i = r.read<int32_t>(); break;
        case 6: out.f = r.read<float>(); break;
        case 7: out.i = r.read<uint8_t>(); break;
        case 8: out.s = r.str(); break;
        case 9: {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            if (!r.ok || n > 4000000ull) return false;
            for (uint64_t i = 0; i < n; ++i) {
                MetaValue e;
                if (!readMetaValue(r, et, e, depth + 1)) return false;
                if (et == 8) out.strs.push_back(e.s);
                else if (et == 6 || et == 12) out.floats.push_back(et == 6 ? e.f : (double)e.i);
                else out.ints.push_back(e.i);
            }
            break;
        }
        case 10: out.i = (int64_t)r.read<uint64_t>(); break;
        case 11: out.i = r.read<int64_t>(); break;
        case 12: out.f = r.read<double>(); break;
        default: return false;
    }
    return r.ok;
}

bool GGUF::load(const std::string& path, std::string* error) {
    releaseData();
#if !defined(_WIN32)
    // Android/Linux: mmap avoids holding a second anonymous copy of 4-7 GB models.
    int fd = open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        struct stat st{};
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p != MAP_FAILED) {
                mapped = (const uint8_t*)p;
                mappedSize = (size_t)st.st_size;
            }
        }
        close(fd);
    }
#endif
    if (!mapped) {
        if (!readFileAll(path, data, error)) return false;
    }
    const uint8_t* raw = base();
    const size_t rawSize = size();
    if (rawSize < 32 || memcmp(raw, "GGUF", 4) != 0) {
        if (error) *error = "不是有效的 GGUF 文件";
        releaseData();
        return false;
    }
    Reader r{raw + 4, raw + rawSize};
    uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) { if (error) *error = "不支持的 GGUF 版本"; return false; }
    uint64_t nTensors = r.read<uint64_t>();
    uint64_t nKv = r.read<uint64_t>();
    if (!r.ok || nKv > 100000 || nTensors > 100000) { if (error) *error = "GGUF 头部损坏"; return false; }
    meta.reserve((size_t)nKv);
    for (uint64_t i = 0; i < nKv; ++i) {
        std::string key = r.str();
        uint32_t type = r.read<uint32_t>();
        MetaValue v;
        if (key.empty() || !readMetaValue(r, type, v)) { if (error) *error = "GGUF 元数据损坏"; return false; }
        meta.emplace(std::move(key), std::move(v));
    }
    tensors.reserve((size_t)nTensors);
    for (uint64_t i = 0; i < nTensors; ++i) {
        TensorInfo t;
        t.name = r.str();
        uint32_t nd = r.read<uint32_t>();
        if (!r.ok || nd > 8) { if (error) *error = "GGUF 张量信息损坏"; return false; }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = r.read<uint64_t>();
        t.type = r.read<uint32_t>();
        t.offset = r.read<uint64_t>();
        t.nelements = 1;
        for (auto d : t.dims) t.nelements *= d;
        uint64_t bs = ggmlTypeBlock(t.type), ts = ggmlTypeSize(t.type);
        if (bs == 0 || (t.nelements % bs) != 0) {
            if (error) *error = "不支持的张量类型: " + t.name;
            return false;
        }
        t.nbytes = t.nelements / bs * ts;
        tensorIndex[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    }
    uint64_t alignment = (uint64_t)getInt("general.alignment", 32);
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > 4096) alignment = 32;
    dataOffset = ((uint64_t)(r.p - raw) + alignment - 1) / alignment * alignment;
    if (dataOffset > rawSize || !r.ok) { if (error) *error = "GGUF 数据区损坏"; releaseData(); return false; }
    uint64_t avail = rawSize - dataOffset;
    for (auto& t : tensors) {
        if (t.offset > avail || t.nbytes > avail - t.offset) {
            if (error) *error = "模型文件不完整: " + t.name;
            releaseData();
            return false;
        }
    }
    return true;
}

const TensorInfo* GGUF::tensor(const std::string& name) const {
    auto it = tensorIndex.find(name);
    if (it == tensorIndex.end()) return nullptr;
    return &tensors[it->second];
}

int64_t GGUF::getInt(const std::string& key, int64_t def) const {
    auto it = meta.find(key);
    if (it == meta.end()) return def;
    return it->second.i;
}
double GGUF::getFloat(const std::string& key, double def) const {
    auto it = meta.find(key);
    if (it == meta.end()) return def;
    return it->second.type == 6 || it->second.type == 12 ? it->second.f : (double)it->second.i;
}
std::string GGUF::getString(const std::string& key, const std::string& def) const {
    auto it = meta.find(key);
    if (it == meta.end() || it->second.s.empty()) return def;
    return it->second.s;
}
std::vector<std::string> GGUF::getStrings(const std::string& key) const {
    auto it = meta.find(key);
    if (it == meta.end()) return {};
    return it->second.strs;
}
std::vector<int64_t> GGUF::getInts(const std::string& key) const {
    auto it = meta.find(key);
    if (it == meta.end()) return {};
    return it->second.ints;
}
std::vector<double> GGUF::getFloats(const std::string& key) const {
    auto it = meta.find(key);
    if (it == meta.end()) return {};
    return it->second.floats;
}

// IEEE 754 half <-> float (portable, no F16C dependency).
float halfToFloat(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

uint16_t floatToHalf(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | 0x7C00 | (mant ? 0x200 : 0));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1);
        if (rem > (1u << (shift - 1)) || (rem == (1u << (shift - 1)) && (half & 1))) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    uint32_t half = mant >> 13;
    uint32_t rem = mant & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) {
        half++;
        if (half == 0x400) { half = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half);
}

bool tensorToFloat(const TensorInfo& t, const uint8_t* src, std::vector<float>& out, std::string* error) {
    out.resize((size_t)t.nelements);
    if (t.type == GGML_TYPE_F32) {
        memcpy(out.data(), src, (size_t)t.nelements * 4);
        return true;
    }
    if (t.type == GGML_TYPE_F16) {
        const uint16_t* h = (const uint16_t*)src;
        for (uint64_t i = 0; i < t.nelements; ++i) out[(size_t)i] = halfToFloat(h[i]);
        return true;
    }
    if (t.type == GGML_TYPE_Q4_0) {
        uint64_t blocks = t.nelements / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 18;
            float d = halfToFloat((uint16_t)(p[0] | (p[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                uint8_t q = p[2 + j];
                out[(size_t)(b * 32 + j)] = ((int)(q & 0x0F) - 8) * d;
                out[(size_t)(b * 32 + j + 16)] = ((int)(q >> 4) - 8) * d;
            }
        }
        return true;
    }
    if (t.type == GGML_TYPE_Q4_1) {
        uint64_t blocks = t.nelements / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 20;
            float d = halfToFloat((uint16_t)(p[0] | (p[1] << 8)));
            float m = halfToFloat((uint16_t)(p[2] | (p[3] << 8)));
            for (int j = 0; j < 16; ++j) {
                uint8_t q = p[4 + j];
                out[(size_t)(b * 32 + j)] = d * (float)(q & 0x0F) + m;
                out[(size_t)(b * 32 + j + 16)] = d * (float)(q >> 4) + m;
            }
        }
        return true;
    }
    if (t.type == GGML_TYPE_Q8_0) {
        uint64_t blocks = t.nelements / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 34;
            float d = halfToFloat((uint16_t)(p[0] | (p[1] << 8)));
            const int8_t* q = (const int8_t*)(p + 2);
            for (int j = 0; j < 32; ++j) out[(size_t)(b * 32 + j)] = q[j] * d;
        }
        return true;
    }
    if (t.type == GGML_TYPE_Q4_K) {
        // 256 elements per super-block, 144 bytes. 8 sub-blocks of 32 share 6-bit scales/mins.
        uint64_t blocks = t.nelements / 256;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 144;
            float d = halfToFloat((uint16_t)(p[0] | (p[1] << 8)));
            float dmin = halfToFloat((uint16_t)(p[2] | (p[3] << 8)));
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            auto scaleMin = [&](int j, float& s, float& m) {
                uint8_t dv, mv;
                if (j < 4) {
                    dv = sc[j] & 63;
                    mv = sc[j + 4] & 63;
                } else {
                    dv = (uint8_t)((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4));
                    mv = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                }
                s = d * (float)dv;
                m = dmin * (float)mv;
            };
            for (int g = 0; g < 4; ++g) {
                float s0, m0, s1, m1;
                scaleMin(2 * g, s0, m0);
                scaleMin(2 * g + 1, s1, m1);
                const uint8_t* q = qs + g * 32;
                size_t base = (size_t)b * 256 + (size_t)g * 64;
                for (int j = 0; j < 32; ++j) {
                    out[base + j] = s0 * (float)(q[j] & 0x0F) - m0;
                    out[base + 32 + j] = s1 * (float)(q[j] >> 4) - m1;
                }
            }
        }
        return true;
    }
    if (t.type == GGML_TYPE_Q6_K) {
        // 256 elements per super-block, 210 bytes: ql[128], qh[64], scales[16] int8, d fp16.
        uint64_t blocks = t.nelements / 256;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 210;
            float d = halfToFloat((uint16_t)(p[208] | (p[209] << 8)));
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = p + n * 64;
                const uint8_t* qh = p + 128 + n * 32;
                const int8_t* sc = (const int8_t*)(p + 192 + n * 8);
                size_t base = (size_t)b * 256 + (size_t)n * 128;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    out[base + l] = d * (float)sc[is + 0] * (float)q1;
                    out[base + l + 32] = d * (float)sc[is + 2] * (float)q2;
                    out[base + l + 64] = d * (float)sc[is + 4] * (float)q3;
                    out[base + l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
            }
        }
        return true;
    }
    if (error) *error = "不支持的量化类型";
    return false;
}

bool tensorToHalf(const TensorInfo& t, const uint8_t* src, std::vector<uint16_t>& out, std::string* error) {
    out.resize((size_t)t.nelements);
    if (t.type == GGML_TYPE_F16) {
        memcpy(out.data(), src, (size_t)t.nelements * 2);
        return true;
    }
    if (t.type == GGML_TYPE_F32) {
        const float* f = (const float*)src;
        for (uint64_t i = 0; i < t.nelements; ++i) out[(size_t)i] = floatToHalf(f[i]);
        return true;
    }
    if (t.type == GGML_TYPE_Q4_0) {
        uint64_t blocks = t.nelements / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 18;
            float d = halfToFloat((uint16_t)(p[0] | (p[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                uint8_t q = p[2 + j];
                out[(size_t)(b * 32 + j)] = floatToHalf(((int)(q & 0x0F) - 8) * d);
                out[(size_t)(b * 32 + j + 16)] = floatToHalf(((int)(q >> 4) - 8) * d);
            }
        }
        return true;
    }
    if (t.type == GGML_TYPE_Q8_0) {
        uint64_t blocks = t.nelements / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* p = src + b * 34;
            float d = halfToFloat((uint16_t)(p[0] | (p[1] << 8)));
            const int8_t* q = (const int8_t*)(p + 2);
            for (int j = 0; j < 32; ++j) out[(size_t)(b * 32 + j)] = floatToHalf(q[j] * d);
        }
        return true;
    }
    if (t.type == GGML_TYPE_Q4_1 || t.type == GGML_TYPE_Q4_K || t.type == GGML_TYPE_Q6_K) {
        std::vector<float> tmp;
        if (!tensorToFloat(t, src, tmp, error)) return false;
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = floatToHalf(tmp[i]);
        return true;
    }
    if (error) *error = "不支持的量化类型";
    return false;
}
