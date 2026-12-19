#include "quant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FUSIONLM_NEON 1
#else
#define FUSIONLM_NEON 0
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define FUSIONLM_X86 1
#else
#define FUSIONLM_X86 0
#endif

#if FUSIONLM_X86 && (defined(__GNUC__) || defined(__clang__))
#define FUSIONLM_X86_SIMD 1
#define FUSIONLM_AVX2_TARGET __attribute__((target("avx2,f16c")))
#else
#define FUSIONLM_X86_SIMD 0
#define FUSIONLM_AVX2_TARGET
#endif

size_t qTensorRowBytes(uint32_t type, uint32_t cols) {
    if (cols == 0 || (cols % 32) != 0) return 0;
    return (size_t)(cols / 32) * (type == GGML_TYPE_Q4_0 ? 18 : (type == GGML_TYPE_Q8_0 ? 34 : 0));
}

size_t QTensor::rowBytes() const { return qTensorRowBytes(type, cols); }

static inline int fastRound(float v) {
    return (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
}

// Inline, bit-for-bit equivalent to gguf.cpp's out-of-line halfToFloat().
// Avoiding the cross-TU call per Q4/Q8 block matters a lot on the scalar path.
static inline float halfToFloatInline(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FF;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

void quantizeF32ToQ8_0(const float* src, uint64_t n, std::vector<uint8_t>& out) {
    uint64_t blocks = n / 32;
    out.resize((size_t)blocks * 34);
    for (uint64_t b = 0; b < blocks; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        float d = amax / 127.0f;
        uint8_t* dst = out.data() + b * 34;
        uint16_t dh = floatToHalf(d);
        dst[0] = (uint8_t)(dh & 0xFF);
        dst[1] = (uint8_t)(dh >> 8);
        int8_t* q = (int8_t*)(dst + 2);
        if (d <= 1e-12f) {
            memset(q, 0, 32);
        } else {
            float inv = 1.0f / d;
            for (int j = 0; j < 32; ++j) {
                int v = fastRound(x[j] * inv);
                q[j] = (int8_t)std::max(-127, std::min(127, v));
            }
        }
    }
}

bool quantizeTensor(const TensorInfo& t, const uint8_t* src, QTensor& out, std::string* error) {
    if (t.dims.size() < 2) { if (error) *error = "权重张量维度无效: " + t.name; return false; }
    uint32_t cols = (uint32_t)t.dims[0];
    uint32_t rows = (uint32_t)t.dims[1];
    if ((uint64_t)rows * cols != t.nelements || (cols % 32) != 0) {
        if (error) *error = "权重张量形状不受支持: " + t.name;
        return false;
    }
    out = QTensor();
    out.rows = rows;
    out.cols = cols;
    if (t.type == GGML_TYPE_Q4_0 || t.type == GGML_TYPE_Q8_0) {
        out.type = t.type;
        out.data.assign(src, src + t.nbytes);
        return true;
    }
    std::vector<float> tmp;
    if (!tensorToFloat(t, src, tmp, error)) return false;
    out.type = GGML_TYPE_Q8_0;
    quantizeF32ToQ8_0(tmp.data(), tmp.size(), out.data);
    return true;
}

bool loadQuantTensor(const GGUF& g, const std::string& name, QTensor& out, std::string* error) {
    const TensorInfo* t = g.tensor(name);
    if (!t) { if (error) *error = "缺少张量: " + name; return false; }
    return quantizeTensor(*t, g.tensorData(*t), out, error);
}

void dequantRowQ(const QTensor& w, uint32_t row, float* out) {
    if (row >= w.rows) return;
    const uint8_t* src = w.data.data() + (size_t)row * w.rowBytes();
    int blocks = (int)(w.cols / 32);
    if (w.type == GGML_TYPE_Q4_0) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = src + (size_t)b * 18;
            float d = halfToFloatInline((uint16_t)(p[0] | (p[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                uint8_t q = p[2 + j];
                out[b * 32 + j] = ((int)(q & 0x0F) - 8) * d;
                out[b * 32 + j + 16] = ((int)(q >> 4) - 8) * d;
            }
        }
    } else if (w.type == GGML_TYPE_Q8_0) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = src + (size_t)b * 34;
            float d = halfToFloatInline((uint16_t)(p[0] | (p[1] << 8)));
            const int8_t* q = (const int8_t*)(p + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = (float)q[j] * d;
        }
    }
}

namespace {
inline int32_t dotQ8Scalar(const int8_t* w, const int8_t* x) {
    int32_t s = 0;
    for (int j = 0; j < 32; ++j) s += (int32_t)w[j] * (int32_t)x[j];
    return s;
}
inline int32_t dotQ4Scalar(const uint8_t* q, const int8_t* x) {
    int32_t s = 0;
    for (int j = 0; j < 16; ++j) {
        uint8_t b = q[j];
        s += ((int)(b & 0x0F) - 8) * (int32_t)x[j];
        s += ((int)(b >> 4) - 8) * (int32_t)x[j + 16];
    }
    return s;
}
inline int32_t dotQ8Scalar16(const int8_t* w, const int16_t* x) {
    int32_t s = 0;
    for (int j = 0; j < 32; ++j) s += (int32_t)w[j] * (int32_t)x[j];
    return s;
}
#if FUSIONLM_NEON
inline int32_t dotQ8Neon(const int8_t* w, const int8_t* x) {
    int16x8_t a0 = vmull_s8(vld1_s8(w), vld1_s8(x));
    int16x8_t a1 = vmull_s8(vld1_s8(w + 8), vld1_s8(x + 8));
    int16x8_t a2 = vmull_s8(vld1_s8(w + 16), vld1_s8(x + 16));
    int16x8_t a3 = vmull_s8(vld1_s8(w + 24), vld1_s8(x + 24));
    int32x4_t s = vaddq_s32(vpaddlq_s16(a0), vpaddlq_s16(a1));
    s = vaddq_s32(s, vpaddlq_s16(a2));
    s = vaddq_s32(s, vpaddlq_s16(a3));
    return vaddvq_s32(s);
}
inline int32_t dotQ4Neon(const uint8_t* q, const int8_t* x) {
    uint8x16_t packed = vld1q_u8(q);
    uint8x16_t lo = vsubq_u8(vandq_u8(packed, vdupq_n_u8(0x0F)), vdupq_n_u8(8));
    uint8x16_t hi = vsubq_u8(vshrq_n_u8(packed, 4), vdupq_n_u8(8));
    int8x16_t wlo = vreinterpretq_s8_u8(lo);
    int8x16_t whi = vreinterpretq_s8_u8(hi);
    int16x8_t a0 = vmull_s8(vget_low_s8(wlo), vld1_s8(x));
    int16x8_t a1 = vmull_s8(vget_high_s8(wlo), vld1_s8(x + 8));
    int16x8_t a2 = vmull_s8(vget_low_s8(whi), vld1_s8(x + 16));
    int16x8_t a3 = vmull_s8(vget_high_s8(whi), vld1_s8(x + 24));
    int32x4_t s = vaddq_s32(vpaddlq_s16(a0), vpaddlq_s16(a1));
    s = vaddq_s32(s, vpaddlq_s16(a2));
    s = vaddq_s32(s, vpaddlq_s16(a3));
    return vaddvq_s32(s);
}
#endif

#if FUSIONLM_X86_SIMD
inline bool haveAvx2F16c() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    return ok;
}

inline uint32_t loadScaleBits(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

FUSIONLM_AVX2_TARGET
static inline __m128i q4BlockPartialAvx2(const uint8_t* q, const int8_t* x) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i packed = _mm_loadu_si128((const __m128i*)q);
    __m128i lo = _mm_and_si128(packed, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    __m128i xlo = _mm_loadu_si128((const __m128i*)x);
    __m128i xhi = _mm_loadu_si128((const __m128i*)(x + 16));
    __m128i p0 = _mm_maddubs_epi16(lo, xlo);
    __m128i p1 = _mm_maddubs_epi16(hi, xhi);
    const __m128i ones = _mm_set1_epi16(1);
    return _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
}

FUSIONLM_AVX2_TARGET
static inline __m128i q8BlockPartialAvx2(const int8_t* q, const int16_t* x) {
    __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)q));
    __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q + 16)));
    __m256i x0 = _mm256_loadu_si256((const __m256i*)x);
    __m256i x1 = _mm256_loadu_si256((const __m256i*)(x + 16));
    __m256i p = _mm256_add_epi32(_mm256_madd_epi16(w0, x0), _mm256_madd_epi16(w1, x1));
    return _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
}

FUSIONLM_AVX2_TARGET
static inline __m128i reduce4Dots(__m128i a, __m128i b, __m128i c, __m128i d) {
    __m128i t0 = _mm_hadd_epi32(a, b);
    __m128i t1 = _mm_hadd_epi32(c, d);
    return _mm_hadd_epi32(t0, t1);
}

FUSIONLM_AVX2_TARGET
static inline __m128 load4Scales(const uint8_t* row, size_t stride, int b) {
    uint32_t h01 = loadScaleBits(row + (size_t)b * stride) |
                   (loadScaleBits(row + (size_t)(b + 1) * stride) << 16);
    uint32_t h23 = loadScaleBits(row + (size_t)(b + 2) * stride) |
                   (loadScaleBits(row + (size_t)(b + 3) * stride) << 16);
    // Each cvtsi32 only fills one 32-bit lane; pack the two dwords side by side
    // so the low 64 bits hold [scale b, b+1, b+2, b+3] for _mm_cvtph_ps.
    __m128i hh = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)h01), _mm_cvtsi32_si128((int)h23));
    return _mm_cvtph_ps(hh);
}

FUSIONLM_AVX2_TARGET
static inline float reduce4Floats(__m128 v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

FUSIONLM_AVX2_TARGET
static void matvecQ4Avx2Rows(const uint8_t* data, size_t rb, int blocks, const int8_t* xq, const float* xd,
                             const int32_t* xsum, float* y, const float* bias, int begin, int end) {
    for (int r = begin; r < end; ++r) {
        const uint8_t* row = data + (size_t)r * rb;
        __m128 acc = _mm_setzero_ps();
        int b = 0;
        for (; b + 4 <= blocks; b += 4) {
            __m128i d0 = q4BlockPartialAvx2(row + (size_t)(b + 0) * 18 + 2, xq + (size_t)(b + 0) * 32);
            __m128i d1 = q4BlockPartialAvx2(row + (size_t)(b + 1) * 18 + 2, xq + (size_t)(b + 1) * 32);
            __m128i d2 = q4BlockPartialAvx2(row + (size_t)(b + 2) * 18 + 2, xq + (size_t)(b + 2) * 32);
            __m128i d3 = q4BlockPartialAvx2(row + (size_t)(b + 3) * 18 + 2, xq + (size_t)(b + 3) * 32);
            __m128i dots = reduce4Dots(d0, d1, d2, d3);
            __m128i xs = _mm_loadu_si128((const __m128i*)(xsum + b));
            dots = _mm_sub_epi32(dots, _mm_slli_epi32(xs, 3)); // ((nibble - 8) * x) == nibble*x - 8*sum(x)
            __m128 dw = load4Scales(row, 18, b);
            __m128 xdv = _mm_loadu_ps(xd + b);
            __m128 dotsf = _mm_cvtepi32_ps(dots);
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(dw, xdv), dotsf));
        }
        float sum = reduce4Floats(acc);
        for (; b < blocks; ++b) {
            const uint8_t* p = row + (size_t)b * 18;
            float dw = halfToFloatInline((uint16_t)loadScaleBits(p));
            int32_t dot = dotQ4Scalar(p + 2, xq + (size_t)b * 32);
            sum += dw * xd[b] * (float)dot;
        }
        y[r] = sum + (bias ? bias[r] : 0.0f);
    }
}

FUSIONLM_AVX2_TARGET
static void matvecQ8Avx2Rows(const uint8_t* data, size_t rb, int blocks, const int16_t* xq16, const float* xd,
                             float* y, const float* bias, int begin, int end) {
    for (int r = begin; r < end; ++r) {
        const uint8_t* row = data + (size_t)r * rb;
        __m128 acc = _mm_setzero_ps();
        int b = 0;
        for (; b + 4 <= blocks; b += 4) {
            __m128i d0 = q8BlockPartialAvx2((const int8_t*)(row + (size_t)(b + 0) * 34 + 2), xq16 + (size_t)(b + 0) * 32);
            __m128i d1 = q8BlockPartialAvx2((const int8_t*)(row + (size_t)(b + 1) * 34 + 2), xq16 + (size_t)(b + 1) * 32);
            __m128i d2 = q8BlockPartialAvx2((const int8_t*)(row + (size_t)(b + 2) * 34 + 2), xq16 + (size_t)(b + 2) * 32);
            __m128i d3 = q8BlockPartialAvx2((const int8_t*)(row + (size_t)(b + 3) * 34 + 2), xq16 + (size_t)(b + 3) * 32);
            __m128i dots = reduce4Dots(d0, d1, d2, d3);
            __m128 dw = load4Scales(row, 34, b);
            __m128 xdv = _mm_loadu_ps(xd + b);
            __m128 dotsf = _mm_cvtepi32_ps(dots);
            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(dw, xdv), dotsf));
        }
        float sum = reduce4Floats(acc);
        for (; b < blocks; ++b) {
            const uint8_t* p = row + (size_t)b * 34;
            float dw = halfToFloatInline((uint16_t)loadScaleBits(p));
            int32_t dot = dotQ8Scalar16((const int8_t*)(p + 2), xq16 + (size_t)b * 32);
            sum += dw * xd[b] * (float)dot;
        }
        y[r] = sum + (bias ? bias[r] : 0.0f);
    }
}

FUSIONLM_AVX2_TARGET
static void widenActivationQ16Avx2(const int8_t* src, int16_t* dst, int blocks) {
    for (int b = 0; b < blocks; ++b) {
        __m256i v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(src + (size_t)b * 32)));
        __m256i v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(src + (size_t)b * 32 + 16)));
        _mm256_storeu_si256((__m256i*)(dst + (size_t)b * 32), v0);
        _mm256_storeu_si256((__m256i*)(dst + (size_t)b * 32 + 16), v1);
    }
}

static void matvecQ4Avx2(const QTensor& w, const int8_t* xq, const float* xd, const int32_t* xsum, float* y,
                         ThreadPool* pool, const float* bias) {
    const uint8_t* data = w.data.data();
    const size_t rb = w.rowBytes();
    const int blocks = (int)(w.cols / 32);
    const int rows = (int)w.rows;
    auto work = [&](int begin, int end) {
        matvecQ4Avx2Rows(data, rb, blocks, xq, xd, xsum, y, bias, begin, end);
    };
    if (pool && pool->size() > 1 && rows >= 8) pool->parallelFor(rows, work);
    else work(0, rows);
}

static void matvecQ8Avx2(const QTensor& w, const int16_t* xq16, const float* xd, float* y, ThreadPool* pool,
                         const float* bias) {
    const uint8_t* data = w.data.data();
    const size_t rb = w.rowBytes();
    const int blocks = (int)(w.cols / 32);
    const int rows = (int)w.rows;
    auto work = [&](int begin, int end) {
        matvecQ8Avx2Rows(data, rb, blocks, xq16, xd, y, bias, begin, end);
    };
    if (pool && pool->size() > 1 && rows >= 8) pool->parallelFor(rows, work);
    else work(0, rows);
}
#endif

static void quantizeActivation(const float* x, int blocks, MatvecScratch& s, bool needXsum, bool needQ16) {
    int8_t* xq = s.xq.data();
    float* xd = s.xd.data();
    int32_t* xs = s.xsum.data();
    for (int b = 0; b < blocks; ++b) {
        const float* xb = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
        float d = amax / 127.0f;
        xd[(size_t)b] = d;
        int8_t* dst = xq + (size_t)b * 32;
        if (d <= 1e-12f) {
            memset(dst, 0, 32);
            if (needXsum) xs[b] = 0;
        } else {
            float inv = 1.0f / d;
            int32_t sum = 0;
            for (int j = 0; j < 32; ++j) {
                int v = fastRound(xb[j] * inv);
                int8_t q = (int8_t)std::max(-127, std::min(127, v));
                dst[j] = q;
                sum += (int32_t)q;
            }
            if (needXsum) xs[b] = sum;
        }
    }
    if (needQ16) {
#if FUSIONLM_X86_SIMD
        widenActivationQ16Avx2(xq, s.xq16.data(), blocks);
#else
        for (int i = 0; i < blocks * 32; ++i) s.xq16[(size_t)i] = (int16_t)xq[i];
#endif
    }
}

static void matvecRowsGeneric(const QTensor& w, const int8_t* xq, const float* xd, float* y, ThreadPool* pool,
                              const float* bias) {
    const uint8_t* data = w.data.data();
    const size_t rb = w.rowBytes();
    const int blocks = (int)(w.cols / 32);
    const int rows = (int)w.rows;
    const bool isQ4 = w.type == GGML_TYPE_Q4_0;
    auto work = [&](int begin, int end) {
        for (int r = begin; r < end; ++r) {
            const uint8_t* row = data + (size_t)r * rb;
            float sum = 0.0f;
            if (isQ4) {
                for (int b = 0; b < blocks; ++b) {
                    const uint8_t* p = row + (size_t)b * 18;
                    float dw = halfToFloatInline((uint16_t)(p[0] | (p[1] << 8)));
                    int32_t dot;
#if FUSIONLM_NEON
                    dot = dotQ4Neon(p + 2, xq + (size_t)b * 32);
#else
                    dot = dotQ4Scalar(p + 2, xq + (size_t)b * 32);
#endif
                    sum += dw * xd[(size_t)b] * (float)dot;
                }
            } else {
                for (int b = 0; b < blocks; ++b) {
                    const uint8_t* p = row + (size_t)b * 34;
                    float dw = halfToFloatInline((uint16_t)(p[0] | (p[1] << 8)));
                    int32_t dot;
#if FUSIONLM_NEON
                    dot = dotQ8Neon((const int8_t*)(p + 2), xq + (size_t)b * 32);
#else
                    dot = dotQ8Scalar((const int8_t*)(p + 2), xq + (size_t)b * 32);
#endif
                    sum += dw * xd[(size_t)b] * (float)dot;
                }
            }
            y[r] = sum + (bias ? bias[r] : 0.0f);
        }
    };
    if (pool && pool->size() > 1 && rows >= 8) pool->parallelFor(rows, work);
    else work(0, rows);
}
} // namespace

void MatvecScratch::ensure(int blocks) {
    if (blocks <= 0) return;
    const size_t n = (size_t)blocks * 32;
    if (xq.size() < n) xq.resize(n);
    if (xd.size() < (size_t)blocks) xd.resize((size_t)blocks);
    if (xsum.size() < (size_t)blocks) xsum.resize((size_t)blocks);
    if (xq16.size() < n) xq16.resize(n);
}

void matvecQuant(const QTensor& w, const float* x, float* y, ThreadPool* pool, const float* bias,
                 MatvecScratch* scratch) {
    if (!scratch) {
        matvecQuant(w, x, y, pool, bias);
        return;
    }
    if (w.empty() || w.rows == 0 || w.cols == 0) return;
    if (w.type != GGML_TYPE_Q4_0 && w.type != GGML_TYPE_Q8_0) return;
    const int blocks = (int)(w.cols / 32);
    MatvecScratch& s = *scratch;
    s.ensure(blocks);

    bool useAvx2 = false;
#if FUSIONLM_X86_SIMD
    useAvx2 = haveAvx2F16c();
#endif
    const bool isQ4 = w.type == GGML_TYPE_Q4_0;
    // Quantize on the calling thread. Worker threads only read these buffers
    // through the references captured below.
    quantizeActivation(x, blocks, s, useAvx2 && isQ4, useAvx2 && !isQ4);
#if FUSIONLM_X86_SIMD
    if (useAvx2) {
        if (isQ4) matvecQ4Avx2(w, s.xq.data(), s.xd.data(), s.xsum.data(), y, pool, bias);
        else matvecQ8Avx2(w, s.xq16.data(), s.xd.data(), y, pool, bias);
        return;
    }
#endif
    matvecRowsGeneric(w, s.xq.data(), s.xd.data(), y, pool, bias);
}

void matvecQuant(const QTensor& w, const float* x, float* y, ThreadPool* pool, const float* bias) {
    if (pool && pool->size() > 1) {
        matvecQuant(w, x, y, pool, bias, &pool->matvecScratch());
    } else {
        // No worker participates: the caller fills and reads its own scratch.
        static thread_local MatvecScratch tls;
        matvecQuant(w, x, y, pool, bias, &tls);
    }
}

namespace {
inline void cpuRelax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}
}

ThreadPool::ThreadPool(int threads) {
    int hw = (int)std::thread::hardware_concurrency();
    if (threads <= 0) threads = hw > 0 ? hw : 1;
    n = std::max(1, std::min(threads, 16));
    for (int i = 1; i < n; ++i) workers.emplace_back([this, i]() { workerLoop(i); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(m);
        stop.store(true, std::memory_order_release);
    }
    cv.notify_all();
    for (auto& t : workers) if (t.joinable()) t.join();
}

void ThreadPool::workerLoop(int id) {
    uint64_t seen = 0;
    for (;;) {
        uint64_t g = generation.load(std::memory_order_acquire);
        if (g == seen) {
            if (stop.load(std::memory_order_acquire)) return;
            bool ready = false;
            // Brief spin only (useful if a second matvec follows immediately);
            // then block so workers never burn a core under host contention.
            for (int spin = 0; spin < 32; ++spin) {
                cpuRelax();
                g = generation.load(std::memory_order_acquire);
                if (g != seen) { ready = true; break; }
                if (stop.load(std::memory_order_acquire)) return;
            }
            if (!ready) {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&]() {
                    return stop.load(std::memory_order_acquire) ||
                           generation.load(std::memory_order_acquire) != seen;
                });
                if (stop.load(std::memory_order_acquire)) return;
                g = generation.load(std::memory_order_acquire);
            }
        }
        if (stop.load(std::memory_order_acquire)) return;
        seen = g;
        // Static chunk assignment: worker id -> chunk id (main thread owns chunk 0).
        const int total = taskTotal;
        const int chunks = taskChunks;
        if (id < chunks) {
            int begin = (int)((long long)total * id / chunks);
            int end = (int)((long long)total * (id + 1) / chunks);
            if (begin < end) (*currentFn)(begin, end);
        }
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(m);
            doneCv.notify_one();
        }
    }
}

void ThreadPool::parallelFor(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) return;
    if (n <= 1 || total < 2) {
        fn(0, total);
        return;
    }
    currentFn = &fn;
    taskTotal = total;
    taskChunks = std::min(n, total);
    remaining.store(n - 1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(m);
        generation.fetch_add(1, std::memory_order_release);
    }
    cv.notify_all();
    // Main thread participates as chunk 0 so tiny matvecs don't pay a full extra hop.
    int end0 = (int)((long long)total * 1 / taskChunks);
    if (end0 > 0) fn(0, end0);
    if (remaining.load(std::memory_order_acquire) != 0) {
        std::unique_lock<std::mutex> lk(m);
        doneCv.wait(lk, [&]() { return remaining.load(std::memory_order_acquire) == 0; });
    }
}
