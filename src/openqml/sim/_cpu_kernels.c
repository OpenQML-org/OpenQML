#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif
#define OPENQML_CAN_AVX2_RUNTIME 1
#define OPENQML_AVX2_TARGET
#define OPENQML_PORTABLE_DISPATCH 0
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define OPENQML_CAN_AVX2_RUNTIME 1
#define OPENQML_AVX2_TARGET __attribute__((target("avx2,fma")))
#define OPENQML_PORTABLE_DISPATCH 1
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define OPENQML_CAN_AVX2_RUNTIME 0
#define OPENQML_PORTABLE_DISPATCH 0
#else
#define OPENQML_CAN_AVX2_RUNTIME 0
#define OPENQML_PORTABLE_DISPATCH 0
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
#define OPENQML_CAN_AVX512_RUNTIME 1
#define OPENQML_AVX512_TARGET
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define OPENQML_CAN_AVX512_RUNTIME 1
#define OPENQML_AVX512_TARGET __attribute__((target("avx512f,avx512dq,avx512vl")))
#else
#define OPENQML_CAN_AVX512_RUNTIME 0
#endif

#if OPENQML_CAN_AVX2_RUNTIME || OPENQML_CAN_AVX512_RUNTIME
static int _openqml_env_flag_enabled(const char *name)
{
    const char *val = getenv(name);
    return val && (val[0] == '1' || val[0] == 't' || val[0] == 'T' ||
                   val[0] == 'y' || val[0] == 'Y');
}
#endif

#if OPENQML_CAN_AVX2_RUNTIME
static int _openqml_has_avx2_fma(void)
{
    static int cached = -1;
    int val = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (val >= 0) {
        return val;
    }
    if (_openqml_env_flag_enabled("OPENQML_NO_SIMD")) {
        __atomic_store_n(&cached, 0, __ATOMIC_RELAXED);
        return 0;
    }
#if defined(__AVX2__)
    val = 1;
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    val = 0;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __cpuid_count(1, 0, eax, ebx, ecx, edx);
        if ((ecx & (1u << 27)) != 0 && (ecx & (1u << 12)) != 0) {
            uint32_t xcr0_lo = 0, xcr0_hi = 0;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            if ((xcr0_lo & 0x6u) == 0x6u) {
                __cpuid_count(7, 0, eax, ebx, ecx, edx);
                val = ((ebx & (1u << 5)) != 0) ? 1 : 0;
            }
        }
    }
#endif
    __atomic_store_n(&cached, val, __ATOMIC_RELAXED);
    return val;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static int _openqml_has_avx512(void)
{
    static int cached = -1;
    int val = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (val >= 0) {
        return val;
    }
    if (_openqml_env_flag_enabled("OPENQML_NO_SIMD") ||
        _openqml_env_flag_enabled("OPENQML_NO_AVX512")) {
        __atomic_store_n(&cached, 0, __ATOMIC_RELAXED);
        return 0;
    }
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
    val = 1;
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    val = 0;
    if (__get_cpuid_max(0, NULL) >= 7) {
        __cpuid_count(1, 0, eax, ebx, ecx, edx);
        if ((ecx & (1u << 27)) != 0 && (ecx & (1u << 12)) != 0) {
            uint32_t xcr0_lo = 0, xcr0_hi = 0;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            if ((xcr0_lo & 0xE6u) == 0xE6u) {
                __cpuid_count(7, 0, eax, ebx, ecx, edx);
                const unsigned int req_ebx = (1u << 16) | (1u << 17) | (1u << 31);
                val = ((ebx & req_ebx) == req_ebx) ? 1 : 0;
            }
        }
    }
#endif
    __atomic_store_n(&cached, val, __ATOMIC_RELAXED);
    return val;
}
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#define OMP_WIDTH_THRESHOLD 4096u
#define OMP_TOTAL_THRESHOLD 8192u
#define OMP_TAPE_THRESHOLD 4096u
#define OMP_2Q_TOTAL_THRESHOLD 4096u
#define OMP_3Q_TOTAL_THRESHOLD 2048u
#define OMP_4Q_TOTAL_THRESHOLD 1024u
#define OMP_DIAG_TOTAL_THRESHOLD 8192u
#define OMP_Z_TOTAL_THRESHOLD 8192u
#define SIMD_OMP_CHUNK 512u

static inline int should_par_rows(size_t rows, size_t width, size_t total_threshold)
{
    if (rows < 2 || width == 0) {
        return 0;
    }
    if (width < total_threshold && rows < (total_threshold + width - 1u) / width) {
        return 0;
    }
    return (rows >= 4) || (width >= (total_threshold >> 1));
}

typedef struct {
    double real;
    double imag;
} Complex;

static inline Complex load_complex(const char *data, size_t index)
{
    Complex value;
    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static inline void store_complex(char *data, size_t index, Complex value)
{
    memcpy(data + index * sizeof(value), &value, sizeof(value));
}

static inline double load_double(const char *data, size_t index)
{
    double value;
    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static inline void store_double(char *data, size_t index, double value)
{
    memcpy(data + index * sizeof(value), &value, sizeof(value));
}

static inline uint64_t load_u64(const char *data, size_t index)
{
    uint64_t value;
    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static inline uint32_t load_u32(const char *data, size_t index)
{
    uint32_t value;
    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
}

static inline Complex multiply(Complex a, Complex b)
{
    Complex result = {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
    return result;
}

static inline Complex add(Complex a, Complex b)
{
    Complex result = {a.real + b.real, a.imag + b.imag};
    return result;
}

#if OPENQML_CAN_AVX2_RUNTIME
static inline OPENQML_AVX2_TARGET __m256d avx2_cmul(__m256d z, __m256d z_swap, __m256d mr, __m256d mi)
{
    return _mm256_addsub_pd(_mm256_mul_pd(z, mr), _mm256_mul_pd(z_swap, mi));
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
static inline float64x2_t neon_cmul(
    float64x2_t z, float64x2_t z_swap, float64x2_t mr, float64x2_t mi_signed
)
{
    return vaddq_f64(vmulq_f64(z, mr), vmulq_f64(z_swap, mi_signed));
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static inline OPENQML_AVX512_TARGET __m512d avx512_cmul(__m512d z, __m512d z_swap, __m512d mr, __m512d mi)
{
    return _mm512_fmaddsub_pd(z, mr, _mm512_mul_pd(z_swap, mi));
}
#endif

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_negate_complex_range(char *dst, size_t count)
{
    size_t i = 0;
    const __m256d vsign = _mm256_set1_pd(-0.0);
    double *p = (double *)(void *)dst;
    for (; i + 4 <= count; i += 4, p += 8) {
        _mm256_storeu_pd(p, _mm256_xor_pd(_mm256_loadu_pd(p), vsign));
        _mm256_storeu_pd(p + 4, _mm256_xor_pd(_mm256_loadu_pd(p + 4), vsign));
    }
    for (; i + 2 <= count; i += 2, p += 4) {
        _mm256_storeu_pd(p, _mm256_xor_pd(_mm256_loadu_pd(p), vsign));
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_negate_complex_range(char *dst, size_t count)
{
    size_t i = 0;
    const __m512d vsign = _mm512_set1_pd(-0.0);
    double *p = (double *)(void *)dst;
    for (; i + 8 <= count; i += 8, p += 16) {
        _mm512_storeu_pd(p, _mm512_xor_pd(_mm512_loadu_pd(p), vsign));
        _mm512_storeu_pd(p + 8, _mm512_xor_pd(_mm512_loadu_pd(p + 8), vsign));
    }
    for (; i + 4 <= count; i += 4, p += 8) {
        _mm512_storeu_pd(p, _mm512_xor_pd(_mm512_loadu_pd(p), vsign));
    }
    return i;
}
#endif

static inline void simd_negate_complex_range(char *dst, size_t count)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && count >= 4 && (((uintptr_t)dst & 7u) == 0u)) {
        i = avx512_negate_complex_range(dst, count);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && count >= 2 && (((uintptr_t)dst & 7u) == 0u)) {
        i = avx2_negate_complex_range(dst, count);
    }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (count >= 1 && (((uintptr_t)dst & 7u) == 0u)) {
        double *p = (double *)(void *)dst;
        for (; i < count; i++, p += 2) {
            vst1q_f64(p, vnegq_f64(vld1q_f64(p)));
        }
    }
#endif
    for (; i < count; i++) {
        Complex v = load_complex(dst, i);
        v.real = -v.real;
        v.imag = -v.imag;
        store_complex(dst, i, v);
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_scale_complex_range(
    const char *src, char *dst, size_t count, Complex factor
)
{
    size_t i = 0;
    const __m256d fr = _mm256_set1_pd(factor.real);
    const __m256d fi = _mm256_set1_pd(factor.imag);
    const double *sp = (const double *)(const void *)src;
    double *dp = (double *)(void *)dst;
    for (; i + 4 <= count; i += 4, sp += 8, dp += 8) {
        __m256d v0 = _mm256_loadu_pd(sp);
        __m256d v1 = _mm256_loadu_pd(sp + 4);
        __m256d v0_swap = _mm256_permute_pd(v0, 0x5);
        __m256d v1_swap = _mm256_permute_pd(v1, 0x5);
        _mm256_storeu_pd(dp, avx2_cmul(v0, v0_swap, fr, fi));
        _mm256_storeu_pd(dp + 4, avx2_cmul(v1, v1_swap, fr, fi));
    }
    for (; i + 2 <= count; i += 2, sp += 4, dp += 4) {
        __m256d v = _mm256_loadu_pd(sp);
        __m256d v_swap = _mm256_permute_pd(v, 0x5);
        _mm256_storeu_pd(dp, avx2_cmul(v, v_swap, fr, fi));
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_scale_complex_range(
    const char *src, char *dst, size_t count, Complex factor
)
{
    size_t i = 0;
    const __m512d fr = _mm512_set1_pd(factor.real);
    const __m512d fi = _mm512_set1_pd(factor.imag);
    const double *sp = (const double *)(const void *)src;
    double *dp = (double *)(void *)dst;
    for (; i + 8 <= count; i += 8, sp += 16, dp += 16) {
        __m512d v0 = _mm512_loadu_pd(sp);
        __m512d v1 = _mm512_loadu_pd(sp + 8);
        __m512d v0_swap = _mm512_permute_pd(v0, 0x55);
        __m512d v1_swap = _mm512_permute_pd(v1, 0x55);
        _mm512_storeu_pd(dp, avx512_cmul(v0, v0_swap, fr, fi));
        _mm512_storeu_pd(dp + 8, avx512_cmul(v1, v1_swap, fr, fi));
    }
    for (; i + 4 <= count; i += 4, sp += 8, dp += 8) {
        __m512d v = _mm512_loadu_pd(sp);
        __m512d v_swap = _mm512_permute_pd(v, 0x55);
        _mm512_storeu_pd(dp, avx512_cmul(v, v_swap, fr, fi));
    }
    return i;
}
#endif

static inline void simd_scale_complex_range(
    const char *src, char *dst, size_t count, Complex factor
)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && count >= 4 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        i = avx512_scale_complex_range(src, dst, count, factor);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && count >= 2 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        i = avx2_scale_complex_range(src, dst, count, factor);
    }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (count >= 1 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        const float64x2_t fr = vdupq_n_f64(factor.real);
        const double fi_arr[2] = {-factor.imag, factor.imag};
        const float64x2_t fi_s = vld1q_f64(fi_arr);
        const double *sp = (const double *)(const void *)src;
        double *dp = (double *)(void *)dst;
        for (; i < count; i++, sp += 2, dp += 2) {
            float64x2_t v = vld1q_f64(sp);
            float64x2_t v_swap = vextq_f64(v, v, 1);
            vst1q_f64(dp, neon_cmul(v, v_swap, fr, fi_s));
        }
    }
#endif
    for (; i < count; i++) {
        store_complex(dst, i, multiply(factor, load_complex(src, i)));
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_apply_1q_range(
    const char *src0, const char *src1, char *dst0, char *dst1,
    size_t count, const Complex m[4]
)
{
    size_t i = 0;
    const __m256d m0r = _mm256_set1_pd(m[0].real), m0i = _mm256_set1_pd(m[0].imag);
    const __m256d m1r = _mm256_set1_pd(m[1].real), m1i = _mm256_set1_pd(m[1].imag);
    const __m256d m2r = _mm256_set1_pd(m[2].real), m2i = _mm256_set1_pd(m[2].imag);
    const __m256d m3r = _mm256_set1_pd(m[3].real), m3i = _mm256_set1_pd(m[3].imag);
    const double *s0 = (const double *)(const void *)src0;
    const double *s1 = (const double *)(const void *)src1;
    double *d0 = (double *)(void *)dst0;
    double *d1 = (double *)(void *)dst1;
    for (; i + 2 <= count; i += 2, s0 += 4, s1 += 4, d0 += 4, d1 += 4) {
        __m256d a = _mm256_loadu_pd(s0);
        __m256d b = _mm256_loadu_pd(s1);
        __m256d a_swap = _mm256_permute_pd(a, 0x5);
        __m256d b_swap = _mm256_permute_pd(b, 0x5);
        __m256d o0 = _mm256_add_pd(avx2_cmul(a, a_swap, m0r, m0i), avx2_cmul(b, b_swap, m1r, m1i));
        __m256d o1 = _mm256_add_pd(avx2_cmul(a, a_swap, m2r, m2i), avx2_cmul(b, b_swap, m3r, m3i));
        _mm256_storeu_pd(d0, o0);
        _mm256_storeu_pd(d1, o1);
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_apply_1q_range(
    const char *src0, const char *src1, char *dst0, char *dst1,
    size_t count, const Complex m[4]
)
{
    size_t i = 0;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    const __m512d m0r = _mm512_set1_pd(m[0].real);
    const __m512d m1r = _mm512_set1_pd(m[1].real);
    const __m512d m2r = _mm512_set1_pd(m[2].real);
    const __m512d m3r = _mm512_set1_pd(m[3].real);
    const __m512d m0is = _mm512_mul_pd(_mm512_set1_pd(m[0].imag), sign_re);
    const __m512d m1is = _mm512_mul_pd(_mm512_set1_pd(m[1].imag), sign_re);
    const __m512d m2is = _mm512_mul_pd(_mm512_set1_pd(m[2].imag), sign_re);
    const __m512d m3is = _mm512_mul_pd(_mm512_set1_pd(m[3].imag), sign_re);
    const double *s0 = (const double *)(const void *)src0;
    const double *s1 = (const double *)(const void *)src1;
    double *d0 = (double *)(void *)dst0;
    double *d1 = (double *)(void *)dst1;
    for (; i + 4 <= count; i += 4, s0 += 8, s1 += 8, d0 += 8, d1 += 8) {
        __m512d a = _mm512_loadu_pd(s0);
        __m512d b = _mm512_loadu_pd(s1);
        __m512d a_sw = _mm512_permute_pd(a, 0x55);
        __m512d b_sw = _mm512_permute_pd(b, 0x55);
        __m512d o0 = _mm512_mul_pd(a, m0r);
        __m512d o1 = _mm512_mul_pd(a, m2r);
        o0 = _mm512_fmadd_pd(a_sw, m0is, o0);
        o1 = _mm512_fmadd_pd(a_sw, m2is, o1);
        o0 = _mm512_fmadd_pd(b, m1r, o0);
        o1 = _mm512_fmadd_pd(b, m3r, o1);
        o0 = _mm512_fmadd_pd(b_sw, m1is, o0);
        o1 = _mm512_fmadd_pd(b_sw, m3is, o1);
        _mm512_storeu_pd(d0, o0);
        _mm512_storeu_pd(d1, o1);
    }
    return i;
}
#endif

static inline void simd_apply_1q_range(
    const char *src0, const char *src1, char *dst0, char *dst1,
    size_t count, const Complex m[4]
)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && count >= 4 &&
        ((((uintptr_t)src0 | (uintptr_t)src1 | (uintptr_t)dst0 | (uintptr_t)dst1) & 7u) == 0u)) {
        i = avx512_apply_1q_range(src0, src1, dst0, dst1, count, m);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && count >= 2 &&
        ((((uintptr_t)src0 | (uintptr_t)src1 | (uintptr_t)dst0 | (uintptr_t)dst1) & 7u) == 0u)) {
        i = avx2_apply_1q_range(src0, src1, dst0, dst1, count, m);
    }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (count >= 1 &&
        ((((uintptr_t)src0 | (uintptr_t)src1 | (uintptr_t)dst0 | (uintptr_t)dst1) & 7u) == 0u)) {
        const float64x2_t m0r = vdupq_n_f64(m[0].real), m1r = vdupq_n_f64(m[1].real);
        const float64x2_t m2r = vdupq_n_f64(m[2].real), m3r = vdupq_n_f64(m[3].real);
        const double m0ia[2] = {-m[0].imag, m[0].imag}, m1ia[2] = {-m[1].imag, m[1].imag};
        const double m2ia[2] = {-m[2].imag, m[2].imag}, m3ia[2] = {-m[3].imag, m[3].imag};
        const float64x2_t m0i = vld1q_f64(m0ia), m1i = vld1q_f64(m1ia);
        const float64x2_t m2i = vld1q_f64(m2ia), m3i = vld1q_f64(m3ia);
        const double *s0 = (const double *)(const void *)src0;
        const double *s1 = (const double *)(const void *)src1;
        double *d0 = (double *)(void *)dst0;
        double *d1 = (double *)(void *)dst1;
        for (; i < count; i++, s0 += 2, s1 += 2, d0 += 2, d1 += 2) {
            float64x2_t a = vld1q_f64(s0);
            float64x2_t b = vld1q_f64(s1);
            float64x2_t a_swap = vextq_f64(a, a, 1);
            float64x2_t b_swap = vextq_f64(b, b, 1);
            vst1q_f64(d0, vaddq_f64(neon_cmul(a, a_swap, m0r, m0i), neon_cmul(b, b_swap, m1r, m1i)));
            vst1q_f64(d1, vaddq_f64(neon_cmul(a, a_swap, m2r, m2i), neon_cmul(b, b_swap, m3r, m3i)));
        }
    }
#endif
    for (; i < count; i++) {
        Complex a = load_complex(src0, i);
        Complex b = load_complex(src1, i);
        store_complex(dst0, i, add(multiply(m[0], a), multiply(m[1], b)));
        store_complex(dst1, i, add(multiply(m[2], a), multiply(m[3], b)));
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_apply_1q_lsb_range(
    const char *src, char *dst, size_t n_pairs, const Complex m[4]
)
{
    size_t i = 0;
    const __m256d m0r = _mm256_set1_pd(m[0].real), m0i = _mm256_set1_pd(m[0].imag);
    const __m256d m1r = _mm256_set1_pd(m[1].real), m1i = _mm256_set1_pd(m[1].imag);
    const __m256d m2r = _mm256_set1_pd(m[2].real), m2i = _mm256_set1_pd(m[2].imag);
    const __m256d m3r = _mm256_set1_pd(m[3].real), m3i = _mm256_set1_pd(m[3].imag);
    const double *sp = (const double *)(const void *)src;
    double *dp = (double *)(void *)dst;
    for (; i + 2 <= n_pairs; i += 2, sp += 8, dp += 8) {
        __m256d z0 = _mm256_loadu_pd(sp);
        __m256d z1 = _mm256_loadu_pd(sp + 4);
        __m256d a = _mm256_permute2f128_pd(z0, z1, 0x20);
        __m256d b = _mm256_permute2f128_pd(z0, z1, 0x31);
        __m256d a_swap = _mm256_permute_pd(a, 0x5);
        __m256d b_swap = _mm256_permute_pd(b, 0x5);
        __m256d o0 = _mm256_add_pd(avx2_cmul(a, a_swap, m0r, m0i), avx2_cmul(b, b_swap, m1r, m1i));
        __m256d o1 = _mm256_add_pd(avx2_cmul(a, a_swap, m2r, m2i), avx2_cmul(b, b_swap, m3r, m3i));
        _mm256_storeu_pd(dp, _mm256_permute2f128_pd(o0, o1, 0x20));
        _mm256_storeu_pd(dp + 4, _mm256_permute2f128_pd(o0, o1, 0x31));
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_apply_1q_lsb_range(
    const char *src, char *dst, size_t n_pairs, const Complex m[4]
)
{
    size_t i = 0;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    const __m512d m0r = _mm512_set1_pd(m[0].real);
    const __m512d m1r = _mm512_set1_pd(m[1].real);
    const __m512d m2r = _mm512_set1_pd(m[2].real);
    const __m512d m3r = _mm512_set1_pd(m[3].real);
    const __m512d m0is = _mm512_mul_pd(_mm512_set1_pd(m[0].imag), sign_re);
    const __m512d m1is = _mm512_mul_pd(_mm512_set1_pd(m[1].imag), sign_re);
    const __m512d m2is = _mm512_mul_pd(_mm512_set1_pd(m[2].imag), sign_re);
    const __m512d m3is = _mm512_mul_pd(_mm512_set1_pd(m[3].imag), sign_re);
    const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    const double *sp = (const double *)(const void *)src;
    double *dp = (double *)(void *)dst;
    for (; i + 4 <= n_pairs; i += 4, sp += 16, dp += 16) {
        __m512d z0 = _mm512_loadu_pd(sp);
        __m512d z1 = _mm512_loadu_pd(sp + 8);
        __m512d a = _mm512_shuffle_f64x2(z0, z1, 0x88);
        __m512d b = _mm512_shuffle_f64x2(z0, z1, 0xDD);
        __m512d a_sw = _mm512_permute_pd(a, 0x55);
        __m512d b_sw = _mm512_permute_pd(b, 0x55);
        __m512d o0 = _mm512_mul_pd(a, m0r);
        __m512d o1 = _mm512_mul_pd(a, m2r);
        o0 = _mm512_fmadd_pd(a_sw, m0is, o0);
        o1 = _mm512_fmadd_pd(a_sw, m2is, o1);
        o0 = _mm512_fmadd_pd(b, m1r, o0);
        o1 = _mm512_fmadd_pd(b, m3r, o1);
        o0 = _mm512_fmadd_pd(b_sw, m1is, o0);
        o1 = _mm512_fmadd_pd(b_sw, m3is, o1);
        _mm512_storeu_pd(dp, _mm512_permutex2var_pd(o0, idx_lo, o1));
        _mm512_storeu_pd(dp + 8, _mm512_permutex2var_pd(o0, idx_hi, o1));
    }
    return i;
}
#endif

static inline void simd_apply_1q_lsb_range(
    const char *src, char *dst, size_t n_pairs, const Complex m[4]
)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && n_pairs >= 4 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        i = avx512_apply_1q_lsb_range(src, dst, n_pairs, m);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && n_pairs >= 2 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        i = avx2_apply_1q_lsb_range(src, dst, n_pairs, m);
    }
#endif
    for (; i < n_pairs; i++) {
        Complex a = load_complex(src, 2 * i);
        Complex b = load_complex(src, 2 * i + 1);
        store_complex(dst, 2 * i, add(multiply(m[0], a), multiply(m[1], b)));
        store_complex(dst, 2 * i + 1, add(multiply(m[2], a), multiply(m[3], b)));
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_apply_2q_range_hoisted(
    const char *s0, const char *s1, const char *s2, const char *s3,
    char *p0, char *p1, char *p2, char *p3,
    size_t count, const Complex m[16]
)
{
    size_t i = 0;
    const double *r0 = (const double *)(const void *)s0;
    const double *r1 = (const double *)(const void *)s1;
    const double *r2 = (const double *)(const void *)s2;
    const double *r3 = (const double *)(const void *)s3;
    double *d0 = (double *)(void *)p0;
    double *d1 = (double *)(void *)p1;
    double *d2 = (double *)(void *)p2;
    double *d3 = (double *)(void *)p3;
    for (; i + 2 <= count; i += 2, r0 += 4, r1 += 4, r2 += 4, r3 += 4,
         d0 += 4, d1 += 4, d2 += 4, d3 += 4) {
        __m256d a = _mm256_loadu_pd(r0);
        __m256d b = _mm256_loadu_pd(r1);
        __m256d c = _mm256_loadu_pd(r2);
        __m256d d = _mm256_loadu_pd(r3);

        __m256d a_swap = _mm256_permute_pd(a, 0x5);
        __m256d b_swap = _mm256_permute_pd(b, 0x5);
        __m256d c_swap = _mm256_permute_pd(c, 0x5);
        __m256d d_swap = _mm256_permute_pd(d, 0x5);

        __m256d out[4];
        for (size_t row = 0; row < 4; row++) {
            const Complex *mr = m + 4 * row;
            __m256d t0 = avx2_cmul(a, a_swap, _mm256_set1_pd(mr[0].real), _mm256_set1_pd(mr[0].imag));
            __m256d t1 = avx2_cmul(b, b_swap, _mm256_set1_pd(mr[1].real), _mm256_set1_pd(mr[1].imag));
            __m256d t2 = avx2_cmul(c, c_swap, _mm256_set1_pd(mr[2].real), _mm256_set1_pd(mr[2].imag));
            __m256d t3 = avx2_cmul(d, d_swap, _mm256_set1_pd(mr[3].real), _mm256_set1_pd(mr[3].imag));
            out[row] = _mm256_add_pd(_mm256_add_pd(t0, t1), _mm256_add_pd(t2, t3));
        }
        _mm256_storeu_pd(d0, out[0]);
        _mm256_storeu_pd(d1, out[1]);
        _mm256_storeu_pd(d2, out[2]);
        _mm256_storeu_pd(d3, out[3]);
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_apply_2q_range_hoisted(
    const char *s0, const char *s1, const char *s2, const char *s3,
    char *p0, char *p1, char *p2, char *p3,
    size_t count, const Complex m[16]
)
{
    size_t i = 0;
    const double *r0 = (const double *)(const void *)s0;
    const double *r1 = (const double *)(const void *)s1;
    const double *r2 = (const double *)(const void *)s2;
    const double *r3 = (const double *)(const void *)s3;
    double *d0 = (double *)(void *)p0;
    double *d1 = (double *)(void *)p1;
    double *d2 = (double *)(void *)p2;
    double *d3 = (double *)(void *)p3;

    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    __m512d mis[16];
    for (size_t k = 0; k < 16; k++) {
        mis[k] = _mm512_mul_pd(_mm512_set1_pd(m[k].imag), sign_re);
    }

    for (; i + 4 <= count; i += 4, r0 += 8, r1 += 8, r2 += 8, r3 += 8,
         d0 += 8, d1 += 8, d2 += 8, d3 += 8) {
        __m512d a = _mm512_loadu_pd(r0);
        __m512d b = _mm512_loadu_pd(r1);
        __m512d c = _mm512_loadu_pd(r2);
        __m512d d = _mm512_loadu_pd(r3);

        __m512d a_sw = _mm512_permute_pd(a, 0x55);
        __m512d b_sw = _mm512_permute_pd(b, 0x55);
        __m512d c_sw = _mm512_permute_pd(c, 0x55);
        __m512d d_sw = _mm512_permute_pd(d, 0x55);

        __m512d o0 = _mm512_mul_pd(a, _mm512_set1_pd(m[0].real));
        __m512d o1 = _mm512_mul_pd(a, _mm512_set1_pd(m[4].real));
        __m512d o2 = _mm512_mul_pd(a, _mm512_set1_pd(m[8].real));
        __m512d o3 = _mm512_mul_pd(a, _mm512_set1_pd(m[12].real));

        o0 = _mm512_fmadd_pd(a_sw, mis[0], o0);
        o1 = _mm512_fmadd_pd(a_sw, mis[4], o1);
        o2 = _mm512_fmadd_pd(a_sw, mis[8], o2);
        o3 = _mm512_fmadd_pd(a_sw, mis[12], o3);

        o0 = _mm512_fmadd_pd(b, _mm512_set1_pd(m[1].real), o0);
        o1 = _mm512_fmadd_pd(b, _mm512_set1_pd(m[5].real), o1);
        o2 = _mm512_fmadd_pd(b, _mm512_set1_pd(m[9].real), o2);
        o3 = _mm512_fmadd_pd(b, _mm512_set1_pd(m[13].real), o3);

        o0 = _mm512_fmadd_pd(b_sw, mis[1], o0);
        o1 = _mm512_fmadd_pd(b_sw, mis[5], o1);
        o2 = _mm512_fmadd_pd(b_sw, mis[9], o2);
        o3 = _mm512_fmadd_pd(b_sw, mis[13], o3);

        o0 = _mm512_fmadd_pd(c, _mm512_set1_pd(m[2].real), o0);
        o1 = _mm512_fmadd_pd(c, _mm512_set1_pd(m[6].real), o1);
        o2 = _mm512_fmadd_pd(c, _mm512_set1_pd(m[10].real), o2);
        o3 = _mm512_fmadd_pd(c, _mm512_set1_pd(m[14].real), o3);

        o0 = _mm512_fmadd_pd(c_sw, mis[2], o0);
        o1 = _mm512_fmadd_pd(c_sw, mis[6], o1);
        o2 = _mm512_fmadd_pd(c_sw, mis[10], o2);
        o3 = _mm512_fmadd_pd(c_sw, mis[14], o3);

        o0 = _mm512_fmadd_pd(d, _mm512_set1_pd(m[3].real), o0);
        o1 = _mm512_fmadd_pd(d, _mm512_set1_pd(m[7].real), o1);
        o2 = _mm512_fmadd_pd(d, _mm512_set1_pd(m[11].real), o2);
        o3 = _mm512_fmadd_pd(d, _mm512_set1_pd(m[15].real), o3);

        o0 = _mm512_fmadd_pd(d_sw, mis[3], o0);
        o1 = _mm512_fmadd_pd(d_sw, mis[7], o1);
        o2 = _mm512_fmadd_pd(d_sw, mis[11], o2);
        o3 = _mm512_fmadd_pd(d_sw, mis[15], o3);

        _mm512_storeu_pd(d0, o0);
        _mm512_storeu_pd(d1, o1);
        _mm512_storeu_pd(d2, o2);
        _mm512_storeu_pd(d3, o3);
    }
    return i;
}
#endif

static inline void simd_apply_2q_range_hoisted(
    const char *s0, const char *s1, const char *s2, const char *s3,
    char *p0, char *p1, char *p2, char *p3,
    size_t count, const Complex m[16]
)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && count >= 4 &&
        ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)s2 | (uintptr_t)s3 |
           (uintptr_t)p0 | (uintptr_t)p1 | (uintptr_t)p2 | (uintptr_t)p3) & 7u) == 0u)) {
        i = avx512_apply_2q_range_hoisted(s0, s1, s2, s3, p0, p1, p2, p3, count, m);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && count >= 2 &&
        ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)s2 | (uintptr_t)s3 |
           (uintptr_t)p0 | (uintptr_t)p1 | (uintptr_t)p2 | (uintptr_t)p3) & 7u) == 0u)) {
        i = avx2_apply_2q_range_hoisted(s0, s1, s2, s3, p0, p1, p2, p3, count, m);
    }
#endif
    for (; i < count; i++) {
        Complex a = load_complex(s0, i);
        Complex b = load_complex(s1, i);
        Complex c = load_complex(s2, i);
        Complex d = load_complex(s3, i);
        Complex out0 = add(add(multiply(m[0], a), multiply(m[1], b)),
                           add(multiply(m[2], c), multiply(m[3], d)));
        Complex out1 = add(add(multiply(m[4], a), multiply(m[5], b)),
                           add(multiply(m[6], c), multiply(m[7], d)));
        Complex out2 = add(add(multiply(m[8], a), multiply(m[9], b)),
                           add(multiply(m[10], c), multiply(m[11], d)));
        Complex out3 = add(add(multiply(m[12], a), multiply(m[13], b)),
                           add(multiply(m[14], c), multiply(m[15], d)));
        store_complex(p0, i, out0);
        store_complex(p1, i, out1);
        store_complex(p2, i, out2);
        store_complex(p3, i, out3);
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_probabilities_range(const char *src, char *dst, size_t count)
{
    size_t i = 0;
    const double *sp = (const double *)(const void *)src;
    double *dp = (double *)(void *)dst;
    for (; i + 4 <= count; i += 4, sp += 8, dp += 4) {
        __m256d v0 = _mm256_loadu_pd(sp);
        __m256d v1 = _mm256_loadu_pd(sp + 4);
        __m256d sq0 = _mm256_mul_pd(v0, v0);
        __m256d sq1 = _mm256_mul_pd(v1, v1);
        __m256d h = _mm256_hadd_pd(sq0, sq1);
        __m256d p = _mm256_permute4x64_pd(h, 0xD8);
        _mm256_storeu_pd(dp, p);
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_probabilities_range(const char *src, char *dst, size_t count)
{
    size_t i = 0;
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    const double *sp = (const double *)(const void *)src;
    double *dp = (double *)(void *)dst;
    for (; i + 8 <= count; i += 8, sp += 16, dp += 8) {
        __m512d v0 = _mm512_loadu_pd(sp);
        __m512d v1 = _mm512_loadu_pd(sp + 8);
        __m512d sq0 = _mm512_mul_pd(v0, v0);
        __m512d sq1 = _mm512_mul_pd(v1, v1);
        __m512d re_sq = _mm512_permutex2var_pd(sq0, idx_re, sq1);
        __m512d im_sq = _mm512_permutex2var_pd(sq0, idx_im, sq1);
        _mm512_storeu_pd(dp, _mm512_add_pd(re_sq, im_sq));
    }
    return i;
}
#endif

static inline void simd_probabilities_range(const char *src, char *dst, size_t count)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && count >= 8 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        i = avx512_probabilities_range(src, dst, count);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && count >= 4 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        i = avx2_probabilities_range(src, dst, count);
    }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (count >= 2 && ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u)) {
        const double *sp = (const double *)(const void *)src;
        double *dp = (double *)(void *)dst;
        for (; i + 2 <= count; i += 2, sp += 4, dp += 2) {
            float64x2_t v0 = vld1q_f64(sp);
            float64x2_t v1 = vld1q_f64(sp + 2);
            float64x2_t sq0 = vmulq_f64(v0, v0);
            float64x2_t sq1 = vmulq_f64(v1, v1);
            vst1q_f64(dp, vpaddq_f64(sq0, sq1));
        }
    }
#endif
    for (; i < count; i++) {
        Complex v = load_complex(src, i);
        store_double(dst, i, v.real * v.real + v.imag * v.imag);
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET size_t avx2_diagonal_phase_range(
    char *state_ptr, const char *re_ptr, const char *im_ptr, size_t count
)
{
    size_t i = 0;
    double *sp = (double *)(void *)state_ptr;
    const double *rp = (const double *)(const void *)re_ptr;
    const double *ip = (const double *)(const void *)im_ptr;
    for (; i + 4 <= count; i += 4, sp += 8, rp += 4, ip += 4) {
        __m256d r4 = _mm256_loadu_pd(rp);
        __m256d i4 = _mm256_loadu_pd(ip);
        __m256d pr01 = _mm256_permute4x64_pd(r4, 0x50);
        __m256d pi01 = _mm256_permute4x64_pd(i4, 0x50);
        __m256d pr23 = _mm256_permute4x64_pd(r4, 0xFA);
        __m256d pi23 = _mm256_permute4x64_pd(i4, 0xFA);
        __m256d z01 = _mm256_loadu_pd(sp);
        __m256d z23 = _mm256_loadu_pd(sp + 4);
        __m256d z01_swap = _mm256_permute_pd(z01, 0x5);
        __m256d z23_swap = _mm256_permute_pd(z23, 0x5);
        _mm256_storeu_pd(sp, avx2_cmul(z01, z01_swap, pr01, pi01));
        _mm256_storeu_pd(sp + 4, avx2_cmul(z23, z23_swap, pr23, pi23));
    }
    for (; i + 2 <= count; i += 2, sp += 4, rp += 2, ip += 2) {
        __m128d pr2 = _mm_loadu_pd(rp);
        __m128d pi2 = _mm_loadu_pd(ip);
        __m256d pr_bcast = _mm256_permute4x64_pd(_mm256_castpd128_pd256(pr2), 0x50);
        __m256d pi_bcast = _mm256_permute4x64_pd(_mm256_castpd128_pd256(pi2), 0x50);
        __m256d z = _mm256_loadu_pd(sp);
        __m256d z_swap = _mm256_permute_pd(z, 0x5);
        _mm256_storeu_pd(sp, avx2_cmul(z, z_swap, pr_bcast, pi_bcast));
    }
    return i;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_diagonal_phase_range(
    char *state_ptr, const char *re_ptr, const char *im_ptr, size_t count
)
{
    size_t i = 0;
    const __m512i idx_lo = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i idx_hi = _mm512_set_epi64(7, 7, 6, 6, 5, 5, 4, 4);
    double *sp = (double *)(void *)state_ptr;
    const double *rp = (const double *)(const void *)re_ptr;
    const double *ip = (const double *)(const void *)im_ptr;
    for (; i + 8 <= count; i += 8, sp += 16, rp += 8, ip += 8) {
        __m512d r8 = _mm512_loadu_pd(rp);
        __m512d i8 = _mm512_loadu_pd(ip);
        __m512d pr0 = _mm512_permutexvar_pd(idx_lo, r8);
        __m512d pi0 = _mm512_permutexvar_pd(idx_lo, i8);
        __m512d pr1 = _mm512_permutexvar_pd(idx_hi, r8);
        __m512d pi1 = _mm512_permutexvar_pd(idx_hi, i8);
        __m512d z0 = _mm512_loadu_pd(sp);
        __m512d z1 = _mm512_loadu_pd(sp + 8);
        __m512d z0_sw = _mm512_permute_pd(z0, 0x55);
        __m512d z1_sw = _mm512_permute_pd(z1, 0x55);
        _mm512_storeu_pd(sp, avx512_cmul(z0, z0_sw, pr0, pi0));
        _mm512_storeu_pd(sp + 8, avx512_cmul(z1, z1_sw, pr1, pi1));
    }
    for (; i + 4 <= count; i += 4, sp += 8, rp += 4, ip += 4) {
        __m512d r4 = _mm512_castpd256_pd512(_mm256_loadu_pd(rp));
        __m512d i4 = _mm512_castpd256_pd512(_mm256_loadu_pd(ip));
        __m512d pr = _mm512_permutexvar_pd(idx_lo, r4);
        __m512d pi = _mm512_permutexvar_pd(idx_lo, i4);
        __m512d z = _mm512_loadu_pd(sp);
        __m512d z_sw = _mm512_permute_pd(z, 0x55);
        _mm512_storeu_pd(sp, avx512_cmul(z, z_sw, pr, pi));
    }
    return i;
}
#endif

static inline void simd_diagonal_phase_range(
    char *state_ptr, const char *re_ptr, const char *im_ptr, size_t count
)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && count >= 4 && ((((uintptr_t)state_ptr | (uintptr_t)re_ptr | (uintptr_t)im_ptr) & 7u) == 0u)) {
        i = avx512_diagonal_phase_range(state_ptr, re_ptr, im_ptr, count);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && count >= 2 && ((((uintptr_t)state_ptr | (uintptr_t)re_ptr | (uintptr_t)im_ptr) & 7u) == 0u)) {
        i = avx2_diagonal_phase_range(state_ptr, re_ptr, im_ptr, count);
    }
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
    if (count >= 1 && ((((uintptr_t)state_ptr | (uintptr_t)re_ptr | (uintptr_t)im_ptr) & 7u) == 0u)) {
        double *sp = (double *)(void *)state_ptr;
        const double *rp = (const double *)(const void *)re_ptr;
        const double *ip = (const double *)(const void *)im_ptr;
        for (; i < count; i++, sp += 2, rp += 1, ip += 1) {
            double pr = *rp;
            double pi = *ip;
            float64x2_t fr = vdupq_n_f64(pr);
            const double fi_arr[2] = {-pi, pi};
            float64x2_t fi_s = vld1q_f64(fi_arr);
            float64x2_t v = vld1q_f64(sp);
            float64x2_t v_swap = vextq_f64(v, v, 1);
            vst1q_f64(sp, neon_cmul(v, v_swap, fr, fi_s));
        }
    }
#endif
    for (; i < count; i++) {
        Complex v = load_complex(state_ptr, i);
        Complex p = {load_double(re_ptr, i), load_double(im_ptr, i)};
        store_complex(state_ptr, i, multiply(v, p));
    }
}

static inline uint32_t parity64(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)(__builtin_parityll(x));
#else
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    return (0x6996u >> (x & 15u)) & 1u;
#endif
}

static inline uint64_t highest_bit64(uint64_t x)
{
    uint64_t p = 1;
    while (x >>= 1) {
        p <<= 1;
    }
    return p;
}

static inline unsigned ctz_size(size_t x)
{
    unsigned c = 0;
    while ((x & 1u) == 0u) {
        x >>= 1;
        c++;
    }
    return c;
}

static inline void neumaier_add(double *sum, double *comp, double val)
{
    double t = *sum + val;
    if (fabs(*sum) >= fabs(val)) {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

static void apply_gate_row(
    const char *state, char *output, size_t width, size_t first, size_t second,
    const Complex *matrix, int allow_inner_omp
)
{
    const size_t dimension = second ? 4 : 2;
    const size_t offsets[4] = {0, second ? second : first, first, first | second};
    const size_t low = second && second < first ? second : first;
    const size_t high = second > first ? second : first;
    const size_t interior = second ? high / 2 : low;
    int columns[4] = {-1, -1, -1, -1};
    int sparse = 1;
    for (size_t row = 0; row < dimension; row++) {
        for (size_t column = 0; column < dimension; column++) {
            Complex value = matrix[row * dimension + column];
            if (value.real == 0 && value.imag == 0) {
                continue;
            }
            if (columns[row] >= 0) {
                sparse = 0;
            }
            columns[row] = (int)column;
        }
        if (columns[row] < 0) {
            sparse = 0;
        }
    }

    if (!sparse && dimension == 2 && low == 1) {
        const size_t n_pairs = width >> 1;
#ifdef _OPENMP
        if (allow_inner_omp && width >= OMP_WIDTH_THRESHOLD) {
            const size_t n_chunks = (n_pairs + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
            #pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                size_t len = (n_pairs - off < SIMD_OMP_CHUNK) ? (n_pairs - off) : SIMD_OMP_CHUNK;
                simd_apply_1q_lsb_range(
                    state + (off * 2u) * sizeof(Complex),
                    output + (off * 2u) * sizeof(Complex),
                    len, matrix
                );
            }
            return;
        }
#endif
        simd_apply_1q_lsb_range(state, output, n_pairs, matrix);
        return;
    }

    const size_t n_mid = second ? (interior / low) : 1;
    const unsigned mid_shift = ctz_size(n_mid);
    const size_t n_major = width / (2 * high);
    const size_t n_blocks = n_major * n_mid;
    const int par_blocks = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    (void)par_blocks;
    (void)par_inner;


#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_blocks)
#endif
    for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
        size_t major = ((size_t)blk >> mid_shift) * (2 * high);
        size_t middle = ((size_t)blk & (n_mid - 1)) * (2 * low);
        size_t base = major + middle;
        if (sparse) {
            for (size_t row = 0; row < dimension; row++) {
                size_t column = (size_t)columns[row];
                const char *source = state + (base + offsets[column]) * sizeof(Complex);
                char *target = output + (base + offsets[row]) * sizeof(Complex);
                Complex factor = matrix[row * dimension + column];
                if (factor.real == 1 && factor.imag == 0) {
                    memcpy(target, source, low * sizeof(Complex));
                } else {
#ifdef _OPENMP
                    if (par_inner) {
                        const size_t n_chunks = (low + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                        #pragma omp parallel for schedule(static)
                        for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                            size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                            size_t len = (low - off < SIMD_OMP_CHUNK) ? (low - off) : SIMD_OMP_CHUNK;
                            simd_scale_complex_range(
                                source + off * sizeof(Complex),
                                target + off * sizeof(Complex),
                                len, factor
                            );
                        }
                    } else
#endif
                    {
                        simd_scale_complex_range(source, target, low, factor);
                    }
                }
            }
        } else if (dimension == 2) {
#ifdef _OPENMP
            if (par_inner) {
                const size_t n_chunks = (low + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t len = (low - off < SIMD_OMP_CHUNK) ? (low - off) : SIMD_OMP_CHUNK;
                    simd_apply_1q_range(
                        state + (base + off) * sizeof(Complex),
                        state + (base + first + off) * sizeof(Complex),
                        output + (base + off) * sizeof(Complex),
                        output + (base + first + off) * sizeof(Complex),
                        len, matrix
                    );
                }
            } else
#endif
            {
                simd_apply_1q_range(
                    state + base * sizeof(Complex),
                    state + (base + first) * sizeof(Complex),
                    output + base * sizeof(Complex),
                    output + (base + first) * sizeof(Complex),
                    low, matrix
                );
            }
        } else {
#ifdef _OPENMP
            if (par_inner) {
                const size_t n_chunks = (low + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t len = (low - off < SIMD_OMP_CHUNK) ? (low - off) : SIMD_OMP_CHUNK;
                    simd_apply_2q_range_hoisted(
                        state + (base + offsets[0] + off) * sizeof(Complex),
                        state + (base + offsets[1] + off) * sizeof(Complex),
                        state + (base + offsets[2] + off) * sizeof(Complex),
                        state + (base + offsets[3] + off) * sizeof(Complex),
                        output + (base + offsets[0] + off) * sizeof(Complex),
                        output + (base + offsets[1] + off) * sizeof(Complex),
                        output + (base + offsets[2] + off) * sizeof(Complex),
                        output + (base + offsets[3] + off) * sizeof(Complex),
                        len, matrix
                    );
                }
            } else
#endif
            {
                simd_apply_2q_range_hoisted(
                    state + (base + offsets[0]) * sizeof(Complex),
                    state + (base + offsets[1]) * sizeof(Complex),
                    state + (base + offsets[2]) * sizeof(Complex),
                    state + (base + offsets[3]) * sizeof(Complex),
                    output + (base + offsets[0]) * sizeof(Complex),
                    output + (base + offsets[1]) * sizeof(Complex),
                    output + (base + offsets[2]) * sizeof(Complex),
                    output + (base + offsets[3]) * sizeof(Complex),
                    low, matrix
                );
            }
        }
    }
}


#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET inline __m512d avx512_pack4_c128(
    const double *p0, const double *p1, const double *p2, const double *p3
)
{
    __m256d lo = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(p0)), _mm_loadu_pd(p1), 1);
    __m256d hi = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(p2)), _mm_loadu_pd(p3), 1);
    return _mm512_insertf64x4(_mm512_castpd256_pd512(lo), hi, 1);
}

static OPENQML_AVX512_TARGET inline void avx512_unpack4_c128(
    __m512d v, double *p0, double *p1, double *p2, double *p3
)
{
    __m256d lo = _mm512_castpd512_pd256(v);
    __m256d hi = _mm512_extractf64x4_pd(v, 1);
    _mm_storeu_pd(p0, _mm256_castpd256_pd128(lo));
    _mm_storeu_pd(p1, _mm256_extractf128_pd(lo, 1));
    _mm_storeu_pd(p2, _mm256_castpd256_pd128(hi));
    _mm_storeu_pd(p3, _mm256_extractf128_pd(hi, 1));
}

static OPENQML_AVX512_TARGET inline __m512d avx512_pack2_c128x2(
    const double *p0, const double *p1
)
{
    return _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(p0)), _mm256_loadu_pd(p1), 1);
}

static OPENQML_AVX512_TARGET inline void avx512_unpack2_c128x2(
    __m512d v, double *p0, double *p1
)
{
    _mm256_storeu_pd(p0, _mm512_castpd512_pd256(v));
    _mm256_storeu_pd(p1, _mm512_extractf64x4_pd(v, 1));
}

static OPENQML_AVX512_TARGET void avx512_apply_2q_lo1_blocks(
    double *sp, size_t n_blocks, size_t n_mid, unsigned mid_shift,
    size_t high, size_t o1, size_t o2, size_t o3,
    const Complex *matrix, int par_blocks
)
{
    (void)par_blocks;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    __m512d mr[16], mis[16];
    for (int k = 0; k < 16; k++) {
        mr[k] = _mm512_set1_pd(matrix[k].real);
        mis[k] = _mm512_mul_pd(_mm512_set1_pd(matrix[k].imag), sign_re);
    }
    const size_t n_groups = n_blocks >> 2;
    const size_t o1_2 = o1 * 2u, o2_2 = o2 * 2u, o3_2 = o3 * 2u;
#ifdef _OPENMP
    if (par_blocks == 2) {
        #pragma omp for schedule(static)
        for (int64_t g = 0; g < (int64_t)n_groups; g++) {
            size_t b0 = (size_t)g << 2;
            size_t base[4];
            for (size_t t = 0; t < 4; t++) {
                size_t bk = b0 + t;
                size_t major = (bk >> mid_shift) * (2u * high);
                size_t middle = (bk & (n_mid - 1u)) * 2u;
                base[t] = (major + middle) * 2u;
            }
            __m128d a0 = _mm_loadu_pd(sp + base[0]), a1 = _mm_loadu_pd(sp + base[1]);
            __m128d a2 = _mm_loadu_pd(sp + base[2]), a3 = _mm_loadu_pd(sp + base[3]);
            __m512d s0 = _mm512_insertf64x2(_mm512_insertf64x2(_mm512_insertf64x2(_mm512_castpd128_pd512(a0), a1, 1), a2, 2), a3, 3);
            a0 = _mm_loadu_pd(sp + base[0] + o1_2); a1 = _mm_loadu_pd(sp + base[1] + o1_2);
            a2 = _mm_loadu_pd(sp + base[2] + o1_2); a3 = _mm_loadu_pd(sp + base[3] + o1_2);
            __m512d s1 = _mm512_insertf64x2(_mm512_insertf64x2(_mm512_insertf64x2(_mm512_castpd128_pd512(a0), a1, 1), a2, 2), a3, 3);
            a0 = _mm_loadu_pd(sp + base[0] + o2_2); a1 = _mm_loadu_pd(sp + base[1] + o2_2);
            a2 = _mm_loadu_pd(sp + base[2] + o2_2); a3 = _mm_loadu_pd(sp + base[3] + o2_2);
            __m512d s2 = _mm512_insertf64x2(_mm512_insertf64x2(_mm512_insertf64x2(_mm512_castpd128_pd512(a0), a1, 1), a2, 2), a3, 3);
            a0 = _mm_loadu_pd(sp + base[0] + o3_2); a1 = _mm_loadu_pd(sp + base[1] + o3_2);
            a2 = _mm_loadu_pd(sp + base[2] + o3_2); a3 = _mm_loadu_pd(sp + base[3] + o3_2);
            __m512d s3 = _mm512_insertf64x2(_mm512_insertf64x2(_mm512_insertf64x2(_mm512_castpd128_pd512(a0), a1, 1), a2, 2), a3, 3);
            __m512d s0_sw = _mm512_permute_pd(s0, 0x55), s1_sw = _mm512_permute_pd(s1, 0x55);
            __m512d s2_sw = _mm512_permute_pd(s2, 0x55), s3_sw = _mm512_permute_pd(s3, 0x55);
            __m512d o[4];
            for (int r = 0; r < 4; r++) {
                __m512d acc = _mm512_mul_pd(s0, mr[4*r]);
                acc = _mm512_fmadd_pd(s0_sw, mis[4*r], acc);
                acc = _mm512_fmadd_pd(s1, mr[4*r+1], acc);
                acc = _mm512_fmadd_pd(s1_sw, mis[4*r+1], acc);
                acc = _mm512_fmadd_pd(s2, mr[4*r+2], acc);
                acc = _mm512_fmadd_pd(s2_sw, mis[4*r+2], acc);
                acc = _mm512_fmadd_pd(s3, mr[4*r+3], acc);
                acc = _mm512_fmadd_pd(s3_sw, mis[4*r+3], acc);
                o[r] = acc;
            }
            const size_t offs[4] = {0u, o1_2, o2_2, o3_2};
            for (int r = 0; r < 4; r++) {
                _mm_storeu_pd(sp + base[0] + offs[r], _mm512_extractf64x2_pd(o[r], 0));
                _mm_storeu_pd(sp + base[1] + offs[r], _mm512_extractf64x2_pd(o[r], 1));
                _mm_storeu_pd(sp + base[2] + offs[r], _mm512_extractf64x2_pd(o[r], 2));
                _mm_storeu_pd(sp + base[3] + offs[r], _mm512_extractf64x2_pd(o[r], 3));
            }
        }
        return;
    }
    #pragma omp parallel for schedule(static) if(par_blocks == 1)
#endif
    for (int64_t g = 0; g < (int64_t)n_groups; g++) {
        size_t b0 = (size_t)g << 2;
        size_t base[4];
        for (size_t t = 0; t < 4; t++) {
            size_t bk = b0 + t;
            size_t major = (bk >> mid_shift) * (2u * high);
            size_t middle = (bk & (n_mid - 1u)) * 2u;
            base[t] = (major + middle) * 2u;
        }
        __m512d a = avx512_pack4_c128(sp + base[0], sp + base[1], sp + base[2], sp + base[3]);
        __m512d b = avx512_pack4_c128(sp + base[0] + o1_2, sp + base[1] + o1_2, sp + base[2] + o1_2, sp + base[3] + o1_2);
        __m512d c = avx512_pack4_c128(sp + base[0] + o2_2, sp + base[1] + o2_2, sp + base[2] + o2_2, sp + base[3] + o2_2);
        __m512d d = avx512_pack4_c128(sp + base[0] + o3_2, sp + base[1] + o3_2, sp + base[2] + o3_2, sp + base[3] + o3_2);
        __m512d as = _mm512_permute_pd(a, 0x55);
        __m512d bs = _mm512_permute_pd(b, 0x55);
        __m512d cs = _mm512_permute_pd(c, 0x55);
        __m512d ds = _mm512_permute_pd(d, 0x55);

        __m512d o_0 = _mm512_fmadd_pd(d, mr[3], _mm512_fmadd_pd(ds, mis[3],
                      _mm512_fmadd_pd(c, mr[2], _mm512_fmadd_pd(cs, mis[2],
                      _mm512_fmadd_pd(b, mr[1], _mm512_fmadd_pd(bs, mis[1],
                      _mm512_fmadd_pd(a, mr[0], _mm512_mul_pd(as, mis[0]))))))));
        __m512d o_1 = _mm512_fmadd_pd(d, mr[7], _mm512_fmadd_pd(ds, mis[7],
                      _mm512_fmadd_pd(c, mr[6], _mm512_fmadd_pd(cs, mis[6],
                      _mm512_fmadd_pd(b, mr[5], _mm512_fmadd_pd(bs, mis[5],
                      _mm512_fmadd_pd(a, mr[4], _mm512_mul_pd(as, mis[4]))))))));
        __m512d o_2 = _mm512_fmadd_pd(d, mr[11], _mm512_fmadd_pd(ds, mis[11],
                      _mm512_fmadd_pd(c, mr[10], _mm512_fmadd_pd(cs, mis[10],
                      _mm512_fmadd_pd(b, mr[9], _mm512_fmadd_pd(bs, mis[9],
                      _mm512_fmadd_pd(a, mr[8], _mm512_mul_pd(as, mis[8]))))))));
        __m512d o_3 = _mm512_fmadd_pd(d, mr[15], _mm512_fmadd_pd(ds, mis[15],
                      _mm512_fmadd_pd(c, mr[14], _mm512_fmadd_pd(cs, mis[14],
                      _mm512_fmadd_pd(b, mr[13], _mm512_fmadd_pd(bs, mis[13],
                      _mm512_fmadd_pd(a, mr[12], _mm512_mul_pd(as, mis[12]))))))));

        avx512_unpack4_c128(o_0, sp + base[0], sp + base[1], sp + base[2], sp + base[3]);
        avx512_unpack4_c128(o_1, sp + base[0] + o1_2, sp + base[1] + o1_2, sp + base[2] + o1_2, sp + base[3] + o1_2);
        avx512_unpack4_c128(o_2, sp + base[0] + o2_2, sp + base[1] + o2_2, sp + base[2] + o2_2, sp + base[3] + o2_2);
        avx512_unpack4_c128(o_3, sp + base[0] + o3_2, sp + base[1] + o3_2, sp + base[2] + o3_2, sp + base[3] + o3_2);
    }
}

static OPENQML_AVX512_TARGET void avx512_apply_2q_lo2_blocks(
    double *sp, size_t n_blocks, size_t n_mid, unsigned mid_shift,
    size_t high, size_t o1, size_t o2, size_t o3,
    const Complex *matrix, int par_blocks
)
{
    (void)par_blocks;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    __m512d mr[16], mis[16];
    for (int k = 0; k < 16; k++) {
        mr[k] = _mm512_set1_pd(matrix[k].real);
        mis[k] = _mm512_mul_pd(_mm512_set1_pd(matrix[k].imag), sign_re);
    }
    const size_t n_groups = n_blocks >> 1;
    const size_t o1_2 = o1 * 2u, o2_2 = o2 * 2u, o3_2 = o3 * 2u;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_blocks)
#endif
    for (int64_t g = 0; g < (int64_t)n_groups; g++) {
        size_t b0 = (size_t)g << 1;
        size_t base0 = (((b0 >> mid_shift) * (2u * high)) + ((b0 & (n_mid - 1u)) * 4u)) * 2u;
        size_t b1 = b0 + 1u;
        size_t base1 = (((b1 >> mid_shift) * (2u * high)) + ((b1 & (n_mid - 1u)) * 4u)) * 2u;
        __m512d a = avx512_pack2_c128x2(sp + base0, sp + base1);
        __m512d b = avx512_pack2_c128x2(sp + base0 + o1_2, sp + base1 + o1_2);
        __m512d c = avx512_pack2_c128x2(sp + base0 + o2_2, sp + base1 + o2_2);
        __m512d d = avx512_pack2_c128x2(sp + base0 + o3_2, sp + base1 + o3_2);
        __m512d as = _mm512_permute_pd(a, 0x55);
        __m512d bs = _mm512_permute_pd(b, 0x55);
        __m512d cs = _mm512_permute_pd(c, 0x55);
        __m512d ds = _mm512_permute_pd(d, 0x55);

        __m512d o_0 = _mm512_fmadd_pd(d, mr[3], _mm512_fmadd_pd(ds, mis[3],
                      _mm512_fmadd_pd(c, mr[2], _mm512_fmadd_pd(cs, mis[2],
                      _mm512_fmadd_pd(b, mr[1], _mm512_fmadd_pd(bs, mis[1],
                      _mm512_fmadd_pd(a, mr[0], _mm512_mul_pd(as, mis[0]))))))));
        __m512d o_1 = _mm512_fmadd_pd(d, mr[7], _mm512_fmadd_pd(ds, mis[7],
                      _mm512_fmadd_pd(c, mr[6], _mm512_fmadd_pd(cs, mis[6],
                      _mm512_fmadd_pd(b, mr[5], _mm512_fmadd_pd(bs, mis[5],
                      _mm512_fmadd_pd(a, mr[4], _mm512_mul_pd(as, mis[4]))))))));
        __m512d o_2 = _mm512_fmadd_pd(d, mr[11], _mm512_fmadd_pd(ds, mis[11],
                      _mm512_fmadd_pd(c, mr[10], _mm512_fmadd_pd(cs, mis[10],
                      _mm512_fmadd_pd(b, mr[9], _mm512_fmadd_pd(bs, mis[9],
                      _mm512_fmadd_pd(a, mr[8], _mm512_mul_pd(as, mis[8]))))))));
        __m512d o_3 = _mm512_fmadd_pd(d, mr[15], _mm512_fmadd_pd(ds, mis[15],
                      _mm512_fmadd_pd(c, mr[14], _mm512_fmadd_pd(cs, mis[14],
                      _mm512_fmadd_pd(b, mr[13], _mm512_fmadd_pd(bs, mis[13],
                      _mm512_fmadd_pd(a, mr[12], _mm512_mul_pd(as, mis[12]))))))));

        avx512_unpack2_c128x2(o_0, sp + base0, sp + base1);
        avx512_unpack2_c128x2(o_1, sp + base0 + o1_2, sp + base1 + o1_2);
        avx512_unpack2_c128x2(o_2, sp + base0 + o2_2, sp + base1 + o2_2);
        avx512_unpack2_c128x2(o_3, sp + base0 + o3_2, sp + base1 + o3_2);
    }
}
#endif

static void apply_2q_row(
    char *state, size_t width, size_t mask0, size_t mask1,
    const Complex *matrix, int allow_inner_omp
)
{
    const size_t offsets[4] = {0, mask1, mask0, mask0 | mask1};
    const size_t low = mask0 < mask1 ? mask0 : mask1;
    const size_t high = mask0 < mask1 ? mask1 : mask0;
    const size_t n_mid = high / (2 * low);
    const unsigned mid_shift = ctz_size(n_mid);
    const size_t n_major = width / (2 * high);
    const size_t n_blocks = n_major * n_mid;
    const int par_blocks = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    (void)par_blocks;
    (void)par_inner;

#if OPENQML_CAN_AVX512_RUNTIME
    if (low == 1 && _openqml_has_avx512() && n_blocks >= 4 && ((n_blocks & 3u) == 0u) &&
        (((uintptr_t)state & 7u) == 0u)) {
        avx512_apply_2q_lo1_blocks(
            (double *)(void *)state, n_blocks, n_mid, mid_shift,
            high, offsets[1], offsets[2], offsets[3], matrix, par_blocks
        );
        return;
    }
    if (low == 2 && _openqml_has_avx512() && n_blocks >= 2 && ((n_blocks & 1u) == 0u) &&
        (((uintptr_t)state & 7u) == 0u)) {
        avx512_apply_2q_lo2_blocks(
            (double *)(void *)state, n_blocks, n_mid, mid_shift,
            high, offsets[1], offsets[2], offsets[3], matrix, par_blocks
        );
        return;
    }
#endif

    if (low == 1) {
        const size_t o1 = offsets[1], o2 = offsets[2], o3 = offsets[3];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
            size_t major = ((size_t)blk >> mid_shift) * (2 * high);
            size_t middle = ((size_t)blk & (n_mid - 1)) * 2u;
            size_t base = major + middle;
            Complex a = load_complex(state, base);
            Complex b = load_complex(state, base + o1);
            Complex c = load_complex(state, base + o2);
            Complex d = load_complex(state, base + o3);
            Complex out0 = add(add(multiply(matrix[0], a), multiply(matrix[1], b)),
                               add(multiply(matrix[2], c), multiply(matrix[3], d)));
            Complex out1 = add(add(multiply(matrix[4], a), multiply(matrix[5], b)),
                               add(multiply(matrix[6], c), multiply(matrix[7], d)));
            Complex out2 = add(add(multiply(matrix[8], a), multiply(matrix[9], b)),
                               add(multiply(matrix[10], c), multiply(matrix[11], d)));
            Complex out3 = add(add(multiply(matrix[12], a), multiply(matrix[13], b)),
                               add(multiply(matrix[14], c), multiply(matrix[15], d)));
            store_complex(state, base, out0);
            store_complex(state, base + o1, out1);
            store_complex(state, base + o2, out2);
            store_complex(state, base + o3, out3);
        }
        return;
    }


#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_blocks)
#endif
    for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
        size_t major = ((size_t)blk >> mid_shift) * (2 * high);
        size_t middle = ((size_t)blk & (n_mid - 1)) * (2 * low);
        size_t base = major + middle;
        char *p0 = state + (base + offsets[0]) * sizeof(Complex);
        char *p1 = state + (base + offsets[1]) * sizeof(Complex);
        char *p2 = state + (base + offsets[2]) * sizeof(Complex);
        char *p3 = state + (base + offsets[3]) * sizeof(Complex);
#ifdef _OPENMP
        if (par_inner) {
            const size_t n_chunks = (low + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
            #pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                size_t len = (low - off < SIMD_OMP_CHUNK) ? (low - off) : SIMD_OMP_CHUNK;
                size_t byte_off = off * sizeof(Complex);
                simd_apply_2q_range_hoisted(
                    p0 + byte_off, p1 + byte_off, p2 + byte_off, p3 + byte_off,
                    p0 + byte_off, p1 + byte_off, p2 + byte_off, p3 + byte_off,
                    len, matrix
                );
            }
        } else
#endif
        {
            simd_apply_2q_range_hoisted(
                p0, p1, p2, p3, p0, p1, p2, p3, low, matrix
            );
        }
    }
}

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_apply_3q_range_hoisted(
    const char *state, char *output, size_t base,
    const size_t offsets[8], size_t i_start, size_t i_end,
    const Complex *matrix
)
{
    const double *src_base = (const double *)(const void *)state;
    double *dst_base = (double *)(void *)output;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    for (size_t i = i_start; i + 4 <= i_end; i += 4) {
        size_t idx = base + i;
        __m512d o0, o1, o2, o3, o4, o5, o6, o7;
        {
            __m512d vc = _mm512_loadu_pd(src_base + ((idx + offsets[0]) << 1));
            __m512d vs = _mm512_mul_pd(_mm512_permute_pd(vc, 0x55), sign_re);
            o0 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[0].imag),  _mm512_mul_pd(vc, _mm512_set1_pd(matrix[0].real)));
            o1 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[8].imag),  _mm512_mul_pd(vc, _mm512_set1_pd(matrix[8].real)));
            o2 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[16].imag), _mm512_mul_pd(vc, _mm512_set1_pd(matrix[16].real)));
            o3 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[24].imag), _mm512_mul_pd(vc, _mm512_set1_pd(matrix[24].real)));
            o4 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[32].imag), _mm512_mul_pd(vc, _mm512_set1_pd(matrix[32].real)));
            o5 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[40].imag), _mm512_mul_pd(vc, _mm512_set1_pd(matrix[40].real)));
            o6 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[48].imag), _mm512_mul_pd(vc, _mm512_set1_pd(matrix[48].real)));
            o7 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[56].imag), _mm512_mul_pd(vc, _mm512_set1_pd(matrix[56].real)));
        }
        for (size_t c = 1; c < 8; c++) {
            __m512d vc = _mm512_loadu_pd(src_base + ((idx + offsets[c]) << 1));
            __m512d vs = _mm512_mul_pd(_mm512_permute_pd(vc, 0x55), sign_re);
            o0 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[0  + c].real), o0);
            o0 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[0  + c].imag), o0);
            o1 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[8  + c].real), o1);
            o1 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[8  + c].imag), o1);
            o2 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[16 + c].real), o2);
            o2 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[16 + c].imag), o2);
            o3 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[24 + c].real), o3);
            o3 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[24 + c].imag), o3);
            o4 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[32 + c].real), o4);
            o4 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[32 + c].imag), o4);
            o5 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[40 + c].real), o5);
            o5 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[40 + c].imag), o5);
            o6 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[48 + c].real), o6);
            o6 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[48 + c].imag), o6);
            o7 = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[56 + c].real), o7);
            o7 = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[56 + c].imag), o7);
        }
        _mm512_storeu_pd(dst_base + ((idx + offsets[0]) << 1), o0);
        _mm512_storeu_pd(dst_base + ((idx + offsets[1]) << 1), o1);
        _mm512_storeu_pd(dst_base + ((idx + offsets[2]) << 1), o2);
        _mm512_storeu_pd(dst_base + ((idx + offsets[3]) << 1), o3);
        _mm512_storeu_pd(dst_base + ((idx + offsets[4]) << 1), o4);
        _mm512_storeu_pd(dst_base + ((idx + offsets[5]) << 1), o5);
        _mm512_storeu_pd(dst_base + ((idx + offsets[6]) << 1), o6);
        _mm512_storeu_pd(dst_base + ((idx + offsets[7]) << 1), o7);
    }
}

static OPENQML_AVX512_TARGET void avx512_apply_4q_range_hoisted(
    char *state, size_t base,
    const size_t offsets[16], size_t i_start, size_t i_end,
    const Complex *matrix
)
{
    double *ptr_base = (double *)(void *)state;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    for (size_t i = i_start; i + 4 <= i_end; i += 4) {
        size_t idx = base + i;
        __m512d o[16];
        {
            __m512d vc = _mm512_loadu_pd(ptr_base + ((idx + offsets[0]) << 1));
            __m512d vs = _mm512_mul_pd(_mm512_permute_pd(vc, 0x55), sign_re);
            for (size_t r = 0; r < 16; r++) {
                o[r] = _mm512_fmadd_pd(
                    vs, _mm512_set1_pd(matrix[16 * r].imag),
                    _mm512_mul_pd(vc, _mm512_set1_pd(matrix[16 * r].real))
                );
            }
        }
        for (size_t c = 1; c < 16; c++) {
            __m512d vc = _mm512_loadu_pd(ptr_base + ((idx + offsets[c]) << 1));
            __m512d vs = _mm512_mul_pd(_mm512_permute_pd(vc, 0x55), sign_re);
            for (size_t r = 0; r < 16; r++) {
                o[r] = _mm512_fmadd_pd(vc, _mm512_set1_pd(matrix[16 * r + c].real), o[r]);
                o[r] = _mm512_fmadd_pd(vs, _mm512_set1_pd(matrix[16 * r + c].imag), o[r]);
            }
        }
        for (size_t r = 0; r < 16; r++) {
            _mm512_storeu_pd(ptr_base + ((idx + offsets[r]) << 1), o[r]);
        }
    }
}
#endif


#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_apply_3q_lo_blocks(
    const char *state, char *output, size_t s0, size_t s1, size_t s2,
    size_t n_blocks, size_t n_lower, size_t n_upper,
    unsigned lower_shift, unsigned upper_shift,
    const size_t offsets[8], const Complex *matrix, int par_blocks
)
{
    (void)par_blocks;
    const double *src = (const double *)(const void *)state;
    double *dst = (double *)(void *)output;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    __m512d mr[64], mis[64];
    for (int k = 0; k < 64; k++) {
        mr[k] = _mm512_set1_pd(matrix[k].real);
        mis[k] = _mm512_mul_pd(_mm512_set1_pd(matrix[k].imag), sign_re);
    }
    size_t off2[8];
    for (int k = 0; k < 8; k++) {
        off2[k] = offsets[k] * 2u;
    }
    if (s0 == 1) {
        const size_t n_groups = n_blocks >> 2;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t g = 0; g < (int64_t)n_groups; g++) {
            size_t base[4];
            size_t b0 = (size_t)g << 2;
            for (size_t t = 0; t < 4; t++) {
                size_t b_u = b0 + t;
                size_t lower = (b_u & (n_lower - 1u)) * 2u;
                b_u >>= lower_shift;
                size_t upper = (b_u & (n_upper - 1u)) * (2u * s1);
                b_u >>= upper_shift;
                size_t major = b_u * (2u * s2);
                base[t] = (major + upper + lower) * 2u;
            }
            __m512d o[8];
            for (int r = 0; r < 8; r++) {
                o[r] = _mm512_setzero_pd();
            }
            for (int c = 0; c < 8; c++) {
                size_t oc = off2[c];
                __m512d vc = avx512_pack4_c128(
                    src + base[0] + oc, src + base[1] + oc,
                    src + base[2] + oc, src + base[3] + oc
                );
                __m512d vs = _mm512_permute_pd(vc, 0x55);
                for (int r = 0; r < 8; r++) {
                    int idx = 8 * r + c;
                    o[r] = _mm512_fmadd_pd(vc, mr[idx], _mm512_fmadd_pd(vs, mis[idx], o[r]));
                }
            }
            for (int r = 0; r < 8; r++) {
                size_t or_ = off2[r];
                avx512_unpack4_c128(
                    o[r], dst + base[0] + or_, dst + base[1] + or_,
                    dst + base[2] + or_, dst + base[3] + or_
                );
            }
        }
    } else {
        const size_t n_groups = n_blocks >> 1;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t g = 0; g < (int64_t)n_groups; g++) {
            size_t base[2];
            size_t b0 = (size_t)g << 1;
            for (size_t t = 0; t < 2; t++) {
                size_t b_u = b0 + t;
                size_t lower = (b_u & (n_lower - 1u)) * 4u;
                b_u >>= lower_shift;
                size_t upper = (b_u & (n_upper - 1u)) * (2u * s1);
                b_u >>= upper_shift;
                size_t major = b_u * (2u * s2);
                base[t] = (major + upper + lower) * 2u;
            }
            __m512d o[8];
            for (int r = 0; r < 8; r++) {
                o[r] = _mm512_setzero_pd();
            }
            for (int c = 0; c < 8; c++) {
                size_t oc = off2[c];
                __m512d vc = avx512_pack2_c128x2(src + base[0] + oc, src + base[1] + oc);
                __m512d vs = _mm512_permute_pd(vc, 0x55);
                for (int r = 0; r < 8; r++) {
                    int idx = 8 * r + c;
                    o[r] = _mm512_fmadd_pd(vc, mr[idx], _mm512_fmadd_pd(vs, mis[idx], o[r]));
                }
            }
            for (int r = 0; r < 8; r++) {
                size_t or_ = off2[r];
                avx512_unpack2_c128x2(o[r], dst + base[0] + or_, dst + base[1] + or_);
            }
        }
    }
}

static OPENQML_AVX512_TARGET void avx512_apply_4q_lo_blocks(
    char *state, size_t s0, size_t s1, size_t s2, size_t s3,
    size_t n_blocks, size_t n_b0, size_t n_b1, size_t n_b2,
    unsigned shift0, unsigned shift1, unsigned shift2,
    const size_t offsets[16], const Complex *matrix, int par_blocks
)
{
    (void)par_blocks;
    double *sp = (double *)(void *)state;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    __m512d mr[256], mis[256];
    for (int k = 0; k < 256; k++) {
        mr[k] = _mm512_set1_pd(matrix[k].real);
        mis[k] = _mm512_mul_pd(_mm512_set1_pd(matrix[k].imag), sign_re);
    }
    size_t off2[16];
    for (int k = 0; k < 16; k++) {
        off2[k] = offsets[k] * 2u;
    }
    if (s0 == 1) {
        const size_t n_groups = n_blocks >> 2;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t g = 0; g < (int64_t)n_groups; g++) {
            size_t base[4];
            size_t b0 = (size_t)g << 2;
            for (size_t t = 0; t < 4; t++) {
                size_t b_u = b0 + t;
                size_t off0 = (b_u & (n_b0 - 1u)) * 2u;
                b_u >>= shift0;
                size_t off1 = (b_u & (n_b1 - 1u)) * (2u * s1);
                b_u >>= shift1;
                size_t off2_v = (b_u & (n_b2 - 1u)) * (2u * s2);
                b_u >>= shift2;
                size_t off3 = b_u * (2u * s3);
                base[t] = (off3 + off2_v + off1 + off0) * 2u;
            }
            __m512d o[16];
            for (int r = 0; r < 16; r++) {
                o[r] = _mm512_setzero_pd();
            }
            for (int c = 0; c < 16; c++) {
                size_t oc = off2[c];
                __m512d vc = avx512_pack4_c128(
                    sp + base[0] + oc, sp + base[1] + oc,
                    sp + base[2] + oc, sp + base[3] + oc
                );
                __m512d vs = _mm512_permute_pd(vc, 0x55);
                for (int r = 0; r < 16; r++) {
                    int idx = 16 * r + c;
                    o[r] = _mm512_fmadd_pd(vc, mr[idx], _mm512_fmadd_pd(vs, mis[idx], o[r]));
                }
            }
            for (int r = 0; r < 16; r++) {
                size_t or_ = off2[r];
                avx512_unpack4_c128(
                    o[r], sp + base[0] + or_, sp + base[1] + or_,
                    sp + base[2] + or_, sp + base[3] + or_
                );
            }
        }
    } else {
        const size_t n_groups = n_blocks >> 1;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t g = 0; g < (int64_t)n_groups; g++) {
            size_t base[2];
            size_t b0 = (size_t)g << 1;
            for (size_t t = 0; t < 2; t++) {
                size_t b_u = b0 + t;
                size_t off0 = (b_u & (n_b0 - 1u)) * 4u;
                b_u >>= shift0;
                size_t off1 = (b_u & (n_b1 - 1u)) * (2u * s1);
                b_u >>= shift1;
                size_t off2_v = (b_u & (n_b2 - 1u)) * (2u * s2);
                b_u >>= shift2;
                size_t off3 = b_u * (2u * s3);
                base[t] = (off3 + off2_v + off1 + off0) * 2u;
            }
            __m512d o[16];
            for (int r = 0; r < 16; r++) {
                o[r] = _mm512_setzero_pd();
            }
            for (int c = 0; c < 16; c++) {
                size_t oc = off2[c];
                __m512d vc = avx512_pack2_c128x2(sp + base[0] + oc, sp + base[1] + oc);
                __m512d vs = _mm512_permute_pd(vc, 0x55);
                for (int r = 0; r < 16; r++) {
                    int idx = 16 * r + c;
                    o[r] = _mm512_fmadd_pd(vc, mr[idx], _mm512_fmadd_pd(vs, mis[idx], o[r]));
                }
            }
            for (int r = 0; r < 16; r++) {
                size_t or_ = off2[r];
                avx512_unpack2_c128x2(o[r], sp + base[0] + or_, sp + base[1] + or_);
            }
        }
    }
}
#endif

static void apply_3q_row(
    const char *state, char *output, size_t width,
    size_t mask0, size_t mask1, size_t mask2, const Complex *matrix, int allow_inner_omp
)
{
    size_t s0 = mask0, s1 = mask1, s2 = mask2, tmp;
    if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
    if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }
    if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }

    const size_t offsets[8] = {
        0, mask2, mask1, mask1 | mask2,
        mask0, mask0 | mask2, mask0 | mask1, mask0 | mask1 | mask2
    };
    const size_t n_lower = s1 / (2 * s0);
    const size_t n_upper = s2 / (2 * s1);
    const size_t n_major = width / (2 * s2);
    const unsigned lower_shift = ctz_size(n_lower);
    const unsigned upper_shift = ctz_size(n_upper);
    const size_t n_blocks = n_major * n_upper * n_lower;
    const int par_blocks = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    (void)par_blocks;
    (void)par_inner;

#if OPENQML_CAN_AVX512_RUNTIME
    const int use_avx512 = _openqml_has_avx512() &&
        (((uintptr_t)state & 7u) == 0u) && (((uintptr_t)output & 7u) == 0u);
    if (use_avx512 && ((s0 == 1 && n_blocks >= 4 && ((n_blocks & 3u) == 0u)) ||
                       (s0 == 2 && n_blocks >= 2 && ((n_blocks & 1u) == 0u)))) {
        avx512_apply_3q_lo_blocks(
            state, output, s0, s1, s2, n_blocks, n_lower, n_upper,
            lower_shift, upper_shift, offsets, matrix, par_blocks
        );
        return;
    }
#endif

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_blocks)
#endif
    for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
        size_t b_u = (size_t)blk;
        size_t lower = (b_u & (n_lower - 1)) * (2 * s0);
        b_u >>= lower_shift;
        size_t upper = (b_u & (n_upper - 1)) * (2 * s1);
        b_u >>= upper_shift;
        size_t major = b_u * (2 * s2);
        size_t base = major + upper + lower;
#if OPENQML_CAN_AVX512_RUNTIME
        if (use_avx512 && s0 >= 4) {
            if (par_inner) {
                const size_t n_chunks = (s0 + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t i0 = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t i1 = (s0 - i0 < SIMD_OMP_CHUNK) ? s0 : (i0 + SIMD_OMP_CHUNK);
                    avx512_apply_3q_range_hoisted(state, output, base, offsets, i0, i1, matrix);
                }
            } else {
                avx512_apply_3q_range_hoisted(state, output, base, offsets, 0, s0, matrix);
            }
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(par_inner)
#endif
            for (int64_t i = 0; i < (int64_t)s0; i++) {
                Complex v[8];
                for (size_t k = 0; k < 8; k++) {
                    v[k] = load_complex(state, base + (size_t)i + offsets[k]);
                }
                for (size_t r = 0; r < 8; r++) {
                    const Complex *m = matrix + 8 * r;
                    Complex acc = {0.0, 0.0};
                    for (size_t c = 0; c < 8; c++) {
                        acc.real += m[c].real * v[c].real - m[c].imag * v[c].imag;
                        acc.imag += m[c].real * v[c].imag + m[c].imag * v[c].real;
                    }
                    store_complex(output, base + (size_t)i + offsets[r], acc);
                }
            }
        }
    }
}

static void apply_4q_row(
    char *state, size_t width,
    size_t mask0, size_t mask1, size_t mask2, size_t mask3,
    const Complex *matrix, int allow_inner_omp
)
{
    size_t s0 = mask0, s1 = mask1, s2 = mask2, s3 = mask3, tmp;
    if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
    if (s2 > s3) { tmp = s2; s2 = s3; s3 = tmp; }
    if (s0 > s2) { tmp = s0; s0 = s2; s2 = tmp; }
    if (s1 > s3) { tmp = s1; s1 = s3; s3 = tmp; }
    if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }

    const size_t offsets[16] = {
        0,
        mask3,
        mask2,
        mask2 | mask3,
        mask1,
        mask1 | mask3,
        mask1 | mask2,
        mask1 | mask2 | mask3,
        mask0,
        mask0 | mask3,
        mask0 | mask2,
        mask0 | mask2 | mask3,
        mask0 | mask1,
        mask0 | mask1 | mask3,
        mask0 | mask1 | mask2,
        mask0 | mask1 | mask2 | mask3
    };
    const size_t n_b0 = s1 / (2 * s0);
    const size_t n_b1 = s2 / (2 * s1);
    const size_t n_b2 = s3 / (2 * s2);
    const size_t n_b3 = width / (2 * s3);
    const unsigned shift0 = ctz_size(n_b0);
    const unsigned shift1 = ctz_size(n_b1);
    const unsigned shift2 = ctz_size(n_b2);
    const size_t n_blocks = n_b3 * n_b2 * n_b1 * n_b0;
    const int par_blocks = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner_omp && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    (void)par_blocks;
    (void)par_inner;

#if OPENQML_CAN_AVX512_RUNTIME
    const int use_avx512 = _openqml_has_avx512() && (((uintptr_t)state & 7u) == 0u);
    if (use_avx512 && ((s0 == 1 && n_blocks >= 4 && ((n_blocks & 3u) == 0u)) ||
                       (s0 == 2 && n_blocks >= 2 && ((n_blocks & 1u) == 0u)))) {
        avx512_apply_4q_lo_blocks(
            state, s0, s1, s2, s3, n_blocks, n_b0, n_b1, n_b2,
            shift0, shift1, shift2, offsets, matrix, par_blocks
        );
        return;
    }
#endif

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_blocks)
#endif
    for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
        size_t b_u = (size_t)blk;
        size_t off0 = (b_u & (n_b0 - 1)) * (2 * s0);
        b_u >>= shift0;
        size_t off1 = (b_u & (n_b1 - 1)) * (2 * s1);
        b_u >>= shift1;
        size_t off2 = (b_u & (n_b2 - 1)) * (2 * s2);
        b_u >>= shift2;
        size_t off3 = b_u * (2 * s3);
        size_t base = off3 + off2 + off1 + off0;
#if OPENQML_CAN_AVX512_RUNTIME
        if (use_avx512 && s0 >= 4) {
            if (par_inner) {
                const size_t n_chunks = (s0 + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t i0 = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t i1 = (s0 - i0 < SIMD_OMP_CHUNK) ? s0 : (i0 + SIMD_OMP_CHUNK);
                    avx512_apply_4q_range_hoisted(state, base, offsets, i0, i1, matrix);
                }
            } else {
                avx512_apply_4q_range_hoisted(state, base, offsets, 0, s0, matrix);
            }
        } else
#endif
        {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(par_inner)
#endif
            for (int64_t i = 0; i < (int64_t)s0; i++) {
                double vr[16], vi[16];
                size_t idx = base + (size_t)i;
                for (size_t k = 0; k < 16; k++) {
                    Complex val = load_complex(state, idx + offsets[k]);
                    vr[k] = val.real;
                    vi[k] = val.imag;
                }
                for (size_t r = 0; r < 16; r++) {
                    const Complex *m = matrix + 16 * r;
                    double ar = 0.0, ai = 0.0;
                    for (size_t c = 0; c < 16; c++) {
                        ar += m[c].real * vr[c] - m[c].imag * vi[c];
                        ai += m[c].real * vi[c] + m[c].imag * vr[c];
                    }
                    Complex out_val = {ar, ai};
                    store_complex(state, idx + offsets[r], out_val);
                }
            }
        }
    }
}

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET void avx2_apply_rz_lsb_range(char *row_state, size_t n_pairs, double c, double s)
{
    size_t i = 0;
    const __m256d pr = _mm256_set1_pd(c);
    const __m256d pi = _mm256_set_pd(s, s, -s, -s);
    double *sp = (double *)(void *)row_state;
    for (; i + 2 <= n_pairs; i += 2, sp += 8) {
        __m256d v0 = _mm256_loadu_pd(sp);
        __m256d v1 = _mm256_loadu_pd(sp + 4);
        __m256d v0_swap = _mm256_permute_pd(v0, 0x5);
        __m256d v1_swap = _mm256_permute_pd(v1, 0x5);
        _mm256_storeu_pd(sp, avx2_cmul(v0, v0_swap, pr, pi));
        _mm256_storeu_pd(sp + 4, avx2_cmul(v1, v1_swap, pr, pi));
    }
    for (; i < n_pairs; i++, sp += 4) {
        __m256d v = _mm256_loadu_pd(sp);
        __m256d v_swap = _mm256_permute_pd(v, 0x5);
        _mm256_storeu_pd(sp, avx2_cmul(v, v_swap, pr, pi));
    }
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET size_t avx512_apply_rz_lsb_range(char *row_state, size_t n_pairs, double c, double s)
{
    size_t i = 0;
    const __m512d pr = _mm512_set1_pd(c);
    const __m512d pi = _mm512_set_pd(s, s, -s, -s, s, s, -s, -s);
    double *sp = (double *)(void *)row_state;
    for (; i + 4 <= n_pairs; i += 4, sp += 16) {
        __m512d v0 = _mm512_loadu_pd(sp);
        __m512d v1 = _mm512_loadu_pd(sp + 8);
        __m512d v0_swap = _mm512_permute_pd(v0, 0x55);
        __m512d v1_swap = _mm512_permute_pd(v1, 0x55);
        _mm512_storeu_pd(sp, avx512_cmul(v0, v0_swap, pr, pi));
        _mm512_storeu_pd(sp + 8, avx512_cmul(v1, v1_swap, pr, pi));
    }
    for (; i + 2 <= n_pairs; i += 2, sp += 8) {
        __m512d v = _mm512_loadu_pd(sp);
        __m512d v_swap = _mm512_permute_pd(v, 0x55);
        _mm512_storeu_pd(sp, avx512_cmul(v, v_swap, pr, pi));
    }
    return i;
}
#endif

static inline void simd_apply_rz_lsb_range(char *row_state, size_t n_pairs, double c, double s)
{
    size_t i = 0;
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && n_pairs >= 2 && (((uintptr_t)row_state & 7u) == 0u)) {
        i = avx512_apply_rz_lsb_range(row_state, n_pairs, c, s);
    }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
    if (i == 0 && _openqml_has_avx2_fma() && n_pairs >= 1 && (((uintptr_t)row_state & 7u) == 0u)) {
        avx2_apply_rz_lsb_range(row_state, n_pairs, c, s);
        return;
    }
#endif
    const Complex p0 = {c, -s};
    const Complex p1 = {c, s};
    for (; i < n_pairs; i++) {
        store_complex(row_state, 2 * i, multiply(p0, load_complex(row_state, 2 * i)));
        store_complex(row_state, 2 * i + 1, multiply(p1, load_complex(row_state, 2 * i + 1)));
    }
}

static void apply_rz_kernel(
    char *state, size_t width, size_t rows, size_t mask,
    const char *angles_buf, int batched_angles, double scalar_angle
)
{
    const size_t row_bytes = width * sizeof(Complex);
    const int par_rows = should_par_rows(rows, width, OMP_DIAG_TOTAL_THRESHOLD);
    const int allow_inner = !par_rows;
    const size_t n_blocks = width / (2 * mask);
    const int par_blocks = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    double sc_c = 1.0, sc_s = 0.0;
    if (!batched_angles) {
        double half = 0.5 * scalar_angle;
        sc_c = cos(half);
        sc_s = sin(half);
    }
    (void)par_rows;
    (void)par_blocks;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        char *row_state = state + (size_t)b * row_bytes;
        double c = sc_c, s = sc_s;
        if (batched_angles) {
            double half = 0.5 * load_double(angles_buf, (size_t)b);
            c = cos(half);
            s = sin(half);
        }
        if (mask == 1) {
#ifdef _OPENMP
            if (par_blocks) {
                const size_t n_chunks = (n_blocks + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t len = (n_blocks - off < SIMD_OMP_CHUNK) ? (n_blocks - off) : SIMD_OMP_CHUNK;
                    simd_apply_rz_lsb_range(row_state + (off * 2u) * sizeof(Complex), len, c, s);
                }
            } else
#endif
            {
                simd_apply_rz_lsb_range(row_state, n_blocks, c, s);
            }
            continue;
        }
        Complex p0 = {c, -s};
        Complex p1 = {c, s};
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
            size_t major = (size_t)blk * (2 * mask);
#ifdef _OPENMP
            if (par_inner) {
                const size_t n_chunks = (mask + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t len = (mask - off < SIMD_OMP_CHUNK) ? (mask - off) : SIMD_OMP_CHUNK;
                    char *p0_ptr = row_state + (major + off) * sizeof(Complex);
                    char *p1_ptr = row_state + (major + mask + off) * sizeof(Complex);
                    simd_scale_complex_range(p0_ptr, p0_ptr, len, p0);
                    simd_scale_complex_range(p1_ptr, p1_ptr, len, p1);
                }
            } else
#endif
            {
                char *p0_ptr = row_state + major * sizeof(Complex);
                char *p1_ptr = row_state + (major + mask) * sizeof(Complex);
                simd_scale_complex_range(p0_ptr, p0_ptr, mask, p0);
                simd_scale_complex_range(p1_ptr, p1_ptr, mask, p1);
            }
        }
    }
}


#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_rzz_pattern_range(
    char *ptr, size_t n_complex, double c, const double si_pat[8]
)
{
    double *dp = (double *)(void *)ptr;
    const __m512d vc = _mm512_set1_pd(c);
    const __m512d vs = _mm512_loadu_pd(si_pat);
    size_t i = 0;
    for (; i + 4u <= n_complex; i += 4u, dp += 8) {
        __m512d v = _mm512_loadu_pd(dp);
        __m512d sw = _mm512_permute_pd(v, 0x55);
        __m512d out = _mm512_fmaddsub_pd(v, vc, _mm512_mul_pd(sw, vs));
        _mm512_storeu_pd(dp, out);
    }
    for (; i < n_complex; i++, dp += 2) {
        double re = dp[0], im = dp[1];
        double s = si_pat[(i & 3u) * 2u];
        dp[0] = c * re - s * im;
        dp[1] = c * im + s * re;
    }
}

static OPENQML_AVX512_TARGET void avx512_cz_xor_range(
    char *ptr, size_t n_complex, const double mask_pat[8]
)
{
    double *dp = (double *)(void *)ptr;
    const __m512d vm = _mm512_loadu_pd(mask_pat);
    size_t i = 0;
    for (; i + 4u <= n_complex; i += 4u, dp += 8) {
        __m512d v = _mm512_loadu_pd(dp);
        _mm512_storeu_pd(dp, _mm512_xor_pd(v, vm));
    }
    for (; i < n_complex; i++, dp += 2) {
        if (mask_pat[(i & 3u) * 2u] != 0.0) {
            dp[0] = -dp[0];
            dp[1] = -dp[1];
        }
    }
}
#endif

static void apply_rzz_kernel(
    char *state, size_t width, size_t rows, size_t mask_a, size_t mask_b,
    const char *angles_buf, int batched_angles, double scalar_angle
)
{
    const size_t low = mask_a < mask_b ? mask_a : mask_b;
    const size_t high = mask_a < mask_b ? mask_b : mask_a;
    const size_t quad = low | high;
    const size_t row_bytes = width * sizeof(Complex);
    const size_t n_mid = high / (2 * low);
    const unsigned mid_shift = ctz_size(n_mid);
    const size_t n_blocks = (width / (2 * high)) * n_mid;
    const int par_rows = should_par_rows(rows, width, OMP_DIAG_TOTAL_THRESHOLD);
    const int allow_inner = !par_rows;
    const int par_blocks = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    Complex sc_p0 = {1.0, 0.0}, sc_p1 = {1.0, 0.0};
    if (!batched_angles) {
        double half = 0.5 * scalar_angle;
        double c = cos(half);
        double s = sin(half);
        sc_p0.real = c; sc_p0.imag = -s;
        sc_p1.real = c; sc_p1.imag = s;
    }
    (void)par_rows;
    (void)par_blocks;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        char *row_state = state + (size_t)b * row_bytes;
        Complex p0 = sc_p0;
        Complex p1 = sc_p1;
        if (batched_angles) {
            double half = 0.5 * load_double(angles_buf, (size_t)b);
            double c = cos(half);
            double s = sin(half);
            p0.real = c; p0.imag = -s;
            p1.real = c; p1.imag = s;
        }
#if OPENQML_CAN_AVX512_RUNTIME
        if (_openqml_has_avx512() && (low == 1u || low == 2u) && width >= 8u && (((uintptr_t)row_state & 7u) == 0u)) {
            const double c = p0.real;
            const double s = p1.imag;
            if (low == 1u && high == 2u) {
                const double pat[8] = {-s, -s, s, s, s, s, -s, -s};
#ifdef _OPENMP
                if (allow_inner && width >= OMP_WIDTH_THRESHOLD) {
                    const size_t n_chunks = (width + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                    #pragma omp parallel for schedule(static)
                    for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                        size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                        size_t len = (width - off < SIMD_OMP_CHUNK) ? (width - off) : SIMD_OMP_CHUNK;
                        avx512_rzz_pattern_range(row_state + off * sizeof(Complex), len, c, pat);
                    }
                } else
#endif
                {
                    avx512_rzz_pattern_range(row_state, width, c, pat);
                }
            } else {
                const double pat0_lo1[8] = {-s, -s, s, s, -s, -s, s, s};
                const double pat1_lo1[8] = {s, s, -s, -s, s, s, -s, -s};
                const double pat0_lo2[8] = {-s, -s, -s, -s, s, s, s, s};
                const double pat1_lo2[8] = {s, s, s, s, -s, -s, -s, -s};
                const double *pat0 = (low == 1u) ? pat0_lo1 : pat0_lo2;
                const double *pat1 = (low == 1u) ? pat1_lo1 : pat1_lo2;
                const size_t n_hi = width / (2u * high);
                const int par_hi = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (n_hi >= 4u);
                const int par_hi_in = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (!par_hi);
                (void)par_hi;
                (void)par_hi_in;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(par_hi)
#endif
                for (int64_t hb = 0; hb < (int64_t)n_hi; hb++) {
                    size_t major = (size_t)hb * (2u * high);
#ifdef _OPENMP
                    if (par_hi_in) {
                        const size_t n_chunks = (high + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                        #pragma omp parallel for schedule(static)
                        for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                            size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                            size_t len = (high - off < SIMD_OMP_CHUNK) ? (high - off) : SIMD_OMP_CHUNK;
                            avx512_rzz_pattern_range(row_state + (major + off) * sizeof(Complex), len, c, pat0);
                            avx512_rzz_pattern_range(row_state + (major + high + off) * sizeof(Complex), len, c, pat1);
                        }
                    } else
#endif
                    {
                        avx512_rzz_pattern_range(row_state + major * sizeof(Complex), high, c, pat0);
                        avx512_rzz_pattern_range(row_state + (major + high) * sizeof(Complex), high, c, pat1);
                    }
                }
            }
            continue;
        }
#endif
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
            size_t major = ((size_t)blk >> mid_shift) * (2 * high);
            size_t mid = ((size_t)blk & (n_mid - 1)) * (2 * low);
            size_t base = major + mid;
#ifdef _OPENMP
            if (par_inner) {
                const size_t n_chunks = (low + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t len = (low - off < SIMD_OMP_CHUNK) ? (low - off) : SIMD_OMP_CHUNK;
                    char *q00 = row_state + (base + off) * sizeof(Complex);
                    char *q01 = row_state + (base + low + off) * sizeof(Complex);
                    char *q10 = row_state + (base + high + off) * sizeof(Complex);
                    char *q11 = row_state + (base + quad + off) * sizeof(Complex);
                    simd_scale_complex_range(q00, q00, len, p0);
                    simd_scale_complex_range(q01, q01, len, p1);
                    simd_scale_complex_range(q10, q10, len, p1);
                    simd_scale_complex_range(q11, q11, len, p0);
                }
            } else
#endif
            {
                char *q00 = row_state + base * sizeof(Complex);
                char *q01 = row_state + (base + low) * sizeof(Complex);
                char *q10 = row_state + (base + high) * sizeof(Complex);
                char *q11 = row_state + (base + quad) * sizeof(Complex);
                simd_scale_complex_range(q00, q00, low, p0);
                simd_scale_complex_range(q01, q01, low, p1);
                simd_scale_complex_range(q10, q10, low, p1);
                simd_scale_complex_range(q11, q11, low, p0);
            }
        }
    }
}

static void apply_cz_kernel(char *state, size_t width, size_t rows, size_t mask_a, size_t mask_b)
{
    const size_t low = mask_a < mask_b ? mask_a : mask_b;
    const size_t high = mask_a < mask_b ? mask_b : mask_a;
    const size_t quad = low | high;
    const size_t row_bytes = width * sizeof(Complex);
    const size_t n_mid = high / (2 * low);
    const unsigned mid_shift = ctz_size(n_mid);
    const size_t n_blocks = (width / (2 * high)) * n_mid;
    const int par_rows = should_par_rows(rows, width, OMP_DIAG_TOTAL_THRESHOLD);
    const int allow_inner = !par_rows;
    const int par_blocks = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (n_blocks >= 4);
    const int par_inner = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (!par_blocks);
    (void)par_rows;
    (void)par_blocks;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        char *row_state = state + (size_t)b * row_bytes;
#if OPENQML_CAN_AVX512_RUNTIME
        if (_openqml_has_avx512() && (low == 1u || low == 2u) && width >= 8u && (((uintptr_t)row_state & 7u) == 0u)) {
            if (low == 1u && high == 2u) {
                const double pat[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, -0.0};
#ifdef _OPENMP
                if (allow_inner && width >= OMP_WIDTH_THRESHOLD) {
                    const size_t n_chunks = (width + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                    #pragma omp parallel for schedule(static)
                    for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                        size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                        size_t len = (width - off < SIMD_OMP_CHUNK) ? (width - off) : SIMD_OMP_CHUNK;
                        avx512_cz_xor_range(row_state + off * sizeof(Complex), len, pat);
                    }
                } else
#endif
                {
                    avx512_cz_xor_range(row_state, width, pat);
                }
            } else {
                const double pat_lo1[8] = {0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0};
                const double pat_lo2[8] = {0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0};
                const double *pat = (low == 1u) ? pat_lo1 : pat_lo2;
                const size_t n_hi = width / (2u * high);
                const int par_hi = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (n_hi >= 4u);
                const int par_hi_in = allow_inner && (width >= OMP_WIDTH_THRESHOLD) && (!par_hi);
                (void)par_hi;
                (void)par_hi_in;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(par_hi)
#endif
                for (int64_t hb = 0; hb < (int64_t)n_hi; hb++) {
                    size_t base_hi = (size_t)hb * (2u * high) + high;
#ifdef _OPENMP
                    if (par_hi_in) {
                        const size_t n_chunks = (high + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                        #pragma omp parallel for schedule(static)
                        for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                            size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                            size_t len = (high - off < SIMD_OMP_CHUNK) ? (high - off) : SIMD_OMP_CHUNK;
                            avx512_cz_xor_range(row_state + (base_hi + off) * sizeof(Complex), len, pat);
                        }
                    } else
#endif
                    {
                        avx512_cz_xor_range(row_state + base_hi * sizeof(Complex), high, pat);
                    }
                }
            }
            continue;
        }
#endif
        if (low == 1) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(par_blocks)
#endif
            for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
                size_t major = ((size_t)blk >> mid_shift) * (2 * high);
                size_t mid = ((size_t)blk & (n_mid - 1)) * 2u;
                size_t idx = major + mid + quad;
                Complex v = load_complex(row_state, idx);
                v.real = -v.real;
                v.imag = -v.imag;
                store_complex(row_state, idx, v);
            }
            continue;
        }
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_blocks)
#endif
        for (int64_t blk = 0; blk < (int64_t)n_blocks; blk++) {
            size_t major = ((size_t)blk >> mid_shift) * (2 * high);
            size_t mid = ((size_t)blk & (n_mid - 1)) * (2 * low);
            size_t base = major + mid + quad;
#ifdef _OPENMP
            if (par_inner) {
                const size_t n_chunks = (low + SIMD_OMP_CHUNK - 1u) / SIMD_OMP_CHUNK;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * SIMD_OMP_CHUNK;
                    size_t len = (low - off < SIMD_OMP_CHUNK) ? (low - off) : SIMD_OMP_CHUNK;
                    simd_negate_complex_range(row_state + (base + off) * sizeof(Complex), len);
                }
            } else
#endif
            {
                simd_negate_complex_range(row_state + base * sizeof(Complex), low);
            }
        }
    }
}

static void apply_diagonal_block_kernel(
    char *state, size_t width, size_t rows,
    const char *ones_buf, const char *a_buf, const char *b_buf,
    const char *cos_buf, const char *sin_buf,
    size_t num_gates, int batched_phases
)
{
    const size_t row_bytes = width * sizeof(Complex);
    const int par_rows = (rows >= 4) && (rows * width >= OMP_TOTAL_THRESHOLD);
    const int par_inner = (!par_rows) && (width >= (OMP_WIDTH_THRESHOLD * 32u));
    (void)par_rows;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        char *row_state = state + (size_t)b * row_bytes;
        const size_t phase_off = batched_phases ? (size_t)b * num_gates : 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_inner)
#endif
        for (int64_t i = 0; i < (int64_t)width; i++) {
            uint64_t idx = (uint64_t)i;
            double pr = 1.0, pi = 0.0;
            for (size_t k = 0; k < num_gates; k++) {
                uint64_t om = load_u64(ones_buf, k);
                if ((idx & om) == om) {
                    double c = load_double(cos_buf, phase_off + k);
                    double s = load_double(sin_buf, phase_off + k);
                    uint64_t am = load_u64(a_buf, k);
                    if (am) {
                        uint64_t bm = load_u64(b_buf, k);
                        int neg = (((idx & am) == 0) == ((idx & bm) == 0));
                        if (neg) {
                            s = -s;
                        }
                    }
                    double nr = pr * c - pi * s;
                    double ni = pr * s + pi * c;
                    pr = nr;
                    pi = ni;
                }
            }
            Complex v = load_complex(row_state, (size_t)i);
            Complex out = {v.real * pr - v.imag * pi, v.real * pi + v.imag * pr};
            store_complex(row_state, (size_t)i, out);
        }
    }
}

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET inline void avx512_neumaier_add(__m512d *sum, __m512d *comp, __m512d x)
{
    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    __m512d s = *sum;
    __m512d t = _mm512_add_pd(s, x);
    __m512d abs_s = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(s), abs_mask));
    __m512d abs_x = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), abs_mask));
    __mmask8 ge = _mm512_cmp_pd_mask(abs_s, abs_x, _CMP_GE_OQ);
    __m512d c1 = _mm512_add_pd(_mm512_sub_pd(s, t), x);
    __m512d c2 = _mm512_add_pd(_mm512_sub_pd(x, t), s);
    *comp = _mm512_add_pd(*comp, _mm512_mask_blend_pd(ge, c2, c1));
    *sum = t;
}

static OPENQML_AVX512_TARGET inline double avx512_neumaier_hsum(__m512d sum, __m512d comp)
{
    double s_arr[8], c_arr[8];
    _mm512_storeu_pd(s_arr, sum);
    _mm512_storeu_pd(c_arr, comp);
    double total = 0.0, c = 0.0;
    for (int i = 0; i < 8; i++) {
        neumaier_add(&total, &c, s_arr[i]);
    }
    for (int i = 0; i < 8; i++) {
        neumaier_add(&total, &c, c_arr[i]);
    }
    return total + c;
}

static OPENQML_AVX512_TARGET void avx512_pauli_exp_flip0_chunk(
    const char *row_state, size_t start, size_t end,
    const uint64_t signs[8], size_t grp_len, double out_vals[8]
)
{
    static const double s_table[8][8] = {
        { 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0},
        { 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0},
        { 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0},
        { 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0},
        { 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0},
        { 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0},
        { 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0},
        { 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0}
    };
    const __m512d vsign = _mm512_set1_pd(-0.0);
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    __m512d sign_even[8], acc[8], comp[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        sign_even[g] = _mm512_loadu_pd(s_table[signs[g] & 7u]);
        acc[g] = _mm512_setzero_pd();
        comp[g] = _mm512_setzero_pd();
        hi_masks[g] = signs[g] & ~(uint64_t)7u;
    }
    (void)vsign;
    const double *sp = (const double *)(const void *)(row_state + start * sizeof(Complex));
    for (size_t idx = start; idx < end; idx += 8, sp += 16) {
        __m512d v0 = _mm512_loadu_pd(sp);
        __m512d v1 = _mm512_loadu_pd(sp + 8);
        __m512d sq0 = _mm512_mul_pd(v0, v0);
        __m512d sq1 = _mm512_mul_pd(v1, v1);
        __m512d probs = _mm512_add_pd(
            _mm512_permutex2var_pd(sq0, idx_re, sq1),
            _mm512_permutex2var_pd(sq0, idx_im, sq1)
        );
        for (size_t g = 0; g < grp_len; g++) {
            __m512d flip_s = _mm512_castsi512_pd(_mm512_set1_epi64((int64_t)((uint64_t)parity64((uint64_t)idx & hi_masks[g]) << 63)));
            __m512d term = _mm512_mul_pd(probs, _mm512_xor_pd(sign_even[g], flip_s));
            avx512_neumaier_add(&acc[g], &comp[g], term);
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_vals[g] = avx512_neumaier_hsum(acc[g], comp[g]);
    }
}

static OPENQML_AVX512_TARGET void avx512_pauli_exp_flip_chunk(
    const char *row_state, size_t k_start, size_t k_end,
    uint64_t flip, uint64_t low_mask,
    const uint64_t signs[8], const double scales[8], const int odd_y[8],
    size_t grp_len, double out_vals[8]
)
{
    static const double s_table[8][8] = {
        { 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0},
        { 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0},
        { 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0},
        { 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0},
        { 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0},
        { 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0},
        { 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0},
        { 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0}
    };
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    __m512d sign_even[8], acc[8], comp[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        __m512d sv = _mm512_mul_pd(_mm512_loadu_pd(s_table[signs[g] & 7u]), _mm512_set1_pd(scales[g]));
        sign_even[g] = sv;
        acc[g] = _mm512_setzero_pd();
        comp[g] = _mm512_setzero_pd();
        hi_masks[g] = signs[g] & ~(uint64_t)7u;
    }
    const uint64_t low_flip = flip & 7u;
    const uint64_t hi_flip = flip & ~(uint64_t)7u;
    const __m512i b_perm = _mm512_set_epi64(
        (int64_t)(7u ^ low_flip), (int64_t)(6u ^ low_flip),
        (int64_t)(5u ^ low_flip), (int64_t)(4u ^ low_flip),
        (int64_t)(3u ^ low_flip), (int64_t)(2u ^ low_flip),
        (int64_t)(1u ^ low_flip), (int64_t)(0u ^ low_flip)
    );
    const double *base = (const double *)(const void *)row_state;
    for (size_t k = k_start; k < k_end; k += 8) {
        uint64_t ku = (uint64_t)k;
        uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
        uint64_t partner_base = idx ^ hi_flip;
        const double *pa = base + (idx << 1);
        const double *pb = base + (partner_base << 1);
        __m512d a0 = _mm512_loadu_pd(pa);
        __m512d a1 = _mm512_loadu_pd(pa + 8);
        __m512d b0 = _mm512_loadu_pd(pb);
        __m512d b1 = _mm512_loadu_pd(pb + 8);
        __m512d ar = _mm512_permutex2var_pd(a0, idx_re, a1);
        __m512d ai = _mm512_permutex2var_pd(a0, idx_im, a1);
        __m512d br = _mm512_permutex2var_pd(b0, idx_re, b1);
        __m512d bi = _mm512_permutex2var_pd(b0, idx_im, b1);
        if (low_flip != 0u) {
            br = _mm512_permutexvar_pd(b_perm, br);
            bi = _mm512_permutexvar_pd(b_perm, bi);
        }
        __m512d re = _mm512_fmadd_pd(br, ar, _mm512_mul_pd(bi, ai));
        __m512d neg_im = _mm512_fmsub_pd(bi, ar, _mm512_mul_pd(br, ai));
        for (size_t g = 0; g < grp_len; g++) {
            __m512d term = odd_y[g] ? neg_im : re;
            __m512d flip_s = _mm512_castsi512_pd(_mm512_set1_epi64((int64_t)((uint64_t)parity64(idx & hi_masks[g]) << 63)));
            avx512_neumaier_add(&acc[g], &comp[g], _mm512_mul_pd(term, _mm512_xor_pd(sign_even[g], flip_s)));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_vals[g] = avx512_neumaier_hsum(acc[g], comp[g]);
    }
}

static OPENQML_AVX512_TARGET void avx512_pauli_exp_flip_low_chunk(
    const char *row_state, size_t k_start, size_t k_end,
    uint64_t flip, uint64_t low_mask,
    const uint64_t signs[8], const double scales[8], const int odd_y[8],
    size_t grp_len, double out_vals[8]
)
{
    uint64_t idx_off[8];
    int64_t pa_idx[8];
    int64_t pb_idx[8];
    for (uint64_t j = 0; j < 8; j++) {
        uint64_t o = ((j & ~low_mask) << 1) | (j & low_mask);
        idx_off[j] = o;
        pa_idx[j] = (int64_t)o;
        pb_idx[j] = (int64_t)(o ^ flip);
    }
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    const __m512i perm_a = _mm512_loadu_si512((const void *)pa_idx);
    const __m512i perm_b = _mm512_loadu_si512((const void *)pb_idx);
    __m512d sign_even[8], acc[8], comp[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        double sv_arr[8];
        uint64_t s_lo = signs[g] & 15u;
        for (size_t j = 0; j < 8; j++) {
            sv_arr[j] = parity64(idx_off[j] & s_lo) ? -scales[g] : scales[g];
        }
        sign_even[g] = _mm512_loadu_pd(sv_arr);
        acc[g] = _mm512_setzero_pd();
        comp[g] = _mm512_setzero_pd();
        hi_masks[g] = signs[g] & ~(uint64_t)15u;
    }
    const double *base = (const double *)(const void *)row_state;
    for (size_t k = k_start; k < k_end; k += 8) {
        uint64_t blk_base = (uint64_t)k << 1;
        const double *p = base + (blk_base << 1);
        __m512d z0 = _mm512_loadu_pd(p);
        __m512d z1 = _mm512_loadu_pd(p + 8);
        __m512d z2 = _mm512_loadu_pd(p + 16);
        __m512d z3 = _mm512_loadu_pd(p + 24);
        __m512d r_lo = _mm512_permutex2var_pd(z0, idx_re, z1);
        __m512d i_lo = _mm512_permutex2var_pd(z0, idx_im, z1);
        __m512d r_hi = _mm512_permutex2var_pd(z2, idx_re, z3);
        __m512d i_hi = _mm512_permutex2var_pd(z2, idx_im, z3);
        __m512d ar = _mm512_permutex2var_pd(r_lo, perm_a, r_hi);
        __m512d ai = _mm512_permutex2var_pd(i_lo, perm_a, i_hi);
        __m512d br = _mm512_permutex2var_pd(r_lo, perm_b, r_hi);
        __m512d bi = _mm512_permutex2var_pd(i_lo, perm_b, i_hi);
        __m512d re = _mm512_fmadd_pd(br, ar, _mm512_mul_pd(bi, ai));
        __m512d neg_im = _mm512_fmsub_pd(bi, ar, _mm512_mul_pd(br, ai));
        for (size_t g = 0; g < grp_len; g++) {
            __m512d term = odd_y[g] ? neg_im : re;
            __m512d flip_s = _mm512_castsi512_pd(_mm512_set1_epi64((int64_t)((uint64_t)parity64(blk_base & hi_masks[g]) << 63)));
            avx512_neumaier_add(&acc[g], &comp[g], _mm512_mul_pd(term, _mm512_xor_pd(sign_even[g], flip_s)));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_vals[g] = avx512_neumaier_hsum(acc[g], comp[g]);
    }
}
#endif

static void pauli_expectation_kernel(
    const char *state, size_t width, size_t rows,
    const char *flip_buf, const char *sign_buf, const char *y_buf,
    size_t num_terms, char *out_buf
)
{
    const size_t row_bytes = width * sizeof(Complex);
    const int par_rows = (rows >= 4) && (rows * width >= OMP_TOTAL_THRESHOLD);
    const int par_inner = (!par_rows) && (width >= OMP_WIDTH_THRESHOLD);
    (void)par_rows;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        const char *row_state = state + (size_t)b * row_bytes;
        size_t m = 0;
        while (m < num_terms) {
            uint64_t flip = load_u64(flip_buf, m);
            size_t grp_end = m + 1;
            while (grp_end < num_terms && (grp_end - m) < 8 && load_u64(flip_buf, grp_end) == flip) {
                grp_end++;
            }
            size_t grp_len = grp_end - m;
            uint64_t signs[8];
            uint32_t y_cnts[8];
            double sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (size_t g = 0; g < grp_len; g++) {
                signs[g] = load_u64(sign_buf, m + g);
                y_cnts[g] = load_u32(y_buf, m + g);
            }
            if (flip == 0) {
#ifdef _OPENMP
                if (par_inner) {
                    #pragma omp parallel
                    {
                        double t_sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        double t_comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#if OPENQML_CAN_AVX512_RUNTIME
                        if (_openqml_has_avx512() && (((uintptr_t)row_state & 7u) == 0u) && width >= 8) {
                            const size_t n_blocks = width >> 3;
                            const int tid = omp_get_thread_num();
                            const int nthr = omp_get_num_threads();
                            const size_t b_start = ((size_t)tid * n_blocks) / (size_t)nthr;
                            const size_t b_end = ((size_t)(tid + 1) * n_blocks) / (size_t)nthr;
                            if (b_end > b_start) {
                                double v_out[8] = {0.0};
                                avx512_pauli_exp_flip0_chunk(row_state, b_start << 3, b_end << 3, signs, grp_len, v_out);
                                for (size_t g = 0; g < grp_len; g++) {
                                    t_sums[g] = v_out[g];
                                }
                            }
                        } else
#endif
                        {
                            #pragma omp for schedule(static) nowait
                            for (int64_t idx = 0; idx < (int64_t)width; idx++) {
                                Complex v = load_complex(row_state, (size_t)idx);
                                double prob = v.real * v.real + v.imag * v.imag;
                                for (size_t g = 0; g < grp_len; g++) {
                                    double val = parity64((uint64_t)idx & signs[g]) ? -prob : prob;
                                    neumaier_add(&t_sums[g], &t_comps[g], val);
                                }
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&sums[g], &comps[g], t_sums[g]);
                                neumaier_add(&sums[g], &comps[g], t_comps[g]);
                            }
                        }
                    }
                } else
#endif
                {
#if OPENQML_CAN_AVX512_RUNTIME
                    if (_openqml_has_avx512() && (((uintptr_t)row_state & 7u) == 0u) && width >= 8) {
                        double v_out[8] = {0.0};
                        avx512_pauli_exp_flip0_chunk(row_state, 0, width, signs, grp_len, v_out);
                        for (size_t g = 0; g < grp_len; g++) {
                            sums[g] = v_out[g];
                        }
                    } else
#endif
                    for (size_t idx = 0; idx < width; idx++) {
                        Complex v = load_complex(row_state, idx);
                        double prob = v.real * v.real + v.imag * v.imag;
                        for (size_t g = 0; g < grp_len; g++) {
                            double val = parity64((uint64_t)idx & signs[g]) ? -prob : prob;
                            neumaier_add(&sums[g], &comps[g], val);
                        }
                    }
                }
            } else {
                uint64_t pivot = highest_bit64(flip);
                uint64_t low_mask = pivot - 1;
                size_t half = width >> 1;
                double scales[8];
                int odd_y[8];
                for (size_t g = 0; g < grp_len; g++) {
                    odd_y[g] = (int)(y_cnts[g] & 1u);
                    scales[g] = (y_cnts[g] & 2u) ? -2.0 : 2.0;
                }
#ifdef _OPENMP
                if (par_inner) {
                    #pragma omp parallel
                    {
                        double t_sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        double t_comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#if OPENQML_CAN_AVX512_RUNTIME
                        if (_openqml_has_avx512() && (((uintptr_t)row_state & 7u) == 0u) && half >= 8) {
                            #pragma omp for schedule(static) nowait
                            for (int64_t k = 0; k < (int64_t)half; k += 256) {
                                size_t kend = (size_t)k + 256;
                                if (kend > half) kend = half;
                                double v_out[8] = {0.0};
                                if (pivot >= 8u) {
                                    avx512_pauli_exp_flip_chunk(row_state, (size_t)k, kend, flip, low_mask, signs, scales, odd_y, grp_len, v_out);
                                } else {
                                    avx512_pauli_exp_flip_low_chunk(row_state, (size_t)k, kend, flip, low_mask, signs, scales, odd_y, grp_len, v_out);
                                }
                                for (size_t g = 0; g < grp_len; g++) {
                                    neumaier_add(&t_sums[g], &t_comps[g], v_out[g]);
                                }
                            }
                        } else
#endif
                        {
                            #pragma omp for schedule(static) nowait
                            for (int64_t k = 0; k < (int64_t)half; k++) {
                                uint64_t ku = (uint64_t)k;
                                uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
                                uint64_t partner = idx ^ flip;
                                Complex a = load_complex(row_state, (size_t)idx);
                                Complex bp = load_complex(row_state, (size_t)partner);
                                double re = bp.real * a.real + bp.imag * a.imag;
                                double im = bp.real * a.imag - bp.imag * a.real;
                                for (size_t g = 0; g < grp_len; g++) {
                                    double term = odd_y[g] ? -im : re;
                                    double val = scales[g] * term;
                                    if (parity64(idx & signs[g])) {
                                        val = -val;
                                    }
                                    neumaier_add(&t_sums[g], &t_comps[g], val);
                                }
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&sums[g], &comps[g], t_sums[g]);
                                neumaier_add(&sums[g], &comps[g], t_comps[g]);
                            }
                        }
                    }
                } else
#endif
                {
#if OPENQML_CAN_AVX512_RUNTIME
                    if (_openqml_has_avx512() && (((uintptr_t)row_state & 7u) == 0u) && half >= 8) {
                        size_t vec_end = half & ~(size_t)7u;
                        double v_out[8] = {0.0};
                        if (pivot >= 8u) {
                            avx512_pauli_exp_flip_chunk(row_state, 0, vec_end, flip, low_mask, signs, scales, odd_y, grp_len, v_out);
                        } else {
                            avx512_pauli_exp_flip_low_chunk(row_state, 0, vec_end, flip, low_mask, signs, scales, odd_y, grp_len, v_out);
                        }
                        for (size_t g = 0; g < grp_len; g++) {
                            sums[g] = v_out[g];
                        }
                        for (size_t k = vec_end; k < half; k++) {
                            uint64_t ku = (uint64_t)k;
                            uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
                            uint64_t partner = idx ^ flip;
                            Complex a = load_complex(row_state, (size_t)idx);
                            Complex bp = load_complex(row_state, (size_t)partner);
                            double re = bp.real * a.real + bp.imag * a.imag;
                            double im = bp.real * a.imag - bp.imag * a.real;
                            for (size_t g = 0; g < grp_len; g++) {
                                double term = odd_y[g] ? -im : re;
                                double val = scales[g] * term;
                                if (parity64(idx & signs[g])) {
                                    val = -val;
                                }
                                neumaier_add(&sums[g], &comps[g], val);
                            }
                        }
                    } else
#endif
                    for (size_t k = 0; k < half; k++) {
                        uint64_t ku = (uint64_t)k;
                        uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
                        uint64_t partner = idx ^ flip;
                        Complex a = load_complex(row_state, (size_t)idx);
                        Complex bp = load_complex(row_state, (size_t)partner);
                        double re = bp.real * a.real + bp.imag * a.imag;
                        double im = bp.real * a.imag - bp.imag * a.real;
                        for (size_t g = 0; g < grp_len; g++) {
                            double term = odd_y[g] ? -im : re;
                            double val = scales[g] * term;
                            if (parity64(idx & signs[g])) {
                                val = -val;
                            }
                            neumaier_add(&sums[g], &comps[g], val);
                        }
                    }
                }
            }
            for (size_t g = 0; g < grp_len; g++) {
                store_double(out_buf, (size_t)b * num_terms + m + g, sums[g] + comps[g]);
            }
            m = grp_end;
        }
    }
}


#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_pauli_inner_flip0_chunk(
    const char *row_bra, const char *row_ket, size_t start, size_t end,
    const uint64_t signs[8], size_t grp_len, double out_re[8], double out_im[8]
)
{
    static const double s_table[8][8] = {
        { 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0},
        { 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0},
        { 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0},
        { 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0},
        { 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0},
        { 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0},
        { 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0},
        { 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0}
    };
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    __m512d sign_even[8], acc_r[8], comp_r[8], acc_i[8], comp_i[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        sign_even[g] = _mm512_loadu_pd(s_table[signs[g] & 7u]);
        acc_r[g] = _mm512_setzero_pd();
        comp_r[g] = _mm512_setzero_pd();
        acc_i[g] = _mm512_setzero_pd();
        comp_i[g] = _mm512_setzero_pd();
        hi_masks[g] = signs[g] & ~(uint64_t)7u;
    }
    const double *bp = (const double *)(const void *)(row_bra + start * sizeof(Complex));
    const double *kp = (const double *)(const void *)(row_ket + start * sizeof(Complex));
    for (size_t idx = start; idx < end; idx += 8, bp += 16, kp += 16) {
        __m512d b0 = _mm512_loadu_pd(bp), b1 = _mm512_loadu_pd(bp + 8);
        __m512d k0 = _mm512_loadu_pd(kp), k1 = _mm512_loadu_pd(kp + 8);
        __m512d br = _mm512_permutex2var_pd(b0, idx_re, b1);
        __m512d bi = _mm512_permutex2var_pd(b0, idx_im, b1);
        __m512d kr = _mm512_permutex2var_pd(k0, idx_re, k1);
        __m512d ki = _mm512_permutex2var_pd(k0, idx_im, k1);
        __m512d zr = _mm512_fmadd_pd(br, kr, _mm512_mul_pd(bi, ki));
        __m512d zi = _mm512_fmsub_pd(br, ki, _mm512_mul_pd(bi, kr));
        for (size_t g = 0; g < grp_len; g++) {
            __m512d flip_s = _mm512_castsi512_pd(_mm512_set1_epi64((int64_t)((uint64_t)parity64((uint64_t)idx & hi_masks[g]) << 63)));
            __m512d sv = _mm512_xor_pd(sign_even[g], flip_s);
            avx512_neumaier_add(&acc_r[g], &comp_r[g], _mm512_mul_pd(zr, sv));
            avx512_neumaier_add(&acc_i[g], &comp_i[g], _mm512_mul_pd(zi, sv));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_re[g] = avx512_neumaier_hsum(acc_r[g], comp_r[g]);
        out_im[g] = avx512_neumaier_hsum(acc_i[g], comp_i[g]);
    }
}

static OPENQML_AVX512_TARGET void avx512_pauli_inner_flip_chunk(
    const char *row_bra, const char *row_ket, size_t k_start, size_t k_end,
    uint64_t flip, uint64_t low_mask,
    const uint64_t signs[8], const int odd_y[8],
    size_t grp_len, double out_re[8], double out_im[8]
)
{
    static const double s_table[8][8] = {
        { 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0},
        { 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0},
        { 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0},
        { 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0},
        { 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0},
        { 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0},
        { 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0},
        { 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0}
    };
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    __m512d sign_even[8], acc_r[8], comp_r[8], acc_i[8], comp_i[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        sign_even[g] = _mm512_loadu_pd(s_table[signs[g] & 7u]);
        acc_r[g] = _mm512_setzero_pd();
        comp_r[g] = _mm512_setzero_pd();
        acc_i[g] = _mm512_setzero_pd();
        comp_i[g] = _mm512_setzero_pd();
        hi_masks[g] = signs[g] & ~(uint64_t)7u;
    }
    const uint64_t low_flip = flip & 7u;
    const uint64_t hi_flip = flip & ~(uint64_t)7u;
    const __m512i b_perm = _mm512_set_epi64(
        (int64_t)(7u ^ low_flip), (int64_t)(6u ^ low_flip),
        (int64_t)(5u ^ low_flip), (int64_t)(4u ^ low_flip),
        (int64_t)(3u ^ low_flip), (int64_t)(2u ^ low_flip),
        (int64_t)(1u ^ low_flip), (int64_t)(0u ^ low_flip)
    );
    const double *bra_base = (const double *)(const void *)row_bra;
    const double *ket_base = (const double *)(const void *)row_ket;
    for (size_t k = k_start; k < k_end; k += 8) {
        uint64_t ku = (uint64_t)k;
        uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
        uint64_t pbase = idx ^ hi_flip;
        const double *la_p = bra_base + (idx << 1);
        const double *lb_p = bra_base + (pbase << 1);
        const double *pa_p = ket_base + (idx << 1);
        const double *pb_p = ket_base + (pbase << 1);
        __m512d la0 = _mm512_loadu_pd(la_p), la1 = _mm512_loadu_pd(la_p + 8);
        __m512d lb0 = _mm512_loadu_pd(lb_p), lb1 = _mm512_loadu_pd(lb_p + 8);
        __m512d pa0 = _mm512_loadu_pd(pa_p), pa1 = _mm512_loadu_pd(pa_p + 8);
        __m512d pb0 = _mm512_loadu_pd(pb_p), pb1 = _mm512_loadu_pd(pb_p + 8);
        __m512d lar = _mm512_permutex2var_pd(la0, idx_re, la1);
        __m512d lai = _mm512_permutex2var_pd(la0, idx_im, la1);
        __m512d lbr = _mm512_permutex2var_pd(lb0, idx_re, lb1);
        __m512d lbi = _mm512_permutex2var_pd(lb0, idx_im, lb1);
        __m512d par = _mm512_permutex2var_pd(pa0, idx_re, pa1);
        __m512d pai = _mm512_permutex2var_pd(pa0, idx_im, pa1);
        __m512d pbr = _mm512_permutex2var_pd(pb0, idx_re, pb1);
        __m512d pbi = _mm512_permutex2var_pd(pb0, idx_im, pb1);
        if (low_flip != 0u) {
            lbr = _mm512_permutexvar_pd(b_perm, lbr);
            lbi = _mm512_permutexvar_pd(b_perm, lbi);
            pbr = _mm512_permutexvar_pd(b_perm, pbr);
            pbi = _mm512_permutexvar_pd(b_perm, pbi);
        }
        __m512d z0r = _mm512_fmadd_pd(lbr, par, _mm512_mul_pd(lbi, pai));
        __m512d z0i = _mm512_fmsub_pd(lbr, pai, _mm512_mul_pd(lbi, par));
        __m512d z1r = _mm512_fmadd_pd(lar, pbr, _mm512_mul_pd(lai, pbi));
        __m512d z1i = _mm512_fmsub_pd(lar, pbi, _mm512_mul_pd(lai, pbr));
        __m512d sum_r = _mm512_add_pd(z0r, z1r), sum_i = _mm512_add_pd(z0i, z1i);
        __m512d dif_r = _mm512_sub_pd(z0r, z1r), dif_i = _mm512_sub_pd(z0i, z1i);
        for (size_t g = 0; g < grp_len; g++) {
            __m512d vr = odd_y[g] ? dif_r : sum_r;
            __m512d vi = odd_y[g] ? dif_i : sum_i;
            __m512d flip_s = _mm512_castsi512_pd(_mm512_set1_epi64((int64_t)((uint64_t)parity64(idx & hi_masks[g]) << 63)));
            __m512d sv = _mm512_xor_pd(sign_even[g], flip_s);
            avx512_neumaier_add(&acc_r[g], &comp_r[g], _mm512_mul_pd(vr, sv));
            avx512_neumaier_add(&acc_i[g], &comp_i[g], _mm512_mul_pd(vi, sv));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_re[g] = avx512_neumaier_hsum(acc_r[g], comp_r[g]);
        out_im[g] = avx512_neumaier_hsum(acc_i[g], comp_i[g]);
    }
}

static OPENQML_AVX512_TARGET void avx512_pauli_inner_flip_low_chunk(
    const char *row_bra, const char *row_ket, size_t k_start, size_t k_end,
    uint64_t flip, uint64_t low_mask,
    const uint64_t signs[8], const int odd_y[8],
    size_t grp_len, double out_re[8], double out_im[8]
)
{
    uint64_t idx_off[8];
    int64_t pa_idx[8], pb_idx[8];
    for (uint64_t j = 0; j < 8; j++) {
        uint64_t o = ((j & ~low_mask) << 1) | (j & low_mask);
        idx_off[j] = o;
        pa_idx[j] = (int64_t)o;
        pb_idx[j] = (int64_t)(o ^ flip);
    }
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    const __m512i perm_a = _mm512_loadu_si512((const void *)pa_idx);
    const __m512i perm_b = _mm512_loadu_si512((const void *)pb_idx);
    __m512d sign_even[8], acc_r[8], comp_r[8], acc_i[8], comp_i[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        double sv_arr[8];
        uint64_t s_lo = signs[g] & 15u;
        for (size_t j = 0; j < 8; j++) {
            sv_arr[j] = parity64(idx_off[j] & s_lo) ? -1.0 : 1.0;
        }
        sign_even[g] = _mm512_loadu_pd(sv_arr);
        acc_r[g] = _mm512_setzero_pd();
        comp_r[g] = _mm512_setzero_pd();
        acc_i[g] = _mm512_setzero_pd();
        comp_i[g] = _mm512_setzero_pd();
        hi_masks[g] = signs[g] & ~(uint64_t)15u;
    }
    const double *bra_base = (const double *)(const void *)row_bra;
    const double *ket_base = (const double *)(const void *)row_ket;
    for (size_t k = k_start; k < k_end; k += 8) {
        uint64_t blk_base = (uint64_t)k << 1;
        const double *bp = bra_base + (blk_base << 1);
        const double *kp = ket_base + (blk_base << 1);
        __m512d b0 = _mm512_loadu_pd(bp), b1 = _mm512_loadu_pd(bp + 8);
        __m512d b2 = _mm512_loadu_pd(bp + 16), b3 = _mm512_loadu_pd(bp + 24);
        __m512d k0 = _mm512_loadu_pd(kp), k1 = _mm512_loadu_pd(kp + 8);
        __m512d k2 = _mm512_loadu_pd(kp + 16), k3 = _mm512_loadu_pd(kp + 24);
        __m512d br_lo = _mm512_permutex2var_pd(b0, idx_re, b1), bi_lo = _mm512_permutex2var_pd(b0, idx_im, b1);
        __m512d br_hi = _mm512_permutex2var_pd(b2, idx_re, b3), bi_hi = _mm512_permutex2var_pd(b2, idx_im, b3);
        __m512d kr_lo = _mm512_permutex2var_pd(k0, idx_re, k1), ki_lo = _mm512_permutex2var_pd(k0, idx_im, k1);
        __m512d kr_hi = _mm512_permutex2var_pd(k2, idx_re, k3), ki_hi = _mm512_permutex2var_pd(k2, idx_im, k3);
        __m512d lar = _mm512_permutex2var_pd(br_lo, perm_a, br_hi), lai = _mm512_permutex2var_pd(bi_lo, perm_a, bi_hi);
        __m512d lbr = _mm512_permutex2var_pd(br_lo, perm_b, br_hi), lbi = _mm512_permutex2var_pd(bi_lo, perm_b, bi_hi);
        __m512d par = _mm512_permutex2var_pd(kr_lo, perm_a, kr_hi), pai = _mm512_permutex2var_pd(ki_lo, perm_a, ki_hi);
        __m512d pbr = _mm512_permutex2var_pd(kr_lo, perm_b, kr_hi), pbi = _mm512_permutex2var_pd(ki_lo, perm_b, ki_hi);
        __m512d z0r = _mm512_fmadd_pd(lbr, par, _mm512_mul_pd(lbi, pai));
        __m512d z0i = _mm512_fmsub_pd(lbr, pai, _mm512_mul_pd(lbi, par));
        __m512d z1r = _mm512_fmadd_pd(lar, pbr, _mm512_mul_pd(lai, pbi));
        __m512d z1i = _mm512_fmsub_pd(lar, pbi, _mm512_mul_pd(lai, pbr));
        __m512d sum_r = _mm512_add_pd(z0r, z1r), sum_i = _mm512_add_pd(z0i, z1i);
        __m512d dif_r = _mm512_sub_pd(z0r, z1r), dif_i = _mm512_sub_pd(z0i, z1i);
        for (size_t g = 0; g < grp_len; g++) {
            __m512d vr = odd_y[g] ? dif_r : sum_r;
            __m512d vi = odd_y[g] ? dif_i : sum_i;
            __m512d flip_s = _mm512_castsi512_pd(_mm512_set1_epi64((int64_t)((uint64_t)parity64(blk_base & hi_masks[g]) << 63)));
            __m512d sv = _mm512_xor_pd(sign_even[g], flip_s);
            avx512_neumaier_add(&acc_r[g], &comp_r[g], _mm512_mul_pd(vr, sv));
            avx512_neumaier_add(&acc_i[g], &comp_i[g], _mm512_mul_pd(vi, sv));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_re[g] = avx512_neumaier_hsum(acc_r[g], comp_r[g]);
        out_im[g] = avx512_neumaier_hsum(acc_i[g], comp_i[g]);
    }
}
#endif

static void pauli_inner_product_kernel(
    const char *bra_state, const char *ket_state, size_t width, size_t rows,
    const char *flip_buf, const char *sign_buf, const char *y_buf,
    size_t num_terms, char *out_re_buf, char *out_im_buf
)
{
    const size_t row_bytes = width * sizeof(Complex);
    const int par_rows = (rows >= 4) && (rows * width >= OMP_TOTAL_THRESHOLD);
    const int par_inner = (!par_rows) && (width >= OMP_WIDTH_THRESHOLD);
    (void)par_rows;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        const char *row_bra = bra_state + (size_t)b * row_bytes;
        const char *row_ket = ket_state + (size_t)b * row_bytes;
        size_t m = 0;
        while (m < num_terms) {
            uint64_t flip = load_u64(flip_buf, m);
            size_t grp_end = m + 1;
            while (grp_end < num_terms && (grp_end - m) < 8 && load_u64(flip_buf, grp_end) == flip) {
                grp_end++;
            }
            size_t grp_len = grp_end - m;
            uint64_t signs[8];
            uint32_t y_cnts[8];
            double re_s[8] = {0}, re_c[8] = {0}, im_s[8] = {0}, im_c[8] = {0};
            for (size_t g = 0; g < grp_len; g++) {
                signs[g] = load_u64(sign_buf, m + g);
                y_cnts[g] = load_u32(y_buf, m + g);
            }
            if (flip == 0) {
#if OPENQML_CAN_AVX512_RUNTIME
                if (_openqml_has_avx512() && width >= 8u && (((uintptr_t)row_bra & 7u) == 0u) && (((uintptr_t)row_ket & 7u) == 0u)) {
                    const size_t chunk = 256u;
#ifdef _OPENMP
                    if (par_inner && width >= chunk) {
                        const size_t n_chunks = width / chunk;
                        #pragma omp parallel
                        {
                            double tr_s[8] = {0}, tr_c[8] = {0}, ti_s[8] = {0}, ti_c[8] = {0};
                            #pragma omp for schedule(static) nowait
                            for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                                size_t st = (size_t)ch * chunk;
                                double vr[8] = {0}, vi[8] = {0};
                                avx512_pauli_inner_flip0_chunk(row_bra, row_ket, st, st + chunk, signs, grp_len, vr, vi);
                                for (size_t g = 0; g < grp_len; g++) {
                                    neumaier_add(&tr_s[g], &tr_c[g], vr[g]);
                                    neumaier_add(&ti_s[g], &ti_c[g], vi[g]);
                                }
                            }
                            #pragma omp critical
                            {
                                for (size_t g = 0; g < grp_len; g++) {
                                    neumaier_add(&re_s[g], &re_c[g], tr_s[g]);
                                    neumaier_add(&re_s[g], &re_c[g], tr_c[g]);
                                    neumaier_add(&im_s[g], &im_c[g], ti_s[g]);
                                    neumaier_add(&im_s[g], &im_c[g], ti_c[g]);
                                }
                            }
                        }
                    } else
#endif
                    {
                        for (size_t st = 0; st < width; st += chunk) {
                            size_t en = (width - st < chunk) ? width : (st + chunk);
                            double vr[8] = {0}, vi[8] = {0};
                            avx512_pauli_inner_flip0_chunk(row_bra, row_ket, st, en, signs, grp_len, vr, vi);
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&re_s[g], &re_c[g], vr[g]);
                                neumaier_add(&im_s[g], &im_c[g], vi[g]);
                            }
                        }
                    }
                } else
#endif
#ifdef _OPENMP
                if (par_inner) {
                    #pragma omp parallel
                    {
                        double tr_s[8] = {0}, tr_c[8] = {0}, ti_s[8] = {0}, ti_c[8] = {0};
                        #pragma omp for schedule(static) nowait
                        for (int64_t idx = 0; idx < (int64_t)width; idx++) {
                            Complex la = load_complex(row_bra, (size_t)idx);
                            Complex ps = load_complex(row_ket, (size_t)idx);
                            double zr = la.real * ps.real + la.imag * ps.imag;
                            double zi = la.real * ps.imag - la.imag * ps.real;
                            for (size_t g = 0; g < grp_len; g++) {
                                uint32_t neg = parity64((uint64_t)idx & signs[g]);
                                neumaier_add(&tr_s[g], &tr_c[g], neg ? -zr : zr);
                                neumaier_add(&ti_s[g], &ti_c[g], neg ? -zi : zi);
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&re_s[g], &re_c[g], tr_s[g]);
                                neumaier_add(&re_s[g], &re_c[g], tr_c[g]);
                                neumaier_add(&im_s[g], &im_c[g], ti_s[g]);
                                neumaier_add(&im_s[g], &im_c[g], ti_c[g]);
                            }
                        }
                    }
                } else
#endif
                {
                    for (size_t idx = 0; idx < width; idx++) {
                        Complex la = load_complex(row_bra, idx);
                        Complex ps = load_complex(row_ket, idx);
                        double zr = la.real * ps.real + la.imag * ps.imag;
                        double zi = la.real * ps.imag - la.imag * ps.real;
                        for (size_t g = 0; g < grp_len; g++) {
                            uint32_t neg = parity64((uint64_t)idx & signs[g]);
                            neumaier_add(&re_s[g], &re_c[g], neg ? -zr : zr);
                            neumaier_add(&im_s[g], &im_c[g], neg ? -zi : zi);
                        }
                    }
                }
            } else {
                uint64_t pivot = highest_bit64(flip);
                uint64_t low_mask = pivot - 1;
                size_t half = width >> 1;
                int odd_y[8];
                for (size_t g = 0; g < grp_len; g++) {
                    odd_y[g] = (int)(y_cnts[g] & 1u);
                }
#if OPENQML_CAN_AVX512_RUNTIME
                if (_openqml_has_avx512() && half >= 8u && (((uintptr_t)row_bra & 7u) == 0u) && (((uintptr_t)row_ket & 7u) == 0u)) {
                    const size_t chunk = 256u;
                    const int use_high = (low_mask >= 7u);
#ifdef _OPENMP
                    if (par_inner && half >= chunk) {
                        const size_t n_chunks = half / chunk;
                        #pragma omp parallel
                        {
                            double tr_s[8] = {0}, tr_c[8] = {0}, ti_s[8] = {0}, ti_c[8] = {0};
                            #pragma omp for schedule(static) nowait
                            for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                                size_t st = (size_t)ch * chunk;
                                double vr[8] = {0}, vi[8] = {0};
                                if (use_high) {
                                    avx512_pauli_inner_flip_chunk(row_bra, row_ket, st, st + chunk, flip, low_mask, signs, odd_y, grp_len, vr, vi);
                                } else {
                                    avx512_pauli_inner_flip_low_chunk(row_bra, row_ket, st, st + chunk, flip, low_mask, signs, odd_y, grp_len, vr, vi);
                                }
                                for (size_t g = 0; g < grp_len; g++) {
                                    neumaier_add(&tr_s[g], &tr_c[g], vr[g]);
                                    neumaier_add(&ti_s[g], &ti_c[g], vi[g]);
                                }
                            }
                            #pragma omp critical
                            {
                                for (size_t g = 0; g < grp_len; g++) {
                                    neumaier_add(&re_s[g], &re_c[g], tr_s[g]);
                                    neumaier_add(&re_s[g], &re_c[g], tr_c[g]);
                                    neumaier_add(&im_s[g], &im_c[g], ti_s[g]);
                                    neumaier_add(&im_s[g], &im_c[g], ti_c[g]);
                                }
                            }
                        }
                    } else
#endif
                    {
                        for (size_t st = 0; st < half; st += chunk) {
                            size_t en = (half - st < chunk) ? half : (st + chunk);
                            double vr[8] = {0}, vi[8] = {0};
                            if (use_high) {
                                avx512_pauli_inner_flip_chunk(row_bra, row_ket, st, en, flip, low_mask, signs, odd_y, grp_len, vr, vi);
                            } else {
                                avx512_pauli_inner_flip_low_chunk(row_bra, row_ket, st, en, flip, low_mask, signs, odd_y, grp_len, vr, vi);
                            }
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&re_s[g], &re_c[g], vr[g]);
                                neumaier_add(&im_s[g], &im_c[g], vi[g]);
                            }
                        }
                    }
                } else
#endif
#ifdef _OPENMP
                if (par_inner) {
                    #pragma omp parallel
                    {
                        double tr_s[8] = {0}, tr_c[8] = {0}, ti_s[8] = {0}, ti_c[8] = {0};
                        #pragma omp for schedule(static) nowait
                        for (int64_t k = 0; k < (int64_t)half; k++) {
                            uint64_t ku = (uint64_t)k;
                            uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
                            uint64_t partner = idx ^ flip;
                            Complex la = load_complex(row_bra, (size_t)idx);
                            Complex lb = load_complex(row_bra, (size_t)partner);
                            Complex pa = load_complex(row_ket, (size_t)idx);
                            Complex pb = load_complex(row_ket, (size_t)partner);
                            double z0r = lb.real * pa.real + lb.imag * pa.imag;
                            double z0i = lb.real * pa.imag - lb.imag * pa.real;
                            double z1r = la.real * pb.real + la.imag * pb.imag;
                            double z1i = la.real * pb.imag - la.imag * pb.real;
                            double sum_r = z0r + z1r, sum_i = z0i + z1i;
                            double dif_r = z0r - z1r, dif_i = z0i - z1i;
                            for (size_t g = 0; g < grp_len; g++) {
                                double vr = odd_y[g] ? dif_r : sum_r;
                                double vi = odd_y[g] ? dif_i : sum_i;
                                if (parity64(idx & signs[g])) {
                                    vr = -vr;
                                    vi = -vi;
                                }
                                neumaier_add(&tr_s[g], &tr_c[g], vr);
                                neumaier_add(&ti_s[g], &ti_c[g], vi);
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&re_s[g], &re_c[g], tr_s[g]);
                                neumaier_add(&re_s[g], &re_c[g], tr_c[g]);
                                neumaier_add(&im_s[g], &im_c[g], ti_s[g]);
                                neumaier_add(&im_s[g], &im_c[g], ti_c[g]);
                            }
                        }
                    }
                } else
#endif
                {
                    for (size_t k = 0; k < half; k++) {
                        uint64_t ku = (uint64_t)k;
                        uint64_t idx = ((ku & ~low_mask) << 1) | (ku & low_mask);
                        uint64_t partner = idx ^ flip;
                        Complex la = load_complex(row_bra, (size_t)idx);
                        Complex lb = load_complex(row_bra, (size_t)partner);
                        Complex pa = load_complex(row_ket, (size_t)idx);
                        Complex pb = load_complex(row_ket, (size_t)partner);
                        double z0r = lb.real * pa.real + lb.imag * pa.imag;
                        double z0i = lb.real * pa.imag - lb.imag * pa.real;
                        double z1r = la.real * pb.real + la.imag * pb.imag;
                        double z1i = la.real * pb.imag - la.imag * pb.real;
                        double sum_r = z0r + z1r, sum_i = z0i + z1i;
                        double dif_r = z0r - z1r, dif_i = z0i - z1i;
                        for (size_t g = 0; g < grp_len; g++) {
                            double vr = odd_y[g] ? dif_r : sum_r;
                            double vi = odd_y[g] ? dif_i : sum_i;
                            if (parity64(idx & signs[g])) {
                                vr = -vr;
                                vi = -vi;
                            }
                            neumaier_add(&re_s[g], &re_c[g], vr);
                            neumaier_add(&im_s[g], &im_c[g], vi);
                        }
                    }
                }
            }
            for (size_t g = 0; g < grp_len; g++) {
                double sr = re_s[g] + re_c[g];
                double si = im_s[g] + im_c[g];
                double out_r, out_i;
                switch (y_cnts[g] & 3u) {
                    case 0: out_r = sr; out_i = si; break;
                    case 1: out_r = -si; out_i = sr; break;
                    case 2: out_r = -sr; out_i = -si; break;
                    default: out_r = si; out_i = -sr; break;
                }
                store_double(out_re_buf, (size_t)b * num_terms + m + g, out_r);
                store_double(out_im_buf, (size_t)b * num_terms + m + g, out_i);
            }
            m = grp_end;
        }
    }
}


#if OPENQML_CAN_AVX2_RUNTIME
static inline OPENQML_AVX2_TARGET double hsum_m256d(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}
#endif

#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET void avx2_expectation_pauli_z_chunk(
    const char *row_state, size_t start, size_t end,
    const uint64_t masks[8], size_t grp_len, double out_vals[8]
)
{
    static const double s_table[4][4] = {
        { 1.0,  1.0,  1.0,  1.0},
        { 1.0,  1.0, -1.0, -1.0},
        { 1.0, -1.0,  1.0, -1.0},
        { 1.0, -1.0, -1.0,  1.0}
    };
    const __m256d vsign = _mm256_set1_pd(-0.0);
    __m256d sign_even[8];
    __m256d sign_odd[8];
    __m256d acc[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        sign_even[g] = _mm256_loadu_pd(s_table[masks[g] & 3u]);
        sign_odd[g] = _mm256_xor_pd(sign_even[g], vsign);
        acc[g] = _mm256_setzero_pd();
        hi_masks[g] = masks[g] & ~(uint64_t)3u;
    }
    const double *sp = (const double *)(const void *)(row_state + start * sizeof(Complex));
    for (size_t idx = start; idx < end; idx += 4, sp += 8) {
        __m256d v0 = _mm256_loadu_pd(sp);
        __m256d v1 = _mm256_loadu_pd(sp + 4);
        __m256d sq0 = _mm256_mul_pd(v0, v0);
        __m256d sq1 = _mm256_mul_pd(v1, v1);
        __m256d probs = _mm256_hadd_pd(sq0, sq1);
        for (size_t g = 0; g < grp_len; g++) {
            __m256d sv = parity64((uint64_t)idx & hi_masks[g]) ? sign_odd[g] : sign_even[g];
            acc[g] = _mm256_add_pd(acc[g], _mm256_mul_pd(probs, sv));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_vals[g] = hsum_m256d(acc[g]);
    }
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_expectation_pauli_z_chunk(
    const char *row_state, size_t start, size_t end,
    const uint64_t masks[8], size_t grp_len, double out_vals[8]
)
{
    static const double s_table[8][8] = {
        { 1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0},
        { 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0},
        { 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0},
        { 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0},
        { 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0},
        { 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0},
        { 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0},
        { 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0}
    };
    const __m512d vsign = _mm512_set1_pd(-0.0);
    const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    __m512d sign_even[8];
    __m512d sign_odd[8];
    __m512d acc[8];
    __m512d comp[8];
    uint64_t hi_masks[8];
    for (size_t g = 0; g < grp_len; g++) {
        sign_even[g] = _mm512_loadu_pd(s_table[masks[g] & 7u]);
        sign_odd[g] = _mm512_xor_pd(sign_even[g], vsign);
        acc[g] = _mm512_setzero_pd();
        comp[g] = _mm512_setzero_pd();
        hi_masks[g] = masks[g] & ~(uint64_t)7u;
    }
    const double *sp = (const double *)(const void *)(row_state + start * sizeof(Complex));
    for (size_t idx = start; idx < end; idx += 8, sp += 16) {
        __m512d v0 = _mm512_loadu_pd(sp);
        __m512d v1 = _mm512_loadu_pd(sp + 8);
        __m512d sq0 = _mm512_mul_pd(v0, v0);
        __m512d sq1 = _mm512_mul_pd(v1, v1);
        __m512d probs = _mm512_add_pd(
            _mm512_permutex2var_pd(sq0, idx_re, sq1),
            _mm512_permutex2var_pd(sq0, idx_im, sq1)
        );
        for (size_t g = 0; g < grp_len; g++) {
            __m512d sv = parity64((uint64_t)idx & hi_masks[g]) ? sign_odd[g] : sign_even[g];
            avx512_neumaier_add(&acc[g], &comp[g], _mm512_mul_pd(probs, sv));
        }
    }
    for (size_t g = 0; g < grp_len; g++) {
        out_vals[g] = avx512_neumaier_hsum(acc[g], comp[g]);
    }
}
#endif

static void expectation_pauli_z_kernel(
    const char *state, size_t width, size_t rows,
    const char *mask_buf, size_t num_masks, char *out_buf
)
{
    const size_t row_bytes = width * sizeof(Complex);
    const int par_rows = should_par_rows(rows, width, OMP_Z_TOTAL_THRESHOLD);
    const int par_inner = (!par_rows) && (width >= OMP_Z_TOTAL_THRESHOLD);
    (void)par_rows;
    (void)par_inner;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(par_rows)
#endif
    for (int64_t b = 0; b < (int64_t)rows; b++) {
        const char *row_state = state + (size_t)b * row_bytes;
        for (size_t m = 0; m < num_masks; m += 8) {
            size_t grp_len = (num_masks - m < 8) ? (num_masks - m) : 8;
            uint64_t masks[8];
            double sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            double comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (size_t g = 0; g < grp_len; g++) {
                masks[g] = load_u64(mask_buf, m + g);
            }

#if OPENQML_CAN_AVX512_RUNTIME
            if (_openqml_has_avx512() && width >= 8 && (((uintptr_t)row_state & 7u) == 0u)) {
#ifdef _OPENMP
                if (par_inner) {
                    const size_t chunk = 256u;
                    const size_t n_chunks = width / chunk;
                    #pragma omp parallel
                    {
                        double t_sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        double t_comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        #pragma omp for schedule(static) nowait
                        for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                            size_t start = (size_t)ch * chunk;
                            double vals[8] = {0.0};
                            avx512_expectation_pauli_z_chunk(row_state, start, start + chunk, masks, grp_len, vals);
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&t_sums[g], &t_comps[g], vals[g]);
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&sums[g], &comps[g], t_sums[g]);
                                neumaier_add(&sums[g], &comps[g], t_comps[g]);
                            }
                        }
                    }
                } else
#endif
                {
                    const size_t chunk = 256u;
                    for (size_t start = 0; start < width; start += chunk) {
                        size_t end = (width - start < chunk) ? width : (start + chunk);
                        double vals[8] = {0.0};
                        avx512_expectation_pauli_z_chunk(row_state, start, end, masks, grp_len, vals);
                        for (size_t g = 0; g < grp_len; g++) {
                            neumaier_add(&sums[g], &comps[g], vals[g]);
                        }
                    }
                }
            } else
#endif
#if OPENQML_CAN_AVX2_RUNTIME
            if (_openqml_has_avx2_fma() && width >= 4 && (((uintptr_t)row_state & 7u) == 0u)) {
#ifdef _OPENMP
                if (par_inner) {
                    const size_t chunk = 256u;
                    const size_t n_chunks = width / chunk;
                    #pragma omp parallel
                    {
                        double t_sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        double t_comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        #pragma omp for schedule(static) nowait
                        for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                            size_t start = (size_t)ch * chunk;
                            double vals[8] = {0.0};
                            avx2_expectation_pauli_z_chunk(row_state, start, start + chunk, masks, grp_len, vals);
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&t_sums[g], &t_comps[g], vals[g]);
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&sums[g], &comps[g], t_sums[g]);
                                neumaier_add(&sums[g], &comps[g], t_comps[g]);
                            }
                        }
                    }
                } else
#endif
                {
                    const size_t chunk = 256u;
                    for (size_t start = 0; start < width; start += chunk) {
                        size_t end = (width - start < chunk) ? width : (start + chunk);
                        double vals[8] = {0.0};
                        avx2_expectation_pauli_z_chunk(row_state, start, end, masks, grp_len, vals);
                        for (size_t g = 0; g < grp_len; g++) {
                            neumaier_add(&sums[g], &comps[g], vals[g]);
                        }
                    }
                }
            } else
#endif
            {
#ifdef _OPENMP
                if (par_inner) {
                    #pragma omp parallel
                    {
                        double t_sums[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        double t_comps[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        #pragma omp for schedule(static) nowait
                        for (int64_t idx = 0; idx < (int64_t)width; idx++) {
                            Complex v = load_complex(row_state, (size_t)idx);
                            double prob = v.real * v.real + v.imag * v.imag;
                            for (size_t g = 0; g < grp_len; g++) {
                                double val = parity64((uint64_t)idx & masks[g]) ? -prob : prob;
                                neumaier_add(&t_sums[g], &t_comps[g], val);
                            }
                        }
                        #pragma omp critical
                        {
                            for (size_t g = 0; g < grp_len; g++) {
                                neumaier_add(&sums[g], &comps[g], t_sums[g]);
                                neumaier_add(&sums[g], &comps[g], t_comps[g]);
                            }
                        }
                    }
                } else
#endif
                {
                    for (size_t idx = 0; idx < width; idx++) {
                        Complex v = load_complex(row_state, idx);
                        double prob = v.real * v.real + v.imag * v.imag;
                        for (size_t g = 0; g < grp_len; g++) {
                            double val = parity64((uint64_t)idx & masks[g]) ? -prob : prob;
                            neumaier_add(&sums[g], &comps[g], val);
                        }
                    }
                }
            }

            for (size_t g = 0; g < grp_len; g++) {
                store_double(out_buf, (size_t)b * num_masks + m + g, sums[g] + comps[g]);
            }
        }
    }
}

static const char *strip_native_format_prefix(const char *fmt)
{
    if (!fmt) {
        return NULL;
    }
    if (fmt[0] == '@' || fmt[0] == '=') {
        return fmt + 1;
    }
    if (fmt[0] == '<' || fmt[0] == '>') {
        const uint16_t probe = 1u;
        const int is_le = (*((const uint8_t *)&probe) == 1u);
        if ((fmt[0] == '<' && is_le) || (fmt[0] == '>' && !is_le)) {
            return fmt + 1;
        }
        return NULL;
    }
    return fmt;
}

static int is_complex128(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt && strcmp(fmt, "Zd") == 0 && view->itemsize == sizeof(Complex);
}

static int is_float64(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt && strcmp(fmt, "d") == 0 && view->itemsize == sizeof(double);
}

static int is_u64(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt &&
           (strcmp(fmt, "Q") == 0 || strcmp(fmt, "L") == 0) &&
           view->itemsize == sizeof(uint64_t);
}

static int is_u32(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt &&
           (strcmp(fmt, "I") == 0 || strcmp(fmt, "L") == 0) &&
           view->itemsize == sizeof(uint32_t);
}

static int is_int32(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt &&
           (strcmp(fmt, "i") == 0 || strcmp(fmt, "l") == 0) &&
           view->itemsize == sizeof(int32_t);
}

static int is_int64(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt &&
           (strcmp(fmt, "q") == 0 || strcmp(fmt, "l") == 0) &&
           view->itemsize == sizeof(int64_t);
}

static int is_int8(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt &&
           strcmp(fmt, "b") == 0 &&
           view->itemsize == sizeof(int8_t);
}

static int is_uint8(const Py_buffer *view)
{
    const char *fmt = strip_native_format_prefix(view->format);
    return fmt &&
           strcmp(fmt, "B") == 0 &&
           view->itemsize == sizeof(uint8_t);
}

static int power_of_two(Py_ssize_t value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

static int compute_state_rows(const Py_buffer *state, Py_ssize_t width, size_t *out_rows)
{
    if (width <= 0 || (size_t)width > SIZE_MAX / sizeof(Complex)) {
        return 0;
    }
    size_t rows = 1;
    int zero_axis = 0;
    for (int axis = 0; axis < state->ndim - 1; axis++) {
        Py_ssize_t d = state->shape[axis];
        if (d < 0) {
            return 0;
        }
        if (d == 0) {
            zero_axis = 1;
            rows = 0;
        } else if (!zero_axis) {
            if (rows > SIZE_MAX / (size_t)d) {
                return 0;
            }
            rows *= (size_t)d;
        }
    }
    const size_t row_bytes = (size_t)width * sizeof(Complex);
    if (rows > 0 && row_bytes > SIZE_MAX / rows) {
        return 0;
    }
    if (state->len < 0 || (size_t)state->len != rows * row_bytes) {
        return 0;
    }
    *out_rows = rows;
    return 1;
}

static inline int double_buffer_matches_grid(Py_ssize_t len, size_t rows, size_t cols)
{
    if (len < 0 || ((size_t)len % sizeof(double)) != 0) {
        return 0;
    }
    const size_t n_elems = (size_t)len / sizeof(double);
    if (cols == 0) {
        return n_elems == 0;
    }
    return (n_elems % cols == 0) && (n_elems / cols == rows);
}

static int overlap(const Py_buffer *a, const Py_buffer *b)
{
    if (a->len <= 0 || b->len <= 0) {
        return 0;
    }
    const uintptr_t x = (uintptr_t)a->buf;
    const uintptr_t y = (uintptr_t)b->buf;
    return x <= y ? y - x < (size_t)a->len : x - y < (size_t)b->len;
}

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET int avx512_all_finite_doubles(const double *ptr, size_t n_doubles)
{
    const __m512d zero = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 32u <= n_doubles; i += 32u) {
        __m512d v0 = _mm512_loadu_pd(ptr + i);
        __m512d v1 = _mm512_loadu_pd(ptr + i + 8u);
        __m512d v2 = _mm512_loadu_pd(ptr + i + 16u);
        __m512d v3 = _mm512_loadu_pd(ptr + i + 24u);
        __mmask8 m0 = _mm512_cmp_pd_mask(_mm512_sub_pd(v0, v0), zero, _CMP_EQ_OQ);
        __mmask8 m1 = _mm512_cmp_pd_mask(_mm512_sub_pd(v1, v1), zero, _CMP_EQ_OQ);
        __mmask8 m2 = _mm512_cmp_pd_mask(_mm512_sub_pd(v2, v2), zero, _CMP_EQ_OQ);
        __mmask8 m3 = _mm512_cmp_pd_mask(_mm512_sub_pd(v3, v3), zero, _CMP_EQ_OQ);
        if ((m0 & m1 & m2 & m3) != 0xFFu) {
            return 0;
        }
    }
    for (; i + 8u <= n_doubles; i += 8u) {
        __m512d v = _mm512_loadu_pd(ptr + i);
        if (_mm512_cmp_pd_mask(_mm512_sub_pd(v, v), zero, _CMP_EQ_OQ) != 0xFFu) {
            return 0;
        }
    }
    for (; i < n_doubles; ++i) {
        if (!isfinite(ptr[i])) {
            return 0;
        }
    }
    return 1;
}
#endif

static int finite_buffer(const Py_buffer *view)
{
    const size_t n_doubles = (size_t)view->len / sizeof(double);
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && (((uintptr_t)view->buf & 7u) == 0u) && n_doubles >= 8u) {
        return avx512_all_finite_doubles((const double *)view->buf, n_doubles);
    }
#endif
    const size_t count = (size_t)view->len / sizeof(Complex);
    for (size_t i = 0; i < count; i++) {
        Complex value = load_complex(view->buf, i);
        if (!isfinite(value.real) || !isfinite(value.imag)) {
            return 0;
        }
    }
    return 1;
}

static int finite_double_buffer(const Py_buffer *view)
{
    const size_t count = (size_t)view->len / sizeof(double);
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512() && (((uintptr_t)view->buf & 7u) == 0u) && count >= 8u) {
        return avx512_all_finite_doubles((const double *)view->buf, count);
    }
#endif
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(load_double(view->buf, i))) {
            return 0;
        }
    }
    return 1;
}

static PyObject *apply(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *matrix_object, *output_object, *result = NULL;
    Py_ssize_t first, second;
    int trusted = 0, finite;
    Py_buffer state = {0}, matrix = {0}, output = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOOnn|p", &state_object, &matrix_object, &output_object,
                          &first, &second, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags) ||
        PyObject_GetBuffer(matrix_object, &matrix, flags) ||
        PyObject_GetBuffer(output_object, &output, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    Py_ssize_t dimension = second ? 4 : 2;
    if (!is_complex128(&state) || !is_complex128(&matrix) || !is_complex128(&output) ||
        state.ndim < 1 || state.len < 0 || matrix.ndim < 2 ||
        matrix.shape[matrix.ndim - 2] != dimension || matrix.shape[matrix.ndim - 1] != dimension ||
        output.ndim != state.ndim || output.len != state.len ||
        overlap(&state, &output) || overlap(&matrix, &output)) {
        PyErr_SetString(PyExc_ValueError, "Expected separate contiguous complex128 gate buffers.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    for (int axis = 0; axis < state.ndim; axis++) {
        if (state.shape[axis] != output.shape[axis]) {
            PyErr_SetString(PyExc_ValueError, "Output shape must match the state buffer.");
            goto cleanup;
        }
    }
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows) ||
        !power_of_two(first) || first >= width ||
        (second && (!power_of_two(second) || second >= width || first == second))) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width or gate wire mask.");
        goto cleanup;
    }
    const size_t row_bytes = (size_t)width * sizeof(Complex);
    const size_t matrix_bytes = (size_t)dimension * (size_t)dimension * sizeof(Complex);
    const int batched = matrix.ndim > 2;
    int shape_matches = !batched || matrix.ndim == state.ndim + 1;
    for (int axis = 0; batched && shape_matches && axis < state.ndim - 1; axis++) {
        shape_matches = state.shape[axis] == matrix.shape[axis];
    }
    if (!shape_matches || (size_t)matrix.len % matrix_bytes != 0 ||
        (size_t)matrix.len / matrix_bytes != (batched ? rows : 1)) {
        PyErr_SetString(PyExc_ValueError, "Gate matrix batches must match the state rows.");
        goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    finite = trusted || (finite_buffer(&matrix) && finite_buffer(&state));
    if (finite) {
        const size_t omp_thresh = second ? OMP_2Q_TOTAL_THRESHOLD : OMP_TOTAL_THRESHOLD;
        const int par_rows = should_par_rows(rows, (size_t)width, omp_thresh);
        const int allow_inner = !par_rows;
        Complex shared_coeffs[16];
        if (!batched) {
            memcpy(shared_coeffs, matrix.buf, matrix_bytes);
        }
        (void)par_rows;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_rows)
#endif
        for (int64_t row = 0; row < (int64_t)rows; row++) {
            Complex row_coeffs[16];
            const Complex *coeffs_ptr = shared_coeffs;
            if (batched) {
                memcpy(row_coeffs, (const char *)matrix.buf + (size_t)row * matrix_bytes, matrix_bytes);
                coeffs_ptr = row_coeffs;
            }
            apply_gate_row(
                (const char *)state.buf + (size_t)row * row_bytes,
                (char *)output.buf + (size_t)row * row_bytes,
                (size_t)width, (size_t)first, (size_t)second, coeffs_ptr, allow_inner
            );
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "Gate buffers must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (output.obj) PyBuffer_Release(&output);
    if (matrix.obj) PyBuffer_Release(&matrix);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_three_qubit_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *matrix_object, *output_object, *result = NULL;
    Py_ssize_t mask0, mask1, mask2;
    int trusted = 0, finite;
    Py_buffer state = {0}, matrix = {0}, output = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOOnnn|p", &state_object, &matrix_object, &output_object,
                          &mask0, &mask1, &mask2, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags) ||
        PyObject_GetBuffer(matrix_object, &matrix, flags) ||
        PyObject_GetBuffer(output_object, &output, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_complex128(&matrix) || !is_complex128(&output) ||
        state.ndim < 1 || state.len < 0 || matrix.ndim < 2 ||
        matrix.shape[matrix.ndim - 2] != 8 || matrix.shape[matrix.ndim - 1] != 8 ||
        output.ndim != state.ndim || output.len != state.len ||
        (overlap(&state, &output) && state.buf != output.buf) ||
        overlap(&matrix, &output)) {
        PyErr_SetString(PyExc_ValueError, "Expected contiguous complex128 buffers for 3-qubit gate.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    for (int axis = 0; axis < state.ndim; axis++) {
        if (state.shape[axis] != output.shape[axis]) {
            PyErr_SetString(PyExc_ValueError, "Output shape must match the state buffer.");
            goto cleanup;
        }
    }
    size_t rows = 0;
    if (!power_of_two(width) || width < 8 ||
        !compute_state_rows(&state, width, &rows) ||
        !power_of_two(mask0) || !power_of_two(mask1) || !power_of_two(mask2) ||
        mask0 >= width || mask1 >= width || mask2 >= width ||
        mask0 == mask1 || mask0 == mask2 || mask1 == mask2) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width or 3-qubit wire masks.");
        goto cleanup;
    }
    const size_t row_bytes = (size_t)width * sizeof(Complex);
    const size_t matrix_bytes = 64 * sizeof(Complex);
    const int batched = matrix.ndim > 2;
    int shape_matches = !batched || matrix.ndim == state.ndim + 1;
    for (int axis = 0; batched && shape_matches && axis < state.ndim - 1; axis++) {
        shape_matches = state.shape[axis] == matrix.shape[axis];
    }
    if (!shape_matches || (size_t)matrix.len % matrix_bytes != 0 ||
        (size_t)matrix.len / matrix_bytes != (batched ? rows : 1)) {
        PyErr_SetString(PyExc_ValueError, "3-qubit gate matrix batches must match the state rows.");
        goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    finite = trusted || (finite_buffer(&matrix) && finite_buffer(&state));
    if (finite) {
        const int par_rows = should_par_rows(rows, (size_t)width, OMP_3Q_TOTAL_THRESHOLD);
        const int allow_inner = !par_rows;
        Complex shared_coeffs[64];
        if (!batched) {
            memcpy(shared_coeffs, matrix.buf, matrix_bytes);
        }
        (void)par_rows;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_rows)
#endif
        for (int64_t row = 0; row < (int64_t)rows; row++) {
            Complex row_coeffs[64];
            const Complex *coeffs_ptr = shared_coeffs;
            if (batched) {
                memcpy(row_coeffs, (const char *)matrix.buf + (size_t)row * matrix_bytes, matrix_bytes);
                coeffs_ptr = row_coeffs;
            }
            apply_3q_row(
                (const char *)state.buf + (size_t)row * row_bytes,
                (char *)output.buf + (size_t)row * row_bytes,
                (size_t)width, (size_t)mask0, (size_t)mask1, (size_t)mask2, coeffs_ptr, allow_inner
            );
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "3-qubit gate buffers must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (output.obj) PyBuffer_Release(&output);
    if (matrix.obj) PyBuffer_Release(&matrix);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_rz(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *angles_object, *result = NULL;
    Py_ssize_t mask;
    int trusted = 0, finite = 1, batched_angles = 0;
    double scalar_angle = 0.0;
    Py_buffer state = {0}, angles = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OnO|p", &state_object, &mask, &angles_object, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || state.ndim < 1 || state.len < 0) {
        PyErr_SetString(PyExc_ValueError, "Expected writable contiguous complex128 state buffer.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows) ||
        !power_of_two(mask) || mask >= width) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width or RZ wire mask.");
        goto cleanup;
    }

    if (PyFloat_Check(angles_object) || PyLong_Check(angles_object)) {
        scalar_angle = PyFloat_AsDouble(angles_object);
        if (PyErr_Occurred()) goto cleanup;
    } else {
        if (PyObject_GetBuffer(angles_object, &angles, flags)) goto cleanup;
        if (!is_float64(&angles) || angles.len < 0 || overlap(&state, &angles)) {
            PyErr_SetString(PyExc_ValueError, "angles must be separate contiguous float64 buffer.");
            goto cleanup;
        }
        size_t n_ang = (size_t)angles.len / sizeof(double);
        if (n_ang == 1) {
            scalar_angle = load_double(angles.buf, 0);
        } else if (n_ang == rows) {
            batched_angles = 1;
        } else {
            PyErr_SetString(PyExc_ValueError, "angles length must be 1 or match state batch rows.");
            goto cleanup;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) &&
                 (batched_angles ? finite_double_buffer(&angles) : isfinite(scalar_angle));
    }
    if (finite && rows > 0) {
        apply_rz_kernel(state.buf, (size_t)width, rows, (size_t)mask,
                        batched_angles ? (const char *)angles.buf : NULL, batched_angles, scalar_angle);
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "RZ buffers and angles must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (angles.obj) PyBuffer_Release(&angles);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_rzz(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *angles_object, *result = NULL;
    Py_ssize_t mask_a, mask_b;
    int trusted = 0, finite = 1, batched_angles = 0;
    double scalar_angle = 0.0;
    Py_buffer state = {0}, angles = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OnnO|p", &state_object, &mask_a, &mask_b, &angles_object, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || state.ndim < 1 || state.len < 0) {
        PyErr_SetString(PyExc_ValueError, "Expected writable contiguous complex128 state buffer.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows) ||
        !power_of_two(mask_a) || !power_of_two(mask_b) ||
        mask_a >= width || mask_b >= width || mask_a == mask_b) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width or RZZ wire masks.");
        goto cleanup;
    }
    if (PyFloat_Check(angles_object) || PyLong_Check(angles_object)) {
        scalar_angle = PyFloat_AsDouble(angles_object);
        if (PyErr_Occurred()) goto cleanup;
    } else {
        if (PyObject_GetBuffer(angles_object, &angles, flags)) goto cleanup;
        if (!is_float64(&angles) || angles.len < 0 || overlap(&state, &angles)) {
            PyErr_SetString(PyExc_ValueError, "angles must be separate contiguous float64 buffer.");
            goto cleanup;
        }
        size_t n_ang = (size_t)angles.len / sizeof(double);
        if (n_ang == 1) {
            scalar_angle = load_double(angles.buf, 0);
        } else if (n_ang == rows) {
            batched_angles = 1;
        } else {
            PyErr_SetString(PyExc_ValueError, "angles length must be 1 or match state batch rows.");
            goto cleanup;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) &&
                 (batched_angles ? finite_double_buffer(&angles) : isfinite(scalar_angle));
    }
    if (finite && rows > 0) {
        apply_rzz_kernel(state.buf, (size_t)width, rows, (size_t)mask_a, (size_t)mask_b,
                         batched_angles ? (const char *)angles.buf : NULL, batched_angles, scalar_angle);
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "RZZ buffers and angles must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (angles.obj) PyBuffer_Release(&angles);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_cz(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *result = NULL;
    Py_ssize_t mask_a, mask_b;
    int trusted = 0, finite = 1;
    Py_buffer state = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;
    if (!PyArg_ParseTuple(args, "Onn|p", &state_object, &mask_a, &mask_b, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || state.ndim < 1 || state.len < 0) {
        PyErr_SetString(PyExc_ValueError, "Expected writable contiguous complex128 state buffer.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows) ||
        !power_of_two(mask_a) || !power_of_two(mask_b) ||
        mask_a >= width || mask_b >= width || mask_a == mask_b) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width or CZ wire masks.");
        goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state);
    }
    if (finite && rows > 0) {
        apply_cz_kernel(state.buf, (size_t)width, rows, (size_t)mask_a, (size_t)mask_b);
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "CZ state buffer must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_diagonal_block(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *ones_obj, *a_obj, *b_obj, *cos_obj, *sin_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer state = {0}, ones = {0}, am = {0}, bm = {0}, cosh = {0}, sinh = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOOOOO|p", &state_obj, &ones_obj, &a_obj, &b_obj,
                          &cos_obj, &sin_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(ones_obj, &ones, flags) ||
        PyObject_GetBuffer(a_obj, &am, flags) ||
        PyObject_GetBuffer(b_obj, &bm, flags) ||
        PyObject_GetBuffer(cos_obj, &cosh, flags) ||
        PyObject_GetBuffer(sin_obj, &sinh, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_u64(&ones) || !is_u64(&am) || !is_u64(&bm) ||
        !is_float64(&cosh) || !is_float64(&sinh) ||
        state.ndim < 1 || state.len < 0 || cosh.len < 0 || sinh.len < 0 ||
        ones.ndim != 1 || am.ndim != 1 || bm.ndim != 1 ||
        overlap(&state, &ones) || overlap(&state, &am) || overlap(&state, &bm) ||
        overlap(&state, &cosh) || overlap(&state, &sinh)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for apply_diagonal_block.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "State width must be a power of two.");
        goto cleanup;
    }
    size_t num_gates = (size_t)ones.shape[0];
    if ((size_t)am.shape[0] != num_gates || (size_t)bm.shape[0] != num_gates) {
        PyErr_SetString(PyExc_ValueError, "Mask buffers must have equal length.");
        goto cleanup;
    }
    size_t n_cos = (size_t)cosh.len / sizeof(double);
    size_t n_sin = (size_t)sinh.len / sizeof(double);
    int batched_phases = 0;
    if (n_cos != n_sin) {
        PyErr_SetString(PyExc_ValueError, "cos_half and sin_half must have matching sizes.");
        goto cleanup;
    }
    if (num_gates > 0) {
        if (n_cos == num_gates) {
            batched_phases = 0;
        } else if ((n_cos % num_gates) == 0 && (n_cos / num_gates) == rows) {
            batched_phases = 1;
        } else {
            PyErr_SetString(PyExc_ValueError, "cos_half/sin_half size must be K or rows*K.");
            goto cleanup;
        }
    }
    for (size_t k = 0; k < num_gates; k++) {
        if (load_u64(ones.buf, k) >= (uint64_t)width ||
            load_u64(am.buf, k) >= (uint64_t)width ||
            load_u64(bm.buf, k) >= (uint64_t)width) {
            PyErr_SetString(PyExc_ValueError, "Diagonal block mask exceeds statevector width.");
            goto cleanup;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) && finite_double_buffer(&cosh) && finite_double_buffer(&sinh);
    }
    if (finite && rows > 0 && num_gates > 0) {
        apply_diagonal_block_kernel(
            state.buf, (size_t)width, rows,
            ones.buf, am.buf, bm.buf, cosh.buf, sinh.buf, num_gates, batched_phases
        );
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_diagonal_block buffers must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (sinh.obj) PyBuffer_Release(&sinh);
    if (cosh.obj) PyBuffer_Release(&cosh);
    if (bm.obj) PyBuffer_Release(&bm);
    if (am.obj) PyBuffer_Release(&am);
    if (ones.obj) PyBuffer_Release(&ones);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *pauli_expectation_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *flip_obj, *sign_obj, *y_obj, *out_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer state = {0}, flips = {0}, signs = {0}, y_cnts = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOOOO|p", &state_obj, &flip_obj, &sign_obj, &y_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags) ||
        PyObject_GetBuffer(flip_obj, &flips, flags) ||
        PyObject_GetBuffer(sign_obj, &signs, flags) ||
        PyObject_GetBuffer(y_obj, &y_cnts, flags) ||
        PyObject_GetBuffer(out_obj, &out, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_u64(&flips) || !is_u64(&signs) ||
        !is_u32(&y_cnts) || !is_float64(&out) ||
        state.ndim < 1 || state.len < 0 || flips.ndim != 1 || signs.ndim != 1 || y_cnts.ndim != 1 ||
        overlap(&out, &state) || overlap(&out, &flips) || overlap(&out, &signs) || overlap(&out, &y_cnts)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for pauli_expectation_batch.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "State width must be a power of two.");
        goto cleanup;
    }
    size_t num_terms = (size_t)flips.shape[0];
    if ((size_t)signs.shape[0] != num_terms || (size_t)y_cnts.shape[0] != num_terms) {
        PyErr_SetString(PyExc_ValueError, "flip_masks, sign_masks, and y_counts must have equal length.");
        goto cleanup;
    }
    if (!double_buffer_matches_grid(out.len, rows, num_terms)) {
        PyErr_SetString(PyExc_ValueError, "Output buffer size must match rows * num_terms.");
        goto cleanup;
    }
    for (size_t m = 0; m < num_terms; m++) {
        if (load_u64(flips.buf, m) >= (uint64_t)width || load_u64(signs.buf, m) >= (uint64_t)width) {
            PyErr_SetString(PyExc_ValueError, "Pauli bitmask exceeds statevector width.");
            goto cleanup;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state);
    }
    if (finite && rows > 0 && num_terms > 0) {
        pauli_expectation_kernel(
            state.buf, (size_t)width, rows,
            flips.buf, signs.buf, y_cnts.buf, num_terms, out.buf
        );
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "State buffer must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (y_cnts.obj) PyBuffer_Release(&y_cnts);
    if (signs.obj) PyBuffer_Release(&signs);
    if (flips.obj) PyBuffer_Release(&flips);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *pauli_inner_product_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *bra_obj, *ket_obj, *flip_obj, *sign_obj, *y_obj, *out_re_obj, *out_im_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer bra = {0}, ket = {0}, flips = {0}, signs = {0}, y_cnts = {0}, out_re = {0}, out_im = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOOOOOO|p", &bra_obj, &ket_obj, &flip_obj, &sign_obj,
                          &y_obj, &out_re_obj, &out_im_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(bra_obj, &bra, flags) ||
        PyObject_GetBuffer(ket_obj, &ket, flags) ||
        PyObject_GetBuffer(flip_obj, &flips, flags) ||
        PyObject_GetBuffer(sign_obj, &signs, flags) ||
        PyObject_GetBuffer(y_obj, &y_cnts, flags) ||
        PyObject_GetBuffer(out_re_obj, &out_re, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(out_im_obj, &out_im, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&bra) || !is_complex128(&ket) || !is_u64(&flips) || !is_u64(&signs) ||
        !is_u32(&y_cnts) || !is_float64(&out_re) || !is_float64(&out_im) ||
        bra.ndim < 1 || bra.len < 0 || ket.ndim != bra.ndim || ket.len != bra.len ||
        flips.ndim != 1 || signs.ndim != 1 || y_cnts.ndim != 1 ||
        overlap(&out_re, &out_im) ||
        overlap(&out_re, &bra) || overlap(&out_re, &ket) ||
        overlap(&out_im, &bra) || overlap(&out_im, &ket) ||
        overlap(&out_re, &flips) || overlap(&out_re, &signs) || overlap(&out_re, &y_cnts) ||
        overlap(&out_im, &flips) || overlap(&out_im, &signs) || overlap(&out_im, &y_cnts)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for pauli_inner_product_batch.");
        goto cleanup;
    }
    for (int axis = 0; axis < bra.ndim; axis++) {
        if (bra.shape[axis] != ket.shape[axis]) {
            PyErr_SetString(PyExc_ValueError, "bra and ket shapes must match.");
            goto cleanup;
        }
    }
    Py_ssize_t width = bra.shape[bra.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&bra, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "State width must be a power of two.");
        goto cleanup;
    }
    size_t num_terms = (size_t)flips.shape[0];
    if ((size_t)signs.shape[0] != num_terms || (size_t)y_cnts.shape[0] != num_terms) {
        PyErr_SetString(PyExc_ValueError, "flip_masks, sign_masks, and y_counts must have equal length.");
        goto cleanup;
    }
    if (!double_buffer_matches_grid(out_re.len, rows, num_terms) ||
        !double_buffer_matches_grid(out_im.len, rows, num_terms)) {
        PyErr_SetString(PyExc_ValueError, "Output buffers must match rows * num_terms.");
        goto cleanup;
    }
    for (size_t m = 0; m < num_terms; m++) {
        if (load_u64(flips.buf, m) >= (uint64_t)width || load_u64(signs.buf, m) >= (uint64_t)width) {
            PyErr_SetString(PyExc_ValueError, "Pauli bitmask exceeds statevector width.");
            goto cleanup;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&bra) && finite_buffer(&ket);
    }
    if (finite && rows > 0 && num_terms > 0) {
        pauli_inner_product_kernel(
            bra.buf, ket.buf, (size_t)width, rows,
            flips.buf, signs.buf, y_cnts.buf, num_terms, out_re.buf, out_im.buf
        );
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "bra and ket buffers must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out_im.obj) PyBuffer_Release(&out_im);
    if (out_re.obj) PyBuffer_Release(&out_re);
    if (y_cnts.obj) PyBuffer_Release(&y_cnts);
    if (signs.obj) PyBuffer_Release(&signs);
    if (flips.obj) PyBuffer_Release(&flips);
    if (ket.obj) PyBuffer_Release(&ket);
    if (bra.obj) PyBuffer_Release(&bra);
    return result;
}


static PyObject *expectation_pauli_z_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *masks_obj, *out_obj = Py_None, *alloc_obj = NULL, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer state = {0}, masks = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OO|Op", &state_obj, &masks_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags) ||
        PyObject_GetBuffer(masks_obj, &masks, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_u64(&masks) ||
        state.ndim < 1 || state.len < 0 || masks.ndim != 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid buffers for expectation_pauli_z_batch.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "State width must be a power of two.");
        goto cleanup;
    }
    const size_t num_masks = (size_t)masks.shape[0];
    for (size_t m = 0; m < num_masks; m++) {
        if (load_u64(masks.buf, m) >= (uint64_t)width) {
            PyErr_SetString(PyExc_ValueError, "Pauli Z bitmask exceeds statevector width.");
            goto cleanup;
        }
    }
    const int return_allocated = (out_obj == Py_None);
    if (return_allocated) {
        PyObject *shape_tuple = PyTuple_New(state.ndim);
        if (!shape_tuple) {
            goto cleanup;
        }
        for (int axis = 0; axis < state.ndim - 1; axis++) {
            PyObject *dim = PyLong_FromSsize_t(state.shape[axis]);
            if (!dim) {
                Py_DECREF(shape_tuple);
                goto cleanup;
            }
            PyTuple_SetItem(shape_tuple, axis, dim);
        }
        PyObject *m_dim = PyLong_FromSsize_t((Py_ssize_t)num_masks);
        if (!m_dim) {
            Py_DECREF(shape_tuple);
            goto cleanup;
        }
        PyTuple_SetItem(shape_tuple, state.ndim - 1, m_dim);
        PyObject *np_mod = PyImport_ImportModule("numpy");
        if (!np_mod) {
            Py_DECREF(shape_tuple);
            goto cleanup;
        }
        PyObject *empty_fn = PyObject_GetAttrString(np_mod, "empty");
        Py_DECREF(np_mod);
        if (!empty_fn) {
            Py_DECREF(shape_tuple);
            goto cleanup;
        }
        PyObject *call_args = PyTuple_New(1);
        PyObject *kwargs = PyDict_New();
        PyObject *dtype_str = PyUnicode_FromString("float64");
        if (!call_args || !kwargs || !dtype_str) {
            Py_XDECREF(call_args);
            Py_XDECREF(kwargs);
            Py_XDECREF(dtype_str);
            Py_DECREF(empty_fn);
            Py_DECREF(shape_tuple);
            goto cleanup;
        }
        PyTuple_SetItem(call_args, 0, shape_tuple);
        PyDict_SetItemString(kwargs, "dtype", dtype_str);
        Py_DECREF(dtype_str);
        alloc_obj = PyObject_Call(empty_fn, call_args, kwargs);
        Py_DECREF(empty_fn);
        Py_DECREF(call_args);
        Py_DECREF(kwargs);
        if (!alloc_obj) {
            goto cleanup;
        }
        if (PyObject_GetBuffer(alloc_obj, &out, flags | PyBUF_WRITABLE)) {
            goto cleanup;
        }
    } else {
        if (PyObject_GetBuffer(out_obj, &out, flags | PyBUF_WRITABLE)) {
            goto cleanup;
        }
        int out_shape_ok = is_float64(&out) && out.ndim == state.ndim &&
                           double_buffer_matches_grid(out.len, rows, num_masks) &&
                           !overlap(&out, &state) && !overlap(&out, &masks);
        for (int axis = 0; out_shape_ok && axis < state.ndim - 1; axis++) {
            out_shape_ok = (out.shape[axis] == state.shape[axis]);
        }
        if (out_shape_ok) {
            out_shape_ok = (out.shape[state.ndim - 1] == (Py_ssize_t)num_masks);
        }
        if (!out_shape_ok) {
            PyErr_SetString(PyExc_ValueError, "Output buffer must be non-overlapping float64 matching state batch shape and num_masks.");
            goto cleanup;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state);
    }
    if (finite && rows > 0 && num_masks > 0) {
        expectation_pauli_z_kernel(
            state.buf, (size_t)width, rows, masks.buf, num_masks, out.buf
        );
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "State buffer must contain finite amplitudes.");
        goto cleanup;
    }
    if (return_allocated) {
        result = alloc_obj;
        alloc_obj = NULL;
    } else {
        result = Py_None;
        Py_INCREF(result);
    }
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    Py_XDECREF(alloc_obj);
    if (masks.obj) PyBuffer_Release(&masks);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_two_qubit_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *matrix_object, *result = NULL;
    Py_ssize_t q0, q1;
    int trusted = 0, finite;
    Py_buffer state = {0}, matrix = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOnn|p", &state_object, &matrix_object,
                          &q0, &q1, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(matrix_object, &matrix, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_complex128(&matrix) ||
        state.ndim < 1 || state.len < 0 || matrix.ndim < 2 ||
        matrix.shape[matrix.ndim - 2] != 4 || matrix.shape[matrix.ndim - 1] != 4 ||
        overlap(&state, &matrix)) {
        PyErr_SetString(PyExc_ValueError,
                        "Expected separate contiguous complex128 buffers for 2-qubit gate.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || width < 4 || !compute_state_rows(&state, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width for 2-qubit gate.");
        goto cleanup;
    }
    Py_ssize_t n_qubits = (Py_ssize_t)ctz_size((size_t)width);
    if (q0 < 0 || q0 >= n_qubits || q1 < 0 || q1 >= n_qubits || q0 == q1) {
        PyErr_SetString(PyExc_ValueError,
                        "Qubit indices must be 2 distinct integers in [0, n_qubits).");
        goto cleanup;
    }
    const size_t mask0 = (size_t)1 << (size_t)(n_qubits - 1 - q0);
    const size_t mask1 = (size_t)1 << (size_t)(n_qubits - 1 - q1);
    const size_t row_bytes = (size_t)width * sizeof(Complex);
    const size_t matrix_bytes = 16 * sizeof(Complex);
    const int batched = matrix.ndim > 2;
    int shape_matches = !batched || matrix.ndim == state.ndim + 1;
    for (int axis = 0; batched && shape_matches && axis < state.ndim - 1; axis++) {
        shape_matches = state.shape[axis] == matrix.shape[axis];
    }
    if (!shape_matches || (size_t)matrix.len % matrix_bytes != 0 ||
        (size_t)matrix.len / matrix_bytes != (batched ? rows : 1)) {
        PyErr_SetString(PyExc_ValueError, "2-qubit gate matrix batches must match the state rows.");
        goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    finite = trusted || (finite_buffer(&matrix) && finite_buffer(&state));
    if (finite) {
        const int par_rows = should_par_rows(rows, (size_t)width, OMP_2Q_TOTAL_THRESHOLD);
        const int allow_inner = !par_rows;
        Complex shared_coeffs[16];
        if (!batched) {
            memcpy(shared_coeffs, matrix.buf, matrix_bytes);
        }
        (void)par_rows;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_rows)
#endif
        for (int64_t row = 0; row < (int64_t)rows; row++) {
            Complex row_coeffs[16];
            const Complex *coeffs_ptr = shared_coeffs;
            if (batched) {
                memcpy(row_coeffs, (const char *)matrix.buf + (size_t)row * matrix_bytes, matrix_bytes);
                coeffs_ptr = row_coeffs;
            }
            apply_2q_row(
                (char *)state.buf + (size_t)row * row_bytes,
                (size_t)width, mask0, mask1, coeffs_ptr, allow_inner
            );
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "2-qubit gate buffers must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (matrix.obj) PyBuffer_Release(&matrix);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_four_qubit_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *matrix_object, *result = NULL;
    Py_ssize_t q0, q1, q2, q3;
    int trusted = 0, finite;
    Py_buffer state = {0}, matrix = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOnnnn|p", &state_object, &matrix_object,
                          &q0, &q1, &q2, &q3, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(matrix_object, &matrix, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_complex128(&matrix) ||
        state.ndim < 1 || state.len < 0 || matrix.ndim < 2 ||
        matrix.shape[matrix.ndim - 2] != 16 || matrix.shape[matrix.ndim - 1] != 16 ||
        overlap(&state, &matrix)) {
        PyErr_SetString(PyExc_ValueError,
                        "Expected separate contiguous complex128 buffers for 4-qubit gate.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || width < 16 || !compute_state_rows(&state, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width for 4-qubit gate.");
        goto cleanup;
    }
    Py_ssize_t n_qubits = (Py_ssize_t)ctz_size((size_t)width);
    if (q0 < 0 || q0 >= n_qubits || q1 < 0 || q1 >= n_qubits ||
        q2 < 0 || q2 >= n_qubits || q3 < 0 || q3 >= n_qubits ||
        q0 == q1 || q0 == q2 || q0 == q3 || q1 == q2 || q1 == q3 || q2 == q3) {
        PyErr_SetString(PyExc_ValueError,
                        "Qubit indices must be 4 distinct integers in [0, n_qubits).");
        goto cleanup;
    }
    const size_t mask0 = (size_t)1 << (size_t)(n_qubits - 1 - q0);
    const size_t mask1 = (size_t)1 << (size_t)(n_qubits - 1 - q1);
    const size_t mask2 = (size_t)1 << (size_t)(n_qubits - 1 - q2);
    const size_t mask3 = (size_t)1 << (size_t)(n_qubits - 1 - q3);
    const size_t row_bytes = (size_t)width * sizeof(Complex);
    const size_t matrix_bytes = 256 * sizeof(Complex);
    const int batched = matrix.ndim > 2;
    int shape_matches = !batched || matrix.ndim == state.ndim + 1;
    for (int axis = 0; batched && shape_matches && axis < state.ndim - 1; axis++) {
        shape_matches = state.shape[axis] == matrix.shape[axis];
    }
    if (!shape_matches || (size_t)matrix.len % matrix_bytes != 0 ||
        (size_t)matrix.len / matrix_bytes != (batched ? rows : 1)) {
        PyErr_SetString(PyExc_ValueError, "4-qubit gate matrix batches must match the state rows.");
        goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    finite = trusted || (finite_buffer(&matrix) && finite_buffer(&state));
    if (finite) {
        const int par_rows = should_par_rows(rows, (size_t)width, OMP_4Q_TOTAL_THRESHOLD);
        const int allow_inner = !par_rows;
        Complex shared_coeffs[256];
        if (!batched) {
            memcpy(shared_coeffs, matrix.buf, matrix_bytes);
        }
        (void)par_rows;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(par_rows)
#endif
        for (int64_t row = 0; row < (int64_t)rows; row++) {
            Complex row_coeffs[256];
            const Complex *coeffs_ptr = shared_coeffs;
            if (batched) {
                memcpy(row_coeffs, (const char *)matrix.buf + (size_t)row * matrix_bytes, matrix_bytes);
                coeffs_ptr = row_coeffs;
            }
            apply_4q_row(
                (char *)state.buf + (size_t)row * row_bytes,
                (size_t)width, mask0, mask1, mask2, mask3, coeffs_ptr, allow_inner
            );
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "4-qubit gate buffers must contain finite amplitudes.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (matrix.obj) PyBuffer_Release(&matrix);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *probabilities_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_object, *out_object = NULL, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer state = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "O|p", &state_object, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_object, &state, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || state.ndim < 1 || state.len < 0) {
        PyErr_SetString(PyExc_ValueError, "Expected contiguous complex128 state buffer.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t prob_rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &prob_rows)) {
        PyErr_SetString(PyExc_ValueError, "Invalid state width for probabilities_batch.");
        goto cleanup;
    }
    (void)prob_rows;
    PyObject *shape_tuple = PyTuple_New(state.ndim);
    if (!shape_tuple) {
        goto cleanup;
    }
    for (int axis = 0; axis < state.ndim; axis++) {
        PyObject *dim = PyLong_FromSsize_t(state.shape[axis]);
        if (!dim) {
            Py_DECREF(shape_tuple);
            goto cleanup;
        }
        PyTuple_SetItem(shape_tuple, axis, dim);
    }
    PyObject *np_mod = PyImport_ImportModule("numpy");
    if (!np_mod) {
        Py_DECREF(shape_tuple);
        goto cleanup;
    }
    PyObject *empty_fn = PyObject_GetAttrString(np_mod, "empty");
    Py_DECREF(np_mod);
    if (!empty_fn) {
        Py_DECREF(shape_tuple);
        goto cleanup;
    }
    PyObject *call_args = PyTuple_New(1);
    PyObject *kwargs = PyDict_New();
    PyObject *dtype_str = PyUnicode_FromString("float64");
    if (!call_args || !kwargs || !dtype_str) {
        Py_XDECREF(call_args);
        Py_XDECREF(kwargs);
        Py_XDECREF(dtype_str);
        Py_DECREF(empty_fn);
        Py_DECREF(shape_tuple);
        goto cleanup;
    }
    PyTuple_SetItem(call_args, 0, shape_tuple);
    PyDict_SetItemString(kwargs, "dtype", dtype_str);
    Py_DECREF(dtype_str);
    out_object = PyObject_Call(empty_fn, call_args, kwargs);
    Py_DECREF(empty_fn);
    Py_DECREF(call_args);
    Py_DECREF(kwargs);
    if (!out_object) {
        goto cleanup;
    }
    if (PyObject_GetBuffer(out_object, &out, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    const size_t count = (size_t)state.len / sizeof(Complex);
    if (!is_float64(&out) || (size_t)out.len != count * sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Failed to allocate contiguous float64 output buffer.");
        goto cleanup;
    }
    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state);
    }
    if (finite && count > 0) {
#ifdef _OPENMP
        if (count >= OMP_TOTAL_THRESHOLD) {
            const size_t chunk = 4096u;
            const size_t n_chunks = (count + chunk - 1u) / chunk;
            #pragma omp parallel for schedule(static)
            for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                size_t off = (size_t)ch * chunk;
                size_t len = (count - off < chunk) ? (count - off) : chunk;
                simd_probabilities_range(
                    (const char *)state.buf + off * sizeof(Complex),
                    (char *)out.buf + off * sizeof(double),
                    len
                );
            }
        } else
#endif
        {
            simd_probabilities_range((const char *)state.buf, (char *)out.buf, count);
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "State buffer must contain finite amplitudes.");
        goto cleanup;
    }
    result = out_object;
    out_object = NULL;
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    Py_XDECREF(out_object);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}

static PyObject *apply_diagonal_phase_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *re_obj, *im_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer state = {0}, phases_re = {0}, phases_im = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OOO|p", &state_obj, &re_obj, &im_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(re_obj, &phases_re, flags) ||
        PyObject_GetBuffer(im_obj, &phases_im, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_float64(&phases_re) || !is_float64(&phases_im) ||
        state.ndim < 1 || state.len < 0 ||
        overlap(&state, &phases_re) || overlap(&state, &phases_im)) {
        PyErr_SetString(PyExc_ValueError,
                        "Invalid or overlapping buffers for apply_diagonal_phase_batch.");
        goto cleanup;
    }
    Py_ssize_t width = state.shape[state.ndim - 1];
    size_t rows = 0;
    if (!power_of_two(width) || !compute_state_rows(&state, width, &rows)) {
        PyErr_SetString(PyExc_ValueError, "State width must be a power of two.");
        goto cleanup;
    }
    if (phases_re.ndim != phases_im.ndim || phases_re.len != phases_im.len) {
        PyErr_SetString(PyExc_ValueError, "phases_re and phases_im must have identical shapes.");
        goto cleanup;
    }
    for (int axis = 0; axis < phases_re.ndim; axis++) {
        if (phases_re.shape[axis] != phases_im.shape[axis]) {
            PyErr_SetString(PyExc_ValueError, "phases_re and phases_im must have identical shapes.");
            goto cleanup;
        }
    }
    int batched_phases = 0;
    if (phases_re.ndim == 1 && phases_re.shape[0] == width) {
        batched_phases = 0;
    } else if (phases_re.ndim == state.ndim) {
        for (int axis = 0; axis < state.ndim; axis++) {
            if (phases_re.shape[axis] != state.shape[axis]) {
                PyErr_SetString(PyExc_ValueError,
                                "Phase buffers must have shape (dim,) or match state.shape.");
                goto cleanup;
            }
        }
        batched_phases = 1;
    } else {
        PyErr_SetString(PyExc_ValueError,
                        "Phase buffers must have shape (dim,) or match state.shape.");
        goto cleanup;
    }
    const size_t total_count = rows * (size_t)width;
    const size_t row_cbytes = (size_t)width * sizeof(Complex);
    const size_t row_dbytes = (size_t)width * sizeof(double);

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) &&
                 finite_double_buffer(&phases_re) &&
                 finite_double_buffer(&phases_im);
    }
    (void)row_dbytes;
    if (finite && total_count > 0) {
        if (batched_phases) {
#ifdef _OPENMP
            if (total_count >= OMP_DIAG_TOTAL_THRESHOLD) {
                const size_t chunk = 4096u;
                const size_t n_chunks = (total_count + chunk - 1u) / chunk;
                #pragma omp parallel for schedule(static)
                for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                    size_t off = (size_t)ch * chunk;
                    size_t len = (total_count - off < chunk) ? (total_count - off) : chunk;
                    simd_diagonal_phase_range(
                        (char *)state.buf + off * sizeof(Complex),
                        (const char *)phases_re.buf + off * sizeof(double),
                        (const char *)phases_im.buf + off * sizeof(double),
                        len
                    );
                }
            } else
#endif
            {
                simd_diagonal_phase_range(
                    (char *)state.buf, (const char *)phases_re.buf, (const char *)phases_im.buf,
                    total_count
                );
            }
        } else {
            const int par_rows = should_par_rows(rows, (size_t)width, OMP_DIAG_TOTAL_THRESHOLD);
            const int par_inner = (!par_rows) && ((size_t)width >= OMP_DIAG_TOTAL_THRESHOLD);
            (void)par_rows;
            (void)par_inner;
#ifdef _OPENMP
            if (par_rows) {
                #pragma omp parallel for schedule(static)
                for (int64_t b = 0; b < (int64_t)rows; b++) {
                    char *row_state = (char *)state.buf + (size_t)b * row_cbytes;
                    simd_diagonal_phase_range(
                        row_state, (const char *)phases_re.buf, (const char *)phases_im.buf,
                        (size_t)width
                    );
                }
            } else if (par_inner) {
                const size_t chunk = 4096u;
                const size_t n_chunks = ((size_t)width + chunk - 1u) / chunk;
                #pragma omp parallel
                {
                    for (size_t b = 0; b < rows; b++) {
                        char *row_state = (char *)state.buf + b * row_cbytes;
                        #pragma omp for schedule(static) nowait
                        for (int64_t ch = 0; ch < (int64_t)n_chunks; ch++) {
                            size_t off = (size_t)ch * chunk;
                            size_t len = ((size_t)width - off < chunk) ? ((size_t)width - off) : chunk;
                            simd_diagonal_phase_range(
                                row_state + off * sizeof(Complex),
                                (const char *)phases_re.buf + off * sizeof(double),
                                (const char *)phases_im.buf + off * sizeof(double),
                                len
                            );
                        }
                    }
                }
            } else
#endif
            {
                for (size_t b = 0; b < rows; b++) {
                    char *row_state = (char *)state.buf + b * row_cbytes;
                    simd_diagonal_phase_range(
                        row_state, (const char *)phases_re.buf, (const char *)phases_im.buf,
                        (size_t)width
                    );
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_diagonal_phase_batch buffers must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (phases_im.obj) PyBuffer_Release(&phases_im);
    if (phases_re.obj) PyBuffer_Release(&phases_re);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}



static PyObject *apply_grover_power(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *psi_obj, *state_obj, *result = NULL;
    int bit_shift = 0;
    Py_ssize_t power = 1;
    int trusted = 0, finite = 1;
    Py_buffer psi_a = {0}, state = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOin|p", &psi_obj, &state_obj, &bit_shift, &power, &trusted)) {
        return NULL;
    }
    if (power < 0) {
        PyErr_SetString(PyExc_ValueError, "power must be >= 0.");
        return NULL;
    }
    if (bit_shift < 0 || bit_shift >= 62) {
        PyErr_SetString(PyExc_ValueError, "bit_shift must be in [0, 61].");
        return NULL;
    }
    if (PyObject_GetBuffer(psi_obj, &psi_a, flags) ||
        PyObject_GetBuffer(state_obj, &state, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&psi_a) || !is_complex128(&state) ||
        psi_a.ndim != 1 || state.ndim != 1 ||
        psi_a.shape[0] != state.shape[0] ||
        !power_of_two(state.shape[0]) ||
        overlap(&psi_a, &state)) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_grover_power requires distinct 1D complex128 power-of-two buffers of equal length.");
        goto cleanup;
    }
    const size_t dim = (size_t)state.shape[0];
    if (dim <= ((size_t)1u << (unsigned)bit_shift)) {
        PyErr_SetString(PyExc_ValueError, "bit_shift exceeds state qubit width.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&psi_a) && finite_buffer(&state);
    }
    if (finite && power > 0) {
        const Complex *pa = (const Complex *)psi_a.buf;
        Complex *phi = (Complex *)state.buf;
        const size_t mask = ((size_t)1u << (unsigned)bit_shift);

        for (Py_ssize_t step = 0; step < power; step++) {
            double sum_re = 0.0;
            double sum_im = 0.0;
#ifdef _OPENMP
            if (dim >= 4096u) {
                double comp_re = 0.0;
                double comp_im = 0.0;
                #pragma omp parallel
                {
                    double t_re = 0.0, t_cre = 0.0;
                    double t_im = 0.0, t_cim = 0.0;
                    #pragma omp for schedule(static) nowait
                    for (int64_t idx = 0; idx < (int64_t)dim; idx++) {
                        size_t i = (size_t)idx;
                        double pr = phi[i].real;
                        double pi = phi[i].imag;
                        if (i & mask) {
                            pr = -pr;
                            pi = -pi;
                            phi[i].real = pr;
                            phi[i].imag = pi;
                        }
                        double ar = pa[i].real;
                        double ai = pa[i].imag;
                        /* conj(pa[i]) * phi[i] */
                        neumaier_add(&t_re, &t_cre, ar * pr + ai * pi);
                        neumaier_add(&t_im, &t_cim, ar * pi - ai * pr);
                    }
                    #pragma omp critical
                    {
                        neumaier_add(&sum_re, &comp_re, t_re);
                        neumaier_add(&sum_re, &comp_re, t_cre);
                        neumaier_add(&sum_im, &comp_im, t_im);
                        neumaier_add(&sum_im, &comp_im, t_cim);
                    }
                }
                const double two_re = 2.0 * (sum_re + comp_re);
                const double two_im = 2.0 * (sum_im + comp_im);
                #pragma omp parallel for schedule(static)
                for (int64_t idx = 0; idx < (int64_t)dim; idx++) {
                    size_t i = (size_t)idx;
                    double ar = pa[i].real;
                    double ai = pa[i].imag;
                    phi[i].real = (two_re * ar - two_im * ai) - phi[i].real;
                    phi[i].imag = (two_re * ai + two_im * ar) - phi[i].imag;
                }
            } else
#endif
            {
                double comp_re = 0.0;
                double comp_im = 0.0;
                for (size_t i = 0; i < dim; i++) {
                    double pr = phi[i].real;
                    double pi = phi[i].imag;
                    if (i & mask) {
                        pr = -pr;
                        pi = -pi;
                        phi[i].real = pr;
                        phi[i].imag = pi;
                    }
                    double ar = pa[i].real;
                    double ai = pa[i].imag;
                    double dr = ar * pr + ai * pi;
                    double di = ar * pi - ai * pr;
                    double tr = sum_re + dr;
                    comp_re += (fabs(sum_re) >= fabs(dr)) ? ((sum_re - tr) + dr) : ((dr - tr) + sum_re);
                    sum_re = tr;
                    double ti = sum_im + di;
                    comp_im += (fabs(sum_im) >= fabs(di)) ? ((sum_im - ti) + di) : ((di - ti) + sum_im);
                    sum_im = ti;
                }
                const double two_re = 2.0 * (sum_re + comp_re);
                const double two_im = 2.0 * (sum_im + comp_im);
                for (size_t i = 0; i < dim; i++) {
                    double ar = pa[i].real;
                    double ai = pa[i].imag;
                    phi[i].real = (two_re * ar - two_im * ai) - phi[i].real;
                    phi[i].imag = (two_re * ai + two_im * ar) - phi[i].imag;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_grover_power buffers must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (state.obj) PyBuffer_Release(&state);
    if (psi_a.obj) PyBuffer_Release(&psi_a);
    return result;
}


static PyObject *state_overlap_gram(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *states_obj, *out_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer states = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OO|p", &states_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(states_obj, &states, flags) ||
        PyObject_GetBuffer(out_obj, &out, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&states) || !is_complex128(&out) ||
        states.ndim != 2 || out.ndim != 2 ||
        states.shape[0] < 0 || states.shape[1] < 0 ||
        out.shape[0] != states.shape[0] || out.shape[1] != states.shape[0] ||
        overlap(&states, &out)) {
        PyErr_SetString(PyExc_ValueError,
                        "state_overlap_gram requires distinct C-contiguous complex128 (B, dim) and (B, B) buffers.");
        goto cleanup;
    }

    const size_t batch = (size_t)states.shape[0];
    const size_t dim = (size_t)states.shape[1];

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&states);
    }
    if (finite && batch > 0u) {
        const Complex *s = (const Complex *)states.buf;
        Complex *g = (Complex *)out.buf;
#ifdef _OPENMP
        const size_t total_pairs = (batch * (batch + 1u)) / 2u;
        if (total_pairs * dim >= 8192u) {
            #pragma omp parallel for schedule(dynamic)
            for (int64_t ii = 0; ii < (int64_t)batch; ii++) {
                size_t i = (size_t)ii;
                const Complex *si = s + i * dim;
                for (size_t j = i; j < batch; j++) {
                    const Complex *sj = s + j * dim;
                    double sum_re = 0.0, comp_re = 0.0;
                    double sum_im = 0.0, comp_im = 0.0;
                    for (size_t k = 0; k < dim; k++) {
                        double ar = si[k].real;
                        double ai = si[k].imag;
                        double br = sj[k].real;
                        double bi = sj[k].imag;
                        double dr = ar * br + ai * bi;
                        double di = ar * bi - ai * br;
                        double tr = sum_re + dr;
                        comp_re += (fabs(sum_re) >= fabs(dr)) ? ((sum_re - tr) + dr) : ((dr - tr) + sum_re);
                        sum_re = tr;
                        double ti = sum_im + di;
                        comp_im += (fabs(sum_im) >= fabs(di)) ? ((sum_im - ti) + di) : ((di - ti) + sum_im);
                        sum_im = ti;
                    }
                    double re = sum_re + comp_re;
                    double im = (i == j) ? 0.0 : (sum_im + comp_im);
                    g[i * batch + j].real = re;
                    g[i * batch + j].imag = im;
                    if (i != j) {
                        g[j * batch + i].real = re;
                        g[j * batch + i].imag = -im;
                    }
                }
            }
        } else
#endif
        {
            for (size_t i = 0; i < batch; i++) {
                const Complex *si = s + i * dim;
                for (size_t j = i; j < batch; j++) {
                    const Complex *sj = s + j * dim;
                    double sum_re = 0.0, comp_re = 0.0;
                    double sum_im = 0.0, comp_im = 0.0;
                    for (size_t k = 0; k < dim; k++) {
                        double ar = si[k].real;
                        double ai = si[k].imag;
                        double br = sj[k].real;
                        double bi = sj[k].imag;
                        double dr = ar * br + ai * bi;
                        double di = ar * bi - ai * br;
                        double tr = sum_re + dr;
                        comp_re += (fabs(sum_re) >= fabs(dr)) ? ((sum_re - tr) + dr) : ((dr - tr) + sum_re);
                        sum_re = tr;
                        double ti = sum_im + di;
                        comp_im += (fabs(sum_im) >= fabs(di)) ? ((sum_im - ti) + di) : ((di - ti) + sum_im);
                        sum_im = ti;
                    }
                    double re = sum_re + comp_re;
                    double im = (i == j) ? 0.0 : (sum_im + comp_im);
                    g[i * batch + j].real = re;
                    g[i * batch + j].imag = im;
                    if (i != j) {
                        g[j * batch + i].real = re;
                        g[j * batch + i].imag = -im;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "state_overlap_gram states buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (states.obj) PyBuffer_Release(&states);
    return result;
}


static PyObject *fubini_study_gram(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *psi_obj, *dpsi_obj, *out_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer psi = {0}, dpsi = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOO|p", &psi_obj, &dpsi_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(psi_obj, &psi, flags) ||
        PyObject_GetBuffer(dpsi_obj, &dpsi, flags) ||
        PyObject_GetBuffer(out_obj, &out, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&psi) || !is_complex128(&dpsi) || !is_float64(&out) ||
        psi.ndim != 1 || dpsi.ndim != 2 || out.ndim != 2 ||
        dpsi.shape[1] != psi.shape[0] ||
        dpsi.shape[0] < 0 || psi.shape[0] < 0 ||
        out.shape[0] != dpsi.shape[0] || out.shape[1] != dpsi.shape[0] ||
        overlap(&psi, &out) || overlap(&dpsi, &out)) {
        PyErr_SetString(PyExc_ValueError,
                        "fubini_study_gram requires C-contiguous complex128 psi (dim,), dpsi (P, dim), and distinct float64 out (P, P).");
        goto cleanup;
    }

    const size_t n_params = (size_t)dpsi.shape[0];
    const size_t dim = (size_t)psi.shape[0];

    /* Stack-allocate small overlaps; heap-allocate only if n_params > 256 */
    double ov_re_stack[256];
    double ov_im_stack[256];
    double *ov_re = (n_params <= 256u) ? ov_re_stack : (double *)malloc(n_params * sizeof(double));
    double *ov_im = (n_params <= 256u) ? ov_im_stack : (double *)malloc(n_params * sizeof(double));
    if (!ov_re || !ov_im) {
        if (ov_re && ov_re != ov_re_stack) free(ov_re);
        if (ov_im && ov_im != ov_im_stack) free(ov_im);
        PyErr_NoMemory();
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&psi) && finite_buffer(&dpsi);
    }
    if (finite && n_params > 0u) {
        const Complex *p = (const Complex *)psi.buf;
        const Complex *dp = (const Complex *)dpsi.buf;
        double *g = (double *)out.buf;

        /* Step 1: ov[i] = <psi | dpsi_i> */
        for (size_t i = 0; i < n_params; i++) {
            const Complex *di = dp + i * dim;
            double sr = 0.0, cr = 0.0, si = 0.0, ci = 0.0;
            for (size_t k = 0; k < dim; k++) {
                double ar = p[k].real, ai = p[k].imag;
                double br = di[k].real, bi = di[k].imag;
                double dr = ar * br + ai * bi;
                double dj = ar * bi - ai * br;
                double tr = sr + dr;
                cr += (fabs(sr) >= fabs(dr)) ? ((sr - tr) + dr) : ((dr - tr) + sr);
                sr = tr;
                double ti = si + dj;
                ci += (fabs(si) >= fabs(dj)) ? ((si - ti) + dj) : ((dj - ti) + si);
                si = ti;
            }
            ov_re[i] = sr + cr;
            ov_im[i] = si + ci;
        }

        /* Step 2: g[i, j] = Re(<dpsi_i|dpsi_j> - conj(ov[i]) * ov[j]) */
#ifdef _OPENMP
        const size_t work = ((n_params * (n_params + 1u)) / 2u) * dim;
        if (work >= 8192u) {
            #pragma omp parallel for schedule(dynamic)
            for (int64_t ii = 0; ii < (int64_t)n_params; ii++) {
                size_t i = (size_t)ii;
                const Complex *di = dp + i * dim;
                const double oi_r = ov_re[i], oi_i = ov_im[i];
                for (size_t j = i; j < n_params; j++) {
                    const Complex *dj = dp + j * dim;
                    double sr = 0.0, cr = 0.0;
                    for (size_t k = 0; k < dim; k++) {
                        double dr = di[k].real * dj[k].real + di[k].imag * dj[k].imag;
                        double tr = sr + dr;
                        cr += (fabs(sr) >= fabs(dr)) ? ((sr - tr) + dr) : ((dr - tr) + sr);
                        sr = tr;
                    }
                    double val = (sr + cr) - (oi_r * ov_re[j] + oi_i * ov_im[j]);
                    g[i * n_params + j] = val;
                    g[j * n_params + i] = val;
                }
            }
        } else
#endif
        {
            for (size_t i = 0; i < n_params; i++) {
                const Complex *di = dp + i * dim;
                const double oi_r = ov_re[i], oi_i = ov_im[i];
                for (size_t j = i; j < n_params; j++) {
                    const Complex *dj = dp + j * dim;
                    double sr = 0.0, cr = 0.0;
                    for (size_t k = 0; k < dim; k++) {
                        double dr = di[k].real * dj[k].real + di[k].imag * dj[k].imag;
                        double tr = sr + dr;
                        cr += (fabs(sr) >= fabs(dr)) ? ((sr - tr) + dr) : ((dr - tr) + sr);
                        sr = tr;
                    }
                    double val = (sr + cr) - (oi_r * ov_re[j] + oi_i * ov_im[j]);
                    g[i * n_params + j] = val;
                    g[j * n_params + i] = val;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (ov_re != ov_re_stack) free(ov_re);
    if (ov_im != ov_im_stack) free(ov_im);

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "fubini_study_gram buffers must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (dpsi.obj) PyBuffer_Release(&dpsi);
    if (psi.obj) PyBuffer_Release(&psi);
    return result;
}


static inline int _parity64(uint64_t x)
{
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    return (int)((0x6996u >> (unsigned)(x & 15u)) & 1u);
}

static PyObject *apply_pauli_rotation(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *result = NULL;
    unsigned long long x_mask_u = 0, z_mask_u = 0;
    int y_mod4 = 0;
    double angle = 0.0;
    int trusted = 0, finite = 1;
    Py_buffer state = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OKKid|p", &state_obj, &x_mask_u, &z_mask_u, &y_mod4, &angle, &trusted)) {
        return NULL;
    }
    if (!isfinite(angle)) {
        PyErr_SetString(PyExc_ValueError, "angle must be finite.");
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags)) {
        return NULL;
    }
    if (!is_complex128(&state) || state.ndim != 1 || !power_of_two(state.shape[0])) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_pauli_rotation requires a writable C-contiguous 1D power-of-two complex128 buffer.");
        goto cleanup;
    }
    const size_t dim = (size_t)state.shape[0];
    const uint64_t x_mask = (uint64_t)x_mask_u;
    const uint64_t z_mask = (uint64_t)z_mask_u;
    if (x_mask >= (uint64_t)dim || z_mask >= (uint64_t)dim) {
        PyErr_SetString(PyExc_ValueError, "x_mask and z_mask must be < state dimension.");
        goto cleanup;
    }
    {
        uint64_t xy = x_mask & z_mask;
        int y_cnt = 0;
        while (xy) {
            xy &= (xy - 1u);
            y_cnt++;
        }
        if (y_mod4 < 0 || y_mod4 > 3 || y_mod4 != (y_cnt & 3)) {
            PyErr_SetString(PyExc_ValueError,
                            "y_mod4 must be in 0..3 and equal popcount(x_mask & z_mask) & 3 for a Hermitian Pauli generator.");
            goto cleanup;
        }
    }

    const double c = cos(0.5 * angle);
    const double s = sin(0.5 * angle);
    /* P|k> = (-i)^{y_mod4} * (-1)^{popcount(j & z_mask)} |j> where j = k ^ x_mask.
     * Actually: <j|P|k> = (-i)^{y_mod4} * (-1)^{popcount(j & z_mask)} for k = j ^ x_mask.
     * So (-i * s) * <j|P|k> has phase (-i)^{(y_mod4 + 1) & 3} * s * (-1)^{popcount(j & z_mask)}.
     * Let p_re, p_im be (-i)^{(y_mod4 + 1) & 3} * s:
     *   m = 0 -> (s, 0)
     *   m = 1 -> (0, -s)
     *   m = 2 -> (-s, 0)
     *   m = 3 -> (0, s)
     */
    const int m = (y_mod4 + 1) & 3;
    const double base_re = (m == 0) ? s : ((m == 2) ? -s : 0.0);
    const double base_im = (m == 1) ? -s : ((m == 3) ? s : 0.0);

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state);
    }
    if (finite) {
        Complex *phi = (Complex *)state.buf;
        if (x_mask == 0u) {
            /* Diagonal Pauli Z-string: y_mod4 is 0, so base_re=0, base_im=-s */
#ifdef _OPENMP
            if (dim >= 4096u) {
                #pragma omp parallel for schedule(static)
                for (int64_t idx = 0; idx < (int64_t)dim; idx++) {
                    size_t j = (size_t)idx;
                    double sgn = _parity64((uint64_t)j & z_mask) ? -1.0 : 1.0;
                    double pr = phi[j].real, pi = phi[j].imag;
                    double dr = c + sgn * base_re;
                    double di = sgn * base_im;
                    phi[j].real = dr * pr - di * pi;
                    phi[j].imag = dr * pi + di * pr;
                }
            } else
#endif
            {
                for (size_t j = 0; j < dim; j++) {
                    double sgn = _parity64((uint64_t)j & z_mask) ? -1.0 : 1.0;
                    double pr = phi[j].real, pi = phi[j].imag;
                    double dr = c + sgn * base_re;
                    double di = sgn * base_im;
                    phi[j].real = dr * pr - di * pi;
                    phi[j].imag = dr * pi + di * pr;
                }
            }
        } else {
            /* Non-diagonal Pauli string: pair (j, k = j ^ x_mask) with j < k */
#ifdef _OPENMP
            if (dim >= 4096u) {
                #pragma omp parallel for schedule(static)
                for (int64_t idx = 0; idx < (int64_t)dim; idx++) {
                    uint64_t j = (uint64_t)idx;
                    uint64_t k = j ^ x_mask;
                    if (j < k) {
                        double sgn_j = _parity64(j & z_mask) ? -1.0 : 1.0;
                        double sgn_k = _parity64(k & z_mask) ? -1.0 : 1.0;
                        double aj_r = phi[j].real, aj_i = phi[j].imag;
                        double ak_r = phi[k].real, ak_i = phi[k].imag;
                        double mr_j = sgn_j * base_re, mi_j = sgn_j * base_im;
                        double mr_k = sgn_k * base_re, mi_k = sgn_k * base_im;
                        phi[j].real = c * aj_r + (mr_j * ak_r - mi_j * ak_i);
                        phi[j].imag = c * aj_i + (mr_j * ak_i + mi_j * ak_r);
                        phi[k].real = c * ak_r + (mr_k * aj_r - mi_k * aj_i);
                        phi[k].imag = c * ak_i + (mr_k * aj_i + mi_k * aj_r);
                    }
                }
            } else
#endif
            {
                for (uint64_t j = 0; j < (uint64_t)dim; j++) {
                    uint64_t k = j ^ x_mask;
                    if (j < k) {
                        double sgn_j = _parity64(j & z_mask) ? -1.0 : 1.0;
                        double sgn_k = _parity64(k & z_mask) ? -1.0 : 1.0;
                        double aj_r = phi[j].real, aj_i = phi[j].imag;
                        double ak_r = phi[k].real, ak_i = phi[k].imag;
                        double mr_j = sgn_j * base_re, mi_j = sgn_j * base_im;
                        double mr_k = sgn_k * base_re, mi_k = sgn_k * base_im;
                        phi[j].real = c * aj_r + (mr_j * ak_r - mi_j * ak_i);
                        phi[j].imag = c * aj_i + (mr_j * ak_i + mi_j * ak_r);
                        phi[k].real = c * ak_r + (mr_k * aj_r - mi_k * aj_i);
                        phi[k].imag = c * ak_i + (mr_k * aj_i + mi_k * aj_r);
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_pauli_rotation state buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (state.obj) PyBuffer_Release(&state);
    return result;
}


static double meyer_wallach_single_state(const Complex *psi, size_t dim, unsigned n_qubits)
{
    if (n_qubits <= 1u) {
        return 0.0;
    }
    double norm_s = 0.0, norm_c = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double p = psi[i].real * psi[i].real + psi[i].imag * psi[i].imag;
        neumaier_add(&norm_s, &norm_c, p);
    }
    double norm_sq = norm_s + norm_c;
    if (!isfinite(norm_sq) || norm_sq <= 1e-30) {
        return 0.0;
    }
    double inv_norm_sq2 = 1.0 / (norm_sq * norm_sq);
    double purity_sum = 0.0;

    for (unsigned k = 0; k < n_qubits; k++) {
        const size_t stride = (size_t)1u << k;
        const size_t step = stride << 1;
        double r00_s = 0.0, r00_c = 0.0;
        double r11_s = 0.0, r11_c = 0.0;
        double r01r_s = 0.0, r01r_c = 0.0;
        double r01i_s = 0.0, r01i_c = 0.0;

        for (size_t base = 0; base < dim; base += step) {
            for (size_t off = 0; off < stride; off++) {
                Complex a = psi[base + off];
                Complex b = psi[base + off + stride];
                neumaier_add(&r00_s, &r00_c, a.real * a.real + a.imag * a.imag);
                neumaier_add(&r11_s, &r11_c, b.real * b.real + b.imag * b.imag);
                neumaier_add(&r01r_s, &r01r_c, a.real * b.real + a.imag * b.imag);
                neumaier_add(&r01i_s, &r01i_c, a.imag * b.real - a.real * b.imag);
            }
        }
        double r00 = r00_s + r00_c;
        double r11 = r11_s + r11_c;
        double r01r = r01r_s + r01r_c;
        double r01i = r01i_s + r01i_c;
        double purity_k = (r00 * r00 + r11 * r11 + 2.0 * (r01r * r01r + r01i * r01i)) * inv_norm_sq2;
        purity_sum += purity_k;
    }

    double q_val = 2.0 * (1.0 - purity_sum / (double)n_qubits);
    if (q_val < 0.0) q_val = 0.0;
    if (q_val > 1.0) q_val = 1.0;
    return q_val;
}

static PyObject *meyer_wallach_purity_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *states_obj, *out_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer states = {0}, out = {0};
    const int ro_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int rw_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OO|p", &states_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(states_obj, &states, ro_flags)) {
        return NULL;
    }
    if (PyObject_GetBuffer(out_obj, &out, rw_flags)) {
        goto cleanup;
    }
    if (!is_complex128(&states) || (states.ndim != 1 && states.ndim != 2)) {
        PyErr_SetString(PyExc_ValueError,
                        "meyer_wallach_purity_batch requires 1D or 2D C-contiguous complex128 states.");
        goto cleanup;
    }
    const Py_ssize_t batch_ss = (states.ndim == 2) ? states.shape[0] : 1;
    const Py_ssize_t dim_ss = (states.ndim == 2) ? states.shape[1] : states.shape[0];
    if (batch_ss < 0 || !power_of_two(dim_ss) || dim_ss < 2) {
        PyErr_SetString(PyExc_ValueError,
                        "meyer_wallach_purity_batch requires state dimension 2^n with n >= 1.");
        goto cleanup;
    }
    if (!is_float64(&out) || out.ndim != 1 || out.shape[0] != batch_ss) {
        PyErr_SetString(PyExc_ValueError,
                        "meyer_wallach_purity_batch requires writable 1D float64 out buffer of length batch.");
        goto cleanup;
    }
    if (overlap(&states, &out)) {
        PyErr_SetString(PyExc_ValueError,
                        "meyer_wallach_purity_batch out buffer must not overlap states.");
        goto cleanup;
    }
    const size_t batch = (size_t)batch_ss;
    const size_t dim = (size_t)dim_ss;
    unsigned n_qubits = 0u;
    for (size_t t = dim; t > 1u; t >>= 1) {
        n_qubits++;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&states);
    }
    if (finite && batch > 0u) {
        const Complex *s_ptr = (const Complex *)states.buf;
        double *q_out = (double *)out.buf;
#ifdef _OPENMP
        if (batch >= 4u && batch * dim >= 4096u) {
            #pragma omp parallel for schedule(static)
            for (int64_t bi = 0; bi < (int64_t)batch; bi++) {
                size_t b = (size_t)bi;
                q_out[b] = meyer_wallach_single_state(s_ptr + b * dim, dim, n_qubits);
            }
        } else
#endif
        {
            for (size_t b = 0; b < batch; b++) {
                q_out[b] = meyer_wallach_single_state(s_ptr + b * dim, dim, n_qubits);
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "meyer_wallach_purity_batch states buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (states.obj) PyBuffer_Release(&states);
    return result;
}


static double pauli_commutator_grad_single(
    const Complex *chi,
    const Complex *psi,
    size_t dim,
    uint64_t x_mask,
    uint64_t z_mask,
    int y_mod4
)
{
    /* g = 2 * Im(<chi | P | psi>) where <j|P|k> = (-i)^{y_mod4} * (-1)^{popcount(j & z_mask)} * delta_{k, j^x_mask} */
    const int ym = y_mod4 & 3;
    const int use_re = (ym & 1);
    const double scale = (ym == 1 || ym == 2) ? -2.0 : 2.0;
    double sum = 0.0, comp = 0.0;
    for (uint64_t j = 0; j < (uint64_t)dim; j++) {
        uint64_t k = j ^ x_mask;
        Complex c = chi[j];
        Complex p = psi[k];
        double val = use_re
            ? (c.real * p.real + c.imag * p.imag)
            : (c.real * p.imag - c.imag * p.real);
        if (_parity64(j & z_mask)) {
            val = -val;
        }
        neumaier_add(&sum, &comp, val);
    }
    return scale * (sum + comp);
}

static PyObject *pauli_commutator_gradient_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *chi_obj, *psi_obj, *xm_obj, *zm_obj, *ym_obj, *out_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer chi = {0}, psi = {0}, xm = {0}, zm = {0}, ym = {0}, out = {0};
    const int ro_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int rw_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOOOOO|p", &chi_obj, &psi_obj, &xm_obj, &zm_obj, &ym_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(chi_obj, &chi, ro_flags)) return NULL;
    if (PyObject_GetBuffer(psi_obj, &psi, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(xm_obj, &xm, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(zm_obj, &zm, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(ym_obj, &ym, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(out_obj, &out, rw_flags)) goto cleanup;

    if (!is_complex128(&chi) || !is_complex128(&psi) || chi.ndim != 1 || psi.ndim != 1
        || chi.shape[0] != psi.shape[0] || !power_of_two(chi.shape[0]) || chi.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError,
                        "pauli_commutator_gradient_batch requires 1D power-of-two complex128 chi and psi of equal length.");
        goto cleanup;
    }
    if (!is_u64(&xm) || !is_u64(&zm) || !is_u32(&ym) || !is_float64(&out)
        || xm.ndim != 1 || zm.ndim != 1 || ym.ndim != 1 || out.ndim != 1
        || xm.shape[0] != zm.shape[0] || xm.shape[0] != ym.shape[0] || xm.shape[0] != out.shape[0]
        || overlap(&out, &chi) || overlap(&out, &psi)
        || overlap(&out, &xm) || overlap(&out, &zm) || overlap(&out, &ym)) {
        PyErr_SetString(PyExc_ValueError,
                        "pauli_commutator_gradient_batch requires non-overlapping matching 1D uint64 x_masks/z_masks, uint32 y_mod4s, and writable float64 out_grad.");
        goto cleanup;
    }
    const size_t dim = (size_t)chi.shape[0];
    const size_t n_ops = (size_t)xm.shape[0];
    const uint64_t *x_ptr = (const uint64_t *)xm.buf;
    const uint64_t *z_ptr = (const uint64_t *)zm.buf;
    const uint32_t *y_ptr = (const uint32_t *)ym.buf;
    for (size_t m = 0; m < n_ops; m++) {
        if (x_ptr[m] >= (uint64_t)dim || z_ptr[m] >= (uint64_t)dim) {
            PyErr_SetString(PyExc_ValueError, "x_masks and z_masks entries must be < state dimension.");
            goto cleanup;
        }
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&chi) && finite_buffer(&psi);
    }
    if (finite && n_ops > 0u) {
        const Complex *c_ptr = (const Complex *)chi.buf;
        const Complex *p_ptr = (const Complex *)psi.buf;
        double *g_out = (double *)out.buf;
#ifdef _OPENMP
        if (n_ops >= 4u && n_ops * dim >= 4096u) {
            #pragma omp parallel for schedule(static)
            for (int64_t mi = 0; mi < (int64_t)n_ops; mi++) {
                size_t m = (size_t)mi;
                g_out[m] = pauli_commutator_grad_single(c_ptr, p_ptr, dim, x_ptr[m], z_ptr[m], (int)y_ptr[m]);
            }
        } else
#endif
        {
            for (size_t m = 0; m < n_ops; m++) {
                g_out[m] = pauli_commutator_grad_single(c_ptr, p_ptr, dim, x_ptr[m], z_ptr[m], (int)y_ptr[m]);
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "pauli_commutator_gradient_batch chi and psi buffers must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (ym.obj) PyBuffer_Release(&ym);
    if (zm.obj) PyBuffer_Release(&zm);
    if (xm.obj) PyBuffer_Release(&xm);
    if (psi.obj) PyBuffer_Release(&psi);
    if (chi.obj) PyBuffer_Release(&chi);
    return result;
}


static double density_pauli_exp_single(
    const Complex *rho,
    size_t dim,
    uint64_t x_mask,
    uint64_t z_mask,
    unsigned y_mod4
)
{
    /* Tr(rho P) = sum_j rho[j^x_mask, j] * (-i)^{y_mod4} * (-1)^{parity(j & z_mask)} */
    const unsigned ym = y_mod4 & 3u;
    const int use_im = (int)(ym & 1u);
    const double scale = (ym >= 2u) ? -1.0 : 1.0;
    double sum = 0.0, comp = 0.0;
    for (uint64_t j = 0; j < (uint64_t)dim; j++) {
        uint64_t k = j ^ x_mask;
        Complex v = rho[(size_t)k * dim + (size_t)j];
        double val = use_im ? v.imag : v.real;
        if (_parity64(j & z_mask)) {
            val = -val;
        }
        neumaier_add(&sum, &comp, val);
    }
    return scale * (sum + comp);
}

static PyObject *density_pauli_expectation_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj, *xm_obj, *zm_obj, *ym_obj, *out_obj, *result = NULL;
    int trusted = 0, finite = 1;
    Py_buffer rho = {0}, xm = {0}, zm = {0}, ym = {0}, out = {0};
    const int ro_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int rw_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOOOO|p", &rho_obj, &xm_obj, &zm_obj, &ym_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, ro_flags)) return NULL;
    if (PyObject_GetBuffer(xm_obj, &xm, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(zm_obj, &zm, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(ym_obj, &ym, ro_flags)) goto cleanup;
    if (PyObject_GetBuffer(out_obj, &out, rw_flags)) goto cleanup;

    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1]
        || !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError,
                        "density_pauli_expectation_batch requires 2D square power-of-two complex128 density matrix.");
        goto cleanup;
    }
    if (!is_u64(&xm) || !is_u64(&zm) || !is_u32(&ym) || !is_float64(&out)
        || xm.ndim != 1 || zm.ndim != 1 || ym.ndim != 1 || out.ndim != 1
        || xm.shape[0] != zm.shape[0] || xm.shape[0] != ym.shape[0] || xm.shape[0] != out.shape[0]) {
        PyErr_SetString(PyExc_ValueError,
                        "density_pauli_expectation_batch requires matching 1D uint64 x_masks/z_masks, uint32 y_mod4s, and writable float64 out_exp.");
        goto cleanup;
    }
    if (overlap(&out, &rho) || overlap(&out, &xm) || overlap(&out, &zm) || overlap(&out, &ym)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping output buffer in density_pauli_expectation_batch.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    const size_t n_ops = (size_t)xm.shape[0];
    const uint64_t *x_ptr = (const uint64_t *)xm.buf;
    const uint64_t *z_ptr = (const uint64_t *)zm.buf;
    const uint32_t *y_ptr = (const uint32_t *)ym.buf;
    for (size_t m = 0; m < n_ops; m++) {
        if (x_ptr[m] >= (uint64_t)dim || z_ptr[m] >= (uint64_t)dim) {
            PyErr_SetString(PyExc_ValueError, "x_masks and z_masks entries must be < density dimension.");
            goto cleanup;
        }
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && n_ops > 0u) {
        const Complex *r_ptr = (const Complex *)rho.buf;
        double *e_out = (double *)out.buf;
#ifdef _OPENMP
        if (n_ops >= 4u && n_ops * dim >= 4096u) {
            #pragma omp parallel for schedule(static)
            for (int64_t mi = 0; mi < (int64_t)n_ops; mi++) {
                size_t m = (size_t)mi;
                e_out[m] = density_pauli_exp_single(r_ptr, dim, x_ptr[m], z_ptr[m], (unsigned)y_ptr[m]);
            }
        } else
#endif
        {
            for (size_t m = 0; m < n_ops; m++) {
                e_out[m] = density_pauli_exp_single(r_ptr, dim, x_ptr[m], z_ptr[m], (unsigned)y_ptr[m]);
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "density_pauli_expectation_batch rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (ym.obj) PyBuffer_Release(&ym);
    if (zm.obj) PyBuffer_Release(&zm);
    if (xm.obj) PyBuffer_Release(&xm);
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}


#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_depol_1q_row(
    double *r0, double *r1, size_t dim, size_t mask, size_t step,
    double keep_diag, double swap_diag, double keep_off
)
{
    const __m512d vkd = _mm512_set1_pd(keep_diag);
    const __m512d vsd = _mm512_set1_pd(swap_diag);
    const __m512d vko = _mm512_set1_pd(keep_off);
    if (mask >= 4u) {
        const size_t m2 = mask * 2u;
        for (size_t cbase = 0; cbase < dim; cbase += step) {
            double *p00 = r0 + cbase * 2u;
            double *p01 = p00 + m2;
            double *p10 = r1 + cbase * 2u;
            double *p11 = p10 + m2;
            for (size_t coff = 0; coff < mask; coff += 4u, p00 += 8, p01 += 8, p10 += 8, p11 += 8) {
                __m512d a = _mm512_loadu_pd(p00);
                __m512d b = _mm512_loadu_pd(p01);
                __m512d c = _mm512_loadu_pd(p10);
                __m512d d = _mm512_loadu_pd(p11);
                _mm512_storeu_pd(p00, _mm512_fmadd_pd(vkd, a, _mm512_mul_pd(vsd, d)));
                _mm512_storeu_pd(p11, _mm512_fmadd_pd(vsd, a, _mm512_mul_pd(vkd, d)));
                _mm512_storeu_pd(p01, _mm512_mul_pd(vko, b));
                _mm512_storeu_pd(p10, _mm512_mul_pd(vko, c));
            }
        }
    } else if (mask == 1u) {
        const __m512i idx0 = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        const __m512i idx1 = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
        const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
        for (size_t c = 0; c + 8u <= dim; c += 8u, r0 += 16, r1 += 16) {
            __m512d u0 = _mm512_loadu_pd(r0);
            __m512d u1 = _mm512_loadu_pd(r0 + 8);
            __m512d v0 = _mm512_loadu_pd(r1);
            __m512d v1 = _mm512_loadu_pd(r1 + 8);
            __m512d a = _mm512_permutex2var_pd(u0, idx0, u1);
            __m512d b = _mm512_permutex2var_pd(u0, idx1, u1);
            __m512d cv = _mm512_permutex2var_pd(v0, idx0, v1);
            __m512d d = _mm512_permutex2var_pd(v0, idx1, v1);
            __m512d na = _mm512_fmadd_pd(vkd, a, _mm512_mul_pd(vsd, d));
            __m512d nd = _mm512_fmadd_pd(vsd, a, _mm512_mul_pd(vkd, d));
            __m512d nb = _mm512_mul_pd(vko, b);
            __m512d nc = _mm512_mul_pd(vko, cv);
            _mm512_storeu_pd(r0, _mm512_permutex2var_pd(na, idx_lo, nb));
            _mm512_storeu_pd(r0 + 8, _mm512_permutex2var_pd(na, idx_hi, nb));
            _mm512_storeu_pd(r1, _mm512_permutex2var_pd(nc, idx_lo, nd));
            _mm512_storeu_pd(r1 + 8, _mm512_permutex2var_pd(nc, idx_hi, nd));
        }
    }
}

static OPENQML_AVX512_TARGET void avx512_amp_damp_1q_row(
    double *r0, double *r1, size_t dim, size_t mask, size_t step,
    double gamma, double one_m_g, double sqrt_1mg
)
{
    const __m512d vg = _mm512_set1_pd(gamma);
    const __m512d vomg = _mm512_set1_pd(one_m_g);
    const __m512d vsq = _mm512_set1_pd(sqrt_1mg);
    if (mask >= 4u) {
        const size_t m2 = mask * 2u;
        for (size_t cbase = 0; cbase < dim; cbase += step) {
            double *p00 = r0 + cbase * 2u;
            double *p01 = p00 + m2;
            double *p10 = r1 + cbase * 2u;
            double *p11 = p10 + m2;
            for (size_t coff = 0; coff < mask; coff += 4u, p00 += 8, p01 += 8, p10 += 8, p11 += 8) {
                __m512d a = _mm512_loadu_pd(p00);
                __m512d b = _mm512_loadu_pd(p01);
                __m512d c = _mm512_loadu_pd(p10);
                __m512d d = _mm512_loadu_pd(p11);
                _mm512_storeu_pd(p00, _mm512_fmadd_pd(vg, d, a));
                _mm512_storeu_pd(p11, _mm512_mul_pd(vomg, d));
                _mm512_storeu_pd(p01, _mm512_mul_pd(vsq, b));
                _mm512_storeu_pd(p10, _mm512_mul_pd(vsq, c));
            }
        }
    } else if (mask == 1u) {
        const __m512i idx0 = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        const __m512i idx1 = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
        const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
        for (size_t c = 0; c + 8u <= dim; c += 8u, r0 += 16, r1 += 16) {
            __m512d u0 = _mm512_loadu_pd(r0);
            __m512d u1 = _mm512_loadu_pd(r0 + 8);
            __m512d v0 = _mm512_loadu_pd(r1);
            __m512d v1 = _mm512_loadu_pd(r1 + 8);
            __m512d a = _mm512_permutex2var_pd(u0, idx0, u1);
            __m512d b = _mm512_permutex2var_pd(u0, idx1, u1);
            __m512d cv = _mm512_permutex2var_pd(v0, idx0, v1);
            __m512d d = _mm512_permutex2var_pd(v0, idx1, v1);
            __m512d na = _mm512_fmadd_pd(vg, d, a);
            __m512d nd = _mm512_mul_pd(vomg, d);
            __m512d nb = _mm512_mul_pd(vsq, b);
            __m512d nc = _mm512_mul_pd(vsq, cv);
            _mm512_storeu_pd(r0, _mm512_permutex2var_pd(na, idx_lo, nb));
            _mm512_storeu_pd(r0 + 8, _mm512_permutex2var_pd(na, idx_hi, nb));
            _mm512_storeu_pd(r1, _mm512_permutex2var_pd(nc, idx_lo, nd));
            _mm512_storeu_pd(r1 + 8, _mm512_permutex2var_pd(nc, idx_hi, nd));
        }
    }
}

static OPENQML_AVX512_TARGET void avx512_depol_2q_rows_block(
    double *r0, double *r1, double *r2, double *r3,
    size_t c_base, size_t mask_lo, size_t mask_hi, double keep, double mix
)
{
    const __m512d vk = _mm512_set1_pd(keep);
    const __m512d vm = _mm512_set1_pd(mix);
    const size_t o0 = c_base * 2u;
    const size_t o1 = (c_base | mask_lo) * 2u;
    const size_t o2 = (c_base | mask_hi) * 2u;
    const size_t o3 = (c_base | mask_hi | mask_lo) * 2u;
    const size_t len = mask_lo * 2u;
    /* Pass 1: scale all 4 rows across the 4 contiguous segments by keep, while adding mix*tr on diagonals */
    for (size_t j = 0; j < len; j += 8u) {
        __m512d d0 = _mm512_loadu_pd(r0 + o0 + j);
        __m512d d1 = _mm512_loadu_pd(r1 + o1 + j);
        __m512d d2 = _mm512_loadu_pd(r2 + o2 + j);
        __m512d d3 = _mm512_loadu_pd(r3 + o3 + j);
        __m512d add = _mm512_mul_pd(vm, _mm512_add_pd(_mm512_add_pd(d0, d1), _mm512_add_pd(d2, d3)));
        _mm512_storeu_pd(r0 + o0 + j, _mm512_fmadd_pd(vk, d0, add));
        _mm512_storeu_pd(r1 + o1 + j, _mm512_fmadd_pd(vk, d1, add));
        _mm512_storeu_pd(r2 + o2 + j, _mm512_fmadd_pd(vk, d2, add));
        _mm512_storeu_pd(r3 + o3 + j, _mm512_fmadd_pd(vk, d3, add));
    }
    double *rows_d[4] = {r0, r1, r2, r3};
    const size_t offs_d[4] = {o0, o1, o2, o3};
    for (int a = 0; a < 4; a++) {
        double *ra = rows_d[a];
        for (int b = 0; b < 4; b++) {
            if (a == b) continue;
            double *p = ra + offs_d[b];
            for (size_t j = 0; j < len; j += 8u) {
                _mm512_storeu_pd(p + j, _mm512_mul_pd(vk, _mm512_loadu_pd(p + j)));
            }
        }
    }
}
#endif

static PyObject *apply_depolarizing_density_1q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj, *result = NULL;
    int bit_shift = 0;
    double p = 0.0;
    int trusted = 0, finite = 1;
    Py_buffer rho = {0};
    const int rw_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Oid|p", &rho_obj, &bit_shift, &p, &trusted)) {
        return NULL;
    }
    if (!isfinite(p) || p < 0.0 || p > 1.0) {
        PyErr_SetString(PyExc_ValueError, "depolarizing probability p must be finite in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, rw_flags)) {
        return NULL;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1]
        || !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_depolarizing_density_1q requires writable square power-of-two complex128 density matrix.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_shift < 0 || bit_shift >= 63 || ((uint64_t)1u << (unsigned)bit_shift) >= (uint64_t)dim) {
        PyErr_SetString(PyExc_ValueError, "bit_shift out of range for density matrix dimension.");
        goto cleanup;
    }
    const size_t mask = (size_t)1u << (unsigned)bit_shift;
    const size_t step = mask << 1;
    const double keep_diag = 1.0 - (2.0 * p) / 3.0;
    const double swap_diag = (2.0 * p) / 3.0;
    const double keep_off = 1.0 - (4.0 * p) / 3.0;

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && p > 0.0) {
        Complex *mat = (Complex *)rho.buf;
        const size_t n_pairs = dim >> 1u;
        const size_t mask_m1 = mask - 1u;
        const int use_avx512 =
#if OPENQML_CAN_AVX512_RUNTIME
            _openqml_has_avx512() && (((uintptr_t)mat & 7u) == 0u) &&
            (mask >= 4u || (mask == 1u && dim >= 8u));
#else
            0;
#endif
#ifdef _OPENMP
        const int par = (dim * dim >= 4096u);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t rp = 0; rp < (int64_t)n_pairs; rp++) {
            const size_t rbi = (size_t)rp >> (unsigned)bit_shift;
            const size_t roff = (size_t)rp & mask_m1;
            const size_t r0 = rbi * step + roff;
            const size_t r1 = r0 + mask;
            Complex *row0 = mat + r0 * dim;
            Complex *row1 = mat + r1 * dim;
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512) {
                avx512_depol_1q_row(
                    (double *)(void *)row0, (double *)(void *)row1,
                    dim, mask, step, keep_diag, swap_diag, keep_off
                );
                continue;
            }
#endif
            for (size_t cbase = 0; cbase < dim; cbase += step) {
                for (size_t coff = 0; coff < mask; coff++) {
                    size_t c0 = cbase + coff;
                    size_t c1 = c0 + mask;
                    Complex a = row0[c0], b = row0[c1], c = row1[c0], d = row1[c1];
                    row0[c0].real = keep_diag * a.real + swap_diag * d.real;
                    row0[c0].imag = keep_diag * a.imag + swap_diag * d.imag;
                    row1[c1].real = swap_diag * a.real + keep_diag * d.real;
                    row1[c1].imag = swap_diag * a.imag + keep_diag * d.imag;
                    row0[c1].real = keep_off * b.real;
                    row0[c1].imag = keep_off * b.imag;
                    row1[c0].real = keep_off * c.real;
                    row1[c0].imag = keep_off * c.imag;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_depolarizing_density_1q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}


static PyObject *apply_amplitude_damping_density_1q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj, *result = NULL;
    int bit_shift = 0;
    double gamma = 0.0;
    int trusted = 0, finite = 1;
    Py_buffer rho = {0};
    const int rw_flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Oid|p", &rho_obj, &bit_shift, &gamma, &trusted)) {
        return NULL;
    }
    if (!isfinite(gamma) || gamma < 0.0 || gamma > 1.0) {
        PyErr_SetString(PyExc_ValueError, "amplitude damping gamma must be finite in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, rw_flags)) {
        return NULL;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1]
        || !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_amplitude_damping_density_1q requires writable square power-of-two complex128 density matrix.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_shift < 0 || bit_shift >= 63 || ((uint64_t)1u << (unsigned)bit_shift) >= (uint64_t)dim) {
        PyErr_SetString(PyExc_ValueError, "bit_shift out of range for density matrix dimension.");
        goto cleanup;
    }
    const size_t mask = (size_t)1u << (unsigned)bit_shift;
    const size_t step = mask << 1;
    const double one_m_g = 1.0 - gamma;
    const double sqrt_1mg = sqrt(one_m_g);

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && gamma > 0.0) {
        Complex *mat = (Complex *)rho.buf;
        const size_t n_pairs = dim >> 1u;
        const size_t mask_m1 = mask - 1u;
        const int use_avx512 =
#if OPENQML_CAN_AVX512_RUNTIME
            _openqml_has_avx512() && (((uintptr_t)mat & 7u) == 0u) &&
            (mask >= 4u || (mask == 1u && dim >= 8u));
#else
            0;
#endif
#ifdef _OPENMP
        const int par = (dim * dim >= 4096u);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t rp = 0; rp < (int64_t)n_pairs; rp++) {
            const size_t rbi = (size_t)rp >> (unsigned)bit_shift;
            const size_t roff = (size_t)rp & mask_m1;
            const size_t r0 = rbi * step + roff;
            const size_t r1 = r0 + mask;
            Complex *row0 = mat + r0 * dim;
            Complex *row1 = mat + r1 * dim;
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512) {
                avx512_amp_damp_1q_row(
                    (double *)(void *)row0, (double *)(void *)row1,
                    dim, mask, step, gamma, one_m_g, sqrt_1mg
                );
                continue;
            }
#endif
            for (size_t cbase = 0; cbase < dim; cbase += step) {
                for (size_t coff = 0; coff < mask; coff++) {
                    size_t c0 = cbase + coff;
                    size_t c1 = c0 + mask;
                    Complex a = row0[c0], b = row0[c1], c = row1[c0], d = row1[c1];
                    row0[c0].real = a.real + gamma * d.real;
                    row0[c0].imag = a.imag + gamma * d.imag;
                    row1[c1].real = one_m_g * d.real;
                    row1[c1].imag = one_m_g * d.imag;
                    row0[c1].real = sqrt_1mg * b.real;
                    row0[c1].imag = sqrt_1mg * b.imag;
                    row1[c0].real = sqrt_1mg * c.real;
                    row1[c0].imag = sqrt_1mg * c.imag;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_amplitude_damping_density_1q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}

static PyObject *apply_phase_damping_density_1q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj = NULL;
    PyObject *result = NULL;
    Py_ssize_t bit_shift_s = 0;
    double gamma = 0.0;
    int trusted = 0;
    int finite = 1;
    Py_buffer rho = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Ond|p", &rho_obj, &bit_shift_s, &gamma, &trusted)) {
        return NULL;
    }
    if (!isfinite(gamma) || gamma < 0.0 || gamma > 1.0) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_damping_density_1q gamma must be finite in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1] ||
        !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_damping_density_1q requires a writable square 2D power-of-two complex128 array.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_shift_s < 0 || bit_shift_s >= 62 || (((size_t)1u) << (size_t)bit_shift_s) >= dim) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_damping_density_1q bit_shift out of range.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && gamma > 0.0) {
        const size_t step = ((size_t)1u) << (size_t)bit_shift_s;
        const size_t stride = step << 1;
        const size_t n_blocks = dim / stride;
        const double sqrt_1mg = sqrt(1.0 - gamma);
        Complex *data = (Complex *)rho.buf;

#ifdef _OPENMP
        const int par = (dim * dim >= OMP_TOTAL_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t rb = 0; rb < (int64_t)n_blocks; rb++) {
            const size_t r_base = (size_t)rb * stride;
            for (size_t r_off = 0; r_off < step; r_off++) {
                const size_t r0 = r_base + r_off;
                const size_t r1 = r0 + step;
                Complex *row0 = data + r0 * dim;
                Complex *row1 = data + r1 * dim;
                for (size_t cb = 0; cb < n_blocks; cb++) {
                    const size_t c_base = cb * stride;
                    for (size_t c_off = 0; c_off < step; c_off++) {
                        const size_t c0 = c_base + c_off;
                        const size_t c1 = c0 + step;
                        row0[c1].real *= sqrt_1mg;
                        row0[c1].imag *= sqrt_1mg;
                        row1[c0].real *= sqrt_1mg;
                        row1[c0].imag *= sqrt_1mg;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_damping_density_1q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}

static PyObject *apply_bit_flip_density_1q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj = NULL;
    PyObject *result = NULL;
    Py_ssize_t bit_shift_s = 0;
    double p = 0.0;
    int trusted = 0;
    int finite = 1;
    Py_buffer rho = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Ond|p", &rho_obj, &bit_shift_s, &p, &trusted)) {
        return NULL;
    }
    if (!isfinite(p) || p < 0.0 || p > 1.0) {
        PyErr_SetString(PyExc_ValueError, "apply_bit_flip_density_1q p must be finite in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1] ||
        !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError, "apply_bit_flip_density_1q requires a writable square 2D power-of-two complex128 array.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_shift_s < 0 || bit_shift_s >= 62 || (((size_t)1u) << (size_t)bit_shift_s) >= dim) {
        PyErr_SetString(PyExc_ValueError, "apply_bit_flip_density_1q bit_shift out of range.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && p > 0.0) {
        const size_t step = ((size_t)1u) << (size_t)bit_shift_s;
        const size_t stride = step << 1;
        const size_t n_blocks = dim / stride;
        const double keep = 1.0 - p;
        const double flip = p;
        Complex *data = (Complex *)rho.buf;

#ifdef _OPENMP
        const int par = (dim * dim >= OMP_TOTAL_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t rb = 0; rb < (int64_t)n_blocks; rb++) {
            const size_t r_base = (size_t)rb * stride;
            for (size_t r_off = 0; r_off < step; r_off++) {
                const size_t r0 = r_base + r_off;
                const size_t r1 = r0 + step;
                Complex *row0 = data + r0 * dim;
                Complex *row1 = data + r1 * dim;
                for (size_t cb = 0; cb < n_blocks; cb++) {
                    const size_t c_base = cb * stride;
                    for (size_t c_off = 0; c_off < step; c_off++) {
                        const size_t c0 = c_base + c_off;
                        const size_t c1 = c0 + step;
                        const Complex a = row0[c0], b = row0[c1], c = row1[c0], d = row1[c1];
                        row0[c0].real = keep * a.real + flip * d.real;
                        row0[c0].imag = keep * a.imag + flip * d.imag;
                        row0[c1].real = keep * b.real + flip * c.real;
                        row0[c1].imag = keep * b.imag + flip * c.imag;
                        row1[c0].real = keep * c.real + flip * b.real;
                        row1[c0].imag = keep * c.imag + flip * b.imag;
                        row1[c1].real = keep * d.real + flip * a.real;
                        row1[c1].imag = keep * d.imag + flip * a.imag;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_bit_flip_density_1q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}

static PyObject *apply_phase_flip_density_1q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj = NULL;
    PyObject *result = NULL;
    Py_ssize_t bit_shift_s = 0;
    double p = 0.0;
    int trusted = 0;
    int finite = 1;
    Py_buffer rho = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Ond|p", &rho_obj, &bit_shift_s, &p, &trusted)) {
        return NULL;
    }
    if (!isfinite(p) || p < 0.0 || p > 1.0) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_flip_density_1q p must be finite in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1] ||
        !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_flip_density_1q requires a writable square 2D power-of-two complex128 array.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_shift_s < 0 || bit_shift_s >= 62 || (((size_t)1u) << (size_t)bit_shift_s) >= dim) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_flip_density_1q bit_shift out of range.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && p > 0.0) {
        const size_t step = ((size_t)1u) << (size_t)bit_shift_s;
        const size_t stride = step << 1;
        const size_t n_blocks = dim / stride;
        const double scale = 1.0 - 2.0 * p;
        Complex *data = (Complex *)rho.buf;

#ifdef _OPENMP
        const int par = (dim * dim >= OMP_TOTAL_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t rb = 0; rb < (int64_t)n_blocks; rb++) {
            const size_t r_base = (size_t)rb * stride;
            for (size_t r_off = 0; r_off < step; r_off++) {
                const size_t r0 = r_base + r_off;
                const size_t r1 = r0 + step;
                Complex *row0 = data + r0 * dim;
                Complex *row1 = data + r1 * dim;
                for (size_t cb = 0; cb < n_blocks; cb++) {
                    const size_t c_base = cb * stride;
                    for (size_t c_off = 0; c_off < step; c_off++) {
                        const size_t c0 = c_base + c_off;
                        const size_t c1 = c0 + step;
                        row0[c1].real *= scale;
                        row0[c1].imag *= scale;
                        row1[c0].real *= scale;
                        row1[c0].imag *= scale;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_flip_density_1q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}


static PyObject *apply_depolarizing_density_2q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj = NULL;
    PyObject *result = NULL;
    Py_ssize_t bit_a_s = 0;
    Py_ssize_t bit_b_s = 0;
    double p = 0.0;
    int trusted = 0;
    int finite = 1;
    Py_buffer rho = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Onnd|p", &rho_obj, &bit_a_s, &bit_b_s, &p, &trusted)) {
        return NULL;
    }
    if (!isfinite(p) || p < 0.0 || p > 1.0) {
        PyErr_SetString(PyExc_ValueError, "apply_depolarizing_density_2q probability p must be finite in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1] ||
        !power_of_two(rho.shape[0]) || rho.shape[0] < 4) {
        PyErr_SetString(PyExc_ValueError, "apply_depolarizing_density_2q requires a writable square 2D power-of-two (>=4) complex128 array.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_a_s < 0 || bit_b_s < 0 || bit_a_s >= 62 || bit_b_s >= 62 || bit_a_s == bit_b_s ||
        (((size_t)1u) << (size_t)bit_a_s) >= dim || (((size_t)1u) << (size_t)bit_b_s) >= dim) {
        PyErr_SetString(PyExc_ValueError, "apply_depolarizing_density_2q bit shifts must be distinct and in range.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && p > 0.0) {
        const size_t lo = (size_t)(bit_a_s < bit_b_s ? bit_a_s : bit_b_s);
        const size_t hi = (size_t)(bit_a_s < bit_b_s ? bit_b_s : bit_a_s);
        const size_t mask_lo = ((size_t)1u) << lo;
        const size_t mask_hi = ((size_t)1u) << hi;
        const size_t low_mask = mask_lo - 1u;
        const size_t mid_mask = (mask_hi >> 1) - mask_lo;
        const size_t hi_mask = ~(low_mask | mid_mask);
        const size_t n_other = dim >> 2;
        const double keep = 1.0 - (16.0 / 15.0) * p;
        const double mix = (4.0 / 15.0) * p;
        Complex *data = (Complex *)rho.buf;

#ifdef _OPENMP
        const int par = (dim * dim >= OMP_TOTAL_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t gr_i = 0; gr_i < (int64_t)n_other; gr_i++) {
            const size_t gr = (size_t)gr_i;
            const size_t r_base = ((gr & hi_mask) << 2) | ((gr & mid_mask) << 1) | (gr & low_mask);
            const size_t r0 = r_base;
            const size_t r1 = r_base | mask_lo;
            const size_t r2 = r_base | mask_hi;
            const size_t r3 = r2 | mask_lo;
            Complex *rows[4] = {data + r0 * dim, data + r1 * dim, data + r2 * dim, data + r3 * dim};

#if OPENQML_CAN_AVX512_RUNTIME
            if (mask_lo >= 4u && _openqml_has_avx512() && (((uintptr_t)data & 7u) == 0u)) {
                const size_t n_cblocks = n_other >> lo;
                for (size_t cb = 0; cb < n_cblocks; cb++) {
                    const size_t gc = cb << lo;
                    const size_t c_base = ((gc & hi_mask) << 2) | ((gc & mid_mask) << 1);
                    avx512_depol_2q_rows_block(
                        (double *)(void *)rows[0], (double *)(void *)rows[1],
                        (double *)(void *)rows[2], (double *)(void *)rows[3],
                        c_base, mask_lo, mask_hi, keep, mix
                    );
                }
                continue;
            }
#endif
            for (size_t gc = 0; gc < n_other; gc++) {
                const size_t c_base = ((gc & hi_mask) << 2) | ((gc & mid_mask) << 1) | (gc & low_mask);
                const size_t cols[4] = {c_base, c_base | mask_lo, c_base | mask_hi, c_base | mask_hi | mask_lo};
                const double tr_re =
                    rows[0][cols[0]].real + rows[1][cols[1]].real +
                    rows[2][cols[2]].real + rows[3][cols[3]].real;
                const double tr_im =
                    rows[0][cols[0]].imag + rows[1][cols[1]].imag +
                    rows[2][cols[2]].imag + rows[3][cols[3]].imag;
                const double add_re = mix * tr_re;
                const double add_im = mix * tr_im;

                for (int a = 0; a < 4; a++) {
                    Complex *ra = rows[a];
                    for (int b = 0; b < 4; b++) {
                        Complex v = ra[cols[b]];
                        double nr = keep * v.real;
                        double ni = keep * v.imag;
                        if (a == b) {
                            nr += add_re;
                            ni += add_im;
                        }
                        ra[cols[b]].real = nr;
                        ra[cols[b]].imag = ni;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_depolarizing_density_2q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}

static PyObject *state_density_fidelity_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *states_obj = NULL;
    PyObject *rho_obj = NULL;
    PyObject *out_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    Py_buffer states = {0}, rho = {0}, out = {0};
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOO|p", &states_obj, &rho_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(states_obj, &states, rflags) ||
        PyObject_GetBuffer(rho_obj, &rho, rflags) ||
        PyObject_GetBuffer(out_obj, &out, wflags)) {
        goto cleanup;
    }
    if (!is_complex128(&states) || states.ndim != 2 || states.shape[0] < 0 || states.shape[1] < 2 ||
        !is_complex128(&rho) || rho.ndim != 2 ||
        rho.shape[0] != states.shape[1] || rho.shape[1] != states.shape[1] ||
        !is_float64(&out) || out.ndim != 1 || out.shape[0] != states.shape[0] ||
        overlap(&states, &out) || overlap(&rho, &out)) {
        PyErr_SetString(PyExc_ValueError,
                        "state_density_fidelity_batch requires states(B,D) complex128, rho(D,D) complex128, out(B,) float64.");
        goto cleanup;
    }

    const size_t batch = (size_t)states.shape[0];
    const size_t dim = (size_t)states.shape[1];

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&states) && finite_buffer(&rho);
    }
    if (finite && batch > 0) {
        const Complex *s_ptr = (const Complex *)states.buf;
        const Complex *r_ptr = (const Complex *)rho.buf;
        double *o_ptr = (double *)out.buf;

#ifdef _OPENMP
        const int par = (batch * dim * dim >= OMP_TOTAL_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t b_i = 0; b_i < (int64_t)batch; b_i++) {
            const size_t b = (size_t)b_i;
            const Complex *psi = s_ptr + b * dim;
            double sum = 0.0;
            double comp = 0.0;

            for (size_t i = 0; i < dim; i++) {
                const Complex pi = psi[i];
                const Complex *row = r_ptr + i * dim;
                /* Diagonal term: Re(rho_ii) * |psi_i|^2 */
                const double diag_term = row[i].real * (pi.real * pi.real + pi.imag * pi.imag);
                neumaier_add(&sum, &comp, diag_term);

                /* Strictly upper triangle: 2 * Re(conj(psi_i) * rho_ij * psi_j) */
                double row_re = 0.0;
                double row_im = 0.0;
                for (size_t j = i + 1; j < dim; j++) {
                    const Complex rij = row[j];
                    const Complex pj = psi[j];
                    row_re += rij.real * pj.real - rij.imag * pj.imag;
                    row_im += rij.real * pj.imag + rij.imag * pj.real;
                }
                const double off_term = 2.0 * (pi.real * row_re + pi.imag * row_im);
                neumaier_add(&sum, &comp, off_term);
            }
            o_ptr[b] = sum + comp;
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "state_density_fidelity_batch inputs must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (rho.obj) PyBuffer_Release(&rho);
    if (states.obj) PyBuffer_Release(&states);
    return result;
}

static PyObject *apply_generalized_amplitude_damping_density_1q(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj = NULL;
    PyObject *result = NULL;
    Py_ssize_t bit_shift_s = 0;
    double gamma = 0.0;
    double p_excited = 0.0;
    int trusted = 0;
    int finite = 1;
    Py_buffer rho = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "Ondd|p", &rho_obj, &bit_shift_s, &gamma, &p_excited, &trusted)) {
        return NULL;
    }
    if (!isfinite(gamma) || gamma < 0.0 || gamma > 1.0 ||
        !isfinite(p_excited) || p_excited < 0.0 || p_excited > 1.0) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_generalized_amplitude_damping_density_1q requires finite gamma and p_excited in [0.0, 1.0].");
        return NULL;
    }
    if (PyObject_GetBuffer(rho_obj, &rho, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&rho) || rho.ndim != 2 || rho.shape[0] != rho.shape[1] ||
        !power_of_two(rho.shape[0]) || rho.shape[0] < 2) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_generalized_amplitude_damping_density_1q requires a writable square 2D power-of-two complex128 array.");
        goto cleanup;
    }
    const size_t dim = (size_t)rho.shape[0];
    if (bit_shift_s < 0 || bit_shift_s >= 62 || (((size_t)1u) << (size_t)bit_shift_s) >= dim) {
        PyErr_SetString(PyExc_ValueError, "apply_generalized_amplitude_damping_density_1q bit_shift out of range.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&rho);
    }
    if (finite && gamma > 0.0) {
        const size_t step = ((size_t)1u) << (size_t)bit_shift_s;
        const size_t stride = step << 1;
        const size_t n_blocks = dim / stride;
        const double c00 = 1.0 - gamma * p_excited;
        const double c01 = gamma * (1.0 - p_excited);
        const double c10 = gamma * p_excited;
        const double c11 = 1.0 - gamma * (1.0 - p_excited);
        const double sqrt_1mg = sqrt(1.0 - gamma);
        Complex *data = (Complex *)rho.buf;

#ifdef _OPENMP
        const int par = (dim * dim >= OMP_TOTAL_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par)
#endif
        for (int64_t rb = 0; rb < (int64_t)n_blocks; rb++) {
            const size_t r_base = (size_t)rb * stride;
            for (size_t r_off = 0; r_off < step; r_off++) {
                const size_t r0 = r_base + r_off;
                const size_t r1 = r0 + step;
                Complex *row0 = data + r0 * dim;
                Complex *row1 = data + r1 * dim;
                for (size_t cb = 0; cb < n_blocks; cb++) {
                    const size_t c_base = cb * stride;
                    for (size_t c_off = 0; c_off < step; c_off++) {
                        const size_t c0 = c_base + c_off;
                        const size_t c1 = c0 + step;
                        const Complex a = row0[c0];
                        const Complex b = row0[c1];
                        const Complex c = row1[c0];
                        const Complex d = row1[c1];
                        row0[c0].real = c00 * a.real + c01 * d.real;
                        row0[c0].imag = c00 * a.imag + c01 * d.imag;
                        row1[c1].real = c10 * a.real + c11 * d.real;
                        row1[c1].imag = c10 * a.imag + c11 * d.imag;
                        row0[c1].real = sqrt_1mg * b.real;
                        row0[c1].imag = sqrt_1mg * b.imag;
                        row1[c0].real = sqrt_1mg * c.real;
                        row1[c0].imag = sqrt_1mg * c.imag;
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_generalized_amplitude_damping_density_1q rho buffer must be finite.");
        goto cleanup;
    }
    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (rho.obj) PyBuffer_Release(&rho);
    return result;
}

static PyObject *mps_apply_1q_site(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *site_obj = NULL, *mat_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    Py_buffer site = {0}, mat = {0};
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OO|p", &site_obj, &mat_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(site_obj, &site, wflags) ||
        PyObject_GetBuffer(mat_obj, &mat, rflags)) {
        goto cleanup;
    }
    if (!is_complex128(&site) || site.ndim != 3 || site.shape[1] != 2 ||
        site.shape[0] < 0 || site.shape[2] < 0 ||
        !is_complex128(&mat) || mat.ndim != 2 || mat.shape[0] != 2 || mat.shape[1] != 2 ||
        overlap(&site, &mat)) {
        PyErr_SetString(PyExc_ValueError,
                        "mps_apply_1q_site requires non-overlapping writable complex128 site (chi_L, 2, chi_R) and (2, 2) matrix.");
        goto cleanup;
    }

    const size_t chi_l = (size_t)site.shape[0];
    const size_t chi_r = (size_t)site.shape[2];
    const Complex *m_ptr = (const Complex *)mat.buf;
    Complex u[4] = {m_ptr[0], m_ptr[1], m_ptr[2], m_ptr[3]};

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&site) && finite_buffer(&mat);
    }
    if (finite && chi_l > 0 && chi_r > 0) {
        char *base = (char *)site.buf;
        const size_t row_bytes = chi_r * sizeof(Complex);
        const size_t stride_a = 2u * row_bytes;
#ifdef _OPENMP
        const int use_omp = (chi_l >= 4u && chi_l * chi_r >= 32768u);
        #pragma omp parallel for schedule(static) if(use_omp)
#endif
        for (int64_t a = 0; a < (int64_t)chi_l; ++a) {
            char *p0 = base + (size_t)a * stride_a;
            char *p1 = p0 + row_bytes;
            simd_apply_1q_range(p0, p1, p0, p1, chi_r, u);
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_apply_1q_site encountered non-finite values.");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (mat.obj) PyBuffer_Release(&mat);
    if (site.obj) PyBuffer_Release(&site);
    return result;
}

static PyObject *mps_contract_2q_gate(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *left_obj = NULL, *right_obj = NULL, *mat_obj = NULL, *out_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer left = {0}, right = {0}, mat = {0}, out = {0};
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOOO|p", &left_obj, &right_obj, &mat_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(left_obj, &left, rflags) ||
        PyObject_GetBuffer(right_obj, &right, rflags) ||
        PyObject_GetBuffer(mat_obj, &mat, rflags) ||
        PyObject_GetBuffer(out_obj, &out, wflags)) {
        goto cleanup;
    }
    if (!is_complex128(&left) || left.ndim != 3 || left.shape[1] != 2 ||
        !is_complex128(&right) || right.ndim != 3 || right.shape[1] != 2 ||
        left.shape[2] != right.shape[0] ||
        !is_complex128(&mat) || mat.ndim != 2 || mat.shape[0] != 4 || mat.shape[1] != 4 ||
        !is_complex128(&out) || out.ndim != 2 ||
        out.shape[0] != 2 * left.shape[0] || out.shape[1] != 2 * right.shape[2] ||
        left.shape[0] < 0 || left.shape[2] < 0 || right.shape[2] < 0 ||
        overlap(&out, &left) || overlap(&out, &right) || overlap(&out, &mat)) {
        PyErr_SetString(PyExc_ValueError,
                        "mps_contract_2q_gate requires non-overlapping complex128 left(chi_L,2,chi_M), right(chi_M,2,chi_R), mat(4,4), out(2*chi_L,2*chi_R).");
        goto cleanup;
    }

    const size_t chi_l = (size_t)left.shape[0];
    const size_t chi_m = (size_t)left.shape[2];
    const size_t chi_r = (size_t)right.shape[2];
    const Complex *l_ptr = (const Complex *)left.buf;
    const Complex *r_ptr = (const Complex *)right.buf;
    const Complex *m_ptr = (const Complex *)mat.buf;
    Complex *o_ptr = (Complex *)out.buf;
    Complex gate[16];
    for (size_t i = 0; i < 16u; ++i) {
        gate[i] = m_ptr[i];
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&left) && finite_buffer(&right) && finite_buffer(&mat);
    }
    if (finite && chi_l > 0 && chi_r > 0) {
        const size_t out_cols = 2u * chi_r;
        const size_t b_stride = 2u * chi_r;
#ifdef _OPENMP
        const int use_omp = (chi_l >= 4u && chi_l * chi_m * chi_r >= 16384u);
        #pragma omp parallel if(use_omp)
#endif
        {
            Complex stack_buf[4 * 256];
            Complex *buf = (chi_r <= 256u) ? stack_buf : (Complex *)malloc(4u * chi_r * sizeof(Complex));
            if (buf == NULL) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                alloc_ok = 0;
            }
#ifdef _OPENMP
            if (chi_r > 256u) {
                #pragma omp barrier
            }
#endif
            if (alloc_ok) {
                Complex *b00 = buf;
                Complex *b01 = buf + chi_r;
                Complex *b10 = buf + 2u * chi_r;
                Complex *b11 = buf + 3u * chi_r;
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int64_t a_i = 0; a_i < (int64_t)chi_l; ++a_i) {
                    const size_t a = (size_t)a_i;
                    memset(buf, 0, 4u * chi_r * sizeof(Complex));
                    const Complex *l0 = l_ptr + (2u * a) * chi_m;
                    const Complex *l1 = l0 + chi_m;
                    for (size_t b = 0; b < chi_m; ++b) {
                        const double l0r = l0[b].real, l0i = l0[b].imag;
                        const double l1r = l1[b].real, l1i = l1[b].imag;
                        const int nz0 = (l0r != 0.0 || l0i != 0.0);
                        const int nz1 = (l1r != 0.0 || l1i != 0.0);
                        if (!nz0 && !nz1) continue;
                        const Complex *r0 = r_ptr + b * b_stride;
                        const Complex *r1 = r0 + chi_r;
                        if (nz0) {
                            for (size_t c = 0; c < chi_r; ++c) {
                                const double r0r = r0[c].real, r0i = r0[c].imag;
                                const double r1r = r1[c].real, r1i = r1[c].imag;
                                b00[c].real += l0r * r0r - l0i * r0i;
                                b00[c].imag += l0r * r0i + l0i * r0r;
                                b01[c].real += l0r * r1r - l0i * r1i;
                                b01[c].imag += l0r * r1i + l0i * r1r;
                            }
                        }
                        if (nz1) {
                            for (size_t c = 0; c < chi_r; ++c) {
                                const double r0r = r0[c].real, r0i = r0[c].imag;
                                const double r1r = r1[c].real, r1i = r1[c].imag;
                                b10[c].real += l1r * r0r - l1i * r0i;
                                b10[c].imag += l1r * r0i + l1i * r0r;
                                b11[c].real += l1r * r1r - l1i * r1i;
                                b11[c].imag += l1r * r1i + l1i * r1r;
                            }
                        }
                    }
                    Complex *o00 = o_ptr + (2u * a) * out_cols;
                    Complex *o01 = o00 + chi_r;
                    Complex *o10 = o_ptr + (2u * a + 1u) * out_cols;
                    Complex *o11 = o10 + chi_r;
                    simd_apply_2q_range_hoisted(
                        (const char *)b00, (const char *)b01,
                        (const char *)b10, (const char *)b11,
                        (char *)o00, (char *)o01,
                        (char *)o10, (char *)o11,
                        chi_r, gate
                    );
                }
            }
            if (buf != stack_buf) {
                free(buf);
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_contract_2q_gate encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (mat.obj) PyBuffer_Release(&mat);
    if (right.obj) PyBuffer_Release(&right);
    if (left.obj) PyBuffer_Release(&left);
    return result;
}

/* Complex Householder Thin-QR: A (m x n, m >= n) -> Q (m x n), R (n x n) in C99.
 * Computes exact unitary Q (Q^H Q = I_n) and upper-triangular R such that A = Q R.
 */
static int complex_householder_thin_qr(
    const Complex *a_in, size_t m, size_t n,
    Complex *q_out, Complex *r_out
)
{
    /* Work copy W (m x n) stores R in upper triangle and Householder vectors below diagonal */
    Complex *w = (Complex *)malloc(m * n * sizeof(Complex));
    Complex *tau = (Complex *)malloc(n * sizeof(Complex));
    if (w == NULL || tau == NULL) {
        free(w);
        free(tau);
        return 0;
    }
    memcpy(w, a_in, m * n * sizeof(Complex));

    for (size_t k = 0; k < n; ++k) {
        /* Compute scaled 2-norm of column k from row k..m-1 to prevent underflow/overflow NaNs */
        double col_max = 0.0;
        for (size_t i = k; i < m; ++i) {
            const Complex x = w[i * n + k];
            const double ar = fabs(x.real);
            const double ai = fabs(x.imag);
            if (ar > col_max) col_max = ar;
            if (ai > col_max) col_max = ai;
        }
        if (col_max == 0.0) {
            tau[k].real = 0.0;
            tau[k].imag = 0.0;
            continue;
        }
        double scaled_norm2 = 0.0;
        for (size_t i = k; i < m; ++i) {
            const double sr = w[i * n + k].real / col_max;
            const double si = w[i * n + k].imag / col_max;
            scaled_norm2 += sr * sr + si * si;
        }
        const double scaled_norm = sqrt(scaled_norm2);
        const double sa_r = w[k * n + k].real / col_max;
        const double sa_i = w[k * n + k].imag / col_max;
        const double abs_sa = hypot(sa_r, sa_i);
        /* Choose sign to avoid cancellation: beta = -exp(i*arg(alpha)) * norm */
        double sb_r, sb_i;
        if (abs_sa == 0.0) {
            sb_r = -scaled_norm;
            sb_i = 0.0;
        } else {
            sb_r = -(sa_r / abs_sa) * scaled_norm;
            sb_i = -(sa_i / abs_sa) * scaled_norm;
        }
        const double beta_r = col_max * sb_r;
        const double beta_i = col_max * sb_i;
        /* Scaled v_0 = (alpha - beta) / col_max has |sv0| >= scaled_norm >= 1.0 */
        const double sv0r = sa_r - sb_r;
        const double sv0i = sa_i - sb_i;
        const double sv0_norm2 = sv0r * sv0r + sv0i * sv0i;
        const double inv_sv0_r = sv0r / sv0_norm2;
        const double inv_sv0_i = -sv0i / sv0_norm2;
        double v_tail_norm2 = 0.0;
        for (size_t i = k + 1u; i < m; ++i) {
            const double sxr = w[i * n + k].real / col_max;
            const double sxi = w[i * n + k].imag / col_max;
            const double vr = sxr * inv_sv0_r - sxi * inv_sv0_i;
            const double vi = sxr * inv_sv0_i + sxi * inv_sv0_r;
            w[i * n + k].real = vr;
            w[i * n + k].imag = vi;
            v_tail_norm2 += vr * vr + vi * vi;
        }
        const double tau_real = 2.0 / (1.0 + v_tail_norm2);
        tau[k].real = tau_real;
        tau[k].imag = 0.0;
        w[k * n + k].real = beta_r;
        w[k * n + k].imag = beta_i;

        /* Apply reflector H_k = I - tau * v * v^H to trailing columns j = k+1..n-1 */
        for (size_t j = k + 1u; j < n; ++j) {
            /* dot = v^H * w[k..m-1, j] = w[k, j] + sum_{i>k} conj(v[i]) * w[i, j] */
            double dr = w[k * n + j].real;
            double di = w[k * n + j].imag;
            for (size_t i = k + 1u; i < m; ++i) {
                const double vr = w[i * n + k].real;
                const double vi = w[i * n + k].imag;
                const double xr = w[i * n + j].real;
                const double xi = w[i * n + j].imag;
                dr += vr * xr + vi * xi;
                di += vr * xi - vi * xr;
            }
            dr *= tau_real;
            di *= tau_real;
            w[k * n + j].real -= dr;
            w[k * n + j].imag -= di;
            for (size_t i = k + 1u; i < m; ++i) {
                const double vr = w[i * n + k].real;
                const double vi = w[i * n + k].imag;
                w[i * n + j].real -= vr * dr - vi * di;
                w[i * n + j].imag -= vr * di + vi * dr;
            }
        }
    }

    /* Extract upper-triangular R (n x n) */
    memset(r_out, 0, n * n * sizeof(Complex));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j < n; ++j) {
            r_out[i * n + j] = w[i * n + j];
        }
    }

    /* Accumulate Q (m x n) by applying H_k backwards to I_{m x n} */
    memset(q_out, 0, m * n * sizeof(Complex));
    for (size_t i = 0; i < n; ++i) {
        q_out[i * n + i].real = 1.0;
    }
    for (size_t kk = n; kk > 0; --kk) {
        const size_t k = kk - 1u;
        const double tau_real = tau[k].real;
        if (tau_real == 0.0) continue;
        for (size_t j = k; j < n; ++j) {
            double dr = q_out[k * n + j].real;
            double di = q_out[k * n + j].imag;
            for (size_t i = k + 1u; i < m; ++i) {
                const double vr = w[i * n + k].real;
                const double vi = w[i * n + k].imag;
                const double qr = q_out[i * n + j].real;
                const double qi = q_out[i * n + j].imag;
                dr += vr * qr + vi * qi;
                di += vr * qi - vi * qr;
            }
            dr *= tau_real;
            di *= tau_real;
            q_out[k * n + j].real -= dr;
            q_out[k * n + j].imag -= di;
            for (size_t i = k + 1u; i < m; ++i) {
                const double vr = w[i * n + k].real;
                const double vi = w[i * n + k].imag;
                q_out[i * n + j].real -= vr * dr - vi * di;
                q_out[i * n + j].imag -= vr * di + vi * dr;
            }
        }
    }

    free(w);
    free(tau);
    return 1;
}

static PyObject *mps_move_center_step(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *cur_obj = NULL, *nbr_obj = NULL, *out_cur_obj = NULL, *out_nbr_obj = NULL;
    PyObject *result = NULL;
    int direction = 1; /* +1: move right (cur -> cur+1), -1: move left (cur -> cur-1) */
    int trusted = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer cur = {0}, nbr = {0}, out_cur = {0}, out_nbr = {0};
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOOOi|p", &cur_obj, &nbr_obj, &out_cur_obj, &out_nbr_obj, &direction, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(cur_obj, &cur, rflags) ||
        PyObject_GetBuffer(nbr_obj, &nbr, rflags) ||
        PyObject_GetBuffer(out_cur_obj, &out_cur, wflags) ||
        PyObject_GetBuffer(out_nbr_obj, &out_nbr, wflags)) {
        goto cleanup;
    }
    if (!is_complex128(&cur) || cur.ndim != 3 || cur.shape[1] != 2 ||
        !is_complex128(&nbr) || nbr.ndim != 3 || nbr.shape[1] != 2 ||
        !is_complex128(&out_cur) || out_cur.ndim != 3 || out_cur.shape[1] != 2 ||
        !is_complex128(&out_nbr) || out_nbr.ndim != 3 || out_nbr.shape[1] != 2 ||
        (direction != 1 && direction != -1) ||
        overlap(&out_cur, &out_nbr) || overlap(&out_cur, &cur) || overlap(&out_cur, &nbr) ||
        overlap(&out_nbr, &cur) || overlap(&out_nbr, &nbr)) {
        PyErr_SetString(PyExc_ValueError, "mps_move_center_step requires non-overlapping complex128 3D MPS tensors and direction +/-1.");
        goto cleanup;
    }

    const size_t c_l = (size_t)cur.shape[0];
    const size_t c_r = (size_t)cur.shape[2];
    const size_t n_l = (size_t)nbr.shape[0];
    const size_t n_r = (size_t)nbr.shape[2];

    if (direction == 1) {
        const size_t m = 2u * c_l;
        const size_t n = c_r;
        const size_t k = (m < n) ? m : n;
        if (n_l != c_r ||
            (size_t)out_cur.shape[0] != c_l || (size_t)out_cur.shape[2] != k ||
            (size_t)out_nbr.shape[0] != k || (size_t)out_nbr.shape[2] != n_r) {
            PyErr_SetString(PyExc_ValueError, "mps_move_center_step shape mismatch for direction=+1.");
            goto cleanup;
        }
        const Complex *a_ptr = (const Complex *)cur.buf;
        const Complex *b_ptr = (const Complex *)nbr.buf;
        Complex *oc_ptr = (Complex *)out_cur.buf;
        Complex *on_ptr = (Complex *)out_nbr.buf;
        const size_t b_cols = 2u * n_r;

        Py_BEGIN_ALLOW_THREADS
        if (!trusted) {
            finite = finite_buffer(&cur) && finite_buffer(&nbr);
        }
        if (finite && k > 0 && b_cols > 0) {
            if (m <= n) {
                /* Exact isometric shortcut: Q = I_m, R = A (m x n) */
                memset(oc_ptr, 0, m * m * sizeof(Complex));
                for (size_t i = 0; i < m; ++i) oc_ptr[i * m + i].real = 1.0;
                memset(on_ptr, 0, m * b_cols * sizeof(Complex));
                for (size_t i = 0; i < m; ++i) {
                    const Complex *a_row = a_ptr + i * n;
                    Complex *o_row = on_ptr + i * b_cols;
                    for (size_t p = 0; p < n; ++p) {
                        const double ar = a_row[p].real, ai = a_row[p].imag;
                        if (ar == 0.0 && ai == 0.0) continue;
                        const Complex *b_row = b_ptr + p * b_cols;
                        for (size_t j = 0; j < b_cols; ++j) {
                            o_row[j].real += ar * b_row[j].real - ai * b_row[j].imag;
                            o_row[j].imag += ar * b_row[j].imag + ai * b_row[j].real;
                        }
                    }
                }
            } else {
                Complex *r_mat = (Complex *)malloc(k * n * sizeof(Complex));
                if (r_mat == NULL) {
                    alloc_ok = 0;
                } else {
                    alloc_ok = complex_householder_thin_qr(a_ptr, m, n, oc_ptr, r_mat);
                    if (alloc_ok) {
                        /* Upper-triangular R (k x n) @ B (n x b_cols) */
                        memset(on_ptr, 0, k * b_cols * sizeof(Complex));
                        for (size_t i = 0; i < k; ++i) {
                            const Complex *r_row = r_mat + i * n;
                            Complex *o_row = on_ptr + i * b_cols;
                            for (size_t p = i; p < n; ++p) {
                                const double rr = r_row[p].real, ri = r_row[p].imag;
                                if (rr == 0.0 && ri == 0.0) continue;
                                const Complex *b_row = b_ptr + p * b_cols;
                                for (size_t j = 0; j < b_cols; ++j) {
                                    o_row[j].real += rr * b_row[j].real - ri * b_row[j].imag;
                                    o_row[j].imag += rr * b_row[j].imag + ri * b_row[j].real;
                                }
                            }
                        }
                    }
                    free(r_mat);
                }
            }
        }
        Py_END_ALLOW_THREADS
    } else {
        /* direction == -1: cur (c_l, 2, c_r) -> A^T is (2*c_r, c_l), nbr is (n_l, 2, c_l) */
        const size_t m = 2u * c_r;
        const size_t n = c_l;
        const size_t k = (m < n) ? m : n;
        if (n_r != c_l ||
            (size_t)out_cur.shape[0] != k || (size_t)out_cur.shape[2] != c_r ||
            (size_t)out_nbr.shape[0] != n_l || (size_t)out_nbr.shape[2] != k) {
            PyErr_SetString(PyExc_ValueError, "mps_move_center_step shape mismatch for direction=-1.");
            goto cleanup;
        }
        const Complex *a_ptr = (const Complex *)cur.buf; /* (n x m) */
        const Complex *b_ptr = (const Complex *)nbr.buf; /* (2*n_l x n) */
        Complex *oc_ptr = (Complex *)out_cur.buf;        /* (k x m) = Q^T */
        Complex *on_ptr = (Complex *)out_nbr.buf;        /* (2*n_l x k) = B @ R^T */
        const size_t b_rows = 2u * n_l;

        Py_BEGIN_ALLOW_THREADS
        if (!trusted) {
            finite = finite_buffer(&cur) && finite_buffer(&nbr);
        }
        if (finite && k > 0 && b_rows > 0) {
            if (m <= n) {
                /* Exact right-isometric shortcut: Q^T = I_m, R^T = A (n x m), on = B @ A */
                memset(oc_ptr, 0, m * m * sizeof(Complex));
                for (size_t i = 0; i < m; ++i) oc_ptr[i * m + i].real = 1.0;
                memset(on_ptr, 0, b_rows * m * sizeof(Complex));
                for (size_t i = 0; i < b_rows; ++i) {
                    const Complex *b_row = b_ptr + i * n;
                    Complex *o_row = on_ptr + i * m;
                    for (size_t p = 0; p < n; ++p) {
                        const double br = b_row[p].real, bi = b_row[p].imag;
                        if (br == 0.0 && bi == 0.0) continue;
                        const Complex *a_row = a_ptr + p * m;
                        for (size_t j = 0; j < m; ++j) {
                            o_row[j].real += br * a_row[j].real - bi * a_row[j].imag;
                            o_row[j].imag += br * a_row[j].imag + bi * a_row[j].real;
                        }
                    }
                }
            } else {
                Complex *at_mat = (Complex *)malloc(m * n * sizeof(Complex));
                Complex *q_mat = (Complex *)malloc(m * k * sizeof(Complex));
                Complex *r_mat = (Complex *)malloc(k * n * sizeof(Complex));
                if (at_mat == NULL || q_mat == NULL || r_mat == NULL) {
                    alloc_ok = 0;
                } else {
                    /* Transpose A (n x m) -> A^T (m x n) */
                    for (size_t i = 0; i < n; ++i) {
                        for (size_t j = 0; j < m; ++j) {
                            at_mat[j * n + i] = a_ptr[i * m + j];
                        }
                    }
                    alloc_ok = complex_householder_thin_qr(at_mat, m, n, q_mat, r_mat);
                    if (alloc_ok) {
                        /* oc_ptr = Q^T (k x m) */
                        for (size_t i = 0; i < m; ++i) {
                            for (size_t j = 0; j < k; ++j) {
                                oc_ptr[j * m + i] = q_mat[i * k + j];
                            }
                        }
                        /* on_ptr = B (b_rows x n) @ R^T (n x k), where R is upper-triangular */
                        memset(on_ptr, 0, b_rows * k * sizeof(Complex));
                        for (size_t i = 0; i < b_rows; ++i) {
                            const Complex *b_row = b_ptr + i * n;
                            Complex *o_row = on_ptr + i * k;
                            for (size_t j = 0; j < k; ++j) {
                                const Complex *r_row = r_mat + j * n;
                                double sr = 0.0, si = 0.0;
                                for (size_t p = j; p < n; ++p) {
                                    const double br = b_row[p].real, bi = b_row[p].imag;
                                    const double rr = r_row[p].real, ri = r_row[p].imag;
                                    sr += br * rr - bi * ri;
                                    si += br * ri + bi * rr;
                                }
                                o_row[j].real = sr;
                                o_row[j].imag = si;
                            }
                        }
                    }
                }
                free(at_mat);
                free(q_mat);
                free(r_mat);
            }
        }
        Py_END_ALLOW_THREADS
    }

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_move_center_step encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (out_nbr.obj) PyBuffer_Release(&out_nbr);
    if (out_cur.obj) PyBuffer_Release(&out_cur);
    if (nbr.obj) PyBuffer_Release(&nbr);
    if (cur.obj) PyBuffer_Release(&cur);
    return result;
}

/* Single-call C99 MPS left-environment Pauli transfer step:
 *   out[c, c'] = sum_{(s,t,coeff) in pauli} coeff * sum_{a,a'} conj(site[a,s,c]) * env[a,a'] * site[a',t,c']
 * pauli_code: 0=I, 1=X, 2=Y, 3=Z, 4='0' (|0><0|), 5='1' (|1><1|).
 */
static PyObject *mps_transfer_left(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *env_obj = NULL, *site_obj = NULL, *out_obj = NULL;
    PyObject *result = NULL;
    int pauli_code = 0;
    int trusted = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer env = {0}, site = {0}, out = {0};
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOiO|p", &env_obj, &site_obj, &pauli_code, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(env_obj, &env, rflags) ||
        PyObject_GetBuffer(site_obj, &site, rflags) ||
        PyObject_GetBuffer(out_obj, &out, wflags)) {
        goto cleanup;
    }
    if (!is_complex128(&env) || env.ndim != 2 || env.shape[0] != env.shape[1] ||
        !is_complex128(&site) || site.ndim != 3 || site.shape[1] != 2 ||
        site.shape[0] != env.shape[0] ||
        !is_complex128(&out) || out.ndim != 2 ||
        out.shape[0] != site.shape[2] || out.shape[1] != site.shape[2] ||
        pauli_code < 0 || pauli_code > 5 ||
        overlap(&out, &env) || overlap(&out, &site)) {
        PyErr_SetString(PyExc_ValueError,
                        "mps_transfer_left requires non-overlapping complex128 env(chi_L,chi_L), site(chi_L,2,chi_R), pauli_code in 0..5, out(chi_R,chi_R).");
        goto cleanup;
    }

    const size_t chi_l = (size_t)site.shape[0];
    const size_t chi_r = (size_t)site.shape[2];
    const Complex *e_ptr = (const Complex *)env.buf;
    const Complex *s_ptr = (const Complex *)site.buf;
    Complex *o_ptr = (Complex *)out.buf;

    /* Decode up to 2 (s, t, coeff_re, coeff_im) Pauli matrix elements */
    int n_terms = 0;
    int s_idx[2] = {0, 0}, t_idx[2] = {0, 0};
    double c_re[2] = {0.0, 0.0}, c_im[2] = {0.0, 0.0};
    switch (pauli_code) {
        case 0: /* I */
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = 1.0; break;
        case 1: /* X */
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 0; c_re[1] = 1.0; break;
        case 2: /* Y */
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_im[0] = -1.0; s_idx[1] = 1; t_idx[1] = 0; c_im[1] = 1.0; break;
        case 3: /* Z */
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = -1.0; break;
        case 4: /* |0><0| */
            n_terms = 1; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; break;
        case 5: /* |1><1| */
            n_terms = 1; s_idx[0] = 1; t_idx[0] = 1; c_re[0] = 1.0; break;
        default:
            break;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&env) && finite_buffer(&site);
    }
    if (finite && chi_l > 0 && chi_r > 0) {
        memset(o_ptr, 0, chi_r * chi_r * sizeof(Complex));
        Complex stack_tmp[2048];
        const size_t tmp_elems = chi_l * chi_r;
        Complex *tmp = (tmp_elems <= 2048u) ? stack_tmp : (Complex *)malloc(tmp_elems * sizeof(Complex));
        if (tmp == NULL) {
            alloc_ok = 0;
        } else {
            const size_t site_stride_a = 2u * chi_r;
            for (int term = 0; term < n_terms; ++term) {
                const size_t s_off = (size_t)s_idx[term] * chi_r;
                const size_t t_off = (size_t)t_idx[term] * chi_r;
                const double cr = c_re[term], ci = c_im[term];

                /* Step 1: tmp[a, c'] = sum_{a'} env[a, a'] * site[a', t, c'] */
                memset(tmp, 0, tmp_elems * sizeof(Complex));
                for (size_t a = 0; a < chi_l; ++a) {
                    const Complex *e_row = e_ptr + a * chi_l;
                    Complex *t_row = tmp + a * chi_r;
                    for (size_t ap = 0; ap < chi_l; ++ap) {
                        const double er = e_row[ap].real, ei = e_row[ap].imag;
                        if (er == 0.0 && ei == 0.0) continue;
                        const Complex *st_row = s_ptr + ap * site_stride_a + t_off;
                        for (size_t cp = 0; cp < chi_r; ++cp) {
                            const double sr = st_row[cp].real, si = st_row[cp].imag;
                            t_row[cp].real += er * sr - ei * si;
                            t_row[cp].imag += er * si + ei * sr;
                        }
                    }
                }

                /* Step 2: out[c, c'] += coeff * sum_a conj(site[a, s, c]) * tmp[a, c'] */
                for (size_t a = 0; a < chi_l; ++a) {
                    const Complex *ss_row = s_ptr + a * site_stride_a + s_off;
                    const Complex *t_row = tmp + a * chi_r;
                    for (size_t c = 0; c < chi_r; ++c) {
                        /* w = coeff * conj(site[a, s, c]) */
                        const double br = ss_row[c].real, bi = -ss_row[c].imag;
                        const double wr = cr * br - ci * bi;
                        const double wi = cr * bi + ci * br;
                        if (wr == 0.0 && wi == 0.0) continue;
                        Complex *o_row = o_ptr + c * chi_r;
                        for (size_t cp = 0; cp < chi_r; ++cp) {
                            const double tr = t_row[cp].real, ti = t_row[cp].imag;
                            o_row[cp].real += wr * tr - wi * ti;
                            o_row[cp].imag += wr * ti + wi * tr;
                        }
                    }
                }
            }
            if (tmp != stack_tmp) {
                free(tmp);
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_transfer_left encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (site.obj) PyBuffer_Release(&site);
    if (env.obj) PyBuffer_Release(&env);
    return result;
}

/* Single-call C99 MPS right-environment Pauli transfer step:
 *   out[a, a'] = sum_{(s,t,coeff) in pauli} coeff * sum_{c,c'} site[a,s,c] * env[c,c'] * conj(site[a',t,c'])
 * pauli_code: 0=I, 1=X, 2=Y, 3=Z, 4='0' (|0><0|), 5='1' (|1><1|).
 */
static PyObject *mps_transfer_right(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *env_obj = NULL, *site_obj = NULL, *out_obj = NULL;
    PyObject *result = NULL;
    int pauli_code = 0;
    int trusted = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer env = {0}, site = {0}, out = {0};
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOiO|p", &env_obj, &site_obj, &pauli_code, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(env_obj, &env, rflags) ||
        PyObject_GetBuffer(site_obj, &site, rflags) ||
        PyObject_GetBuffer(out_obj, &out, wflags)) {
        goto cleanup;
    }
    if (!is_complex128(&env) || env.ndim != 2 || env.shape[0] != env.shape[1] ||
        !is_complex128(&site) || site.ndim != 3 || site.shape[1] != 2 ||
        site.shape[2] != env.shape[0] ||
        !is_complex128(&out) || out.ndim != 2 ||
        out.shape[0] != site.shape[0] || out.shape[1] != site.shape[0] ||
        pauli_code < 0 || pauli_code > 5 ||
        overlap(&out, &env) || overlap(&out, &site)) {
        PyErr_SetString(PyExc_ValueError,
                        "mps_transfer_right requires non-overlapping complex128 env(chi_R,chi_R), site(chi_L,2,chi_R), pauli_code in 0..5, out(chi_L,chi_L).");
        goto cleanup;
    }

    const size_t chi_l = (size_t)site.shape[0];
    const size_t chi_r = (size_t)site.shape[2];
    const Complex *e_ptr = (const Complex *)env.buf;
    const Complex *s_ptr = (const Complex *)site.buf;
    Complex *o_ptr = (Complex *)out.buf;

    int n_terms = 0;
    int s_idx[2] = {0, 0}, t_idx[2] = {0, 0};
    double c_re[2] = {0.0, 0.0}, c_im[2] = {0.0, 0.0};
    switch (pauli_code) {
        case 0:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = 1.0; break;
        case 1:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 0; c_re[1] = 1.0; break;
        case 2:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_im[0] = -1.0; s_idx[1] = 1; t_idx[1] = 0; c_im[1] = 1.0; break;
        case 3:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = -1.0; break;
        case 4:
            n_terms = 1; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; break;
        case 5:
            n_terms = 1; s_idx[0] = 1; t_idx[0] = 1; c_re[0] = 1.0; break;
        default:
            break;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&env) && finite_buffer(&site);
    }
    if (finite && chi_l > 0 && chi_r > 0) {
        memset(o_ptr, 0, chi_l * chi_l * sizeof(Complex));
        Complex stack_tmp[2048];
        const size_t tmp_elems = chi_l * chi_r;
        Complex *tmp = (tmp_elems <= 2048u) ? stack_tmp : (Complex *)malloc(tmp_elems * sizeof(Complex));
        if (tmp == NULL) {
            alloc_ok = 0;
        } else {
            const size_t site_stride_a = 2u * chi_r;
            for (int term = 0; term < n_terms; ++term) {
                const size_t s_off = (size_t)s_idx[term] * chi_r;
                const size_t t_off = (size_t)t_idx[term] * chi_r;
                const double cr = c_re[term], ci = c_im[term];

                /* Step 1: tmp[a, c'] = sum_c site[a, s, c] * env[c, c'] */
                memset(tmp, 0, tmp_elems * sizeof(Complex));
                for (size_t a = 0; a < chi_l; ++a) {
                    const Complex *ss_row = s_ptr + a * site_stride_a + s_off;
                    Complex *t_row = tmp + a * chi_r;
                    for (size_t c = 0; c < chi_r; ++c) {
                        const double sr = ss_row[c].real, si = ss_row[c].imag;
                        if (sr == 0.0 && si == 0.0) continue;
                        const Complex *e_row = e_ptr + c * chi_r;
                        for (size_t cp = 0; cp < chi_r; ++cp) {
                            const double er = e_row[cp].real, ei = e_row[cp].imag;
                            t_row[cp].real += sr * er - si * ei;
                            t_row[cp].imag += sr * ei + si * er;
                        }
                    }
                }

                /* Step 2: out[a, a'] += coeff * sum_{c'} tmp[a, c'] * conj(site[a', t, c']) */
                for (size_t a = 0; a < chi_l; ++a) {
                    const Complex *t_row = tmp + a * chi_r;
                    Complex *o_row = o_ptr + a * chi_l;
                    for (size_t ap = 0; ap < chi_l; ++ap) {
                        const Complex *st_row = s_ptr + ap * site_stride_a + t_off;
                        double acc_r = 0.0, acc_i = 0.0;
                        for (size_t cp = 0; cp < chi_r; ++cp) {
                            const double tr = t_row[cp].real, ti = t_row[cp].imag;
                            const double br = st_row[cp].real, bi = -st_row[cp].imag;
                            acc_r += tr * br - ti * bi;
                            acc_i += tr * bi + ti * br;
                        }
                        o_row[ap].real += cr * acc_r - ci * acc_i;
                        o_row[ap].imag += cr * acc_i + ci * acc_r;
                    }
                }
            }
            if (tmp != stack_tmp) {
                free(tmp);
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_transfer_right encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (site.obj) PyBuffer_Release(&site);
    if (env.obj) PyBuffer_Release(&env);
    return result;
}


/* =========================================================================
 * Internal raw C99 MPS Pauli transfer helpers (GIL-free, caller-managed tmp)
 * ========================================================================= */
static void mps_transfer_left_raw(
    const Complex *e_ptr,
    const Complex *s_ptr,
    size_t chi_l,
    size_t chi_r,
    int pauli_code,
    Complex *o_ptr,
    Complex *tmp)
{
    int n_terms = 0;
    int s_idx[2] = {0, 0}, t_idx[2] = {0, 0};
    double c_re[2] = {0.0, 0.0}, c_im[2] = {0.0, 0.0};
    switch (pauli_code) {
        case 0:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = 1.0; break;
        case 1:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 0; c_re[1] = 1.0; break;
        case 2:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_im[0] = -1.0; s_idx[1] = 1; t_idx[1] = 0; c_im[1] = 1.0; break;
        case 3:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = -1.0; break;
        case 4:
            n_terms = 1; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; break;
        case 5:
            n_terms = 1; s_idx[0] = 1; t_idx[0] = 1; c_re[0] = 1.0; break;
        default:
            break;
    }
    memset(o_ptr, 0, chi_r * chi_r * sizeof(Complex));
    const size_t site_stride_a = 2u * chi_r;
    for (int term = 0; term < n_terms; ++term) {
        const size_t s_off = (size_t)s_idx[term] * chi_r;
        const size_t t_off = (size_t)t_idx[term] * chi_r;
        const double cr = c_re[term];
        const double ci = c_im[term];
        /* tmp[a, d] = sum_b E[a, b] * A[b, t, d] */
        for (size_t a = 0; a < chi_l; ++a) {
            const Complex *e_row = e_ptr + a * chi_l;
            Complex *t_row = tmp + a * chi_r;
            memset(t_row, 0, chi_r * sizeof(Complex));
            for (size_t b = 0; b < chi_l; ++b) {
                const double er = e_row[b].real;
                const double ei = e_row[b].imag;
                if (er == 0.0 && ei == 0.0) {
                    continue;
                }
                const Complex *a_row = s_ptr + b * site_stride_a + t_off;
                for (size_t d = 0; d < chi_r; ++d) {
                    t_row[d].real += er * a_row[d].real - ei * a_row[d].imag;
                    t_row[d].imag += er * a_row[d].imag + ei * a_row[d].real;
                }
            }
        }
        /* out[c, d] += coeff * sum_a conj(A[a, s, c]) * tmp[a, d] */
        for (size_t a = 0; a < chi_l; ++a) {
            const Complex *a_s = s_ptr + a * site_stride_a + s_off;
            const Complex *t_row = tmp + a * chi_r;
            for (size_t c = 0; c < chi_r; ++c) {
                const double ar = a_s[c].real;
                const double ai = -a_s[c].imag;
                const double wr = cr * ar - ci * ai;
                const double wi = cr * ai + ci * ar;
                if (wr == 0.0 && wi == 0.0) {
                    continue;
                }
                Complex *o_row = o_ptr + c * chi_r;
                for (size_t d = 0; d < chi_r; ++d) {
                    o_row[d].real += wr * t_row[d].real - wi * t_row[d].imag;
                    o_row[d].imag += wr * t_row[d].imag + wi * t_row[d].real;
                }
            }
        }
    }
}

static void mps_transfer_right_raw(
    const Complex *e_ptr,
    const Complex *s_ptr,
    size_t chi_l,
    size_t chi_r,
    int pauli_code,
    Complex *o_ptr,
    Complex *tmp)
{
    int n_terms = 0;
    int s_idx[2] = {0, 0}, t_idx[2] = {0, 0};
    double c_re[2] = {0.0, 0.0}, c_im[2] = {0.0, 0.0};
    switch (pauli_code) {
        case 0:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = 1.0; break;
        case 1:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 0; c_re[1] = 1.0; break;
        case 2:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 1; c_im[0] = -1.0; s_idx[1] = 1; t_idx[1] = 0; c_im[1] = 1.0; break;
        case 3:
            n_terms = 2; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; s_idx[1] = 1; t_idx[1] = 1; c_re[1] = -1.0; break;
        case 4:
            n_terms = 1; s_idx[0] = 0; t_idx[0] = 0; c_re[0] = 1.0; break;
        case 5:
            n_terms = 1; s_idx[0] = 1; t_idx[0] = 1; c_re[0] = 1.0; break;
        default:
            break;
    }
    memset(o_ptr, 0, chi_l * chi_l * sizeof(Complex));
    const size_t site_stride_a = 2u * chi_r;
    for (int term = 0; term < n_terms; ++term) {
        const size_t s_off = (size_t)s_idx[term] * chi_r;
        const size_t t_off = (size_t)t_idx[term] * chi_r;
        const double cr = c_re[term];
        const double ci = c_im[term];
        /* tmp[a, d] = sum_c A[a, s, c] * E[c, d] */
        for (size_t a = 0; a < chi_l; ++a) {
            const Complex *a_s = s_ptr + a * site_stride_a + s_off;
            Complex *t_row = tmp + a * chi_r;
            memset(t_row, 0, chi_r * sizeof(Complex));
            for (size_t c = 0; c < chi_r; ++c) {
                const double ar = a_s[c].real;
                const double ai = a_s[c].imag;
                if (ar == 0.0 && ai == 0.0) {
                    continue;
                }
                const Complex *e_row = e_ptr + c * chi_r;
                for (size_t d = 0; d < chi_r; ++d) {
                    t_row[d].real += ar * e_row[d].real - ai * e_row[d].imag;
                    t_row[d].imag += ar * e_row[d].imag + ai * e_row[d].real;
                }
            }
        }
        /* out[a, b] += coeff * sum_d tmp[a, d] * conj(A[b, t, d]) */
        for (size_t a = 0; a < chi_l; ++a) {
            const Complex *t_row = tmp + a * chi_r;
            Complex *o_row = o_ptr + a * chi_l;
            for (size_t b = 0; b < chi_l; ++b) {
                const Complex *a_t = s_ptr + b * site_stride_a + t_off;
                double sr = 0.0, si = 0.0;
                for (size_t d = 0; d < chi_r; ++d) {
                    const double br = a_t[d].real;
                    const double bi = -a_t[d].imag;
                    sr += t_row[d].real * br - t_row[d].imag * bi;
                    si += t_row[d].real * bi + t_row[d].imag * br;
                }
                o_row[b].real += cr * sr - ci * si;
                o_row[b].imag += cr * si + ci * sr;
            }
        }
    }
}

/*
 * mps_pauli_expectation_batch(sites, codes, starts, stops, out, trusted=False)
 *
 * Evaluates M Pauli expectation values on an N-site open-boundary MPS in one
 * GIL-free C99/OpenMP call: builds shared left/right identity environments once,
 * then OpenMP-parallelizes across all M Pauli words with thread-local scratch.
 */
static PyObject *mps_pauli_expectation_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *sites_seq = NULL, *codes_obj = NULL, *starts_obj = NULL, *stops_obj = NULL, *out_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer codes = {0}, starts = {0}, stops = {0}, out = {0};
    Py_buffer *site_bufs = NULL;
    size_t n_sites = 0;
    size_t n_acquired = 0;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "OOOOO|p", &sites_seq, &codes_obj, &starts_obj, &stops_obj, &out_obj, &trusted)) {
        return NULL;
    }
    Py_ssize_t seq_len = PySequence_Length(sites_seq);
    if (seq_len < 1) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_ValueError, "mps_pauli_expectation_batch requires at least 1 MPS site.");
        }
        return NULL;
    }
    n_sites = (size_t)seq_len;
    if (PyObject_GetBuffer(codes_obj, &codes, rflags) ||
        PyObject_GetBuffer(starts_obj, &starts, rflags) ||
        PyObject_GetBuffer(stops_obj, &stops, rflags) ||
        PyObject_GetBuffer(out_obj, &out, wflags)) {
        goto cleanup;
    }
    if (codes.ndim != 2 || !is_int32(&codes) ||
        (size_t)codes.shape[1] != n_sites ||
        starts.ndim != 1 || !is_int32(&starts) ||
        starts.shape[0] != codes.shape[0] ||
        stops.ndim != 1 || !is_int32(&stops) ||
        stops.shape[0] != codes.shape[0] ||
        !is_float64(&out) || out.ndim != 1 || out.shape[0] != codes.shape[0]) {
        PyErr_SetString(PyExc_ValueError,
                        "mps_pauli_expectation_batch requires int32 codes(M,N), starts(M), stops(M) and float64 out(M).");
        goto cleanup;
    }
    if (overlap(&out, &codes) || overlap(&out, &starts) || overlap(&out, &stops)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping output buffer in mps_pauli_expectation_batch.");
        goto cleanup;
    }

    site_bufs = (Py_buffer *)calloc(n_sites, sizeof(Py_buffer));
    if (site_bufs == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    size_t max_chi = 1u;
    for (size_t i = 0; i < n_sites; ++i) {
        PyObject *item = PySequence_GetItem(sites_seq, (Py_ssize_t)i);
        if (item == NULL) {
            goto cleanup;
        }
        int ok = PyObject_GetBuffer(item, &site_bufs[i], rflags);
        Py_DECREF(item);
        if (ok != 0) {
            goto cleanup;
        }
        n_acquired = i + 1u;
        if (!is_complex128(&site_bufs[i]) || site_bufs[i].ndim != 3 || site_bufs[i].shape[1] != 2 ||
            site_bufs[i].shape[0] < 1 || site_bufs[i].shape[2] < 1) {
            PyErr_SetString(PyExc_ValueError, "Each MPS site must be a contiguous complex128 (chi_L, 2, chi_R) array.");
            goto cleanup;
        }
        if (overlap(&out, &site_bufs[i])) {
            PyErr_SetString(PyExc_ValueError, "Output buffer overlaps an MPS site buffer in mps_pauli_expectation_batch.");
            goto cleanup;
        }
        if (i == 0 && site_bufs[i].shape[0] != 1) {
            PyErr_SetString(PyExc_ValueError, "First MPS site must have chi_L == 1.");
            goto cleanup;
        }
        if (i > 0 && site_bufs[i].shape[0] != site_bufs[i - 1].shape[2]) {
            PyErr_SetString(PyExc_ValueError, "Adjacent MPS bond dimensions must match.");
            goto cleanup;
        }
        if ((size_t)site_bufs[i].shape[0] > max_chi) {
            max_chi = (size_t)site_bufs[i].shape[0];
        }
        if ((size_t)site_bufs[i].shape[2] > max_chi) {
            max_chi = (size_t)site_bufs[i].shape[2];
        }
    }
    if (site_bufs[n_sites - 1u].shape[2] != 1) {
        PyErr_SetString(PyExc_ValueError, "Last MPS site must have chi_R == 1.");
        goto cleanup;
    }

    const size_t n_words = (size_t)codes.shape[0];
    const int32_t *c_ptr = (const int32_t *)codes.buf;
    const int32_t *st_ptr = (const int32_t *)starts.buf;
    const int32_t *sp_ptr = (const int32_t *)stops.buf;
    double *out_ptr = (double *)out.buf;

    /* Validate starts/stops and codes before releasing GIL */
    size_t min_stop = n_sites;
    size_t max_start = 0u;
    for (size_t m = 0; m < n_words; ++m) {
        const int32_t s0 = st_ptr[m];
        const int32_t s1 = sp_ptr[m];
        if (s0 < 0 || s1 <= s0 || (size_t)s1 > n_sites) {
            PyErr_SetString(PyExc_ValueError, "Invalid start/stop range in mps_pauli_expectation_batch.");
            goto cleanup;
        }
        if ((size_t)s1 < min_stop) {
            min_stop = (size_t)s1;
        }
        if ((size_t)s0 > max_start) {
            max_start = (size_t)s0;
        }
        for (size_t j = (size_t)s0; j < (size_t)s1; ++j) {
            const int32_t pc = c_ptr[m * n_sites + j];
            if (pc < 0 || pc > 5) {
                PyErr_SetString(PyExc_ValueError, "Pauli codes must be in 0..5.");
                goto cleanup;
            }
        }
    }

    if (n_words == 0u) {
        Py_INCREF(Py_None);
        result = Py_None;
        goto cleanup;
    }

    const size_t n_right_chk = n_sites - min_stop + 1u;
    const size_t n_left_chk = max_start + 1u;
    if (max_chi > SIZE_MAX / max_chi ||
        (max_chi * max_chi) > SIZE_MAX / sizeof(Complex) ||
        n_right_chk > SIZE_MAX / (max_chi * max_chi * sizeof(Complex)) ||
        n_left_chk > SIZE_MAX / (max_chi * max_chi * sizeof(Complex))) {
        PyErr_SetString(PyExc_OverflowError, "Environment workspace size overflow in mps_pauli_expectation_batch.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        for (size_t i = 0; i < n_sites; ++i) {
            if (!finite_buffer(&site_bufs[i])) {
                finite = 0;
                break;
            }
        }
    }
    if (finite) {
        const size_t env_cap = max_chi * max_chi;
        /* Shared right identity environments R[k] for k in [min_stop..n_sites] */
        const size_t n_right = n_sites - min_stop + 1u;
        const size_t n_left = max_start + 1u;
        Complex *right_envs = (Complex *)calloc(n_right * env_cap, sizeof(Complex));
        Complex *left_envs = (Complex *)calloc(n_left * env_cap, sizeof(Complex));
        Complex *sweep_tmp = (Complex *)malloc(env_cap * sizeof(Complex));
        if (right_envs == NULL || left_envs == NULL || sweep_tmp == NULL) {
            alloc_ok = 0;
        } else {
            /* R[n_sites] = [[1]] */
            right_envs[(n_sites - min_stop) * env_cap].real = 1.0;
            for (size_t i = n_sites; i > min_stop; --i) {
                const size_t site_idx = i - 1u;
                const size_t chi_l = (size_t)site_bufs[site_idx].shape[0];
                const size_t chi_r = (size_t)site_bufs[site_idx].shape[2];
                const Complex *e_in = right_envs + (i - min_stop) * env_cap;
                Complex *e_out = right_envs + (site_idx - min_stop) * env_cap;
                mps_transfer_right_raw(e_in, (const Complex *)site_bufs[site_idx].buf, chi_l, chi_r, 0, e_out, sweep_tmp);
            }
            /* L[0] = [[1]] */
            left_envs[0].real = 1.0;
            for (size_t i = 0; i < max_start; ++i) {
                const size_t chi_l = (size_t)site_bufs[i].shape[0];
                const size_t chi_r = (size_t)site_bufs[i].shape[2];
                const Complex *e_in = left_envs + i * env_cap;
                Complex *e_out = left_envs + (i + 1u) * env_cap;
                mps_transfer_left_raw(e_in, (const Complex *)site_bufs[i].buf, chi_l, chi_r, 0, e_out, sweep_tmp);
            }

            /* Parallelize across all M Pauli words */
            #ifdef _OPENMP
            #pragma omp parallel if(n_words >= 8u)
            #endif
            {
                Complex *buf_a = (Complex *)malloc(env_cap * sizeof(Complex));
                Complex *buf_b = (Complex *)malloc(env_cap * sizeof(Complex));
                Complex *t_tmp = (Complex *)malloc(env_cap * sizeof(Complex));
                if (buf_a == NULL || buf_b == NULL || t_tmp == NULL) {
                    #ifdef _OPENMP
                    #pragma omp atomic write
                    #endif
                    alloc_ok = 0;
                }
                #ifdef _OPENMP
                #pragma omp barrier
                #endif
                if (alloc_ok) {
                    #ifdef _OPENMP
                    #pragma omp for schedule(dynamic, 4)
                    #endif
                    for (ptrdiff_t mi = 0; mi < (ptrdiff_t)n_words; ++mi) {
                        const size_t m = (size_t)mi;
                        const size_t s0 = (size_t)st_ptr[m];
                        const size_t s1 = (size_t)sp_ptr[m];
                        const size_t chi0 = (size_t)site_bufs[s0].shape[0];
                        memcpy(buf_a, left_envs + s0 * env_cap, chi0 * chi0 * sizeof(Complex));
                        Complex *cur = buf_a;
                        Complex *nxt = buf_b;
                        for (size_t j = s0; j < s1; ++j) {
                            const size_t chi_l = (size_t)site_bufs[j].shape[0];
                            const size_t chi_r = (size_t)site_bufs[j].shape[2];
                            const int pc = (int)c_ptr[m * n_sites + j];
                            mps_transfer_left_raw(cur, (const Complex *)site_bufs[j].buf, chi_l, chi_r, pc, nxt, t_tmp);
                            Complex *sw = cur; cur = nxt; nxt = sw;
                        }
                        const size_t chi_end = (size_t)site_bufs[s1 - 1u].shape[2];
                        const Complex *r_env = right_envs + (s1 - min_stop) * env_cap;
                        double acc = 0.0;
                        for (size_t a = 0; a < chi_end; ++a) {
                            const Complex *c_row = cur + a * chi_end;
                            for (size_t b = 0; b < chi_end; ++b) {
                                const Complex r_ba = r_env[b * chi_end + a];
                                acc += c_row[b].real * r_ba.real - c_row[b].imag * r_ba.imag;
                            }
                        }
                        out_ptr[m] = acc;
                    }
                }
                free(buf_a);
                free(buf_b);
                free(t_tmp);
            }
        }
        free(right_envs);
        free(left_envs);
        free(sweep_tmp);
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_pauli_expectation_batch encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (site_bufs != NULL) {
        for (size_t i = 0; i < n_acquired; ++i) {
            PyBuffer_Release(&site_bufs[i]);
        }
        free(site_bufs);
    }
    if (codes.obj) PyBuffer_Release(&codes);
    if (starts.obj) PyBuffer_Release(&starts);
    if (stops.obj) PyBuffer_Release(&stops);
    if (out.obj) PyBuffer_Release(&out);
    return result;
}

/*
 * mps_overlap(sites_a, sites_b, trusted=False) -> complex
 *
 * Exact MPS-MPS inner product <phi | psi> = sum_s conj(A_s) B_s across N sites
 * in one GIL-free C99 sweep with ping-pong scratch buffers.
 */
static PyObject *mps_overlap(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *seq_a = NULL, *seq_b = NULL;
    PyObject *result = NULL;
    int trusted = 0, scaled = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer *buf_a = NULL;
    Py_buffer *buf_b = NULL;
    size_t n_sites = 0;
    size_t n_acq_a = 0, n_acq_b = 0;
    double out_re = 0.0, out_im = 0.0, log_scale = 0.0;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OO|pp", &seq_a, &seq_b, &trusted, &scaled)) {
        return NULL;
    }
    Py_ssize_t len_a = PySequence_Length(seq_a);
    Py_ssize_t len_b = PySequence_Length(seq_b);
    if (len_a < 1 || len_a != len_b) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_ValueError, "mps_overlap requires two non-empty MPS sequences of equal length.");
        }
        return NULL;
    }
    n_sites = (size_t)len_a;
    buf_a = (Py_buffer *)calloc(n_sites, sizeof(Py_buffer));
    buf_b = (Py_buffer *)calloc(n_sites, sizeof(Py_buffer));
    if (buf_a == NULL || buf_b == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    size_t max_env = 1u;
    size_t max_tmp = 1u;
    for (size_t i = 0; i < n_sites; ++i) {
        PyObject *ia = PySequence_GetItem(seq_a, (Py_ssize_t)i);
        if (ia == NULL) goto cleanup;
        int oka = PyObject_GetBuffer(ia, &buf_a[i], rflags);
        Py_DECREF(ia);
        if (oka != 0) goto cleanup;
        n_acq_a = i + 1u;

        PyObject *ib = PySequence_GetItem(seq_b, (Py_ssize_t)i);
        if (ib == NULL) goto cleanup;
        int okb = PyObject_GetBuffer(ib, &buf_b[i], rflags);
        Py_DECREF(ib);
        if (okb != 0) goto cleanup;
        n_acq_b = i + 1u;

        if (!is_complex128(&buf_a[i]) || buf_a[i].ndim != 3 || buf_a[i].shape[1] != 2 ||
            !is_complex128(&buf_b[i]) || buf_b[i].ndim != 3 || buf_b[i].shape[1] != 2 ||
            buf_a[i].shape[0] < 1 || buf_a[i].shape[2] < 1 ||
            buf_b[i].shape[0] < 1 || buf_b[i].shape[2] < 1) {
            PyErr_SetString(PyExc_ValueError, "Each MPS site must be a contiguous complex128 (chi_L, 2, chi_R) array.");
            goto cleanup;
        }
        if (i == 0 && (buf_a[i].shape[0] != 1 || buf_b[i].shape[0] != 1)) {
            PyErr_SetString(PyExc_ValueError, "First MPS sites must have chi_L == 1.");
            goto cleanup;
        }
        if (i > 0 && (buf_a[i].shape[0] != buf_a[i - 1].shape[2] || buf_b[i].shape[0] != buf_b[i - 1].shape[2])) {
            PyErr_SetString(PyExc_ValueError, "Adjacent MPS bond dimensions must match.");
            goto cleanup;
        }
        const size_t e_sz = (size_t)buf_a[i].shape[2] * (size_t)buf_b[i].shape[2];
        const size_t t_sz = (size_t)buf_a[i].shape[0] * (size_t)buf_b[i].shape[2];
        if (e_sz > max_env) max_env = e_sz;
        if (t_sz > max_tmp) max_tmp = t_sz;
    }
    if (buf_a[n_sites - 1u].shape[2] != 1 || buf_b[n_sites - 1u].shape[2] != 1) {
        PyErr_SetString(PyExc_ValueError, "Last MPS sites must have chi_R == 1.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        for (size_t i = 0; i < n_sites; ++i) {
            if (!finite_buffer(&buf_a[i]) || !finite_buffer(&buf_b[i])) {
                finite = 0;
                break;
            }
        }
    }
    if (finite) {
        Complex *cur = (Complex *)calloc(max_env, sizeof(Complex));
        Complex *nxt = (Complex *)calloc(max_env, sizeof(Complex));
        Complex *tmp = (Complex *)malloc(max_tmp * sizeof(Complex));
        if (cur == NULL || nxt == NULL || tmp == NULL) {
            alloc_ok = 0;
        } else {
            cur[0].real = 1.0;
            cur[0].imag = 0.0;
            for (size_t i = 0; i < n_sites; ++i) {
                const size_t al = (size_t)buf_a[i].shape[0];
                const size_t ar = (size_t)buf_a[i].shape[2];
                const size_t bl = (size_t)buf_b[i].shape[0];
                const size_t br = (size_t)buf_b[i].shape[2];
                const Complex *a_ptr = (const Complex *)buf_a[i].buf;
                const Complex *b_ptr = (const Complex *)buf_b[i].buf;
                const size_t a_stride = 2u * ar;
                const size_t b_stride = 2u * br;
                memset(nxt, 0, ar * br * sizeof(Complex));
                for (size_t s = 0; s < 2u; ++s) {
                    const size_t a_off = s * ar;
                    const size_t b_off = s * br;
                    /* tmp[aL, bR] = sum_bL cur[aL, bL] * B[bL, s, bR] */
                    for (size_t a_l = 0; a_l < al; ++a_l) {
                        const Complex *e_row = cur + a_l * bl;
                        Complex *t_row = tmp + a_l * br;
                        memset(t_row, 0, br * sizeof(Complex));
                        for (size_t b_l = 0; b_l < bl; ++b_l) {
                            const double er = e_row[b_l].real;
                            const double ei = e_row[b_l].imag;
                            if (er == 0.0 && ei == 0.0) continue;
                            const Complex *b_row = b_ptr + b_l * b_stride + b_off;
                            for (size_t b_r = 0; b_r < br; ++b_r) {
                                t_row[b_r].real += er * b_row[b_r].real - ei * b_row[b_r].imag;
                                t_row[b_r].imag += er * b_row[b_r].imag + ei * b_row[b_r].real;
                            }
                        }
                    }
                    /* nxt[aR, bR] += sum_aL conj(A[aL, s, aR]) * tmp[aL, bR] */
                    for (size_t a_l = 0; a_l < al; ++a_l) {
                        const Complex *a_row = a_ptr + a_l * a_stride + a_off;
                        const Complex *t_row = tmp + a_l * br;
                        for (size_t a_r = 0; a_r < ar; ++a_r) {
                            const double wr = a_row[a_r].real;
                            const double wi = -a_row[a_r].imag;
                            if (wr == 0.0 && wi == 0.0) continue;
                            Complex *n_row = nxt + a_r * br;
                            for (size_t b_r = 0; b_r < br; ++b_r) {
                                n_row[b_r].real += wr * t_row[b_r].real - wi * t_row[b_r].imag;
                                n_row[b_r].imag += wr * t_row[b_r].imag + wi * t_row[b_r].real;
                            }
                        }
                    }
                }
                if (scaled) {
                    double peak = 0.0;
                    for (size_t j = 0; j < ar * br; ++j) {
                        if (!isfinite(nxt[j].real) || !isfinite(nxt[j].imag)) {
                            finite = 0;
                            break;
                        }
                        double local = fmax(fabs(nxt[j].real), fabs(nxt[j].imag));
                        if (local > peak) peak = local;
                    }
                    if (!finite) break;
                    if (peak > 0.0 && (peak < 1e-100 || peak > 1e100)) {
                        for (size_t j = 0; j < ar * br; ++j) {
                            nxt[j].real /= peak;
                            nxt[j].imag /= peak;
                        }
                        log_scale += log(peak);
                    }
                }
                Complex *sw = cur; cur = nxt; nxt = sw;
            }
            out_re = cur[0].real;
            out_im = cur[0].imag;
        }
        free(cur);
        free(nxt);
        free(tmp);
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_overlap encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    result = PyComplex_FromDoubles(out_re, out_im);
    if (scaled && result != NULL) {
        result = Py_BuildValue("(Nd)", result, log_scale);
    }

cleanup:
    if (buf_a != NULL) {
        for (size_t i = 0; i < n_acq_a; ++i) PyBuffer_Release(&buf_a[i]);
        free(buf_a);
    }
    if (buf_b != NULL) {
        for (size_t i = 0; i < n_acq_b; ++i) PyBuffer_Release(&buf_b[i]);
        free(buf_b);
    }
    return result;
}


/*
 * mps_local_expectation(bra_sites, ket_sites, site_a, site_b, op_matrix, trusted=False) -> complex
 *
 * Exact <bra | O_{wires} | ket> for 1-site (site_b < 0, 2x2 op) or adjacent 2-site
 * (site_b == site_a + 1, 4x4 op) in a single GIL-free C99 sweep across arbitrary N sites.
 */
static PyObject *mps_local_expectation(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *seq_a = NULL, *seq_b = NULL, *op_obj = NULL;
    PyObject *result = NULL;
    Py_ssize_t site_a = 0, site_b = -1;
    int trusted = 0;
    int finite = 1;
    int alloc_ok = 1;
    Py_buffer *buf_a = NULL;
    Py_buffer *buf_b = NULL;
    Py_buffer op_buf = {0};
    size_t n_sites = 0;
    size_t n_acq_a = 0, n_acq_b = 0;
    double out_re = 0.0, out_im = 0.0;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOnnO|p", &seq_a, &seq_b, &site_a, &site_b, &op_obj, &trusted)) {
        return NULL;
    }
    Py_ssize_t len_a = PySequence_Length(seq_a);
    Py_ssize_t len_b = PySequence_Length(seq_b);
    if (len_a < 1 || len_a != len_b) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_ValueError, "mps_local_expectation requires two non-empty MPS sequences of equal length.");
        }
        return NULL;
    }
    n_sites = (size_t)len_a;
    const int is_two_site = (site_b >= 0);
    if (site_a < 0 || (size_t)site_a >= n_sites) {
        PyErr_SetString(PyExc_ValueError, "site_a out of range.");
        return NULL;
    }
    if (is_two_site && (site_b != site_a + 1 || (size_t)site_b >= n_sites)) {
        PyErr_SetString(PyExc_ValueError, "For 2-site operator, site_b must equal site_a + 1 < n_sites.");
        return NULL;
    }
    if (PyObject_GetBuffer(op_obj, &op_buf, rflags) != 0) {
        return NULL;
    }
    const Py_ssize_t expected_dim = is_two_site ? 4 : 2;
    if (!is_complex128(&op_buf) || op_buf.ndim != 2 ||
        op_buf.shape[0] != expected_dim || op_buf.shape[1] != expected_dim) {
        PyErr_SetString(PyExc_ValueError, "op_matrix must be contiguous complex128 (2,2) or (4,4).");
        goto cleanup;
    }

    buf_a = (Py_buffer *)calloc(n_sites, sizeof(Py_buffer));
    buf_b = (Py_buffer *)calloc(n_sites, sizeof(Py_buffer));
    if (buf_a == NULL || buf_b == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    size_t max_env = 1u;
    size_t max_tmp = 1u;
    for (size_t i = 0; i < n_sites; ++i) {
        PyObject *ia = PySequence_GetItem(seq_a, (Py_ssize_t)i);
        if (ia == NULL) goto cleanup;
        int oka = PyObject_GetBuffer(ia, &buf_a[i], rflags);
        Py_DECREF(ia);
        if (oka != 0) goto cleanup;
        n_acq_a = i + 1u;

        PyObject *ib = PySequence_GetItem(seq_b, (Py_ssize_t)i);
        if (ib == NULL) goto cleanup;
        int okb = PyObject_GetBuffer(ib, &buf_b[i], rflags);
        Py_DECREF(ib);
        if (okb != 0) goto cleanup;
        n_acq_b = i + 1u;

        if (!is_complex128(&buf_a[i]) || buf_a[i].ndim != 3 || buf_a[i].shape[1] != 2 ||
            !is_complex128(&buf_b[i]) || buf_b[i].ndim != 3 || buf_b[i].shape[1] != 2 ||
            buf_a[i].shape[0] < 1 || buf_a[i].shape[2] < 1 ||
            buf_b[i].shape[0] < 1 || buf_b[i].shape[2] < 1) {
            PyErr_SetString(PyExc_ValueError, "Each MPS site must be contiguous complex128 (chi_L, 2, chi_R).");
            goto cleanup;
        }
        if (i == 0 && (buf_a[i].shape[0] != 1 || buf_b[i].shape[0] != 1)) {
            PyErr_SetString(PyExc_ValueError, "First MPS sites must have chi_L == 1.");
            goto cleanup;
        }
        if (i > 0 && (buf_a[i].shape[0] != buf_a[i - 1].shape[2] || buf_b[i].shape[0] != buf_b[i - 1].shape[2])) {
            PyErr_SetString(PyExc_ValueError, "Adjacent MPS bond dimensions must match.");
            goto cleanup;
        }
        const size_t e_sz = (size_t)buf_a[i].shape[2] * (size_t)buf_b[i].shape[2];
        const size_t t_sz = (size_t)buf_a[i].shape[0] * (size_t)buf_b[i].shape[2];
        if (e_sz > max_env) max_env = e_sz;
        if (t_sz > max_tmp) max_tmp = t_sz;
    }
    if (buf_a[n_sites - 1u].shape[2] != 1 || buf_b[n_sites - 1u].shape[2] != 1) {
        PyErr_SetString(PyExc_ValueError, "Last MPS sites must have chi_R == 1.");
        goto cleanup;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        if (!finite_buffer(&op_buf)) finite = 0;
        for (size_t i = 0; i < n_sites && finite; ++i) {
            if (!finite_buffer(&buf_a[i]) || !finite_buffer(&buf_b[i])) {
                finite = 0;
                break;
            }
        }
    }
    if (finite) {
        const Complex *op = (const Complex *)op_buf.buf;
        Complex *cur = (Complex *)calloc(max_env, sizeof(Complex));
        Complex *nxt = (Complex *)calloc(max_env, sizeof(Complex));
        Complex *tmp = (Complex *)malloc(max_tmp * sizeof(Complex));
        if (cur == NULL || nxt == NULL || tmp == NULL) {
            alloc_ok = 0;
        } else {
            cur[0].real = 1.0;
            cur[0].imag = 0.0;
            const size_t qa = (size_t)site_a;

            /* 1. Sweep left of qa */
            for (size_t i = 0; i < qa; ++i) {
                const size_t al = (size_t)buf_a[i].shape[0], ar = (size_t)buf_a[i].shape[2];
                const size_t bl = (size_t)buf_b[i].shape[0], br = (size_t)buf_b[i].shape[2];
                const Complex *a_ptr = (const Complex *)buf_a[i].buf;
                const Complex *b_ptr = (const Complex *)buf_b[i].buf;
                const size_t a_st = 2u * ar, b_st = 2u * br;
                memset(nxt, 0, ar * br * sizeof(Complex));
                for (size_t s = 0; s < 2u; ++s) {
                    const size_t a_off = s * ar, b_off = s * br;
                    for (size_t a_l = 0; a_l < al; ++a_l) {
                        const Complex *e_row = cur + a_l * bl;
                        Complex *t_row = tmp + a_l * br;
                        memset(t_row, 0, br * sizeof(Complex));
                        for (size_t b_l = 0; b_l < bl; ++b_l) {
                            const double er = e_row[b_l].real, ei = e_row[b_l].imag;
                            if (er == 0.0 && ei == 0.0) continue;
                            const Complex *b_row = b_ptr + b_l * b_st + b_off;
                            for (size_t b_r = 0; b_r < br; ++b_r) {
                                t_row[b_r].real += er * b_row[b_r].real - ei * b_row[b_r].imag;
                                t_row[b_r].imag += er * b_row[b_r].imag + ei * b_row[b_r].real;
                            }
                        }
                    }
                    for (size_t a_l = 0; a_l < al; ++a_l) {
                        const Complex *a_row = a_ptr + a_l * a_st + a_off;
                        const Complex *t_row = tmp + a_l * br;
                        for (size_t a_r = 0; a_r < ar; ++a_r) {
                            const double wr = a_row[a_r].real, wi = -a_row[a_r].imag;
                            if (wr == 0.0 && wi == 0.0) continue;
                            Complex *n_row = nxt + a_r * br;
                            for (size_t b_r = 0; b_r < br; ++b_r) {
                                n_row[b_r].real += wr * t_row[b_r].real - wi * t_row[b_r].imag;
                                n_row[b_r].imag += wr * t_row[b_r].imag + wi * t_row[b_r].real;
                            }
                        }
                    }
                }
                Complex *sw = cur; cur = nxt; nxt = sw;
            }

            /* 2. Apply local 1-site or 2-site operator */
            size_t next_i = qa + 1u;
            if (!is_two_site) {
                const size_t al = (size_t)buf_a[qa].shape[0], ar = (size_t)buf_a[qa].shape[2];
                const size_t bl = (size_t)buf_b[qa].shape[0], br = (size_t)buf_b[qa].shape[2];
                const Complex *a_ptr = (const Complex *)buf_a[qa].buf;
                const Complex *b_ptr = (const Complex *)buf_b[qa].buf;
                const size_t a_st = 2u * ar, b_st = 2u * br;
                memset(nxt, 0, ar * br * sizeof(Complex));
                for (size_t s = 0; s < 2u; ++s) {
                    for (size_t t = 0; t < 2u; ++t) {
                        const double cr = op[s * 2u + t].real;
                        const double ci = op[s * 2u + t].imag;
                        if (cr == 0.0 && ci == 0.0) continue;
                        const size_t a_off = s * ar, b_off = t * br;
                        for (size_t a_l = 0; a_l < al; ++a_l) {
                            const Complex *e_row = cur + a_l * bl;
                            Complex *t_row = tmp + a_l * br;
                            memset(t_row, 0, br * sizeof(Complex));
                            for (size_t b_l = 0; b_l < bl; ++b_l) {
                                const double er = e_row[b_l].real, ei = e_row[b_l].imag;
                                if (er == 0.0 && ei == 0.0) continue;
                                const Complex *b_row = b_ptr + b_l * b_st + b_off;
                                for (size_t b_r = 0; b_r < br; ++b_r) {
                                    t_row[b_r].real += er * b_row[b_r].real - ei * b_row[b_r].imag;
                                    t_row[b_r].imag += er * b_row[b_r].imag + ei * b_row[b_r].real;
                                }
                            }
                        }
                        for (size_t a_l = 0; a_l < al; ++a_l) {
                            const Complex *a_row = a_ptr + a_l * a_st + a_off;
                            const Complex *t_row = tmp + a_l * br;
                            for (size_t a_r = 0; a_r < ar; ++a_r) {
                                const double ar_v = a_row[a_r].real, ai_v = -a_row[a_r].imag;
                                const double wr = cr * ar_v - ci * ai_v;
                                const double wi = cr * ai_v + ci * ar_v;
                                if (wr == 0.0 && wi == 0.0) continue;
                                Complex *n_row = nxt + a_r * br;
                                for (size_t b_r = 0; b_r < br; ++b_r) {
                                    n_row[b_r].real += wr * t_row[b_r].real - wi * t_row[b_r].imag;
                                    n_row[b_r].imag += wr * t_row[b_r].imag + wi * t_row[b_r].real;
                                }
                            }
                        }
                    }
                }
                Complex *sw = cur; cur = nxt; nxt = sw;
            } else {
                const size_t qb = qa + 1u;
                next_i = qb + 1u;
                const size_t al = (size_t)buf_a[qa].shape[0], am = (size_t)buf_a[qa].shape[2], ar = (size_t)buf_a[qb].shape[2];
                const size_t bl = (size_t)buf_b[qa].shape[0], bm = (size_t)buf_b[qa].shape[2], br = (size_t)buf_b[qb].shape[2];
                const Complex *a0 = (const Complex *)buf_a[qa].buf;
                const Complex *a1 = (const Complex *)buf_a[qb].buf;
                const Complex *b0 = (const Complex *)buf_b[qa].buf;
                const Complex *b1 = (const Complex *)buf_b[qb].buf;
                /* Precompute two-site ket_blk[4, bl, br] and bra_blk[4, al, ar] */
                Complex *ket_blk = (Complex *)calloc(4u * bl * br, sizeof(Complex));
                Complex *bra_blk = (Complex *)calloc(4u * al * ar, sizeof(Complex));
                Complex *tmp2 = (Complex *)malloc(al * br * sizeof(Complex));
                if (ket_blk == NULL || bra_blk == NULL || tmp2 == NULL) {
                    alloc_ok = 0;
                } else {
                    for (size_t s0 = 0; s0 < 2u; ++s0) {
                        for (size_t s1 = 0; s1 < 2u; ++s1) {
                            const size_t st = s0 * 2u + s1;
                            Complex *kb = ket_blk + st * bl * br;
                            for (size_t i0 = 0; i0 < bl; ++i0) {
                                const Complex *b0_row = b0 + (i0 * 2u + s0) * bm;
                                Complex *k_row = kb + i0 * br;
                                for (size_t m = 0; m < bm; ++m) {
                                    const double vr = b0_row[m].real, vi = b0_row[m].imag;
                                    if (vr == 0.0 && vi == 0.0) continue;
                                    const Complex *b1_row = b1 + (m * 2u + s1) * br;
                                    for (size_t j = 0; j < br; ++j) {
                                        k_row[j].real += vr * b1_row[j].real - vi * b1_row[j].imag;
                                        k_row[j].imag += vr * b1_row[j].imag + vi * b1_row[j].real;
                                    }
                                }
                            }
                            Complex *bb = bra_blk + st * al * ar;
                            for (size_t i0 = 0; i0 < al; ++i0) {
                                const Complex *a0_row = a0 + (i0 * 2u + s0) * am;
                                Complex *br_row = bb + i0 * ar;
                                for (size_t m = 0; m < am; ++m) {
                                    const double vr = a0_row[m].real, vi = a0_row[m].imag;
                                    if (vr == 0.0 && vi == 0.0) continue;
                                    const Complex *a1_row = a1 + (m * 2u + s1) * ar;
                                    for (size_t j = 0; j < ar; ++j) {
                                        br_row[j].real += vr * a1_row[j].real - vi * a1_row[j].imag;
                                        br_row[j].imag += vr * a1_row[j].imag + vi * a1_row[j].real;
                                    }
                                }
                            }
                        }
                    }
                    memset(nxt, 0, ar * br * sizeof(Complex));
                    for (size_t uv = 0; uv < 4u; ++uv) {
                        for (size_t st = 0; st < 4u; ++st) {
                            const double cr = op[uv * 4u + st].real;
                            const double ci = op[uv * 4u + st].imag;
                            if (cr == 0.0 && ci == 0.0) continue;
                            const Complex *kb = ket_blk + st * bl * br;
                            const Complex *bb = bra_blk + uv * al * ar;
                            for (size_t a_l = 0; a_l < al; ++a_l) {
                                const Complex *e_row = cur + a_l * bl;
                                Complex *t_row = tmp2 + a_l * br;
                                memset(t_row, 0, br * sizeof(Complex));
                                for (size_t b_l = 0; b_l < bl; ++b_l) {
                                    const double er = e_row[b_l].real, ei = e_row[b_l].imag;
                                    if (er == 0.0 && ei == 0.0) continue;
                                    const Complex *k_row = kb + b_l * br;
                                    for (size_t b_r = 0; b_r < br; ++b_r) {
                                        t_row[b_r].real += er * k_row[b_r].real - ei * k_row[b_r].imag;
                                        t_row[b_r].imag += er * k_row[b_r].imag + ei * k_row[b_r].real;
                                    }
                                }
                            }
                            for (size_t a_l = 0; a_l < al; ++a_l) {
                                const Complex *b_row = bb + a_l * ar;
                                const Complex *t_row = tmp2 + a_l * br;
                                for (size_t a_r = 0; a_r < ar; ++a_r) {
                                    const double br_v = b_row[a_r].real, bi_v = -b_row[a_r].imag;
                                    const double wr = cr * br_v - ci * bi_v;
                                    const double wi = cr * bi_v + ci * br_v;
                                    if (wr == 0.0 && wi == 0.0) continue;
                                    Complex *n_row = nxt + a_r * br;
                                    for (size_t b_r = 0; b_r < br; ++b_r) {
                                        n_row[b_r].real += wr * t_row[b_r].real - wi * t_row[b_r].imag;
                                        n_row[b_r].imag += wr * t_row[b_r].imag + wi * t_row[b_r].real;
                                    }
                                }
                            }
                        }
                    }
                    Complex *sw = cur; cur = nxt; nxt = sw;
                }
                free(ket_blk);
                free(bra_blk);
                free(tmp2);
            }

            /* 3. Sweep remaining sites right of operator */
            if (alloc_ok) {
                for (size_t i = next_i; i < n_sites; ++i) {
                    const size_t al = (size_t)buf_a[i].shape[0], ar = (size_t)buf_a[i].shape[2];
                    const size_t bl = (size_t)buf_b[i].shape[0], br = (size_t)buf_b[i].shape[2];
                    const Complex *a_ptr = (const Complex *)buf_a[i].buf;
                    const Complex *b_ptr = (const Complex *)buf_b[i].buf;
                    const size_t a_st = 2u * ar, b_st = 2u * br;
                    memset(nxt, 0, ar * br * sizeof(Complex));
                    for (size_t s = 0; s < 2u; ++s) {
                        const size_t a_off = s * ar, b_off = s * br;
                        for (size_t a_l = 0; a_l < al; ++a_l) {
                            const Complex *e_row = cur + a_l * bl;
                            Complex *t_row = tmp + a_l * br;
                            memset(t_row, 0, br * sizeof(Complex));
                            for (size_t b_l = 0; b_l < bl; ++b_l) {
                                const double er = e_row[b_l].real, ei = e_row[b_l].imag;
                                if (er == 0.0 && ei == 0.0) continue;
                                const Complex *b_row = b_ptr + b_l * b_st + b_off;
                                for (size_t b_r = 0; b_r < br; ++b_r) {
                                    t_row[b_r].real += er * b_row[b_r].real - ei * b_row[b_r].imag;
                                    t_row[b_r].imag += er * b_row[b_r].imag + ei * b_row[b_r].real;
                                }
                            }
                        }
                        for (size_t a_l = 0; a_l < al; ++a_l) {
                            const Complex *a_row = a_ptr + a_l * a_st + a_off;
                            const Complex *t_row = tmp + a_l * br;
                            for (size_t a_r = 0; a_r < ar; ++a_r) {
                                const double wr = a_row[a_r].real, wi = -a_row[a_r].imag;
                                if (wr == 0.0 && wi == 0.0) continue;
                                Complex *n_row = nxt + a_r * br;
                                for (size_t b_r = 0; b_r < br; ++b_r) {
                                    n_row[b_r].real += wr * t_row[b_r].real - wi * t_row[b_r].imag;
                                    n_row[b_r].imag += wr * t_row[b_r].imag + wi * t_row[b_r].real;
                                }
                            }
                        }
                    }
                    Complex *sw = cur; cur = nxt; nxt = sw;
                }
                out_re = cur[0].real;
                out_im = cur[0].imag;
            }
        }
        free(cur);
        free(nxt);
        free(tmp);
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "mps_local_expectation encountered non-finite values.");
        goto cleanup;
    }
    if (!alloc_ok) {
        PyErr_NoMemory();
        goto cleanup;
    }
    result = PyComplex_FromDoubles(out_re, out_im);

cleanup:
    if (op_buf.obj) PyBuffer_Release(&op_buf);
    if (buf_a != NULL) {
        for (size_t i = 0; i < n_acq_a; ++i) PyBuffer_Release(&buf_a[i]);
        free(buf_a);
    }
    if (buf_b != NULL) {
        for (size_t i = 0; i < n_acq_b; ++i) PyBuffer_Release(&buf_b[i]);
        free(buf_b);
    }
    return result;
}


/*
 * clifford_propagate_tape(x_words, z_words, sign_words, gate_codes, q0, q1, inverse=False)
 *
 * GIL-free 64-bit word-packed symplectic Clifford propagation across arbitrary N qubits
 * and M = 64 * n_chunks parallel Pauli words.
 * Gate codes:
 *   0=id, 1=x, 2=y, 3=z, 4=h, 5=s, 6=sdg, 7=sx, 8=sxdg,
 *   9=cx, 10=cy, 11=cz, 12=swap, 13=iswap
 */
static PyObject *clifford_propagate_tape(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *x_obj = NULL, *z_obj = NULL, *s_obj = NULL;
    PyObject *g_obj = NULL, *q0_obj = NULL, *q1_obj = NULL;
    int inverse = 0;
    Py_buffer x_buf = {0}, z_buf = {0}, s_buf = {0};
    Py_buffer g_buf = {0}, q0_buf = {0}, q1_buf = {0};
    PyObject *result = NULL;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOOOOO|p", &x_obj, &z_obj, &s_obj, &g_obj, &q0_obj, &q1_obj, &inverse)) {
        return NULL;
    }
    if (PyObject_GetBuffer(x_obj, &x_buf, wflags) ||
        PyObject_GetBuffer(z_obj, &z_buf, wflags) ||
        PyObject_GetBuffer(s_obj, &s_buf, wflags) ||
        PyObject_GetBuffer(g_obj, &g_buf, rflags) ||
        PyObject_GetBuffer(q0_obj, &q0_buf, rflags) ||
        PyObject_GetBuffer(q1_obj, &q1_buf, rflags)) {
        goto cleanup;
    }
    if (x_buf.ndim != 2 || z_buf.ndim != 2 || s_buf.ndim != 1 ||
        !is_u64(&x_buf) ||
        !is_u64(&z_buf) ||
        !is_u64(&s_buf) ||
        x_buf.shape[0] != z_buf.shape[0] || x_buf.shape[1] != z_buf.shape[1] ||
        s_buf.shape[0] != x_buf.shape[1] ||
        g_buf.ndim != 1 || q0_buf.ndim != 1 || q1_buf.ndim != 1 ||
        !is_int32(&g_buf) ||
        !is_int32(&q0_buf) ||
        !is_int32(&q1_buf) ||
        g_buf.shape[0] != q0_buf.shape[0] || g_buf.shape[0] != q1_buf.shape[0]) {
        PyErr_SetString(PyExc_ValueError,
                        "clifford_propagate_tape requires uint64 x(N,C), z(N,C), sign(C) and int32 gates(G), q0(G), q1(G).");
        goto cleanup;
    }
    if (overlap(&x_buf, &z_buf) || overlap(&x_buf, &s_buf) || overlap(&z_buf, &s_buf) ||
        overlap(&x_buf, &g_buf) || overlap(&x_buf, &q0_buf) || overlap(&x_buf, &q1_buf) ||
        overlap(&z_buf, &g_buf) || overlap(&z_buf, &q0_buf) || overlap(&z_buf, &q1_buf) ||
        overlap(&s_buf, &g_buf) || overlap(&s_buf, &q0_buf) || overlap(&s_buf, &q1_buf)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping buffers in clifford_propagate_tape.");
        goto cleanup;
    }

    const size_t n_q = (size_t)x_buf.shape[0];
    const size_t n_c = (size_t)x_buf.shape[1];
    const size_t n_g = (size_t)g_buf.shape[0];
    uint64_t *x_ptr = (uint64_t *)x_buf.buf;
    uint64_t *z_ptr = (uint64_t *)z_buf.buf;
    uint64_t *s_ptr = (uint64_t *)s_buf.buf;
    const int32_t *g_ptr = (const int32_t *)g_buf.buf;
    const int32_t *q0_ptr = (const int32_t *)q0_buf.buf;
    const int32_t *q1_ptr = (const int32_t *)q1_buf.buf;

    /* Validate qubit indices before releasing GIL */
    for (size_t g = 0; g < n_g; ++g) {
        const int32_t code = g_ptr[g];
        const int32_t a = q0_ptr[g];
        const int32_t b = q1_ptr[g];
        if (code < 0 || code > 13) {
            PyErr_SetString(PyExc_ValueError, "Invalid Clifford gate code.");
            goto cleanup;
        }
        if (code != 0) {
            if (a < 0 || (size_t)a >= n_q) {
                PyErr_SetString(PyExc_ValueError, "Clifford gate q0 out of range.");
                goto cleanup;
            }
            if (code >= 9 && (b < 0 || (size_t)b >= n_q || b == a)) {
                PyErr_SetString(PyExc_ValueError, "Two-qubit Clifford gate q1 out of range or equal to q0.");
                goto cleanup;
            }
        }
    }

    Py_BEGIN_ALLOW_THREADS
    for (size_t step = 0; step < n_g; ++step) {
        const size_t idx = inverse ? (n_g - 1u - step) : step;
        const int32_t code = g_ptr[idx];
        if (code == 0) continue;
        const size_t a = (size_t)q0_ptr[idx];
        uint64_t *xa = x_ptr + a * n_c;
        uint64_t *za = z_ptr + a * n_c;

        if (code == 1) { /* X */
            for (size_t c = 0; c < n_c; ++c) s_ptr[c] ^= za[c];
        } else if (code == 2) { /* Y */
            for (size_t c = 0; c < n_c; ++c) s_ptr[c] ^= xa[c] ^ za[c];
        } else if (code == 3) { /* Z */
            for (size_t c = 0; c < n_c; ++c) s_ptr[c] ^= xa[c];
        } else if (code == 4) { /* H */
            for (size_t c = 0; c < n_c; ++c) {
                const uint64_t xv = xa[c], zv = za[c];
                s_ptr[c] ^= xv & zv;
                xa[c] = zv;
                za[c] = xv;
            }
        } else if (code == 5 || code == 6) { /* S / SDG */
            const int flip_z = ((code == 6) ^ (inverse != 0));
            for (size_t c = 0; c < n_c; ++c) {
                const uint64_t xv = xa[c], zv = za[c];
                s_ptr[c] ^= xv & (flip_z ? ~zv : zv);
                za[c] = zv ^ xv;
            }
        } else if (code == 7 || code == 8) { /* SX / SXDG */
            const int use_x = ((code == 8) ^ (inverse != 0));
            for (size_t c = 0; c < n_c; ++c) {
                const uint64_t xv = xa[c], zv = za[c];
                s_ptr[c] ^= zv & (use_x ? xv : ~xv);
                xa[c] = xv ^ zv;
            }
        } else {
            const size_t b = (size_t)q1_ptr[idx];
            uint64_t *xb = x_ptr + b * n_c;
            uint64_t *zb = z_ptr + b * n_c;
            if (code == 9) { /* CX */
                for (size_t c = 0; c < n_c; ++c) {
                    const uint64_t xv = xa[c], zv = za[c], uv = xb[c], vv = zb[c];
                    s_ptr[c] ^= xv & vv & ~(uv ^ zv);
                    za[c] = zv ^ vv;
                    xb[c] = uv ^ xv;
                }
            } else if (code == 12) { /* SWAP */
                for (size_t c = 0; c < n_c; ++c) {
                    const uint64_t tx = xa[c], tz = za[c];
                    xa[c] = xb[c]; za[c] = zb[c];
                    xb[c] = tx; zb[c] = tz;
                }
            } else if (code == 11) { /* CZ = H(b) CX(a,b) H(b) */
                for (size_t c = 0; c < n_c; ++c) {
                    uint64_t xv = xa[c], zv = za[c], uv = xb[c], vv = zb[c];
                    uint64_t sg = s_ptr[c];
                    /* H(b) */
                    sg ^= uv & vv;
                    uint64_t t = uv; uv = vv; vv = t;
                    /* CX(a,b) */
                    sg ^= xv & vv & ~(uv ^ zv);
                    zv ^= vv;
                    uv ^= xv;
                    /* H(b) */
                    sg ^= uv & vv;
                    t = uv; uv = vv; vv = t;
                    s_ptr[c] = sg;
                    xa[c] = xv; za[c] = zv; xb[c] = uv; zb[c] = vv;
                }
            } else if (code == 10) { /* CY = SDG(b) CX(a,b) S(b) */
                for (size_t c = 0; c < n_c; ++c) {
                    uint64_t xv = xa[c], zv = za[c], uv = xb[c], vv = zb[c];
                    uint64_t sg = s_ptr[c];
                    /* SDG(b) */
                    sg ^= uv & ~vv;
                    vv ^= uv;
                    /* CX(a,b) */
                    sg ^= xv & vv & ~(uv ^ zv);
                    zv ^= vv;
                    uv ^= xv;
                    /* S(b) */
                    sg ^= uv & vv;
                    vv ^= uv;
                    s_ptr[c] = sg;
                    xa[c] = xv; za[c] = zv; xb[c] = uv; zb[c] = vv;
                }
            } else if (code == 13) { /* iSWAP = SWAP(a,b) S(a) S(b) CZ(a,b) */
                const int flip_z = (inverse != 0);
                for (size_t c = 0; c < n_c; ++c) {
                    uint64_t xv = xb[c], zv = zb[c], uv = xa[c], vv = za[c]; /* after SWAP */
                    uint64_t sg = s_ptr[c];
                    /* S(a) */
                    sg ^= xv & (flip_z ? ~zv : zv);
                    zv ^= xv;
                    /* S(b) */
                    sg ^= uv & (flip_z ? ~vv : vv);
                    vv ^= uv;
                    /* CZ(a,b) */
                    sg ^= uv & vv;
                    uint64_t t = uv; uv = vv; vv = t;
                    sg ^= xv & vv & ~(uv ^ zv);
                    zv ^= vv;
                    uv ^= xv;
                    sg ^= uv & vv;
                    t = uv; uv = vv; vv = t;
                    s_ptr[c] = sg;
                    xa[c] = xv; za[c] = zv; xb[c] = uv; zb[c] = vv;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (x_buf.obj) PyBuffer_Release(&x_buf);
    if (z_buf.obj) PyBuffer_Release(&z_buf);
    if (s_buf.obj) PyBuffer_Release(&s_buf);
    if (g_buf.obj) PyBuffer_Release(&g_buf);
    if (q0_buf.obj) PyBuffer_Release(&q0_buf);
    if (q1_buf.obj) PyBuffer_Release(&q1_buf);
    return result;
}

static PyObject *kernel_capabilities(PyObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    PyObject *info = PyDict_New();
    if (!info) {
        return NULL;
    }
    const char *simd = "scalar";
    int has_avx512 = 0;
    int has_avx2 = 0;
    int has_fma = 0;
    int has_neon = 0;
    int has_openmp = 0;
    int portable_dispatch = OPENQML_PORTABLE_DISPATCH;
    long max_threads = 1;
#if OPENQML_CAN_AVX2_RUNTIME
    if (_openqml_has_avx2_fma()) {
        simd = "avx2";
        has_avx2 = 1;
        has_fma = 1;
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    simd = "neon";
    has_neon = 1;
#endif
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512()) {
        simd = "avx512";
        has_avx512 = 1;
        has_fma = 1;
    }
#endif
#if defined(__FMA__)
    if (has_avx2 || has_avx512) {
        has_fma = 1;
    }
#endif
#ifdef _OPENMP
    has_openmp = 1;
    max_threads = (long)omp_get_max_threads();
#endif
    PyObject *v_simd = PyUnicode_FromString(simd);
    PyObject *v_avx512 = PyBool_FromLong(has_avx512);
    PyObject *v_avx2 = PyBool_FromLong(has_avx2);
    PyObject *v_fma = PyBool_FromLong(has_fma);
    PyObject *v_neon = PyBool_FromLong(has_neon);
    PyObject *v_omp = PyBool_FromLong(has_openmp);
    PyObject *v_thr = PyLong_FromLong(max_threads);
    PyObject *v_port = PyBool_FromLong(portable_dispatch);
    if (!v_simd || !v_avx512 || !v_avx2 || !v_fma || !v_neon || !v_omp || !v_thr || !v_port) {
        Py_XDECREF(v_simd);
        Py_XDECREF(v_avx512);
        Py_XDECREF(v_avx2);
        Py_XDECREF(v_fma);
        Py_XDECREF(v_neon);
        Py_XDECREF(v_omp);
        Py_XDECREF(v_thr);
        Py_XDECREF(v_port);
        Py_DECREF(info);
        return NULL;
    }
    PyDict_SetItemString(info, "simd", v_simd);
    PyDict_SetItemString(info, "active_isa", v_simd);
    PyDict_SetItemString(info, "avx512", v_avx512);
    PyDict_SetItemString(info, "avx2", v_avx2);
    PyDict_SetItemString(info, "fma", v_fma);
    PyDict_SetItemString(info, "neon", v_neon);
    PyDict_SetItemString(info, "openmp", v_omp);
    PyDict_SetItemString(info, "max_threads", v_thr);
    PyDict_SetItemString(info, "portable_dispatch", v_port);
    Py_DECREF(v_simd);
    Py_DECREF(v_avx512);
    Py_DECREF(v_avx2);
    Py_DECREF(v_fma);
    Py_DECREF(v_neon);
    Py_DECREF(v_omp);
    Py_DECREF(v_thr);
    Py_DECREF(v_port);
    return info;
}

static PyObject *simd_capabilities(PyObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    PyObject *info = PyDict_New();
    if (!info) {
        return NULL;
    }
    const char *active_isa = "scalar";
    int has_avx512 = 0;
    int has_avx2 = 0;
    int has_openmp = 0;
#if OPENQML_CAN_AVX2_RUNTIME
    if (_openqml_has_avx2_fma()) {
        active_isa = "avx2";
        has_avx2 = 1;
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    active_isa = "neon";
#endif
#if OPENQML_CAN_AVX512_RUNTIME
    if (_openqml_has_avx512()) {
        active_isa = "avx512";
        has_avx512 = 1;
    }
#endif
#ifdef _OPENMP
    has_openmp = 1;
#endif
    PyObject *v_avx512 = PyBool_FromLong(has_avx512);
    PyObject *v_avx2 = PyBool_FromLong(has_avx2);
    PyObject *v_omp = PyBool_FromLong(has_openmp);
    PyObject *v_isa = PyUnicode_FromString(active_isa);
    if (!v_avx512 || !v_avx2 || !v_omp || !v_isa) {
        Py_XDECREF(v_avx512);
        Py_XDECREF(v_avx2);
        Py_XDECREF(v_omp);
        Py_XDECREF(v_isa);
        Py_DECREF(info);
        return NULL;
    }
    PyDict_SetItemString(info, "avx512", v_avx512);
    PyDict_SetItemString(info, "avx2", v_avx2);
    PyDict_SetItemString(info, "openmp", v_omp);
    PyDict_SetItemString(info, "active_isa", v_isa);
    Py_DECREF(v_avx512);
    Py_DECREF(v_avx2);
    Py_DECREF(v_omp);
    Py_DECREF(v_isa);
    return info;
}


static inline size_t insert_zero_bit(size_t val, size_t pos)
{
    const size_t lo_mask = (((size_t)1u) << pos) - 1u;
    return ((val & ~lo_mask) << 1u) | (val & lo_mask);
}

static inline void sort_shifts_small(size_t *arr, int k)
{
    for (int i = 1; i < k; ++i) {
        size_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

/*
 * execute_gate_tape(state, arities, qubits, matrices, offsets[, trusted])
 *
 * Execute an entire sequence of G fused 1Q / 2Q / 3Q / 4Q unitary gates IN-PLACE
 * in a SINGLE C99 call with zero Python loop overhead, zero per-gate buffer
 * allocations, branchless bit-insertion indexing, and OpenMP parallelization.
 *
 * Arguments:
 *   state    : writable C-contiguous complex128 array of shape (..., dim), dim = 2^n
 *   arities  : C-contiguous int32 array of shape (G,), each in {1, 2, 3, 4}
 *   qubits   : C-contiguous int32 array of shape (G, 4), big-endian wire indices 0 <= q < n
 *   matrices : C-contiguous complex128 1D array of concatenated gate matrices
 *   offsets  : C-contiguous int64 array of shape (G,), element offsets into matrices
 *   trusted  : optional bool (default False); skips finite check when True
 */
static PyObject *execute_gate_tape(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj = NULL;
    PyObject *arities_obj = NULL;
    PyObject *qubits_obj = NULL;
    PyObject *mats_obj = NULL;
    PyObject *offsets_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    Py_buffer state = {0}, arities = {0}, qubits = {0}, mats = {0}, offsets = {0};
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOOOO|p",
                          &state_obj, &arities_obj, &qubits_obj,
                          &mats_obj, &offsets_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, wflags) ||
        PyObject_GetBuffer(arities_obj, &arities, rflags) ||
        PyObject_GetBuffer(qubits_obj, &qubits, rflags) ||
        PyObject_GetBuffer(mats_obj, &mats, rflags) ||
        PyObject_GetBuffer(offsets_obj, &offsets, rflags)) {
        goto cleanup;
    }

    if (!is_complex128(&state) || state.ndim < 1) {
        PyErr_SetString(PyExc_ValueError, "execute_gate_tape requires a writable complex128 state array.");
        goto cleanup;
    }
    if (overlap(&state, &arities) || overlap(&state, &qubits) ||
        overlap(&state, &mats) || overlap(&state, &offsets)) {
        PyErr_SetString(PyExc_ValueError, "execute_gate_tape requires separate state and tape buffers.");
        goto cleanup;
    }
    const Py_ssize_t dim_s = state.shape[state.ndim - 1];
    if (dim_s < 2 || !power_of_two(dim_s)) {
        PyErr_SetString(PyExc_ValueError, "execute_gate_tape state last dimension must be a power of two >= 2.");
        goto cleanup;
    }
    const size_t dim = (size_t)dim_s;
    size_t n_qubits = 0;
    while ((((size_t)1u) << n_qubits) < dim) {
        ++n_qubits;
    }
    size_t rows = 1;
    for (int d = 0; d < state.ndim - 1; ++d) {
        if (state.shape[d] < 0) {
            PyErr_SetString(PyExc_ValueError, "execute_gate_tape invalid state shape.");
            goto cleanup;
        }
        rows *= (size_t)state.shape[d];
    }

    if (arities.ndim != 1 || !is_int32(&arities) ||
        qubits.ndim != 2 || qubits.shape[0] != arities.shape[0] || qubits.shape[1] != 4 ||
        !is_int32(&qubits) ||
        !is_complex128(&mats) || mats.ndim != 1 ||
        offsets.ndim != 1 || offsets.shape[0] != arities.shape[0] ||
        !is_int64(&offsets)) {
        PyErr_SetString(PyExc_ValueError,
                        "execute_gate_tape invalid tape buffer shapes/dtypes (int32 arities/qubits, int64 offsets, complex128 matrices).");
        goto cleanup;
    }

    const size_t n_gates = (size_t)arities.shape[0];
    const size_t total_mat_elems = (size_t)mats.shape[0];
    const int32_t *ar_ptr = (const int32_t *)arities.buf;
    const int32_t *qb_ptr = (const int32_t *)qubits.buf;
    const int64_t *off_ptr = (const int64_t *)offsets.buf;
    const Complex *mat_ptr = (const Complex *)mats.buf;

    /* Validate all gate descriptors up front before releasing GIL */
    for (size_t g = 0; g < n_gates; ++g) {
        const int32_t ar = ar_ptr[g];
        if (ar < 1 || ar > 4 || (size_t)ar > n_qubits) {
            PyErr_SetString(PyExc_ValueError, "execute_gate_tape gate arity must be in [1, min(4, n_qubits)].");
            goto cleanup;
        }
        const size_t mat_len = ((size_t)1u) << (size_t)(2 * ar);
        const int64_t off = off_ptr[g];
        if (off < 0 || (uint64_t)off > total_mat_elems ||
            mat_len > total_mat_elems - (size_t)off) {
            PyErr_SetString(PyExc_ValueError, "execute_gate_tape matrix offset out of bounds.");
            goto cleanup;
        }
        for (int a = 0; a < ar; ++a) {
            const int32_t qa = qb_ptr[4 * g + (size_t)a];
            if (qa < 0 || (size_t)qa >= n_qubits) {
                PyErr_SetString(PyExc_ValueError, "execute_gate_tape qubit index out of range.");
                goto cleanup;
            }
            for (int b = a + 1; b < ar; ++b) {
                if (qa == qb_ptr[4 * g + (size_t)b]) {
                    PyErr_SetString(PyExc_ValueError, "execute_gate_tape duplicate qubit in gate.");
                    goto cleanup;
                }
            }
        }
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) && finite_buffer(&mats);
    }
    if (finite && rows > 0 && n_gates > 0) {
        Complex *base_state = (Complex *)state.buf;
#ifdef _OPENMP
        const int par_rows = (rows >= 4 && rows * dim >= OMP_TAPE_THRESHOLD);
        const int par_inner = (!par_rows && dim >= OMP_TAPE_THRESHOLD);
#else
        const int par_rows = 0;
        const int par_inner = 0;
        (void)par_inner;
#endif
        if (par_rows) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (size_t r = 0; r < rows; ++r) {
                Complex *s = base_state + r * dim;
                for (size_t g = 0; g < n_gates; ++g) {
                    const int32_t ar = ar_ptr[g];
                    const Complex *u = mat_ptr + (size_t)off_ptr[g];
                    if (ar == 1) {
                        const size_t sh0 = n_qubits - 1u - (size_t)qb_ptr[4 * g];
                        const size_t m0 = ((size_t)1u) << sh0;
                        const size_t step = m0 << 1u;
                        const size_t n_pairs = dim >> 1u;
                        if (m0 == 1u) {
                            simd_apply_1q_lsb_range((const char *)s, (char *)s, n_pairs, u);
                        } else {
                            for (size_t b = 0; b < dim; b += step) {
                                char *p0 = (char *)(s + b);
                                char *p1 = (char *)(s + b + m0);
                                simd_apply_1q_range(p0, p1, p0, p1, m0, u);
                            }
                        }
                    } else if (ar == 2) {
                        const size_t sh0 = n_qubits - 1u - (size_t)qb_ptr[4 * g];
                        const size_t sh1 = n_qubits - 1u - (size_t)qb_ptr[4 * g + 1u];
                        const size_t m0 = ((size_t)1u) << sh0;
                        const size_t m1 = ((size_t)1u) << sh1;
                        size_t ss[2] = {sh0, sh1};
                        sort_shifts_small(ss, 2);
                        const size_t s_lo = ss[0], s_hi = ss[1];
                        const size_t n_quads = dim >> 2u;
                        const size_t m_lo = ((size_t)1u) << s_lo;
                        const size_t n_blocks = n_quads >> s_lo;
                        if (m_lo >= 2u) {
                            for (size_t bk = 0; bk < n_blocks; ++bk) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                                char *p0 = (char *)(s + i0);
                                char *p1 = (char *)(s + (i0 | m1));
                                char *p2 = (char *)(s + (i0 | m0));
                                char *p3 = (char *)(s + (i0 | m0 | m1));
                                simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, m_lo, u);
                            }
                        } else {
                            for (size_t k = 0; k < n_quads; ++k) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                                const size_t idx[4] = {i0, i0 | m1, i0 | m0, i0 | m0 | m1};
                                const double ar0 = s[idx[0]].real, ai0 = s[idx[0]].imag;
                                const double ar1 = s[idx[1]].real, ai1 = s[idx[1]].imag;
                                const double ar2 = s[idx[2]].real, ai2 = s[idx[2]].imag;
                                const double ar3 = s[idx[3]].real, ai3 = s[idx[3]].imag;
                                for (int row = 0; row < 4; ++row) {
                                    const Complex *ur = u + 4 * row;
                                    const double re =
                                        (ur[0].real * ar0 - ur[0].imag * ai0) +
                                        (ur[1].real * ar1 - ur[1].imag * ai1) +
                                        (ur[2].real * ar2 - ur[2].imag * ai2) +
                                        (ur[3].real * ar3 - ur[3].imag * ai3);
                                    const double im =
                                        (ur[0].real * ai0 + ur[0].imag * ar0) +
                                        (ur[1].real * ai1 + ur[1].imag * ar1) +
                                        (ur[2].real * ai2 + ur[2].imag * ar2) +
                                        (ur[3].real * ai3 + ur[3].imag * ar3);
                                    s[idx[row]].real = re;
                                    s[idx[row]].imag = im;
                                }
                            }
                        }
                    } else if (ar == 3) {
                        const size_t m0 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g]);
                        const size_t m1 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 1u]);
                        const size_t m2 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 2u]);
                        apply_3q_row((const char *)s, (char *)s, dim, m0, m1, m2, u, 0);
                    } else {
                        const size_t m0 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g]);
                        const size_t m1 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 1u]);
                        const size_t m2 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 2u]);
                        const size_t m3 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 3u]);
                        apply_4q_row((char *)s, dim, m0, m1, m2, m3, u, 0);
                    }
                }
            }
        } else {
#ifdef _OPENMP
            #pragma omp parallel if(par_inner)
#endif
            {
                for (size_t r = 0; r < rows; ++r) {
                    Complex *s = base_state + r * dim;
                    for (size_t g = 0; g < n_gates; ++g) {
                        const int32_t ar = ar_ptr[g];
                        const Complex *u = mat_ptr + (size_t)off_ptr[g];
                        if (ar == 1) {
                            const size_t sh0 = n_qubits - 1u - (size_t)qb_ptr[4 * g];
                            const size_t m0 = ((size_t)1u) << sh0;
                            const size_t step = m0 << 1u;
                            const size_t n_pairs = dim >> 1u;
                            if (m0 == 1u) {
                                const size_t n_chunks = 64u;
                                const size_t chunk = (n_pairs + n_chunks - 1u) / n_chunks;
#ifdef _OPENMP
                                #pragma omp for schedule(static)
#endif
                                for (size_t c = 0; c < n_chunks; ++c) {
                                    const size_t start = c * chunk;
                                    if (start < n_pairs) {
                                        const size_t cnt = (start + chunk <= n_pairs) ? chunk : (n_pairs - start);
                                        char *ptr = (char *)(s + 2u * start);
                                        simd_apply_1q_lsb_range(ptr, ptr, cnt, u);
                                    }
                                }
                            } else {
                                const size_t n_blk = dim / step;
                                if (n_blk >= 4u) {
#ifdef _OPENMP
                                    #pragma omp for schedule(static)
#endif
                                    for (size_t bi = 0; bi < n_blk; ++bi) {
                                        const size_t b = bi * step;
                                        char *p0 = (char *)(s + b);
                                        char *p1 = (char *)(s + b + m0);
                                        simd_apply_1q_range(p0, p1, p0, p1, m0, u);
                                    }
                                } else {
                                    const size_t n_chunks = 64u;
                                    const size_t chunk = (m0 + n_chunks - 1u) / n_chunks;
                                    for (size_t b = 0; b < dim; b += step) {
#ifdef _OPENMP
                                        #pragma omp for schedule(static)
#endif
                                        for (size_t c = 0; c < n_chunks; ++c) {
                                            const size_t off = c * chunk;
                                            if (off < m0) {
                                                const size_t cnt = (off + chunk <= m0) ? chunk : (m0 - off);
                                                char *p0 = (char *)(s + b + off);
                                                char *p1 = (char *)(s + b + m0 + off);
                                                simd_apply_1q_range(p0, p1, p0, p1, cnt, u);
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (ar == 2) {
                            const size_t sh0 = n_qubits - 1u - (size_t)qb_ptr[4 * g];
                            const size_t sh1 = n_qubits - 1u - (size_t)qb_ptr[4 * g + 1u];
                            const size_t m0 = ((size_t)1u) << sh0;
                            const size_t m1 = ((size_t)1u) << sh1;
                            size_t ss[2] = {sh0, sh1};
                            sort_shifts_small(ss, 2);
                            const size_t s_lo = ss[0], s_hi = ss[1];
                            const size_t n_quads = dim >> 2u;
                            const size_t m_lo = ((size_t)1u) << s_lo;
                            const size_t n_blocks = n_quads >> s_lo;
                            if (m_lo >= 2u && n_blocks >= 4u) {
#ifdef _OPENMP
                                #pragma omp for schedule(static)
#endif
                                for (size_t bk = 0; bk < n_blocks; ++bk) {
                                    const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                                    char *p0 = (char *)(s + i0);
                                    char *p1 = (char *)(s + (i0 | m1));
                                    char *p2 = (char *)(s + (i0 | m0));
                                    char *p3 = (char *)(s + (i0 | m0 | m1));
                                    simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, m_lo, u);
                                }
                            } else if (m_lo >= 2u) {
                                const size_t n_chunks = 64u;
                                const size_t chunk = (m_lo + n_chunks - 1u) / n_chunks;
                                for (size_t bk = 0; bk < n_blocks; ++bk) {
                                    const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
#ifdef _OPENMP
                                    #pragma omp for schedule(static)
#endif
                                    for (size_t c = 0; c < n_chunks; ++c) {
                                        const size_t off = c * chunk;
                                        if (off < m_lo) {
                                            const size_t cnt = (off + chunk <= m_lo) ? chunk : (m_lo - off);
                                            char *p0 = (char *)(s + i0 + off);
                                            char *p1 = (char *)(s + (i0 | m1) + off);
                                            char *p2 = (char *)(s + (i0 | m0) + off);
                                            char *p3 = (char *)(s + (i0 | m0 | m1) + off);
                                            simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, cnt, u);
                                        }
                                    }
                                }
                            } else {
#if OPENQML_CAN_AVX512_RUNTIME
                                if (_openqml_has_avx512() && n_quads >= 4u && ((n_quads & 3u) == 0u) &&
                                    (((uintptr_t)s & 7u) == 0u)) {
                                    const size_t high = ((size_t)1u) << s_hi;
                                    const size_t n_mid = high >> 1u;
                                    const unsigned mid_shift = ctz_size(n_mid);
                                    avx512_apply_2q_lo1_blocks(
                                        (double *)(void *)s, n_quads, n_mid, mid_shift,
                                        high, m1, m0, m0 | m1, u, par_inner ? 2 : 0
                                    );
                                } else
#endif
                                {
#ifdef _OPENMP
                                    #pragma omp for schedule(static)
#endif
                                    for (size_t k = 0; k < n_quads; ++k) {
                                        const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                                        const size_t idx[4] = {i0, i0 | m1, i0 | m0, i0 | m0 | m1};
                                        const double ar0 = s[idx[0]].real, ai0 = s[idx[0]].imag;
                                        const double ar1 = s[idx[1]].real, ai1 = s[idx[1]].imag;
                                        const double ar2 = s[idx[2]].real, ai2 = s[idx[2]].imag;
                                        const double ar3 = s[idx[3]].real, ai3 = s[idx[3]].imag;
                                        for (int row = 0; row < 4; ++row) {
                                            const Complex *ur = u + 4 * row;
                                            const double re =
                                                (ur[0].real * ar0 - ur[0].imag * ai0) +
                                                (ur[1].real * ar1 - ur[1].imag * ai1) +
                                                (ur[2].real * ar2 - ur[2].imag * ai2) +
                                                (ur[3].real * ar3 - ur[3].imag * ai3);
                                            const double im =
                                                (ur[0].real * ai0 + ur[0].imag * ar0) +
                                                (ur[1].real * ai1 + ur[1].imag * ar1) +
                                                (ur[2].real * ai2 + ur[2].imag * ar2) +
                                                (ur[3].real * ai3 + ur[3].imag * ar3);
                                            s[idx[row]].real = re;
                                            s[idx[row]].imag = im;
                                        }
                                    }
                                }
                            }
                        } else if (ar == 3) {
                            const size_t m0 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g]);
                            const size_t m1 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 1u]);
                            const size_t m2 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 2u]);
#ifdef _OPENMP
                            #pragma omp single
#endif
                            {
                                apply_3q_row((const char *)s, (char *)s, dim, m0, m1, m2, u, 0);
                            }
                        } else {
                            const size_t m0 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g]);
                            const size_t m1 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 1u]);
                            const size_t m2 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 2u]);
                            const size_t m3 = ((size_t)1u) << (n_qubits - 1u - (size_t)qb_ptr[4 * g + 3u]);
#ifdef _OPENMP
                            #pragma omp single
#endif
                            {
                                apply_4q_row((char *)s, dim, m0, m1, m2, m3, u, 0);
                            }
                        }
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "execute_gate_tape requires finite state and gate matrix entries.");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (offsets.obj) PyBuffer_Release(&offsets);
    if (mats.obj) PyBuffer_Release(&mats);
    if (qubits.obj) PyBuffer_Release(&qubits);
    if (arities.obj) PyBuffer_Release(&arities);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}


/*
 * adjoint_vjp_tape(state, costate, op_types, arities, qubits, inv_matrices, offsets, out_grads[, trusted])
 *
 * Single-call C99 fused reverse-mode adjoint VJP engine.
 * Walks backward through G gates in a single GIL-released C99 pass:
 *   op_type == 0 : apply U^dag in-place to state and costate
 *   op_type == 1 : rz  -> compute local_grad = Im(<c0|s0>) - Im(<c1|s1>) AND apply U^dag in ONE fused pass
 *   op_type == 2 : rx  -> compute local_grad = Im(<c0|s1>) + Im(<c1|s0>) AND apply U^dag in ONE fused pass
 *   op_type == 3 : ry  -> compute local_grad = Re(<c1|s0>) - Re(<c0|s1>) AND apply U^dag in ONE fused pass
 *   op_type == 4 : p   -> compute local_grad = -2 * Im(<c1|s1>)          AND apply U^dag in ONE fused pass
 *
 * Arguments:
 *   state        : writable C-contiguous complex128 (rows, dim)
 *   costate      : writable C-contiguous complex128 (rows, dim)
 *   op_types     : C-contiguous int32 (G,) in {0, 1, 2, 3, 4}
 *   arities      : C-contiguous int32 (G,) in {1, 2}
 *   qubits       : C-contiguous int32 (G, 2) big-endian wire indices
 *   inv_matrices : C-contiguous complex128 1D flat buffer of U_g^dag matrices
 *   offsets      : C-contiguous int64 (G,) element offsets into inv_matrices
 *   out_grads    : writable C-contiguous float64 (rows, G)
 *   trusted      : optional bool (default False)
 */
#if OPENQML_CAN_AVX2_RUNTIME
static OPENQML_AVX2_TARGET double avx2_adjoint_1q_block(
    Complex *s0_c, Complex *s1_c, Complex *c0_c, Complex *c1_c,
    size_t count, int32_t ty, int is_last, const Complex u[4]
)
{
    double *s0 = (double *)(void *)s0_c;
    double *s1 = (double *)(void *)s1_c;
    double *c0 = (double *)(void *)c0_c;
    double *c1 = (double *)(void *)c1_c;
    const __m256d m0r = _mm256_set1_pd(u[0].real), m0i = _mm256_set1_pd(u[0].imag);
    const __m256d m1r = _mm256_set1_pd(u[1].real), m1i = _mm256_set1_pd(u[1].imag);
    const __m256d m2r = _mm256_set1_pd(u[2].real), m2i = _mm256_set1_pd(u[2].imag);
    const __m256d m3r = _mm256_set1_pd(u[3].real), m3i = _mm256_set1_pd(u[3].imag);
    __m256d v_acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 2u <= count; i += 2u, s0 += 4, s1 += 4, c0 += 4, c1 += 4) {
        __m256d s0v = _mm256_loadu_pd(s0);
        __m256d s1v = _mm256_loadu_pd(s1);
        __m256d c0v = _mm256_loadu_pd(c0);
        __m256d c1v = _mm256_loadu_pd(c1);
        __m256d c0_sw = _mm256_permute_pd(c0v, 0x5);
        __m256d c1_sw = _mm256_permute_pd(c1v, 0x5);
        if (ty == 1) {
            v_acc = _mm256_fmadd_pd(c0_sw, s0v, v_acc);
            v_acc = _mm256_fnmadd_pd(c1_sw, s1v, v_acc);
        } else if (ty == 2) {
            v_acc = _mm256_fmadd_pd(c0_sw, s1v, v_acc);
            v_acc = _mm256_fmadd_pd(c1_sw, s0v, v_acc);
        } else if (ty == 3) {
            v_acc = _mm256_fmadd_pd(c1v, s0v, v_acc);
            v_acc = _mm256_fnmadd_pd(c0v, s1v, v_acc);
        } else if (ty == 4) {
            v_acc = _mm256_fmadd_pd(c1_sw, s1v, v_acc);
        }
        if (!is_last) {
            __m256d s0_sw = _mm256_permute_pd(s0v, 0x5);
            __m256d s1_sw = _mm256_permute_pd(s1v, 0x5);
            __m256d ns0 = _mm256_add_pd(avx2_cmul(s0v, s0_sw, m0r, m0i), avx2_cmul(s1v, s1_sw, m1r, m1i));
            __m256d ns1 = _mm256_add_pd(avx2_cmul(s0v, s0_sw, m2r, m2i), avx2_cmul(s1v, s1_sw, m3r, m3i));
            __m256d nc0 = _mm256_add_pd(avx2_cmul(c0v, c0_sw, m0r, m0i), avx2_cmul(c1v, c1_sw, m1r, m1i));
            __m256d nc1 = _mm256_add_pd(avx2_cmul(c0v, c0_sw, m2r, m2i), avx2_cmul(c1v, c1_sw, m3r, m3i));
            _mm256_storeu_pd(s0, ns0);
            _mm256_storeu_pd(s1, ns1);
            _mm256_storeu_pd(c0, nc0);
            _mm256_storeu_pd(c1, nc1);
        }
    }
    if (ty == 1 || ty == 2) {
        const __m256d sign_im = _mm256_set_pd(1.0, -1.0, 1.0, -1.0);
        return hsum_m256d(_mm256_mul_pd(v_acc, sign_im));
    } else if (ty == 3) {
        return hsum_m256d(v_acc);
    } else if (ty == 4) {
        const __m256d sign_im = _mm256_set_pd(1.0, -1.0, 1.0, -1.0);
        return -2.0 * hsum_m256d(_mm256_mul_pd(v_acc, sign_im));
    }
    return 0.0;
}
#endif

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET double avx512_adjoint_1q_block(
    Complex *s0_c, Complex *s1_c, Complex *c0_c, Complex *c1_c,
    size_t count, int32_t ty, int is_last, const Complex u[4]
)
{
    double *s0 = (double *)(void *)s0_c;
    double *s1 = (double *)(void *)s1_c;
    double *c0 = (double *)(void *)c0_c;
    double *c1 = (double *)(void *)c1_c;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    const __m512d m0r = _mm512_set1_pd(u[0].real);
    const __m512d m1r = _mm512_set1_pd(u[1].real);
    const __m512d m2r = _mm512_set1_pd(u[2].real);
    const __m512d m3r = _mm512_set1_pd(u[3].real);
    const __m512d m0is = _mm512_mul_pd(_mm512_set1_pd(u[0].imag), sign_re);
    const __m512d m1is = _mm512_mul_pd(_mm512_set1_pd(u[1].imag), sign_re);
    const __m512d m2is = _mm512_mul_pd(_mm512_set1_pd(u[2].imag), sign_re);
    const __m512d m3is = _mm512_mul_pd(_mm512_set1_pd(u[3].imag), sign_re);
    __m512d v_acc = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 4u <= count; i += 4u, s0 += 8, s1 += 8, c0 += 8, c1 += 8) {
        __m512d s0v = _mm512_loadu_pd(s0);
        __m512d s1v = _mm512_loadu_pd(s1);
        __m512d c0v = _mm512_loadu_pd(c0);
        __m512d c1v = _mm512_loadu_pd(c1);
        __m512d c0_sw = _mm512_permute_pd(c0v, 0x55);
        __m512d c1_sw = _mm512_permute_pd(c1v, 0x55);
        if (ty == 1) {
            v_acc = _mm512_fmadd_pd(c0_sw, s0v, v_acc);
            v_acc = _mm512_fnmadd_pd(c1_sw, s1v, v_acc);
        } else if (ty == 2) {
            v_acc = _mm512_fmadd_pd(c0_sw, s1v, v_acc);
            v_acc = _mm512_fmadd_pd(c1_sw, s0v, v_acc);
        } else if (ty == 3) {
            v_acc = _mm512_fmadd_pd(c1v, s0v, v_acc);
            v_acc = _mm512_fnmadd_pd(c0v, s1v, v_acc);
        } else if (ty == 4) {
            v_acc = _mm512_fmadd_pd(c1_sw, s1v, v_acc);
        }
        if (!is_last) {
            __m512d s0_sw = _mm512_permute_pd(s0v, 0x55);
            __m512d s1_sw = _mm512_permute_pd(s1v, 0x55);
            __m512d ns0 = _mm512_mul_pd(s0v, m0r);
            __m512d ns1 = _mm512_mul_pd(s0v, m2r);
            __m512d nc0 = _mm512_mul_pd(c0v, m0r);
            __m512d nc1 = _mm512_mul_pd(c0v, m2r);
            ns0 = _mm512_fmadd_pd(s0_sw, m0is, ns0);
            ns1 = _mm512_fmadd_pd(s0_sw, m2is, ns1);
            nc0 = _mm512_fmadd_pd(c0_sw, m0is, nc0);
            nc1 = _mm512_fmadd_pd(c0_sw, m2is, nc1);
            ns0 = _mm512_fmadd_pd(s1v, m1r, ns0);
            ns1 = _mm512_fmadd_pd(s1v, m3r, ns1);
            nc0 = _mm512_fmadd_pd(c1v, m1r, nc0);
            nc1 = _mm512_fmadd_pd(c1v, m3r, nc1);
            ns0 = _mm512_fmadd_pd(s1_sw, m1is, ns0);
            ns1 = _mm512_fmadd_pd(s1_sw, m3is, ns1);
            nc0 = _mm512_fmadd_pd(c1_sw, m1is, nc0);
            nc1 = _mm512_fmadd_pd(c1_sw, m3is, nc1);
            _mm512_storeu_pd(s0, ns0);
            _mm512_storeu_pd(s1, ns1);
            _mm512_storeu_pd(c0, nc0);
            _mm512_storeu_pd(c1, nc1);
        }
    }
    if (ty == 1 || ty == 2) {
        return _mm512_reduce_add_pd(_mm512_mul_pd(v_acc, sign_re));
    } else if (ty == 3) {
        return _mm512_reduce_add_pd(v_acc);
    } else if (ty == 4) {
        return -2.0 * _mm512_reduce_add_pd(_mm512_mul_pd(v_acc, sign_re));
    }
    return 0.0;
}

static OPENQML_AVX512_TARGET double avx512_adjoint_1q_lsb_range(
    Complex *s_c, Complex *c_c, size_t n_pairs, int32_t ty, int is_last, const Complex u[4]
)
{
    double *sp = (double *)(void *)s_c;
    double *cp = (double *)(void *)c_c;
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    const __m512d m0r = _mm512_set1_pd(u[0].real);
    const __m512d m1r = _mm512_set1_pd(u[1].real);
    const __m512d m2r = _mm512_set1_pd(u[2].real);
    const __m512d m3r = _mm512_set1_pd(u[3].real);
    const __m512d m0is = _mm512_mul_pd(_mm512_set1_pd(u[0].imag), sign_re);
    const __m512d m1is = _mm512_mul_pd(_mm512_set1_pd(u[1].imag), sign_re);
    const __m512d m2is = _mm512_mul_pd(_mm512_set1_pd(u[2].imag), sign_re);
    const __m512d m3is = _mm512_mul_pd(_mm512_set1_pd(u[3].imag), sign_re);
    const __m512i idx0 = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
    const __m512i idx1 = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
    const __m512i idx_lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    const __m512i idx_hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    __m512d v_acc = _mm512_setzero_pd();
    for (size_t i = 0; i + 4u <= n_pairs; i += 4u, sp += 16, cp += 16) {
        __m512d sa = _mm512_loadu_pd(sp);
        __m512d sb = _mm512_loadu_pd(sp + 8);
        __m512d ca = _mm512_loadu_pd(cp);
        __m512d cb = _mm512_loadu_pd(cp + 8);
        __m512d s0v = _mm512_permutex2var_pd(sa, idx0, sb);
        __m512d s1v = _mm512_permutex2var_pd(sa, idx1, sb);
        __m512d c0v = _mm512_permutex2var_pd(ca, idx0, cb);
        __m512d c1v = _mm512_permutex2var_pd(ca, idx1, cb);
        __m512d c0_sw = _mm512_permute_pd(c0v, 0x55);
        __m512d c1_sw = _mm512_permute_pd(c1v, 0x55);
        if (ty == 1) {
            v_acc = _mm512_fmadd_pd(c0_sw, s0v, v_acc);
            v_acc = _mm512_fnmadd_pd(c1_sw, s1v, v_acc);
        } else if (ty == 2) {
            v_acc = _mm512_fmadd_pd(c0_sw, s1v, v_acc);
            v_acc = _mm512_fmadd_pd(c1_sw, s0v, v_acc);
        } else if (ty == 3) {
            v_acc = _mm512_fmadd_pd(c1v, s0v, v_acc);
            v_acc = _mm512_fnmadd_pd(c0v, s1v, v_acc);
        } else if (ty == 4) {
            v_acc = _mm512_fmadd_pd(c1_sw, s1v, v_acc);
        }
        if (!is_last) {
            __m512d s0_sw = _mm512_permute_pd(s0v, 0x55);
            __m512d s1_sw = _mm512_permute_pd(s1v, 0x55);
            __m512d ns0 = _mm512_mul_pd(s0v, m0r);
            __m512d ns1 = _mm512_mul_pd(s0v, m2r);
            __m512d nc0 = _mm512_mul_pd(c0v, m0r);
            __m512d nc1 = _mm512_mul_pd(c0v, m2r);
            ns0 = _mm512_fmadd_pd(s0_sw, m0is, ns0);
            ns1 = _mm512_fmadd_pd(s0_sw, m2is, ns1);
            nc0 = _mm512_fmadd_pd(c0_sw, m0is, nc0);
            nc1 = _mm512_fmadd_pd(c0_sw, m2is, nc1);
            ns0 = _mm512_fmadd_pd(s1v, m1r, ns0);
            ns1 = _mm512_fmadd_pd(s1v, m3r, ns1);
            nc0 = _mm512_fmadd_pd(c1v, m1r, nc0);
            nc1 = _mm512_fmadd_pd(c1v, m3r, nc1);
            ns0 = _mm512_fmadd_pd(s1_sw, m1is, ns0);
            ns1 = _mm512_fmadd_pd(s1_sw, m3is, ns1);
            nc0 = _mm512_fmadd_pd(c1_sw, m1is, nc0);
            nc1 = _mm512_fmadd_pd(c1_sw, m3is, nc1);
            _mm512_storeu_pd(sp, _mm512_permutex2var_pd(ns0, idx_lo, ns1));
            _mm512_storeu_pd(sp + 8, _mm512_permutex2var_pd(ns0, idx_hi, ns1));
            _mm512_storeu_pd(cp, _mm512_permutex2var_pd(nc0, idx_lo, nc1));
            _mm512_storeu_pd(cp + 8, _mm512_permutex2var_pd(nc0, idx_hi, nc1));
        }
    }
    if (ty == 1 || ty == 2) {
        return _mm512_reduce_add_pd(_mm512_mul_pd(v_acc, sign_re));
    } else if (ty == 3) {
        return _mm512_reduce_add_pd(v_acc);
    } else if (ty == 4) {
        return -2.0 * _mm512_reduce_add_pd(_mm512_mul_pd(v_acc, sign_re));
    }
    return 0.0;
}
#endif

static PyObject *adjoint_vjp_tape(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj = NULL, *costate_obj = NULL;
    PyObject *types_obj = NULL, *arities_obj = NULL, *qubits_obj = NULL;
    PyObject *mats_obj = NULL, *offsets_obj = NULL, *grads_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    Py_buffer state = {0}, costate = {0}, types = {0}, arities = {0};
    Py_buffer qubits = {0}, mats = {0}, offsets = {0}, grads = {0};
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOOOOOOO|p",
                          &state_obj, &costate_obj, &types_obj, &arities_obj,
                          &qubits_obj, &mats_obj, &offsets_obj, &grads_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, wflags) ||
        PyObject_GetBuffer(costate_obj, &costate, wflags) ||
        PyObject_GetBuffer(types_obj, &types, rflags) ||
        PyObject_GetBuffer(arities_obj, &arities, rflags) ||
        PyObject_GetBuffer(qubits_obj, &qubits, rflags) ||
        PyObject_GetBuffer(mats_obj, &mats, rflags) ||
        PyObject_GetBuffer(offsets_obj, &offsets, rflags) ||
        PyObject_GetBuffer(grads_obj, &grads, wflags)) {
        goto cleanup;
    }

    if (!is_complex128(&state) || !is_complex128(&costate) ||
        state.ndim != 2 || costate.ndim != 2 ||
        state.shape[0] != costate.shape[0] || state.shape[1] != costate.shape[1] ||
        state.shape[1] < 2 || !power_of_two(state.shape[1])) {
        PyErr_SetString(PyExc_ValueError,
                        "adjoint_vjp_tape requires matching writable 2D complex128 (rows, 2^n) state and costate.");
        goto cleanup;
    }
    const size_t rows = (size_t)state.shape[0];
    const size_t dim = (size_t)state.shape[1];
    size_t n_qubits = 0;
    while ((((size_t)1u) << n_qubits) < dim) {
        ++n_qubits;
    }

    if (types.ndim != 1 || !is_int32(&types) ||
        arities.ndim != 1 || arities.shape[0] != types.shape[0] || !is_int32(&arities) ||
        qubits.ndim != 2 || qubits.shape[0] != types.shape[0] || qubits.shape[1] != 2 || !is_int32(&qubits) ||
        !is_complex128(&mats) || mats.ndim != 1 ||
        offsets.ndim != 1 || offsets.shape[0] != types.shape[0] || !is_int64(&offsets) ||
        !is_float64(&grads) || grads.ndim != 2 || grads.shape[0] != (Py_ssize_t)rows || grads.shape[1] != types.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape invalid descriptor or output buffer shapes/dtypes.");
        goto cleanup;
    }
    if (overlap(&state, &costate) || overlap(&state, &grads) || overlap(&costate, &grads) ||
        overlap(&state, &types) || overlap(&state, &arities) || overlap(&state, &qubits) ||
        overlap(&state, &mats) || overlap(&state, &offsets) ||
        overlap(&costate, &types) || overlap(&costate, &arities) || overlap(&costate, &qubits) ||
        overlap(&costate, &mats) || overlap(&costate, &offsets) ||
        overlap(&grads, &types) || overlap(&grads, &arities) || overlap(&grads, &qubits) ||
        overlap(&grads, &mats) || overlap(&grads, &offsets)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping buffers in adjoint_vjp_tape.");
        goto cleanup;
    }

    const size_t n_gates = (size_t)types.shape[0];
    const size_t total_mats = (size_t)mats.shape[0];
    const int32_t *ty_ptr = (const int32_t *)types.buf;
    const int32_t *ar_ptr = (const int32_t *)arities.buf;
    const int32_t *qb_ptr = (const int32_t *)qubits.buf;
    const int64_t *off_ptr = (const int64_t *)offsets.buf;
    const Complex *mat_ptr = (const Complex *)mats.buf;
    double *grad_ptr = (double *)grads.buf;

    for (size_t g = 0; g < n_gates; ++g) {
        const int32_t ty = ty_ptr[g];
        const int32_t ar = ar_ptr[g];
        if (ty < 0 || ty > 6 || (ar != 1 && ar != 2) || (size_t)ar > n_qubits) {
            PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape invalid op_type or arity.");
            goto cleanup;
        }
        if (ty >= 1 && ty <= 4 && ar != 1) {
            PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape differentiable op_types 1..4 require arity 1.");
            goto cleanup;
        }
        if ((ty == 5 || ty == 6) && ar != 2) {
            PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape CX/CZ op_types 5..6 require arity 2.");
            goto cleanup;
        }
        const size_t mlen = (ar == 1) ? 4u : 16u;
        const int64_t off = off_ptr[g];
        if (off < 0 || (size_t)off > total_mats || mlen > total_mats - (size_t)off) {
            PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape matrix offset out of bounds.");
            goto cleanup;
        }
        const int32_t q0 = qb_ptr[2 * g];
        if (q0 < 0 || (size_t)q0 >= n_qubits) {
            PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape qubit index out of range.");
            goto cleanup;
        }
        if (ar == 2) {
            const int32_t q1 = qb_ptr[2 * g + 1u];
            if (q1 < 0 || (size_t)q1 >= n_qubits || q1 == q0) {
                PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape invalid 2Q qubit indices.");
                goto cleanup;
            }
        }
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) && finite_buffer(&costate) && finite_buffer(&mats);
    }
    if (finite && rows > 0 && n_gates > 0) {
        Complex *base_s = (Complex *)state.buf;
        Complex *base_c = (Complex *)costate.buf;
        for (size_t step_rev = n_gates; step_rev > 0; --step_rev) {
            const size_t g = step_rev - 1u;
            const int32_t ty = ty_ptr[g];
            const int32_t ar = ar_ptr[g];
            const Complex *u = mat_ptr + (size_t)off_ptr[g];
            const int is_last = (g == 0u);

            if (ar == 1) {
                const size_t sh0 = n_qubits - 1u - (size_t)qb_ptr[2 * g];
                const size_t m0 = ((size_t)1u) << sh0;
                const size_t step = m0 << 1u;
                const double u00r = u[0].real, u00i = u[0].imag;
                const double u01r = u[1].real, u01i = u[1].imag;
                const double u10r = u[2].real, u10i = u[2].imag;
                const double u11r = u[3].real, u11i = u[3].imag;

                for (size_t r = 0; r < rows; ++r) {
                    Complex *s = base_s + r * dim;
                    Complex *c = base_c + r * dim;
                    double acc = 0.0;
#if OPENQML_CAN_AVX512_RUNTIME
                    if (m0 == 1u && _openqml_has_avx512() && (dim >> 1u) >= 4u &&
                        ((((uintptr_t)s | (uintptr_t)c) & 7u) == 0u)) {
                        const size_t n_pairs = dim >> 1u;
                        const size_t n_chunks = 64u;
                        const size_t raw_chunk = (n_pairs + n_chunks - 1u) / n_chunks;
                        const size_t chunk = (raw_chunk + 3u) & ~(size_t)3u;
#ifdef _OPENMP
                        const int par_lsb = (dim >= OMP_TAPE_THRESHOLD);
                        #pragma omp parallel for schedule(static) reduction(+:acc) if(par_lsb)
#endif
                        for (size_t ch = 0; ch < n_chunks; ++ch) {
                            const size_t start = ch * chunk;
                            if (start < n_pairs) {
                                const size_t cnt = (start + chunk <= n_pairs) ? chunk : (n_pairs - start);
                                acc += avx512_adjoint_1q_lsb_range(s + 2u * start, c + 2u * start, cnt, ty, is_last, u);
                            }
                        }
                        if (ty > 0) {
                            grad_ptr[r * n_gates + g] = acc;
                        }
                        continue;
                    }
#endif
                    if (dim >= OMP_TAPE_THRESHOLD && (dim / step) < 4u && m0 >= 64u) {
                        const size_t n_chunks = 64u;
                        const size_t raw_chunk = (m0 + n_chunks - 1u) / n_chunks;
                        const size_t chunk = (raw_chunk + 3u) & ~(size_t)3u;
                        for (size_t b = 0; b < dim; b += step) {
#ifdef _OPENMP
                            #pragma omp parallel for schedule(static) reduction(+:acc)
#endif
                            for (size_t ch = 0; ch < n_chunks; ++ch) {
                                const size_t off = ch * chunk;
                                if (off < m0) {
                                    const size_t cnt = (off + chunk <= m0) ? chunk : (m0 - off);
                                    Complex *s0 = s + b + off;
                                    Complex *s1 = s + b + m0 + off;
                                    Complex *c0 = c + b + off;
                                    Complex *c1 = c + b + m0 + off;
                                    size_t j = 0;
#if OPENQML_CAN_AVX512_RUNTIME
                                    if (_openqml_has_avx512() && cnt >= 4u &&
                                        ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)c0 | (uintptr_t)c1) & 7u) == 0u)) {
                                        acc += avx512_adjoint_1q_block(s0, s1, c0, c1, cnt, ty, is_last, u);
                                        j = cnt & ~(size_t)3u;
                                    }
#endif
                                    for (; j < cnt; ++j) {
                                        const double s0r = s0[j].real, s0i = s0[j].imag;
                                        const double s1r = s1[j].real, s1i = s1[j].imag;
                                        const double c0r = c0[j].real, c0i = c0[j].imag;
                                        const double c1r = c1[j].real, c1i = c1[j].imag;
                                        if (ty == 1) acc += (c0r * s0i - c0i * s0r) - (c1r * s1i - c1i * s1r);
                                        else if (ty == 2) acc += (c0r * s1i - c0i * s1r) + (c1r * s0i - c1i * s0r);
                                        else if (ty == 3) acc += (c1r * s0r + c1i * s0i) - (c0r * s1r + c0i * s1i);
                                        else if (ty == 4) acc += -2.0 * (c1r * s1i - c1i * s1r);
                                        if (!is_last) {
                                            s0[j].real = u00r * s0r - u00i * s0i + u01r * s1r - u01i * s1i;
                                            s0[j].imag = u00r * s0i + u00i * s0r + u01r * s1i + u01i * s1r;
                                            s1[j].real = u10r * s0r - u10i * s0i + u11r * s1r - u11i * s1i;
                                            s1[j].imag = u10r * s0i + u10i * s0r + u11r * s1i + u11i * s1r;
                                            c0[j].real = u00r * c0r - u00i * c0i + u01r * c1r - u01i * c1i;
                                            c0[j].imag = u00r * c0i + u00i * c0r + u01r * c1i + u01i * c1r;
                                            c1[j].real = u10r * c0r - u10i * c0i + u11r * c1r - u11i * c1i;
                                            c1[j].imag = u10r * c0i + u10i * c0r + u11r * c1i + u11i * c1r;
                                        }
                                    }
                                }
                            }
                        }
                        if (ty > 0) {
                            grad_ptr[r * n_gates + g] = acc;
                        }
                        continue;
                    }
#ifdef _OPENMP
                    const int par = (dim >= OMP_TAPE_THRESHOLD && (dim / step) >= 4u);
                    #pragma omp parallel for schedule(static) reduction(+:acc) if(par)
#endif
                    for (size_t b = 0; b < dim; b += step) {
                        Complex *s0 = s + b;
                        Complex *s1 = s + b + m0;
                        Complex *c0 = c + b;
                        Complex *c1 = c + b + m0;
                        size_t j = 0;
#if OPENQML_CAN_AVX512_RUNTIME
                        if (_openqml_has_avx512() && m0 >= 4u &&
                            ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)c0 | (uintptr_t)c1) & 7u) == 0u)) {
                            acc += avx512_adjoint_1q_block(s0, s1, c0, c1, m0, ty, is_last, u);
                            j = m0 & ~(size_t)3u;
                        }
#endif
#if OPENQML_CAN_AVX2_RUNTIME
                        if (j == 0 && _openqml_has_avx2_fma() && m0 >= 2u &&
                            ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)c0 | (uintptr_t)c1) & 7u) == 0u)) {
                            acc += avx2_adjoint_1q_block(s0, s1, c0, c1, m0, ty, is_last, u);
                            j = m0 & ~(size_t)1u;
                        }
#endif
                        for (; j < m0; ++j) {
                            const double s0r = s0[j].real, s0i = s0[j].imag;
                            const double s1r = s1[j].real, s1i = s1[j].imag;
                            const double c0r = c0[j].real, c0i = c0[j].imag;
                            const double c1r = c1[j].real, c1i = c1[j].imag;
                            if (ty == 1) {
                                /* rz: Im(<c0|s0>) - Im(<c1|s1>) */
                                acc += (c0r * s0i - c0i * s0r) - (c1r * s1i - c1i * s1r);
                            } else if (ty == 2) {
                                /* rx: Im(<c0|s1>) + Im(<c1|s0>) */
                                acc += (c0r * s1i - c0i * s1r) + (c1r * s0i - c1i * s0r);
                            } else if (ty == 3) {
                                /* ry: Re(<c1|s0>) - Re(<c0|s1>) */
                                acc += (c1r * s0r + c1i * s0i) - (c0r * s1r + c0i * s1i);
                            } else if (ty == 4) {
                                /* p: -2 * Im(<c1|s1>) */
                                acc += -2.0 * (c1r * s1i - c1i * s1r);
                            }
                            if (!is_last) {
                                s0[j].real = u00r * s0r - u00i * s0i + u01r * s1r - u01i * s1i;
                                s0[j].imag = u00r * s0i + u00i * s0r + u01r * s1i + u01i * s1r;
                                s1[j].real = u10r * s0r - u10i * s0i + u11r * s1r - u11i * s1i;
                                s1[j].imag = u10r * s0i + u10i * s0r + u11r * s1i + u11i * s1r;
                                c0[j].real = u00r * c0r - u00i * c0i + u01r * c1r - u01i * c1i;
                                c0[j].imag = u00r * c0i + u00i * c0r + u01r * c1i + u01i * c1r;
                                c1[j].real = u10r * c0r - u10i * c0i + u11r * c1r - u11i * c1i;
                                c1[j].imag = u10r * c0i + u10i * c0r + u11r * c1i + u11i * c1r;
                            }
                        }
                    }
                    if (ty > 0) {
                        grad_ptr[r * n_gates + g] = acc;
                    }
                }
            } else {
                /* ar == 2, non-differentiable 2Q inverse gate applied to both state and costate */
                if (!is_last) {
                    const size_t sh0 = n_qubits - 1u - (size_t)qb_ptr[2 * g];
                    const size_t sh1 = n_qubits - 1u - (size_t)qb_ptr[2 * g + 1u];
                    const size_t m0 = ((size_t)1u) << sh0;
                    const size_t m1 = ((size_t)1u) << sh1;
                    size_t ss[2] = {sh0, sh1};
                    sort_shifts_small(ss, 2);
                    const size_t s_lo = ss[0], s_hi = ss[1];
                    const size_t n_quads = dim >> 2u;

                    if (ty == 5) {
                        /* Zero-FLOP CX(q0, q1) swap of (1,0) <-> (1,1) in state & costate */
                        for (size_t r = 0; r < rows; ++r) {
                            Complex *s = base_s + r * dim;
                            Complex *c = base_c + r * dim;
#ifdef _OPENMP
                            const int par = (dim >= OMP_TAPE_THRESHOLD);
                            #pragma omp parallel for schedule(static) if(par)
#endif
                            for (size_t k = 0; k < n_quads; ++k) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                                const size_t i2 = i0 | m0;
                                const size_t i3 = i2 | m1;
                                Complex ts = s[i2]; s[i2] = s[i3]; s[i3] = ts;
                                Complex tc = c[i2]; c[i2] = c[i3]; c[i3] = tc;
                            }
                        }
                        continue;
                    }
                    if (ty == 6) {
                        /* Zero-FLOP CZ(q0, q1) negation of (1,1) in state & costate (25% traffic) */
                        for (size_t r = 0; r < rows; ++r) {
                            Complex *s = base_s + r * dim;
                            Complex *c = base_c + r * dim;
#ifdef _OPENMP
                            const int par = (dim >= OMP_TAPE_THRESHOLD);
                            #pragma omp parallel for schedule(static) if(par)
#endif
                            for (size_t k = 0; k < n_quads; ++k) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                                const size_t i3 = i0 | m0 | m1;
                                s[i3].real = -s[i3].real; s[i3].imag = -s[i3].imag;
                                c[i3].real = -c[i3].real; c[i3].imag = -c[i3].imag;
                            }
                        }
                        continue;
                    }
                    const size_t m_lo = ((size_t)1u) << s_lo;
                    const size_t n_blocks = n_quads >> s_lo;
                    for (size_t r = 0; r < rows; ++r) {
                        Complex *s = base_s + r * dim;
                        Complex *c = base_c + r * dim;
                        if (m_lo >= 2u && n_blocks >= 4u) {
#ifdef _OPENMP
                            const int par = (dim >= OMP_TAPE_THRESHOLD);
                            #pragma omp parallel for schedule(static) if(par)
#endif
                            for (size_t bk = 0; bk < n_blocks; ++bk) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                                char *sp0 = (char *)(s + i0);
                                char *sp1 = (char *)(s + (i0 | m1));
                                char *sp2 = (char *)(s + (i0 | m0));
                                char *sp3 = (char *)(s + (i0 | m0 | m1));
                                simd_apply_2q_range_hoisted(sp0, sp1, sp2, sp3, sp0, sp1, sp2, sp3, m_lo, u);
                                char *cp0 = (char *)(c + i0);
                                char *cp1 = (char *)(c + (i0 | m1));
                                char *cp2 = (char *)(c + (i0 | m0));
                                char *cp3 = (char *)(c + (i0 | m0 | m1));
                                simd_apply_2q_range_hoisted(cp0, cp1, cp2, cp3, cp0, cp1, cp2, cp3, m_lo, u);
                            }
                        } else if (m_lo >= 2u) {
                            const size_t n_chunks = 64u;
                            const size_t raw_chunk = (m_lo + n_chunks - 1u) / n_chunks;
                            const size_t chunk = (raw_chunk + 3u) & ~(size_t)3u;
                            for (size_t bk = 0; bk < n_blocks; ++bk) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
#ifdef _OPENMP
                                const int par = (dim >= OMP_TAPE_THRESHOLD);
                                #pragma omp parallel for schedule(static) if(par)
#endif
                                for (size_t ch = 0; ch < n_chunks; ++ch) {
                                    const size_t off = ch * chunk;
                                    if (off < m_lo) {
                                        const size_t cnt = (off + chunk <= m_lo) ? chunk : (m_lo - off);
                                        char *sp0 = (char *)(s + i0 + off);
                                        char *sp1 = (char *)(s + (i0 | m1) + off);
                                        char *sp2 = (char *)(s + (i0 | m0) + off);
                                        char *sp3 = (char *)(s + (i0 | m0 | m1) + off);
                                        simd_apply_2q_range_hoisted(sp0, sp1, sp2, sp3, sp0, sp1, sp2, sp3, cnt, u);
                                        char *cp0 = (char *)(c + i0 + off);
                                        char *cp1 = (char *)(c + (i0 | m1) + off);
                                        char *cp2 = (char *)(c + (i0 | m0) + off);
                                        char *cp3 = (char *)(c + (i0 | m0 | m1) + off);
                                        simd_apply_2q_range_hoisted(cp0, cp1, cp2, cp3, cp0, cp1, cp2, cp3, cnt, u);
                                    }
                                }
                            }
                        } else {
#if OPENQML_CAN_AVX512_RUNTIME
                            if (_openqml_has_avx512() && n_quads >= 4u && ((n_quads & 3u) == 0u) &&
                                ((((uintptr_t)s | (uintptr_t)c) & 7u) == 0u)) {
                                const size_t high = ((size_t)1u) << s_hi;
                                const size_t n_mid = high >> 1u;
                                const unsigned mid_shift = ctz_size(n_mid);
                                const int par_lo1 = (dim >= OMP_TAPE_THRESHOLD) ? 1 : 0;
                                avx512_apply_2q_lo1_blocks(
                                    (double *)(void *)s, n_quads, n_mid, mid_shift,
                                    high, m1, m0, m0 | m1, u, par_lo1
                                );
                                avx512_apply_2q_lo1_blocks(
                                    (double *)(void *)c, n_quads, n_mid, mid_shift,
                                    high, m1, m0, m0 | m1, u, par_lo1
                                );
                                continue;
                            }
#endif
#ifdef _OPENMP
                            const int par = (dim >= OMP_TAPE_THRESHOLD);
                            #pragma omp parallel for schedule(static) if(par)
#endif
                            for (size_t k = 0; k < n_quads; ++k) {
                                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                                const size_t idx[4] = {i0, i0 | m1, i0 | m0, i0 | m0 | m1};
                                const double sr0 = s[idx[0]].real, si0 = s[idx[0]].imag;
                                const double sr1 = s[idx[1]].real, si1 = s[idx[1]].imag;
                                const double sr2 = s[idx[2]].real, si2 = s[idx[2]].imag;
                                const double sr3 = s[idx[3]].real, si3 = s[idx[3]].imag;
                                const double cr0 = c[idx[0]].real, ci0 = c[idx[0]].imag;
                                const double cr1 = c[idx[1]].real, ci1 = c[idx[1]].imag;
                                const double cr2 = c[idx[2]].real, ci2 = c[idx[2]].imag;
                                const double cr3 = c[idx[3]].real, ci3 = c[idx[3]].imag;
                                for (int row = 0; row < 4; ++row) {
                                    const Complex *ur = u + 4 * row;
                                    s[idx[row]].real =
                                        (ur[0].real * sr0 - ur[0].imag * si0) +
                                        (ur[1].real * sr1 - ur[1].imag * si1) +
                                        (ur[2].real * sr2 - ur[2].imag * si2) +
                                        (ur[3].real * sr3 - ur[3].imag * si3);
                                    s[idx[row]].imag =
                                        (ur[0].real * si0 + ur[0].imag * sr0) +
                                        (ur[1].real * si1 + ur[1].imag * sr1) +
                                        (ur[2].real * si2 + ur[2].imag * sr2) +
                                        (ur[3].real * si3 + ur[3].imag * sr3);
                                    c[idx[row]].real =
                                        (ur[0].real * cr0 - ur[0].imag * ci0) +
                                        (ur[1].real * cr1 - ur[1].imag * ci1) +
                                        (ur[2].real * cr2 - ur[2].imag * ci2) +
                                        (ur[3].real * cr3 - ur[3].imag * ci3);
                                    c[idx[row]].imag =
                                        (ur[0].real * ci0 + ur[0].imag * cr0) +
                                        (ur[1].real * ci1 + ur[1].imag * cr1) +
                                        (ur[2].real * ci2 + ur[2].imag * cr2) +
                                        (ur[3].real * ci3 + ur[3].imag * cr3);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "adjoint_vjp_tape requires finite state, costate, and matrix entries.");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (grads.obj) PyBuffer_Release(&grads);
    if (offsets.obj) PyBuffer_Release(&offsets);
    if (mats.obj) PyBuffer_Release(&mats);
    if (qubits.obj) PyBuffer_Release(&qubits);
    if (arities.obj) PyBuffer_Release(&arities);
    if (types.obj) PyBuffer_Release(&types);
    if (costate.obj) PyBuffer_Release(&costate);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}


/*
 * apply_phase_table(state, qubits, phases[, trusted])
 *
 * Multiply a C-contiguous complex128 state (..., 2^n) IN-PLACE by a compact
 * diagonal phase table of length 2^k indexed by k big-endian qubit wires
 * (1 <= k <= 12). Eliminates 2^n temporary allocations and N-D NumPy broadcasts
 * in diagonal phase blocks (QAOA RZZ/RZ/CZ layers).
 */
static PyObject *apply_phase_table(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj = NULL, *qubits_obj = NULL, *phases_obj = NULL;
    PyObject *result = NULL;
    int trusted = 0;
    int finite = 1;
    Py_buffer state = {0}, qubits = {0}, phases = {0};
    const int wflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOO|p", &state_obj, &qubits_obj, &phases_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, wflags) ||
        PyObject_GetBuffer(qubits_obj, &qubits, rflags) ||
        PyObject_GetBuffer(phases_obj, &phases, rflags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || state.ndim < 1 ||
        qubits.ndim != 1 || !is_int32(&qubits) ||
        !is_complex128(&phases) || phases.ndim != 1) {
        PyErr_SetString(PyExc_ValueError,
                        "apply_phase_table requires writable complex128 state, int32 1D qubits, and complex128 1D phases.");
        goto cleanup;
    }
    const Py_ssize_t dim_s = state.shape[state.ndim - 1];
    if (dim_s < 2 || !power_of_two(dim_s)) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_table state last dim must be a power of two >= 2.");
        goto cleanup;
    }
    const size_t dim = (size_t)dim_s;
    size_t n_qubits = 0;
    while ((((size_t)1u) << n_qubits) < dim) {
        ++n_qubits;
    }
    size_t rows = 1;
    for (int d = 0; d < state.ndim - 1; ++d) {
        if (state.shape[d] < 0) {
            PyErr_SetString(PyExc_ValueError, "apply_phase_table invalid state shape.");
            goto cleanup;
        }
        rows *= (size_t)state.shape[d];
    }
    const size_t k = (size_t)qubits.shape[0];
    if (k < 1u || k > 12u || k > n_qubits ||
        (size_t)phases.shape[0] != (((size_t)1u) << k)) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_table invalid qubit count or phase table length.");
        goto cleanup;
    }
    if (overlap(&state, &phases) || overlap(&state, &qubits)) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_table buffers must not overlap.");
        goto cleanup;
    }
    const int32_t *qb_ptr = (const int32_t *)qubits.buf;
    size_t shifts[12];
    uint64_t seen_mask = 0u;
    for (size_t j = 0; j < k; ++j) {
        const int32_t q = qb_ptr[j];
        if (q < 0 || (size_t)q >= n_qubits) {
            PyErr_SetString(PyExc_ValueError, "apply_phase_table qubit index out of range.");
            goto cleanup;
        }
        uint64_t bit = ((uint64_t)1u) << (unsigned)q;
        if (seen_mask & bit) {
            PyErr_SetString(PyExc_ValueError, "apply_phase_table qubit indices must be unique.");
            goto cleanup;
        }
        seen_mask |= bit;
        shifts[j] = n_qubits - 1u - (size_t)q;
    }

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&state) && finite_buffer(&phases);
    }
    if (finite && rows > 0) {
        Complex *base = (Complex *)state.buf;
        const Complex *pt = (const Complex *)phases.buf;
        /* Check if qubits form a contiguous bit range for ultra-fast shift-mask indexing */
        int contiguous = 1;
        for (size_t j = 1; j < k; ++j) {
            if (shifts[j] + 1u != shifts[j - 1]) {
                contiguous = 0;
                break;
            }
        }
        const size_t low_shift = shifts[k - 1];
        const size_t table_mask = (((size_t)1u) << k) - 1u;
#ifdef _OPENMP
        const int par_rows = should_par_rows(rows, dim, OMP_WIDTH_THRESHOLD);
        #pragma omp parallel for schedule(static) if(par_rows)
#endif
        for (size_t r = 0; r < rows; ++r) {
            Complex *s = base + r * dim;
            if (contiguous) {
#ifdef _OPENMP
                const int par = (!par_rows && dim >= 65536u);
                #pragma omp parallel for schedule(static) if(par)
#endif
                for (size_t i = 0; i < dim; ++i) {
                    const size_t pidx = (i >> low_shift) & table_mask;
                    const double pr = pt[pidx].real, pi = pt[pidx].imag;
                    const double ar = s[i].real, ai = s[i].imag;
                    s[i].real = ar * pr - ai * pi;
                    s[i].imag = ar * pi + ai * pr;
                }
            } else {
#ifdef _OPENMP
                const int par = (!par_rows && dim >= 65536u);
                #pragma omp parallel for schedule(static) if(par)
#endif
                for (size_t i = 0; i < dim; ++i) {
                    size_t pidx = 0;
                    for (size_t j = 0; j < k; ++j) {
                        pidx = (pidx << 1u) | ((i >> shifts[j]) & 1u);
                    }
                    const double pr = pt[pidx].real, pi = pt[pidx].imag;
                    const double ar = s[i].real, ai = s[i].imag;
                    s[i].real = ar * pr - ai * pi;
                    s[i].imag = ar * pi + ai * pr;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "apply_phase_table requires finite state and phase entries.");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;

cleanup:
    if (phases.obj) PyBuffer_Release(&phases);
    if (qubits.obj) PyBuffer_Release(&qubits);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}


static inline void c99_stable_log2cosh(double zr, double zi, double *out_r, double *out_i)
{
    double s = (zr >= 0.0) ? 1.0 : -1.0;
    double szr = s * zr;
    double szi = s * zi;
    double er = exp(-2.0 * szr);
    double ang = -2.0 * szi;
    double ca = cos(ang);
    double sa = sin(ang);
    double vr = 1.0 + er * ca;
    double vi = er * sa;
    *out_r = szr + 0.5 * log1p(er * (er + 2.0 * ca));
    *out_i = szi + atan2(vi, vr);
}

static PyObject *nqs_rbm_local_energy_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *spins_obj, *a_obj, *w_obj, *theta_obj, *l2c_obj;
    PyObject *coeffs_obj, *z_off_obj, *z_idx_obj, *y_off_obj, *y_idx_obj, *f_off_obj, *f_idx_obj, *out_obj;
    PyObject *result = NULL;
    Py_buffer spins = {0}, a_buf = {0}, w_buf = {0}, theta_buf = {0}, l2c_buf = {0};
    Py_buffer coeffs = {0}, z_off = {0}, z_idx = {0}, y_off = {0}, y_idx = {0}, f_off = {0}, f_idx = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOOO",
            &spins_obj, &a_obj, &w_obj, &theta_obj, &l2c_obj,
            &coeffs_obj, &z_off_obj, &z_idx_obj, &y_off_obj, &y_idx_obj,
            &f_off_obj, &f_idx_obj, &out_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(spins_obj, &spins, flags) ||
        PyObject_GetBuffer(a_obj, &a_buf, flags) ||
        PyObject_GetBuffer(w_obj, &w_buf, flags) ||
        PyObject_GetBuffer(theta_obj, &theta_buf, flags) ||
        PyObject_GetBuffer(l2c_obj, &l2c_buf, flags) ||
        PyObject_GetBuffer(coeffs_obj, &coeffs, flags) ||
        PyObject_GetBuffer(z_off_obj, &z_off, flags) ||
        PyObject_GetBuffer(z_idx_obj, &z_idx, flags) ||
        PyObject_GetBuffer(y_off_obj, &y_off, flags) ||
        PyObject_GetBuffer(y_idx_obj, &y_idx, flags) ||
        PyObject_GetBuffer(f_off_obj, &f_off, flags) ||
        PyObject_GetBuffer(f_idx_obj, &f_idx, flags) ||
        PyObject_GetBuffer(out_obj, &out, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_float64(&spins) || !is_complex128(&a_buf) || !is_complex128(&w_buf) ||
        !is_complex128(&theta_buf) || !is_complex128(&l2c_buf) ||
        !is_complex128(&coeffs) || !is_complex128(&out) ||
        spins.ndim != 2 || a_buf.ndim != 1 || w_buf.ndim != 2 ||
        theta_buf.ndim != 2 || l2c_buf.ndim != 2 || coeffs.ndim != 1 || out.ndim != 1 ||
        z_off.ndim != 1 || z_idx.ndim != 1 || y_off.ndim != 1 || y_idx.ndim != 1 ||
        f_off.ndim != 1 || f_idx.ndim != 1 ||
        !is_int32(&z_off) || !is_int32(&z_idx) || !is_int32(&y_off) || !is_int32(&y_idx) ||
        !is_int32(&f_off) || !is_int32(&f_idx)) {
        PyErr_SetString(PyExc_ValueError, "Invalid buffer types or ranks for nqs_rbm_local_energy_batch.");
        goto cleanup;
    }

    Py_ssize_t B = spins.shape[0];
    Py_ssize_t N = spins.shape[1];
    Py_ssize_t H = w_buf.shape[1];
    Py_ssize_t T = coeffs.shape[0];
    if (a_buf.shape[0] != N || w_buf.shape[0] != N ||
        theta_buf.shape[0] != B || theta_buf.shape[1] != H ||
        l2c_buf.shape[0] != B || l2c_buf.shape[1] != H ||
        out.shape[0] != B ||
        z_off.shape[0] != T + 1 || y_off.shape[0] != T + 1 || f_off.shape[0] != T + 1) {
        PyErr_SetString(PyExc_ValueError, "Buffer shape mismatch in nqs_rbm_local_energy_batch.");
        goto cleanup;
    }
    if (overlap(&out, &spins) || overlap(&out, &a_buf) || overlap(&out, &w_buf) ||
        overlap(&out, &theta_buf) || overlap(&out, &l2c_buf) || overlap(&out, &coeffs) ||
        overlap(&out, &z_off) || overlap(&out, &z_idx) ||
        overlap(&out, &y_off) || overlap(&out, &y_idx) ||
        overlap(&out, &f_off) || overlap(&out, &f_idx)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping output buffer in nqs_rbm_local_energy_batch.");
        goto cleanup;
    }

    const double *s_ptr = (const double *)spins.buf;
    const double *a_ptr = (const double *)a_buf.buf;
    const double *w_ptr = (const double *)w_buf.buf;
    const double *th_ptr = (const double *)theta_buf.buf;
    const double *l2_ptr = (const double *)l2c_buf.buf;
    const double *c_ptr = (const double *)coeffs.buf;
    const int32_t *z_o = (const int32_t *)z_off.buf;
    const int32_t *z_i = (const int32_t *)z_idx.buf;
    const int32_t *y_o = (const int32_t *)y_off.buf;
    const int32_t *y_i = (const int32_t *)y_idx.buf;
    const int32_t *f_o = (const int32_t *)f_off.buf;
    const int32_t *f_i = (const int32_t *)f_idx.buf;
    double *out_ptr = (double *)out.buf;

    Py_ssize_t z_len = z_idx.shape[0];
    Py_ssize_t y_len = y_idx.shape[0];
    Py_ssize_t f_len = f_idx.shape[0];
    for (Py_ssize_t t = 0; t < T; t++) {
        if (z_o[t] < 0 || z_o[t + 1] < z_o[t] || z_o[t + 1] > z_len ||
            y_o[t] < 0 || y_o[t + 1] < y_o[t] || y_o[t + 1] > y_len ||
            f_o[t] < 0 || f_o[t + 1] < f_o[t] || f_o[t + 1] > f_len) {
            PyErr_SetString(PyExc_ValueError, "Invalid CSR offsets in nqs_rbm_local_energy_batch.");
            goto cleanup;
        }
    }
    for (Py_ssize_t k = 0; k < z_len; k++) {
        if (z_i[k] < 0 || z_i[k] >= N) {
            PyErr_SetString(PyExc_ValueError, "z_idx out of range.");
            goto cleanup;
        }
    }
    for (Py_ssize_t k = 0; k < y_len; k++) {
        if (y_i[k] < 0 || y_i[k] >= N) {
            PyErr_SetString(PyExc_ValueError, "y_idx out of range.");
            goto cleanup;
        }
    }
    for (Py_ssize_t k = 0; k < f_len; k++) {
        if (f_i[k] < 0 || f_i[k] >= N) {
            PyErr_SetString(PyExc_ValueError, "f_idx out of range.");
            goto cleanup;
        }
    }

    int finite = 1;
    Py_BEGIN_ALLOW_THREADS
    finite = finite_double_buffer(&spins) &&
             finite_buffer(&a_buf) &&
             finite_buffer(&w_buf) &&
             finite_buffer(&theta_buf) &&
             finite_buffer(&l2c_buf) &&
             finite_buffer(&coeffs);
    if (finite) {
    Py_ssize_t b_idx;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (B >= 16)
#endif
    for (b_idx = 0; b_idx < B; b_idx++) {
        const double *sb = s_ptr + b_idx * N;
        const double *thb = th_ptr + b_idx * (2 * H);
        const double *l2b = l2_ptr + b_idx * (2 * H);
        double acc_r = 0.0;
        double acc_i = 0.0;

        for (Py_ssize_t t = 0; t < T; t++) {
            double me_r = c_ptr[2 * t];
            double me_i = c_ptr[2 * t + 1];
            for (int32_t k = z_o[t]; k < z_o[t + 1]; k++) {
                double sq = sb[z_i[k]];
                me_r *= sq;
                me_i *= sq;
            }
            for (int32_t k = y_o[t]; k < y_o[t + 1]; k++) {
                double sq = sb[y_i[k]];
                /* Multiply by (-i * sq): (mr + i mi) * (-i * sq) = (mi * sq) + i * (-mr * sq) */
                double nr = me_i * sq;
                double ni = -me_r * sq;
                me_r = nr;
                me_i = ni;
            }

            int32_t fs = f_o[t];
            int32_t fe = f_o[t + 1];
            if (fs == fe) {
                acc_r += me_r;
                acc_i += me_i;
            } else {
                double lr_r = 0.0;
                double lr_i = 0.0;
                for (int32_t k = fs; k < fe; k++) {
                    int32_t q = f_i[k];
                    double sq2 = -2.0 * sb[q];
                    lr_r += sq2 * a_ptr[2 * q];
                    lr_i += sq2 * a_ptr[2 * q + 1];
                }
                for (Py_ssize_t h = 0; h < H; h++) {
                    double dtr = 0.0;
                    double dti = 0.0;
                    for (int32_t k = fs; k < fe; k++) {
                        int32_t q = f_i[k];
                        double sq2 = -2.0 * sb[q];
                        const double *wq = w_ptr + (q * H + h) * 2;
                        dtr += sq2 * wq[0];
                        dti += sq2 * wq[1];
                    }
                    double n_l2r, n_l2i;
                    c99_stable_log2cosh(thb[2 * h] + dtr, thb[2 * h + 1] + dti, &n_l2r, &n_l2i);
                    lr_r += n_l2r - l2b[2 * h];
                    lr_i += n_l2i - l2b[2 * h + 1];
                }
                if (lr_r > 700.0) {
                    lr_r = 700.0;
                } else if (lr_r < -700.0) {
                    lr_r = -700.0;
                }
                double amp = exp(lr_r);
                double rr = amp * cos(lr_i);
                double ri = amp * sin(lr_i);
                acc_r += me_r * rr - me_i * ri;
                acc_i += me_r * ri + me_i * rr;
            }
        }
        out_ptr[2 * b_idx] = acc_r;
        out_ptr[2 * b_idx + 1] = acc_i;
    }
    }
    Py_END_ALLOW_THREADS

    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "nqs_rbm_local_energy_batch requires finite input buffers.");
        goto cleanup;
    }

    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (f_idx.obj) PyBuffer_Release(&f_idx);
    if (f_off.obj) PyBuffer_Release(&f_off);
    if (y_idx.obj) PyBuffer_Release(&y_idx);
    if (y_off.obj) PyBuffer_Release(&y_off);
    if (z_idx.obj) PyBuffer_Release(&z_idx);
    if (z_off.obj) PyBuffer_Release(&z_off);
    if (coeffs.obj) PyBuffer_Release(&coeffs);
    if (l2c_buf.obj) PyBuffer_Release(&l2c_buf);
    if (theta_buf.obj) PyBuffer_Release(&theta_buf);
    if (w_buf.obj) PyBuffer_Release(&w_buf);
    if (a_buf.obj) PyBuffer_Release(&a_buf);
    if (spins.obj) PyBuffer_Release(&spins);
    return result;
}


static int cmp_double_asc(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static PyObject *shadow_pauli_expectation_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *bases_obj, *outcomes_obj, *p_off_obj, *p_q_obj, *p_ax_obj, *out_val_obj, *out_err_obj;
    Py_ssize_t num_groups = 1;
    int raw = 0;
    PyObject *result = NULL;
    Py_buffer bases = {0}, outcomes = {0}, p_off = {0}, p_q = {0}, p_ax = {0}, out_val = {0}, out_err = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(
            args, "OOOOOnOO|p",
            &bases_obj, &outcomes_obj, &p_off_obj, &p_q_obj, &p_ax_obj,
            &num_groups, &out_val_obj, &out_err_obj, &raw)) {
        return NULL;
    }
    if (num_groups < 1) {
        PyErr_SetString(PyExc_ValueError, "num_groups must be >= 1.");
        return NULL;
    }
    if (PyObject_GetBuffer(bases_obj, &bases, flags) ||
        PyObject_GetBuffer(outcomes_obj, &outcomes, flags) ||
        PyObject_GetBuffer(p_off_obj, &p_off, flags) ||
        PyObject_GetBuffer(p_q_obj, &p_q, flags) ||
        PyObject_GetBuffer(p_ax_obj, &p_ax, flags) ||
        PyObject_GetBuffer(out_val_obj, &out_val, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(out_err_obj, &out_err, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (bases.ndim != 2 || outcomes.ndim != 2 ||
        !is_int8(&bases) || !is_int8(&outcomes) ||
        p_off.ndim != 1 || p_q.ndim != 1 || p_ax.ndim != 1 ||
        !is_int32(&p_off) || !is_int32(&p_q) || !is_int8(&p_ax) ||
        !is_float64(&out_val) || !is_float64(&out_err) ||
        out_val.ndim != 1 || out_err.ndim != 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid buffer types/ranks for shadow_pauli_expectation_batch.");
        goto cleanup;
    }

    Py_ssize_t S = bases.shape[0];
    Py_ssize_t N = bases.shape[1];
    Py_ssize_t M = out_val.shape[0];
    if (outcomes.shape[0] != S || outcomes.shape[1] != N ||
        p_off.shape[0] != M + 1 || out_err.shape[0] != M ||
        p_q.shape[0] != p_ax.shape[0] || S < 1) {
        PyErr_SetString(PyExc_ValueError, "Buffer shape mismatch in shadow_pauli_expectation_batch.");
        goto cleanup;
    }
    if (overlap(&out_val, &out_err) ||
        overlap(&out_val, &bases) || overlap(&out_val, &outcomes) ||
        overlap(&out_val, &p_off) || overlap(&out_val, &p_q) || overlap(&out_val, &p_ax) ||
        overlap(&out_err, &bases) || overlap(&out_err, &outcomes) ||
        overlap(&out_err, &p_off) || overlap(&out_err, &p_q) || overlap(&out_err, &p_ax)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping buffers in shadow_pauli_expectation_batch.");
        goto cleanup;
    }

    const int8_t *b_ptr = (const int8_t *)bases.buf;
    const int8_t *o_ptr = (const int8_t *)outcomes.buf;
    const int32_t *off_ptr = (const int32_t *)p_off.buf;
    const int32_t *q_ptr = (const int32_t *)p_q.buf;
    const int8_t *ax_ptr = (const int8_t *)p_ax.buf;
    double *v_out = (double *)out_val.buf;
    double *e_out = (double *)out_err.buf;

    Py_ssize_t nnz = p_q.shape[0];
    for (Py_ssize_t m = 0; m < M; m++) {
        if (off_ptr[m] < 0 || off_ptr[m + 1] < off_ptr[m] || off_ptr[m + 1] > nnz) {
            PyErr_SetString(PyExc_ValueError, "Invalid CSR offsets in shadow_pauli_expectation_batch.");
            goto cleanup;
        }
    }
    for (Py_ssize_t k = 0; k < nnz; k++) {
        if (q_ptr[k] < 0 || q_ptr[k] >= N) {
            PyErr_SetString(PyExc_ValueError, "Pauli qubit index out of range.");
            goto cleanup;
        }
    }
    for (Py_ssize_t m = 0; m < M; m++) {
        const int32_t s_idx = off_ptr[m];
        const int32_t e_idx = off_ptr[m + 1];
        if (N <= 64) {
            uint64_t seen = 0ULL;
            for (int32_t k = s_idx; k < e_idx; k++) {
                const uint64_t bit = 1ULL << (unsigned)q_ptr[k];
                if (seen & bit) {
                    PyErr_SetString(PyExc_ValueError,
                                    "Duplicate qubit index within a Pauli term in shadow_pauli_expectation_batch.");
                    goto cleanup;
                }
                seen |= bit;
            }
        } else {
            for (int32_t a = s_idx; a < e_idx; a++) {
                const int32_t qa = q_ptr[a];
                for (int32_t b = a + 1; b < e_idx; b++) {
                    if (q_ptr[b] == qa) {
                        PyErr_SetString(PyExc_ValueError,
                                        "Duplicate qubit index within a Pauli term in shadow_pauli_expectation_batch.");
                        goto cleanup;
                    }
                }
            }
        }
    }

    Py_ssize_t K = (num_groups > S) ? S : num_groups;
    int shadow_oom = 0;
    int shadow_overflow = 0;

    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t m;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (M >= 8)
#endif
    for (m = 0; m < M; m++) {
        int32_t st = off_ptr[m];
        int32_t en = off_ptr[m + 1];
        int32_t w = en - st;
        if (w == 0) {
            v_out[m] = 1.0;
            e_out[m] = 0.0;
            continue;
        }
        if (K == 1) {
            double u_sum = 0.0;
            double u_sum2 = 0.0;
            for (Py_ssize_t s = 0; s < S; s++) {
                const int8_t *bs = b_ptr + s * N;
                const int8_t *os = o_ptr + s * N;
                int matched = 1;
                int parity = 0;
                for (int32_t k = st; k < en; k++) {
                    int32_t q = q_ptr[k];
                    if (bs[q] != ax_ptr[k]) {
                        matched = 0;
                        break;
                    }
                    parity ^= (os[q] & 1);
                }
                if (matched) {
                    u_sum += parity ? -1.0 : 1.0;
                    u_sum2 += 1.0;
                }
            }
            double u_mean = u_sum / (double)S;
            double u_var = (S > 1) ? ((u_sum2 - (double)S * u_mean * u_mean) / (double)(S - 1)) : 0.0;
            if (u_var < 0.0) u_var = 0.0;
            v_out[m] = u_mean;
            e_out[m] = sqrt(u_var / (double)S);
        } else {
            double g_means_stack[64];
            double *g_means = (K <= 64) ? g_means_stack : (double *)malloc((size_t)K * sizeof(double));
            if (g_means != NULL) {
                double tot_u_sum = 0.0;
                double tot_u_sum2 = 0.0;
                for (Py_ssize_t g = 0; g < K; g++) {
                    Py_ssize_t s0 = (g * S) / K;
                    Py_ssize_t s1 = ((g + 1) * S) / K;
                    Py_ssize_t cnt = s1 - s0;
                    double g_u_sum = 0.0;
                    for (Py_ssize_t s = s0; s < s1; s++) {
                        const int8_t *bs = b_ptr + s * N;
                        const int8_t *os = o_ptr + s * N;
                        int matched = 1;
                        int parity = 0;
                        for (int32_t k = st; k < en; k++) {
                            int32_t q = q_ptr[k];
                            if (bs[q] != ax_ptr[k]) {
                                matched = 0;
                                break;
                            }
                            parity ^= (os[q] & 1);
                        }
                        if (matched) {
                            double u = parity ? -1.0 : 1.0;
                            g_u_sum += u;
                            tot_u_sum += u;
                            tot_u_sum2 += 1.0;
                        }
                    }
                    g_means[g] = (cnt > 0) ? (g_u_sum / (double)cnt) : 0.0;
                }
                qsort(g_means, (size_t)K, sizeof(double), cmp_double_asc);
                double u_med = (K & 1) ? g_means[K / 2] : 0.5 * (g_means[K / 2 - 1] + g_means[K / 2]);
                v_out[m] = u_med;
                double u_mean = tot_u_sum / (double)S;
                double u_var = (S > 1) ? ((tot_u_sum2 - (double)S * u_mean * u_mean) / (double)(S - 1)) : 0.0;
                if (u_var < 0.0) u_var = 0.0;
                e_out[m] = sqrt(u_var / (double)S);
                if (g_means != g_means_stack) free(g_means);
            } else {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                shadow_oom = 1;
                v_out[m] = 0.0;
                e_out[m] = 0.0;
            }
        }
        /* Scale the actual statistics, not an independently overflowing 3^w.
           Raw mode lets the Python caller also incorporate observable coefficients. */
        if (!raw && (v_out[m] != 0.0 || e_out[m] != 0.0)) {
            for (int32_t k = 0; k < w; k++) {
                v_out[m] *= 3.0;
                e_out[m] *= 3.0;
                if (!isfinite(v_out[m]) || !isfinite(e_out[m])) {
#ifdef _OPENMP
                    #pragma omp atomic write
#endif
                    shadow_overflow = 1;
                    break;
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (shadow_oom) {
        PyErr_NoMemory();
        goto cleanup;
    }
    if (shadow_overflow) {
        PyErr_SetString(PyExc_ValueError, "Shadow estimate or standard error exceeds finite precision.");
        goto cleanup;
    }

    result = Py_None;
    Py_INCREF(result);
cleanup:
    if (out_err.obj) PyBuffer_Release(&out_err);
    if (out_val.obj) PyBuffer_Release(&out_val);
    if (p_ax.obj) PyBuffer_Release(&p_ax);
    if (p_q.obj) PyBuffer_Release(&p_q);
    if (p_off.obj) PyBuffer_Release(&p_off);
    if (outcomes.obj) PyBuffer_Release(&outcomes);
    if (bases.obj) PyBuffer_Release(&bases);
    return result;
}



#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET inline void avx512_sincos_pd(
    __m512d x, __m512d *out_sin, __m512d *out_cos
)
{
    const __m512d abs_x = _mm512_abs_pd(x);
    if (__builtin_expect(_mm512_cmp_pd_mask(abs_x, _mm512_set1_pd(1048576.0), _CMP_GE_OQ) != 0, 0)) {
        double xv[8], sv[8], cv[8];
        _mm512_storeu_pd(xv, x);
        for (int i = 0; i < 8; i++) {
            sv[i] = sin(xv[i]);
            cv[i] = cos(xv[i]);
        }
        *out_sin = _mm512_loadu_pd(sv);
        *out_cos = _mm512_loadu_pd(cv);
        return;
    }
    const __m512d inv_pio2 = _mm512_set1_pd(0.636619772367581343075535053490057448);
    const __m512d pio2_1 = _mm512_set1_pd(1.57079632673412561417e+00);
    const __m512d pio2_2 = _mm512_set1_pd(6.07710050650619224932e-11);
    const __m512d pio2_3 = _mm512_set1_pd(2.02226624879595063154e-21);

    __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_pio2),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(k, pio2_1, x);
    r = _mm512_fnmadd_pd(k, pio2_2, r);
    r = _mm512_fnmadd_pd(k, pio2_3, r);
    __m512d r2 = _mm512_mul_pd(r, r);

    __m512d sp = _mm512_set1_pd(-1.0 / 1307674368000.0);
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(1.0 / 6227020800.0));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.0 / 39916800.0));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(1.0 / 362880.0));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.0 / 5040.0));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(1.0 / 120.0));
    sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.0 / 6.0));
    sp = _mm512_fmadd_pd(_mm512_mul_pd(r, r2), sp, r);

    __m512d cp = _mm512_set1_pd(1.0 / 20922789888000.0);
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-1.0 / 87178291200.0));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(1.0 / 479001600.0));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-1.0 / 3628800.0));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(1.0 / 40320.0));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-1.0 / 720.0));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(1.0 / 24.0));
    cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-0.5));
    cp = _mm512_fmadd_pd(r2, cp, _mm512_set1_pd(1.0));

    __m512i ki = _mm512_cvtpd_epi64(k);
    __mmask8 m_swap = _mm512_test_epi64_mask(ki, _mm512_set1_epi64(1));
    __mmask8 m_neg_s = _mm512_test_epi64_mask(ki, _mm512_set1_epi64(2));
    __mmask8 m_neg_c = _mm512_test_epi64_mask(_mm512_add_epi64(ki, _mm512_set1_epi64(1)),
                                              _mm512_set1_epi64(2));
    __m512d s_res = _mm512_mask_mov_pd(sp, m_swap, cp);
    __m512d c_res = _mm512_mask_mov_pd(cp, m_swap, sp);
    const __m512d neg_zero = _mm512_set1_pd(-0.0);
    *out_sin = _mm512_mask_xor_pd(s_res, m_neg_s, s_res, neg_zero);
    *out_cos = _mm512_mask_xor_pd(c_res, m_neg_c, c_res, neg_zero);
}

static OPENQML_AVX512_TARGET inline void avx512_cphase_apply_8(
    double *psi8, __m512d cr8, __m512d ci8
)
{
    /* cr8 = [c0,c1,c2,c3,c4,c5,c6,c7], ci8 = [s0,s1,s2,s3,s4,s5,s6,s7]
     * Permute into two complex128 ZMMs matching psi[0..3] and psi[4..7]. */
    const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    const __m512i dup_re_lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i dup_re_hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
    const __m512d sign_re = _mm512_set_pd(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
    (void)idx_lo; (void)idx_hi;
    __m512d cr_lo = _mm512_permutexvar_pd(dup_re_lo, cr8);
    __m512d ci_lo = _mm512_mul_pd(_mm512_permutexvar_pd(dup_re_lo, ci8), sign_re);
    __m512d cr_hi = _mm512_permutexvar_pd(dup_re_hi, cr8);
    __m512d ci_hi = _mm512_mul_pd(_mm512_permutexvar_pd(dup_re_hi, ci8), sign_re);

    __m512d a0 = _mm512_loadu_pd(psi8);
    __m512d a1 = _mm512_loadu_pd(psi8 + 8);
    __m512d a0s = _mm512_permute_pd(a0, 0x55);
    __m512d a1s = _mm512_permute_pd(a1, 0x55);
    _mm512_storeu_pd(psi8, _mm512_fmadd_pd(a0, cr_lo, _mm512_mul_pd(a0s, ci_lo)));
    _mm512_storeu_pd(psi8 + 8, _mm512_fmadd_pd(a1, cr_hi, _mm512_mul_pd(a1s, ci_hi)));
}

static OPENQML_AVX512_TARGET void avx512_qaoa_cost_phase(
    double *psi, const double *c_ptr, Py_ssize_t dim, double gamma
)
{
    const __m512d vng = _mm512_set1_pd(-gamma);
    Py_ssize_t n_vec = dim & ~((Py_ssize_t)7);
    Py_ssize_t idx;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (dim >= 4096)
#endif
    for (idx = 0; idx < n_vec; idx += 8) {
        __m512d ang = _mm512_mul_pd(vng, _mm512_loadu_pd(c_ptr + idx));
        __m512d s8, c8;
        avx512_sincos_pd(ang, &s8, &c8);
        avx512_cphase_apply_8(psi + 2 * idx, c8, s8);
    }
    for (idx = n_vec; idx < dim; idx++) {
        double ang = -gamma * c_ptr[idx];
        double cr = cos(ang), ci = sin(ang);
        double ar = psi[2 * idx], ai = psi[2 * idx + 1];
        psi[2 * idx] = ar * cr - ai * ci;
        psi[2 * idx + 1] = ar * ci + ai * cr;
    }
}

static OPENQML_AVX512_TARGET void avx512_qaoa_x_mixer(
    double *psi, Py_ssize_t dim, int n_qubits, double cb, double sb
)
{
    const __m512d vcb = _mm512_set1_pd(cb);
    /* -i * sb * (r + i*im) = (+sb * im, -sb * r) => sw(z) * (+sb, -sb) */
    const __m512d vsb = _mm512_set_pd(-sb, sb, -sb, sb, -sb, sb, -sb, sb);
    const int q_l1 = (n_qubits < 10) ? n_qubits : 10;
    const Py_ssize_t blk_dim = (Py_ssize_t)1 << q_l1;
    const Py_ssize_t n_l1_blocks = dim / blk_dim;

    /* Stage 1: L1-resident cache-blocked inner qubits q = 0 .. q_l1 - 1 */
    Py_ssize_t b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (dim >= 4096 && n_l1_blocks >= 4)
#endif
    for (b = 0; b < n_l1_blocks; b++) {
        double *ptr = psi + 2 * b * blk_dim;
        if (q_l1 >= 1 && blk_dim >= 4) {
            for (Py_ssize_t i = 0; i < blk_dim; i += 4) {
                __m512d v = _mm512_loadu_pd(ptr + 2 * i);
                __m512d p = _mm512_shuffle_f64x2(v, v, 0xB1);
                __m512d ps = _mm512_permute_pd(p, 0x55);
                _mm512_storeu_pd(ptr + 2 * i, _mm512_fmadd_pd(v, vcb, _mm512_mul_pd(ps, vsb)));
            }
        } else if (q_l1 >= 1) {
            for (Py_ssize_t i = 0; i < blk_dim; i += 2) {
                double r0 = ptr[2 * i], im0 = ptr[2 * i + 1];
                double r1 = ptr[2 * i + 2], im1 = ptr[2 * i + 3];
                ptr[2 * i] = cb * r0 + sb * im1;
                ptr[2 * i + 1] = cb * im0 - sb * r1;
                ptr[2 * i + 2] = cb * r1 + sb * im0;
                ptr[2 * i + 3] = cb * im1 - sb * r0;
            }
        }
        if (q_l1 >= 2) {
            for (Py_ssize_t i = 0; i < blk_dim; i += 4) {
                __m512d v = _mm512_loadu_pd(ptr + 2 * i);
                __m512d p = _mm512_shuffle_f64x2(v, v, 0x4E);
                __m512d ps = _mm512_permute_pd(p, 0x55);
                _mm512_storeu_pd(ptr + 2 * i, _mm512_fmadd_pd(v, vcb, _mm512_mul_pd(ps, vsb)));
            }
        }
        for (int q = 2; q < q_l1; q++) {
            Py_ssize_t stride = (Py_ssize_t)1 << q;
            Py_ssize_t step = stride << 1;
            for (Py_ssize_t i = 0; i < blk_dim; i += step) {
                double *p0 = ptr + 2 * i;
                double *p1 = p0 + 2 * stride;
                for (Py_ssize_t j = 0; j < stride; j += 4) {
                    __m512d v0 = _mm512_loadu_pd(p0 + 2 * j);
                    __m512d v1 = _mm512_loadu_pd(p1 + 2 * j);
                    __m512d s0 = _mm512_permute_pd(v0, 0x55);
                    __m512d s1 = _mm512_permute_pd(v1, 0x55);
                    _mm512_storeu_pd(p0 + 2 * j, _mm512_fmadd_pd(v0, vcb, _mm512_mul_pd(s1, vsb)));
                    _mm512_storeu_pd(p1 + 2 * j, _mm512_fmadd_pd(v1, vcb, _mm512_mul_pd(s0, vsb)));
                }
            }
        }
    }

    /* Stage 2: Outer qubits q = q_l1 .. n_qubits - 1 */
    for (int q = q_l1; q < n_qubits; q++) {
        Py_ssize_t stride = (Py_ssize_t)1 << q;
        Py_ssize_t step = stride << 1;
        Py_ssize_t num_blks = dim / step;
        if (num_blks >= 4) {
            Py_ssize_t blk;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (dim >= 4096)
#endif
            for (blk = 0; blk < num_blks; blk++) {
                double *p0 = psi + 2 * blk * step;
                double *p1 = p0 + 2 * stride;
                for (Py_ssize_t j = 0; j < stride; j += 4) {
                    __m512d v0 = _mm512_loadu_pd(p0 + 2 * j);
                    __m512d v1 = _mm512_loadu_pd(p1 + 2 * j);
                    __m512d s0 = _mm512_permute_pd(v0, 0x55);
                    __m512d s1 = _mm512_permute_pd(v1, 0x55);
                    _mm512_storeu_pd(p0 + 2 * j, _mm512_fmadd_pd(v0, vcb, _mm512_mul_pd(s1, vsb)));
                    _mm512_storeu_pd(p1 + 2 * j, _mm512_fmadd_pd(v1, vcb, _mm512_mul_pd(s0, vsb)));
                }
            }
        } else {
            for (Py_ssize_t blk = 0; blk < num_blks; blk++) {
                double *p0 = psi + 2 * blk * step;
                double *p1 = p0 + 2 * stride;
                Py_ssize_t j;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if (stride >= 2048)
#endif
                for (j = 0; j < stride; j += 4) {
                    __m512d v0 = _mm512_loadu_pd(p0 + 2 * j);
                    __m512d v1 = _mm512_loadu_pd(p1 + 2 * j);
                    __m512d s0 = _mm512_permute_pd(v0, 0x55);
                    __m512d s1 = _mm512_permute_pd(v1, 0x55);
                    _mm512_storeu_pd(p0 + 2 * j, _mm512_fmadd_pd(v0, vcb, _mm512_mul_pd(s1, vsb)));
                    _mm512_storeu_pd(p1 + 2 * j, _mm512_fmadd_pd(v1, vcb, _mm512_mul_pd(s0, vsb)));
                }
            }
        }
    }
}

static OPENQML_AVX512_TARGET double avx512_qaoa_adjoint_x_uncompute(
    double *psi, double *lam, Py_ssize_t dim, int n_qubits, double cb, double sb, int do_x_uncompute
)
{
    const __m512d vcb = _mm512_set1_pd(cb);
    /* Adjoint U_X^dag: (+i*sb)*(r + i*im) = (-sb*im, +sb*r) => sw(z) * (-sb, +sb) */
    const __m512d vsb_adj = _mm512_set_pd(sb, -sb, sb, -sb, sb, -sb, sb, -sb);
    /* Im(<lam|X|psi>) per lane pair: lr * pi_other - li * pr_other = dot(lam, sw(psi_other) * (+1, -1)) */
    const __m512d sign_im = _mm512_set_pd(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
    double gb_total = 0.0;
    const int q_l1 = (n_qubits < 9) ? n_qubits : 9; /* 512 complex * 2 vectors = 16 KB L1 */
    const Py_ssize_t blk_dim = (Py_ssize_t)1 << q_l1;
    const Py_ssize_t n_l1_blocks = dim / blk_dim;

    /* Stage 1: L1-resident inner qubits q = 0 .. q_l1 - 1 */
    Py_ssize_t b;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:gb_total) schedule(static) if (dim >= 4096 && n_l1_blocks >= 4)
#endif
    for (b = 0; b < n_l1_blocks; b++) {
        double *pp = psi + 2 * b * blk_dim;
        double *lp = lam + 2 * b * blk_dim;
        __m512d vgb = _mm512_setzero_pd();
        if (q_l1 >= 1 && blk_dim >= 4) {
            for (Py_ssize_t i = 0; i < blk_dim; i += 4) {
                __m512d vp = _mm512_loadu_pd(pp + 2 * i);
                __m512d vl = _mm512_loadu_pd(lp + 2 * i);
                __m512d pp_x = _mm512_shuffle_f64x2(vp, vp, 0xB1);
                __m512d pp_xs = _mm512_permute_pd(pp_x, 0x55);
                vgb = _mm512_fmadd_pd(vl, _mm512_mul_pd(pp_xs, sign_im), vgb);
                if (do_x_uncompute) {
                    __m512d lp_x = _mm512_shuffle_f64x2(vl, vl, 0xB1);
                    __m512d lp_xs = _mm512_permute_pd(lp_x, 0x55);
                    _mm512_storeu_pd(pp + 2 * i, _mm512_fmadd_pd(vp, vcb, _mm512_mul_pd(pp_xs, vsb_adj)));
                    _mm512_storeu_pd(lp + 2 * i, _mm512_fmadd_pd(vl, vcb, _mm512_mul_pd(lp_xs, vsb_adj)));
                }
            }
        } else if (q_l1 >= 1) {
            for (Py_ssize_t i = 0; i < blk_dim; i += 2) {
                double pr0 = pp[2 * i], pi0 = pp[2 * i + 1], pr1 = pp[2 * i + 2], pi1 = pp[2 * i + 3];
                double lr0 = lp[2 * i], li0 = lp[2 * i + 1], lr1 = lp[2 * i + 2], li1 = lp[2 * i + 3];
                gb_total += (lr0 * pi1 - li0 * pr1) + (lr1 * pi0 - li1 * pr0);
                if (do_x_uncompute) {
                    pp[2 * i] = cb * pr0 - sb * pi1; pp[2 * i + 1] = cb * pi0 + sb * pr1;
                    pp[2 * i + 2] = cb * pr1 - sb * pi0; pp[2 * i + 3] = cb * pi1 + sb * pr0;
                    lp[2 * i] = cb * lr0 - sb * li1; lp[2 * i + 1] = cb * li0 + sb * lr1;
                    lp[2 * i + 2] = cb * lr1 - sb * li0; lp[2 * i + 3] = cb * li1 + sb * lr0;
                }
            }
        }
        if (q_l1 >= 2) {
            for (Py_ssize_t i = 0; i < blk_dim; i += 4) {
                __m512d vp = _mm512_loadu_pd(pp + 2 * i);
                __m512d vl = _mm512_loadu_pd(lp + 2 * i);
                __m512d pp_x = _mm512_shuffle_f64x2(vp, vp, 0x4E);
                __m512d pp_xs = _mm512_permute_pd(pp_x, 0x55);
                vgb = _mm512_fmadd_pd(vl, _mm512_mul_pd(pp_xs, sign_im), vgb);
                if (do_x_uncompute) {
                    __m512d lp_x = _mm512_shuffle_f64x2(vl, vl, 0x4E);
                    __m512d lp_xs = _mm512_permute_pd(lp_x, 0x55);
                    _mm512_storeu_pd(pp + 2 * i, _mm512_fmadd_pd(vp, vcb, _mm512_mul_pd(pp_xs, vsb_adj)));
                    _mm512_storeu_pd(lp + 2 * i, _mm512_fmadd_pd(vl, vcb, _mm512_mul_pd(lp_xs, vsb_adj)));
                }
            }
        }
        for (int q = 2; q < q_l1; q++) {
            Py_ssize_t stride = (Py_ssize_t)1 << q;
            Py_ssize_t step = stride << 1;
            for (Py_ssize_t i = 0; i < blk_dim; i += step) {
                double *p0 = pp + 2 * i, *p1 = p0 + 2 * stride;
                double *l0 = lp + 2 * i, *l1 = l0 + 2 * stride;
                for (Py_ssize_t j = 0; j < stride; j += 4) {
                    __m512d vp0 = _mm512_loadu_pd(p0 + 2 * j);
                    __m512d vp1 = _mm512_loadu_pd(p1 + 2 * j);
                    __m512d vl0 = _mm512_loadu_pd(l0 + 2 * j);
                    __m512d vl1 = _mm512_loadu_pd(l1 + 2 * j);
                    __m512d sp0 = _mm512_permute_pd(vp0, 0x55);
                    __m512d sp1 = _mm512_permute_pd(vp1, 0x55);
                    vgb = _mm512_fmadd_pd(vl0, _mm512_mul_pd(sp1, sign_im), vgb);
                    vgb = _mm512_fmadd_pd(vl1, _mm512_mul_pd(sp0, sign_im), vgb);
                    if (do_x_uncompute) {
                        __m512d sl0 = _mm512_permute_pd(vl0, 0x55);
                        __m512d sl1 = _mm512_permute_pd(vl1, 0x55);
                        _mm512_storeu_pd(p0 + 2 * j, _mm512_fmadd_pd(vp0, vcb, _mm512_mul_pd(sp1, vsb_adj)));
                        _mm512_storeu_pd(p1 + 2 * j, _mm512_fmadd_pd(vp1, vcb, _mm512_mul_pd(sp0, vsb_adj)));
                        _mm512_storeu_pd(l0 + 2 * j, _mm512_fmadd_pd(vl0, vcb, _mm512_mul_pd(sl1, vsb_adj)));
                        _mm512_storeu_pd(l1 + 2 * j, _mm512_fmadd_pd(vl1, vcb, _mm512_mul_pd(sl0, vsb_adj)));
                    }
                }
            }
        }
        gb_total += _mm512_reduce_add_pd(vgb);
    }

    /* Stage 2: Outer qubits q = q_l1 .. n_qubits - 1 */
    for (int q = q_l1; q < n_qubits; q++) {
        Py_ssize_t stride = (Py_ssize_t)1 << q;
        Py_ssize_t step = stride << 1;
        Py_ssize_t num_blks = dim / step;
        double gb_q = 0.0;
        Py_ssize_t blk;
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:gb_q) schedule(static) if (dim >= 4096 && num_blks >= 4)
#endif
        for (blk = 0; blk < num_blks; blk++) {
            double *p0 = psi + 2 * blk * step, *p1 = p0 + 2 * stride;
            double *l0 = lam + 2 * blk * step, *l1 = l0 + 2 * stride;
            __m512d vgb = _mm512_setzero_pd();
            for (Py_ssize_t j = 0; j < stride; j += 4) {
                __m512d vp0 = _mm512_loadu_pd(p0 + 2 * j);
                __m512d vp1 = _mm512_loadu_pd(p1 + 2 * j);
                __m512d vl0 = _mm512_loadu_pd(l0 + 2 * j);
                __m512d vl1 = _mm512_loadu_pd(l1 + 2 * j);
                __m512d sp0 = _mm512_permute_pd(vp0, 0x55);
                __m512d sp1 = _mm512_permute_pd(vp1, 0x55);
                vgb = _mm512_fmadd_pd(vl0, _mm512_mul_pd(sp1, sign_im), vgb);
                vgb = _mm512_fmadd_pd(vl1, _mm512_mul_pd(sp0, sign_im), vgb);
                if (do_x_uncompute) {
                    __m512d sl0 = _mm512_permute_pd(vl0, 0x55);
                    __m512d sl1 = _mm512_permute_pd(vl1, 0x55);
                    _mm512_storeu_pd(p0 + 2 * j, _mm512_fmadd_pd(vp0, vcb, _mm512_mul_pd(sp1, vsb_adj)));
                    _mm512_storeu_pd(p1 + 2 * j, _mm512_fmadd_pd(vp1, vcb, _mm512_mul_pd(sp0, vsb_adj)));
                    _mm512_storeu_pd(l0 + 2 * j, _mm512_fmadd_pd(vl0, vcb, _mm512_mul_pd(sl1, vsb_adj)));
                    _mm512_storeu_pd(l1 + 2 * j, _mm512_fmadd_pd(vl1, vcb, _mm512_mul_pd(sl0, vsb_adj)));
                }
            }
            gb_q += _mm512_reduce_add_pd(vgb);
        }
        gb_total += gb_q;
    }
    return gb_total;
}

static OPENQML_AVX512_TARGET double avx512_qaoa_adjoint_c_uncompute(
    double *psi, double *lam, const double *c_ptr, Py_ssize_t dim, double gamma, int do_c_uncompute
)
{
    const __m512d vg = _mm512_set1_pd(gamma);
    const __m512i dup_lo = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    const __m512i dup_hi = _mm512_setr_epi64(4, 4, 5, 5, 6, 6, 7, 7);
    const __m512d sign_im = _mm512_set_pd(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0);
    Py_ssize_t n_vec = dim & ~((Py_ssize_t)7);
    double gg_sum = 0.0;
    Py_ssize_t idx;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:gg_sum) schedule(static) if (dim >= 4096)
#endif
    for (idx = 0; idx < n_vec; idx += 8) {
        __m512d vc8 = _mm512_loadu_pd(c_ptr + idx);
        __m512d vc_lo = _mm512_permutexvar_pd(dup_lo, vc8);
        __m512d vc_hi = _mm512_permutexvar_pd(dup_hi, vc8);
        __m512d p0 = _mm512_loadu_pd(psi + 2 * idx);
        __m512d p1 = _mm512_loadu_pd(psi + 2 * idx + 8);
        __m512d l0 = _mm512_loadu_pd(lam + 2 * idx);
        __m512d l1 = _mm512_loadu_pd(lam + 2 * idx + 8);
        __m512d p0s = _mm512_permute_pd(p0, 0x55);
        __m512d p1s = _mm512_permute_pd(p1, 0x55);
        __m512d vgg = _mm512_mul_pd(vc_lo, _mm512_mul_pd(l0, _mm512_mul_pd(p0s, sign_im)));
        vgg = _mm512_fmadd_pd(vc_hi, _mm512_mul_pd(l1, _mm512_mul_pd(p1s, sign_im)), vgg);
        gg_sum += _mm512_reduce_add_pd(vgg);
        if (do_c_uncompute) {
            __m512d ang = _mm512_mul_pd(vg, vc8);
            __m512d s8, c8;
            avx512_sincos_pd(ang, &s8, &c8);
            avx512_cphase_apply_8(psi + 2 * idx, c8, s8);
            avx512_cphase_apply_8(lam + 2 * idx, c8, s8);
        }
    }
    for (idx = n_vec; idx < dim; idx++) {
        double c = c_ptr[idx];
        double pr = psi[2 * idx], pi = psi[2 * idx + 1];
        double lr = lam[2 * idx], li = lam[2 * idx + 1];
        gg_sum += c * (lr * pi - li * pr);
        if (do_c_uncompute) {
            double ang = gamma * c;
            double cr = cos(ang), ci = sin(ang);
            psi[2 * idx] = pr * cr - pi * ci; psi[2 * idx + 1] = pr * ci + pi * cr;
            lam[2 * idx] = lr * cr - li * ci; lam[2 * idx + 1] = lr * ci + li * cr;
        }
    }
    return gg_sum;
}
#endif

static PyObject *qaoa_ising_layer_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *cost_obj, *gammas_obj, *betas_obj;
    PyObject *result = NULL;
    Py_buffer state = {0}, cost = {0}, gammas = {0}, betas = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOOO", &state_obj, &cost_obj, &gammas_obj, &betas_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(cost_obj, &cost, flags) ||
        PyObject_GetBuffer(gammas_obj, &gammas, flags) ||
        PyObject_GetBuffer(betas_obj, &betas, flags)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_float64(&cost) || !is_float64(&gammas) || !is_float64(&betas) ||
        state.ndim != 1 || cost.ndim != 1 || gammas.ndim != 1 || betas.ndim != 1 ||
        overlap(&state, &cost) || overlap(&state, &gammas) || overlap(&state, &betas)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for qaoa_ising_layer_batch.");
        goto cleanup;
    }
    Py_ssize_t dim = state.shape[0];
    if (!power_of_two(dim) || cost.shape[0] != dim || gammas.shape[0] != betas.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "State/cost dimension must be a power of 2 and len(gammas) == len(betas).");
        goto cleanup;
    }
    if (!finite_buffer(&state) || !finite_double_buffer(&cost) ||
        !finite_double_buffer(&gammas) || !finite_double_buffer(&betas)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in qaoa_ising_layer_batch.");
        goto cleanup;
    }
    int n_qubits = 0;
    for (Py_ssize_t tmp = dim; tmp > 1; tmp >>= 1) {
        n_qubits++;
    }
    Py_ssize_t p_layers = gammas.shape[0];
    double *psi = (double *)state.buf;
    const double *c_ptr = (const double *)cost.buf;
    const double *g_ptr = (const double *)gammas.buf;
    const double *b_ptr = (const double *)betas.buf;
    double exp_energy = 0.0;

    Py_BEGIN_ALLOW_THREADS
#if OPENQML_CAN_AVX512_RUNTIME
    const int use_avx512 = _openqml_has_avx512() &&
        (((uintptr_t)psi & 7u) == 0u) && (((uintptr_t)c_ptr & 7u) == 0u);
#endif
    for (Py_ssize_t layer = 0; layer < p_layers; layer++) {
        double gamma = g_ptr[layer];
        double beta = b_ptr[layer];
        /* 1. Fused diagonal cost phase U_C(gamma) = exp(-i * gamma * C(z)) */
        if (gamma != 0.0) {
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512 && dim >= 8) {
                avx512_qaoa_cost_phase(psi, c_ptr, dim, gamma);
            } else
#endif
            {
                Py_ssize_t idx;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if (dim >= 4096)
#endif
                for (idx = 0; idx < dim; idx++) {
                    double ang = -gamma * c_ptr[idx];
                    double cr = cos(ang);
                    double ci = sin(ang);
                    double ar = psi[2 * idx];
                    double ai = psi[2 * idx + 1];
                    psi[2 * idx] = ar * cr - ai * ci;
                    psi[2 * idx + 1] = ar * ci + ai * cr;
                }
            }
        }
        /* 2. Fused n-qubit transverse-field X-mixer prod_j exp(-i * beta * X_j) */
        if (beta != 0.0) {
            double cb = cos(beta);
            double sb = sin(beta); /* -i * sin(beta) off-diagonal */
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512 && dim >= 4) {
                avx512_qaoa_x_mixer(psi, dim, n_qubits, cb, sb);
            } else
#endif
            {
                for (int q = 0; q < n_qubits; q++) {
                    Py_ssize_t stride = (Py_ssize_t)1 << q;
                    Py_ssize_t mask = stride - 1;
                    Py_ssize_t num_pairs = dim >> 1;
                    Py_ssize_t pair;
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if (num_pairs >= 2048)
#endif
                    for (pair = 0; pair < num_pairs; pair++) {
                        Py_ssize_t blk = pair >> q;
                        Py_ssize_t off = pair & mask;
                        Py_ssize_t i0 = (blk << (q + 1)) | off;
                        Py_ssize_t i1 = i0 + stride;
                        double r0 = psi[2 * i0], im0 = psi[2 * i0 + 1];
                        double r1 = psi[2 * i1], im1 = psi[2 * i1 + 1];
                        psi[2 * i0]     = cb * r0 + sb * im1;
                        psi[2 * i0 + 1] = cb * im0 - sb * r1;
                        psi[2 * i1]     = cb * r1 + sb * im0;
                        psi[2 * i1 + 1] = cb * im1 - sb * r0;
                    }
                }
            }
        }
    }
    /* 3. Exact expectation <psi|C|psi> in one final OpenMP reduction pass */
    {
        double e_sum = 0.0;
        Py_ssize_t idx;
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:e_sum) schedule(static) if (dim >= 4096)
#endif
        for (idx = 0; idx < dim; idx++) {
            double ar = psi[2 * idx];
            double ai = psi[2 * idx + 1];
            e_sum += (ar * ar + ai * ai) * c_ptr[idx];
        }
        exp_energy = e_sum;
    }
    Py_END_ALLOW_THREADS

    result = PyFloat_FromDouble(exp_energy);
cleanup:
    if (betas.obj) PyBuffer_Release(&betas);
    if (gammas.obj) PyBuffer_Release(&gammas);
    if (cost.obj) PyBuffer_Release(&cost);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}



static PyObject *qaoa_ising_adjoint_grad(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *state_obj, *cost_obj, *gammas_obj, *betas_obj, *out_gg_obj, *out_gb_obj;
    PyObject *result = NULL;
    Py_buffer state = {0}, cost = {0}, gammas = {0}, betas = {0}, out_gg = {0}, out_gb = {0};
    double *psi = NULL;
    double *lam = NULL;
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(
            args, "OOOOOO",
            &state_obj, &cost_obj, &gammas_obj, &betas_obj, &out_gg_obj, &out_gb_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(state_obj, &state, flags) ||
        PyObject_GetBuffer(cost_obj, &cost, flags) ||
        PyObject_GetBuffer(gammas_obj, &gammas, flags) ||
        PyObject_GetBuffer(betas_obj, &betas, flags) ||
        PyObject_GetBuffer(out_gg_obj, &out_gg, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(out_gb_obj, &out_gb, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&state) || !is_float64(&cost) ||
        !is_float64(&gammas) || !is_float64(&betas) ||
        !is_float64(&out_gg) || !is_float64(&out_gb) ||
        state.ndim != 1 || cost.ndim != 1 || gammas.ndim != 1 || betas.ndim != 1 ||
        out_gg.ndim != 1 || out_gb.ndim != 1 ||
        overlap(&out_gg, &out_gb) || overlap(&out_gg, &gammas) || overlap(&out_gg, &betas) ||
        overlap(&out_gg, &cost) || overlap(&out_gg, &state) ||
        overlap(&out_gb, &gammas) || overlap(&out_gb, &betas) ||
        overlap(&out_gb, &cost) || overlap(&out_gb, &state)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for qaoa_ising_adjoint_grad.");
        goto cleanup;
    }
    Py_ssize_t dim = state.shape[0];
    Py_ssize_t p_layers = gammas.shape[0];
    if (!power_of_two(dim) || cost.shape[0] != dim ||
        betas.shape[0] != p_layers || out_gg.shape[0] != p_layers || out_gb.shape[0] != p_layers) {
        PyErr_SetString(PyExc_ValueError, "Dimension mismatch in qaoa_ising_adjoint_grad.");
        goto cleanup;
    }
    if (!finite_buffer(&state) || !finite_double_buffer(&cost) ||
        !finite_double_buffer(&gammas) || !finite_double_buffer(&betas)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in qaoa_ising_adjoint_grad.");
        goto cleanup;
    }
    int n_qubits = 0;
    for (Py_ssize_t tmp = dim; tmp > 1; tmp >>= 1) {
        n_qubits++;
    }

    size_t vec_bytes = (size_t)dim * 2u * sizeof(double);
    psi = (double *)malloc(vec_bytes);
    lam = (double *)malloc(vec_bytes);
    if (psi == NULL || lam == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    memcpy(psi, state.buf, vec_bytes);

    const double *c_ptr = (const double *)cost.buf;
    const double *g_ptr = (const double *)gammas.buf;
    const double *b_ptr = (const double *)betas.buf;
    double *gg_ptr = (double *)out_gg.buf;
    double *gb_ptr = (double *)out_gb.buf;
    double exp_energy = 0.0;

    Py_BEGIN_ALLOW_THREADS
#if OPENQML_CAN_AVX512_RUNTIME
    const int use_avx512 = _openqml_has_avx512() &&
        (((uintptr_t)c_ptr & 7u) == 0u);
#endif
    /* 1. Forward pass: |psi_p> = prod_l U_X(beta_l) U_C(gamma_l) |psi_0> */
    for (Py_ssize_t layer = 0; layer < p_layers; layer++) {
        double gamma = g_ptr[layer];
        double beta = b_ptr[layer];
        if (gamma != 0.0) {
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512 && dim >= 8) {
                avx512_qaoa_cost_phase(psi, c_ptr, dim, gamma);
            } else
#endif
            {
                Py_ssize_t idx;
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if (dim >= 4096)
#endif
                for (idx = 0; idx < dim; idx++) {
                    double ang = -gamma * c_ptr[idx];
                    double cr = cos(ang);
                    double ci = sin(ang);
                    double ar = psi[2 * idx];
                    double ai = psi[2 * idx + 1];
                    psi[2 * idx]     = ar * cr - ai * ci;
                    psi[2 * idx + 1] = ar * ci + ai * cr;
                }
            }
        }
        if (beta != 0.0) {
            double cb = cos(beta);
            double sb = sin(beta);
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512 && dim >= 4) {
                avx512_qaoa_x_mixer(psi, dim, n_qubits, cb, sb);
            } else
#endif
            {
                for (int q = 0; q < n_qubits; q++) {
                    Py_ssize_t stride = (Py_ssize_t)1 << q;
                    Py_ssize_t mask = stride - 1;
                    Py_ssize_t num_pairs = dim >> 1;
                    Py_ssize_t pair;
#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if (num_pairs >= 2048)
#endif
                    for (pair = 0; pair < num_pairs; pair++) {
                        Py_ssize_t blk = pair >> q;
                        Py_ssize_t off = pair & mask;
                        Py_ssize_t i0 = (blk << (q + 1)) | off;
                        Py_ssize_t i1 = i0 + stride;
                        double r0 = psi[2 * i0], im0 = psi[2 * i0 + 1];
                        double r1 = psi[2 * i1], im1 = psi[2 * i1 + 1];
                        psi[2 * i0]     = cb * r0 + sb * im1;
                        psi[2 * i0 + 1] = cb * im0 - sb * r1;
                        psi[2 * i1]     = cb * r1 + sb * im0;
                        psi[2 * i1 + 1] = cb * im1 - sb * r0;
                    }
                }
            }
        }
    }

    /* 2. Energy E = <psi_p|C|psi_p> and adjoint init |lam> = C |psi_p> */
    {
        double e_sum = 0.0;
        Py_ssize_t idx;
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:e_sum) schedule(static) if (dim >= 4096)
#endif
        for (idx = 0; idx < dim; idx++) {
            double ar = psi[2 * idx];
            double ai = psi[2 * idx + 1];
            double c = c_ptr[idx];
            e_sum += (ar * ar + ai * ai) * c;
            lam[2 * idx]     = c * ar;
            lam[2 * idx + 1] = c * ai;
        }
        exp_energy = e_sum;
    }

    /* 3. Exact reverse-mode adjoint pass in O(p * 2^n) with O(2^n) memory */
    for (Py_ssize_t layer = p_layers - 1; layer >= 0; layer--) {
        double gamma = g_ptr[layer];
        double beta = b_ptr[layer];

        /* 3a. dE/d(beta_l) = 2 * sum_q Im(<lam|X_q|psi>) fused with U_X^dagger(beta_l) */
        double gb_total = 0.0;
        double cb = cos(beta);
        double sb = sin(beta);
        int do_x_uncompute = (beta != 0.0);
#if OPENQML_CAN_AVX512_RUNTIME
        if (use_avx512 && dim >= 4) {
            gb_total = avx512_qaoa_adjoint_x_uncompute(
                psi, lam, dim, n_qubits, cb, sb, do_x_uncompute
            );
        } else
#endif
        {
            for (int q = 0; q < n_qubits; q++) {
                Py_ssize_t stride = (Py_ssize_t)1 << q;
                Py_ssize_t mask = stride - 1;
                Py_ssize_t num_pairs = dim >> 1;
                double gb_q = 0.0;
                Py_ssize_t pair;
#ifdef _OPENMP
                #pragma omp parallel for reduction(+:gb_q) schedule(static) if (num_pairs >= 2048)
#endif
                for (pair = 0; pair < num_pairs; pair++) {
                    Py_ssize_t blk = pair >> q;
                    Py_ssize_t off = pair & mask;
                    Py_ssize_t i0 = (blk << (q + 1)) | off;
                    Py_ssize_t i1 = i0 + stride;
                    double pr0 = psi[2 * i0], pi0 = psi[2 * i0 + 1];
                    double pr1 = psi[2 * i1], pi1 = psi[2 * i1 + 1];
                    double lr0 = lam[2 * i0], li0 = lam[2 * i0 + 1];
                    double lr1 = lam[2 * i1], li1 = lam[2 * i1 + 1];
                    gb_q += (lr0 * pi1 - li0 * pr1) + (lr1 * pi0 - li1 * pr0);
                    if (do_x_uncompute) {
                        psi[2 * i0]     = cb * pr0 - sb * pi1;
                        psi[2 * i0 + 1] = cb * pi0 + sb * pr1;
                        psi[2 * i1]     = cb * pr1 - sb * pi0;
                        psi[2 * i1 + 1] = cb * pi1 + sb * pr0;
                        lam[2 * i0]     = cb * lr0 - sb * li1;
                        lam[2 * i0 + 1] = cb * li0 + sb * lr1;
                        lam[2 * i1]     = cb * lr1 - sb * li0;
                        lam[2 * i1 + 1] = cb * li1 + sb * lr0;
                    }
                }
                gb_total += gb_q;
            }
        }
        gb_ptr[layer] = 2.0 * gb_total;

        /* 3b. dE/d(gamma_l) = 2 * Im(<lam|C|psi>) fused with U_C^dagger(gamma_l) */
        double gg_sum = 0.0;
        int do_c_uncompute = (gamma != 0.0 && layer > 0);
#if OPENQML_CAN_AVX512_RUNTIME
        if (use_avx512 && dim >= 8) {
            gg_sum = avx512_qaoa_adjoint_c_uncompute(
                psi, lam, c_ptr, dim, gamma, do_c_uncompute
            );
        } else
#endif
        {
            Py_ssize_t idx;
#ifdef _OPENMP
            #pragma omp parallel for reduction(+:gg_sum) schedule(static) if (dim >= 4096)
#endif
            for (idx = 0; idx < dim; idx++) {
                double c = c_ptr[idx];
                double pr = psi[2 * idx], pi = psi[2 * idx + 1];
                double lr = lam[2 * idx], li = lam[2 * idx + 1];
                gg_sum += c * (lr * pi - li * pr);
                if (do_c_uncompute) {
                    double ang = gamma * c;
                    double cr = cos(ang);
                    double ci = sin(ang);
                    psi[2 * idx]     = pr * cr - pi * ci;
                    psi[2 * idx + 1] = pr * ci + pi * cr;
                    lam[2 * idx]     = lr * cr - li * ci;
                    lam[2 * idx + 1] = lr * ci + li * cr;
                }
            }
        }
        gg_ptr[layer] = 2.0 * gg_sum;
    }
    Py_END_ALLOW_THREADS

    result = PyFloat_FromDouble(exp_energy);
cleanup:
    free(lam);
    free(psi);
    if (out_gb.obj) PyBuffer_Release(&out_gb);
    if (out_gg.obj) PyBuffer_Release(&out_gg);
    if (betas.obj) PyBuffer_Release(&betas);
    if (gammas.obj) PyBuffer_Release(&gammas);
    if (cost.obj) PyBuffer_Release(&cost);
    if (state.obj) PyBuffer_Release(&state);
    return result;
}



static PyObject *mps_mpo_heff_matvec(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *l_obj, *w1_obj, *w2_obj, *r_obj, *theta_obj, *out_obj;
    PyObject *result = NULL;
    Py_buffer l_buf = {0}, w1_buf = {0}, w2_buf = {0}, r_buf = {0}, theta_buf = {0}, out_buf = {0};
    double *t1 = NULL, *t2 = NULL, *t3 = NULL;
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOOOOO", &l_obj, &w1_obj, &w2_obj, &r_obj, &theta_obj, &out_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(l_obj, &l_buf, flags) ||
        PyObject_GetBuffer(w1_obj, &w1_buf, flags) ||
        PyObject_GetBuffer(w2_obj, &w2_buf, flags) ||
        PyObject_GetBuffer(r_obj, &r_buf, flags) ||
        PyObject_GetBuffer(theta_obj, &theta_buf, flags) ||
        PyObject_GetBuffer(out_obj, &out_buf, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&l_buf) || !is_complex128(&w1_buf) || !is_complex128(&w2_buf) ||
        !is_complex128(&r_buf) || !is_complex128(&theta_buf) || !is_complex128(&out_buf) ||
        l_buf.ndim != 3 || w1_buf.ndim != 4 || w2_buf.ndim != 4 ||
        r_buf.ndim != 3 || theta_buf.ndim != 4 || out_buf.ndim != 4 ||
        overlap(&out_buf, &theta_buf) || overlap(&out_buf, &l_buf) || overlap(&out_buf, &r_buf) ||
        overlap(&out_buf, &w1_buf) || overlap(&out_buf, &w2_buf)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for mps_mpo_heff_matvec.");
        goto cleanup;
    }
    Py_ssize_t chi_l = l_buf.shape[0];
    Py_ssize_t w_l   = l_buf.shape[1];
    Py_ssize_t d1    = w1_buf.shape[1];
    Py_ssize_t w_m   = w1_buf.shape[3];
    Py_ssize_t d2    = w2_buf.shape[1];
    Py_ssize_t w_r   = w2_buf.shape[3];
    Py_ssize_t chi_r = r_buf.shape[0];

    if (l_buf.shape[2] != chi_l ||
        w1_buf.shape[0] != w_l || w1_buf.shape[2] != d1 ||
        w2_buf.shape[0] != w_m || w2_buf.shape[2] != d2 ||
        r_buf.shape[1] != w_r || r_buf.shape[2] != chi_r ||
        theta_buf.shape[0] != chi_l || theta_buf.shape[1] != d1 ||
        theta_buf.shape[2] != d2 || theta_buf.shape[3] != chi_r ||
        out_buf.shape[0] != chi_l || out_buf.shape[1] != d1 ||
        out_buf.shape[2] != d2 || out_buf.shape[3] != chi_r) {
        PyErr_SetString(PyExc_ValueError, "Shape mismatch in mps_mpo_heff_matvec.");
        goto cleanup;
    }
    if (!finite_buffer(&l_buf) || !finite_buffer(&w1_buf) || !finite_buffer(&w2_buf) ||
        !finite_buffer(&r_buf) || !finite_buffer(&theta_buf)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in mps_mpo_heff_matvec.");
        goto cleanup;
    }

    if (chi_l <= 0 || w_l <= 0 || w_m <= 0 || w_r <= 0 || d1 <= 0 || d2 <= 0 || chi_r <= 0) {
        PyErr_SetString(PyExc_ValueError, "All tensor dimensions in mps_mpo_heff_matvec must be positive.");
        goto cleanup;
    }
    const size_t max_c128 = SIZE_MAX / (2u * sizeof(double));
    if ((size_t)d2 > max_c128 / (size_t)chi_r ||
        (size_t)d1 > max_c128 / ((size_t)d2 * (size_t)chi_r)) {
        PyErr_SetString(PyExc_OverflowError, "Intermediate tensor size overflow in mps_mpo_heff_matvec.");
        goto cleanup;
    }
    Py_ssize_t s2 = d2 * chi_r;
    Py_ssize_t s1 = d1 * s2;
    if ((size_t)chi_l > max_c128 / (size_t)w_l ||
        (size_t)chi_l * (size_t)w_l > max_c128 / (size_t)s1 ||
        (size_t)chi_l > max_c128 / (size_t)d1 ||
        (size_t)chi_l * (size_t)d1 > max_c128 / (size_t)w_m ||
        (size_t)chi_l * (size_t)d1 * (size_t)w_m > max_c128 / (size_t)s2 ||
        (size_t)chi_l * (size_t)d1 > max_c128 / (size_t)w_r ||
        (size_t)chi_l * (size_t)d1 * (size_t)w_r > max_c128 / (size_t)s2) {
        PyErr_SetString(PyExc_OverflowError, "Intermediate tensor size overflow in mps_mpo_heff_matvec.");
        goto cleanup;
    }
    size_t sz1 = (size_t)chi_l * (size_t)w_l * (size_t)s1 * 2u * sizeof(double);
    size_t sz2 = (size_t)chi_l * (size_t)d1 * (size_t)w_m * (size_t)s2 * 2u * sizeof(double);
    size_t sz3 = (size_t)chi_l * (size_t)d1 * (size_t)w_r * (size_t)s2 * 2u * sizeof(double);
    t1 = (double *)malloc(sz1);
    t2 = (double *)malloc(sz2);
    t3 = (double *)malloc(sz3);
    if (t1 == NULL || t2 == NULL || t3 == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }

    const double *L = (const double *)l_buf.buf;
    const double *W1 = (const double *)w1_buf.buf;
    const double *W2 = (const double *)w2_buf.buf;
    const double *R = (const double *)r_buf.buf;
    const double *TH = (const double *)theta_buf.buf;
    double *OUT = (double *)out_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    /* Stage 1: T1[a, b, u] = sum_k L[a, b, k] * TH[k, u], u in [0, s1) */
    {
        Py_ssize_t ab_total = chi_l * w_l;
        Py_ssize_t ab;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (ab_total * s1 * chi_l >= 262144)
#endif
        for (ab = 0; ab < ab_total; ab++) {
            double *dst = t1 + (ab * s1) * 2;
            memset(dst, 0, (size_t)s1 * 2u * sizeof(double));
            const double *l_row = L + (ab * chi_l) * 2;
            for (Py_ssize_t k = 0; k < chi_l; k++) {
                double lr = l_row[2 * k];
                double li = l_row[2 * k + 1];
                if (lr == 0.0 && li == 0.0) continue;
                const double *th_row = TH + (k * s1) * 2;
                for (Py_ssize_t u = 0; u < s1; u++) {
                    double tr = th_row[2 * u];
                    double ti = th_row[2 * u + 1];
                    dst[2 * u]     += lr * tr - li * ti;
                    dst[2 * u + 1] += lr * ti + li * tr;
                }
            }
        }
    }

    /* Stage 2: T2[a, f, g, v] = sum_{b, c} W1[b, f, c, g] * T1[a, b, c, v], v in [0, s2) */
    {
        Py_ssize_t afg_total = chi_l * d1 * w_m;
        Py_ssize_t afg;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (afg_total * s2 >= 65536)
#endif
        for (afg = 0; afg < afg_total; afg++) {
            Py_ssize_t a = afg / (d1 * w_m);
            Py_ssize_t rem = afg - a * (d1 * w_m);
            Py_ssize_t f = rem / w_m;
            Py_ssize_t g = rem - f * w_m;
            double *dst = t2 + (afg * s2) * 2;
            memset(dst, 0, (size_t)s2 * 2u * sizeof(double));
            for (Py_ssize_t b = 0; b < w_l; b++) {
                const double *t1_ab = t1 + ((a * w_l + b) * s1) * 2;
                for (Py_ssize_t c = 0; c < d1; c++) {
                    Py_ssize_t w1_idx = (((b * d1 + f) * d1 + c) * w_m + g) * 2;
                    double wr = W1[w1_idx];
                    double wi = W1[w1_idx + 1];
                    if (wr == 0.0 && wi == 0.0) continue;
                    const double *src = t1_ab + (c * s2) * 2;
                    for (Py_ssize_t v = 0; v < s2; v++) {
                        double sr = src[2 * v];
                        double si = src[2 * v + 1];
                        dst[2 * v]     += wr * sr - wi * si;
                        dst[2 * v + 1] += wr * si + wi * sr;
                    }
                }
            }
        }
    }

    /* Stage 3: T3[a, f, h, i, e] = sum_{g, d} W2[g, h, d, i] * T2[a, f, g, d, e] */
    {
        Py_ssize_t afhi_total = chi_l * d1 * d2 * w_r;
        Py_ssize_t afhi;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (afhi_total * chi_r >= 65536)
#endif
        for (afhi = 0; afhi < afhi_total; afhi++) {
            Py_ssize_t af = afhi / (d2 * w_r);
            Py_ssize_t rem = afhi - af * (d2 * w_r);
            Py_ssize_t h = rem / w_r;
            Py_ssize_t i = rem - h * w_r;
            double *dst = t3 + (afhi * chi_r) * 2;
            memset(dst, 0, (size_t)chi_r * 2u * sizeof(double));
            for (Py_ssize_t g = 0; g < w_m; g++) {
                const double *t2_afg = t2 + ((af * w_m + g) * s2) * 2;
                for (Py_ssize_t d = 0; d < d2; d++) {
                    Py_ssize_t w2_idx = (((g * d2 + h) * d2 + d) * w_r + i) * 2;
                    double wr = W2[w2_idx];
                    double wi = W2[w2_idx + 1];
                    if (wr == 0.0 && wi == 0.0) continue;
                    const double *src = t2_afg + (d * chi_r) * 2;
                    for (Py_ssize_t e = 0; e < chi_r; e++) {
                        double sr = src[2 * e];
                        double si = src[2 * e + 1];
                        dst[2 * e]     += wr * sr - wi * si;
                        dst[2 * e + 1] += wr * si + wi * sr;
                    }
                }
            }
        }
    }

    /* Stage 4: OUT[a, f, h, j] = sum_{i, e} T3[a, f, h, i, e] * R[j, i, e] */
    {
        Py_ssize_t afh_total = chi_l * d1 * d2;
        Py_ssize_t w_r_chi_r = w_r * chi_r;
        Py_ssize_t afh;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (afh_total * chi_r * w_r_chi_r >= 262144)
#endif
        for (afh = 0; afh < afh_total; afh++) {
            const double *t3_row = t3 + (afh * w_r_chi_r) * 2;
            double *out_row = OUT + (afh * chi_r) * 2;
            for (Py_ssize_t j = 0; j < chi_r; j++) {
                const double *r_row = R + (j * w_r_chi_r) * 2;
                double acc_r = 0.0;
                double acc_i = 0.0;
                for (Py_ssize_t ie = 0; ie < w_r_chi_r; ie++) {
                    double tr = t3_row[2 * ie];
                    double ti = t3_row[2 * ie + 1];
                    double rr = r_row[2 * ie];
                    double ri = r_row[2 * ie + 1];
                    acc_r += tr * rr - ti * ri;
                    acc_i += tr * ri + ti * rr;
                }
                out_row[2 * j]     = acc_r;
                out_row[2 * j + 1] = acc_i;
            }
        }
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    free(t3);
    free(t2);
    free(t1);
    if (out_buf.obj) PyBuffer_Release(&out_buf);
    if (theta_buf.obj) PyBuffer_Release(&theta_buf);
    if (r_buf.obj) PyBuffer_Release(&r_buf);
    if (w2_buf.obj) PyBuffer_Release(&w2_buf);
    if (w1_buf.obj) PyBuffer_Release(&w1_buf);
    if (l_buf.obj) PyBuffer_Release(&l_buf);
    return result;
}



static inline int chp_popcount64(uint64_t x)
{
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
}

static inline void chp_rowsum(
    uint64_t *xh, uint64_t *zh, uint8_t *rh,
    const uint64_t *xi, const uint64_t *zi, uint8_t ri,
    Py_ssize_t n_words
)
{
    int sum_g = 0;
    for (Py_ssize_t w = 0; w < n_words; w++) {
        uint64_t x1 = xi[w];
        uint64_t z1 = zi[w];
        uint64_t x2 = xh[w];
        uint64_t z2 = zh[w];
        uint64_t pos = (x1 & z1 & (~x2) & z2) | (x1 & (~z1) & x2 & z2) | ((~x1) & z1 & x2 & (~z2));
        uint64_t neg = (x1 & z1 & x2 & (~z2)) | (x1 & (~z1) & (~x2) & z2) | ((~x1) & z1 & x2 & z2);
        sum_g += chp_popcount64(pos) - chp_popcount64(neg);
        xh[w] = x2 ^ x1;
        zh[w] = z2 ^ z1;
    }
    int total = 2 * (int)(*rh) + 2 * (int)ri + sum_g;
    int mod4 = ((total % 4) + 4) % 4;
    *rh = (uint8_t)(mod4 == 2 ? 1 : 0);
}

/*
 * clifford_measure_tableau_z(n_qubits, gate_codes, q0, q1, measure_qubits, rand_bits, out_bits)
 * Runs exact 64-bit word-packed Aaronson-Gottesman CHP stabilizer simulation + Z-basis
 * projective measurement across arbitrary N qubits (100q - 10,000q+) in one GIL-free C99 call.
 * Gate codes: 0=H, 1=S, 2=SDG, 3=X, 4=Y, 5=Z, 6=CX, 7=CZ, 8=SWAP.
 */
static PyObject *clifford_measure_tableau_z(PyObject *self, PyObject *args)
{
    (void)self;
    Py_ssize_t n_qubits = 0;
    PyObject *g_obj, *q0_obj, *q1_obj, *mq_obj, *rb_obj, *out_obj;
    PyObject *result = NULL;
    Py_buffer g_buf = {0}, q0_buf = {0}, q1_buf = {0}, mq_buf = {0}, rb_buf = {0}, out_buf = {0};
    uint64_t *x_tab = NULL;
    uint64_t *z_tab = NULL;
    uint8_t *r_tab = NULL;
    uint64_t *acc_x = NULL;
    uint64_t *acc_z = NULL;
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(
            args, "nOOOOOO",
            &n_qubits, &g_obj, &q0_obj, &q1_obj, &mq_obj, &rb_obj, &out_obj)) {
        return NULL;
    }
    if (n_qubits < 1) {
        PyErr_SetString(PyExc_ValueError, "n_qubits must be >= 1.");
        return NULL;
    }
    if (PyObject_GetBuffer(g_obj, &g_buf, flags) ||
        PyObject_GetBuffer(q0_obj, &q0_buf, flags) ||
        PyObject_GetBuffer(q1_obj, &q1_buf, flags) ||
        PyObject_GetBuffer(mq_obj, &mq_buf, flags) ||
        PyObject_GetBuffer(rb_obj, &rb_buf, flags) ||
        PyObject_GetBuffer(out_obj, &out_buf, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (g_buf.ndim != 1 || q0_buf.ndim != 1 || q1_buf.ndim != 1 ||
        mq_buf.ndim != 1 || rb_buf.ndim != 1 || out_buf.ndim != 1 ||
        !is_int32(&g_buf) || !is_int32(&q0_buf) || !is_int32(&q1_buf) ||
        !is_int32(&mq_buf) || !is_uint8(&rb_buf) || !is_uint8(&out_buf) ||
        g_buf.shape[0] != q0_buf.shape[0] || g_buf.shape[0] != q1_buf.shape[0] ||
        mq_buf.shape[0] != rb_buf.shape[0] || mq_buf.shape[0] != out_buf.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "Invalid buffer shapes or dtypes for clifford_measure_tableau_z.");
        goto cleanup;
    }
    if (overlap(&out_buf, &g_buf) || overlap(&out_buf, &q0_buf) || overlap(&out_buf, &q1_buf) ||
        overlap(&out_buf, &mq_buf) || overlap(&out_buf, &rb_buf)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping buffers in clifford_measure_tableau_z.");
        goto cleanup;
    }

    if (n_qubits <= 0 || n_qubits > (PY_SSIZE_T_MAX - 63) / 2) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overflowing n_qubits in clifford_measure_tableau_z.");
        goto cleanup;
    }
    Py_ssize_t n_rows = 2 * n_qubits;
    Py_ssize_t n_words = (n_qubits + 63) / 64;
    Py_ssize_t n_gates = g_buf.shape[0];
    Py_ssize_t n_meas = mq_buf.shape[0];
    const int32_t *g_ptr = (const int32_t *)g_buf.buf;
    for (Py_ssize_t gi = 0; gi < n_gates; gi++) {
        int32_t code = g_ptr[gi];
        if (code < 0 || code > 8) {
            PyErr_SetString(PyExc_ValueError,
                            "Invalid Clifford gate code in clifford_measure_tableau_z (expected 0..8).");
            goto cleanup;
        }
    }

    if (n_rows <= 0 || n_words <= 0 ||
        (size_t)n_rows > SIZE_MAX / (size_t)n_words / sizeof(uint64_t)) {
        PyErr_SetString(PyExc_ValueError, "Tableau allocation size overflow in clifford_measure_tableau_z.");
        goto cleanup;
    }
    x_tab = (uint64_t *)calloc((size_t)n_rows * (size_t)n_words, sizeof(uint64_t));
    z_tab = (uint64_t *)calloc((size_t)(n_rows * n_words), sizeof(uint64_t));
    r_tab = (uint8_t *)calloc((size_t)n_rows, sizeof(uint8_t));
    acc_x = (uint64_t *)calloc((size_t)n_words, sizeof(uint64_t));
    acc_z = (uint64_t *)calloc((size_t)n_words, sizeof(uint64_t));
    if (!x_tab || !z_tab || !r_tab || !acc_x || !acc_z) {
        PyErr_NoMemory();
        goto cleanup;
    }
    const int32_t *q0_ptr = (const int32_t *)q0_buf.buf;
    const int32_t *q1_ptr = (const int32_t *)q1_buf.buf;
    const int32_t *mq_ptr = (const int32_t *)mq_buf.buf;
    const uint8_t *rb_ptr = (const uint8_t *)rb_buf.buf;
    uint8_t *out_ptr = (uint8_t *)out_buf.buf;
    int bad_qubit = 0;

    Py_BEGIN_ALLOW_THREADS
    /* Initialize |0...0>: destabilizer i = X_i, stabilizer n+i = Z_i */
    for (Py_ssize_t i = 0; i < n_qubits; i++) {
        Py_ssize_t w = i >> 6;
        uint64_t bit = (uint64_t)1ULL << (i & 63);
        x_tab[i * n_words + w] = bit;
        z_tab[(n_qubits + i) * n_words + w] = bit;
    }

    /* Execute Clifford gate tape */
    for (Py_ssize_t gi = 0; gi < n_gates; gi++) {
        int32_t code = g_ptr[gi];
        int32_t a = q0_ptr[gi];
        int32_t b = q1_ptr[gi];
        if (a < 0 || a >= n_qubits || ((code >= 6 && code <= 8) && (b < 0 || b >= n_qubits || a == b))) {
            bad_qubit = 1;
            break;
        }
        Py_ssize_t wa = (Py_ssize_t)(a >> 6);
        uint64_t ba = (uint64_t)1ULL << (a & 63);
        if (code == 0) { /* H */
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint64_t *xr = x_tab + row * n_words + wa;
                uint64_t *zr = z_tab + row * n_words + wa;
                uint64_t xv = (*xr & ba) ? 1ULL : 0ULL;
                uint64_t zv = (*zr & ba) ? 1ULL : 0ULL;
                r_tab[row] ^= (uint8_t)(xv & zv);
                if (xv != zv) {
                    *xr ^= ba;
                    *zr ^= ba;
                }
            }
        } else if (code == 1) { /* S */
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint64_t *xr = x_tab + row * n_words + wa;
                uint64_t *zr = z_tab + row * n_words + wa;
                uint64_t xv = (*xr & ba) ? 1ULL : 0ULL;
                uint64_t zv = (*zr & ba) ? 1ULL : 0ULL;
                r_tab[row] ^= (uint8_t)(xv & zv);
                if (xv) *zr ^= ba;
            }
        } else if (code == 2) { /* SDG */
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint64_t *xr = x_tab + row * n_words + wa;
                uint64_t *zr = z_tab + row * n_words + wa;
                uint64_t xv = (*xr & ba) ? 1ULL : 0ULL;
                uint64_t zv = (*zr & ba) ? 1ULL : 0ULL;
                r_tab[row] ^= (uint8_t)(xv & (zv ^ 1ULL));
                if (xv) *zr ^= ba;
            }
        } else if (code == 3) { /* X */
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                if (z_tab[row * n_words + wa] & ba) r_tab[row] ^= 1;
            }
        } else if (code == 4) { /* Y */
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint8_t xv = (x_tab[row * n_words + wa] & ba) ? 1 : 0;
                uint8_t zv = (z_tab[row * n_words + wa] & ba) ? 1 : 0;
                r_tab[row] ^= (uint8_t)(xv ^ zv);
            }
        } else if (code == 5) { /* Z */
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                if (x_tab[row * n_words + wa] & ba) r_tab[row] ^= 1;
            }
        } else if (code == 6) { /* CX(a, b) */
            Py_ssize_t wb = (Py_ssize_t)(b >> 6);
            uint64_t bb = (uint64_t)1ULL << (b & 63);
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint64_t *xrow = x_tab + row * n_words;
                uint64_t *zrow = z_tab + row * n_words;
                uint8_t xa = (xrow[wa] & ba) ? 1 : 0;
                uint8_t za = (zrow[wa] & ba) ? 1 : 0;
                uint8_t xb = (xrow[wb] & bb) ? 1 : 0;
                uint8_t zb = (zrow[wb] & bb) ? 1 : 0;
                r_tab[row] ^= (uint8_t)(xa & zb & (xb ^ za ^ 1));
                if (xa) xrow[wb] ^= bb;
                if (zb) zrow[wa] ^= ba;
            }
        } else if (code == 7) { /* CZ(a, b) */
            Py_ssize_t wb = (Py_ssize_t)(b >> 6);
            uint64_t bb = (uint64_t)1ULL << (b & 63);
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint64_t *xrow = x_tab + row * n_words;
                uint64_t *zrow = z_tab + row * n_words;
                uint8_t xa = (xrow[wa] & ba) ? 1 : 0;
                uint8_t za = (zrow[wa] & ba) ? 1 : 0;
                uint8_t xb = (xrow[wb] & bb) ? 1 : 0;
                uint8_t zb = (zrow[wb] & bb) ? 1 : 0;
                r_tab[row] ^= (uint8_t)(xa & xb & (za ^ zb));
                if (xb) zrow[wa] ^= ba;
                if (xa) zrow[wb] ^= bb;
            }
        } else if (code == 8) { /* SWAP(a, b) */
            Py_ssize_t wb = (Py_ssize_t)(b >> 6);
            uint64_t bb = (uint64_t)1ULL << (b & 63);
            for (Py_ssize_t row = 0; row < n_rows; row++) {
                uint64_t *xrow = x_tab + row * n_words;
                uint64_t *zrow = z_tab + row * n_words;
                uint8_t xa = (xrow[wa] & ba) ? 1 : 0;
                uint8_t xb = (xrow[wb] & bb) ? 1 : 0;
                if (xa != xb) { xrow[wa] ^= ba; xrow[wb] ^= bb; }
                uint8_t za = (zrow[wa] & ba) ? 1 : 0;
                uint8_t zb = (zrow[wb] & bb) ? 1 : 0;
                if (za != zb) { zrow[wa] ^= ba; zrow[wb] ^= bb; }
            }
        }
    }

    /* Projective Z-basis measurement sequence */
    if (!bad_qubit) {
        for (Py_ssize_t mi = 0; mi < n_meas; mi++) {
            int32_t q = mq_ptr[mi];
            if (q < 0 || q >= n_qubits) {
                bad_qubit = 1;
                break;
            }
            Py_ssize_t wq = (Py_ssize_t)(q >> 6);
            uint64_t bq = (uint64_t)1ULL << (q & 63);
            Py_ssize_t p = -1;
            for (Py_ssize_t row = n_qubits; row < n_rows; row++) {
                if (x_tab[row * n_words + wq] & bq) {
                    p = row;
                    break;
                }
            }
            if (p >= 0) {
                /* Random outcome: collapse stabilizer p */
                const uint64_t *xp = x_tab + p * n_words;
                const uint64_t *zp = z_tab + p * n_words;
                uint8_t rp = r_tab[p];
                for (Py_ssize_t row = 0; row < n_rows; row++) {
                    if (row != p && (x_tab[row * n_words + wq] & bq)) {
                        chp_rowsum(
                            x_tab + row * n_words, z_tab + row * n_words, &r_tab[row],
                            xp, zp, rp, n_words
                        );
                    }
                }
                Py_ssize_t dest = p - n_qubits;
                memcpy(x_tab + dest * n_words, xp, (size_t)n_words * sizeof(uint64_t));
                memcpy(z_tab + dest * n_words, zp, (size_t)n_words * sizeof(uint64_t));
                r_tab[dest] = rp;
                memset(x_tab + p * n_words, 0, (size_t)n_words * sizeof(uint64_t));
                memset(z_tab + p * n_words, 0, (size_t)n_words * sizeof(uint64_t));
                z_tab[p * n_words + wq] = bq;
                uint8_t bit = rb_ptr[mi] & 1;
                r_tab[p] = bit;
                out_ptr[mi] = bit;
            } else {
                /* Deterministic outcome */
                memset(acc_x, 0, (size_t)n_words * sizeof(uint64_t));
                memset(acc_z, 0, (size_t)n_words * sizeof(uint64_t));
                uint8_t acc_r = 0;
                for (Py_ssize_t row = 0; row < n_qubits; row++) {
                    if (x_tab[row * n_words + wq] & bq) {
                        Py_ssize_t stab = row + n_qubits;
                        chp_rowsum(
                            acc_x, acc_z, &acc_r,
                            x_tab + stab * n_words, z_tab + stab * n_words, r_tab[stab], n_words
                        );
                    }
                }
                out_ptr[mi] = acc_r;
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (bad_qubit) {
        PyErr_SetString(PyExc_ValueError, "Qubit index out of range in clifford_measure_tableau_z.");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    free(acc_z);
    free(acc_x);
    free(r_tab);
    free(z_tab);
    free(x_tab);
    if (out_buf.obj) PyBuffer_Release(&out_buf);
    if (rb_buf.obj) PyBuffer_Release(&rb_buf);
    if (mq_buf.obj) PyBuffer_Release(&mq_buf);
    if (q1_buf.obj) PyBuffer_Release(&q1_buf);
    if (q0_buf.obj) PyBuffer_Release(&q0_buf);
    if (g_buf.obj) PyBuffer_Release(&g_buf);
    return result;
}



/*
 * simulated_bifurcation_ising_batch(J, h, x_batch, y_batch, dt, a0, c0, n_steps, out_spins, out_energies)
 * Runs B parallel Discrete Simulated Bifurcation (dSB, Goto et al. Science Advances 2021)
 * quantum-inspired Kerr-oscillator trajectories on an arbitrary-N-spin Ising Hamiltonian
 * E(s) = -0.5 * s^T J s - h^T s in one GIL-free OpenMP C99 call.
 */

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_dsb_step_4(
    const double *J, const double *H,
    double *x0, double *y0, const double *s0,
    double *x1, double *y1, const double *s1,
    double *x2, double *y2, const double *s2,
    double *x3, double *y3, const double *s3,
    Py_ssize_t n, double dt, double a0, double c0, double detune
)
{
    for (Py_ssize_t i = 0; i < n; i++) {
        const double *jr = J + i * n;
        __m512d a_0 = _mm512_setzero_pd();
        __m512d a_1 = _mm512_setzero_pd();
        __m512d a_2 = _mm512_setzero_pd();
        __m512d a_3 = _mm512_setzero_pd();
        Py_ssize_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m512d vj = _mm512_loadu_pd(jr + j);
            a_0 = _mm512_fmadd_pd(vj, _mm512_loadu_pd(s0 + j), a_0);
            a_1 = _mm512_fmadd_pd(vj, _mm512_loadu_pd(s1 + j), a_1);
            a_2 = _mm512_fmadd_pd(vj, _mm512_loadu_pd(s2 + j), a_2);
            a_3 = _mm512_fmadd_pd(vj, _mm512_loadu_pd(s3 + j), a_3);
        }
        double f0 = H[i] + _mm512_reduce_add_pd(a_0);
        double f1 = H[i] + _mm512_reduce_add_pd(a_1);
        double f2 = H[i] + _mm512_reduce_add_pd(a_2);
        double f3 = H[i] + _mm512_reduce_add_pd(a_3);
        for (; j < n; j++) {
            double jv = jr[j];
            f0 += jv * s0[j];
            f1 += jv * s1[j];
            f2 += jv * s2[j];
            f3 += jv * s3[j];
        }
        double *xs[4] = {x0, x1, x2, x3};
        double *ys[4] = {y0, y1, y2, y3};
        double fs[4] = {f0, f1, f2, f3};
        for (int t = 0; t < 4; t++) {
            double yi = ys[t][i] + dt * (-detune * xs[t][i] + c0 * fs[t]);
            double xi = xs[t][i] + dt * a0 * yi;
            if (xi > 1.0) { xi = 1.0; yi = 0.0; }
            else if (xi < -1.0) { xi = -1.0; yi = 0.0; }
            xs[t][i] = xi;
            ys[t][i] = yi;
        }
    }
}

static OPENQML_AVX512_TARGET double avx512_dot_f64(const double *a, const double *b, Py_ssize_t n)
{
    __m512d acc = _mm512_setzero_pd();
    Py_ssize_t j = 0;
    for (; j + 8 <= n; j += 8) {
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(a + j), _mm512_loadu_pd(b + j), acc);
    }
    double sum = _mm512_reduce_add_pd(acc);
    for (; j < n; j++) {
        sum += a[j] * b[j];
    }
    return sum;
}
#endif

static PyObject *simulated_bifurcation_ising_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *j_obj, *h_obj, *x_obj, *y_obj, *spins_obj, *energies_obj;
    double dt = 0.0, a0 = 1.0, c0 = 1.0;
    Py_ssize_t n_steps = 0;
    PyObject *result = NULL;
    Py_buffer j_buf = {0}, h_buf = {0}, x_buf = {0}, y_buf = {0}, spins_buf = {0}, en_buf = {0};
    double *sgn_all = NULL;
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(
            args, "OOOOdddnOO",
            &j_obj, &h_obj, &x_obj, &y_obj, &dt, &a0, &c0, &n_steps, &spins_obj, &energies_obj)) {
        return NULL;
    }
    if (n_steps < 1 || !isfinite(dt) || dt <= 0.0 || !isfinite(a0) || !isfinite(c0)) {
        PyErr_SetString(PyExc_ValueError, "n_steps must be >= 1, dt > 0, and dt/a0/c0 must be finite.");
        return NULL;
    }
    if (PyObject_GetBuffer(j_obj, &j_buf, flags) ||
        PyObject_GetBuffer(h_obj, &h_buf, flags) ||
        PyObject_GetBuffer(x_obj, &x_buf, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(y_obj, &y_buf, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(spins_obj, &spins_buf, flags | PyBUF_WRITABLE) ||
        PyObject_GetBuffer(energies_obj, &en_buf, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_float64(&j_buf) || !is_float64(&h_buf) || !is_float64(&x_buf) ||
        !is_float64(&y_buf) || !is_float64(&en_buf) || !is_int8(&spins_buf) ||
        j_buf.ndim != 2 || h_buf.ndim != 1 || x_buf.ndim != 2 || y_buf.ndim != 2 ||
        spins_buf.ndim != 2 || en_buf.ndim != 1 ||
        overlap(&x_buf, &y_buf) || overlap(&x_buf, &j_buf) || overlap(&y_buf, &j_buf) ||
        overlap(&x_buf, &h_buf) || overlap(&y_buf, &h_buf) ||
        overlap(&en_buf, &j_buf) || overlap(&en_buf, &h_buf) ||
        overlap(&en_buf, &x_buf) || overlap(&en_buf, &y_buf) ||
        overlap(&spins_buf, &j_buf) || overlap(&spins_buf, &h_buf) ||
        overlap(&spins_buf, &x_buf) || overlap(&spins_buf, &y_buf) ||
        overlap(&spins_buf, &en_buf)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for simulated_bifurcation_ising_batch.");
        goto cleanup;
    }
    Py_ssize_t n = j_buf.shape[0];
    Py_ssize_t b_cnt = x_buf.shape[0];
    if (n <= 0 || b_cnt <= 0 || j_buf.shape[1] != n || h_buf.shape[0] != n ||
        x_buf.shape[1] != n || y_buf.shape[0] != b_cnt || y_buf.shape[1] != n ||
        spins_buf.shape[0] != b_cnt || spins_buf.shape[1] != n || en_buf.shape[0] != b_cnt) {
        PyErr_SetString(PyExc_ValueError, "Shape mismatch in simulated_bifurcation_ising_batch.");
        goto cleanup;
    }
    if ((size_t)b_cnt > SIZE_MAX / sizeof(double) / (size_t)n) {
        PyErr_SetString(PyExc_OverflowError, "Allocation size overflow in simulated_bifurcation_ising_batch.");
        goto cleanup;
    }

    sgn_all = (double *)malloc((size_t)b_cnt * (size_t)n * sizeof(double));
    if (!sgn_all) {
        PyErr_NoMemory();
        goto cleanup;
    }

    if (!finite_double_buffer(&j_buf) || !finite_double_buffer(&h_buf) ||
        !finite_double_buffer(&x_buf) || !finite_double_buffer(&y_buf)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in simulated_bifurcation_ising_batch.");
        goto cleanup;
    }
    const double *J = (const double *)j_buf.buf;
    const double *H = (const double *)h_buf.buf;
    double *X = (double *)x_buf.buf;
    double *Y = (double *)y_buf.buf;
    int8_t *SP = (int8_t *)spins_buf.buf;
    double *EN = (double *)en_buf.buf;
    double inv_steps = 1.0 / (double)n_steps;

    Py_BEGIN_ALLOW_THREADS
    {
#if OPENQML_CAN_AVX512_RUNTIME
        const int use_avx512 = _openqml_has_avx512() && (n >= 8);
#else
        const int use_avx512 = 0;
#endif
        const Py_ssize_t n_groups = (b_cnt + 3) / 4;
        Py_ssize_t grp;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n_groups >= 2)
#endif
        for (grp = 0; grp < n_groups; grp++) {
            Py_ssize_t b0 = grp * 4;
            Py_ssize_t b1 = (b0 + 4 <= b_cnt) ? (b0 + 4) : b_cnt;
#if OPENQML_CAN_AVX512_RUNTIME
            if (use_avx512 && (b1 - b0 == 4)) {
                double *x0 = X + (b0 + 0) * n, *y0 = Y + (b0 + 0) * n, *s0 = sgn_all + (b0 + 0) * n;
                double *x1 = X + (b0 + 1) * n, *y1 = Y + (b0 + 1) * n, *s1 = sgn_all + (b0 + 1) * n;
                double *x2 = X + (b0 + 2) * n, *y2 = Y + (b0 + 2) * n, *s2 = sgn_all + (b0 + 2) * n;
                double *x3 = X + (b0 + 3) * n, *y3 = Y + (b0 + 3) * n, *s3 = sgn_all + (b0 + 3) * n;
                for (Py_ssize_t step = 0; step < n_steps; step++) {
                    double ak = a0 * ((double)step * inv_steps);
                    double detune = a0 - ak;
                    for (Py_ssize_t i = 0; i < n; i++) {
                        s0[i] = (x0[i] >= 0.0) ? 1.0 : -1.0;
                        s1[i] = (x1[i] >= 0.0) ? 1.0 : -1.0;
                        s2[i] = (x2[i] >= 0.0) ? 1.0 : -1.0;
                        s3[i] = (x3[i] >= 0.0) ? 1.0 : -1.0;
                    }
                    avx512_dsb_step_4(J, H, x0, y0, s0, x1, y1, s1, x2, y2, s2, x3, y3, s3, n, dt, a0, c0, detune);
                }
            } else
#endif
            {
                for (Py_ssize_t b = b0; b < b1; b++) {
                    double *xb = X + b * n;
                    double *yb = Y + b * n;
                    double *sb = sgn_all + b * n;
                    for (Py_ssize_t step = 0; step < n_steps; step++) {
                        double ak = a0 * ((double)step * inv_steps);
                        double detune = a0 - ak;
                        for (Py_ssize_t i = 0; i < n; i++) {
                            sb[i] = (xb[i] >= 0.0) ? 1.0 : -1.0;
                        }
                        for (Py_ssize_t i = 0; i < n; i++) {
                            const double *j_row = J + i * n;
                            double field = H[i];
#if OPENQML_CAN_AVX512_RUNTIME
                            if (use_avx512) {
                                field += avx512_dot_f64(j_row, sb, n);
                            } else
#endif
                            {
                                for (Py_ssize_t j = 0; j < n; j++) {
                                    field += j_row[j] * sb[j];
                                }
                            }
                            double yi = yb[i] + dt * (-detune * xb[i] + c0 * field);
                            double xi = xb[i] + dt * a0 * yi;
                            if (xi > 1.0) { xi = 1.0; yi = 0.0; }
                            else if (xi < -1.0) { xi = -1.0; yi = 0.0; }
                            xb[i] = xi;
                            yb[i] = yi;
                        }
                    }
                }
            }

            /* Final discrete spin readout and exact Ising energy E = -0.5 s^T J s - h^T s */
            for (Py_ssize_t b = b0; b < b1; b++) {
                double *xb = X + b * n;
                double *sb = sgn_all + b * n;
                int8_t *spb = SP + b * n;
                for (Py_ssize_t i = 0; i < n; i++) {
                    double si = (xb[i] >= 0.0) ? 1.0 : -1.0;
                    sb[i] = si;
                    spb[i] = (si > 0.0) ? (int8_t)1 : (int8_t)-1;
                }
                double quad = 0.0;
                double lin = 0.0;
                for (Py_ssize_t i = 0; i < n; i++) {
                    const double *j_row = J + i * n;
                    double acc = 0.0;
#if OPENQML_CAN_AVX512_RUNTIME
                    if (use_avx512) {
                        acc = avx512_dot_f64(j_row, sb, n);
                    } else
#endif
                    {
                        for (Py_ssize_t j = 0; j < n; j++) {
                            acc += j_row[j] * sb[j];
                        }
                    }
                    quad += sb[i] * acc;
                    lin += H[i] * sb[i];
                }
                EN[b] = -0.5 * quad - lin;
            }
        }
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    free(sgn_all);
    if (en_buf.obj) PyBuffer_Release(&en_buf);
    if (spins_buf.obj) PyBuffer_Release(&spins_buf);
    if (y_buf.obj) PyBuffer_Release(&y_buf);
    if (x_buf.obj) PyBuffer_Release(&x_buf);
    if (h_buf.obj) PyBuffer_Release(&h_buf);
    if (j_buf.obj) PyBuffer_Release(&j_buf);
    return result;
}



/*
 * csr_chebyshev_expm_batch(indptr, indices, data, x_mat, coeffs, out_mat)
 * Computes sum_{k=0}^K coeffs[k] * T_k(A_csr) @ X in a single GIL-free OpenMP C99 call,
 * where A_csr is a real (N x N) CSR matrix (spectrum in [-1, 1]), X is complex128 (N x D),
 * and coeffs is complex128 (K+1,). Accelerates sparse CTQW exp(-i t L) X, QSVT, and Krylov
 * filters across arbitrary graph/Hilbert sizes without O(N^2) dense storage.
 */
static PyObject *csr_chebyshev_expm_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *indptr_obj, *indices_obj, *data_obj, *x_obj, *coeffs_obj, *out_obj;
    PyObject *result = NULL;
    Py_buffer indptr_buf = {0}, indices_buf = {0}, data_buf = {0};
    Py_buffer x_buf = {0}, coeffs_buf = {0}, out_buf = {0};
    double *t_prev = NULL, *t_cur = NULL, *t_next = NULL;
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(
            args, "OOOOOO",
            &indptr_obj, &indices_obj, &data_obj, &x_obj, &coeffs_obj, &out_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(indptr_obj, &indptr_buf, flags) ||
        PyObject_GetBuffer(indices_obj, &indices_buf, flags) ||
        PyObject_GetBuffer(data_obj, &data_buf, flags) ||
        PyObject_GetBuffer(x_obj, &x_buf, flags) ||
        PyObject_GetBuffer(coeffs_obj, &coeffs_buf, flags) ||
        PyObject_GetBuffer(out_obj, &out_buf, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (indptr_buf.ndim != 1 || indices_buf.ndim != 1 || data_buf.ndim != 1 ||
        !is_int32(&indptr_buf) || !is_int32(&indices_buf) || !is_float64(&data_buf) ||
        !is_complex128(&x_buf) || !is_complex128(&coeffs_buf) || !is_complex128(&out_buf) ||
        x_buf.ndim != 2 || coeffs_buf.ndim != 1 || out_buf.ndim != 2 ||
        overlap(&out_buf, &x_buf) || overlap(&out_buf, &coeffs_buf) || overlap(&out_buf, &data_buf) ||
        overlap(&out_buf, &indptr_buf) || overlap(&out_buf, &indices_buf)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for csr_chebyshev_expm_batch.");
        goto cleanup;
    }

    Py_ssize_t n = indptr_buf.shape[0] - 1;
    Py_ssize_t nnz = indices_buf.shape[0];
    Py_ssize_t d = x_buf.shape[1];
    Py_ssize_t n_coeffs = coeffs_buf.shape[0];
    if (n < 1 || d < 1 || n_coeffs < 1 || data_buf.shape[0] != nnz ||
        x_buf.shape[0] != n || out_buf.shape[0] != n || out_buf.shape[1] != d) {
        PyErr_SetString(PyExc_ValueError, "Shape mismatch in csr_chebyshev_expm_batch.");
        goto cleanup;
    }

    const int32_t *indptr = (const int32_t *)indptr_buf.buf;
    const int32_t *indices = (const int32_t *)indices_buf.buf;
    if (indptr[0] < 0 || (Py_ssize_t)indptr[0] > nnz) {
        PyErr_SetString(PyExc_ValueError, "CSR indptr out of bounds in csr_chebyshev_expm_batch.");
        goto cleanup;
    }
    for (Py_ssize_t row = 0; row < n; row++) {
        int32_t start = indptr[row];
        int32_t end = indptr[row + 1];
        if (end < start || (Py_ssize_t)end > nnz) {
            PyErr_SetString(PyExc_ValueError, "CSR indptr must be non-decreasing and within [0, nnz].");
            goto cleanup;
        }
    }
    for (Py_ssize_t p = 0; p < nnz; p++) {
        int32_t col = indices[p];
        if (col < 0 || (Py_ssize_t)col >= n) {
            PyErr_SetString(PyExc_ValueError, "CSR column index out of bounds in csr_chebyshev_expm_batch.");
            goto cleanup;
        }
    }
    if (!finite_double_buffer(&data_buf) || !finite_buffer(&x_buf) || !finite_buffer(&coeffs_buf)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in csr_chebyshev_expm_batch.");
        goto cleanup;
    }

    if ((size_t)n > SIZE_MAX / (2u * sizeof(double)) / (size_t)d) {
        PyErr_SetString(PyExc_OverflowError, "Workspace size overflow in csr_chebyshev_expm_batch.");
        goto cleanup;
    }
    size_t mat_bytes = (size_t)n * (size_t)d * 2u * sizeof(double);
    t_prev = (double *)malloc(mat_bytes);
    t_cur = (double *)malloc(mat_bytes);
    t_next = (double *)malloc(mat_bytes);
    if (!t_prev || !t_cur || !t_next) {
        PyErr_NoMemory();
        goto cleanup;
    }
    const double *data = (const double *)data_buf.buf;
    const double *X = (const double *)x_buf.buf;
    const double *C = (const double *)coeffs_buf.buf;
    double *OUT = (double *)out_buf.buf;

    Py_BEGIN_ALLOW_THREADS
    /* k = 0: T_0 = X, OUT = c_0 * T_0 */
    {
        double c0r = C[0], c0i = C[1];
        Py_ssize_t total = n * d;
        Py_ssize_t idx;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (total >= 4096)
#endif
        for (idx = 0; idx < total; idx++) {
            double xr = X[2 * idx], xi = X[2 * idx + 1];
            t_prev[2 * idx]     = xr;
            t_prev[2 * idx + 1] = xi;
            OUT[2 * idx]     = c0r * xr - c0i * xi;
            OUT[2 * idx + 1] = c0r * xi + c0i * xr;
        }
    }

    /* k = 1: T_1 = A @ T_0, OUT += c_1 * T_1 */
    if (n_coeffs >= 2) {
        double c1r = C[2], c1i = C[3];
        Py_ssize_t row;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (nnz * d >= 8192)
#endif
        for (row = 0; row < n; row++) {
            int32_t start = indptr[row];
            int32_t end = indptr[row + 1];
            double *dst = t_cur + (row * d) * 2;
            double *out_row = OUT + (row * d) * 2;
            memset(dst, 0, (size_t)d * 2u * sizeof(double));
            for (int32_t p = start; p < end; p++) {
                double val = data[p];
                const double *src = t_prev + ((Py_ssize_t)indices[p] * d) * 2;
                for (Py_ssize_t j = 0; j < d; j++) {
                    dst[2 * j]     += val * src[2 * j];
                    dst[2 * j + 1] += val * src[2 * j + 1];
                }
            }
            for (Py_ssize_t j = 0; j < d; j++) {
                double tr = dst[2 * j], ti = dst[2 * j + 1];
                out_row[2 * j]     += c1r * tr - c1i * ti;
                out_row[2 * j + 1] += c1r * ti + c1i * tr;
            }
        }
    }

    /* k = 2..K: T_next = 2 * A @ T_cur - T_prev, OUT += c_k * T_next */
    for (Py_ssize_t k = 2; k < n_coeffs; k++) {
        double ckr = C[2 * k], cki = C[2 * k + 1];
        Py_ssize_t row;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (nnz * d >= 8192)
#endif
        for (row = 0; row < n; row++) {
            int32_t start = indptr[row];
            int32_t end = indptr[row + 1];
            double *dst = t_next + (row * d) * 2;
            const double *prv = t_prev + (row * d) * 2;
            double *out_row = OUT + (row * d) * 2;
            for (Py_ssize_t j = 0; j < d; j++) {
                dst[2 * j]     = -prv[2 * j];
                dst[2 * j + 1] = -prv[2 * j + 1];
            }
            for (int32_t p = start; p < end; p++) {
                double val2 = 2.0 * data[p];
                const double *src = t_cur + ((Py_ssize_t)indices[p] * d) * 2;
                for (Py_ssize_t j = 0; j < d; j++) {
                    dst[2 * j]     += val2 * src[2 * j];
                    dst[2 * j + 1] += val2 * src[2 * j + 1];
                }
            }
            for (Py_ssize_t j = 0; j < d; j++) {
                double tr = dst[2 * j], ti = dst[2 * j + 1];
                out_row[2 * j]     += ckr * tr - cki * ti;
                out_row[2 * j + 1] += ckr * ti + cki * tr;
            }
        }
        double *tmp = t_prev;
        t_prev = t_cur;
        t_cur = t_next;
        t_next = tmp;
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    free(t_next);
    free(t_cur);
    free(t_prev);
    if (out_buf.obj) PyBuffer_Release(&out_buf);
    if (coeffs_buf.obj) PyBuffer_Release(&coeffs_buf);
    if (x_buf.obj) PyBuffer_Release(&x_buf);
    if (data_buf.obj) PyBuffer_Release(&data_buf);
    if (indices_buf.obj) PyBuffer_Release(&indices_buf);
    if (indptr_buf.obj) PyBuffer_Release(&indptr_buf);
    return result;
}



static inline int ctz_u64(uint64_t x)
{
    int c = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        c++;
    }
    return c;
}

/*
 * ising_cost_diag_batch(J, h, offset, out_cost)
 * Computes C(z) = offset + sum_i h_i s_i + sum_{i<j} J_{ij} s_i s_j for all 2^n states
 * (s_q = 1 - 2*((z >> q) & 1)) via chunked OpenMP Gray-code incremental local-field updates.
 * Zero O(n*2^n) temporary allocation and O(n_lo) FMA ops per state.
 */
static PyObject *ising_cost_diag_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *j_obj, *h_obj, *out_obj;
    double offset = 0.0;
    PyObject *result = NULL;
    Py_buffer j_buf = {0}, h_buf = {0}, out_buf = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (!PyArg_ParseTuple(args, "OOdO", &j_obj, &h_obj, &offset, &out_obj)) {
        return NULL;
    }
    if (PyObject_GetBuffer(j_obj, &j_buf, flags) ||
        PyObject_GetBuffer(h_obj, &h_buf, flags) ||
        PyObject_GetBuffer(out_obj, &out_buf, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_float64(&j_buf) || !is_float64(&h_buf) || !is_float64(&out_buf) ||
        j_buf.ndim != 2 || h_buf.ndim != 1 || out_buf.ndim != 1 ||
        overlap(&out_buf, &j_buf) || overlap(&out_buf, &h_buf)) {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping buffers for ising_cost_diag_batch.");
        goto cleanup;
    }
    Py_ssize_t n = h_buf.shape[0];
    if (n < 1 || n > 26 || j_buf.shape[0] != n || j_buf.shape[1] != n ||
        out_buf.shape[0] != ((Py_ssize_t)1 << n)) {
        PyErr_SetString(PyExc_ValueError, "Shape mismatch or unsupported n (1..26) in ising_cost_diag_batch.");
        goto cleanup;
    }
    if (!isfinite(offset) || !finite_double_buffer(&j_buf) || !finite_double_buffer(&h_buf)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in ising_cost_diag_batch.");
        goto cleanup;
    }

    const double *J = (const double *)j_buf.buf;
    const double *H = (const double *)h_buf.buf;
    double *OUT = (double *)out_buf.buf;

    int n_hi = (n > 8) ? 8 : (int)n;
    int n_lo = (int)n - n_hi;
    Py_ssize_t num_chunks = (Py_ssize_t)1 << n_hi;
    Py_ssize_t chunk_len = (Py_ssize_t)1 << n_lo;

    Py_BEGIN_ALLOW_THREADS
    {
        Py_ssize_t chunk;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (num_chunks >= 8 && n >= 12)
#endif
        for (chunk = 0; chunk < num_chunks; chunk++) {
            double s[28];
            double field_s[28];
            double field_c[28];
            Py_ssize_t z_base = chunk << n_lo;
            for (int q = 0; q < (int)n; q++) {
                s[q] = ((z_base >> q) & 1) ? -1.0 : 1.0;
            }
            /* Initial energy and local fields for low bits [0..n_lo-1] */
            double energy_s = offset;
            double energy_c = 0.0;
            for (int i = 0; i < (int)n; i++) {
                neumaier_add(&energy_s, &energy_c, H[i] * s[i]);
                for (int j = i + 1; j < (int)n; j++) {
                    neumaier_add(&energy_s, &energy_c, J[i * n + j] * s[i] * s[j]);
                }
            }
            for (int i = 0; i < n_lo; i++) {
                double fs = H[i], fc = 0.0;
                for (int j = 0; j < (int)n; j++) {
                    if (j != i) {
                        double j_ij = (i < j) ? J[i * n + j] : J[j * n + i];
                        neumaier_add(&fs, &fc, j_ij * s[j]);
                    }
                }
                field_s[i] = fs;
                field_c[i] = fc;
            }
            OUT[z_base] = energy_s + energy_c;

            /* Gray-code walk over all 2^n_lo low-bit assignments: 1 bit flip per step */
            for (Py_ssize_t g = 1; g < chunk_len; g++) {
                int bit = ctz_u64((uint64_t)g);
                Py_ssize_t gray = g ^ (g >> 1);
                double s_old = s[bit];
                double s_new = -s_old;
                s[bit] = s_new;
                double delta_s = s_new - s_old; /* +/- 2.0 */
                neumaier_add(&energy_s, &energy_c, delta_s * field_s[bit]);
                neumaier_add(&energy_s, &energy_c, delta_s * field_c[bit]);
                OUT[z_base | gray] = energy_s + energy_c;
                for (int q = 0; q < n_lo; q++) {
                    if (q != bit) {
                        double j_qb = (q < bit) ? J[q * n + bit] : J[bit * n + q];
                        neumaier_add(&field_s[q], &field_c[q], delta_s * j_qb);
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    if (out_buf.obj) PyBuffer_Release(&out_buf);
    if (h_buf.obj) PyBuffer_Release(&h_buf);
    if (j_buf.obj) PyBuffer_Release(&j_buf);
    return result;
}


/*
 * fwht_real_batch(data, normalize)
 * In-place L1-cache-blocked OpenMP Fast Walsh-Hadamard Transform across (B, 2^n) float64 rows.
 * normalize: 0 = unnormalized, 1 = unitary (1/sqrt(2^n)), 2 = inverse/Walsh spectrum (1/2^n).
 */

#if OPENQML_CAN_AVX512_RUNTIME
static OPENQML_AVX512_TARGET void avx512_fwht_real_l1_block(double *ptr, Py_ssize_t l1_block, double final_scale)
{
    /* Fused in-register H_3 (len = 1, 2, 4) across 8 doubles per ZMM */
    if (l1_block >= 8) {
        const __m512d vscale = _mm512_set1_pd(final_scale);
        const int scale_here = (l1_block == 8 && final_scale != 1.0);
        for (Py_ssize_t i = 0; i < l1_block; i += 8) {
            __m512d v = _mm512_loadu_pd(ptr + i);
            __m512d t = _mm512_permute_pd(v, 0x55);
            v = _mm512_mask_sub_pd(_mm512_add_pd(v, t), 0xAA, t, v);
            t = _mm512_permutex_pd(v, 0x4E);
            v = _mm512_mask_sub_pd(_mm512_add_pd(v, t), 0xCC, t, v);
            t = _mm512_shuffle_f64x2(v, v, 0x4E);
            v = _mm512_mask_sub_pd(_mm512_add_pd(v, t), 0xF0, t, v);
            if (scale_here) {
                v = _mm512_mul_pd(v, vscale);
            }
            _mm512_storeu_pd(ptr + i, v);
        }
        for (Py_ssize_t len = 8; len < l1_block; len <<= 1) {
            Py_ssize_t step = len << 1;
            const int do_scale = (step == l1_block && final_scale != 1.0);
            for (Py_ssize_t i = 0; i < l1_block; i += step) {
                double *a = ptr + i;
                double *c = a + len;
                if (do_scale) {
                    for (Py_ssize_t j = 0; j < len; j += 8) {
                        __m512d u = _mm512_loadu_pd(a + j);
                        __m512d v = _mm512_loadu_pd(c + j);
                        _mm512_storeu_pd(a + j, _mm512_mul_pd(_mm512_add_pd(u, v), vscale));
                        _mm512_storeu_pd(c + j, _mm512_mul_pd(_mm512_sub_pd(u, v), vscale));
                    }
                } else {
                    for (Py_ssize_t j = 0; j < len; j += 8) {
                        __m512d u = _mm512_loadu_pd(a + j);
                        __m512d v = _mm512_loadu_pd(c + j);
                        _mm512_storeu_pd(a + j, _mm512_add_pd(u, v));
                        _mm512_storeu_pd(c + j, _mm512_sub_pd(u, v));
                    }
                }
            }
        }
    } else {
        for (Py_ssize_t len = 1; len < l1_block; len <<= 1) {
            Py_ssize_t step = len << 1;
            for (Py_ssize_t i = 0; i < l1_block; i += step) {
                double *a = ptr + i;
                double *c = a + len;
                for (Py_ssize_t j = 0; j < len; j++) {
                    double u = a[j], v = c[j];
                    a[j] = u + v;
                    c[j] = u - v;
                }
            }
        }
        if (final_scale != 1.0) {
            for (Py_ssize_t i = 0; i < l1_block; i++) {
                ptr[i] *= final_scale;
            }
        }
    }
}

static OPENQML_AVX512_TARGET void avx512_fwht_real_outer_pair(
    double *a, double *c, Py_ssize_t len, double scale
)
{
    if (scale != 1.0) {
        const __m512d vs = _mm512_set1_pd(scale);
        for (Py_ssize_t j = 0; j < len; j += 8) {
            __m512d u = _mm512_loadu_pd(a + j);
            __m512d v = _mm512_loadu_pd(c + j);
            _mm512_storeu_pd(a + j, _mm512_mul_pd(_mm512_add_pd(u, v), vs));
            _mm512_storeu_pd(c + j, _mm512_mul_pd(_mm512_sub_pd(u, v), vs));
        }
    } else {
        for (Py_ssize_t j = 0; j < len; j += 8) {
            __m512d u = _mm512_loadu_pd(a + j);
            __m512d v = _mm512_loadu_pd(c + j);
            _mm512_storeu_pd(a + j, _mm512_add_pd(u, v));
            _mm512_storeu_pd(c + j, _mm512_sub_pd(u, v));
        }
    }
}

static OPENQML_AVX512_TARGET void avx512_fwht_complex_l1_block(double *ptr, Py_ssize_t l1_block, double final_scale)
{
    /* Fused in-register H_2 (len = 1, 2) across 4 complex128 per ZMM */
    if (l1_block >= 4) {
        const __m512d vscale = _mm512_set1_pd(final_scale);
        const int scale_here = (l1_block == 4 && final_scale != 1.0);
        for (Py_ssize_t i = 0; i < l1_block; i += 4) {
            __m512d v = _mm512_loadu_pd(ptr + 2 * i);
            __m512d t = _mm512_shuffle_f64x2(v, v, 0xB1);
            v = _mm512_mask_sub_pd(_mm512_add_pd(v, t), 0xCC, t, v);
            t = _mm512_shuffle_f64x2(v, v, 0x4E);
            v = _mm512_mask_sub_pd(_mm512_add_pd(v, t), 0xF0, t, v);
            if (scale_here) {
                v = _mm512_mul_pd(v, vscale);
            }
            _mm512_storeu_pd(ptr + 2 * i, v);
        }
        for (Py_ssize_t len = 4; len < l1_block; len <<= 1) {
            Py_ssize_t step = len << 1;
            Py_ssize_t len2 = 2 * len;
            const int do_scale = (step == l1_block && final_scale != 1.0);
            for (Py_ssize_t i = 0; i < l1_block; i += step) {
                double *a = ptr + 2 * i;
                double *c = a + len2;
                if (do_scale) {
                    for (Py_ssize_t j = 0; j < len2; j += 8) {
                        __m512d u = _mm512_loadu_pd(a + j);
                        __m512d v = _mm512_loadu_pd(c + j);
                        _mm512_storeu_pd(a + j, _mm512_mul_pd(_mm512_add_pd(u, v), vscale));
                        _mm512_storeu_pd(c + j, _mm512_mul_pd(_mm512_sub_pd(u, v), vscale));
                    }
                } else {
                    for (Py_ssize_t j = 0; j < len2; j += 8) {
                        __m512d u = _mm512_loadu_pd(a + j);
                        __m512d v = _mm512_loadu_pd(c + j);
                        _mm512_storeu_pd(a + j, _mm512_add_pd(u, v));
                        _mm512_storeu_pd(c + j, _mm512_sub_pd(u, v));
                    }
                }
            }
        }
    } else {
        for (Py_ssize_t len = 1; len < l1_block; len <<= 1) {
            Py_ssize_t step = len << 1;
            for (Py_ssize_t i = 0; i < l1_block; i += step) {
                double *a = ptr + 2 * i;
                double *c = a + 2 * len;
                for (Py_ssize_t j = 0; j < len; j++) {
                    double ur = a[2 * j], ui = a[2 * j + 1];
                    double vr = c[2 * j], vi = c[2 * j + 1];
                    a[2 * j] = ur + vr; a[2 * j + 1] = ui + vi;
                    c[2 * j] = ur - vr; c[2 * j + 1] = ui - vi;
                }
            }
        }
        if (final_scale != 1.0) {
            for (Py_ssize_t i = 0; i < 2 * l1_block; i++) {
                ptr[i] *= final_scale;
            }
        }
    }
}
#endif

static void fwht_real_row_ex(double *row, Py_ssize_t dim, int normalize, int allow_omp)
{
    double scale = (normalize == 1) ? (1.0 / sqrt((double)dim))
                   : ((normalize == 2) ? (1.0 / (double)dim) : 1.0);
    const Py_ssize_t l1_block = (dim < 2048) ? dim : 2048;
    const Py_ssize_t n_blocks = dim / l1_block;
#if OPENQML_CAN_AVX512_RUNTIME
    const int use_avx512 = _openqml_has_avx512() && (((uintptr_t)row & 7u) == 0u);
    if (use_avx512) {
        const double l1_scale = (l1_block == dim) ? scale : 1.0;
        Py_ssize_t b;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(allow_omp && dim >= 16384 && n_blocks >= 2)
#endif
        for (b = 0; b < n_blocks; b++) {
            avx512_fwht_real_l1_block(row + b * l1_block, l1_block, l1_scale);
        }
        for (Py_ssize_t len = l1_block; len < dim; len <<= 1) {
            Py_ssize_t step = len << 1;
            Py_ssize_t num_pairs = dim / step;
            double st_scale = (step == dim) ? scale : 1.0;
            Py_ssize_t p;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(allow_omp && dim >= 16384 && num_pairs >= 4)
#endif
            for (p = 0; p < num_pairs; p++) {
                double *a = row + p * step;
                avx512_fwht_real_outer_pair(a, a + len, len, st_scale);
            }
        }
        return;
    }
#endif
    (void)allow_omp;
    Py_ssize_t b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(allow_omp && dim >= 16384)
#endif
    for (b = 0; b < n_blocks; b++) {
        double *ptr = row + b * l1_block;
        for (Py_ssize_t len = 1; len < l1_block; len <<= 1) {
            Py_ssize_t step = len << 1;
            for (Py_ssize_t i = 0; i < l1_block; i += step) {
                double *a = ptr + i;
                double *c = a + len;
                for (Py_ssize_t j = 0; j < len; j++) {
                    double u = a[j], v = c[j];
                    a[j] = u + v;
                    c[j] = u - v;
                }
            }
        }
    }
    for (Py_ssize_t len = l1_block; len < dim; len <<= 1) {
        Py_ssize_t step = len << 1;
        Py_ssize_t num_pairs = dim / step;
        Py_ssize_t p;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(allow_omp && dim >= 16384 && num_pairs >= 4)
#endif
        for (p = 0; p < num_pairs; p++) {
            double *a = row + p * step;
            double *c = a + len;
            for (Py_ssize_t j = 0; j < len; j++) {
                double u = a[j], v = c[j];
                a[j] = u + v;
                c[j] = u - v;
            }
        }
    }
    if (scale != 1.0) {
        Py_ssize_t i;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(allow_omp && dim >= 16384)
#endif
        for (i = 0; i < dim; i++) {
            row[i] *= scale;
        }
    }
}

static void fwht_real_row(double *row, Py_ssize_t dim, int normalize)
{
    fwht_real_row_ex(row, dim, normalize, 1);
}


static PyObject *fwht_real_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *data_obj;
    int normalize = 0;
    PyObject *result = NULL;
    Py_buffer buf = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "O|i", &data_obj, &normalize)) {
        return NULL;
    }
    if (normalize < 0 || normalize > 2) {
        PyErr_SetString(PyExc_ValueError, "normalize must be 0, 1, or 2.");
        return NULL;
    }
    if (PyObject_GetBuffer(data_obj, &buf, flags)) {
        return NULL;
    }
    if (!is_float64(&buf) || (buf.ndim != 1 && buf.ndim != 2)) {
        PyErr_SetString(PyExc_ValueError, "fwht_real_batch requires 1D or 2D contiguous float64 buffer.");
        goto cleanup;
    }
    Py_ssize_t rows = (buf.ndim == 2) ? buf.shape[0] : 1;
    Py_ssize_t dim = (buf.ndim == 2) ? buf.shape[1] : buf.shape[0];
    if (dim < 1 || (dim & (dim - 1)) != 0) {
        PyErr_SetString(PyExc_ValueError, "Last dimension must be a positive power of 2.");
        goto cleanup;
    }
    if (!finite_double_buffer(&buf)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in fwht_real_batch.");
        goto cleanup;
    }
    double *data = (double *)buf.buf;

    Py_BEGIN_ALLOW_THREADS
    if (rows == 1) {
        fwht_real_row(data, dim, normalize);
    } else {
        Py_ssize_t r;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(rows >= 2 && dim >= 256)
#endif
        for (r = 0; r < rows; r++) {
            fwht_real_row_ex(data + r * dim, dim, normalize, 0);
        }
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    if (buf.obj) PyBuffer_Release(&buf);
    return result;
}

/*
 * fwht_complex_batch(data, normalize)
 * In-place L1-cache-blocked OpenMP Complex Fast Walsh-Hadamard Transform (H^n |psi>)
 * across (B, 2^n) complex128 statevectors.
 * normalize: 0 = unnormalized, 1 = unitary (1/sqrt(2^n)), 2 = inverse (1/2^n).
 */
static void fwht_complex_row_ex(double *row, Py_ssize_t dim, int normalize, int allow_omp)
{
    double scale = (normalize == 1) ? (1.0 / sqrt((double)dim))
                   : ((normalize == 2) ? (1.0 / (double)dim) : 1.0);
    const Py_ssize_t l1_block = (dim < 1024) ? dim : 1024; /* 1024 complex128 = 16 KB L1 */
    const Py_ssize_t n_blocks = dim / l1_block;
#if OPENQML_CAN_AVX512_RUNTIME
    const int use_avx512 = _openqml_has_avx512() && (((uintptr_t)row & 7u) == 0u);
    if (use_avx512) {
        const double l1_scale = (l1_block == dim) ? scale : 1.0;
        Py_ssize_t b;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(allow_omp && dim >= 8192 && n_blocks >= 2)
#endif
        for (b = 0; b < n_blocks; b++) {
            avx512_fwht_complex_l1_block(row + 2 * b * l1_block, l1_block, l1_scale);
        }
        for (Py_ssize_t len = l1_block; len < dim; len <<= 1) {
            Py_ssize_t step = len << 1;
            Py_ssize_t num_pairs = dim / step;
            double st_scale = (step == dim) ? scale : 1.0;
            Py_ssize_t p;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(allow_omp && dim >= 8192 && num_pairs >= 4)
#endif
            for (p = 0; p < num_pairs; p++) {
                double *a = row + 2 * p * step;
                avx512_fwht_real_outer_pair(a, a + 2 * len, 2 * len, st_scale);
            }
        }
        return;
    }
#endif
    (void)allow_omp;
    Py_ssize_t b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(allow_omp && dim >= 8192)
#endif
    for (b = 0; b < n_blocks; b++) {
        double *ptr = row + 2 * b * l1_block;
        for (Py_ssize_t len = 1; len < l1_block; len <<= 1) {
            Py_ssize_t step = len << 1;
            for (Py_ssize_t i = 0; i < l1_block; i += step) {
                double *a = ptr + 2 * i;
                double *c = a + 2 * len;
                for (Py_ssize_t j = 0; j < len; j++) {
                    double ur = a[2 * j], ui = a[2 * j + 1];
                    double vr = c[2 * j], vi = c[2 * j + 1];
                    a[2 * j] = ur + vr; a[2 * j + 1] = ui + vi;
                    c[2 * j] = ur - vr; c[2 * j + 1] = ui - vi;
                }
            }
        }
    }
    for (Py_ssize_t len = l1_block; len < dim; len <<= 1) {
        Py_ssize_t step = len << 1;
        Py_ssize_t num_pairs = dim / step;
        Py_ssize_t p;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(allow_omp && dim >= 8192 && num_pairs >= 4)
#endif
        for (p = 0; p < num_pairs; p++) {
            double *a = row + 2 * p * step;
            double *c = a + 2 * len;
            for (Py_ssize_t j = 0; j < len; j++) {
                double ur = a[2 * j], ui = a[2 * j + 1];
                double vr = c[2 * j], vi = c[2 * j + 1];
                a[2 * j] = ur + vr; a[2 * j + 1] = ui + vi;
                c[2 * j] = ur - vr; c[2 * j + 1] = ui - vi;
            }
        }
    }
    if (scale != 1.0) {
        Py_ssize_t n2 = 2 * dim;
        Py_ssize_t i;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(allow_omp && dim >= 8192)
#endif
        for (i = 0; i < n2; i++) {
            row[i] *= scale;
        }
    }
}

static void fwht_complex_row(double *row, Py_ssize_t dim, int normalize)
{
    fwht_complex_row_ex(row, dim, normalize, 1);
}

static PyObject *fwht_complex_batch(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *data_obj;
    int normalize = 1;
    PyObject *result = NULL;
    Py_buffer buf = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_WRITABLE;

    if (!PyArg_ParseTuple(args, "O|i", &data_obj, &normalize)) {
        return NULL;
    }
    if (normalize < 0 || normalize > 2) {
        PyErr_SetString(PyExc_ValueError, "normalize must be 0, 1, or 2.");
        return NULL;
    }
    if (PyObject_GetBuffer(data_obj, &buf, flags)) {
        return NULL;
    }
    if (!is_complex128(&buf) || (buf.ndim != 1 && buf.ndim != 2)) {
        PyErr_SetString(PyExc_ValueError, "fwht_complex_batch requires 1D or 2D contiguous complex128 buffer.");
        goto cleanup;
    }
    Py_ssize_t rows = (buf.ndim == 2) ? buf.shape[0] : 1;
    Py_ssize_t dim = (buf.ndim == 2) ? buf.shape[1] : buf.shape[0];
    if (dim < 1 || (dim & (dim - 1)) != 0) {
        PyErr_SetString(PyExc_ValueError, "Last dimension must be a positive power of 2.");
        goto cleanup;
    }
    if (!finite_buffer(&buf)) {
        PyErr_SetString(PyExc_ValueError, "Non-finite input values in fwht_complex_batch.");
        goto cleanup;
    }
    double *data = (double *)buf.buf;

    Py_BEGIN_ALLOW_THREADS
    if (rows == 1) {
        fwht_complex_row(data, dim, normalize);
    } else {
        Py_ssize_t r;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(rows >= 2 && dim >= 256)
#endif
        for (r = 0; r < rows; r++) {
            fwht_complex_row_ex(data + 2 * r * dim, dim, normalize, 0);
        }
    }
    Py_END_ALLOW_THREADS

    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    if (buf.obj) PyBuffer_Release(&buf);
    return result;
}

static PyObject *small_complex_matmul(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *left_obj, *right_obj, *out_obj, *result = NULL;
    Py_buffer left = {0}, right = {0}, out = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    int trusted = 0, finite = 1;

    if (!PyArg_ParseTuple(args, "OOO|p", &left_obj, &right_obj, &out_obj, &trusted)) {
        return NULL;
    }
    if (PyObject_GetBuffer(left_obj, &left, flags) ||
        PyObject_GetBuffer(right_obj, &right, flags) ||
        PyObject_GetBuffer(out_obj, &out, flags | PyBUF_WRITABLE)) {
        goto cleanup;
    }
    if (!is_complex128(&left) || !is_complex128(&right) || !is_complex128(&out) ||
        left.ndim != 3 || right.ndim != 3 || out.ndim != 3 ||
        (left.shape[0] != 1 && left.shape[0] != out.shape[0]) ||
        (right.shape[0] != 1 && right.shape[0] != out.shape[0]) ||
        left.shape[1] != out.shape[1] || left.shape[2] != right.shape[1] ||
        right.shape[2] != out.shape[2] || overlap(&left, &out) || overlap(&right, &out)) {
        PyErr_SetString(PyExc_ValueError,
                        "small_complex_matmul requires distinct complex128 (batch, rows, cols) buffers with matching shapes.");
        goto cleanup;
    }
    const size_t batch = (size_t)out.shape[0], m = (size_t)out.shape[1];
    const size_t n = (size_t)out.shape[2], k = (size_t)left.shape[2];
    const size_t step_left = left.shape[0] == 1 ? 0 : m * k;
    const size_t step_right = right.shape[0] == 1 ? 0 : k * n;

    Py_BEGIN_ALLOW_THREADS
    if (!trusted) {
        finite = finite_buffer(&left) && finite_buffer(&right);
    }
    if (finite && batch != 0 && m != 0 && n != 0) {
        memset(out.buf, 0, (size_t)out.len);
        for (size_t b = 0; b < batch; ++b) {
            for (size_t i = 0; i < m; ++i) {
                for (size_t q = 0; q < k; ++q) {
                    const Complex a = load_complex(left.buf, b * step_left + i * k + q);
                    for (size_t j = 0; j < n; ++j) {
                        const Complex x = load_complex(right.buf, b * step_right + q * n + j);
                        const size_t index = (b * m + i) * n + j;
                        const Complex y = load_complex(out.buf, index);
                        store_complex(out.buf, index, add(y, multiply(a, x)));
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "small_complex_matmul inputs must be finite.");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    result = Py_None;
cleanup:
    if (out.obj) PyBuffer_Release(&out);
    if (right.obj) PyBuffer_Release(&right);
    if (left.obj) PyBuffer_Release(&left);
    return result;
}


/* =========================================================================
 * Bitpacked 64-qubit Heisenberg Pauli-Propagation Engine (C99, GIL-free)
 * ========================================================================= */

typedef struct {
    uint64_t x;
    uint64_t z;
    double c;
} pp_term_t;

typedef struct {
    uint64_t *kx;
    uint64_t *kz;
    double *val;
    uint8_t *occ;
    size_t *used;
    size_t cap;
    size_t count;
} pp_table_t;

static inline uint64_t pp_hash_u64(uint64_t x, uint64_t z)
{
    uint64_t h = x * 0x9e3779b97f4a7c15ULL ^ (z * 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 30;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static inline int pp_popcount64(uint64_t v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(v);
#else
    v = v - ((v >> 1) & 0x5555555555555555ULL);
    v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
    return (int)((((v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

static void pp_table_free(pp_table_t *t)
{
    free(t->kx);
    free(t->kz);
    free(t->val);
    free(t->occ);
    free(t->used);
    t->kx = NULL;
    t->kz = NULL;
    t->val = NULL;
    t->occ = NULL;
    t->used = NULL;
    t->cap = 0;
    t->count = 0;
}

static int pp_table_reset(pp_table_t *t, size_t min_cap)
{
    size_t cap = 64;
    while (cap < min_cap) {
        if (cap > (SIZE_MAX >> 1)) {
            return -1;
        }
        cap <<= 1;
    }
    if (cap > t->cap) {
        uint64_t *nkx = (uint64_t *)malloc(cap * sizeof(uint64_t));
        uint64_t *nkz = (uint64_t *)malloc(cap * sizeof(uint64_t));
        double *nval = (double *)malloc(cap * sizeof(double));
        uint8_t *nocc = (uint8_t *)calloc(cap, sizeof(uint8_t));
        size_t *nused = (size_t *)malloc(cap * sizeof(size_t));
        if (!nkx || !nkz || !nval || !nocc || !nused) {
            free(nkx);
            free(nkz);
            free(nval);
            free(nocc);
            free(nused);
            return -1;
        }
        free(t->kx);
        free(t->kz);
        free(t->val);
        free(t->occ);
        free(t->used);
        t->kx = nkx;
        t->kz = nkz;
        t->val = nval;
        t->occ = nocc;
        t->used = nused;
        t->cap = cap;
    } else {
        for (size_t j = 0; j < t->count; j++) {
            t->occ[t->used[j]] = 0;
        }
    }
    t->count = 0;
    return 0;
}

static int pp_table_grow(pp_table_t *t)
{
    size_t old_cap = t->cap;
    if (old_cap > (SIZE_MAX >> 1)) {
        return -1;
    }
    size_t new_cap = old_cap << 1;
    uint64_t *nkx = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
    uint64_t *nkz = (uint64_t *)malloc(new_cap * sizeof(uint64_t));
    double *nval = (double *)malloc(new_cap * sizeof(double));
    uint8_t *nocc = (uint8_t *)calloc(new_cap, sizeof(uint8_t));
    size_t *nused = (size_t *)malloc(new_cap * sizeof(size_t));
    if (!nkx || !nkz || !nval || !nocc || !nused) {
        free(nkx);
        free(nkz);
        free(nval);
        free(nocc);
        free(nused);
        return -1;
    }
    size_t mask = new_cap - 1;
    size_t new_count = 0;
    for (size_t j = 0; j < t->count; j++) {
        size_t i = t->used[j];
        uint64_t x = t->kx[i];
        uint64_t z = t->kz[i];
        size_t pos = (size_t)pp_hash_u64(x, z) & mask;
        while (nocc[pos]) {
            pos = (pos + 1) & mask;
        }
        nocc[pos] = 1;
        nkx[pos] = x;
        nkz[pos] = z;
        nval[pos] = t->val[i];
        nused[new_count++] = pos;
    }
    free(t->kx);
    free(t->kz);
    free(t->val);
    free(t->occ);
    free(t->used);
    t->kx = nkx;
    t->kz = nkz;
    t->val = nval;
    t->occ = nocc;
    t->used = nused;
    t->cap = new_cap;
    t->count = new_count;
    return 0;
}

static inline int pp_table_add(pp_table_t *t, uint64_t x, uint64_t z, double c)
{
    if ((t->count + 1) * 10 >= t->cap * 7) {
        if (pp_table_grow(t) != 0) {
            return -1;
        }
    }
    size_t mask = t->cap - 1;
    size_t pos = (size_t)pp_hash_u64(x, z) & mask;
    while (t->occ[pos]) {
        if (t->kx[pos] == x && t->kz[pos] == z) {
            t->val[pos] += c;
            return 0;
        }
        pos = (pos + 1) & mask;
    }
    t->occ[pos] = 1;
    t->kx[pos] = x;
    t->kz[pos] = z;
    t->val[pos] = c;
    t->used[t->count++] = pos;
    return 0;
}

static int pp_cmp_abs_desc(const void *a, const void *b)
{
    double aa = fabs(((const pp_term_t *)a)->c);
    double bb = fabs(((const pp_term_t *)b)->c);
    return (bb > aa) - (bb < aa);
}

static const int8_t PP_CY_DX0[16]  = {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
static const int8_t PP_CY_DZ0[16]  = {0,1,1,0, 0,1,1,0, 0,1,1,0, 0,1,1,0};
static const int8_t PP_CY_DX1[16]  = {0,0,0,0, 0,0,0,0, 1,1,1,1, 1,1,1,1};
static const int8_t PP_CY_DZ1[16]  = {0,0,0,0, 0,0,0,0, 1,1,1,1, 1,1,1,1};
static const double PP_CY_SGN[16]  = {1,1,1,1, 1,1,1,1, 1,1,-1,1, 1,-1,1,1};

static const int8_t PP_ISWAP_DX0[16] = {0,0,1,1, 0,0,1,1, 1,1,0,0, 1,1,0,0};
static const int8_t PP_ISWAP_DZ0[16] = {0,1,1,0, 1,0,0,1, 1,0,0,1, 0,1,1,0};
static const int8_t PP_ISWAP_DX1[16] = {0,0,1,1, 0,0,1,1, 1,1,0,0, 1,1,0,0};
static const int8_t PP_ISWAP_DZ1[16] = {0,1,1,0, 1,0,0,1, 1,0,0,1, 0,1,1,0};
static const double PP_ISWAP_SGN[16] = {1,1,-1,1, 1,1,-1,1, -1,-1,1,1, 1,1,1,1};

static int pp_ensure_terms(pp_term_t **arr, size_t *cap, size_t needed)
{
    if (needed <= *cap) {
        return 0;
    }
    size_t ncap = (*cap > 0) ? *cap : 64;
    while (ncap < needed) {
        if (ncap > (SIZE_MAX >> 1)) {
            return -1;
        }
        ncap <<= 1;
    }
    pp_term_t *narr = (pp_term_t *)realloc(*arr, ncap * sizeof(pp_term_t));
    if (!narr) {
        return -1;
    }
    *arr = narr;
    *cap = ncap;
    return 0;
}

static int pp_append_table(pp_table_t *tab, pp_term_t **terms, size_t *cap, size_t base_n, size_t *n_out)
{
    if (pp_ensure_terms(terms, cap, base_n + tab->count) != 0) {
        return -1;
    }
    pp_term_t *dst = *terms;
    size_t n = base_n;
    for (size_t j = 0; j < tab->count; j++) {
        size_t pos = tab->used[j];
        tab->occ[pos] = 0;
        double c = tab->val[pos];
        if (c != 0.0) {
            dst[n].x = tab->kx[pos];
            dst[n].z = tab->kz[pos];
            dst[n].c = c;
            n++;
        }
    }
    tab->count = 0;
    *n_out = n;
    return 0;
}

static int pp_apply_rot1q_u64(
    int kind, uint64_t b, double theta,
    pp_term_t **terms_p, size_t *cap_p, size_t *n_p, pp_table_t *tab)
{
    double c_ang = cos(theta);
    double s_ang = sin(theta);
    pp_term_t *terms = *terms_p;
    size_t n = *n_p;

    if (fabs(s_ang) <= 1e-15) {
        if (c_ang < 0.0) {
            if (kind == 0) { /* rx: cliff_x */
                for (size_t i = 0; i < n; i++) {
                    if (terms[i].z & b) terms[i].c = -terms[i].c;
                }
            } else if (kind == 1) { /* ry: cliff_y */
                for (size_t i = 0; i < n; i++) {
                    if ((terms[i].x ^ terms[i].z) & b) terms[i].c = -terms[i].c;
                }
            } else { /* rz: cliff_z */
                for (size_t i = 0; i < n; i++) {
                    if (terms[i].x & b) terms[i].c = -terms[i].c;
                }
            }
        }
        return 0;
    }
    if (fabs(c_ang) <= 1e-15) {
        double sgn = (s_ang > 0.0) ? 1.0 : -1.0;
        if (kind == 0) { /* sx / sxdg */
            for (size_t i = 0; i < n; i++) {
                if (terms[i].z & b) {
                    double flip = (terms[i].x & b) ? -sgn : sgn;
                    terms[i].x ^= b;
                    terms[i].c *= flip;
                }
            }
        } else if (kind == 1) { /* sy / sydg */
            for (size_t i = 0; i < n; i++) {
                if ((terms[i].x ^ terms[i].z) & b) {
                    double flip = (terms[i].x & b) ? sgn : -sgn;
                    terms[i].x ^= b;
                    terms[i].z ^= b;
                    terms[i].c *= flip;
                }
            }
        } else { /* s / sdg */
            for (size_t i = 0; i < n; i++) {
                if (terms[i].x & b) {
                    double flip = (terms[i].z & b) ? sgn : -sgn;
                    terms[i].z ^= b;
                    terms[i].c *= flip;
                }
            }
        }
        return 0;
    }

    if (pp_table_reset(tab, n * 2 + 16) != 0) {
        return -1;
    }
    size_t keep = 0;
    if (kind == 0) { /* rx */
        for (size_t i = 0; i < n; i++) {
            uint64_t xm = terms[i].x, zm = terms[i].z;
            double v = terms[i].c;
            if (zm & b) {
                if (pp_table_add(tab, xm, zm, v * c_ang) != 0) return -1;
                double nv = (xm & b) ? (-v * s_ang) : (v * s_ang);
                if (pp_table_add(tab, xm ^ b, zm, nv) != 0) return -1;
            } else {
                terms[keep++] = terms[i];
            }
        }
    } else if (kind == 1) { /* ry */
        for (size_t i = 0; i < n; i++) {
            uint64_t xm = terms[i].x, zm = terms[i].z;
            double v = terms[i].c;
            if ((xm ^ zm) & b) {
                if (pp_table_add(tab, xm, zm, v * c_ang) != 0) return -1;
                double nv = (xm & b) ? (v * s_ang) : (-v * s_ang);
                if (pp_table_add(tab, xm ^ b, zm ^ b, nv) != 0) return -1;
            } else {
                terms[keep++] = terms[i];
            }
        }
    } else { /* rz */
        for (size_t i = 0; i < n; i++) {
            uint64_t xm = terms[i].x, zm = terms[i].z;
            double v = terms[i].c;
            if (xm & b) {
                if (pp_table_add(tab, xm, zm, v * c_ang) != 0) return -1;
                double nv = (zm & b) ? (v * s_ang) : (-v * s_ang);
                if (pp_table_add(tab, xm, zm ^ b, nv) != 0) return -1;
            } else {
                terms[keep++] = terms[i];
            }
        }
    }
    return pp_append_table(tab, terms_p, cap_p, keep, n_p);
}

static int pp_apply_rot2q_u64(
    int kind, uint64_t gm, double theta,
    pp_term_t **terms_p, size_t *cap_p, size_t *n_p, pp_table_t *tab)
{
    double c_ang = cos(theta);
    double s_ang = sin(theta);
    pp_term_t *terms = *terms_p;
    size_t n = *n_p;

    if (fabs(s_ang) <= 1e-15) {
        if (c_ang < 0.0) {
            if (kind == 0) { /* rxx */
                for (size_t i = 0; i < n; i++) {
                    uint64_t m = terms[i].z & gm;
                    if (m && m != gm) terms[i].c = -terms[i].c;
                }
            } else if (kind == 1) { /* ryy */
                for (size_t i = 0; i < n; i++) {
                    uint64_t m = (terms[i].x ^ terms[i].z) & gm;
                    if (m && m != gm) terms[i].c = -terms[i].c;
                }
            } else { /* rzz */
                for (size_t i = 0; i < n; i++) {
                    uint64_t m = terms[i].x & gm;
                    if (m && m != gm) terms[i].c = -terms[i].c;
                }
            }
        }
        return 0;
    }
    if (fabs(c_ang) <= 1e-15) {
        double sgn = (s_ang > 0.0) ? 1.0 : -1.0;
        if (kind == 0) { /* rxx */
            for (size_t i = 0; i < n; i++) {
                uint64_t m = terms[i].z & gm;
                if (m && m != gm) {
                    double flip = (terms[i].x & m) ? -sgn : sgn;
                    terms[i].x ^= gm;
                    terms[i].c *= flip;
                }
            }
        } else if (kind == 1) { /* ryy */
            for (size_t i = 0; i < n; i++) {
                uint64_t m = (terms[i].x ^ terms[i].z) & gm;
                if (m && m != gm) {
                    double flip = (terms[i].x & m) ? sgn : -sgn;
                    terms[i].x ^= gm;
                    terms[i].z ^= gm;
                    terms[i].c *= flip;
                }
            }
        } else { /* rzz */
            for (size_t i = 0; i < n; i++) {
                uint64_t m = terms[i].x & gm;
                if (m && m != gm) {
                    double flip = (terms[i].z & m) ? sgn : -sgn;
                    terms[i].z ^= gm;
                    terms[i].c *= flip;
                }
            }
        }
        return 0;
    }

    if (pp_table_reset(tab, n * 2 + 16) != 0) {
        return -1;
    }
    size_t keep = 0;
    if (kind == 0) { /* rxx */
        for (size_t i = 0; i < n; i++) {
            uint64_t xm = terms[i].x, zm = terms[i].z;
            double v = terms[i].c;
            uint64_t m = zm & gm;
            if (m && m != gm) {
                if (pp_table_add(tab, xm, zm, v * c_ang) != 0) return -1;
                double nv = (xm & m) ? (-v * s_ang) : (v * s_ang);
                if (pp_table_add(tab, xm ^ gm, zm, nv) != 0) return -1;
            } else {
                terms[keep++] = terms[i];
            }
        }
    } else if (kind == 1) { /* ryy */
        for (size_t i = 0; i < n; i++) {
            uint64_t xm = terms[i].x, zm = terms[i].z;
            double v = terms[i].c;
            uint64_t m = (xm ^ zm) & gm;
            if (m && m != gm) {
                if (pp_table_add(tab, xm, zm, v * c_ang) != 0) return -1;
                double nv = (xm & m) ? (v * s_ang) : (-v * s_ang);
                if (pp_table_add(tab, xm ^ gm, zm ^ gm, nv) != 0) return -1;
            } else {
                terms[keep++] = terms[i];
            }
        }
    } else { /* rzz */
        for (size_t i = 0; i < n; i++) {
            uint64_t xm = terms[i].x, zm = terms[i].z;
            double v = terms[i].c;
            uint64_t m = xm & gm;
            if (m && m != gm) {
                if (pp_table_add(tab, xm, zm, v * c_ang) != 0) return -1;
                double nv = (zm & m) ? (v * s_ang) : (-v * s_ang);
                if (pp_table_add(tab, xm, zm ^ gm, nv) != 0) return -1;
            } else {
                terms[keep++] = terms[i];
            }
        }
    }
    return pp_append_table(tab, terms_p, cap_p, keep, n_p);
}

static void pp_truncate_inplace(
    pp_term_t *terms, size_t *n_p,
    double tau, int w_max, size_t max_terms,
    double *step_l2_out, double *step_l1_out, size_t *nd_out)
{
    size_t n = *n_p;
    size_t keep = 0;
    double l1 = 0.0;
    double l2_scale = 0.0;
    double l2_ssq = 1.0;
    size_t nd = 0;

    #define PP_ACCUM_L2(av_) do { \
        double _a = (av_); \
        if (_a > 0.0) { \
            if (l2_scale < _a) { \
                double _r = l2_scale / _a; \
                l2_ssq = 1.0 + l2_ssq * _r * _r; \
                l2_scale = _a; \
            } else { \
                double _r = _a / l2_scale; \
                l2_ssq += _r * _r; \
            } \
        } \
    } while (0)

    if (w_max < 0) {
        for (size_t i = 0; i < n; i++) {
            double v = terms[i].c;
            if (v == 0.0) continue;
            double av = fabs(v);
            if (av < tau) {
                l1 += av;
                PP_ACCUM_L2(av);
                nd++;
            } else {
                terms[keep++] = terms[i];
            }
        }
    } else {
        for (size_t i = 0; i < n; i++) {
            double v = terms[i].c;
            if (v == 0.0) continue;
            double av = fabs(v);
            if (av < tau || pp_popcount64(terms[i].x | terms[i].z) > w_max) {
                l1 += av;
                PP_ACCUM_L2(av);
                nd++;
            } else {
                terms[keep++] = terms[i];
            }
        }
    }

    if (keep > max_terms) {
        qsort(terms, keep, sizeof(pp_term_t), pp_cmp_abs_desc);
        for (size_t i = max_terms; i < keep; i++) {
            double av = fabs(terms[i].c);
            l1 += av;
            PP_ACCUM_L2(av);
            nd++;
        }
        keep = max_terms;
    }

    #undef PP_ACCUM_L2
    *n_p = keep;
    *step_l2_out = (nd > 0 && l2_scale > 0.0) ? (l2_scale * sqrt(l2_ssq)) : 0.0;
    *step_l1_out = l1;
    *nd_out = nd;
}

static int is_uint64(const Py_buffer *buf)
{
    if (!buf->format || buf->itemsize != 8) {
        return 0;
    }
    const char *fmt = buf->format;
    if (*fmt == '@' || *fmt == '=' || *fmt == '<' || *fmt == '>' || *fmt == '!') {
        fmt++;
    }
    return (fmt[0] == 'Q' || fmt[0] == 'L') && fmt[1] == '\0';
}

static PyObject *pauli_prop_run_u64(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *ix_obj, *iz_obj, *ic_obj;
    PyObject *op_obj, *q0_obj, *q1_obj, *ang_obj;
    int n_qubits = 0;
    double tau = 0.0;
    int w_max = -1;
    Py_ssize_t max_terms_ss = 0;
    double depol = 0.0;
    int read_coefficient = 0;

    if (!PyArg_ParseTuple(
            args, "OOOOOOOidind|p",
            &ix_obj, &iz_obj, &ic_obj,
            &op_obj, &q0_obj, &q1_obj, &ang_obj,
            &n_qubits, &tau, &w_max, &max_terms_ss, &depol, &read_coefficient)) {
        return NULL;
    }
    if (n_qubits < 1 || n_qubits > 64 || max_terms_ss < 1 ||
        !isfinite(tau) || !isfinite(depol) || tau < 0.0 || depol < 0.0 || depol > 1.0) {
        PyErr_SetString(PyExc_ValueError, "Invalid scalar parameters for pauli_prop_run_u64.");
        return NULL;
    }

    Py_buffer ix = {0}, iz = {0}, ic = {0};
    Py_buffer op = {0}, q0 = {0}, q1 = {0}, ang = {0};
    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    PyObject *result = NULL;
    pp_term_t *terms = NULL;
    size_t cap = 0;
    pp_table_t tab = {0};

    if (PyObject_GetBuffer(ix_obj, &ix, flags) ||
        PyObject_GetBuffer(iz_obj, &iz, flags) ||
        PyObject_GetBuffer(ic_obj, &ic, flags) ||
        PyObject_GetBuffer(op_obj, &op, flags) ||
        PyObject_GetBuffer(q0_obj, &q0, flags) ||
        PyObject_GetBuffer(q1_obj, &q1, flags) ||
        PyObject_GetBuffer(ang_obj, &ang, flags)) {
        goto cleanup;
    }

    if (ix.ndim != 1 || iz.ndim != 1 || ic.ndim != 1 ||
        op.ndim != 1 || q0.ndim != 1 || q1.ndim != 1 || ang.ndim != 2 ||
        !is_uint64(&ix) || !is_uint64(&iz) || !is_float64(&ic) ||
        !is_int32(&op) || !is_int32(&q0) || !is_int32(&q1) || !is_float64(&ang) ||
        ix.shape[0] != iz.shape[0] || ix.shape[0] != ic.shape[0] ||
        op.shape[0] != q0.shape[0] || op.shape[0] != q1.shape[0] ||
        ang.shape[0] != op.shape[0] || ang.shape[1] != 3) {
        PyErr_SetString(PyExc_ValueError, "Invalid buffer shapes or dtypes for pauli_prop_run_u64.");
        goto cleanup;
    }

    size_t n_init = (size_t)ix.shape[0];
    size_t n_ops = (size_t)op.shape[0];
    size_t max_terms = (size_t)max_terms_ss;

    const uint64_t *ix_ptr = (const uint64_t *)ix.buf;
    const uint64_t *iz_ptr = (const uint64_t *)iz.buf;
    const double *ic_ptr = (const double *)ic.buf;
    const int32_t *op_ptr = (const int32_t *)op.buf;
    const int32_t *q0_ptr = (const int32_t *)q0.buf;
    const int32_t *q1_ptr = (const int32_t *)q1.buf;
    const double *ang_ptr = (const double *)ang.buf;

    const uint64_t valid_mask = (n_qubits == 64) ? ~0ULL : (((uint64_t)1ULL << (unsigned)n_qubits) - 1ULL);
    for (size_t i = 0; i < n_init; i++) {
        if (!isfinite(ic_ptr[i])) {
            PyErr_SetString(PyExc_ValueError, "Non-finite coefficient in pauli_prop_run_u64.");
            goto cleanup;
        }
        if ((ix_ptr[i] & ~valid_mask) != 0ULL || (iz_ptr[i] & ~valid_mask) != 0ULL) {
            PyErr_SetString(PyExc_ValueError,
                            "Initial Pauli bitmask has bits set outside n_qubits in pauli_prop_run_u64.");
            goto cleanup;
        }
    }
    for (size_t k = 0; k < n_ops; k++) {
        int32_t code_k = op_ptr[k];
        if (code_k < 0 || code_k > 19) {
            PyErr_SetString(PyExc_ValueError, "Invalid op_code in pauli_prop_run_u64 (expected 0..19).");
            goto cleanup;
        }
        if (q0_ptr[k] < 0 || q0_ptr[k] >= n_qubits) {
            PyErr_SetString(PyExc_ValueError, "q0 out of range in pauli_prop_run_u64.");
            goto cleanup;
        }
        if (q1_ptr[k] >= n_qubits || q1_ptr[k] < -1) {
            PyErr_SetString(PyExc_ValueError, "q1 out of range in pauli_prop_run_u64.");
            goto cleanup;
        }
        if (code_k >= 11 && code_k <= 18 && (q1_ptr[k] < 0 || q1_ptr[k] == q0_ptr[k])) {
            PyErr_SetString(PyExc_ValueError, "2-qubit gate requires distinct valid q0 and q1 in pauli_prop_run_u64.");
            goto cleanup;
        }
        if (!isfinite(ang_ptr[3 * k]) || !isfinite(ang_ptr[3 * k + 1]) || !isfinite(ang_ptr[3 * k + 2])) {
            PyErr_SetString(PyExc_ValueError, "Non-finite gate angle in pauli_prop_run_u64.");
            goto cleanup;
        }
    }

    if (pp_ensure_terms(&terms, &cap, n_init > 0 ? n_init : 16) != 0) {
        PyErr_NoMemory();
        goto cleanup;
    }
    for (size_t i = 0; i < n_init; i++) {
        terms[i].x = ix_ptr[i];
        terms[i].z = iz_ptr[i];
        terms[i].c = ic_ptr[i];
    }

    size_t n_terms = n_init;
    size_t peak = n_init;
    double eps_hs = 0.0, eps_op = 0.0, hs_def = 0.0;
    size_t total_dropped = 0;
    double exp_val = 0.0;
    int oom = 0;

    Py_BEGIN_ALLOW_THREADS
    double step_l2 = 0.0, step_l1 = 0.0;
    size_t step_nd = 0;
    pp_truncate_inplace(terms, &n_terms, tau, w_max, max_terms, &step_l2, &step_l1, &step_nd);
    if (n_terms > peak) peak = n_terms;
    if (step_nd > 0) {
        eps_hs += step_l2;
        eps_op += step_l1;
        hs_def = hypot(hs_def, step_l2);
        total_dropped += step_nd;
    }

    uint64_t active_mask = 0;
    for (size_t i = 0; i < n_terms; i++) {
        active_mask |= (terms[i].x | terms[i].z);
    }

    double damp = 1.0 - depol;
    double damp2 = damp * damp;

    for (size_t k = 0; k < n_ops; k++) {
        if (n_terms == 0) break;
        int32_t code = op_ptr[k];
        int32_t qa = q0_ptr[k];
        int32_t qb = (code >= 11 && code <= 18) ? q1_ptr[k] : -1;
        uint64_t ba = (uint64_t)1ULL << qa;
        uint64_t bb = (qb >= 0) ? ((uint64_t)1ULL << qb) : 0ULL;
        uint64_t qmask = ba | bb;

        if ((active_mask & qmask) == 0ULL) {
            continue;
        }
        active_mask |= qmask;

        int damped = 0;
        if (depol > 0.0) {
            damped = 1;
            if (qb < 0) {
                for (size_t i = 0; i < n_terms; i++) {
                    if ((terms[i].x | terms[i].z) & ba) terms[i].c *= damp;
                }
            } else {
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t hit = (terms[i].x | terms[i].z) & qmask;
                    if (hit) terms[i].c *= (hit == qmask) ? damp2 : damp;
                }
            }
        }

        int may_truncate = 0;
        const double *a = ang_ptr + k * 3;
        switch (code) {
            case 0: /* x */
                for (size_t i = 0; i < n_terms; i++) {
                    if (terms[i].z & ba) terms[i].c = -terms[i].c;
                }
                break;
            case 1: /* y */
                for (size_t i = 0; i < n_terms; i++) {
                    if ((terms[i].x ^ terms[i].z) & ba) terms[i].c = -terms[i].c;
                }
                break;
            case 2: /* z */
                for (size_t i = 0; i < n_terms; i++) {
                    if (terms[i].x & ba) terms[i].c = -terms[i].c;
                }
                break;
            case 3: /* h */
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t xm = terms[i].x, zm = terms[i].z;
                    if ((xm ^ zm) & ba) {
                        terms[i].x = xm ^ ba;
                        terms[i].z = zm ^ ba;
                    } else if (xm & ba) {
                        terms[i].c = -terms[i].c;
                    }
                }
                break;
            case 4: /* s */
                for (size_t i = 0; i < n_terms; i++) {
                    if (terms[i].x & ba) {
                        if (!(terms[i].z & ba)) terms[i].c = -terms[i].c;
                        terms[i].z ^= ba;
                    }
                }
                break;
            case 5: /* sdg */
                for (size_t i = 0; i < n_terms; i++) {
                    if (terms[i].x & ba) {
                        if (terms[i].z & ba) terms[i].c = -terms[i].c;
                        terms[i].z ^= ba;
                    }
                }
                break;
            case 6: /* sx */
                for (size_t i = 0; i < n_terms; i++) {
                    if (terms[i].z & ba) {
                        if (terms[i].x & ba) terms[i].c = -terms[i].c;
                        terms[i].x ^= ba;
                    }
                }
                break;
            case 7: /* sxdg */
                for (size_t i = 0; i < n_terms; i++) {
                    if (terms[i].z & ba) {
                        if (!(terms[i].x & ba)) terms[i].c = -terms[i].c;
                        terms[i].x ^= ba;
                    }
                }
                break;
            case 8: /* rx */
                if (pp_apply_rot1q_u64(0, ba, a[0], &terms, &cap, &n_terms, &tab) != 0) { oom = 1; break; }
                may_truncate = 1;
                break;
            case 9: /* ry */
                if (pp_apply_rot1q_u64(1, ba, a[0], &terms, &cap, &n_terms, &tab) != 0) { oom = 1; break; }
                may_truncate = 1;
                break;
            case 10: /* rz / p / t / tdg */
                if (pp_apply_rot1q_u64(2, ba, a[0], &terms, &cap, &n_terms, &tab) != 0) { oom = 1; break; }
                may_truncate = 1;
                break;
            case 11: /* cx */
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t xm = terms[i].x, zm = terms[i].z;
                    uint64_t xc = xm & ba;
                    uint64_t zt = zm & bb;
                    if (xc || zt) {
                        if (xc && zt && (((xm & bb) != 0ULL) == ((zm & ba) != 0ULL))) {
                            terms[i].c = -terms[i].c;
                        }
                        if (xc) terms[i].x = xm ^ bb;
                        if (zt) terms[i].z = zm ^ ba;
                    }
                }
                may_truncate = (w_max >= 0);
                break;
            case 12: /* cz */
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t xm = terms[i].x, zm = terms[i].z;
                    if (xm & qmask) {
                        uint64_t xa = xm & ba;
                        uint64_t xb = xm & bb;
                        uint64_t nzm = zm;
                        if (xa) nzm ^= bb;
                        if (xb) nzm ^= ba;
                        if (xa && xb && (((zm & ba) != 0ULL) != ((zm & bb) != 0ULL))) {
                            terms[i].c = -terms[i].c;
                        }
                        terms[i].z = nzm;
                    }
                }
                may_truncate = (w_max >= 0);
                break;
            case 13: /* cy */
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t xm = terms[i].x, zm = terms[i].z;
                    if ((xm | zm) & qmask) {
                        int idx = ((xm & ba) ? 8 : 0) | ((zm & ba) ? 4 : 0) |
                                  ((xm & bb) ? 2 : 0) | ((zm & bb) ? 1 : 0);
                        uint64_t dx = (PP_CY_DX0[idx] ? ba : 0ULL) | (PP_CY_DX1[idx] ? bb : 0ULL);
                        uint64_t dz = (PP_CY_DZ0[idx] ? ba : 0ULL) | (PP_CY_DZ1[idx] ? bb : 0ULL);
                        terms[i].x = xm ^ dx;
                        terms[i].z = zm ^ dz;
                        terms[i].c *= PP_CY_SGN[idx];
                    }
                }
                may_truncate = (w_max >= 0);
                break;
            case 14: /* swap */
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t xm = terms[i].x, zm = terms[i].z;
                    uint64_t dx = xm & qmask;
                    uint64_t dz = zm & qmask;
                    if (dx && dx != qmask) terms[i].x = xm ^ qmask;
                    if (dz && dz != qmask) terms[i].z = zm ^ qmask;
                }
                break;
            case 15: /* iswap */
                for (size_t i = 0; i < n_terms; i++) {
                    uint64_t xm = terms[i].x, zm = terms[i].z;
                    if ((xm | zm) & qmask) {
                        int idx = ((xm & ba) ? 8 : 0) | ((zm & ba) ? 4 : 0) |
                                  ((xm & bb) ? 2 : 0) | ((zm & bb) ? 1 : 0);
                        uint64_t dx = (PP_ISWAP_DX0[idx] ? ba : 0ULL) | (PP_ISWAP_DX1[idx] ? bb : 0ULL);
                        uint64_t dz = (PP_ISWAP_DZ0[idx] ? ba : 0ULL) | (PP_ISWAP_DZ1[idx] ? bb : 0ULL);
                        terms[i].x = xm ^ dx;
                        terms[i].z = zm ^ dz;
                        terms[i].c *= PP_ISWAP_SGN[idx];
                    }
                }
                may_truncate = (w_max >= 0);
                break;
            case 16: /* rxx */
                if (pp_apply_rot2q_u64(0, qmask, a[0], &terms, &cap, &n_terms, &tab) != 0) { oom = 1; break; }
                may_truncate = 1;
                break;
            case 17: /* ryy */
                if (pp_apply_rot2q_u64(1, qmask, a[0], &terms, &cap, &n_terms, &tab) != 0) { oom = 1; break; }
                may_truncate = 1;
                break;
            case 18: /* rzz */
                if (pp_apply_rot2q_u64(2, qmask, a[0], &terms, &cap, &n_terms, &tab) != 0) { oom = 1; break; }
                may_truncate = 1;
                break;
            case 19: /* u(theta, phi, lam) -> rz(phi), ry(theta), rz(lam) */
                if (pp_apply_rot1q_u64(2, ba, a[1], &terms, &cap, &n_terms, &tab) != 0 ||
                    pp_apply_rot1q_u64(1, ba, a[0], &terms, &cap, &n_terms, &tab) != 0 ||
                    pp_apply_rot1q_u64(2, ba, a[2], &terms, &cap, &n_terms, &tab) != 0) {
                    oom = 1;
                    break;
                }
                may_truncate = 1;
                break;
            default:
                break;
        }
        if (oom) break;

        if (n_terms > peak) peak = n_terms;
        if (damped || may_truncate) {
            pp_truncate_inplace(terms, &n_terms, tau, w_max, max_terms, &step_l2, &step_l1, &step_nd);
            if (step_nd > 0) {
                eps_hs += step_l2;
                eps_op += step_l1;
                hs_def = hypot(hs_def, step_l2);
                total_dropped += step_nd;
            }
        }
    }

    if (!oom) {
        for (size_t i = 0; i < n_terms; i++) {
            if (read_coefficient
                ? (n_init == 1 && terms[i].x == ix_ptr[0] && terms[i].z == iz_ptr[0])
                : terms[i].x == 0ULL) {
                exp_val += terms[i].c;
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (oom) {
        PyErr_NoMemory();
        goto cleanup;
    }

    result = Py_BuildValue(
        "(ddddKKK)",
        exp_val,
        eps_hs,
        eps_op,
        hs_def,
        (unsigned long long)peak,
        (unsigned long long)n_terms,
        (unsigned long long)total_dropped
    );

cleanup:
    pp_table_free(&tab);
    free(terms);
    if (ang.obj) PyBuffer_Release(&ang);
    if (q1.obj) PyBuffer_Release(&q1);
    if (q0.obj) PyBuffer_Release(&q0);
    if (op.obj) PyBuffer_Release(&op);
    if (ic.obj) PyBuffer_Release(&ic);
    if (iz.obj) PyBuffer_Release(&iz);
    if (ix.obj) PyBuffer_Release(&ix);
    return result;
}


/* -------------------------------------------------------------------------
 * GIL-free Multi-Word Bitpacked C99 Heisenberg Pauli Propagation (n_qubits >= 1)
 * Supports arbitrary qubit counts (e.g., 65..10,000+) via n_words = (n+63)>>6.
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t *x;
    uint64_t *z;
    double *c;
    size_t *order;
    uint64_t *tmp_x;
    uint64_t *tmp_z;
    double *tmp_c;
    size_t cap;
    size_t order_cap;
    size_t tmp_cap;
    size_t n_words;
} pp_terms_mw_t;

typedef struct {
    uint64_t *kx;
    uint64_t *kz;
    uint64_t *kh;
    double *val;
    uint8_t *occ;
    size_t *used;
    size_t cap;
    size_t count;
    size_t n_words;
} pp_table_mw_t;

static inline uint64_t pp_hash_mw(const uint64_t *x, const uint64_t *z, size_t n_words)
{
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t w = 0; w < n_words; ++w) {
        h ^= x[w];
        h *= UINT64_C(1099511628211);
        h ^= z[w];
        h *= UINT64_C(1099511628211);
    }
    h ^= h >> 30;
    h *= UINT64_C(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h *= UINT64_C(0x94d049bb133111eb);
    return h ^ (h >> 31);
}

static inline int pp_key_eq_mw(
    const uint64_t *ax,
    const uint64_t *az,
    const uint64_t *bx,
    const uint64_t *bz,
    size_t n_words
)
{
    for (size_t w = 0; w < n_words; ++w) {
        if (ax[w] != bx[w] || az[w] != bz[w]) {
            return 0;
        }
    }
    return 1;
}

static inline int pp_weight_exceeds_mw(
    const uint64_t *x,
    const uint64_t *z,
    size_t n_words,
    int w_max
)
{
    int wt = 0;
    for (size_t w = 0; w < n_words; ++w) {
        uint64_t u = x[w] | z[w];
        if (u) {
            wt += pp_popcount64(u);
            if (wt > w_max) {
                return 1;
            }
        }
    }
    return 0;
}

static inline int pp_is_pure_z_mw(const uint64_t *x, size_t n_words)
{
    for (size_t w = 0; w < n_words; ++w) {
        if (x[w] != 0ULL) {
            return 0;
        }
    }
    return 1;
}

static void pp_terms_mw_free(pp_terms_mw_t *p)
{
    free(p->x);
    free(p->z);
    free(p->c);
    free(p->order);
    free(p->tmp_x);
    free(p->tmp_z);
    free(p->tmp_c);
    memset(p, 0, sizeof(*p));
}

static int pp_terms_mw_ensure(pp_terms_mw_t *p, size_t need)
{
    if (need <= p->cap) {
        return 1;
    }
    size_t ncap = p->cap ? p->cap : 64;
    while (ncap < need) {
        if (ncap > (SIZE_MAX >> 1)) {
            return 0;
        }
        ncap <<= 1;
    }
    if (ncap > SIZE_MAX / p->n_words || ncap * p->n_words > SIZE_MAX / sizeof(uint64_t)) {
        return 0;
    }
    size_t words_bytes = ncap * p->n_words * sizeof(uint64_t);
    uint64_t *nx = (uint64_t *)realloc(p->x, words_bytes);
    if (!nx) return 0;
    p->x = nx;
    uint64_t *nz = (uint64_t *)realloc(p->z, words_bytes);
    if (!nz) return 0;
    p->z = nz;
    double *nc = (double *)realloc(p->c, ncap * sizeof(double));
    if (!nc) return 0;
    p->c = nc;
    p->cap = ncap;
    return 1;
}

static void pp_table_mw_free(pp_table_mw_t *t)
{
    free(t->kx);
    free(t->kz);
    free(t->kh);
    free(t->val);
    free(t->occ);
    free(t->used);
    memset(t, 0, sizeof(*t));
}

static void pp_table_mw_reset(pp_table_mw_t *t)
{
    for (size_t i = 0; i < t->count; ++i) {
        t->occ[t->used[i]] = 0;
    }
    t->count = 0;
}

static int pp_table_mw_grow(pp_table_mw_t *t, size_t min_cap)
{
    size_t ncap = t->cap ? (t->cap << 1) : 64;
    while (ncap < min_cap) {
        if (ncap > (SIZE_MAX >> 1)) {
            return 0;
        }
        ncap <<= 1;
    }
    size_t nw = t->n_words;
    if (ncap > SIZE_MAX / nw || ncap * nw > SIZE_MAX / sizeof(uint64_t)) {
        return 0;
    }
    uint64_t *nkx = (uint64_t *)malloc(ncap * nw * sizeof(uint64_t));
    uint64_t *nkz = (uint64_t *)malloc(ncap * nw * sizeof(uint64_t));
    uint64_t *nkh = (uint64_t *)malloc(ncap * sizeof(uint64_t));
    double *nval = (double *)malloc(ncap * sizeof(double));
    uint8_t *nocc = (uint8_t *)calloc(ncap, sizeof(uint8_t));
    size_t *nused = (size_t *)malloc(ncap * sizeof(size_t));
    if (!nkx || !nkz || !nkh || !nval || !nocc || !nused) {
        free(nkx); free(nkz); free(nkh); free(nval); free(nocc); free(nused);
        return 0;
    }
    size_t mask = ncap - 1;
    size_t new_count = 0;
    for (size_t i = 0; i < t->count; ++i) {
        size_t old_pos = t->used[i];
        double v = t->val[old_pos];
        if (v == 0.0) continue;
        uint64_t h = t->kh[old_pos];
        size_t pos = (size_t)h & mask;
        while (nocc[pos]) {
            pos = (pos + 1) & mask;
        }
        nocc[pos] = 1;
        memcpy(nkx + pos * nw, t->kx + old_pos * nw, nw * sizeof(uint64_t));
        memcpy(nkz + pos * nw, t->kz + old_pos * nw, nw * sizeof(uint64_t));
        nkh[pos] = h;
        nval[pos] = v;
        nused[new_count++] = pos;
    }
    free(t->kx); free(t->kz); free(t->kh); free(t->val); free(t->occ); free(t->used);
    t->kx = nkx; t->kz = nkz; t->kh = nkh; t->val = nval; t->occ = nocc; t->used = nused;
    t->cap = ncap;
    t->count = new_count;
    return 1;
}

static int pp_table_mw_add(pp_table_mw_t *t, const uint64_t *x, const uint64_t *z, double v)
{
    if (v == 0.0) return 1;
    if (t->cap == 0 || (t->count + 1) * 10 >= t->cap * 7) {
        size_t need = t->cap ? (t->cap << 1) : 64;
        if (!pp_table_mw_grow(t, need)) return 0;
    }
    size_t nw = t->n_words;
    uint64_t h = pp_hash_mw(x, z, nw);
    size_t mask = t->cap - 1;
    size_t pos = (size_t)h & mask;
    while (t->occ[pos]) {
        if (t->kh[pos] == h && pp_key_eq_mw(t->kx + pos * nw, t->kz + pos * nw, x, z, nw)) {
            t->val[pos] += v;
            return 1;
        }
        pos = (pos + 1) & mask;
    }
    t->occ[pos] = 1;
    memcpy(t->kx + pos * nw, x, nw * sizeof(uint64_t));
    memcpy(t->kz + pos * nw, z, nw * sizeof(uint64_t));
    t->kh[pos] = h;
    t->val[pos] = v;
    t->used[t->count++] = pos;
    return 1;
}

static int pp_append_table_mw(pp_terms_mw_t *pool, size_t *n_terms_io, const pp_table_mw_t *t)
{
    size_t n = *n_terms_io;
    size_t nw = pool->n_words;
    if (!pp_terms_mw_ensure(pool, n + t->count)) return 0;
    for (size_t i = 0; i < t->count; ++i) {
        size_t pos = t->used[i];
        double v = t->val[pos];
        if (v != 0.0) {
            memcpy(pool->x + n * nw, t->kx + pos * nw, nw * sizeof(uint64_t));
            memcpy(pool->z + n * nw, t->kz + pos * nw, nw * sizeof(uint64_t));
            pool->c[n] = v;
            ++n;
        }
    }
    *n_terms_io = n;
    return 1;
}

static int pp_truncate_inplace_mw(
    pp_terms_mw_t *pool,
    size_t *n_io,
    double tau,
    int w_max,
    size_t max_terms,
    double *l2_out,
    double *l1_out,
    uint64_t *nd_out
)
{
    size_t n = *n_io;
    size_t nw = pool->n_words;
    size_t kept = 0;
    double scale = 0.0, ssq = 1.0, l1 = 0.0;
    uint64_t nd = 0;
#define PP_ACCUM_L2_MW(val)                                          \
    do {                                                             \
        double _a = (val);                                           \
        if (_a > 0.0) {                                              \
            if (_a > scale) {                                        \
                double _r = scale / _a;                              \
                ssq = 1.0 + ssq * _r * _r;                           \
                scale = _a;                                          \
            } else {                                                 \
                double _r = _a / scale;                              \
                ssq += _r * _r;                                      \
            }                                                        \
        }                                                            \
    } while (0)
    for (size_t i = 0; i < n; ++i) {
        double v = pool->c[i];
        if (v == 0.0) continue;
        double av = fabs(v);
        const uint64_t *xi = pool->x + i * nw;
        const uint64_t *zi = pool->z + i * nw;
        if (av < tau || (w_max >= 0 && pp_weight_exceeds_mw(xi, zi, nw, w_max))) {
            PP_ACCUM_L2_MW(av);
            l1 += av;
            ++nd;
        } else {
            if (kept != i) {
                memcpy(pool->x + kept * nw, xi, nw * sizeof(uint64_t));
                memcpy(pool->z + kept * nw, zi, nw * sizeof(uint64_t));
                pool->c[kept] = v;
            }
            ++kept;
        }
    }
    if (kept > max_terms) {
        if (kept > pool->order_cap) {
            size_t ncap = pool->order_cap ? pool->order_cap : 64;
            while (ncap < kept) ncap <<= 1;
            size_t *ord = (size_t *)realloc(pool->order, ncap * sizeof(size_t));
            if (!ord) return 0;
            pool->order = ord;
            pool->order_cap = ncap;
        }
        if (max_terms > pool->tmp_cap) {
            size_t tcap = max_terms;
            uint64_t *tx = (uint64_t *)realloc(pool->tmp_x, tcap * nw * sizeof(uint64_t));
            if (!tx) return 0;
            pool->tmp_x = tx;
            uint64_t *tz = (uint64_t *)realloc(pool->tmp_z, tcap * nw * sizeof(uint64_t));
            if (!tz) return 0;
            pool->tmp_z = tz;
            double *tc = (double *)realloc(pool->tmp_c, tcap * sizeof(double));
            if (!tc) return 0;
            pool->tmp_c = tc;
            pool->tmp_cap = tcap;
        }
        size_t *ord = pool->order;
        uint64_t *tx = pool->tmp_x;
        uint64_t *tz = pool->tmp_z;
        double *tc = pool->tmp_c;
        for (size_t i = 0; i < kept; ++i) ord[i] = i;
        /* O(kept) Hoare quickselect partitioning top max_terms by |coeff| descending */
        if (max_terms > 0 && max_terms < kept) {
            size_t lo = 0, hi = kept - 1;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                double a0 = fabs(pool->c[ord[lo]]);
                double a1 = fabs(pool->c[ord[mid]]);
                double a2 = fabs(pool->c[ord[hi]]);
                size_t piv_idx = (a0 >= a1) ? ((a1 >= a2) ? mid : ((a0 >= a2) ? hi : lo))
                                            : ((a0 >= a2) ? lo : ((a1 >= a2) ? hi : mid));
                double piv = fabs(pool->c[ord[piv_idx]]);
                size_t tmp_s = ord[piv_idx];
                ord[piv_idx] = ord[hi];
                ord[hi] = tmp_s;
                size_t store = lo;
                for (size_t j = lo; j < hi; ++j) {
                    if (fabs(pool->c[ord[j]]) > piv) {
                        size_t t = ord[store];
                        ord[store] = ord[j];
                        ord[j] = t;
                        ++store;
                    }
                }
                tmp_s = ord[store];
                ord[store] = ord[hi];
                ord[hi] = tmp_s;
                if (store == max_terms) {
                    break;
                } else if (store < max_terms) {
                    lo = store + 1;
                } else {
                    if (store == 0) break;
                    hi = store - 1;
                }
            }
        }
        for (size_t i = max_terms; i < kept; ++i) {
            double av = fabs(pool->c[ord[i]]);
            PP_ACCUM_L2_MW(av);
            l1 += av;
            ++nd;
        }
        for (size_t i = 0; i < max_terms; ++i) {
            size_t src_i = ord[i];
            memcpy(tx + i * nw, pool->x + src_i * nw, nw * sizeof(uint64_t));
            memcpy(tz + i * nw, pool->z + src_i * nw, nw * sizeof(uint64_t));
            tc[i] = pool->c[src_i];
        }
        memcpy(pool->x, tx, max_terms * nw * sizeof(uint64_t));
        memcpy(pool->z, tz, max_terms * nw * sizeof(uint64_t));
        memcpy(pool->c, tc, max_terms * sizeof(double));
        kept = max_terms;
    }
    *n_io = kept;
    *l2_out = scale > 0.0 ? scale * sqrt(ssq) : 0.0;
    *l1_out = l1;
#undef PP_ACCUM_L2_MW
    *nd_out = nd;
    return 1;
}

static int pp_apply_rot1q_mw(
    pp_terms_mw_t *pool,
    size_t *n_io,
    pp_table_mw_t *tab,
    uint64_t *scratch_x,
    uint64_t *scratch_z,
    int axis,
    size_t wa,
    uint64_t ba,
    double theta
)
{
    double c_th = cos(theta), s_th = sin(theta);
    size_t n = *n_io;
    size_t nw = pool->n_words;
    if (fabs(s_th) <= 1e-15) {
        if (c_th < 0.0) {
            for (size_t i = 0; i < n; ++i) {
                uint64_t xv = pool->x[i * nw + wa] & ba;
                uint64_t zv = pool->z[i * nw + wa] & ba;
                int flip = (axis == 0) ? (zv != 0) : (axis == 1) ? ((xv != 0) ^ (zv != 0)) : (xv != 0);
                if (flip) pool->c[i] = -pool->c[i];
            }
        }
        return 1;
    }
    if (fabs(c_th) <= 1e-15) {
        double sgn = (s_th > 0.0) ? 1.0 : -1.0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t *xi = pool->x + i * nw;
            uint64_t *zi = pool->z + i * nw;
            uint64_t xv = xi[wa] & ba, zv = zi[wa] & ba;
            if (axis == 0) {
                if (zv) { xi[wa] ^= ba; pool->c[i] = xv ? (-sgn * pool->c[i]) : (sgn * pool->c[i]); }
            } else if (axis == 1) {
                if ((xv != 0) ^ (zv != 0)) {
                    xi[wa] ^= ba; zi[wa] ^= ba;
                    pool->c[i] = xv ? (sgn * pool->c[i]) : (-sgn * pool->c[i]);
                }
            } else {
                if (xv) { zi[wa] ^= ba; pool->c[i] = zv ? (sgn * pool->c[i]) : (-sgn * pool->c[i]); }
            }
        }
        return 1;
    }
    pp_table_mw_reset(tab);
    for (size_t i = 0; i < n; ++i) {
        uint64_t *xi = pool->x + i * nw;
        uint64_t *zi = pool->z + i * nw;
        uint64_t xv = xi[wa] & ba, zv = zi[wa] & ba;
        double v = pool->c[i];
        int anti = (axis == 0) ? (zv != 0) : (axis == 1) ? ((xv != 0) ^ (zv != 0)) : (xv != 0);
        if (!anti) {
            if (!pp_table_mw_add(tab, xi, zi, v)) return 0;
        } else {
            if (!pp_table_mw_add(tab, xi, zi, v * c_th)) return 0;
            memcpy(scratch_x, xi, nw * sizeof(uint64_t));
            memcpy(scratch_z, zi, nw * sizeof(uint64_t));
            double bv;
            if (axis == 0) {
                scratch_x[wa] ^= ba;
                bv = xv ? (-v * s_th) : (v * s_th);
            } else if (axis == 1) {
                scratch_x[wa] ^= ba; scratch_z[wa] ^= ba;
                bv = xv ? (v * s_th) : (-v * s_th);
            } else {
                scratch_z[wa] ^= ba;
                bv = zv ? (v * s_th) : (-v * s_th);
            }
            if (!pp_table_mw_add(tab, scratch_x, scratch_z, bv)) return 0;
        }
    }
    *n_io = 0;
    return pp_append_table_mw(pool, n_io, tab);
}

static int pp_apply_rot2q_mw(
    pp_terms_mw_t *pool,
    size_t *n_io,
    pp_table_mw_t *tab,
    uint64_t *scratch_x,
    uint64_t *scratch_z,
    int axis,
    size_t wa,
    uint64_t ba,
    size_t wb,
    uint64_t bb,
    double theta
)
{
    double c_th = cos(theta), s_th = sin(theta);
    size_t n = *n_io;
    size_t nw = pool->n_words;
    if (fabs(s_th) <= 1e-15) {
        if (c_th < 0.0) {
            for (size_t i = 0; i < n; ++i) {
                const uint64_t *xi = pool->x + i * nw;
                const uint64_t *zi = pool->z + i * nw;
                int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
                int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
                int anti = (axis == 0) ? (za != zb)
                         : (axis == 1) ? ((xa ^ za) != (xb ^ zb))
                         : (xa != xb);
                if (anti) pool->c[i] = -pool->c[i];
            }
        }
        return 1;
    }
    if (fabs(c_th) <= 1e-15) {
        double sgn = (s_th > 0.0) ? 1.0 : -1.0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t *xi = pool->x + i * nw;
            uint64_t *zi = pool->z + i * nw;
            int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
            int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
            if (axis == 0) {
                if (za != zb) {
                    int hx = za ? xa : xb;
                    xi[wa] ^= ba; xi[wb] ^= bb;
                    pool->c[i] = hx ? (-sgn * pool->c[i]) : (sgn * pool->c[i]);
                }
            } else if (axis == 1) {
                int ma = xa ^ za, mb = xb ^ zb;
                if (ma != mb) {
                    int hx = ma ? xa : xb;
                    xi[wa] ^= ba; xi[wb] ^= bb; zi[wa] ^= ba; zi[wb] ^= bb;
                    pool->c[i] = hx ? (sgn * pool->c[i]) : (-sgn * pool->c[i]);
                }
            } else {
                if (xa != xb) {
                    int hz = xa ? za : zb;
                    zi[wa] ^= ba; zi[wb] ^= bb;
                    pool->c[i] = hz ? (sgn * pool->c[i]) : (-sgn * pool->c[i]);
                }
            }
        }
        return 1;
    }
    pp_table_mw_reset(tab);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t *xi = pool->x + i * nw;
        const uint64_t *zi = pool->z + i * nw;
        int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
        int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
        double v = pool->c[i];
        int anti = (axis == 0) ? (za != zb)
                 : (axis == 1) ? ((xa ^ za) != (xb ^ zb))
                 : (xa != xb);
        if (!anti) {
            if (!pp_table_mw_add(tab, xi, zi, v)) return 0;
        } else {
            if (!pp_table_mw_add(tab, xi, zi, v * c_th)) return 0;
            memcpy(scratch_x, xi, nw * sizeof(uint64_t));
            memcpy(scratch_z, zi, nw * sizeof(uint64_t));
            double bv;
            if (axis == 0) {
                int hx = za ? xa : xb;
                scratch_x[wa] ^= ba; scratch_x[wb] ^= bb;
                bv = hx ? (-v * s_th) : (v * s_th);
            } else if (axis == 1) {
                int hx = (xa ^ za) ? xa : xb;
                scratch_x[wa] ^= ba; scratch_x[wb] ^= bb;
                scratch_z[wa] ^= ba; scratch_z[wb] ^= bb;
                bv = hx ? (v * s_th) : (-v * s_th);
            } else {
                int hz = xa ? za : zb;
                scratch_z[wa] ^= ba; scratch_z[wb] ^= bb;
                bv = hz ? (v * s_th) : (-v * s_th);
            }
            if (!pp_table_mw_add(tab, scratch_x, scratch_z, bv)) return 0;
        }
    }
    *n_io = 0;
    return pp_append_table_mw(pool, n_io, tab);
}

static PyObject *pauli_prop_run_mw(PyObject *self, PyObject *args)
{
    PyObject *ix_obj, *iz_obj, *ic_obj, *op_obj, *q0_obj, *q1_obj, *ang_obj;
    int n_qubits = 0, w_max = -1;
    Py_ssize_t max_terms_ss = 0;
    double tau = 0.0, depol = 0.0;
    int read_coefficient = 0;
    (void)self;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOidind|p",
            &ix_obj, &iz_obj, &ic_obj, &op_obj, &q0_obj, &q1_obj, &ang_obj,
            &n_qubits, &tau, &w_max, &max_terms_ss, &depol, &read_coefficient)) {
        return NULL;
    }
    if (n_qubits < 1 || max_terms_ss < 1 || tau < 0.0 || !isfinite(tau)
        || depol < 0.0 || depol > 1.0 || !isfinite(depol) || w_max < -1) {
        PyErr_SetString(PyExc_ValueError, "pauli_prop_run_mw: invalid configuration parameters.");
        return NULL;
    }
    size_t n_words = ((size_t)n_qubits + 63U) >> 6;
    Py_buffer ix = {0}, iz = {0}, ic = {0}, op = {0}, q0 = {0}, q1 = {0}, ang = {0};
    PyObject *result = NULL;
    pp_terms_mw_t pool = {0};
    pp_table_mw_t tab = {0};
    uint64_t *scratch_x = NULL;
    uint64_t *scratch_z = NULL;

    const int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (PyObject_GetBuffer(ix_obj, &ix, flags) < 0) goto cleanup;
    if (PyObject_GetBuffer(iz_obj, &iz, flags) < 0) goto cleanup;
    if (PyObject_GetBuffer(ic_obj, &ic, flags) < 0) goto cleanup;
    if (PyObject_GetBuffer(op_obj, &op, flags) < 0) goto cleanup;
    if (PyObject_GetBuffer(q0_obj, &q0, flags) < 0) goto cleanup;
    if (PyObject_GetBuffer(q1_obj, &q1, flags) < 0) goto cleanup;
    if (PyObject_GetBuffer(ang_obj, &ang, flags) < 0) goto cleanup;

    if (ix.ndim != 2 || iz.ndim != 2 || ic.ndim != 1 ||
        op.ndim != 1 || q0.ndim != 1 || q1.ndim != 1 || ang.ndim != 2 ||
        !is_uint64(&ix) || !is_uint64(&iz) || !is_float64(&ic) ||
        !is_int32(&op) || !is_int32(&q0) || !is_int32(&q1) || !is_float64(&ang) ||
        ix.shape[0] != ic.shape[0] || iz.shape[0] != ic.shape[0] ||
        ix.shape[1] != (Py_ssize_t)n_words || iz.shape[1] != (Py_ssize_t)n_words ||
        op.shape[0] != q0.shape[0] || op.shape[0] != q1.shape[0] ||
        ang.shape[0] != op.shape[0] || ang.shape[1] != 3) {
        PyErr_SetString(PyExc_ValueError, "pauli_prop_run_mw: invalid buffer shapes or dtypes.");
        goto cleanup;
    }
    size_t n_init = (size_t)ic.shape[0];
    size_t n_ops = (size_t)op.shape[0];

    const uint64_t *ix_p = (const uint64_t *)ix.buf;
    const uint64_t *iz_p = (const uint64_t *)iz.buf;
    const double *ic_p = (const double *)ic.buf;
    const int32_t *op_p = (const int32_t *)op.buf;
    const int32_t *q0_p = (const int32_t *)q0.buf;
    const int32_t *q1_p = (const int32_t *)q1.buf;
    const double *ang_p = (const double *)ang.buf;

    unsigned tail = (unsigned)n_qubits & 63U;
    uint64_t valid_tail = tail ? (((uint64_t)1 << tail) - 1) : UINT64_MAX;
    for (size_t i = 0; i < n_init; ++i) {
        const size_t last = i * n_words + n_words - 1;
        if (!isfinite(ic_p[i]) || ((ix_p[last] | iz_p[last]) & ~valid_tail)) {
            PyErr_SetString(PyExc_ValueError, "pauli_prop_run_mw: invalid initial Pauli term.");
            goto cleanup;
        }
    }
    for (size_t k = 0; k < n_ops; ++k) {
        int code = op_p[k];
        int qa = q0_p[k], qb = q1_p[k];
        if (code < 0 || code > 19 || qa < 0 || qa >= n_qubits ||
            qb < -1 || qb >= n_qubits) {
            PyErr_SetString(PyExc_ValueError, "pauli_prop_run_mw: invalid opcode or qubit index.");
            goto cleanup;
        }
        if (code >= 11 && code <= 18 && (qb < 0 || qb >= n_qubits || qb == qa)) {
            PyErr_SetString(PyExc_ValueError, "pauli_prop_run_mw: invalid 2Q qubit indices.");
            goto cleanup;
        }
        if (!isfinite(ang_p[3 * k]) || !isfinite(ang_p[3 * k + 1]) ||
            !isfinite(ang_p[3 * k + 2])) {
            PyErr_SetString(PyExc_ValueError, "pauli_prop_run_mw: non-finite gate angle.");
            goto cleanup;
        }
    }

    pool.n_words = n_words;
    tab.n_words = n_words;
    size_t n_terms = n_init;
    if (!pp_terms_mw_ensure(&pool, n_init > 64 ? n_init : 64)) {
        PyErr_NoMemory();
        goto cleanup;
    }
    scratch_x = (uint64_t *)malloc(n_words * sizeof(uint64_t));
    scratch_z = (uint64_t *)malloc(n_words * sizeof(uint64_t));
    if (!scratch_x || !scratch_z) {
        PyErr_NoMemory();
        goto cleanup;
    }
    if (n_init > 0) {
        memcpy(pool.x, ix_p, n_init * n_words * sizeof(uint64_t));
        memcpy(pool.z, iz_p, n_init * n_words * sizeof(uint64_t));
        memcpy(pool.c, ic_p, n_init * sizeof(double));
    }

    size_t max_terms = (size_t)max_terms_ss;
    double eps_hs = 0.0, eps_op = 0.0, hs_def = 0.0, exp_val = 0.0;
    uint64_t total_dropped = 0, peak = (uint64_t)n_init;
    int oom = 0;

    Py_BEGIN_ALLOW_THREADS
    double init_l2 = 0.0, init_l1 = 0.0;
    uint64_t init_nd = 0;
    if (!pp_truncate_inplace_mw(&pool, &n_terms, tau, w_max, max_terms, &init_l2, &init_l1, &init_nd)) {
        oom = 1;
    } else {
        if ((uint64_t)n_terms > peak) peak = (uint64_t)n_terms;
        if (init_nd > 0) {
            eps_hs = init_l2; eps_op = init_l1; hs_def = init_l2;
            total_dropped = init_nd;
        }
        double damp = 1.0 - depol;
        for (size_t k = 0; k < n_ops && n_terms > 0; ++k) {
            int code = op_p[k];
            size_t qa = (size_t)q0_p[k];
            size_t wa = qa >> 6;
            uint64_t ba = UINT64_C(1) << (qa & 63U);
            int is_2q = (code >= 11 && code <= 18);
            size_t qb = is_2q ? (size_t)q1_p[k] : 0;
            size_t wb = qb >> 6;
            uint64_t bb = is_2q ? (UINT64_C(1) << (qb & 63U)) : 0ULL;

            int hit = 0;
            for (size_t i = 0; i < n_terms; ++i) {
                uint64_t u_a = pool.x[i * n_words + wa] | pool.z[i * n_words + wa];
                if (u_a & ba) { hit = 1; break; }
                if (is_2q) {
                    uint64_t u_b = pool.x[i * n_words + wb] | pool.z[i * n_words + wb];
                    if (u_b & bb) { hit = 1; break; }
                }
            }
            if (!hit) continue;

            if (depol > 0.0) {
                for (size_t i = 0; i < n_terms; ++i) {
                    const uint64_t *xi = pool.x + i * n_words;
                    const uint64_t *zi = pool.z + i * n_words;
                    int has_a = ((xi[wa] | zi[wa]) & ba) != 0;
                    if (is_2q) {
                        int has_b = ((xi[wb] | zi[wb]) & bb) != 0;
                        if (has_a && has_b) pool.c[i] *= damp * damp;
                        else if (has_a || has_b) pool.c[i] *= damp;
                    } else if (has_a) {
                        pool.c[i] *= damp;
                    }
                }
            }

            const double *a = ang_p + 3 * k;
            int branched = 0;
            switch (code) {
            case 0:
                for (size_t i = 0; i < n_terms; ++i)
                    if (pool.z[i * n_words + wa] & ba) pool.c[i] = -pool.c[i];
                break;
            case 1:
                for (size_t i = 0; i < n_terms; ++i) {
                    int xv = (pool.x[i * n_words + wa] & ba) != 0;
                    int zv = (pool.z[i * n_words + wa] & ba) != 0;
                    if (xv ^ zv) pool.c[i] = -pool.c[i];
                }
                break;
            case 2:
                for (size_t i = 0; i < n_terms; ++i)
                    if (pool.x[i * n_words + wa] & ba) pool.c[i] = -pool.c[i];
                break;
            case 3:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    int xv = (xi[wa] & ba) != 0, zv = (zi[wa] & ba) != 0;
                    if (xv && zv) pool.c[i] = -pool.c[i];
                    else if (xv ^ zv) { xi[wa] ^= ba; zi[wa] ^= ba; }
                }
                break;
            case 4:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    if (xi[wa] & ba) {
                        int zv = (zi[wa] & ba) != 0;
                        zi[wa] ^= ba;
                        if (!zv) pool.c[i] = -pool.c[i];
                    }
                }
                break;
            case 5:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    if (xi[wa] & ba) {
                        int zv = (zi[wa] & ba) != 0;
                        zi[wa] ^= ba;
                        if (zv) pool.c[i] = -pool.c[i];
                    }
                }
                break;
            case 6:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    if (zi[wa] & ba) {
                        int xv = (xi[wa] & ba) != 0;
                        xi[wa] ^= ba;
                        if (xv) pool.c[i] = -pool.c[i];
                    }
                }
                break;
            case 7:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    if (zi[wa] & ba) {
                        int xv = (xi[wa] & ba) != 0;
                        xi[wa] ^= ba;
                        if (!xv) pool.c[i] = -pool.c[i];
                    }
                }
                break;
            case 8:
                if (!pp_apply_rot1q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 0, wa, ba, a[0])) { oom = 1; break; }
                branched = 1; break;
            case 9:
                if (!pp_apply_rot1q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 1, wa, ba, a[0])) { oom = 1; break; }
                branched = 1; break;
            case 10:
                if (!pp_apply_rot1q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 2, wa, ba, a[0])) { oom = 1; break; }
                branched = 1; break;
            case 11:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
                    int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
                    if (xa && zb && (xb == za)) pool.c[i] = -pool.c[i];
                    if (xa) xi[wb] ^= bb;
                    if (zb) zi[wa] ^= ba;
                }
                break;
            case 12:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
                    int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
                    if (xa && xb && (za == zb)) pool.c[i] = -pool.c[i];
                    if (xb) zi[wa] ^= ba;
                    if (xa) zi[wb] ^= bb;
                }
                break;
            case 13:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
                    int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
                    int idx = (xa << 3) | (za << 2) | (xb << 1) | zb;
                    if (PP_CY_DX0[idx]) xi[wa] ^= ba;
                    if (PP_CY_DZ0[idx]) zi[wa] ^= ba;
                    if (PP_CY_DX1[idx]) xi[wb] ^= bb;
                    if (PP_CY_DZ1[idx]) zi[wb] ^= bb;
                    if (PP_CY_SGN[idx] < 0) pool.c[i] = -pool.c[i];
                }
                break;
            case 14:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    int xa = (xi[wa] & ba) != 0, xb = (xi[wb] & bb) != 0;
                    int za = (zi[wa] & ba) != 0, zb = (zi[wb] & bb) != 0;
                    if (xa != xb) { xi[wa] ^= ba; xi[wb] ^= bb; }
                    if (za != zb) { zi[wa] ^= ba; zi[wb] ^= bb; }
                }
                break;
            case 15:
                for (size_t i = 0; i < n_terms; ++i) {
                    uint64_t *xi = pool.x + i * n_words;
                    uint64_t *zi = pool.z + i * n_words;
                    int xa = (xi[wa] & ba) != 0, za = (zi[wa] & ba) != 0;
                    int xb = (xi[wb] & bb) != 0, zb = (zi[wb] & bb) != 0;
                    int idx = (xa << 3) | (za << 2) | (xb << 1) | zb;
                    if (PP_ISWAP_DX0[idx]) xi[wa] ^= ba;
                    if (PP_ISWAP_DZ0[idx]) zi[wa] ^= ba;
                    if (PP_ISWAP_DX1[idx]) xi[wb] ^= bb;
                    if (PP_ISWAP_DZ1[idx]) zi[wb] ^= bb;
                    if (PP_ISWAP_SGN[idx] < 0) pool.c[i] = -pool.c[i];
                }
                break;
            case 16:
                if (!pp_apply_rot2q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 0, wa, ba, wb, bb, a[0])) { oom = 1; break; }
                branched = 1; break;
            case 17:
                if (!pp_apply_rot2q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 1, wa, ba, wb, bb, a[0])) { oom = 1; break; }
                branched = 1; break;
            case 18:
                if (!pp_apply_rot2q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 2, wa, ba, wb, bb, a[0])) { oom = 1; break; }
                branched = 1; break;
            case 19:
                if (!pp_apply_rot1q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 2, wa, ba, a[1])) { oom = 1; break; }
                if (!pp_apply_rot1q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 1, wa, ba, a[0])) { oom = 1; break; }
                if (!pp_apply_rot1q_mw(&pool, &n_terms, &tab, scratch_x, scratch_z, 2, wa, ba, a[2])) { oom = 1; break; }
                branched = 1; break;
            default:
                break;
            }
            if (oom) break;
            if ((uint64_t)n_terms > peak) peak = (uint64_t)n_terms;
            if (branched || depol > 0.0 || code == 11 || code == 12 || code == 13 || code == 15) {
                double step_l2 = 0.0, step_l1 = 0.0;
                uint64_t step_nd = 0;
                if (!pp_truncate_inplace_mw(&pool, &n_terms, tau, w_max, max_terms, &step_l2, &step_l1, &step_nd)) {
                    oom = 1;
                    break;
                }
                if (step_nd > 0) {
                    eps_hs += step_l2;
                    eps_op += step_l1;
                    hs_def = hypot(hs_def, step_l2);
                    total_dropped += step_nd;
                }
            }
        }
        if (!oom) {
            for (size_t i = 0; i < n_terms; ++i) {
                if (read_coefficient
                    ? (n_init == 1 && !memcmp(pool.x + i * n_words, ix_p, n_words * sizeof(uint64_t))
                       && !memcmp(pool.z + i * n_words, iz_p, n_words * sizeof(uint64_t)))
                    : pp_is_pure_z_mw(pool.x + i * n_words, n_words)) {
                    exp_val += pool.c[i];
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (oom) {
        PyErr_NoMemory();
        goto cleanup;
    }
    result = Py_BuildValue(
        "(ddddKKK)",
        exp_val,
        eps_hs,
        eps_op,
        hs_def,
        (unsigned long long)peak,
        (unsigned long long)n_terms,
        (unsigned long long)total_dropped
    );

cleanup:
    free(scratch_z);
    free(scratch_x);
    pp_table_mw_free(&tab);
    pp_terms_mw_free(&pool);
    if (ang.obj) PyBuffer_Release(&ang);
    if (q1.obj) PyBuffer_Release(&q1);
    if (q0.obj) PyBuffer_Release(&q0);
    if (op.obj) PyBuffer_Release(&op);
    if (ic.obj) PyBuffer_Release(&ic);
    if (iz.obj) PyBuffer_Release(&iz);
    if (ix.obj) PyBuffer_Release(&ix);
    return result;
}

/* -------------------------------------------------------------------------
 * Fused GIL-free OpenMP/SIMD Density-Matrix Gate & Superoperator Tape Engine
 * Exploits exact 2n-qubit Liouville isomorphism (ket: 0..n-1, bra: n..2n-1)
 * with zero temporary 4^n allocations and adaptive batch/inner parallelism.
 * op_type: 0=1Q superop(4x4 on q0,q0+n), 1=CX(q0,q1), 2=CZ(q0,q1),
 *          3=SWAP(q0,q1), 4=2Q unitary U(q0,q1) + U*(q0+n,q1+n).
 * ------------------------------------------------------------------------- */
static inline void density_apply_2q_unit(
    Complex *s,
    size_t dim,
    size_t two_n,
    size_t qa,
    size_t qb,
    const Complex *u,
    int par_inner
)
{
    const size_t sh0 = two_n - 1u - qa;
    const size_t sh1 = two_n - 1u - qb;
    const size_t m0 = ((size_t)1u) << sh0;
    const size_t m1 = ((size_t)1u) << sh1;
    size_t ss[2] = {sh0, sh1};
    sort_shifts_small(ss, 2);
    const size_t s_lo = ss[0], s_hi = ss[1];
    const size_t n_quads = dim >> 2u;
    const size_t m_lo = ((size_t)1u) << s_lo;
    const size_t n_blocks = n_quads >> s_lo;
    if (m_lo >= 2u && n_blocks >= 4u) {
        if (par_inner) {
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                char *p0 = (char *)(s + i0);
                char *p1 = (char *)(s + (i0 | m1));
                char *p2 = (char *)(s + (i0 | m0));
                char *p3 = (char *)(s + (i0 | m0 | m1));
                simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, m_lo, u);
            }
        } else {
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                char *p0 = (char *)(s + i0);
                char *p1 = (char *)(s + (i0 | m1));
                char *p2 = (char *)(s + (i0 | m0));
                char *p3 = (char *)(s + (i0 | m0 | m1));
                simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, m_lo, u);
            }
        }
    } else if (m_lo >= 2u) {
        if (par_inner) {
            const size_t n_chunks = 64u;
            const size_t chunk = (m_lo + n_chunks - 1u) / n_chunks;
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t c = 0; c < n_chunks; ++c) {
                    const size_t off = c * chunk;
                    if (off < m_lo) {
                        const size_t cnt = (off + chunk <= m_lo) ? chunk : (m_lo - off);
                        char *p0 = (char *)(s + i0 + off);
                        char *p1 = (char *)(s + (i0 | m1) + off);
                        char *p2 = (char *)(s + (i0 | m0) + off);
                        char *p3 = (char *)(s + (i0 | m0 | m1) + off);
                        simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, cnt, u);
                    }
                }
            }
        } else {
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                char *p0 = (char *)(s + i0);
                char *p1 = (char *)(s + (i0 | m1));
                char *p2 = (char *)(s + (i0 | m0));
                char *p3 = (char *)(s + (i0 | m0 | m1));
                simd_apply_2q_range_hoisted(p0, p1, p2, p3, p0, p1, p2, p3, m_lo, u);
            }
        }
    } else {
        if (par_inner) {
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t k = 0; k < n_quads; ++k) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                const size_t idx[4] = {i0, i0 | m1, i0 | m0, i0 | m0 | m1};
                const double ar0 = s[idx[0]].real, ai0 = s[idx[0]].imag;
                const double ar1 = s[idx[1]].real, ai1 = s[idx[1]].imag;
                const double ar2 = s[idx[2]].real, ai2 = s[idx[2]].imag;
                const double ar3 = s[idx[3]].real, ai3 = s[idx[3]].imag;
                for (int row = 0; row < 4; ++row) {
                    const Complex *ur = u + 4 * row;
                    s[idx[row]].real =
                        (ur[0].real * ar0 - ur[0].imag * ai0) +
                        (ur[1].real * ar1 - ur[1].imag * ai1) +
                        (ur[2].real * ar2 - ur[2].imag * ai2) +
                        (ur[3].real * ar3 - ur[3].imag * ai3);
                    s[idx[row]].imag =
                        (ur[0].real * ai0 + ur[0].imag * ar0) +
                        (ur[1].real * ai1 + ur[1].imag * ar1) +
                        (ur[2].real * ai2 + ur[2].imag * ar2) +
                        (ur[3].real * ai3 + ur[3].imag * ar3);
                }
            }
        } else {
            for (size_t k = 0; k < n_quads; ++k) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                const size_t idx[4] = {i0, i0 | m1, i0 | m0, i0 | m0 | m1};
                const double ar0 = s[idx[0]].real, ai0 = s[idx[0]].imag;
                const double ar1 = s[idx[1]].real, ai1 = s[idx[1]].imag;
                const double ar2 = s[idx[2]].real, ai2 = s[idx[2]].imag;
                const double ar3 = s[idx[3]].real, ai3 = s[idx[3]].imag;
                for (int row = 0; row < 4; ++row) {
                    const Complex *ur = u + 4 * row;
                    s[idx[row]].real =
                        (ur[0].real * ar0 - ur[0].imag * ai0) +
                        (ur[1].real * ar1 - ur[1].imag * ai1) +
                        (ur[2].real * ar2 - ur[2].imag * ai2) +
                        (ur[3].real * ar3 - ur[3].imag * ai3);
                    s[idx[row]].imag =
                        (ur[0].real * ai0 + ur[0].imag * ar0) +
                        (ur[1].real * ai1 + ur[1].imag * ar1) +
                        (ur[2].real * ai2 + ur[2].imag * ar2) +
                        (ur[3].real * ai3 + ur[3].imag * ar3);
                }
            }
        }
    }
}

static inline void density_swap_ranges(Complex *a, Complex *b, size_t cnt)
{
    for (size_t i = 0; i < cnt; ++i) {
        Complex tmp = a[i];
        a[i] = b[i];
        b[i] = tmp;
    }
}

static inline void density_negate_range(Complex *a, size_t cnt)
{
    for (size_t i = 0; i < cnt; ++i) {
        a[i].real = -a[i].real;
        a[i].imag = -a[i].imag;
    }
}

static inline void density_apply_perm_2q(
    Complex *s,
    size_t dim,
    size_t two_n,
    size_t qa,
    size_t qb,
    int kind, /* 1=CX(qa,qb), 2=CZ(qa,qb), 3=SWAP(qa,qb) */
    int par_inner
)
{
    const size_t sh0 = two_n - 1u - qa;
    const size_t sh1 = two_n - 1u - qb;
    const size_t m0 = ((size_t)1u) << sh0;
    const size_t m1 = ((size_t)1u) << sh1;
    size_t ss[2] = {sh0, sh1};
    sort_shifts_small(ss, 2);
    const size_t s_lo = ss[0], s_hi = ss[1];
    const size_t n_quads = dim >> 2u;
    const size_t m_lo = ((size_t)1u) << s_lo;
    const size_t n_blocks = n_quads >> s_lo;
    if (m_lo >= 2u && n_blocks >= 4u) {
        if (par_inner) {
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                if (kind == 1) {
                    density_swap_ranges(s + (i0 | m0), s + (i0 | m0 | m1), m_lo);
                } else if (kind == 2) {
                    density_negate_range(s + (i0 | m0 | m1), m_lo);
                } else {
                    density_swap_ranges(s + (i0 | m1), s + (i0 | m0), m_lo);
                }
            }
        } else {
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                if (kind == 1) {
                    density_swap_ranges(s + (i0 | m0), s + (i0 | m0 | m1), m_lo);
                } else if (kind == 2) {
                    density_negate_range(s + (i0 | m0 | m1), m_lo);
                } else {
                    density_swap_ranges(s + (i0 | m1), s + (i0 | m0), m_lo);
                }
            }
        }
    } else if (m_lo >= 2u) {
        if (par_inner) {
            const size_t n_chunks = 64u;
            const size_t chunk = (m_lo + n_chunks - 1u) / n_chunks;
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t c = 0; c < n_chunks; ++c) {
                    const size_t off = c * chunk;
                    if (off < m_lo) {
                        const size_t cnt = (off + chunk <= m_lo) ? chunk : (m_lo - off);
                        if (kind == 1) {
                            density_swap_ranges(s + (i0 | m0) + off, s + (i0 | m0 | m1) + off, cnt);
                        } else if (kind == 2) {
                            density_negate_range(s + (i0 | m0 | m1) + off, cnt);
                        } else {
                            density_swap_ranges(s + (i0 | m1) + off, s + (i0 | m0) + off, cnt);
                        }
                    }
                }
            }
        } else {
            for (size_t bk = 0; bk < n_blocks; ++bk) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(bk << s_lo, s_lo), s_hi);
                if (kind == 1) {
                    density_swap_ranges(s + (i0 | m0), s + (i0 | m0 | m1), m_lo);
                } else if (kind == 2) {
                    density_negate_range(s + (i0 | m0 | m1), m_lo);
                } else {
                    density_swap_ranges(s + (i0 | m1), s + (i0 | m0), m_lo);
                }
            }
        }
    } else {
        if (par_inner) {
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t k = 0; k < n_quads; ++k) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                if (kind == 1) {
                    Complex tmp = s[i0 | m0];
                    s[i0 | m0] = s[i0 | m0 | m1];
                    s[i0 | m0 | m1] = tmp;
                } else if (kind == 2) {
                    s[i0 | m0 | m1].real = -s[i0 | m0 | m1].real;
                    s[i0 | m0 | m1].imag = -s[i0 | m0 | m1].imag;
                } else {
                    Complex tmp = s[i0 | m1];
                    s[i0 | m1] = s[i0 | m0];
                    s[i0 | m0] = tmp;
                }
            }
        } else {
            for (size_t k = 0; k < n_quads; ++k) {
                const size_t i0 = insert_zero_bit(insert_zero_bit(k, s_lo), s_hi);
                if (kind == 1) {
                    Complex tmp = s[i0 | m0];
                    s[i0 | m0] = s[i0 | m0 | m1];
                    s[i0 | m0 | m1] = tmp;
                } else if (kind == 2) {
                    s[i0 | m0 | m1].real = -s[i0 | m0 | m1].real;
                    s[i0 | m0 | m1].imag = -s[i0 | m0 | m1].imag;
                } else {
                    Complex tmp = s[i0 | m1];
                    s[i0 | m1] = s[i0 | m0];
                    s[i0 | m0] = tmp;
                }
            }
        }
    }
}

static PyObject *execute_density_tape(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *rho_obj, *op_obj, *q_obj, *mat_obj, *off_obj;
    if (!PyArg_ParseTuple(args, "OOOOO", &rho_obj, &op_obj, &q_obj, &mat_obj, &off_obj)) {
        return NULL;
    }

    Py_buffer rho_buf = {0}, op_buf = {0}, q_buf = {0}, mat_buf = {0}, off_buf = {0};
    const int rflags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    const int wflags = PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;

    if (PyObject_GetBuffer(rho_obj, &rho_buf, wflags) ||
        PyObject_GetBuffer(op_obj, &op_buf, rflags) ||
        PyObject_GetBuffer(q_obj, &q_buf, rflags) ||
        PyObject_GetBuffer(mat_obj, &mat_buf, rflags) ||
        PyObject_GetBuffer(off_obj, &off_buf, rflags)) {
        goto cleanup;
    }

    if (!is_complex128(&rho_buf) || (rho_buf.ndim != 1 && rho_buf.ndim != 2) ||
        !is_int32(&op_buf) || op_buf.ndim != 1 ||
        !is_int32(&q_buf) || q_buf.ndim != 2 || q_buf.shape[1] != 2 ||
        !is_complex128(&mat_buf) || mat_buf.ndim != 1 ||
        !is_int64(&off_buf) || off_buf.ndim != 1 ||
        q_buf.shape[0] != op_buf.shape[0] || off_buf.shape[0] != op_buf.shape[0]) {
        PyErr_SetString(PyExc_ValueError, "Invalid buffer shapes or dtypes for execute_density_tape.");
        goto cleanup;
    }
    if (overlap(&rho_buf, &op_buf) || overlap(&rho_buf, &q_buf) ||
        overlap(&rho_buf, &mat_buf) || overlap(&rho_buf, &off_buf)) {
        PyErr_SetString(PyExc_ValueError, "Overlapping buffers in execute_density_tape.");
        goto cleanup;
    }
    if (!finite_buffer(&rho_buf) || !finite_buffer(&mat_buf)) {
        PyErr_SetString(PyExc_ValueError, "execute_density_tape requires finite density and operator matrix entries.");
        goto cleanup;
    }

    size_t rows = (rho_buf.ndim == 2) ? (size_t)rho_buf.shape[0] : 1u;
    size_t dim = (rho_buf.ndim == 2) ? (size_t)rho_buf.shape[1] : (size_t)rho_buf.shape[0];
    if (dim < 4u || (dim & (dim - 1u)) != 0u) {
        PyErr_SetString(PyExc_ValueError, "Density matrix dimension must be 4^n (n >= 1).");
        goto cleanup;
    }
    size_t two_n = 0u;
    for (size_t tmp = dim; tmp > 1u; tmp >>= 1u) {
        two_n++;
    }
    if ((two_n & 1u) != 0u) {
        PyErr_SetString(PyExc_ValueError, "Density matrix dimension must be an even power of 2 (4^n).");
        goto cleanup;
    }
    size_t n = two_n >> 1u;
    size_t n_ops = (size_t)op_buf.shape[0];
    size_t mat_len = (size_t)mat_buf.shape[0];

    const int32_t *op_ptr = (const int32_t *)op_buf.buf;
    const int32_t *q_ptr = (const int32_t *)q_buf.buf;
    const Complex *mat_ptr = (const Complex *)mat_buf.buf;
    const int64_t *off_ptr = (const int64_t *)off_buf.buf;
    Complex *base_rho = (Complex *)rho_buf.buf;

    for (size_t g = 0; g < n_ops; ++g) {
        int32_t kind = op_ptr[g];
        int32_t qa = q_ptr[2u * g];
        int32_t qb = q_ptr[2u * g + 1u];
        if (kind < 0 || kind > 4) {
            PyErr_SetString(PyExc_ValueError, "Invalid op_type in execute_density_tape (expected 0..4).");
            goto cleanup;
        }
        if (qa < 0 || (size_t)qa >= n) {
            PyErr_SetString(PyExc_ValueError, "q0 out of range in execute_density_tape.");
            goto cleanup;
        }
        if (kind >= 1 && (qb < 0 || (size_t)qb >= n || qa == qb)) {
            PyErr_SetString(PyExc_ValueError, "Invalid 2-qubit target indices in execute_density_tape.");
            goto cleanup;
        }
        if (kind == 0 || kind == 4) {
            int64_t off = off_ptr[g];
            if (off < 0 || (size_t)off > mat_len || mat_len - (size_t)off < 16u) {
                PyErr_SetString(PyExc_ValueError, "Matrix offset out of range in execute_density_tape.");
                goto cleanup;
            }
        }
    }

    if (rows > 0u && n_ops > 0u) {
        const int par_batch = (rows >= 2u && dim >= 64u);
        const int par_inner = (!par_batch && dim >= 4096u);
        Py_BEGIN_ALLOW_THREADS
        if (par_batch) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (size_t r = 0; r < rows; ++r) {
                Complex *s = base_rho + r * dim;
                Complex u_conj[16];
                for (size_t g = 0; g < n_ops; ++g) {
                    const int32_t kind = op_ptr[g];
                    const size_t qa = (size_t)q_ptr[2u * g];
                    if (kind == 0) {
                        const Complex *u = mat_ptr + (size_t)off_ptr[g];
                        density_apply_2q_unit(s, dim, two_n, qa, qa + n, u, 0);
                    } else if (kind == 1 || kind == 2 || kind == 3) {
                        const size_t qb = (size_t)q_ptr[2u * g + 1u];
                        density_apply_perm_2q(s, dim, two_n, qa, qb, kind, 0);
                        density_apply_perm_2q(s, dim, two_n, qa + n, qb + n, kind, 0);
                    } else {
                        const size_t qb = (size_t)q_ptr[2u * g + 1u];
                        const Complex *u = mat_ptr + (size_t)off_ptr[g];
                        for (int j = 0; j < 16; ++j) {
                            u_conj[j].real = u[j].real;
                            u_conj[j].imag = -u[j].imag;
                        }
                        density_apply_2q_unit(s, dim, two_n, qa, qb, u, 0);
                        density_apply_2q_unit(s, dim, two_n, qa + n, qb + n, u_conj, 0);
                    }
                }
            }
        } else {
#ifdef _OPENMP
            #pragma omp parallel if(par_inner)
#endif
            {
                Complex u_conj[16];
                for (size_t r = 0; r < rows; ++r) {
                    Complex *s = base_rho + r * dim;
                    for (size_t g = 0; g < n_ops; ++g) {
                        const int32_t kind = op_ptr[g];
                        const size_t qa = (size_t)q_ptr[2u * g];
                        if (kind == 0) {
                            const Complex *u = mat_ptr + (size_t)off_ptr[g];
                            density_apply_2q_unit(s, dim, two_n, qa, qa + n, u, par_inner);
                        } else if (kind == 1 || kind == 2 || kind == 3) {
                            const size_t qb = (size_t)q_ptr[2u * g + 1u];
                            density_apply_perm_2q(s, dim, two_n, qa, qb, kind, par_inner);
                            density_apply_perm_2q(s, dim, two_n, qa + n, qb + n, kind, par_inner);
                        } else {
                            const size_t qb = (size_t)q_ptr[2u * g + 1u];
                            const Complex *u = mat_ptr + (size_t)off_ptr[g];
                            for (int j = 0; j < 16; ++j) {
                                u_conj[j].real = u[j].real;
                                u_conj[j].imag = -u[j].imag;
                            }
                            density_apply_2q_unit(s, dim, two_n, qa, qb, u, par_inner);
                            density_apply_2q_unit(s, dim, two_n, qa + n, qb + n, u_conj, par_inner);
                        }
                    }
                }
            }
        }
        Py_END_ALLOW_THREADS
    }

    PyBuffer_Release(&rho_buf);
    PyBuffer_Release(&op_buf);
    PyBuffer_Release(&q_buf);
    PyBuffer_Release(&mat_buf);
    PyBuffer_Release(&off_buf);
    Py_RETURN_NONE;

cleanup:
    if (rho_buf.obj) PyBuffer_Release(&rho_buf);
    if (op_buf.obj) PyBuffer_Release(&op_buf);
    if (q_buf.obj) PyBuffer_Release(&q_buf);
    if (mat_buf.obj) PyBuffer_Release(&mat_buf);
    if (off_buf.obj) PyBuffer_Release(&off_buf);
    return NULL;
}


static inline int _ctz64(uint64_t v)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(v);
#else
    int c = 0;
    while ((v & 1ULL) == 0ULL) {
        v >>= 1;
        ++c;
    }
    return c;
#endif
}

static PyObject *diagonal_exp_mw(PyObject *self, PyObject *args)
{
    PyObject *out_obj, *w_obj, *msk_obj;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOO", &out_obj, &w_obj, &msk_obj)) {
        return NULL;
    }
    Py_buffer out_buf, w_buf, msk_buf;
    if (PyObject_GetBuffer(out_obj, &out_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        return NULL;
    }
    if (PyObject_GetBuffer(w_obj, &w_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&out_buf);
        return NULL;
    }
    if (PyObject_GetBuffer(msk_obj, &msk_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&w_buf);
        PyBuffer_Release(&out_buf);
        return NULL;
    }
    if (out_buf.ndim != 2 || msk_buf.ndim != 2 || w_buf.ndim != 1 ||
        out_buf.itemsize != 8 || msk_buf.itemsize != 8 || w_buf.itemsize != 8 ||
        out_buf.shape[0] != w_buf.shape[0] || out_buf.shape[1] != msk_buf.shape[1]) {
        PyBuffer_Release(&msk_buf);
        PyBuffer_Release(&w_buf);
        PyBuffer_Release(&out_buf);
        PyErr_SetString(PyExc_ValueError, "diagonal_exp_mw expects (K, W) uint64, (K,) float64, (P, W) uint64.");
        return NULL;
    }
    const Py_ssize_t K = out_buf.shape[0];
    const Py_ssize_t nw = out_buf.shape[1];
    const Py_ssize_t P = msk_buf.shape[0];
    PyObject *res_bytes = PyBytes_FromStringAndSize(NULL, P * (Py_ssize_t)sizeof(double));
    if (!res_bytes) {
        PyBuffer_Release(&msk_buf);
        PyBuffer_Release(&w_buf);
        PyBuffer_Release(&out_buf);
        return NULL;
    }
    const uint64_t *outcomes = (const uint64_t *)out_buf.buf;
    const double *weights = (const double *)w_buf.buf;
    const uint64_t *masks = (const uint64_t *)msk_buf.buf;
    double *out_exp = (double *)PyBytes_AsString(res_bytes);

    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t p;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(P * K >= 32768)
#endif
    for (p = 0; p < P; ++p) {
        const uint64_t *mp = masks + p * nw;
        double odd = 0.0;
        for (Py_ssize_t i = 0; i < K; ++i) {
            const uint64_t *oi = outcomes + i * nw;
            unsigned int parity = 0U;
            for (Py_ssize_t w = 0; w < nw; ++w) {
                uint64_t v = oi[w] & mp[w];
                if (v) {
                    parity ^= (unsigned int)pp_popcount64(v);
                }
            }
            if (parity & 1U) {
                odd += weights[i];
            }
        }
        out_exp[p] = 1.0 - 2.0 * odd;
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&msk_buf);
    PyBuffer_Release(&w_buf);
    PyBuffer_Release(&out_buf);
    return res_bytes;
}

static PyObject *pauli_comm_qwc_mw(PyObject *self, PyObject *args)
{
    PyObject *xs_obj, *zs_obj;
    int mode = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOi", &xs_obj, &zs_obj, &mode)) {
        return NULL;
    }
    Py_buffer xs_buf, zs_buf;
    if (PyObject_GetBuffer(xs_obj, &xs_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        return NULL;
    }
    if (PyObject_GetBuffer(zs_obj, &zs_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&xs_buf);
        return NULL;
    }
    if (xs_buf.ndim != 2 || zs_buf.ndim != 2 || xs_buf.itemsize != 8 || zs_buf.itemsize != 8 ||
        xs_buf.shape[0] != zs_buf.shape[0] || xs_buf.shape[1] != zs_buf.shape[1]) {
        PyBuffer_Release(&zs_buf);
        PyBuffer_Release(&xs_buf);
        PyErr_SetString(PyExc_ValueError, "pauli_comm_qwc_mw expects equal-shape (M, W) uint64 arrays.");
        return NULL;
    }
    const Py_ssize_t M = xs_buf.shape[0];
    const Py_ssize_t nw = xs_buf.shape[1];
    PyObject *res_bytes = PyBytes_FromStringAndSize(NULL, M * M);
    if (!res_bytes) {
        PyBuffer_Release(&zs_buf);
        PyBuffer_Release(&xs_buf);
        return NULL;
    }
    const uint64_t *xs = (const uint64_t *)xs_buf.buf;
    const uint64_t *zs = (const uint64_t *)zs_buf.buf;
    uint8_t *mat = (uint8_t *)PyBytes_AsString(res_bytes);

    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16) if(M >= 128)
#endif
    for (i = 0; i < M; ++i) {
        const uint64_t *xi = xs + i * nw;
        const uint64_t *zi = zs + i * nw;
        mat[i * M + i] = 1;
        if (mode == 0) {
            for (Py_ssize_t j = i + 1; j < M; ++j) {
                const uint64_t *xj = xs + j * nw;
                const uint64_t *zj = zs + j * nw;
                unsigned int parity = 0U;
                for (Py_ssize_t w = 0; w < nw; ++w) {
                    uint64_t v = (xi[w] & zj[w]) ^ (zi[w] & xj[w]);
                    if (v) {
                        parity ^= (unsigned int)pp_popcount64(v);
                    }
                }
                uint8_t ok = (uint8_t)((parity & 1U) == 0U);
                mat[i * M + j] = ok;
                mat[j * M + i] = ok;
            }
        } else {
            for (Py_ssize_t j = i + 1; j < M; ++j) {
                const uint64_t *xj = xs + j * nw;
                const uint64_t *zj = zs + j * nw;
                uint8_t ok = 1;
                for (Py_ssize_t w = 0; w < nw; ++w) {
                    uint64_t shared = (xi[w] | zi[w]) & (xj[w] | zj[w]);
                    if (shared & ((xi[w] ^ xj[w]) | (zi[w] ^ zj[w]))) {
                        ok = 0;
                        break;
                    }
                }
                mat[i * M + j] = ok;
                mat[j * M + i] = ok;
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&zs_buf);
    PyBuffer_Release(&xs_buf);
    return res_bytes;
}

static PyObject *combinadic_rank_mw(PyObject *self, PyObject *args)
{
    PyObject *st_obj, *pas_obj;
    int k = 0;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOi", &st_obj, &pas_obj, &k)) {
        return NULL;
    }
    Py_buffer st_buf, pas_buf;
    if (PyObject_GetBuffer(st_obj, &st_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        return NULL;
    }
    if (PyObject_GetBuffer(pas_obj, &pas_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
        PyBuffer_Release(&st_buf);
        return NULL;
    }
    if (st_buf.ndim != 2 || pas_buf.ndim != 2 || st_buf.itemsize != 8 || pas_buf.itemsize != 8) {
        PyBuffer_Release(&pas_buf);
        PyBuffer_Release(&st_buf);
        PyErr_SetString(PyExc_ValueError, "combinadic_rank_mw expects (N, W) uint64 and (n+1, k+2) int64.");
        return NULL;
    }
    const Py_ssize_t N = st_buf.shape[0];
    const Py_ssize_t nw = st_buf.shape[1];
    const Py_ssize_t p_rows = pas_buf.shape[0];
    const Py_ssize_t p_cols = pas_buf.shape[1];
    PyObject *res_bytes = PyBytes_FromStringAndSize(NULL, N * (Py_ssize_t)sizeof(int64_t));
    if (!res_bytes) {
        PyBuffer_Release(&pas_buf);
        PyBuffer_Release(&st_buf);
        return NULL;
    }
    const uint64_t *states = (const uint64_t *)st_buf.buf;
    const int64_t *pascal = (const int64_t *)pas_buf.buf;
    int64_t *ranks = (int64_t *)PyBytes_AsString(res_bytes);
    (void)k;

    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(N >= 16384)
#endif
    for (i = 0; i < N; ++i) {
        const uint64_t *row = states + i * nw;
        int64_t r = 0;
        Py_ssize_t j = 1;
        for (Py_ssize_t w = 0; w < nw; ++w) {
            uint64_t v = row[w];
            Py_ssize_t base = w << 6;
            while (v) {
                Py_ssize_t bp = base + (Py_ssize_t)_ctz64(v);
                if (bp < p_rows && j < p_cols) {
                    r += pascal[bp * p_cols + j];
                }
                ++j;
                v &= v - 1ULL;
            }
        }
        ranks[i] = r;
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&pas_buf);
    PyBuffer_Release(&st_buf);
    return res_bytes;
}

#include "_state_transfer.h"

static PyMethodDef methods[] = {
    {"born_readout", born_readout, METH_VARARGS,
     "Evaluate a grid of Born probabilities for Hermitian effects."},
    {"state_transfer_loss", state_transfer_loss, METH_VARARGS,
     "Contract a shared quantum state and accumulate its exact log-loss gradient."},
    {"small_complex_matmul", small_complex_matmul, METH_VARARGS,
     "Multiply batches of small complex128 matrices with an optional shared operand."},
    {"apply_two_qubit_batch", apply_two_qubit_batch, METH_VARARGS,
     "Apply an arbitrary 2-qubit 4x4 gate in-place to finite complex128 buffers."},
    {"apply_four_qubit_batch", apply_four_qubit_batch, METH_VARARGS,
     "Apply a 4-qubit 16x16 gate in-place to finite complex128 buffers."},
    {"probabilities_batch", probabilities_batch, METH_VARARGS,
     "Compute float64 modulus-squared probabilities from complex128 state in a single pass."},
    {"apply", apply, METH_VARARGS, "Apply a 1Q/2Q gate to separate finite complex128 buffers."},
    {"apply_three_qubit_batch", apply_three_qubit_batch, METH_VARARGS,
     "Apply a 3-qubit 8x8 gate (in-place or out-of-place) to finite complex128 buffers."},
    {"apply_rz", apply_rz, METH_VARARGS, "Apply in-place RZ(theta) phase gate to complex128 state."},
    {"apply_rzz", apply_rzz, METH_VARARGS, "Apply in-place RZZ(theta) phase gate to complex128 state."},
    {"apply_cz", apply_cz, METH_VARARGS, "Apply in-place CZ phase gate touching only 25% of amplitudes."},
    {"apply_diagonal_block", apply_diagonal_block, METH_VARARGS,
     "Apply a fused block of commuting diagonal gates in-place in one O(2^n) pass."},
    {"pauli_expectation_batch", pauli_expectation_batch, METH_VARARGS,
     "Compute <psi|P_m|psi> for M Pauli strings in O(2^n) with Neumaier summation."},
    {"pauli_inner_product_batch", pauli_inner_product_batch, METH_VARARGS,
     "Compute Re/Im(<bra|P_m|ket>) for M Pauli strings in O(2^n) with Neumaier summation."},
    {"expectation_pauli_z_batch", expectation_pauli_z_batch, METH_VARARGS,
     "Compute <psi|Z_m|psi> for M Z-basis masks in a single AVX2/OpenMP pass."},
    {"apply_diagonal_phase_batch", apply_diagonal_phase_batch, METH_VARARGS,
     "Apply arbitrary complex128 diagonal phase multiplication in-place across (rows, dim) states."},
    {"apply_grover_power", apply_grover_power, METH_VARARGS,
     "Apply fused in-place Grover iterate Q^power = ((2|psi_a><psi_a| - I) S_chi)^power."},
    {"state_overlap_gram", state_overlap_gram, METH_VARARGS,
     "Compute Hermitian overlap Gram matrix G_ij = <psi_i|psi_j> in half-FLOP OpenMP/Neumaier C99."},
    {"fubini_study_gram", fubini_study_gram, METH_VARARGS,
     "Compute exact symmetric real Fubini-Study metric tensor g_ij = Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>) in C99."},
    {"apply_pauli_rotation", apply_pauli_rotation, METH_VARARGS,
     "Apply matrix-free in-place k-body Pauli exponential exp(-i*(angle/2)*P) in O(2^n) C99."},
    {"meyer_wallach_purity_batch", meyer_wallach_purity_batch, METH_VARARGS,
     "Compute exact Meyer-Wallach global entanglement Q(|psi_b>) in O(B*n*2^n) C99 with Neumaier summation."},
    {"pauli_commutator_gradient_batch", pauli_commutator_gradient_batch, METH_VARARGS,
     "Compute matrix-free ADAPT-QNN commutator gradients g_m = 2*Im(<chi|P_m|psi>) in O(M*2^n) C99."},
    {"density_pauli_expectation_batch", density_pauli_expectation_batch, METH_VARARGS,
     "Compute matrix-free density-matrix Pauli expectations Tr(rho P_m) in O(M*2^n) C99."},
    {"apply_depolarizing_density_1q", apply_depolarizing_density_1q, METH_VARARGS,
     "Apply exact in-place 1-qubit depolarizing channel E_p(rho) in one closed-form O(4^n) C99 pass."},
    {"apply_amplitude_damping_density_1q", apply_amplitude_damping_density_1q, METH_VARARGS,
     "Apply exact in-place 1-qubit T1 amplitude damping channel E_gamma(rho) in O(4^n) C99."},
    {"apply_phase_damping_density_1q", apply_phase_damping_density_1q, METH_VARARGS,
     "Apply exact in-place 1-qubit T2 pure phase damping channel E_gamma(rho) in O(4^n) C99."},
    {"apply_bit_flip_density_1q", apply_bit_flip_density_1q, METH_VARARGS,
     "Apply exact in-place 1-qubit bit-flip channel E_p(rho) = (1-p)rho + p X rho X in O(4^n) C99."},
    {"apply_phase_flip_density_1q", apply_phase_flip_density_1q, METH_VARARGS,
     "Apply exact in-place 1-qubit phase-flip channel E_p(rho) = (1-p)rho + p Z rho Z in O(4^n) C99."},
    {"apply_depolarizing_density_2q", apply_depolarizing_density_2q, METH_VARARGS,
     "Apply exact in-place 2-qubit 15-Pauli depolarizing channel E_p^(2)(rho) in one O(4^n) C99 pass."},
    {"state_density_fidelity_batch", state_density_fidelity_batch, METH_VARARGS,
     "Compute batched state-density fidelities F_b = Re(<psi_b|rho|psi_b>) via Hermitian upper-triangle Neumaier C99."},
    {"apply_generalized_amplitude_damping_density_1q", apply_generalized_amplitude_damping_density_1q, METH_VARARGS,
     "Apply exact finite-temperature 1-qubit Generalized Amplitude Damping (GAD) channel in O(4^n) C99."},
    {"execute_gate_tape", execute_gate_tape, METH_VARARGS,
     "Execute an entire fused 1Q/2Q/3Q/4Q gate tape in-place in one C99/OpenMP call."},
    {"apply_phase_table", apply_phase_table, METH_VARARGS,
     "Multiply complex128 state in-place by a 2^k diagonal phase table in one O(2^n) pass."},
    {"adjoint_vjp_tape", adjoint_vjp_tape, METH_VARARGS,
     "Single-call C99 fused reverse-mode adjoint VJP engine across 1Q/2Q gate tapes."},
    {"mps_apply_1q_site", mps_apply_1q_site, METH_VARARGS,
     "Apply a 2x2 unitary in-place to an MPS site tensor (chi_L, 2, chi_R) via SIMD/OpenMP C99."},
    {"mps_contract_2q_gate", mps_contract_2q_gate, METH_VARARGS,
     "Fused zero-intermediate C99 contraction of adjacent MPS sites with a 4x4 gate directly into (2*chi_L, 2*chi_R) SVD layout."},
    {"mps_move_center_step", mps_move_center_step, METH_VARARGS,
     "Single-call C99 Complex Householder Thin-QR + fused bond contraction for MPS orthogonality center sweeping."},
    {"mps_transfer_left", mps_transfer_left, METH_VARARGS,
     "Single-call C99 MPS Pauli transfer-matrix contraction E' = sum P_st A_s^H E A_t."},
    {"mps_transfer_right", mps_transfer_right, METH_VARARGS,
     "Single-call C99 MPS right-environment Pauli transfer contraction E' = sum P_st A_s E A_t^H."},
    {"mps_pauli_expectation_batch", mps_pauli_expectation_batch, METH_VARARGS,
     "Single-call C99/OpenMP batched multi-term Pauli expectation evaluation on an N-site MPS."},
    {"fwht_real_batch", fwht_real_batch, METH_VARARGS,
     "In-place L1-cache-blocked OpenMP C99 Fast Walsh-Hadamard Transform across (B, 2^n) float64 arrays."},
    {"fwht_complex_batch", fwht_complex_batch, METH_VARARGS,
     "In-place L1-cache-blocked OpenMP C99 Complex Fast Walsh-Hadamard Transform H^n |psi> across (B, 2^n) complex128 states."},
    {"ising_cost_diag_batch", ising_cost_diag_batch, METH_VARARGS,
     "Chunked OpenMP Gray-code incremental C99 Ising/QUBO cost-diagonal evaluator in zero temporary memory."},
    {"csr_chebyshev_expm_batch", csr_chebyshev_expm_batch, METH_VARARGS,
     "Fused GIL-free OpenMP C99 sparse-CSR Chebyshev recurrence sum_k c_k T_k(A) X across arbitrary graph/Hilbert dimensions."},
    {"simulated_bifurcation_ising_batch", simulated_bifurcation_ising_batch, METH_VARARGS,
     "GIL-free OpenMP C99 Discrete Simulated Bifurcation (dSB) solver across arbitrary-N Ising/QUBO spins."},
    {"qaoa_ising_adjoint_grad", qaoa_ising_adjoint_grad, METH_VARARGS,
     "Exact O(p*2^n) GIL-free OpenMP C99 reverse-mode adjoint gradient engine for p-layer QAOA Ising circuits."},
    {"qaoa_ising_layer_batch", qaoa_ising_layer_batch, METH_VARARGS,
     "Fused GIL-free OpenMP C99 p-layer QAOA Ising cost-phase + n-qubit X-mixer evolution and exact energy evaluation."},
    {"shadow_pauli_expectation_batch", shadow_pauli_expectation_batch, METH_VARARGS,
     "GIL-free OpenMP C99 Classical Shadows Median-of-Means Pauli expectation estimator across arbitrary N qubits."},
    {"nqs_rbm_local_energy_batch", nqs_rbm_local_energy_batch, METH_VARARGS,
     "O(B*T*k*H) incremental GIL-free OpenMP C99 NQS Complex-RBM local energy evaluation."},
    {"clifford_measure_tableau_z", clifford_measure_tableau_z, METH_VARARGS,
     "GIL-free 64-bit word-packed Aaronson-Gottesman CHP stabilizer simulation and Z-basis measurement across arbitrary N qubits."},
    {"clifford_propagate_tape", clifford_propagate_tape, METH_VARARGS, "GIL-free 64-bit word-packed Clifford symplectic propagation across arbitrary N qubits."},
    {"mps_local_expectation", mps_local_expectation, METH_VARARGS, "Exact <bra|O_wires|ket> for 1-site or adjacent 2-site operator across N-site MPS."},
    {"mps_mpo_heff_matvec", mps_mpo_heff_matvec, METH_VARARGS,
     "Fused 4-stage GIL-free OpenMP C99 2-site DMRG/TDVP effective Hamiltonian matvec across arbitrary qubits."},
    {"mps_overlap", mps_overlap, METH_VARARGS,
     "Single-call C99 exact MPS-MPS inner product <phi|psi> across arbitrary qubit counts."},
    {"execute_density_tape", execute_density_tape, METH_VARARGS,
     "Execute fused 1Q superoperator + 2Q unitary/CX/CZ/SWAP density-matrix tape in-place in GIL-free OpenMP/SIMD C99."},
    {"pauli_prop_run_u64", pauli_prop_run_u64, METH_VARARGS,
     "GIL-free 64-bit bitpacked C99 Heisenberg Pauli-propagation engine with fused weight/tau truncation."},
    {"pauli_prop_run_mw", pauli_prop_run_mw, METH_VARARGS,
     "GIL-free multi-word bitpacked C99 Heisenberg Pauli-propagation engine for arbitrary qubit counts."},
    {"diagonal_exp_mw", diagonal_exp_mw, METH_VARARGS,
     "GIL-free OpenMP C99 multi-word popcount diagonal Pauli-Z expectation evaluator for arbitrary qubits."},
    {"pauli_comm_qwc_mw", pauli_comm_qwc_mw, METH_VARARGS,
     "GIL-free OpenMP C99 multi-word Pauli commutation and QWC matrix builder for arbitrary qubits."},
    {"combinadic_rank_mw", combinadic_rank_mw, METH_VARARGS,
     "GIL-free OpenMP C99 multi-word combinadic rank evaluator for arbitrary-qubit subspace simulation."},
    {"kernel_capabilities", kernel_capabilities, METH_NOARGS,
     "Return active SIMD and OpenMP capabilities of the compiled CPU kernel."},
    {"simd_capabilities", simd_capabilities, METH_NOARGS,
     "Return active SIMD ISA and OpenMP capability flags."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_cpu_kernels", NULL, -1, methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__cpu_kernels(void)
{
#if OPENQML_CAN_AVX2_RUNTIME
    (void)_openqml_has_avx2_fma();
#endif
#if OPENQML_CAN_AVX512_RUNTIME
    (void)_openqml_has_avx512();
#endif
    return PyModule_Create(&module);
}
