// The x86-64 kernels with AVX-512 F, BW, DQ and VL (see simd_kernels.h). CMakeLists.txt sets this file's flags.
#include "backend/cpu/simd_kernels.h"

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>

namespace jmt {
namespace {

using V = __m512;
constexpr int kW = 16;      // floats per vector
constexpr int kMR = 14;     // microkernel: 14 rows x 2 vectors
constexpr float kLeastExp2 = -64.0f;  // see exp2v
constexpr const char* kName = "avx512";

inline V zero() { return _mm512_setzero_ps(); }
inline V set1(float x) { return _mm512_set1_ps(x); }
inline V load(const float* p) { return _mm512_loadu_ps(p); }
inline void store(float* p, V v) { _mm512_storeu_ps(p, v); }
inline V add(V a, V b) { return _mm512_add_ps(a, b); }
inline V sub(V a, V b) { return _mm512_sub_ps(a, b); }
inline V mul(V a, V b) { return _mm512_mul_ps(a, b); }
inline V div(V a, V b) { return _mm512_div_ps(a, b); }
inline V vmax(V a, V b) { return _mm512_max_ps(a, b); }
inline V fma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }    // a b + c
inline V fnma(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }  // c - a b
inline V sqrtv(V a) { return _mm512_sqrt_ps(a); }
inline V abs(V a) { return _mm512_andnot_ps(set1(-0.0f), a); }
inline V copysign(V a, V sign) { return _mm512_or_ps(a, _mm512_and_ps(sign, set1(-0.0f))); }  // a >= 0

// Loads and stores of the first n < 16 floats.
inline __mmask16 first(int n) { return static_cast<__mmask16>((1u << n) - 1); }
inline V load_n(const float* p, int n) { return _mm512_maskz_loadu_ps(first(n), p); }
inline void store_n(float* p, V v, int n) { _mm512_mask_storeu_ps(p, first(n), v); }

inline float sum(V v) { return _mm512_reduce_add_ps(v); }
inline float hmax(V v) { return _mm512_reduce_max_ps(v); }

inline V round_even(V x) { return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
// p * 2^n, or 0 where x < kLeastExp2.
inline V scale_exp2(V p, V n, V x) {
  return _mm512_maskz_scalef_ps(_mm512_cmp_ps_mask(x, set1(kLeastExp2), _CMP_GE_OQ), p, n);
}

// (a0 b0 a1 b1 ...) in two vectors -> a and b, and back.
inline void unzip(V x, V y, V* a, V* b) {
  const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  *a = _mm512_permutex2var_ps(x, even, y), *b = _mm512_permutex2var_ps(x, _mm512_add_epi32(even, _mm512_set1_epi32(1)), y);
}
inline void zip(V a, V b, V* x, V* y) {
  const __m512i lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
  *x = _mm512_permutex2var_ps(a, lo, b), *y = _mm512_permutex2var_ps(a, _mm512_add_epi32(lo, _mm512_set1_epi32(8)), b);
}

inline bool any_greater(V a, V b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ) != 0; }
// Where v > best: best = v, arg = value.
inline void keep_larger(V v, float* best, int* arg, int value) {
  const __mmask16 gt = _mm512_cmp_ps_mask(v, load(best), _CMP_GT_OQ);
  if (!gt) return;
  _mm512_mask_storeu_ps(best, gt, v);
  _mm512_mask_storeu_epi32(arg, gt, _mm512_set1_epi32(value));
}

#include "backend/cpu/simd_kernels.inl"

}  // namespace

const SimdKernels* simd_kernels_avx512() { return &kKernels; }

}  // namespace jmt
#else
namespace jmt {
const SimdKernels* simd_kernels_avx512() { return nullptr; }
}  // namespace jmt
#endif
