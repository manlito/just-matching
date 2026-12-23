// The x86-64 kernels with AVX2 and FMA (see simd_kernels.h). CMakeLists.txt sets this file's flags.
#include "backend/cpu/simd_kernels.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

namespace jmt {
namespace {

using V = __m256;
constexpr int kW = 8;       // floats per vector
constexpr int kMR = 6;      // microkernel: 6 rows x 2 vectors
constexpr float kLeastExp2 = -64.0f;  // see exp2v
constexpr const char* kName = "avx2";

inline V zero() { return _mm256_setzero_ps(); }
inline V set1(float x) { return _mm256_set1_ps(x); }
inline V load(const float* p) { return _mm256_loadu_ps(p); }
inline void store(float* p, V v) { _mm256_storeu_ps(p, v); }
inline V add(V a, V b) { return _mm256_add_ps(a, b); }
inline V sub(V a, V b) { return _mm256_sub_ps(a, b); }
inline V mul(V a, V b) { return _mm256_mul_ps(a, b); }
inline V div(V a, V b) { return _mm256_div_ps(a, b); }
inline V vmax(V a, V b) { return _mm256_max_ps(a, b); }
inline V fma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }    // a b + c
inline V fnma(V a, V b, V c) { return _mm256_fnmadd_ps(a, b, c); }  // c - a b
inline V sqrtv(V a) { return _mm256_sqrt_ps(a); }
inline V abs(V a) { return _mm256_andnot_ps(set1(-0.0f), a); }
inline V copysign(V a, V sign) { return _mm256_or_ps(a, _mm256_and_ps(sign, set1(-0.0f))); }  // a >= 0

// Loads and stores of the first n < 8 floats.
alignas(32) const int kMaskTable[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
inline __m256i first(int n) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kMaskTable + 8 - n)); }
inline V load_n(const float* p, int n) { return _mm256_maskload_ps(p, first(n)); }
inline void store_n(float* p, V v, int n) { _mm256_maskstore_ps(p, first(n), v); }

inline float sum(V v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
inline float hmax(V v) {
  __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_max_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_max_ss(s, _mm_movehdup_ps(s)));
}

inline V round_even(V x) { return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
// p * 2^n, or 0 where x < kLeastExp2.
inline V scale_exp2(V p, V n, V x) {
  const V in_range = _mm256_cmp_ps(x, set1(kLeastExp2), _CMP_GE_OQ);
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(_mm256_max_ps(n, set1(kLeastExp2))), _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(in_range, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
}

// (a0 b0 a1 b1 ...) in two vectors -> a and b, and back.
inline void unzip(V x, V y, V* a, V* b) {
  const V lo = _mm256_permute2f128_ps(x, y, 0x20), hi = _mm256_permute2f128_ps(x, y, 0x31);
  *a = _mm256_shuffle_ps(lo, hi, 0x88), *b = _mm256_shuffle_ps(lo, hi, 0xdd);
}
inline void zip(V a, V b, V* x, V* y) {
  const V lo = _mm256_unpacklo_ps(a, b), hi = _mm256_unpackhi_ps(a, b);
  *x = _mm256_permute2f128_ps(lo, hi, 0x20), *y = _mm256_permute2f128_ps(lo, hi, 0x31);
}

inline bool any_greater(V a, V b) { return _mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_GT_OQ)) != 0; }
// Where v > best: best = v, arg = value.
inline void keep_larger(V v, float* best, int* arg, int value) {
  const V b = load(best), gt = _mm256_cmp_ps(v, b, _CMP_GT_OQ);
  if (_mm256_testz_ps(gt, gt)) return;
  store(best, _mm256_blendv_ps(b, v, gt));
  _mm256_maskstore_epi32(arg, _mm256_castps_si256(gt), _mm256_set1_epi32(value));
}

#include "backend/cpu/simd_kernels.inl"

}  // namespace

const SimdKernels* simd_kernels_avx2() { return &kKernels; }

}  // namespace jmt
#else
namespace jmt {
const SimdKernels* simd_kernels_avx2() { return nullptr; }
}  // namespace jmt
#endif
