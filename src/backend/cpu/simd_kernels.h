// The CPU backend's inner loops for x86-64, compiled once per instruction set (simd_avx2.cpp, simd_avx512.cpp;
// the code is in simd_kernels.inl) and picked at run time. On arm64 the loops are NEON in cpu_ops.cpp.
#pragma once

#include <cstddef>

namespace jmt {

enum class SimdAct { None = 0, Gelu = 1, Relu = 2 };

struct SimdKernels {
  const char* name;
  int panel_n;  // columns of a packed panel of B
  int micro_m;  // rows the microkernel takes at most

  // C (mr x nr) = alpha * A (mr x kc) * Bp (kc x panel_n, packed), added to C when accumulate. nr <= panel_n.
  void (*gemm)(int mr, int nr, int kc, float alpha, const float* A, size_t lda, const float* Bp, float* C, size_t ldc,
               bool accumulate);
  // y = act(y + bias) + residual. bias and residual may be null.
  void (*epilogue)(float* y, int n, const float* bias, SimdAct act, const float* residual);
  float (*dot)(const float* a, const float* b, int n);
  // o = act((x - mean) / sqrt(var + eps) * gain + bias).
  void (*norm)(const float* in, float* o, int n, const float* gain, const float* bias, float eps, SimdAct act);
  // Channel pairs (a, b) -> (a cos - b sin, b cos + a sin). o may be in.
  void (*rotary)(const float* in, float* o, const float* cos, const float* sin, int pairs);
  // o = p00 * w[0] + p01 * w[1] + p10 * w[2] + p11 * w[3].
  void (*blend4)(const float* p00, const float* p01, const float* p10, const float* p11, const float w[4], float* o, int n);
  // o[ch] = bias[ch] + sum over the 49 taps, for 4 neighbouring outputs. rows: the 7 input rows at the first
  // output's leftmost tap; x_stride: floats between pixels; taps: (49, c).
  void (*dwconv7x4)(const float* const rows[7], size_t x_stride, const float* taps, const float* bias, int c, float* o);
  // o[ch] += t[ch] * x[ch].
  void (*mul_add)(const float* t, const float* x, float* o, int n);
  float (*max)(const float* x, int n);
  // x = 2^(x - top); returns the sum.
  float (*exp2_sum)(float* x, int n, float top);
  // Sum of 2^(scale * (x - top)), x unchanged.
  float (*exp2_sum_scaled)(const float* x, int n, float top, float scale);
  // top = max(top, x), and sum += 2^(scale * (x - top)).
  void (*max_into)(const float* x, float* top, int n);
  void (*exp2_add_into)(const float* x, const float* top, float scale, float* sum, int n);
  // Assignment scores of one row, v[j] = ((x[j] - lse) + (x[j] - col_lse[j])) + (l0 + ls1[j]): the largest and
  // its first index, and into best / arg of every column where v is larger (arg = row).
  void (*best_scores)(const float* x, const float* col_lse, const float* ls1, float lse, float l0, int n, float* row_best,
                      int* row_arg, int row, float* best, int* arg);
};

// Null when the processor (or the build) has neither AVX2 with FMA nor AVX-512.
// JMT_CPU_SIMD=avx2 or off picks a lower level than the processor's.
const SimdKernels* simd_kernels();

const SimdKernels* simd_kernels_avx2();
const SimdKernels* simd_kernels_avx512();

}  // namespace jmt
