// The kernels of simd_kernels.h, written against the vector type V and the helpers that simd_avx2.cpp and
// simd_avx512.cpp define before including this file, inside their anonymous namespace. Include no standard
// header with inline functions here: the linker could keep the copy compiled for the wrong instruction set.

constexpr int kNR = 2 * kW;

// ---- matrix product

template <int MR>
inline void gemm_rows(int nr, int kc, float alpha, const float* A, size_t lda, const float* Bp, float* C, size_t ldc,
                      bool accumulate) {
  V c0[MR], c1[MR];
#pragma GCC unroll 16
  for (int r = 0; r < MR; ++r) c0[r] = zero(), c1[r] = zero();
  for (int k = 0; k < kc; ++k) {
    const V b0 = load(Bp + static_cast<size_t>(k) * kNR), b1 = load(Bp + static_cast<size_t>(k) * kNR + kW);
#pragma GCC unroll 16
    for (int r = 0; r < MR; ++r) {
      const V a = set1(A[r * lda + k]);
      c0[r] = fma(a, b0, c0[r]), c1[r] = fma(a, b1, c1[r]);
    }
  }
  const V al = set1(alpha);
#pragma GCC unroll 16
  for (int r = 0; r < MR; ++r) {
    float* c = C + r * ldc;
    if (nr == kNR) {
      store(c, accumulate ? fma(al, c0[r], load(c)) : mul(al, c0[r]));
      store(c + kW, accumulate ? fma(al, c1[r], load(c + kW)) : mul(al, c1[r]));
      continue;
    }
    const int n0 = nr < kW ? nr : kW, n1 = nr - n0;
    if (n0 == kW) store(c, accumulate ? fma(al, c0[r], load(c)) : mul(al, c0[r]));
    else store_n(c, accumulate ? fma(al, c0[r], load_n(c, n0)) : mul(al, c0[r]), n0);
    if (n1) store_n(c + kW, accumulate ? fma(al, c1[r], load_n(c + kW, n1)) : mul(al, c1[r]), n1);
  }
}

template <int MR>
void gemm_dispatch(int mr, int nr, int kc, float alpha, const float* A, size_t lda, const float* Bp, float* C, size_t ldc,
                   bool accumulate) {
  if (mr == MR) return gemm_rows<MR>(nr, kc, alpha, A, lda, Bp, C, ldc, accumulate);
  if constexpr (MR > 1) gemm_dispatch<MR - 1>(mr, nr, kc, alpha, A, lda, Bp, C, ldc, accumulate);
}

// ---- elementwise functions

// 2^x (relative error below 2e-7), 0 below kLeastExp2 = -64. Every use adds the result to terms near 1, where
// 2^-64 is lost anyway; kept, such weights times the attention's values give denormals, which made AVX2 attention
// on peaked softmaxes 1.5 times slower.
inline V exp2v(V x) {
  const V n = round_even(x), r = sub(x, n);
  V p = set1(1.535336188319500e-4f);
  p = fma(p, r, set1(1.339887440266574e-3f));
  p = fma(p, r, set1(9.618437357674640e-3f));
  p = fma(p, r, set1(5.550332471162809e-2f));
  p = fma(p, r, set1(2.402264791363012e-1f));
  p = fma(p, r, set1(6.931471805599453e-1f));
  p = fma(p, r, set1(1.0f));
  return scale_exp2(p, n, x);
}

// v Phi(v), with the same approximation of erf as the scalar form in cpu_ops.cpp.
inline V geluv(V v) {
  const V z = mul(v, set1(0.70710678118654752440f)), a = abs(z);
  const V t = div(set1(1.0f), fma(a, set1(0.3275911f), set1(1.0f)));
  V p = set1(1.061405429f);
  p = fma(p, t, set1(-1.453152027f));
  p = fma(p, t, set1(1.421413741f));
  p = fma(p, t, set1(-0.284496736f));
  p = fma(p, t, set1(0.254829592f));
  p = mul(p, t);
  const V e = exp2v(mul(mul(a, a), set1(-1.44269504088896341f)));
  const V erf = copysign(vmax(fnma(p, e, set1(1.0f)), zero()), z);
  return mul(mul(set1(0.5f), v), add(set1(1.0f), erf));
}

template <SimdAct A>
inline V actv(V v) {
  if constexpr (A == SimdAct::Gelu) return geluv(v);
  else if constexpr (A == SimdAct::Relu) return vmax(v, zero());
  else return v;
}

template <SimdAct A>
void epilogue_act(float* y, int n, const float* bias, const float* residual) {
  int j = 0;
  for (; j + kW <= n; j += kW) {
    V v = load(y + j);
    if (bias) v = add(v, load(bias + j));
    v = actv<A>(v);
    if (residual) v = add(v, load(residual + j));
    store(y + j, v);
  }
  if (const int m = n - j) {
    V v = load_n(y + j, m);
    if (bias) v = add(v, load_n(bias + j, m));
    v = actv<A>(v);
    if (residual) v = add(v, load_n(residual + j, m));
    store_n(y + j, v, m);
  }
}

void epilogue(float* y, int n, const float* bias, SimdAct act, const float* residual) {
  if (act == SimdAct::Gelu) epilogue_act<SimdAct::Gelu>(y, n, bias, residual);
  else if (act == SimdAct::Relu) epilogue_act<SimdAct::Relu>(y, n, bias, residual);
  else epilogue_act<SimdAct::None>(y, n, bias, residual);
}

float dot(const float* a, const float* b, int n) {
  V s0 = zero(), s1 = zero();
  int i = 0;
  for (; i + 2 * kW <= n; i += 2 * kW) {
    s0 = fma(load(a + i), load(b + i), s0);
    s1 = fma(load(a + i + kW), load(b + i + kW), s1);
  }
  if (i + kW <= n) s0 = fma(load(a + i), load(b + i), s0), i += kW;
  if (i < n) s1 = fma(load_n(a + i, n - i), load_n(b + i, n - i), s1);
  return sum(add(s0, s1));
}

template <SimdAct A>
void norm_act(const float* in, float* o, int n, const float* gain, const float* bias, float eps) {
  V s0 = zero(), s1 = zero();
  int j = 0;
  for (; j + 2 * kW <= n; j += 2 * kW) s0 = add(s0, load(in + j)), s1 = add(s1, load(in + j + kW));
  if (j + kW <= n) s0 = add(s0, load(in + j)), j += kW;
  const int whole = j, rest = n - j;
  if (rest) s1 = add(s1, load_n(in + j, rest));
  const float mean1 = sum(add(s0, s1)) / static_cast<float>(n);
  const V mean = set1(mean1);
  s0 = zero(), s1 = zero();
  for (j = 0; j + 2 * kW <= n; j += 2 * kW) {
    const V d0 = sub(load(in + j), mean), d1 = sub(load(in + j + kW), mean);
    s0 = fma(d0, d0, s0), s1 = fma(d1, d1, s1);
  }
  if (j < whole) {
    const V d = sub(load(in + j), mean);
    s0 = fma(d, d, s0);
  }
  float var = sum(add(s0, s1));
  for (j = whole; j < n; ++j) {
    const float d = in[j] - mean1;
    var += d * d;
  }
  const V inv = div(set1(1.0f), sqrtv(set1(var / static_cast<float>(n) + eps)));
  for (j = 0; j < whole; j += kW)
    store(o + j, actv<A>(fma(mul(sub(load(in + j), mean), inv), load(gain + j), load(bias + j))));
  if (rest)
    store_n(o + j, actv<A>(fma(mul(sub(load_n(in + j, rest), mean), inv), load_n(gain + j, rest), load_n(bias + j, rest))), rest);
}

void norm(const float* in, float* o, int n, const float* gain, const float* bias, float eps, SimdAct act) {
  if (act == SimdAct::Gelu) norm_act<SimdAct::Gelu>(in, o, n, gain, bias, eps);
  else if (act == SimdAct::Relu) norm_act<SimdAct::Relu>(in, o, n, gain, bias, eps);
  else norm_act<SimdAct::None>(in, o, n, gain, bias, eps);
}

void rotary(const float* in, float* o, const float* cos, const float* sin, int pairs) {
  int j = 0;
  for (; j + kW <= pairs; j += kW) {
    V a, b, x, y;
    unzip(load(in + 2 * j), load(in + 2 * j + kW), &a, &b);
    const V c = load(cos + j), s = load(sin + j);
    zip(fnma(b, s, mul(a, c)), fma(a, s, mul(b, c)), &x, &y);
    store(o + 2 * j, x), store(o + 2 * j + kW, y);
  }
  for (; j < pairs; ++j) {
    const float a = in[2 * j], b = in[2 * j + 1];
    o[2 * j] = a * cos[j] - b * sin[j];
    o[2 * j + 1] = b * cos[j] + a * sin[j];
  }
}

void blend4(const float* p00, const float* p01, const float* p10, const float* p11, const float w[4], float* o, int n) {
  const V w0 = set1(w[0]), w1 = set1(w[1]), w2 = set1(w[2]), w3 = set1(w[3]);
  int j = 0;
  for (; j + kW <= n; j += kW)
    store(o + j, fma(load(p11 + j), w3, fma(load(p10 + j), w2, fma(load(p01 + j), w1, mul(load(p00 + j), w0)))));
  for (; j < n; ++j) o[j] = p00[j] * w[0] + p01[j] * w[1] + p10[j] * w[2] + p11[j] * w[3];
}

void dwconv7x4(const float* const rows[7], size_t x_stride, const float* taps, const float* bias, int c, float* o) {
  for (int ch = 0; ch < c; ch += kW) {
    const int m = c - ch < kW ? c - ch : kW;
    auto get = [m](const float* p) { return m == kW ? load(p) : load_n(p, m); };
    V a[4];
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) a[i] = get(bias + ch);
    for (int ky = 0; ky < 7; ++ky) {
      const float* x = rows[ky] + ch;
      const float* t = taps + static_cast<size_t>(ky) * 7 * c + ch;
      V x0 = get(x), x1 = get(x + x_stride), x2 = get(x + 2 * x_stride);
#pragma GCC unroll 7
      for (int kx = 0; kx < 7; ++kx) {
        const V tv = get(t + static_cast<size_t>(kx) * c), x3 = get(x + (kx + 3) * x_stride);
        a[0] = fma(tv, x0, a[0]), a[1] = fma(tv, x1, a[1]), a[2] = fma(tv, x2, a[2]), a[3] = fma(tv, x3, a[3]);
        x0 = x1, x1 = x2, x2 = x3;
      }
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
      if (m == kW) store(o + static_cast<size_t>(i) * c + ch, a[i]);
      else store_n(o + static_cast<size_t>(i) * c + ch, a[i], m);
    }
  }
}

void mul_add(const float* t, const float* x, float* o, int n) {
  int j = 0;
  for (; j + kW <= n; j += kW) store(o + j, fma(load(t + j), load(x + j), load(o + j)));
  if (const int m = n - j) store_n(o + j, fma(load_n(t + j, m), load_n(x + j, m), load_n(o + j, m)), m);
}

// ---- softmax

float max_of(const float* x, int n) {
  if (n < kW) {
    float m = x[0];
    for (int j = 1; j < n; ++j) m = x[j] > m ? x[j] : m;
    return m;
  }
  V m0 = load(x), m1 = m0, m2 = m0, m3 = m0;
  int j = kW;
  for (; j + 4 * kW <= n; j += 4 * kW) {
    m0 = vmax(m0, load(x + j)), m1 = vmax(m1, load(x + j + kW));
    m2 = vmax(m2, load(x + j + 2 * kW)), m3 = vmax(m3, load(x + j + 3 * kW));
  }
  for (; j + kW <= n; j += kW) m0 = vmax(m0, load(x + j));
  m1 = vmax(m1, load(x + n - kW));  // the last ones, some for the second time
  return hmax(vmax(vmax(m0, m1), vmax(m2, m3)));
}

float exp2_sum(float* x, int n, float top) {
  const V t = set1(top);
  V s0 = zero(), s1 = zero();
  int j = 0;
  for (; j + 2 * kW <= n; j += 2 * kW) {
    const V e0 = exp2v(sub(load(x + j), t)), e1 = exp2v(sub(load(x + j + kW), t));
    store(x + j, e0), store(x + j + kW, e1);
    s0 = add(s0, e0), s1 = add(s1, e1);
  }
  for (; j < n; j += kW) {
    const int m = n - j < kW ? n - j : kW;
    if (m == kW) {
      const V e = exp2v(sub(load(x + j), t));
      store(x + j, e), s0 = add(s0, e);
    } else {
      float tmp[kW] = {};
      store_n(tmp, exp2v(sub(load_n(x + j, m), t)), m);
      store_n(x + j, load(tmp), m), s1 = add(s1, load(tmp));
    }
  }
  return sum(add(s0, s1));
}

float exp2_sum_scaled(const float* x, int n, float top, float scale) {
  const V t = set1(top), sc = set1(scale);
  V s0 = zero(), s1 = zero();
  int j = 0;
  for (; j + 2 * kW <= n; j += 2 * kW) {
    s0 = add(s0, exp2v(mul(sub(load(x + j), t), sc)));
    s1 = add(s1, exp2v(mul(sub(load(x + j + kW), t), sc)));
  }
  if (j + kW <= n) s0 = add(s0, exp2v(mul(sub(load(x + j), t), sc))), j += kW;
  if (const int m = n - j) {
    float tmp[kW] = {};
    store_n(tmp, exp2v(mul(sub(load_n(x + j, m), t), sc)), m);
    s1 = add(s1, load(tmp));
  }
  return sum(add(s0, s1));
}

void max_into(const float* x, float* top, int n) {
  int j = 0;
  for (; j + kW <= n; j += kW) store(top + j, vmax(load(top + j), load(x + j)));
  for (; j < n; ++j) top[j] = x[j] > top[j] ? x[j] : top[j];
}

void exp2_add_into(const float* x, const float* top, float scale, float* acc, int n) {
  const V sc = set1(scale);
  int j = 0;
  for (; j + kW <= n; j += kW) store(acc + j, add(load(acc + j), exp2v(mul(sub(load(x + j), load(top + j)), sc))));
  if (const int m = n - j)
    store_n(acc + j, add(load_n(acc + j, m), exp2v(mul(sub(load_n(x + j, m), load_n(top + j, m)), sc))), m);
}

// ---- assignment

void best_scores(const float* x, const float* col_lse, const float* ls1, float lse, float l0, int n, float* row_best,
                 int* row_arg, int row, float* best, int* arg) {
  const V lr = set1(lse), l = set1(l0);
  float top = *row_best;
  int at = *row_arg, j = 0;
  for (; j + kW <= n; j += kW) {
    const V s = load(x + j);
    const V v = add(add(sub(s, lr), sub(s, load(col_lse + j))), add(l, load(ls1 + j)));
    if (any_greater(v, set1(top))) {
      float tmp[kW];
      store(tmp, v);
      for (int i = 0; i < kW; ++i)
        if (tmp[i] > top) top = tmp[i], at = j + i;
    }
    keep_larger(v, best + j, arg + j, row);
  }
  for (; j < n; ++j) {
    const float v = ((x[j] - lse) + (x[j] - col_lse[j])) + (l0 + ls1[j]);
    if (v > top) top = v, at = j;
    if (v > best[j]) best[j] = v, arg[j] = row;
  }
  *row_best = top, *row_arg = at;
}

const SimdKernels kKernels = {kName,  kNR,    kMR,       gemm_dispatch<kMR>, epilogue, dot,      norm,
                              rotary, blend4, dwconv7x4, mul_add,            max_of,   exp2_sum, exp2_sum_scaled,
                              max_into, exp2_add_into, best_scores};
