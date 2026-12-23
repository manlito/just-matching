// The x86-64 kernels of the CPU backend (AVX2 and AVX-512, as far as the processor has them) against the same
// loops in double precision, at every length around their vector sizes. Needs no weights or golden files.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "backend/cpu/simd_kernels.h"

namespace {

int g_failed = 0;
uint32_t g_seed = 7;

std::vector<float> values(size_t n, float scale) {
  std::vector<float> v(n);
  for (float& x : v) {
    g_seed = g_seed * 1664525u + 1013904223u;
    x = (static_cast<float>(g_seed >> 8) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
  }
  return v;
}

void expect(const char* level, const char* what, int n, const std::vector<float>& got,
            const std::vector<double>& want, double tol,
            double scale = 1e-30) {  // tol is relative to the largest reference value, or to scale if that is larger
  double most = scale, d = 0;
  for (size_t i = 0; i < want.size(); ++i) most = std::fmax(most, std::fabs(want[i]));
  for (size_t i = 0; i < want.size(); ++i) {
    const double e = std::fabs(got[i] - want[i]);
    if (!(e <= d)) d = e;
  }
  if (d <= tol * most) return;
  std::printf("FAIL %s %s n=%d: max|diff| %.2e (max|ref| %.2e)\n", level, what, n, d, most);
  ++g_failed;
}

double activate(double v, jmt::SimdAct act) {
  if (act == jmt::SimdAct::Gelu) return 0.5 * v * std::erfc(-v / std::sqrt(2.0));
  return act == jmt::SimdAct::Relu ? std::max(v, 0.0) : v;
}

void test(const jmt::SimdKernels& k) {
  using jmt::SimdAct;
  const float kGuard = 12345.0f;  // past the end of every output: kernels must not write there
  auto guarded = [&](const char* what, int n, std::vector<float>& v) {
    if (v.back() != kGuard) std::printf("FAIL %s %s n=%d: writes past the end\n", k.name, what, n), ++g_failed;
    v.pop_back();
  };

  for (int mr = 1; mr <= k.micro_m; ++mr)
    for (int nr = 1; nr <= k.panel_n; ++nr)
      for (int accumulate = 0; accumulate < 2; ++accumulate) {
        const int kc = 37, lda = 41, ldc = k.panel_n + 3;
        const auto A = values(mr * lda, 1), B = values(kc * k.panel_n, 1);
        const auto C0 = values(mr * ldc, 1);
        std::vector<float> C = C0;
        std::vector<double> want(C0.begin(), C0.end());  // the columns past nr must stay as they are
        for (int r = 0; r < mr; ++r)
          for (int j = 0; j < nr; ++j) {
            double s = 0;
            for (int t = 0; t < kc; ++t) s += static_cast<double>(A[r * lda + t]) * B[t * k.panel_n + j];
            want[r * ldc + j] = 0.7f * s + (accumulate ? C0[r * ldc + j] : 0.0f);
          }
        k.gemm(mr, nr, kc, 0.7f, A.data(), lda, B.data(), C.data(), ldc, accumulate != 0);
        expect(k.name, "gemm", mr * 100 + nr, C, want, 1e-6);
      }

  for (int n = 1; n <= 100; ++n) {
    const auto a = values(n, 4), b = values(n, 1), c = values(n, 1), d = values(n, 1);
    std::vector<double> want(n);
    for (SimdAct act : {SimdAct::None, SimdAct::Gelu, SimdAct::Relu}) {
      for (int parts = 0; parts < 4; ++parts) {
        const bool bias = parts & 1, res = parts & 2;
        std::vector<float> y = a;
        y.push_back(kGuard);
        k.epilogue(y.data(), n, bias ? b.data() : nullptr, act, res ? c.data() : nullptr);
        for (int i = 0; i < n; ++i) want[i] = activate(static_cast<double>(a[i]) + (bias ? b[i] : 0.0f), act) + (res ? c[i] : 0.0f);
        guarded("epilogue", n, y);
        expect(k.name, "epilogue", n, y, want, 5e-7, 1);  // inputs are up to 5: small outputs are cancellation
      }
      double mean = 0, var = 0;
      for (float x : a) mean += x / static_cast<double>(n);
      for (float x : a) var += (x - mean) * (x - mean) / n;
      std::vector<float> y(n + 1, kGuard);
      k.norm(a.data(), y.data(), n, b.data(), c.data(), 1e-5f, act);
      for (int i = 0; i < n; ++i) want[i] = activate((a[i] - mean) / std::sqrt(var + 1e-5f) * b[i] + c[i], act);
      guarded("norm", n, y);
      if (n > 1) expect(k.name, "norm", n, y, want, 2e-6);  // one value: 0 / sqrt(eps), all rounding
    }
    double dot = 0, sum = 0, sum_scaled = 0;
    float top = a[0];
    for (int i = 0; i < n; ++i) dot += static_cast<double>(a[i]) * b[i], top = std::max(top, a[i]);
    if (std::fabs(k.dot(a.data(), b.data(), n) - dot) > 1e-6 * 4 * n) expect(k.name, "dot", n, {k.dot(a.data(), b.data(), n)}, {dot}, 0);
    if (k.max(a.data(), n) != top) std::printf("FAIL %s max n=%d\n", k.name, n), ++g_failed;

    // Differences from far below the smallest power of 2 that is kept up to 0.
    auto x = values(n, 100);
    float xtop = *std::max_element(x.begin(), x.end());
    for (int i = 0; i < n; ++i) want[i] = std::exp2(static_cast<double>(x[i]) - xtop), sum += want[i];
    for (int i = 0; i < n; ++i) sum_scaled += std::exp2(0.5 * (static_cast<double>(x[i]) - xtop));
    expect(k.name, "exp2_sum_scaled", n, {k.exp2_sum_scaled(x.data(), n, xtop, 0.5f)}, {sum_scaled}, 1e-6);
    std::vector<float> e = x;
    e.push_back(kGuard);
    const float got = k.exp2_sum(e.data(), n, xtop);
    guarded("exp2_sum", n, e);
    expect(k.name, "exp2_sum values", n, e, want, 5e-7);
    expect(k.name, "exp2_sum", n, {got}, {sum}, 1e-6);

    std::vector<float> t = b, acc = c;
    t.push_back(kGuard), acc.push_back(kGuard);
    k.max_into(a.data(), t.data(), n);
    for (int i = 0; i < n; ++i) want[i] = std::max(a[i], b[i]);
    guarded("max_into", n, t);
    expect(k.name, "max_into", n, t, want, 0);
    k.exp2_add_into(a.data(), t.data(), 1.5f, acc.data(), n);
    for (int i = 0; i < n; ++i) want[i] = c[i] + std::exp2(1.5 * (static_cast<double>(a[i]) - t[i]));
    guarded("exp2_add_into", n, acc);
    expect(k.name, "exp2_add_into", n, acc, want, 1e-6);

    acc = c, acc.push_back(kGuard);
    k.mul_add(a.data(), b.data(), acc.data(), n);
    for (int i = 0; i < n; ++i) want[i] = static_cast<double>(a[i]) * b[i] + c[i];
    guarded("mul_add", n, acc);
    expect(k.name, "mul_add", n, acc, want, 1e-6);

    const float w[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<float> o(n + 1, kGuard);
    k.blend4(a.data(), b.data(), c.data(), d.data(), w, o.data(), n);
    for (int i = 0; i < n; ++i) want[i] = static_cast<double>(a[i]) * w[0] + b[i] * w[1] + c[i] * w[2] + d[i] * w[3];
    guarded("blend4", n, o);
    expect(k.name, "blend4", n, o, want, 1e-6);

    const auto in = values(2 * n, 1);
    std::vector<float> rot(2 * n + 1, kGuard);
    std::vector<double> rot_want(2 * n);
    k.rotary(in.data(), rot.data(), b.data(), c.data(), n);
    for (int i = 0; i < n; ++i) {
      rot_want[2 * i] = static_cast<double>(in[2 * i]) * b[i] - static_cast<double>(in[2 * i + 1]) * c[i];
      rot_want[2 * i + 1] = static_cast<double>(in[2 * i + 1]) * b[i] + static_cast<double>(in[2 * i]) * c[i];
    }
    guarded("rotary", n, rot);
    expect(k.name, "rotary", n, rot, rot_want, 1e-6);

    const int stride = n + 2;
    const auto image = values(7 * 10 * stride, 1), taps = values(49 * n, 1);
    const float* rows[7];
    for (int y = 0; y < 7; ++y) rows[y] = image.data() + y * 10 * stride;
    std::vector<float> dw(4 * n + 1, kGuard);
    std::vector<double> dw_want(4 * n);
    k.dwconv7x4(rows, stride, taps.data(), b.data(), n, dw.data());
    for (int p = 0; p < 4; ++p)
      for (int ch = 0; ch < n; ++ch) {
        double s = b[ch];
        for (int ky = 0; ky < 7; ++ky)
          for (int kx = 0; kx < 7; ++kx) s += static_cast<double>(taps[(ky * 7 + kx) * n + ch]) * rows[ky][(kx + p) * stride + ch];
        dw_want[p * n + ch] = s;
      }
    guarded("dwconv7x4", n, dw);
    expect(k.name, "dwconv7x4", n, dw, dw_want, 1e-6);

    // Few distinct values, so there are ties: the first index must win. The float expression is the definition.
    std::vector<float> s = values(n, 2), zero(n, 0.0f), best(n + 1, 0.5f);
    for (float& v : s) v = std::round(v);
    std::vector<int> arg(n, -1);
    float row_best = -INFINITY;
    int row_arg = -1, want_arg = -1;
    float want_best = -INFINITY;
    best[n] = kGuard;
    k.best_scores(s.data(), zero.data(), zero.data(), 0.0f, 0.0f, n, &row_best, &row_arg, 3, best.data(), arg.data());
    guarded("best_scores", n, best);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
      const float v = 2 * s[i];
      if (v > want_best) want_best = v, want_arg = i;
      ok = ok && best[i] == std::max(v, 0.5f) && arg[i] == (v > 0.5f ? 3 : -1);
    }
    if (!ok || row_best != want_best || row_arg != want_arg) std::printf("FAIL %s best_scores n=%d\n", k.name, n), ++g_failed;
  }
  std::printf("%s: checked\n", k.name);
}

}  // namespace

int main() {
  __builtin_cpu_init();
  int levels = 0;
  if (const jmt::SimdKernels* k = jmt::simd_kernels_avx2(); k && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    test(*k), ++levels;
  if (const jmt::SimdKernels* k = jmt::simd_kernels_avx512();
      k && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
      __builtin_cpu_supports("avx512vl"))
    test(*k), ++levels;
  if (!levels) std::printf("this processor has neither AVX2 nor AVX-512: nothing to check\n");
  if (g_failed) std::printf("%d checks failed\n", g_failed);
  return g_failed ? 1 : 0;
}
