// Optimized CPU backend: persistent work-stealing thread pool, 64-byte aligned buffer pool,
// zero-copy strided slices, fused ops, tiled Flash Attention, SIMD elementwise/norm/dwconv7
// kernels (NEON on arm64, AVX2 or AVX-512 on x86_64 picked at run time from simd_kernels.h, scalar
// fallback), and BLAS (Accelerate on Apple, packed-weight blocked SIMD GEMM elsewhere).
//
// Environment:
//   JMT_CPU_PROFILE=1  print per-operation wall time when the backend is destroyed
//   JMT_CPU_BLAS=0     disable Accelerate BLAS on Apple (use hand-written SIMD GEMM)
//   JMT_CPU_SIMD=L     x86_64: avx2 or off, to use less than the processor has
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(JMT_HAVE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define JMT_CPU_NEON 1
#else
#define JMT_CPU_NEON 0
#endif

#if defined(JMT_CPU_X86_KERNELS)
#include "backend/cpu/simd_kernels.h"
#endif

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "core/assignment.h"
#include "core/ops.h"
#include "core/pool.h"
#include "core/preprocess.h"
#include "core/readout.h"

namespace jmt {

#if defined(JMT_CPU_X86_KERNELS)
const SimdKernels* simd_kernels() {
  static const SimdKernels* const picked = []() -> const SimdKernels* {
    const char* env = std::getenv("JMT_CPU_SIMD");
    const std::string level = env ? env : "";
    if (level == "off") return nullptr;
    __builtin_cpu_init();
    if (level != "avx2" && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") && simd_kernels_avx512())
      return simd_kernels_avx512();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? simd_kernels_avx2() : nullptr;
  }();
  return picked;
}
#endif

namespace {

// ---------------------------------------------------------------------------------------------
// Optional per-op profiler (JMT_CPU_PROFILE=1)
// ---------------------------------------------------------------------------------------------

struct CpuProfiler {
  bool on = false;
  struct Stat {
    double ms = 0;
    long calls = 0;
  };
  std::map<std::string, Stat> stats;

  CpuProfiler() {
    const char* env = std::getenv("JMT_CPU_PROFILE");
    on = env && *env && std::string(env) != "0";
  }
  void record(const std::string& label, double ms) {
    Stat& st = stats[label];
    st.ms += ms;
    ++st.calls;
  }
  void report() const {
    if (!on || stats.empty()) return;
    double total = 0;
    std::vector<std::pair<std::string, Stat>> rows(stats.begin(), stats.end());
    for (const auto& r : rows) total += r.second.ms;
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::fprintf(stderr, "\njmt cpu profile: %.1f ms total\n%-44s %10s %7s %6s\n", total, "operation", "ms", "share", "calls");
    for (size_t i = 0; i < rows.size() && i < 40; ++i)
      std::fprintf(stderr, "%-44s %10.2f %6.1f%% %6ld\n", rows[i].first.c_str(), rows[i].second.ms,
                   total > 0 ? 100.0 * rows[i].second.ms / total : 0.0, rows[i].second.calls);
  }
};

struct ProfileScope {
  CpuProfiler* prof = nullptr;
  std::string label;
  std::chrono::steady_clock::time_point t0;
  ProfileScope(CpuProfiler& p, const char* fmt, ...) {
    if (!p.on) return;
    prof = &p;
    char buf[128];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    label = buf;
    t0 = std::chrono::steady_clock::now();
  }
  ~ProfileScope() {
    if (prof) {
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      prof->record(label, ms);
    }
  }
};

// ---------------------------------------------------------------------------------------------
// Aligned buffer pool (64-byte aligned, no zero-initialization)
// ---------------------------------------------------------------------------------------------

inline void* aligned_alloc_64(size_t bytes) {
  bytes = std::max<size_t>(bytes, 64);
  bytes = (bytes + 63) & ~size_t(63);
#if defined(_WIN32)
  void* p = _aligned_malloc(bytes, 64);
  if (!p) throw std::bad_alloc();
  return p;
#else
  void* p = nullptr;
  if (posix_memalign(&p, 64, bytes) != 0 || !p) throw std::bad_alloc();
  return p;
#endif
}

inline void aligned_free_64(void* p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

class CpuBufferPool {
 public:
  ~CpuBufferPool() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : free_) aligned_free_64(kv.second);
  }

  float* acquire(size_t floats, size_t* bucket_bytes) {
    const size_t bytes = pool_bucket(std::max<size_t>(floats * sizeof(float), 64));
    *bucket_bytes = bytes;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = free_.find(bytes);
      if (it != free_.end()) {
        void* p = it->second;
        free_.erase(it);
        idle_bytes_ -= bytes;
        return static_cast<float*>(p);
      }
    }
    return static_cast<float*>(aligned_alloc_64(bytes));
  }

  void release(float* p, size_t bytes) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(mu_);
    free_.emplace(bytes, p);
    idle_bytes_ += bytes;
    while (idle_bytes_ > kPoolIdleBytes && !free_.empty()) {
      auto last = std::prev(free_.end());
      idle_bytes_ -= last->first;
      aligned_free_64(last->second);
      free_.erase(last);
    }
  }

 private:
  std::mutex mu_;
  std::multimap<size_t, void*> free_;
  size_t idle_bytes_ = 0;
};

struct CpuBuf {
  std::shared_ptr<CpuBufferPool> pool;
  float* ptr = nullptr;
  size_t bucket_bytes = 0;
  CpuBuf(std::shared_ptr<CpuBufferPool> p, size_t floats) : pool(std::move(p)) {
    ptr = pool->acquire(floats, &bucket_bytes);
  }
  ~CpuBuf() {
    if (pool && ptr) pool->release(ptr, bucket_bytes);
  }
  CpuBuf(const CpuBuf&) = delete;
  CpuBuf& operator=(const CpuBuf&) = delete;
};

struct CpuTensor : Tensor {
  std::shared_ptr<CpuBuf> buf;
  int offset = 0;
  int stride = 0;

  CpuTensor(const std::shared_ptr<CpuBufferPool>& pool, int h_, int w_, int c_)
      : buf(std::make_shared<CpuBuf>(pool, static_cast<size_t>(h_) * w_ * c_)), offset(0), stride(c_) {
    h = h_, w = w_, c = c_;
  }
  // Zero-copy strided channel slice view sharing parent's buffer.
  CpuTensor(const CpuTensor& parent, int first, int count)
      : buf(parent.buf), offset(parent.offset + first), stride(parent.stride) {
    h = parent.h, w = parent.w, c = count;
  }
  bool contiguous() const { return offset == 0 && stride == c; }
  float* data() { return buf->ptr; }
  const float* data() const { return buf->ptr; }
  float* row(int i) { return buf->ptr + static_cast<size_t>(i) * stride + offset; }
  const float* row(int i) const { return buf->ptr + static_cast<size_t>(i) * stride + offset; }

  void read(float* dst) const override {
    const size_t total = size();
    if (!total) return;
    if (contiguous()) {
      std::memcpy(dst, buf->ptr, total * sizeof(float));
      return;
    }
    const int rows = n();
    for (int r = 0; r < rows; ++r) std::memcpy(dst + static_cast<size_t>(r) * c, row(r), static_cast<size_t>(c) * sizeof(float));
  }
};
using CpuPtr = std::shared_ptr<CpuTensor>;

const CpuTensor& cpu(const TensorPtr& t) { return static_cast<const CpuTensor&>(*t); }

// ---------------------------------------------------------------------------------------------
// Persistent spin-then-sleep thread pool with atomic work stealing (balances P-cores & E-cores)
// ---------------------------------------------------------------------------------------------

inline void set_thread_blas_single() {
#if defined(JMT_HAVE_ACCELERATE)
  if (__builtin_available(macOS 15.0, iOS 18.0, *)) {
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
  }
#endif
}

struct ScopedSingleThreadBlas {
#if defined(JMT_HAVE_ACCELERATE)
  unsigned int prev = 0;
  bool active = false;
  ScopedSingleThreadBlas() {
    if (__builtin_available(macOS 15.0, iOS 18.0, *)) {
      prev = static_cast<unsigned int>(BLASGetThreading());
      if (prev != static_cast<unsigned int>(BLAS_THREADING_SINGLE_THREADED)) {
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        active = true;
      }
    }
  }
  ~ScopedSingleThreadBlas() {
    if (active) {
      if (__builtin_available(macOS 15.0, iOS 18.0, *)) {
        BLASSetThreading(static_cast<enum BLAS_THREADING>(prev));
      }
    }
  }
#endif
};

#if defined(__x86_64__)
inline void cpu_relax() {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_ia32_pause();
#endif
}
#endif

class ThreadPool {
 public:
  explicit ThreadPool(int threads) : threads_(std::max(1, threads)) {
    workers_.reserve(static_cast<size_t>(threads_ - 1));
    for (int t = 1; t < threads_; ++t) {
      workers_.emplace_back([this] { worker_loop(); });
    }
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
  }

  int size() const { return threads_; }

  // Dynamic work-stealing over [0, total) in chunks of `chunk_size`.
  template <typename Fn>
  void parallel_chunks(int total, int chunk_size, Fn&& fn) {
    if (total <= 0) return;
    chunk_size = std::max(1, chunk_size);
    const int num_chunks = (total + chunk_size - 1) / chunk_size;
    if (threads_ <= 1 || num_chunks <= 1) {
      fn(0, total);
      return;
    }
    std::atomic<int> next_chunk{0};
    auto runner = [&]() {
      for (;;) {
        const int c = next_chunk.fetch_add(1, std::memory_order_relaxed);
        if (c >= num_chunks) break;
        const int b = c * chunk_size;
        const int e = std::min(total, b + chunk_size);
        fn(b, e);
      }
    };
    dispatch(runner);
  }

  // Convenience parallel_for splitting [0, n) into fine chunks for load balancing.
  template <typename Fn>
  void parallel_for(int n, Fn&& fn, int min_chunk = 1) {
    if (n <= 0) return;
    if (threads_ <= 1 || n <= min_chunk) {
      fn(0, n);
      return;
    }
    // ~4 chunks per thread balances heterogeneous P+E cores while keeping atomic overhead tiny.
    const int target = threads_ * 4;
    const int chunk = std::max(min_chunk, (n + target - 1) / target);
    parallel_chunks(n, chunk, std::forward<Fn>(fn));
  }

 private:
  void dispatch(const std::function<void()>& task) {
    const int nw = static_cast<int>(workers_.size());
    task_ = &task;
    remaining_.store(nw, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lock(mu_);
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    task();
#if defined(__x86_64__)
    for (int spin = 0; spin < 1024 && remaining_.load(std::memory_order_acquire) > 0; ++spin) cpu_relax();
#endif
    while (remaining_.load(std::memory_order_acquire) > 0) std::this_thread::yield();
    task_ = nullptr;
  }

  // Waits a moment for the next task before the caller sleeps. On x86-64 up to about 50 us: waking a thread there
  // costs as much as a small operation. Elsewhere only briefly: on Apple silicon the long wait made LightGlue 3 to
  // 11 % slower.
  uint64_t spin_for_work(uint64_t seen) const {
#if defined(__x86_64__)
    const auto start = std::chrono::steady_clock::now();
    do {
      for (int i = 0; i < 64; ++i) {
        const uint64_t g = gen_.load(std::memory_order_acquire);
        if (g != seen) return g;
        cpu_relax();
      }
    } while (std::chrono::steady_clock::now() - start < std::chrono::microseconds(50));
#else
    for (int i = 0; i < 256; ++i) {
      const uint64_t g = gen_.load(std::memory_order_acquire);
      if (g != seen) return g;
    }
#endif
    return seen;
  }

  void worker_loop() {
    set_thread_blas_single();
    uint64_t seen = 0;
    for (;;) {
      uint64_t g = gen_.load(std::memory_order_acquire);
      if (g == seen) {
        // Brief spin to absorb back-to-back ops without kernel sleep latency.
        g = spin_for_work(seen);
        if (g == seen) {
          std::unique_lock<std::mutex> lock(mu_);
          cv_.wait(lock, [&] { return gen_.load(std::memory_order_acquire) != seen || stop_; });
          g = gen_.load(std::memory_order_acquire);
        }
      }
      if (stop_) return;
      seen = g;
      (*task_)();
      remaining_.fetch_sub(1, std::memory_order_release);
    }
  }

  int threads_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> remaining_{0};
  const std::function<void()>* task_ = nullptr;
  bool stop_ = false;
};

// ---------------------------------------------------------------------------------------------
// SIMD math helpers (exp, erf/GELU, activations, dot products)
// ---------------------------------------------------------------------------------------------

#if defined(JMT_CPU_X86_KERNELS)
#define JMT_CPU_X86 1
const SimdKernels* const kSimd = simd_kernels();  // null: the scalar loops
static_assert(static_cast<int>(SimdAct::None) == static_cast<int>(Act::None) &&
              static_cast<int>(SimdAct::Gelu) == static_cast<int>(Act::Gelu) &&
              static_cast<int>(SimdAct::Relu) == static_cast<int>(Act::Relu), "SimdAct mirrors Act");
inline SimdAct simd_act(Act act) { return static_cast<SimdAct>(act); }
#else
#define JMT_CPU_X86 0
#endif

constexpr float kLog2E = 1.44269504088896341f;

inline float erf_approx_scalar(float x) {
  const float a = std::fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * a);
  const float poly =
      t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  const float y = 1.0f - poly * std::exp(-a * a);
  return x < 0.0f ? -y : y;
}

inline float activate_scalar(float v, Act act) {
  if (act == Act::Gelu) return 0.5f * v * (1.0f + erf_approx_scalar(v * 0.70710678118654752440f));
  if (act == Act::Relu) return v > 0.0f ? v : 0.0f;
  return v;
}

#if JMT_CPU_NEON
// Accurate vectorized exp2f for 4 floats (max relative error < 2e-7, handles underflow cleanly).
inline float32x4_t neon_exp2_4(float32x4_t x) {
  const float32x4_t max_x = vdupq_n_f32(127.5f);
  const float32x4_t min_x = vdupq_n_f32(-126.0f);
  const uint32x4_t underflow = vcltq_f32(x, min_x);
  x = vminq_f32(vmaxq_f32(x, min_x), max_x);
  float32x4_t n = vrndnq_f32(x);
  float32x4_t r = vsubq_f32(x, n);
  // Minimax polynomial for 2^r on [-0.5, 0.5] (relative error < 1.2e-7).
  float32x4_t p = vdupq_n_f32(1.535336188319500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.339887440266574e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(9.618437357674640e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.550332471162809e-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(2.402264791363012e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(6.931471805599453e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
  float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
  return vbslq_f32(underflow, vdupq_n_f32(0.0f), vmulq_f32(p, pow2n));
}

// Accurate vectorized expf for 4 floats (max relative error < 2e-7, handles underflow cleanly).
inline float32x4_t neon_exp4(float32x4_t x) {
  return neon_exp2_4(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
}

inline float32x4_t neon_gelu4(float32x4_t v) {
  const float32x4_t z = vmulq_f32(v, vdupq_n_f32(0.70710678118654752440f));
  const float32x4_t a = vabsq_f32(z);
  const float32x4_t t = vdivq_f32(vdupq_n_f32(1.0f), vfmaq_f32(vdupq_n_f32(1.0f), a, vdupq_n_f32(0.3275911f)));
  float32x4_t poly = vdupq_n_f32(1.061405429f);
  poly = vfmaq_f32(vdupq_n_f32(-1.453152027f), poly, t);
  poly = vfmaq_f32(vdupq_n_f32(1.421413741f), poly, t);
  poly = vfmaq_f32(vdupq_n_f32(-0.284496736f), poly, t);
  poly = vfmaq_f32(vdupq_n_f32(0.254829592f), poly, t);
  poly = vmulq_f32(poly, t);
  const float32x4_t e = neon_exp4(vnegq_f32(vmulq_f32(a, a)));
  const float32x4_t y = vfmsq_f32(vdupq_n_f32(1.0f), poly, e);
  const uint32x4_t neg = vcltzq_f32(z);
  const float32x4_t erf_v = vbslq_f32(neg, vnegq_f32(y), y);
  return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), v), vaddq_f32(vdupq_n_f32(1.0f), erf_v));
}
#endif

// Applies optional bias, activation, and residual in-place on a contiguous block Y (rows, cols).
inline void apply_epilogue(float* Y, int rows, int cols, const float* bias, Act act, const float* residual, int res_stride) {
  if (!bias && act == Act::None && !residual) return;
  for (int r = 0; r < rows; ++r) {
    float* y = Y + static_cast<size_t>(r) * cols;
    const float* res = residual ? residual + static_cast<size_t>(r) * res_stride : nullptr;
#if JMT_CPU_X86
    if (kSimd) {
      kSimd->epilogue(y, cols, bias, simd_act(act), res);
      continue;
    }
#endif
    int j = 0;
#if JMT_CPU_NEON
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; j + 4 <= cols; j += 4) {
      float32x4_t v = vld1q_f32(y + j);
      if (bias) v = vaddq_f32(v, vld1q_f32(bias + j));
      if (act == Act::Gelu) v = neon_gelu4(v);
      else if (act == Act::Relu) v = vmaxq_f32(v, zero);
      if (res) v = vaddq_f32(v, vld1q_f32(res + j));
      vst1q_f32(y + j, v);
    }
#endif
    for (; j < cols; ++j) {
      float v = y[j];
      if (bias) v += bias[j];
      if (act != Act::None) v = activate_scalar(v, act);
      if (res) v += res[j];
      y[j] = v;
    }
  }
}

// Fast dot product of two contiguous float arrays.
inline float dot_f32(const float* a, const float* b, int n) {
#if JMT_CPU_X86
  if (kSimd) return kSimd->dot(a, b, n);
#endif
  int i = 0;
  float sum = 0.0f;
#if JMT_CPU_NEON
  float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
  for (; i + 8 <= n; i += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  s0 = vaddq_f32(s0, s1);
  for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
  sum = vaddvq_f32(s0);
#endif
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

// ---------------------------------------------------------------------------------------------
// Portable packed-weight SIMD GEMM microkernels (NEON 6x12, AVX2 6x16, AVX-512 14x32, scalar fallback)
// Used on non-Apple platforms, Wasm, or when JMT_CPU_BLAS=0.
// ---------------------------------------------------------------------------------------------

#if JMT_CPU_NEON
constexpr int kPanelN = 12;
constexpr int kMicroM = 6;

// Computes C (mr x 12, stride ldc) += A (mr x kc, stride lda) * B_packed (kc x 12).
inline void microkernel_neon_6x12(int mr, int kc, const float* A, int lda, const float* Bp, float* C, int ldc) {
  float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f);
  float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f);
  float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f);
  float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f);
  float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f), c42 = vdupq_n_f32(0.0f);
  float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f), c52 = vdupq_n_f32(0.0f);
  const float* a0 = A;
  const float* a1 = A + (mr > 1 ? lda : 0);
  const float* a2 = A + (mr > 2 ? 2 * lda : 0);
  const float* a3 = A + (mr > 3 ? 3 * lda : 0);
  const float* a4 = A + (mr > 4 ? 4 * lda : 0);
  const float* a5 = A + (mr > 5 ? 5 * lda : 0);
  for (int k = 0; k < kc; ++k) {
    const float32x4_t b0 = vld1q_f32(Bp + k * 12);
    const float32x4_t b1 = vld1q_f32(Bp + k * 12 + 4);
    const float32x4_t b2 = vld1q_f32(Bp + k * 12 + 8);
    float32x4_t av = vdupq_n_f32(a0[k]);
    c00 = vfmaq_f32(c00, b0, av); c01 = vfmaq_f32(c01, b1, av); c02 = vfmaq_f32(c02, b2, av);
    av = vdupq_n_f32(a1[k]);
    c10 = vfmaq_f32(c10, b0, av); c11 = vfmaq_f32(c11, b1, av); c12 = vfmaq_f32(c12, b2, av);
    av = vdupq_n_f32(a2[k]);
    c20 = vfmaq_f32(c20, b0, av); c21 = vfmaq_f32(c21, b1, av); c22 = vfmaq_f32(c22, b2, av);
    av = vdupq_n_f32(a3[k]);
    c30 = vfmaq_f32(c30, b0, av); c31 = vfmaq_f32(c31, b1, av); c32 = vfmaq_f32(c32, b2, av);
    av = vdupq_n_f32(a4[k]);
    c40 = vfmaq_f32(c40, b0, av); c41 = vfmaq_f32(c41, b1, av); c42 = vfmaq_f32(c42, b2, av);
    av = vdupq_n_f32(a5[k]);
    c50 = vfmaq_f32(c50, b0, av); c51 = vfmaq_f32(c51, b1, av); c52 = vfmaq_f32(c52, b2, av);
  }
  const float32x4_t rows[6][3] = {{c00, c01, c02}, {c10, c11, c12}, {c20, c21, c22},
                                  {c30, c31, c32}, {c40, c41, c42}, {c50, c51, c52}};
  for (int r = 0; r < mr; ++r) {
    float* cr = C + static_cast<size_t>(r) * ldc;
    vst1q_f32(cr, vaddq_f32(vld1q_f32(cr), rows[r][0]));
    vst1q_f32(cr + 4, vaddq_f32(vld1q_f32(cr + 4), rows[r][1]));
    vst1q_f32(cr + 8, vaddq_f32(vld1q_f32(cr + 8), rows[r][2]));
  }
}
#elif JMT_CPU_X86
const int kPanelN = kSimd ? kSimd->panel_n : 16;
const int kMicroM = kSimd ? kSimd->micro_m : 6;
#else
constexpr int kPanelN = 16;
constexpr int kMicroM = 6;
#endif
constexpr int kMaxTile = 14 * 32;  // floats of the largest microkernel's tile

#if !JMT_CPU_NEON
inline void microkernel_scalar(int mr, int nr, int kc, const float* A, int lda, const float* Bp, int ldb, float* C, int ldc) {
  for (int k = 0; k < kc; ++k) {
    const float* bp = Bp + static_cast<size_t>(k) * ldb;
    for (int r = 0; r < mr; ++r) {
      const float a = A[static_cast<size_t>(r) * lda + k];
      float* cr = C + static_cast<size_t>(r) * ldc;
      for (int j = 0; j < nr; ++j) cr[j] += a * bp[j];
    }
  }
}
#endif

// Packs B (N, K) row-major into panels of (ceil(N/kPanelN), K, kPanelN).
inline void pack_b_trans(const float* B, int N, int K, int ldb, float* packed) {
  const int panels = (N + kPanelN - 1) / kPanelN;
  for (int p = 0; p < panels; ++p) {
    const int n0 = p * kPanelN;
    const int nr = std::min(kPanelN, N - n0);
    float* dst = packed + static_cast<size_t>(p) * K * kPanelN;
    for (int k = 0; k < K; ++k) {
      for (int j = 0; j < nr; ++j) dst[static_cast<size_t>(k) * kPanelN + j] = B[static_cast<size_t>(n0 + j) * ldb + k];
      for (int j = nr; j < kPanelN; ++j) dst[static_cast<size_t>(k) * kPanelN + j] = 0.0f;
    }
  }
}

// Packs B (K, N) row-major (non-transposed) into panels of (ceil(N/kPanelN), K, kPanelN).
inline void pack_b_notrans(const float* B, int K, int N, int ldb, float* packed) {
  const int panels = (N + kPanelN - 1) / kPanelN;
  for (int p = 0; p < panels; ++p) {
    const int n0 = p * kPanelN;
    const int nr = std::min(kPanelN, N - n0);
    float* dst = packed + static_cast<size_t>(p) * K * kPanelN;
    for (int k = 0; k < K; ++k) {
      const float* src = B + static_cast<size_t>(k) * ldb + n0;
      for (int j = 0; j < nr; ++j) dst[static_cast<size_t>(k) * kPanelN + j] = src[j];
      for (int j = nr; j < kPanelN; ++j) dst[static_cast<size_t>(k) * kPanelN + j] = 0.0f;
    }
  }
}

// Single-threaded SIMD GEMM on a row block: C (M, N) = beta * C + alpha * A (M, K) * B_packed.
inline void gemm_packed_block(int M, int N, int K, float alpha, const float* A, int lda, const float* B_packed,
                              float beta, float* C, int ldc) {
  const int panels = (N + kPanelN - 1) / kPanelN;
  const int KC = 256;
#if JMT_CPU_X86
  if (kSimd && (beta == 0.0f || beta == 1.0f)) {
    for (int k0 = 0; k0 < K; k0 += KC) {
      const int kc = std::min(KC, K - k0);
      for (int p = 0; p < panels; ++p) {
        const int n0 = p * kPanelN;
        const float* Bp = B_packed + (static_cast<size_t>(p) * K + k0) * kPanelN;
        for (int r0 = 0; r0 < M; r0 += kMicroM)
          kSimd->gemm(std::min(kMicroM, M - r0), std::min(kPanelN, N - n0), kc, alpha, A + static_cast<size_t>(r0) * lda + k0,
                      lda, Bp, C + static_cast<size_t>(r0) * ldc + n0, ldc, k0 > 0 || beta == 1.0f);
      }
    }
    return;
  }
#endif
  if (beta == 0.0f) {
    for (int r = 0; r < M; ++r) std::memset(C + static_cast<size_t>(r) * ldc, 0, static_cast<size_t>(N) * sizeof(float));
  } else if (beta != 1.0f) {
    for (int r = 0; r < M; ++r) {
      float* cr = C + static_cast<size_t>(r) * ldc;
      for (int j = 0; j < N; ++j) cr[j] *= beta;
    }
  }
  float tmp[kMaxTile];
  for (int k0 = 0; k0 < K; k0 += KC) {
    const int kc = std::min(KC, K - k0);
    for (int p = 0; p < panels; ++p) {
      const int n0 = p * kPanelN;
      const int nr = std::min(kPanelN, N - n0);
      const float* Bp = B_packed + (static_cast<size_t>(p) * K + k0) * kPanelN;
      for (int r0 = 0; r0 < M; r0 += kMicroM) {
        const int mr = std::min(kMicroM, M - r0);
        const float* Ap = A + static_cast<size_t>(r0) * lda + k0;
        if (nr == kPanelN && alpha == 1.0f) {
#if JMT_CPU_NEON
          microkernel_neon_6x12(mr, kc, Ap, lda, Bp, C + static_cast<size_t>(r0) * ldc + n0, ldc);
#else
          microkernel_scalar(mr, nr, kc, Ap, lda, Bp, kPanelN, C + static_cast<size_t>(r0) * ldc + n0, ldc);
#endif
        } else {
          std::memset(tmp, 0, sizeof(tmp));
#if JMT_CPU_NEON
          microkernel_neon_6x12(mr, kc, Ap, lda, Bp, tmp, kPanelN);
#else
          microkernel_scalar(mr, nr, kc, Ap, lda, Bp, kPanelN, tmp, kPanelN);
#endif
          for (int r = 0; r < mr; ++r) {
            float* cr = C + static_cast<size_t>(r0 + r) * ldc + n0;
            for (int j = 0; j < nr; ++j) cr[j] += alpha * tmp[r * kPanelN + j];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// CpuOps implementation
// ---------------------------------------------------------------------------------------------

class CpuOps : public Ops {
 public:
  explicit CpuOps(int num_threads)
      : pool_buf_(std::make_shared<CpuBufferPool>()),
        threads_(std::max(1, num_threads > 0 ? num_threads : static_cast<int>(std::thread::hardware_concurrency()))),
        tp_(threads_) {
#if defined(JMT_HAVE_ACCELERATE)
    const char* env = std::getenv("JMT_CPU_BLAS");
    use_blas_ = !(env && std::string(env) == "0");
    if (__builtin_available(macOS 15.0, iOS 18.0, *)) {
      blas_per_thread_ = true;
    }
#endif
  }

  ~CpuOps() override { prof_.report(); }

  TensorPtr upload(const float* data, int h, int w, int c) override {
    auto out = make(h, w, c);
    if (out->size()) std::memcpy(out->data(), data, out->size() * sizeof(float));
    return out;
  }

  TensorPtr preprocess(const float* rgb, int height, int width, int out_h, int out_w, const float mean[3],
                       const float std[3]) override {
    ProfileScope ps(prof_, "preprocess");
    auto out = make(out_h, out_w, 3);
    tp_.parallel_for(out_h, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y)
        preprocess_row(rgb, height, width, out_h, out_w, mean, std, y, out->row(y * out_w));
    });
    return out;
  }

  TensorPtr preprocess_u8(const unsigned char* data, int height, int width, int stride, int channels, int out_h,
                          int out_w, const float mean[3], const float std[3]) override {
    ProfileScope ps(prof_, "preprocess_u8");
    auto out = make(out_h, out_w, 3);
    std::vector<int> x0s(out_w), x1s(out_w);
    std::vector<float> txs(out_w);
    for (int x = 0; x < out_w; ++x) resize_source(x, out_w, width, &x0s[x], &x1s[x], &txs[x]);
    const float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / std[0], 1.0f / std[1], 1.0f / std[2]};
    tp_.parallel_for(out_h, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y) {
        int y0, y1;
        float ty;
        resize_source(y, out_h, height, &y0, &y1, &ty);
        const float wy0 = 1.0f - ty, wy1 = ty;
        const unsigned char* r0 = data + static_cast<size_t>(y0) * stride;
        const unsigned char* r1 = data + static_cast<size_t>(y1) * stride;
        float* o = out->row(y * out_w);
        for (int x = 0; x < out_w; ++x) {
          const float tx = txs[x], wx0 = 1.0f - tx, wx1 = tx;
          const unsigned char* p00 = r0 + static_cast<size_t>(x0s[x]) * channels;
          const unsigned char* p01 = r0 + static_cast<size_t>(x1s[x]) * channels;
          const unsigned char* p10 = r1 + static_cast<size_t>(x0s[x]) * channels;
          const unsigned char* p11 = r1 + static_cast<size_t>(x1s[x]) * channels;
          for (int c = 0; c < 3; ++c) {
            const int ci = channels == 1 ? 0 : c;
            const float top = static_cast<float>(p00[ci]) * inv255 * wx0 + static_cast<float>(p01[ci]) * inv255 * wx1;
            const float bot = static_cast<float>(p10[ci]) * inv255 * wx0 + static_cast<float>(p11[ci]) * inv255 * wx1;
            o[x * 3 + c] = (top * wy0 + bot * wy1 - mean[c]) * inv_std[c];
          }
        }
      }
    });
    return out;
  }

  TensorPtr linear(const TensorPtr& xp, const Param& weight, const Param* bias) override {
    return linear_fused(xp, weight, bias, Act::None, nullptr);
  }

  TensorPtr linear_fused(const TensorPtr& xp, const Param& weight, const Param* bias, Act act,
                         const TensorPtr& residual) override {
    const CpuTensor& x = cpu(xp);
    const int out_c = weight.shape[0], in_c = weight.shape[1];
    if (weight.shape.size() != 2 || in_c != x.c) throw std::runtime_error("linear: shape mismatch");
    if (residual && (residual->n() != x.n() || residual->c != out_c))
      throw std::runtime_error("linear: residual shape mismatch");
    ProfileScope ps(prof_, "linear %d->%d n=%d", in_c, out_c, x.n());
    auto out = make(x.h, x.w, out_c);
    const CpuTensor* res = residual ? &cpu(residual) : nullptr;
    const float* bptr = bias ? bias->data : nullptr;
    const float* rptr = res ? res->row(0) : nullptr;
    const int rstride = res ? res->stride : 0;
    gemm_linear(x.row(0), x.n(), in_c, x.stride, weight, out_c, bptr, act, rptr, rstride, out->data());
    return out;
  }

  TensorPtr conv(const TensorPtr& xp, const Param& weight, const Param& bias, int k, int stride, int pad) override {
    const CpuTensor& x = cpu(xp);
    const int out_c = weight.shape[0], in_c = weight.shape[1];
    if (weight.shape.size() != 4 || in_c != x.c || weight.shape[2] != k) throw std::runtime_error("conv: shape mismatch");
    const int oh = (x.h + 2 * pad - k) / stride + 1, ow = (x.w + 2 * pad - k) / stride + 1, cols = k * k * in_c;
    ProfileScope ps(prof_, "conv%d %d->%d %dx%d", k, in_c, out_c, ow, oh);
    auto patches = make(oh, ow, cols);
    const int x_stride = x.stride;
    tp_.parallel_for(oh, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y) {
        for (int xo = 0; xo < ow; ++xo) {
          float* p = patches->row(y * ow + xo);
          const bool inside = (y * stride - pad >= 0 && y * stride - pad + k <= x.h &&
                               xo * stride - pad >= 0 && xo * stride - pad + k <= x.w);
          if (inside) {
            for (int ky = 0; ky < k; ++ky) {
              const float* xr = x.row((y * stride - pad + ky) * x.w + (xo * stride - pad));
              for (int kx = 0; kx < k; ++kx)
                std::memcpy(p + (ky * k + kx) * in_c, xr + static_cast<size_t>(kx) * x_stride,
                            static_cast<size_t>(in_c) * sizeof(float));
            }
          } else {
            std::memset(p, 0, static_cast<size_t>(cols) * sizeof(float));
            for (int ky = 0; ky < k; ++ky) {
              const int sy = y * stride - pad + ky;
              if (sy < 0 || sy >= x.h) continue;
              for (int kx = 0; kx < k; ++kx) {
                const int sx = xo * stride - pad + kx;
                if (sx < 0 || sx >= x.w) continue;
                std::memcpy(p + (ky * k + kx) * in_c, x.row(sy * x.w + sx), static_cast<size_t>(in_c) * sizeof(float));
              }
            }
          }
        }
      }
    });
    auto out = make(oh, ow, out_c);
    if (use_blas_) {
      // Cache (out_c, cols) ordered (ky, kx, ch) so cblas_sgemm uses CblasTrans directly.
      std::vector<float>& w_row = conv_cache_[weight.data];
      if (w_row.empty()) {
        w_row.resize(static_cast<size_t>(out_c) * cols);
        for (int o = 0; o < out_c; ++o)
          for (int ch = 0; ch < in_c; ++ch)
            for (int t = 0; t < k * k; ++t)
              w_row[static_cast<size_t>(o) * cols + t * in_c + ch] =
                  weight.data[(static_cast<size_t>(o) * in_c + ch) * k * k + t];
      }
      gemm_blas_fused(patches->data(), oh * ow, cols, cols, w_row.data(), out_c, 1.0f, bias.data, Act::None, nullptr, 0,
                      out->data());
    } else {
      std::vector<float>& w_packed = packed_cache_[weight.data];
      if (w_packed.empty()) {
        std::vector<float> w_row(static_cast<size_t>(out_c) * cols);
        for (int o = 0; o < out_c; ++o)
          for (int ch = 0; ch < in_c; ++ch)
            for (int t = 0; t < k * k; ++t)
              w_row[static_cast<size_t>(o) * cols + t * in_c + ch] =
                  weight.data[(static_cast<size_t>(o) * in_c + ch) * k * k + t];
        const int panels = (out_c + kPanelN - 1) / kPanelN;
        w_packed.resize(static_cast<size_t>(panels) * cols * kPanelN);
        pack_b_trans(w_row.data(), out_c, cols, cols, w_packed.data());
      }
      gemm_simd_fused(patches->data(), oh * ow, cols, cols, w_packed.data(), out_c, 1.0f, bias.data, Act::None, nullptr, 0,
                      out->data());
    }
    return out;
  }

  TensorPtr dwconv7(const TensorPtr& xp, const Param& weight, const Param& bias) override {
    const CpuTensor& x = cpu(xp);
    const int h = x.h, w = x.w, c = x.c;
    ProfileScope ps(prof_, "dwconv7 c%d %dx%d", c, w, h);
    std::vector<float>& taps = conv_cache_[weight.data];  // (49, c)
    if (taps.empty()) {
      taps.resize(static_cast<size_t>(49) * c);
      for (int ch = 0; ch < c; ++ch)
        for (int t = 0; t < 49; ++t) taps[static_cast<size_t>(t) * c + ch] = weight.data[static_cast<size_t>(ch) * 49 + t];
    }
    auto out = make(h, w, c);
    const int x_stride = x.stride;
    const float* tbase = taps.data();
    const float* bptr = bias.data;
    tp_.parallel_for(h, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y) {
        const bool y_in = (y >= 3 && y < h - 3);
        int xo = 0;
        // Left border (or entire row if y is on border or w < 10).
        const int x_in_start = (y_in && w >= 10) ? 3 : w;
        const int x_in_end = (y_in && w >= 10) ? (w - 3) : w;
        auto do_border = [&](int x_pos) {
          float* o = out->row(y * w + x_pos);
          std::memcpy(o, bptr, static_cast<size_t>(c) * sizeof(float));
          for (int ky = 0; ky < 7; ++ky) {
            const int sy = y + ky - 3;
            if (sy < 0 || sy >= h) continue;
            for (int kx = 0; kx < 7; ++kx) {
              const int sx = x_pos + kx - 3;
              if (sx < 0 || sx >= w) continue;
              const float* in = x.row(sy * w + sx);
              const float* t = tbase + static_cast<size_t>(ky * 7 + kx) * c;
#if JMT_CPU_X86
              if (kSimd) {
                kSimd->mul_add(t, in, o, c);
                continue;
              }
#endif
              int ch = 0;
#if JMT_CPU_NEON
              for (; ch + 8 <= c; ch += 8) {
                vst1q_f32(o + ch, vfmaq_f32(vld1q_f32(o + ch), vld1q_f32(t + ch), vld1q_f32(in + ch)));
                vst1q_f32(o + ch + 4, vfmaq_f32(vld1q_f32(o + ch + 4), vld1q_f32(t + ch + 4), vld1q_f32(in + ch + 4)));
              }
              for (; ch + 4 <= c; ch += 4)
                vst1q_f32(o + ch, vfmaq_f32(vld1q_f32(o + ch), vld1q_f32(t + ch), vld1q_f32(in + ch)));
#endif
              for (; ch < c; ++ch) o[ch] += t[ch] * in[ch];
            }
          }
        };
        for (; xo < x_in_start; ++xo) do_border(xo);
        // Interior pixels: 4 horizontal outputs at a time, reusing input loads and tap vectors!
        for (; xo + 4 <= x_in_end; xo += 4) {
          float* o0 = out->row(y * w + xo);
          float* o1 = o0 + c;
          float* o2 = o0 + 2 * c;
          float* o3 = o0 + 3 * c;
#if JMT_CPU_X86
          if (kSimd) {
            const float* rows[7];
            for (int ky = 0; ky < 7; ++ky) rows[ky] = x.row((y + ky - 3) * w + (xo - 3));
            kSimd->dwconv7x4(rows, static_cast<size_t>(x_stride), tbase, bptr, c, o0);
            continue;
          }
#endif
          int ch = 0;
#if JMT_CPU_NEON
          for (; ch + 4 <= c; ch += 4) {
            const float32x4_t bv = vld1q_f32(bptr + ch);
            float32x4_t a0 = bv, a1 = bv, a2 = bv, a3 = bv;
            for (int ky = 0; ky < 7; ++ky) {
              const float* xr = x.row((y + ky - 3) * w + (xo - 3)) + ch;
              const float* tr = tbase + static_cast<size_t>(ky * 7) * c + ch;
              float32x4_t x0 = vld1q_f32(xr + 0 * x_stride);
              float32x4_t x1 = vld1q_f32(xr + 1 * x_stride);
              float32x4_t x2 = vld1q_f32(xr + 2 * x_stride);
              float32x4_t x3 = vld1q_f32(xr + 3 * x_stride);
              float32x4_t t = vld1q_f32(tr);
              a0 = vfmaq_f32(a0, t, x0); a1 = vfmaq_f32(a1, t, x1); a2 = vfmaq_f32(a2, t, x2); a3 = vfmaq_f32(a3, t, x3);
              float32x4_t x4 = vld1q_f32(xr + 4 * x_stride);
              t = vld1q_f32(tr + 1 * c);
              a0 = vfmaq_f32(a0, t, x1); a1 = vfmaq_f32(a1, t, x2); a2 = vfmaq_f32(a2, t, x3); a3 = vfmaq_f32(a3, t, x4);
              float32x4_t x5 = vld1q_f32(xr + 5 * x_stride);
              t = vld1q_f32(tr + 2 * c);
              a0 = vfmaq_f32(a0, t, x2); a1 = vfmaq_f32(a1, t, x3); a2 = vfmaq_f32(a2, t, x4); a3 = vfmaq_f32(a3, t, x5);
              float32x4_t x6 = vld1q_f32(xr + 6 * x_stride);
              t = vld1q_f32(tr + 3 * c);
              a0 = vfmaq_f32(a0, t, x3); a1 = vfmaq_f32(a1, t, x4); a2 = vfmaq_f32(a2, t, x5); a3 = vfmaq_f32(a3, t, x6);
              float32x4_t x7 = vld1q_f32(xr + 7 * x_stride);
              t = vld1q_f32(tr + 4 * c);
              a0 = vfmaq_f32(a0, t, x4); a1 = vfmaq_f32(a1, t, x5); a2 = vfmaq_f32(a2, t, x6); a3 = vfmaq_f32(a3, t, x7);
              float32x4_t x8 = vld1q_f32(xr + 8 * x_stride);
              t = vld1q_f32(tr + 5 * c);
              a0 = vfmaq_f32(a0, t, x5); a1 = vfmaq_f32(a1, t, x6); a2 = vfmaq_f32(a2, t, x7); a3 = vfmaq_f32(a3, t, x8);
              float32x4_t x9 = vld1q_f32(xr + 9 * x_stride);
              t = vld1q_f32(tr + 6 * c);
              a0 = vfmaq_f32(a0, t, x6); a1 = vfmaq_f32(a1, t, x7); a2 = vfmaq_f32(a2, t, x8); a3 = vfmaq_f32(a3, t, x9);
            }
            vst1q_f32(o0 + ch, a0);
            vst1q_f32(o1 + ch, a1);
            vst1q_f32(o2 + ch, a2);
            vst1q_f32(o3 + ch, a3);
          }
#endif
          for (; ch < c; ++ch) {
            float a0 = bptr[ch], a1 = a0, a2 = a0, a3 = a0;
            for (int ky = 0; ky < 7; ++ky) {
              const float* xr = x.row((y + ky - 3) * w + (xo - 3)) + ch;
              const float* tr = tbase + static_cast<size_t>(ky * 7) * c + ch;
              for (int kx = 0; kx < 7; ++kx) {
                const float tv = tr[static_cast<size_t>(kx) * c];
                a0 += tv * xr[static_cast<size_t>(kx + 0) * x_stride];
                a1 += tv * xr[static_cast<size_t>(kx + 1) * x_stride];
                a2 += tv * xr[static_cast<size_t>(kx + 2) * x_stride];
                a3 += tv * xr[static_cast<size_t>(kx + 3) * x_stride];
              }
            }
            o0[ch] = a0; o1[ch] = a1; o2[ch] = a2; o3[ch] = a3;
          }
        }
        for (; xo < w; ++xo) do_border(xo);
      }
    });
    return out;
  }

  TensorPtr layer_norm(const TensorPtr& xp, const Param& gain, const Param& bias, float eps) override {
    return layer_norm_act(xp, gain, bias, eps, Act::None);
  }

  TensorPtr layer_norm_act(const TensorPtr& xp, const Param& gain, const Param& bias, float eps, Act act) override {
    const CpuTensor& x = cpu(xp);
    const int g = static_cast<int>(gain.size());
    if (g <= 0 || x.c % g != 0) throw std::runtime_error("layer_norm: shape mismatch");
    ProfileScope ps(prof_, "layer_norm c%d g%d n=%d", x.c, g, x.n());
    auto out = make(x.h, x.w, x.c);
    const float* gp = gain.data;
    const float* bp = bias.data;
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i)
        for (int c0 = 0; c0 < x.c; c0 += g)
          norm_group(x.row(i) + c0, out->row(i) + c0, g, gp, bp, eps, act);
    });
    return out;
  }

  TensorPtr layer_norm_rotary(const TensorPtr& xp, const Param& gain, const Param& bias, float eps,
                              const std::vector<float>& cos, const std::vector<float>& sin, int heads) override {
    const CpuTensor& x = cpu(xp);
    const int g = static_cast<int>(gain.size());
    const int pairs = x.c / heads / 2;
    if (g <= 0 || x.c % g != 0 || static_cast<int>(cos.size()) != x.n() * pairs)
      throw std::runtime_error("layer_norm_rotary: shape mismatch");
    if (g != pairs * 2) return Ops::layer_norm_rotary(xp, gain, bias, eps, cos, sin, heads);
    ProfileScope ps(prof_, "ln_rotary c%d n=%d", x.c, x.n());
    auto out = make(x.h, x.w, x.c);
    const float* gp = gain.data;
    const float* bp = bias.data;
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        const float* cp = cos.data() + static_cast<size_t>(i) * pairs;
        const float* sp = sin.data() + static_cast<size_t>(i) * pairs;
        for (int hd = 0; hd < heads; ++hd) {
          const float* in = x.row(i) + hd * g;
          float* o = out->row(i) + hd * g;
          norm_group(in, o, g, gp, bp, eps, Act::None);
          rotary_head_inplace(o, cp, sp, pairs);
        }
      }
    });
    return out;
  }

  TensorPtr concat_norm(const TensorPtr& ap, const TensorPtr& bp, const Param& gain, const Param& bias,
                        float eps) override {
    const CpuTensor &a = cpu(ap), &b = cpu(bp);
    const int g = static_cast<int>(gain.size());
    if (a.n() != b.n() || g <= 0 || b.c % g != 0) throw std::runtime_error("concat_norm: shape mismatch");
    ProfileScope ps(prof_, "concat_norm %d+%d n=%d", a.c, b.c, a.n());
    auto out = make(a.h, a.w, a.c + b.c);
    const float* gp = gain.data;
    const float* bp_ = bias.data;
    tp_.parallel_for(a.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        float* o = out->row(i);
        std::memcpy(o, a.row(i), static_cast<size_t>(a.c) * sizeof(float));
        for (int c0 = 0; c0 < b.c; c0 += g) norm_group(b.row(i) + c0, o + a.c + c0, g, gp, bp_, eps, Act::None);
      }
    });
    return out;
  }

  TensorPtr gelu(const TensorPtr& xp) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "gelu");
    auto out = make(x.h, x.w, x.c);
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int r = begin; r < end; ++r) {
        const float* in = x.row(r);
        float* o = out->row(r);
#if JMT_CPU_X86
        if (kSimd) {
          std::memcpy(o, in, static_cast<size_t>(x.c) * sizeof(float));
          kSimd->epilogue(o, x.c, nullptr, SimdAct::Gelu, nullptr);
          continue;
        }
#endif
        int j = 0;
#if JMT_CPU_NEON
        for (; j + 4 <= x.c; j += 4) vst1q_f32(o + j, neon_gelu4(vld1q_f32(in + j)));
#endif
        for (; j < x.c; ++j) o[j] = activate_scalar(in[j], Act::Gelu);
      }
    });
    return out;
  }

  TensorPtr relu(const TensorPtr& xp) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "relu");
    auto out = make(x.h, x.w, x.c);
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int r = begin; r < end; ++r) {
        const float* in = x.row(r);
        float* o = out->row(r);
        int j = 0;
#if JMT_CPU_NEON
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (; j + 4 <= x.c; j += 4) vst1q_f32(o + j, vmaxq_f32(vld1q_f32(in + j), zero));
#endif
        for (; j < x.c; ++j) o[j] = in[j] > 0.0f ? in[j] : 0.0f;
      }
    });
    return out;
  }

  TensorPtr add(const TensorPtr& ap, const TensorPtr& bp) override {
    const CpuTensor &a = cpu(ap), &b = cpu(bp);
    if (a.size() != b.size()) throw std::runtime_error("add: shape mismatch");
    ProfileScope ps(prof_, "add");
    auto out = make(a.h, a.w, a.c);
    tp_.parallel_for(a.n(), [&](int begin, int end) {
      for (int r = begin; r < end; ++r) {
        const float *ar = a.row(r), *br = b.row(r);
        float* o = out->row(r);
        int j = 0;
#if JMT_CPU_NEON
        for (; j + 4 <= a.c; j += 4) vst1q_f32(o + j, vaddq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
#endif
        for (; j < a.c; ++j) o[j] = ar[j] + br[j];
      }
    });
    return out;
  }

  TensorPtr concat(const TensorPtr& ap, const TensorPtr& bp) override {
    const CpuTensor &a = cpu(ap), &b = cpu(bp);
    if (a.n() != b.n()) throw std::runtime_error("concat: shape mismatch");
    ProfileScope ps(prof_, "concat");
    auto out = make(a.h, a.w, a.c + b.c);
    tp_.parallel_for(a.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        std::memcpy(out->row(i), a.row(i), static_cast<size_t>(a.c) * sizeof(float));
        std::memcpy(out->row(i) + a.c, b.row(i), static_cast<size_t>(b.c) * sizeof(float));
      }
    });
    return out;
  }

  // Zero-copy strided channel slice view!
  TensorPtr slice(const TensorPtr& xp, int first, int count) override {
    const CpuTensor& x = cpu(xp);
    if (first < 0 || count < 0 || first + count > x.c) throw std::runtime_error("slice: range out of bounds");
    return std::make_shared<CpuTensor>(x, first, count);
  }

  TensorPtr pixel_unshuffle2(const TensorPtr& xp) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "pixel_unshuffle2");
    auto out = make(x.h / 2, x.w / 2, x.c * 4);
    tp_.parallel_for(out->h, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y)
        for (int xo = 0; xo < out->w; ++xo) {
          float* o = out->row(y * out->w + xo);
          const float* p00 = x.row((2 * y) * x.w + 2 * xo);
          const float* p01 = x.row((2 * y) * x.w + 2 * xo + 1);
          const float* p10 = x.row((2 * y + 1) * x.w + 2 * xo);
          const float* p11 = x.row((2 * y + 1) * x.w + 2 * xo + 1);
          for (int ch = 0; ch < x.c; ++ch) {
            o[ch * 4 + 0] = p00[ch];
            o[ch * 4 + 1] = p01[ch];
            o[ch * 4 + 2] = p10[ch];
            o[ch * 4 + 3] = p11[ch];
          }
        }
    });
    return out;
  }

  TensorPtr resize(const TensorPtr& xp, int out_h, int out_w) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "resize");
    auto out = make(out_h, out_w, x.c);
    std::vector<int> x0s(out_w), x1s(out_w);
    std::vector<float> txs(out_w);
    for (int xo = 0; xo < out_w; ++xo) resize_source(xo, out_w, x.w, &x0s[xo], &x1s[xo], &txs[xo]);
    tp_.parallel_for(out_h, [&](int y_begin, int y_end) {
      for (int y = y_begin; y < y_end; ++y) {
        int y0, y1;
        float ty;
        resize_source(y, out_h, x.h, &y0, &y1, &ty);
        const float wy0 = 1.0f - ty, wy1 = ty;
        for (int xo = 0; xo < out_w; ++xo) {
          const float tx = txs[xo], wx0 = 1.0f - tx, wx1 = tx;
          const float w00 = wx0 * wy0, w01 = wx1 * wy0, w10 = wx0 * wy1, w11 = wx1 * wy1;
          const float *p00 = x.row(y0 * x.w + x0s[xo]), *p01 = x.row(y0 * x.w + x1s[xo]);
          const float *p10 = x.row(y1 * x.w + x0s[xo]), *p11 = x.row(y1 * x.w + x1s[xo]);
          float* o = out->row(y * out_w + xo);
#if JMT_CPU_X86
          if (kSimd) {
            const float weights[4] = {w00, w01, w10, w11};
            kSimd->blend4(p00, p01, p10, p11, weights, o, x.c);
            continue;
          }
#endif
          int ch = 0;
#if JMT_CPU_NEON
          const float32x4_t v00 = vdupq_n_f32(w00), v01 = vdupq_n_f32(w01);
          const float32x4_t v10 = vdupq_n_f32(w10), v11 = vdupq_n_f32(w11);
          for (; ch + 4 <= x.c; ch += 4) {
            float32x4_t r = vmulq_f32(vld1q_f32(p00 + ch), v00);
            r = vfmaq_f32(r, vld1q_f32(p01 + ch), v01);
            r = vfmaq_f32(r, vld1q_f32(p10 + ch), v10);
            r = vfmaq_f32(r, vld1q_f32(p11 + ch), v11);
            vst1q_f32(o + ch, r);
          }
#endif
          for (; ch < x.c; ++ch)
            o[ch] = p00[ch] * w00 + p01[ch] * w01 + p10[ch] * w10 + p11[ch] * w11;
        }
      }
    });
    return out;
  }

  TensorPtr l2_normalize(const TensorPtr& xp) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "l2_normalize");
    auto out = make(x.h, x.w, x.c);
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        const float* in = x.row(i);
        float* o = out->row(i);
        const float sq = dot_f32(in, in, x.c);
        const float inv = 1.0f / std::max(std::sqrt(sq), 1e-12f);
        int j = 0;
#if JMT_CPU_NEON
        const float32x4_t vi = vdupq_n_f32(inv);
        for (; j + 4 <= x.c; j += 4) vst1q_f32(o + j, vmulq_f32(vld1q_f32(in + j), vi));
#endif
        for (; j < x.c; ++j) o[j] = in[j] * inv;
      }
    });
    return out;
  }

  TensorPtr rotary(const TensorPtr& xp, const std::vector<float>& cos, const std::vector<float>& sin,
                   int heads) override {
    const CpuTensor& x = cpu(xp);
    const int pairs = x.c / heads / 2;
    if (static_cast<int>(cos.size()) != x.n() * pairs) throw std::runtime_error("rotary: shape mismatch");
    ProfileScope ps(prof_, "rotary");
    auto out = make(x.h, x.w, x.c);
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        const float* cp = cos.data() + static_cast<size_t>(i) * pairs;
        const float* sp = sin.data() + static_cast<size_t>(i) * pairs;
        for (int hd = 0; hd < heads; ++hd)
          rotary_head(x.row(i) + hd * pairs * 2, out->row(i) + hd * pairs * 2, cp, sp, pairs);
      }
    });
    return out;
  }

  TensorPtr rotary_keypoints(const TensorPtr& xp, const TensorPtr& cosp, const TensorPtr& sinp, int heads) override {
    const CpuTensor &x = cpu(xp), &c = cpu(cosp), &sn = cpu(sinp);
    const int pairs = x.c / heads / 2;
    if (c.n() != x.n() || c.c != pairs || sn.n() != x.n() || sn.c != pairs)
      throw std::runtime_error("rotary: shape mismatch");
    ProfileScope ps(prof_, "rotary_kpts");
    auto out = make(x.h, x.w, x.c);
    tp_.parallel_for(x.n(), [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        const float* cp = c.row(i);
        const float* sp = sn.row(i);
        for (int hd = 0; hd < heads; ++hd)
          rotary_head(x.row(i) + hd * pairs * 2, out->row(i) + hd * pairs * 2, cp, sp, pairs);
      }
    });
    return out;
  }

  TensorPtr gather_rows(const TensorPtr& xp, const std::vector<int>& rows) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "gather_rows");
    const int count = static_cast<int>(rows.size());
    for (int r : rows)
      if (r < 0 || r >= x.n()) throw std::runtime_error("gather_rows: index out of range");
    auto out = make(1, count, x.c);
    tp_.parallel_for(count, [&](int begin, int end) {
      for (int r = begin; r < end; ++r)
        std::memcpy(out->row(r), x.row(rows[r]), static_cast<size_t>(x.c) * sizeof(float));
    });
    return out;
  }

  TensorPtr attention(const TensorPtr& qp, const TensorPtr& kp, const TensorPtr& vp, int heads) override {
    const CpuTensor &q = cpu(qp), &k = cpu(kp), &v = cpu(vp);
    const int D = q.c / heads, P = q.n(), S = k.n();
    ProfileScope ps(prof_, "attention P=%d S=%d h=%d d=%d", P, S, heads, D);
    auto out = make(q.h, q.w, q.c);
    if (P == 0 || S == 0) return out;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float scale2 = scale * kLog2E;  // the softmax is computed with powers of 2

    // Per head: K and V contiguous for BLAS (as they are when there is one head), packed in panels otherwise.
    const bool direct_kv = (heads == 1 && k.contiguous() && v.contiguous());
    CpuPtr kh_buf, vh_buf, k_packed, v_packed;
    [[maybe_unused]] const float* kh_base = direct_kv ? k.data() : nullptr;
    [[maybe_unused]] const float* vh_base = direct_kv ? v.data() : nullptr;
    const int BK = std::min(use_blas_ ? 512 : 256, S);
    const int k_tiles = (S + BK - 1) / BK;
    const size_t k_tile_stride = static_cast<size_t>((BK + kPanelN - 1) / kPanelN) * D * kPanelN;
    const size_t v_tile_stride = static_cast<size_t>((D + kPanelN - 1) / kPanelN) * BK * kPanelN;
    if (use_blas_ && !direct_kv) {
      kh_buf = make(heads, S, D);
      vh_buf = make(heads, S, D);
      kh_base = kh_buf->data();
      vh_base = vh_buf->data();
      tp_.parallel_for(S, [&](int s_begin, int s_end) {
        for (int s = s_begin; s < s_end; ++s) {
          const float* kr = k.row(s);
          const float* vr = v.row(s);
          for (int hd = 0; hd < heads; ++hd) {
            std::memcpy(kh_buf->data() + (static_cast<size_t>(hd) * S + s) * D, kr + hd * D,
                        static_cast<size_t>(D) * sizeof(float));
            std::memcpy(vh_buf->data() + (static_cast<size_t>(hd) * S + s) * D, vr + hd * D,
                        static_cast<size_t>(D) * sizeof(float));
          }
        }
      });
    } else if (!use_blas_) {
      k_packed = make(heads, k_tiles, static_cast<int>(k_tile_stride));
      v_packed = make(heads, k_tiles, static_cast<int>(v_tile_stride));
      tp_.parallel_chunks(heads * k_tiles, 1, [&](int b, int e) {
        for (int idx = b; idx < e; ++idx) {
          const int hd = idx / k_tiles, s0 = (idx % k_tiles) * BK, sn = std::min(BK, S - s0);
          pack_b_trans(k.row(s0) + hd * D, sn, D, k.stride, k_packed->row(idx));
          pack_b_notrans(v.row(s0) + hd * D, sn, D, v.stride, v_packed->row(idx));
        }
      });
    }

    const int BQ = (use_blas_ && P * heads >= threads_ * 256) ? 128 : 64 / kMicroM * kMicroM;
    const int q_blocks = (P + BQ - 1) / BQ;
    const int total_tasks = heads * q_blocks;

    [[maybe_unused]] ScopedSingleThreadBlas blas_guard;
    tp_.parallel_chunks(total_tasks, 1, [&](int t_begin, int t_end) {
      thread_local std::vector<float> q_blk, s_blk, o_blk, row_max, row_sum;
      if (q_blk.size() < static_cast<size_t>(BQ) * D) q_blk.resize(static_cast<size_t>(BQ) * D);
      if (s_blk.size() < static_cast<size_t>(BQ) * BK) s_blk.resize(static_cast<size_t>(BQ) * BK);
      if (o_blk.size() < static_cast<size_t>(BQ) * D) o_blk.resize(static_cast<size_t>(BQ) * D);
      if (row_max.size() < static_cast<size_t>(BQ)) row_max.resize(BQ);
      if (row_sum.size() < static_cast<size_t>(BQ)) row_sum.resize(BQ);

      for (int task = t_begin; task < t_end; ++task) {
        const int hd = task / q_blocks;
        const int qb = task % q_blocks;
        const int p0 = qb * BQ;
        const int pm = std::min(BQ, P - p0);
        [[maybe_unused]] const float* kh = kh_base + static_cast<size_t>(hd) * S * D;
        [[maybe_unused]] const float* vh = vh_base + static_cast<size_t>(hd) * S * D;

        // Pack Q block (pm, D).
        for (int r = 0; r < pm; ++r) {
          std::memcpy(q_blk.data() + static_cast<size_t>(r) * D, q.row(p0 + r) + hd * D,
                      static_cast<size_t>(D) * sizeof(float));
        }
        std::memset(o_blk.data(), 0, static_cast<size_t>(pm) * D * sizeof(float));
        for (int r = 0; r < pm; ++r) {
          row_max[r] = -INFINITY;
          row_sum[r] = 0.0f;
        }

        for (int kt = 0; kt < k_tiles; ++kt) {
          const int s0 = kt * BK;
          const int sn = std::min(BK, S - s0);
          // 1. S_blk (pm, sn) = scale2 * Q_blk (pm, D) * K_blk (sn, D)^T
#if defined(JMT_HAVE_ACCELERATE)
          if (use_blas_) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, pm, sn, D, scale2, q_blk.data(), D,
                        kh + static_cast<size_t>(s0) * D, D, 0.0f, s_blk.data(), sn);
          } else
#endif
          {
            const float* kp_tile = k_packed->row(hd * k_tiles + kt);
            gemm_packed_block(pm, sn, D, scale2, q_blk.data(), D, kp_tile, 0.0f, s_blk.data(), sn);
          }

          // 2. Online softmax over S_blk rows -> P_blk in-place
          for (int r = 0; r < pm; ++r) {
            float* sr = s_blk.data() + static_cast<size_t>(r) * sn;
            float tile_max = sr[0];
            int j = 1;
#if JMT_CPU_X86
            if (kSimd) tile_max = kSimd->max(sr, sn), j = sn;
#endif
#if JMT_CPU_NEON
            if (sn >= 16) {
              float32x4_t m0 = vld1q_f32(sr), m1 = vld1q_f32(sr + 4);
              float32x4_t m2 = vld1q_f32(sr + 8), m3 = vld1q_f32(sr + 12);
              for (j = 16; j + 16 <= sn; j += 16) {
                m0 = vmaxq_f32(m0, vld1q_f32(sr + j));
                m1 = vmaxq_f32(m1, vld1q_f32(sr + j + 4));
                m2 = vmaxq_f32(m2, vld1q_f32(sr + j + 8));
                m3 = vmaxq_f32(m3, vld1q_f32(sr + j + 12));
              }
              m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
              for (; j + 4 <= sn; j += 4) m0 = vmaxq_f32(m0, vld1q_f32(sr + j));
              tile_max = vmaxvq_f32(m0);
            } else if (sn >= 4) {
              float32x4_t mv = vld1q_f32(sr);
              for (j = 4; j + 4 <= sn; j += 4) mv = vmaxq_f32(mv, vld1q_f32(sr + j));
              tile_max = vmaxvq_f32(mv);
            }
#endif
            for (; j < sn; ++j) tile_max = std::max(tile_max, sr[j]);

            const float old_max = row_max[r];
            const float new_max = std::max(old_max, tile_max);
            if (new_max > old_max) {
              if (old_max != -INFINITY) {
                const float shrink = std::exp2(old_max - new_max);
                row_sum[r] *= shrink;
                float* orow = o_blk.data() + static_cast<size_t>(r) * D;
                int c = 0;
#if JMT_CPU_NEON
                const float32x4_t sv = vdupq_n_f32(shrink);
                for (; c + 4 <= D; c += 4) vst1q_f32(orow + c, vmulq_f32(vld1q_f32(orow + c), sv));
#endif
                for (; c < D; ++c) orow[c] *= shrink;
              }
              row_max[r] = new_max;
            }
            float sum = 0.0f;
            j = 0;
#if JMT_CPU_NEON
            const float32x4_t nm = vdupq_n_f32(new_max);
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (; j + 16 <= sn; j += 16) {
              float32x4_t e0 = neon_exp2_4(vsubq_f32(vld1q_f32(sr + j), nm));
              float32x4_t e1 = neon_exp2_4(vsubq_f32(vld1q_f32(sr + j + 4), nm));
              float32x4_t e2 = neon_exp2_4(vsubq_f32(vld1q_f32(sr + j + 8), nm));
              float32x4_t e3 = neon_exp2_4(vsubq_f32(vld1q_f32(sr + j + 12), nm));
              vst1q_f32(sr + j, e0);
              vst1q_f32(sr + j + 4, e1);
              vst1q_f32(sr + j + 8, e2);
              vst1q_f32(sr + j + 12, e3);
              s0 = vaddq_f32(s0, e0);
              s1 = vaddq_f32(s1, e1);
              s2 = vaddq_f32(s2, e2);
              s3 = vaddq_f32(s3, e3);
            }
            s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            for (; j + 4 <= sn; j += 4) {
              float32x4_t ev = neon_exp2_4(vsubq_f32(vld1q_f32(sr + j), nm));
              vst1q_f32(sr + j, ev);
              s0 = vaddq_f32(s0, ev);
            }
            sum = vaddvq_f32(s0);
            for (; j < sn; ++j) {
              const float ev = std::exp2(sr[j] - new_max);
              sr[j] = ev;
              sum += ev;
            }
#else
#if JMT_CPU_X86
            if (kSimd) sum = kSimd->exp2_sum(sr, sn, new_max), j = sn;
#endif
            for (; j < sn; ++j) {
              const float ev = std::exp2(sr[j] - new_max);
              sr[j] = ev;
              sum += ev;
            }
#endif
            row_sum[r] += sum;
          }

          // 3. O_blk (pm, D) += P_blk (pm, sn) * V_blk (sn, D)
#if defined(JMT_HAVE_ACCELERATE)
          if (use_blas_) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, pm, D, sn, 1.0f, s_blk.data(), sn,
                        vh + static_cast<size_t>(s0) * D, D, 1.0f, o_blk.data(), D);
          } else
#endif
          {
            const float* vp_tile = v_packed->row(hd * k_tiles + kt);
            gemm_packed_block(pm, D, sn, 1.0f, s_blk.data(), sn, vp_tile, 1.0f, o_blk.data(), D);
          }
        }

        // Write normalized output back to (P, heads * D).
        for (int r = 0; r < pm; ++r) {
          const float inv = 1.0f / row_sum[r];
          const float* src = o_blk.data() + static_cast<size_t>(r) * D;
          float* dst = out->row(p0 + r) + hd * D;
          int c = 0;
#if JMT_CPU_NEON
          const float32x4_t iv = vdupq_n_f32(inv);
          for (; c + 4 <= D; c += 4) vst1q_f32(dst + c, vmulq_f32(vld1q_f32(src + c), iv));
#endif
          for (; c < D; ++c) dst[c] = src[c] * inv;
        }
      }
    });
    return out;
  }

  void assignment(const TensorPtr& ap, const TensorPtr& bp, const TensorPtr& zap, const TensorPtr& zbp,
                  std::vector<int>* best0, std::vector<float>* max0, std::vector<int>* best1,
                  std::vector<float>* max1) override {
    const CpuTensor &a = cpu(ap), &b = cpu(bp), &za = cpu(zap), &zb = cpu(zbp);
    const int M = a.n(), N = b.n(), d = a.c;
    if (d != b.c || za.n() != M || zb.n() != N || za.c != 1 || zb.c != 1)
      throw std::runtime_error("assignment: shape mismatch");
    ProfileScope ps(prof_, "assignment M=%d N=%d", M, N);
    best0->assign(M, -1), max0->assign(M, -INFINITY), best1->assign(N, -1), max1->assign(N, -INFINITY);
    if (M == 0 || N == 0) return;

    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    auto s_t = make(1, M, N);
    float* s = s_t->data();
    std::vector<float> row_lse(M), col_lse(N), ls0(M), ls1(N);

    // Pack b for non-BLAS path if needed.
    CpuPtr b_packed;
    if (!use_blas_) b_packed = pack_rows(b);

    // 1. Compute S = scale * A * B^T and row_lse + ls0 in the same pass while S rows are hot in cache!
    const int MR = 64 / kMicroM * kMicroM;
    {
      [[maybe_unused]] ScopedSingleThreadBlas blas_guard;
      tp_.parallel_chunks(M, MR, [&](int r0, int r1) {
        const int bm = r1 - r0;
        float* s_blk = s + static_cast<size_t>(r0) * N;
#if defined(JMT_HAVE_ACCELERATE)
        if (use_blas_) {
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, bm, N, d, scale, a.row(r0), a.stride, b.row(0), b.stride,
                      0.0f, s_blk, N);
        } else
#endif
        {
          gemm_packed_block(bm, N, d, scale, a.row(r0), a.stride, b_packed->data(), 0.0f, s_blk, N);
        }
        for (int i = r0; i < r1; ++i) {
          const float* r = s + static_cast<size_t>(i) * N;
#if JMT_CPU_X86
          if (kSimd) {
            const float most = kSimd->max(r, N);
            row_lse[i] = most + std::log(kSimd->exp2_sum_scaled(r, N, most, kLog2E));
            ls0[i] = log_sigmoid(za.row(i)[0]);
            continue;
          }
#endif
          float top = r[0];
          int j = 1;
#if JMT_CPU_NEON
          if (N >= 4) {
            float32x4_t mv = vld1q_f32(r);
            for (j = 4; j + 4 <= N; j += 4) mv = vmaxq_f32(mv, vld1q_f32(r + j));
            top = vmaxvq_f32(mv);
          }
#endif
          for (; j < N; ++j) top = std::max(top, r[j]);
          float sum = 0.0f;
          j = 0;
#if JMT_CPU_NEON
          const float32x4_t tv = vdupq_n_f32(top);
          float32x4_t sum4 = vdupq_n_f32(0.0f);
          for (; j + 4 <= N; j += 4) sum4 = vaddq_f32(sum4, neon_exp4(vsubq_f32(vld1q_f32(r + j), tv)));
          sum = vaddvq_f32(sum4);
#endif
          for (; j < N; ++j) sum += std::exp(r[j] - top);
          row_lse[i] = top + std::log(sum);
          ls0[i] = log_sigmoid(za.row(i)[0]);
        }
      });
    }

    // 2. Column LSE + ls1, vectorized over contiguous column tiles.
    tp_.parallel_for(N, [&](int c0, int c1) {
      const int cn = c1 - c0;
      std::vector<float> top(cn, -INFINITY), sum(cn, 0.0f);
      for (int i = 0; i < M; ++i) {
        const float* r = s + static_cast<size_t>(i) * N + c0;
        int j = 0;
#if JMT_CPU_X86
        if (kSimd) kSimd->max_into(r, top.data(), cn), j = cn;
#endif
#if JMT_CPU_NEON
        for (; j + 4 <= cn; j += 4) vst1q_f32(&top[j], vmaxq_f32(vld1q_f32(&top[j]), vld1q_f32(r + j)));
#endif
        for (; j < cn; ++j) top[j] = std::max(top[j], r[j]);
      }
      for (int i = 0; i < M; ++i) {
        const float* r = s + static_cast<size_t>(i) * N + c0;
        int j = 0;
#if JMT_CPU_X86
        if (kSimd) kSimd->exp2_add_into(r, top.data(), kLog2E, sum.data(), cn), j = cn;
#endif
#if JMT_CPU_NEON
        for (; j + 4 <= cn; j += 4) {
          float32x4_t ev = neon_exp4(vsubq_f32(vld1q_f32(r + j), vld1q_f32(&top[j])));
          vst1q_f32(&sum[j], vaddq_f32(vld1q_f32(&sum[j]), ev));
        }
#endif
        for (; j < cn; ++j) sum[j] += std::exp(r[j] - top[j]);
      }
      for (int j = 0; j < cn; ++j) {
        col_lse[c0 + j] = top[j] + std::log(sum[j]);
        ls1[c0 + j] = log_sigmoid(zb.row(c0 + j)[0]);
      }
    }, 32);

    // Precompute column terms: c_term[j] = ls1[j] - col_lse[j] -> score(i,j) = (sij - row_lse[i]) + (sij - col_lse[j]) + (ls0[i] + ls1[j]).
    // Keep exact original floating-point addition order for agreement!
    auto score = [&](int i, int j, float sij) { return ((sij - row_lse[i]) + (sij - col_lse[j])) + (ls0[i] + ls1[j]); };

#if JMT_CPU_X86
    if (kSimd) {
      // 3 and 4 in one pass over s: each thread takes a range of rows, with its own best row per column; the
      // ranges are merged in row order, so ties still go to the lower index.
      const int parts = std::min(threads_, (M + 31) / 32), per_part = (M + parts - 1) / parts;
      std::vector<float> part_best(static_cast<size_t>(parts) * N, -INFINITY);
      std::vector<int> part_arg(static_cast<size_t>(parts) * N, -1);
      tp_.parallel_chunks(parts, 1, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p)
          for (int i = p * per_part; i < std::min(M, (p + 1) * per_part); ++i)
            kSimd->best_scores(s + static_cast<size_t>(i) * N, col_lse.data(), ls1.data(), row_lse[i], ls0[i], N,
                               &(*max0)[i], &(*best0)[i], i, part_best.data() + static_cast<size_t>(p) * N,
                               part_arg.data() + static_cast<size_t>(p) * N);
      });
      for (int p = 0; p < parts; ++p)
        for (int j = 0; j < N; ++j)
          if (part_best[static_cast<size_t>(p) * N + j] > (*max1)[j])
            (*max1)[j] = part_best[static_cast<size_t>(p) * N + j], (*best1)[j] = part_arg[static_cast<size_t>(p) * N + j];
      return;
    }
#endif

    // 3. Best column per row.
    tp_.parallel_for(M, [&](int r0, int r1) {
      for (int i = r0; i < r1; ++i) {
        const float* r = s + static_cast<size_t>(i) * N;
        const float lr = row_lse[i], l0 = ls0[i];
        int arg = 0;
        float best = score(i, 0, r[0]);
        for (int j = 1; j < N; ++j) {
          const float v = ((r[j] - lr) + (r[j] - col_lse[j])) + (l0 + ls1[j]);
          if (v > best) best = v, arg = j;
        }
        (*best0)[i] = arg, (*max0)[i] = best;
      }
    }, 32);

    // 4. Best row per column.
    tp_.parallel_for(N, [&](int c0, int c1) {
      for (int i = 0; i < M; ++i) {
        const float* r = s + static_cast<size_t>(i) * N;
        const float lr = row_lse[i], l0 = ls0[i];
        for (int j = c0; j < c1; ++j) {
          const float v = ((r[j] - lr) + (r[j] - col_lse[j])) + (l0 + ls1[j]);
          if (v > (*max1)[j]) (*max1)[j] = v, (*best1)[j] = i;
        }
      }
    }, 32);
  }

  TensorPtr sample(const TensorPtr& xp, const float* pts, int n) override {
    const CpuTensor& x = cpu(xp);
    ProfileScope ps(prof_, "sample");
    auto out = make(1, n, x.c);
    tp_.parallel_for(n, [&](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        float fx = (pts[2 * i] + 1.0f) * 0.5f * static_cast<float>(x.w) - 0.5f;
        float fy = (pts[2 * i + 1] + 1.0f) * 0.5f * static_cast<float>(x.h) - 0.5f;
        fx = std::min(std::max(fx, 0.0f), static_cast<float>(x.w - 1));
        fy = std::min(std::max(fy, 0.0f), static_cast<float>(x.h - 1));
        const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
        const int x1 = std::min(x0 + 1, x.w - 1), y1 = std::min(y0 + 1, x.h - 1);
        const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
        const float w00 = (1.0f - tx) * (1.0f - ty), w01 = tx * (1.0f - ty);
        const float w10 = (1.0f - tx) * ty, w11 = tx * ty;
        const float *p00 = x.row(y0 * x.w + x0), *p01 = x.row(y0 * x.w + x1);
        const float *p10 = x.row(y1 * x.w + x0), *p11 = x.row(y1 * x.w + x1);
        float* o = out->row(i);
#if JMT_CPU_X86
        if (kSimd) {
          const float weights[4] = {w00, w01, w10, w11};
          kSimd->blend4(p00, p01, p10, p11, weights, o, x.c);
          continue;
        }
#endif
        int ch = 0;
#if JMT_CPU_NEON
        const float32x4_t v00 = vdupq_n_f32(w00), v01 = vdupq_n_f32(w01);
        const float32x4_t v10 = vdupq_n_f32(w10), v11 = vdupq_n_f32(w11);
        for (; ch + 4 <= x.c; ch += 4) {
          float32x4_t r = vmulq_f32(vld1q_f32(p00 + ch), v00);
          r = vfmaq_f32(r, vld1q_f32(p01 + ch), v01);
          r = vfmaq_f32(r, vld1q_f32(p10 + ch), v10);
          r = vfmaq_f32(r, vld1q_f32(p11 + ch), v11);
          vst1q_f32(o + ch, r);
        }
#endif
        for (; ch < x.c; ++ch) o[ch] = p00[ch] * w00 + p01[ch] * w01 + p10[ch] * w10 + p11[ch] * w11;
      }
    });
    return out;
  }

  void readout(const TensorPtr& queryp, const TensorPtr& searchp, float temperature, std::vector<float>* coarse,
               std::vector<float>* mass) override {
    const CpuTensor &query = cpu(queryp), &search = cpu(searchp);
    const int N = query.n(), P = search.n(), d = query.c, h = search.h, w = search.w;
    ProfileScope ps(prof_, "readout N=%d P=%d", N, P);
    coarse->assign(static_cast<size_t>(N) * 2, 0.0f);
    mass->assign(N, 0.0f);
    if (N == 0 || P == 0) return;

    CpuPtr s_packed;
    if (!use_blas_) s_packed = pack_rows(search);

    const int BQ = 32;
    [[maybe_unused]] ScopedSingleThreadBlas blas_guard;
    tp_.parallel_chunks(N, BQ, [&](int q0, int q1) {
      const int bm = q1 - q0;
      thread_local std::vector<float> logits;
      thread_local ReadoutScratch scratch;
      if (logits.size() < static_cast<size_t>(bm) * P) logits.resize(static_cast<size_t>(bm) * P);
#if defined(JMT_HAVE_ACCELERATE)
      if (use_blas_) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, bm, P, d, temperature, query.row(q0), query.stride,
                    search.row(0), search.stride, 0.0f, logits.data(), P);
      } else
#endif
      {
        gemm_packed_block(bm, P, d, temperature, query.row(q0), query.stride, s_packed->data(), 0.0f, logits.data(), P);
      }
      for (int i = 0; i < bm; ++i)
        readout_row(logits.data() + static_cast<size_t>(i) * P, h, w, scratch,
                    coarse->data() + 2 * static_cast<size_t>(q0 + i), mass->data() + (q0 + i));
    });
  }

 private:
  CpuPtr make(int h, int w, int c) const { return std::make_shared<CpuTensor>(pool_buf_, h, w, c); }

  // x (n, c) packed as the right-hand side x^T of a product.
  CpuPtr pack_rows(const CpuTensor& x) {
    const int panels = (x.n() + kPanelN - 1) / kPanelN;
    CpuPtr packed = make(panels, x.c, kPanelN);
    tp_.parallel_for(panels, [&](int p0, int p1) {
      pack_b_trans(x.row(p0 * kPanelN), std::min(x.n(), p1 * kPanelN) - p0 * kPanelN, x.c, x.stride,
                   packed->data() + static_cast<size_t>(p0) * x.c * kPanelN);
    }, 8);
    return packed;
  }

  static inline void norm_group(const float* in, float* o, int g, const float* gain, const float* bias, float eps,
                                Act act) {
#if JMT_CPU_X86
    if (kSimd) return kSimd->norm(in, o, g, gain, bias, eps, simd_act(act));
#endif
    float mean = 0.0f;
    int j = 0;
#if JMT_CPU_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (; j + 8 <= g; j += 8) {
      s0 = vaddq_f32(s0, vld1q_f32(in + j));
      s1 = vaddq_f32(s1, vld1q_f32(in + j + 4));
    }
    s0 = vaddq_f32(s0, s1);
    for (; j + 4 <= g; j += 4) s0 = vaddq_f32(s0, vld1q_f32(in + j));
    mean = vaddvq_f32(s0);
#endif
    for (; j < g; ++j) mean += in[j];
    mean /= static_cast<float>(g);

    float var = 0.0f;
    j = 0;
#if JMT_CPU_NEON
    const float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    for (; j + 8 <= g; j += 8) {
      float32x4_t d0 = vsubq_f32(vld1q_f32(in + j), vm);
      float32x4_t d1 = vsubq_f32(vld1q_f32(in + j + 4), vm);
      v0 = vfmaq_f32(v0, d0, d0);
      v1 = vfmaq_f32(v1, d1, d1);
    }
    v0 = vaddq_f32(v0, v1);
    for (; j + 4 <= g; j += 4) {
      float32x4_t d0 = vsubq_f32(vld1q_f32(in + j), vm);
      v0 = vfmaq_f32(v0, d0, d0);
    }
    var = vaddvq_f32(v0);
#endif
    for (; j < g; ++j) {
      const float d = in[j] - mean;
      var += d * d;
    }
    const float inv = 1.0f / std::sqrt(var / static_cast<float>(g) + eps);
    j = 0;
#if JMT_CPU_NEON
    const float32x4_t vi = vdupq_n_f32(inv);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; j + 4 <= g; j += 4) {
      float32x4_t r = vfmaq_f32(vld1q_f32(bias + j), vmulq_f32(vsubq_f32(vld1q_f32(in + j), vm), vi), vld1q_f32(gain + j));
      if (act == Act::Gelu) r = neon_gelu4(r);
      else if (act == Act::Relu) r = vmaxq_f32(r, zero);
      vst1q_f32(o + j, r);
    }
#endif
    for (; j < g; ++j) o[j] = activate_scalar((in[j] - mean) * inv * gain[j] + bias[j], act);
  }

  static inline void rotary_head(const float* in, float* o, const float* cp, const float* sp, int pairs) {
#if JMT_CPU_X86
    if (kSimd) return kSimd->rotary(in, o, cp, sp, pairs);
#endif
    int j = 0;
#if JMT_CPU_NEON
    for (; j + 4 <= pairs; j += 4) {
      float32x4x2_t ab = vld2q_f32(in + 2 * j);
      float32x4_t cv = vld1q_f32(cp + j);
      float32x4_t sv = vld1q_f32(sp + j);
      float32x4x2_t res;
      res.val[0] = vfmsq_f32(vmulq_f32(ab.val[0], cv), ab.val[1], sv);
      res.val[1] = vfmaq_f32(vmulq_f32(ab.val[1], cv), ab.val[0], sv);
      vst2q_f32(o + 2 * j, res);
    }
#endif
    for (; j < pairs; ++j) {
      const float a = in[2 * j], b = in[2 * j + 1];
      o[2 * j] = a * cp[j] - b * sp[j];
      o[2 * j + 1] = b * cp[j] + a * sp[j];
    }
  }

  static inline void rotary_head_inplace(float* o, const float* cp, const float* sp, int pairs) {
    rotary_head(o, o, cp, sp, pairs);
  }

  void gemm_linear(const float* X, int n, int in_c, int x_stride, const Param& weight, int out_c, const float* bias,
                   Act act, const float* residual, int res_stride, float* Y) {
    if (n == 0 || out_c == 0) return;
    // Narrow output (e.g. out_c == 1 covisibility/confidence/matchability): direct SIMD dot products.
    if (out_c <= 4) {
      tp_.parallel_for(n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
          const float* xr = X + static_cast<size_t>(r) * x_stride;
          float* yr = Y + static_cast<size_t>(r) * out_c;
          const float* rr = residual ? residual + static_cast<size_t>(r) * res_stride : nullptr;
          for (int o = 0; o < out_c; ++o) {
            float v = dot_f32(xr, weight.data + static_cast<size_t>(o) * in_c, in_c);
            if (bias) v += bias[o];
            if (act != Act::None) v = activate_scalar(v, act);
            if (rr) v += rr[o];
            yr[o] = v;
          }
        }
      }, 64);
      return;
    }
    if (use_blas_) {
      gemm_blas_fused(X, n, in_c, x_stride, weight.data, out_c, 1.0f, bias, act, residual, res_stride, Y);
      return;
    }
    std::vector<float>& w_packed = packed_cache_[weight.data];
    if (w_packed.empty()) {
      const int panels = (out_c + kPanelN - 1) / kPanelN;
      w_packed.resize(static_cast<size_t>(panels) * in_c * kPanelN);
      pack_b_trans(weight.data, out_c, in_c, in_c, w_packed.data());
    }
    gemm_simd_fused(X, n, in_c, x_stride, w_packed.data(), out_c, 1.0f, bias, act, residual, res_stride, Y);
  }

  void gemm_blas_fused(const float* X, int n, int in_c, int x_stride, const float* W, int out_c, float scale,
                       const float* bias, Act act, const float* residual, int res_stride, float* Y) {
#if defined(JMT_HAVE_ACCELERATE)
    if (!blas_per_thread_ && threads_ > 1) {
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out_c, in_c, scale, X, x_stride, W, in_c, 0.0f, Y, out_c);
      if (bias || act != Act::None || residual) {
        tp_.parallel_for(n, [&](int r0, int r1) {
          apply_epilogue(Y + static_cast<size_t>(r0) * out_c, r1 - r0, out_c, bias, act,
                         residual ? residual + static_cast<size_t>(r0) * res_stride : nullptr, res_stride);
        }, 32);
      }
      return;
    }
    ScopedSingleThreadBlas blas_guard;
    // Choose row chunk size aligned to 64 rows so each chunk saturates SME/AMX while balancing P+E cores.
    const int min_rows = 64;
    const int target_chunks = threads_ * 2;
    const int row_chunk = std::max(min_rows, ((n + target_chunks - 1) / target_chunks + 63) / 64 * 64);
    if (n <= min_rows && out_c >= 256 && threads_ > 1) {
      // Small batch, wide output: split along out_c instead.
      const int col_chunk = std::max(64, ((out_c + threads_ - 1) / threads_ + 15) / 16 * 16);
      tp_.parallel_chunks(out_c, col_chunk, [&](int c0, int c1) {
        const int nc = c1 - c0;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, nc, in_c, scale, X, x_stride,
                    W + static_cast<size_t>(c0) * in_c, in_c, 0.0f, Y + c0, out_c);
        if (bias || act != Act::None || residual) {
          for (int r = 0; r < n; ++r) {
            apply_epilogue(Y + static_cast<size_t>(r) * out_c + c0, 1, nc, bias ? bias + c0 : nullptr, act,
                           residual ? residual + static_cast<size_t>(r) * res_stride + c0 : nullptr, res_stride);
          }
        }
      });
      return;
    }
    tp_.parallel_chunks(n, row_chunk, [&](int r0, int r1) {
      const int bm = r1 - r0;
      float* y_blk = Y + static_cast<size_t>(r0) * out_c;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, bm, out_c, in_c, scale, X + static_cast<size_t>(r0) * x_stride,
                  x_stride, W, in_c, 0.0f, y_blk, out_c);
      apply_epilogue(y_blk, bm, out_c, bias, act,
                     residual ? residual + static_cast<size_t>(r0) * res_stride : nullptr, res_stride);
    });
#else
    (void)X; (void)n; (void)in_c; (void)x_stride; (void)W; (void)out_c; (void)scale; (void)bias; (void)act; (void)residual;
    (void)res_stride; (void)Y;
#endif
  }

  void gemm_simd_fused(const float* X, int n, int in_c, int x_stride, const float* W_packed, int out_c, float scale,
                       const float* bias, Act act, const float* residual, int res_stride, float* Y) {
    const int row_chunk = std::min(kMicroM * 8, std::max(kMicroM * 4, ((n + threads_ * 3 - 1) / (threads_ * 3) + kMicroM - 1) / kMicroM * kMicroM));
    tp_.parallel_chunks(n, row_chunk, [&](int r0, int r1) {
      const int bm = r1 - r0;
      float* y_blk = Y + static_cast<size_t>(r0) * out_c;
      gemm_packed_block(bm, out_c, in_c, scale, X + static_cast<size_t>(r0) * x_stride, x_stride, W_packed, 0.0f, y_blk,
                        out_c);
      apply_epilogue(y_blk, bm, out_c, bias, act,
                     residual ? residual + static_cast<size_t>(r0) * res_stride : nullptr, res_stride);
    });
  }

  std::shared_ptr<CpuBufferPool> pool_buf_;
  int threads_;
  ThreadPool tp_;
  bool use_blas_ = false;
  [[maybe_unused]] bool blas_per_thread_ = false;
  CpuProfiler prof_;
  std::map<const float*, std::vector<float>> conv_cache_;
  std::map<const float*, std::vector<float>> packed_cache_;
};

}  // namespace

std::unique_ptr<Ops> make_cpu_ops(int num_threads) { return std::make_unique<CpuOps>(num_threads); }

}  // namespace jmt
