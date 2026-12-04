// convert.cu -- fused converter stages for NoisyLinear (LAB_RECORD E9).
//
// One kernel launch replaces the ~12 elementwise/reduction launches the
// reference path makes per converter stage.  It is NOT an approximation of
// the reference: every arithmetic step is the same IEEE operation, rounded
// to the tensor dtype at exactly the points where PyTorch's eager kernels
// round, so the result is bit-identical (gate G15 checks this exhaustively
// over all bf16 values and on every preset).  In particular:
//
//   * divisions, products and sums use explicit round-to-nearest
//     intrinsics (__fdiv_rn/__fmul_rn/__fadd_rn), and the file is built
//     with --fmad=false, so no multiply-add is ever contracted into an FMA;
//   * for bf16, every intermediate the reference stores as a bf16 tensor
//     is rounded to bf16 here too (rnd<T>), computed in fp32 in between,
//     which is what PyTorch's opmath does inside each eager kernel;
//   * clamp bounds are converted to the tensor dtype first, as ATen's
//     clamp_scalar kernels do (so at bf16 the upper level 2^(b-1)-1 rounds
//     like the reference's does);
//   * max reductions propagate NaN, like amax.  A max is exact, so the
//     reduction order is irrelevant.
//
// Reductions whose ORDER matters (the L2 norm for read noise) and the
// random draws are left to PyTorch, unchanged.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

namespace {

template <typename T> struct Tr;
template <> struct Tr<float> {
  using raw = float;
  static __device__ __forceinline__ float ld(const raw* p, int64_t i) { return p[i]; }
  static __device__ __forceinline__ float rnd(float v) { return v; }
  static __device__ __forceinline__ void st(raw* p, int64_t i, float v) { p[i] = v; }
};
template <> struct Tr<at::BFloat16> {
  using raw = __nv_bfloat16;
  static __device__ __forceinline__ float ld(const raw* p, int64_t i) { return __bfloat162float(p[i]); }
  static __device__ __forceinline__ float rnd(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
  static __device__ __forceinline__ void st(raw* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }
};

__device__ __forceinline__ float nanmax(float m, float v) {
  if (isnan(m)) return m;
  if (isnan(v)) return v;
  return v > m ? v : m;
}

struct QP {
  int bits;        // 0: no quantisation
  float inv_L;     // 1 / 2^(bits-1)            (exact: power of two)
  float fs_lo;     // T(1e-12): the reference's clamp(min=1e-12), in T
  float c_lo;      // T(-2^(bits-1))
  float c_hi;      // T(2^(bits-1) - 1)
  float sr;        // float(sigma_read); used only with noise
};

template <typename T>
__device__ __forceinline__ float quant(float v, float step, const QP& q) {
  // torch.round(x / step).clamp(-L, L - 1) * step, each op rounded to T.
  float d = Tr<T>::rnd(__fdiv_rn(v, step));
  float r = Tr<T>::rnd(rintf(d));
  float c = isnan(r) ? r : fminf(fmaxf(r, q.c_lo), q.c_hi);
  return Tr<T>::rnd(__fmul_rn(c, step));
}

// One block per row of length N.
//   v   = y                                   (analog MAC output / DAC input)
//   v   = T(v + T(noise * T(xnorm * sr)))     if noise   (read noise)
//   v   = quant(v, fs)                        if bits    (fs: fs_col[j], or
//                                                         the row's max|v|)
//   v   = T(acc + v)                          if acc     (K-tile accumulation)
//   v   = T(v + bias)                         if bias
template <typename T, int BS>
__global__ void row_stage_kernel(const typename Tr<T>::raw* __restrict__ y,
                                 const typename Tr<T>::raw* __restrict__ noise,
                                 const typename Tr<T>::raw* __restrict__ xnorm,
                                 const typename Tr<T>::raw* __restrict__ fs_col,
                                 const typename Tr<T>::raw* __restrict__ acc,
                                 const typename Tr<T>::raw* __restrict__ bias,
                                 typename Tr<T>::raw* __restrict__ out,
                                 int64_t N, QP q) {
  const int64_t row = blockIdx.x;
  const int64_t base = row * N;
  float s = 0.f;
  if (noise) s = Tr<T>::rnd(__fmul_rn(Tr<T>::ld(xnorm, row), q.sr));

  auto val = [&](int64_t j) -> float {
    float v = Tr<T>::ld(y, base + j);
    if (noise) {
      float t = Tr<T>::rnd(__fmul_rn(Tr<T>::ld(noise, base + j), s));
      v = Tr<T>::rnd(__fadd_rn(v, t));
    }
    return v;
  };

  float step_row = 0.f;
  if (q.bits && !fs_col) {
    // Pass 1: the row's full scale, max|v| (reference: abs().amax()).
    float m = 0.f;
    for (int64_t j = threadIdx.x; j < N; j += BS) m = nanmax(m, fabsf(val(j)));
    __shared__ float sh[BS / 32];
    for (int o = 16; o > 0; o >>= 1) m = nanmax(m, __shfl_down_sync(0xffffffff, m, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
      m = threadIdx.x < BS / 32 ? sh[threadIdx.x] : 0.f;
      for (int o = 16; o > 0; o >>= 1) m = nanmax(m, __shfl_down_sync(0xffffffff, m, o));
      if (threadIdx.x == 0) sh[0] = m;
    }
    __syncthreads();
    float fs = sh[0];
    fs = isnan(fs) ? fs : fmaxf(fs, q.fs_lo);          // clamp(min=1e-12)
    step_row = Tr<T>::rnd(__fmul_rn(fs, q.inv_L));     // fs / L
  }

  // Pass 2: finish and store.
  for (int64_t j = threadIdx.x; j < N; j += BS) {
    float v = val(j);
    if (q.bits) {
      float step = step_row;
      if (fs_col) {
        float fs = Tr<T>::ld(fs_col, j);
        fs = isnan(fs) ? fs : fmaxf(fs, q.fs_lo);
        step = Tr<T>::rnd(__fmul_rn(fs, q.inv_L));
      }
      v = quant<T>(v, step, q);
    }
    if (acc) v = Tr<T>::rnd(__fadd_rn(Tr<T>::ld(acc, base + j), v));
    if (bias) v = Tr<T>::rnd(__fadd_rn(v, Tr<T>::ld(bias, j)));
    Tr<T>::st(out, base + j, v);
  }
}

// The same stage when no row reduction is needed (no ADC, or a frozen
// per-column reference fs_col -- every realistic-periphery cell), laid out
// over (row, column-chunk) blocks instead of one block per row: with one
// block per row a decode step (8 rows) occupied 8 of 108 SMs.  Each element
// goes through exactly the operations of row_stage_kernel's pass 2, in the
// same order, so the output is bit-identical (gate G15b).
template <typename T, int BS, int PER>
__global__ void elem_stage_kernel(const typename Tr<T>::raw* __restrict__ y,
                                  const typename Tr<T>::raw* __restrict__ noise,
                                  const typename Tr<T>::raw* __restrict__ xnorm,
                                  const typename Tr<T>::raw* __restrict__ fs_col,
                                  const typename Tr<T>::raw* __restrict__ acc,
                                  const typename Tr<T>::raw* __restrict__ bias,
                                  typename Tr<T>::raw* __restrict__ out,
                                  int64_t N, QP q) {
  const int64_t row = blockIdx.y;
  const int64_t base = row * N;
  float s = 0.f;
  if (noise) s = Tr<T>::rnd(__fmul_rn(Tr<T>::ld(xnorm, row), q.sr));
  const int64_t j0 = static_cast<int64_t>(blockIdx.x) * (BS * PER) + threadIdx.x;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int64_t j = j0 + static_cast<int64_t>(k) * BS;
    if (j >= N) break;
    float v = Tr<T>::ld(y, base + j);
    if (noise) {
      float t = Tr<T>::rnd(__fmul_rn(Tr<T>::ld(noise, base + j), s));
      v = Tr<T>::rnd(__fadd_rn(v, t));
    }
    if (q.bits) {
      float fs = Tr<T>::ld(fs_col, j);
      fs = isnan(fs) ? fs : fmaxf(fs, q.fs_lo);
      const float step = Tr<T>::rnd(__fmul_rn(fs, q.inv_L));
      v = quant<T>(v, step, q);
    }
    if (acc) v = Tr<T>::rnd(__fadd_rn(Tr<T>::ld(acc, base + j), v));
    if (bias) v = Tr<T>::rnd(__fadd_rn(v, Tr<T>::ld(bias, j)));
    Tr<T>::st(out, base + j, v);
  }
}

// bf16 variant of elem_stage_kernel moving 8 values (16 bytes) per access
// where N % 8 == 0 and every pointer is 16-byte aligned.  The loads and
// stores are wider; each element's arithmetic is the scalar kernel's,
// unchanged and in the same order, so the output is bit-identical (G15e).
struct alignas(16) BF8 { __nv_bfloat16 v[8]; };

template <int BS>
__global__ void elem_stage_vec8_kernel(const __nv_bfloat16* __restrict__ y,
                                       const __nv_bfloat16* __restrict__ noise,
                                       const __nv_bfloat16* __restrict__ xnorm,
                                       const __nv_bfloat16* __restrict__ fs_col,
                                       const __nv_bfloat16* __restrict__ acc,
                                       const __nv_bfloat16* __restrict__ bias,
                                       __nv_bfloat16* __restrict__ out,
                                       int64_t N, QP q) {
  using Tb = Tr<at::BFloat16>;
  const int64_t row = blockIdx.y;
  const int64_t base = row * N;
  const int64_t j = (static_cast<int64_t>(blockIdx.x) * BS + threadIdx.x) * 8;
  if (j >= N) return;
  float s = 0.f;
  if (noise) s = Tb::rnd(__fmul_rn(__bfloat162float(xnorm[row]), q.sr));
  const BF8 yv = *reinterpret_cast<const BF8*>(y + base + j);
  BF8 nv{}, av{}, fv{}, bv{}, ov;
  if (noise) nv = *reinterpret_cast<const BF8*>(noise + base + j);
  if (acc) av = *reinterpret_cast<const BF8*>(acc + base + j);
  if (q.bits) fv = *reinterpret_cast<const BF8*>(fs_col + j);
  if (bias) bv = *reinterpret_cast<const BF8*>(bias + j);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = __bfloat162float(yv.v[k]);
    if (noise) {
      float t = Tb::rnd(__fmul_rn(__bfloat162float(nv.v[k]), s));
      v = Tb::rnd(__fadd_rn(v, t));
    }
    if (q.bits) {
      float fs = __bfloat162float(fv.v[k]);
      fs = isnan(fs) ? fs : fmaxf(fs, q.fs_lo);
      const float step = Tb::rnd(__fmul_rn(fs, q.inv_L));
      v = quant<at::BFloat16>(v, step, q);
    }
    if (acc) v = Tb::rnd(__fadd_rn(__bfloat162float(av.v[k]), v));
    if (bias) v = Tb::rnd(__fadd_rn(v, __bfloat162float(bv.v[k])));
    ov.v[k] = __float2bfloat16_rn(v);
  }
  *reinterpret_cast<BF8*>(out + base + j) = ov;
}

// All K-tiles of a realistic-periphery layer in one launch (LAB_RECORD E22).
// _forward_realistic_fused calls the stage once per 256-row K-tile, each call
// taking the previous call's output as `acc` and the last one adding the
// bias.  This kernel runs that chain for one element in one thread: for
// t = 0..n_t-1 exactly elem_stage_kernel's operations on tile t (noise, ADC
// against tile t's frozen reference), then T(acc + v) from the second tile
// on, then the bias -- the same IEEE operations in the same order, with the
// same roundings to T between them (the previous tile's output was stored
// as T and re-loaded; here it is kept in a register already rounded to T).
// Only for stages without a row reduction (frozen reference or no ADC).
constexpr int kMaxTiles = 96;
struct TilePtrs {
  const void* y[kMaxTiles];
  const void* noise[kMaxTiles];
  const void* xnorm[kMaxTiles];
};

template <typename T>
__device__ __forceinline__ float tile_elem(const TilePtrs& P, int t, int64_t row,
                                           int64_t idx, float v,
                                           const typename Tr<T>::raw* fs_tiles,
                                           int64_t N, int64_t j, bool has_noise,
                                           const QP& q) {
  using raw = typename Tr<T>::raw;
  if (has_noise) {
    const float s = Tr<T>::rnd(__fmul_rn(Tr<T>::ld((const raw*)P.xnorm[t], row), q.sr));
    const float tt = Tr<T>::rnd(__fmul_rn(Tr<T>::ld((const raw*)P.noise[t], idx), s));
    v = Tr<T>::rnd(__fadd_rn(v, tt));
  }
  if (q.bits) {
    float fs = Tr<T>::ld(fs_tiles, static_cast<int64_t>(t) * N + j);
    fs = isnan(fs) ? fs : fmaxf(fs, q.fs_lo);
    const float step = Tr<T>::rnd(__fmul_rn(fs, q.inv_L));
    v = quant<T>(v, step, q);
  }
  return v;
}

template <typename T, int BS, int PER>
__global__ void tiles_stage_kernel(TilePtrs P, int n_t, bool has_noise,
                                   const typename Tr<T>::raw* __restrict__ fs_tiles,
                                   const typename Tr<T>::raw* __restrict__ bias,
                                   typename Tr<T>::raw* __restrict__ out,
                                   int64_t N, QP q) {
  using raw = typename Tr<T>::raw;
  const int64_t row = blockIdx.y;
  const int64_t base = row * N;
  const int64_t j0 = static_cast<int64_t>(blockIdx.x) * (BS * PER) + threadIdx.x;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int64_t j = j0 + static_cast<int64_t>(k) * BS;
    if (j >= N) break;
    float acc = 0.f;
    for (int t = 0; t < n_t; ++t) {
      float v = Tr<T>::ld((const raw*)P.y[t], base + j);
      v = tile_elem<T>(P, t, row, base + j, v, fs_tiles, N, j, has_noise, q);
      acc = t ? Tr<T>::rnd(__fadd_rn(acc, v)) : v;
    }
    if (bias) acc = Tr<T>::rnd(__fadd_rn(acc, Tr<T>::ld(bias, j)));
    Tr<T>::st(out, base + j, acc);
  }
}

// bf16, 8 values per 16-byte access (N % 8 == 0, all pointers aligned).
template <int BS>
__global__ void tiles_stage_vec8_kernel(TilePtrs P, int n_t, bool has_noise,
                                        const __nv_bfloat16* __restrict__ fs_tiles,
                                        const __nv_bfloat16* __restrict__ bias,
                                        __nv_bfloat16* __restrict__ out,
                                        int64_t N, QP q) {
  using Tb = Tr<at::BFloat16>;
  const int64_t row = blockIdx.y;
  const int64_t base = row * N;
  const int64_t j = (static_cast<int64_t>(blockIdx.x) * BS + threadIdx.x) * 8;
  if (j >= N) return;
  float acc[8];
  for (int t = 0; t < n_t; ++t) {
    const BF8 yv = *reinterpret_cast<const BF8*>((const __nv_bfloat16*)P.y[t] + base + j);
    BF8 nv{}, fv{};
    float s = 0.f;
    if (has_noise) {
      nv = *reinterpret_cast<const BF8*>((const __nv_bfloat16*)P.noise[t] + base + j);
      s = Tb::rnd(__fmul_rn(__bfloat162float(((const __nv_bfloat16*)P.xnorm[t])[row]), q.sr));
    }
    if (q.bits) fv = *reinterpret_cast<const BF8*>(fs_tiles + static_cast<int64_t>(t) * N + j);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = __bfloat162float(yv.v[k]);
      if (has_noise) {
        const float tt = Tb::rnd(__fmul_rn(__bfloat162float(nv.v[k]), s));
        v = Tb::rnd(__fadd_rn(v, tt));
      }
      if (q.bits) {
        float fs = __bfloat162float(fv.v[k]);
        fs = isnan(fs) ? fs : fmaxf(fs, q.fs_lo);
        const float step = Tb::rnd(__fmul_rn(fs, q.inv_L));
        v = quant<at::BFloat16>(v, step, q);
      }
      acc[k] = t ? Tb::rnd(__fadd_rn(acc[k], v)) : v;
    }
  }
  BF8 bv{}, ov;
  if (bias) bv = *reinterpret_cast<const BF8*>(bias + j);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = acc[k];
    if (bias) v = Tb::rnd(__fadd_rn(v, __bfloat162float(bv.v[k])));
    ov.v[k] = __float2bfloat16_rn(v);
  }
  *reinterpret_cast<BF8*>(out + base + j) = ov;
}

template <typename T>
float as_T(double v) { return static_cast<float>(static_cast<T>(static_cast<float>(v))); }

const void* opt_ptr(const c10::optional<torch::Tensor>& t) {
  return t.has_value() ? t->data_ptr() : nullptr;
}

}  // namespace

torch::Tensor row_stage(torch::Tensor y, c10::optional<torch::Tensor> noise,
                        c10::optional<torch::Tensor> xnorm, double sr, int64_t bits,
                        c10::optional<torch::Tensor> fs_col,
                        c10::optional<torch::Tensor> acc,
                        c10::optional<torch::Tensor> bias,
                        bool force_row, bool force_scalar) {
  TORCH_CHECK(y.is_cuda() && y.is_contiguous(), "row_stage: y must be contiguous CUDA");
  const auto dt = y.scalar_type();
  TORCH_CHECK(dt == at::kFloat || dt == at::kBFloat16, "row_stage: fp32/bf16 only");
  const int64_t N = y.size(-1);
  const int64_t R = N ? y.numel() / N : 0;
  auto chk = [&](const c10::optional<torch::Tensor>& t, int64_t n, const char* nm) {
    if (!t.has_value()) return;
    TORCH_CHECK(t->is_cuda() && t->is_contiguous() && t->scalar_type() == dt && t->numel() == n,
                "row_stage: bad ", nm);
  };
  chk(noise, R * N, "noise"); chk(xnorm, R, "xnorm"); chk(fs_col, N, "fs_col");
  chk(acc, R * N, "acc"); chk(bias, N, "bias");
  TORCH_CHECK(noise.has_value() == xnorm.has_value(), "row_stage: noise needs xnorm");
  TORCH_CHECK(bits == 0 || (bits >= 2 && bits < 16), "row_stage: bits");
  auto out = torch::empty_like(y);
  if (R == 0 || N == 0) return out;
  const at::cuda::CUDAGuard guard(y.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  QP q{};
  q.bits = static_cast<int>(bits);
  q.sr = static_cast<float>(sr);
  const double L = bits ? static_cast<double>(int64_t(1) << (bits - 1)) : 1.0;
  q.inv_L = 1.0f / static_cast<float>(L);
  constexpr int BS = 256;
  // Row layout only where a row reduction is needed (dynamic ADC reference:
  // the row's max|v|); otherwise the (row, column-chunk) layout.  force_row
  // keeps the old layout for gate G15b.  gridDim.y is capped at 65535.
  const bool elem = !force_row && !(q.bits && !fs_col.has_value()) && R <= 65535;
  if (dt == at::kFloat) {
    using T = float; using raw = Tr<T>::raw;
    q.fs_lo = as_T<T>(1e-12); q.c_lo = as_T<T>(-L); q.c_hi = as_T<T>(L - 1);
    if (elem) {
      constexpr int PER = 4;
      dim3 grid((unsigned)((N + BS * PER - 1) / (BS * PER)), (unsigned)R);
      elem_stage_kernel<T, BS, PER><<<grid, BS, 0, stream>>>(
          (const raw*)y.data_ptr(), (const raw*)opt_ptr(noise), (const raw*)opt_ptr(xnorm),
          (const raw*)opt_ptr(fs_col), (const raw*)opt_ptr(acc), (const raw*)opt_ptr(bias),
          (raw*)out.data_ptr(), N, q);
    } else {
      row_stage_kernel<T, BS><<<R, BS, 0, stream>>>(
          (const raw*)y.data_ptr(), (const raw*)opt_ptr(noise), (const raw*)opt_ptr(xnorm),
          (const raw*)opt_ptr(fs_col), (const raw*)opt_ptr(acc), (const raw*)opt_ptr(bias),
          (raw*)out.data_ptr(), N, q);
    }
  } else {
    using T = at::BFloat16; using raw = Tr<T>::raw;
    q.fs_lo = as_T<T>(1e-12); q.c_lo = as_T<T>(-L); q.c_hi = as_T<T>(L - 1);
    auto a16 = [](const void* p) { return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    const bool vec = elem && !force_scalar && N % 8 == 0 && a16(y.data_ptr()) && a16(opt_ptr(noise)) &&
                     a16(opt_ptr(fs_col)) && a16(opt_ptr(acc)) && a16(opt_ptr(bias)) && a16(out.data_ptr());
    if (vec) {
      dim3 grid((unsigned)((N / 8 + BS - 1) / BS), (unsigned)R);
      elem_stage_vec8_kernel<BS><<<grid, BS, 0, stream>>>(
          (const raw*)y.data_ptr(), (const raw*)opt_ptr(noise), (const raw*)opt_ptr(xnorm),
          (const raw*)opt_ptr(fs_col), (const raw*)opt_ptr(acc), (const raw*)opt_ptr(bias),
          (raw*)out.data_ptr(), N, q);
    } else if (elem) {
      constexpr int PER = 4;
      dim3 grid((unsigned)((N + BS * PER - 1) / (BS * PER)), (unsigned)R);
      elem_stage_kernel<T, BS, PER><<<grid, BS, 0, stream>>>(
          (const raw*)y.data_ptr(), (const raw*)opt_ptr(noise), (const raw*)opt_ptr(xnorm),
          (const raw*)opt_ptr(fs_col), (const raw*)opt_ptr(acc), (const raw*)opt_ptr(bias),
          (raw*)out.data_ptr(), N, q);
    } else {
      row_stage_kernel<T, BS><<<R, BS, 0, stream>>>(
          (const raw*)y.data_ptr(), (const raw*)opt_ptr(noise), (const raw*)opt_ptr(xnorm),
          (const raw*)opt_ptr(fs_col), (const raw*)opt_ptr(acc), (const raw*)opt_ptr(bias),
          (raw*)out.data_ptr(), N, q);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// All K-tiles of one realistic-periphery layer (see tiles_stage_kernel):
// the result of calling row_stage once per tile with acc = previous output
// and the bias on the last tile, for a frozen reference (fs_tiles[t] is tile
// t's per-column reference) or no ADC (bits == 0).
torch::Tensor tiles_stage(std::vector<torch::Tensor> ys,
                          c10::optional<std::vector<torch::Tensor>> noises,
                          c10::optional<std::vector<torch::Tensor>> xnorms,
                          double sr, int64_t bits,
                          c10::optional<torch::Tensor> fs_tiles,
                          c10::optional<torch::Tensor> bias, bool force_scalar) {
  const int64_t n_t = static_cast<int64_t>(ys.size());
  TORCH_CHECK(n_t >= 1 && n_t <= kMaxTiles, "tiles_stage: 1..", kMaxTiles, " tiles");
  const auto& y0 = ys[0];
  TORCH_CHECK(y0.is_cuda() && y0.is_contiguous(), "tiles_stage: y must be contiguous CUDA");
  const auto dt = y0.scalar_type();
  TORCH_CHECK(dt == at::kFloat || dt == at::kBFloat16, "tiles_stage: fp32/bf16 only");
  const int64_t N = y0.size(-1);
  const int64_t R = N ? y0.numel() / N : 0;
  const bool has_noise = noises.has_value();
  TORCH_CHECK(has_noise == xnorms.has_value(), "tiles_stage: noise needs xnorm");
  TORCH_CHECK(bits == 0 || (bits >= 2 && bits < 16), "tiles_stage: bits");
  TORCH_CHECK(bits == 0 || fs_tiles.has_value(), "tiles_stage: an ADC needs a frozen reference");
  auto ok = [&](const torch::Tensor& t, int64_t n) {
    return t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.numel() == n &&
           t.device() == y0.device();
  };
  TilePtrs P{};
  for (int64_t t = 0; t < n_t; ++t) {
    TORCH_CHECK(ok(ys[t], R * N), "tiles_stage: bad y");
    P.y[t] = ys[t].data_ptr();
    if (has_noise) {
      TORCH_CHECK((int64_t)noises->size() == n_t && (int64_t)xnorms->size() == n_t,
                  "tiles_stage: one noise and xnorm per tile");
      TORCH_CHECK(ok((*noises)[t], R * N) && ok((*xnorms)[t], R), "tiles_stage: bad noise/xnorm");
      P.noise[t] = (*noises)[t].data_ptr();
      P.xnorm[t] = (*xnorms)[t].data_ptr();
    }
  }
  if (bits) TORCH_CHECK(ok(*fs_tiles, n_t * N), "tiles_stage: bad fs_tiles");
  if (bias.has_value()) TORCH_CHECK(ok(*bias, N), "tiles_stage: bad bias");
  auto out = torch::empty_like(y0);
  if (R == 0 || N == 0) return out;
  TORCH_CHECK(R <= 65535, "tiles_stage: too many rows");
  const at::cuda::CUDAGuard guard(y0.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  QP q{};
  q.bits = static_cast<int>(bits);
  q.sr = static_cast<float>(sr);
  const double L = bits ? static_cast<double>(int64_t(1) << (bits - 1)) : 1.0;
  q.inv_L = 1.0f / static_cast<float>(L);
  constexpr int BS = 256;
  const void* fsp = bits ? fs_tiles->data_ptr() : nullptr;
  const void* bp = bias.has_value() ? bias->data_ptr() : nullptr;
  if (dt == at::kFloat) {
    using T = float; using raw = Tr<T>::raw;
    q.fs_lo = as_T<T>(1e-12); q.c_lo = as_T<T>(-L); q.c_hi = as_T<T>(L - 1);
    constexpr int PER = 4;
    dim3 grid((unsigned)((N + BS * PER - 1) / (BS * PER)), (unsigned)R);
    tiles_stage_kernel<T, BS, PER><<<grid, BS, 0, stream>>>(
        P, (int)n_t, has_noise, (const raw*)fsp, (const raw*)bp, (raw*)out.data_ptr(), N, q);
  } else {
    using T = at::BFloat16; using raw = Tr<T>::raw;
    q.fs_lo = as_T<T>(1e-12); q.c_lo = as_T<T>(-L); q.c_hi = as_T<T>(L - 1);
    auto a16 = [](const void* p) { return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    bool vec = !force_scalar && N % 8 == 0 && a16(fsp) && a16(bp) && a16(out.data_ptr()) &&
               (bits == 0 || ((N * 2) & 15) == 0);
    for (int64_t t = 0; t < n_t && vec; ++t)
      vec = a16(P.y[t]) && (!has_noise || a16(P.noise[t]));
    if (vec) {
      dim3 grid((unsigned)((N / 8 + BS - 1) / BS), (unsigned)R);
      tiles_stage_vec8_kernel<BS><<<grid, BS, 0, stream>>>(
          P, (int)n_t, has_noise, (const raw*)fsp, (const raw*)bp, (raw*)out.data_ptr(), N, q);
    } else {
      constexpr int PER = 4;
      dim3 grid((unsigned)((N + BS * PER - 1) / (BS * PER)), (unsigned)R);
      tiles_stage_kernel<T, BS, PER><<<grid, BS, 0, stream>>>(
          P, (int)n_t, has_noise, (const raw*)fsp, (const raw*)bp, (raw*)out.data_ptr(), N, q);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("row_stage", &row_stage, "fused converter stage (see convert.cu)");
  m.def("tiles_stage", &tiles_stage, "all K-tiles of a realistic layer (see convert.cu)");
}
