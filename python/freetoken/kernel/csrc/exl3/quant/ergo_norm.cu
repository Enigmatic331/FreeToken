// Newly implemented Ergo per-expert RMSNorm + weighted reduction CUDA kernels for FreeToken.
// Copyright (c) FreeToken contributors.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "ergo_norm.cuh"
#include "../util.h"
#include "../util.cuh"

namespace {

constexpr int ERGO_NORM_THREADS = 256;
constexpr int ERGO_NORM_WARPS = ERGO_NORM_THREADS / 32;
constexpr int ERGO_MAX_TOPK = 32;

template <typename IdxT>
__device__ __forceinline__ int64_t load_idx(const IdxT* p, int i)
{
    return static_cast<int64_t>(p[i]);
}

template <typename WtT>
__device__ __forceinline__ float load_wt(const WtT* p, int i);

template <>
__device__ __forceinline__ float load_wt<float>(const float* p, int i)
{
    return p[i];
}

template <>
__device__ __forceinline__ float load_wt<half>(const half* p, int i)
{
    return __half2float(p[i]);
}

template <>
__device__ __forceinline__ float load_wt<__nv_bfloat16>(const __nv_bfloat16* p, int i)
{
    return __bfloat162float(p[i]);
}

template <typename IdxT, typename WtT>
__global__ __launch_bounds__(ERGO_NORM_THREADS)
void ergo_expert_norm_reduce_kernel
(
    const float4* __restrict__ slot4,
    const IdxT* __restrict__ expert_idx,
    const WtT* __restrict__ weights,
    const float4* __restrict__ norm4,
    const float4* __restrict__ shared4,
    float4* __restrict__ out4,
    const int topk,
    const int H,
    const int H4,
    const int n_norms,
    const float eps
)
{
    __shared__ float s_wt[ERGO_MAX_TOPK];
    __shared__ int64_t s_row[ERGO_MAX_TOPK];
    __shared__ int s_act_k[ERGO_MAX_TOPK];
    __shared__ float s_act_wt[ERGO_MAX_TOPK];
    __shared__ int64_t s_act_row[ERGO_MAX_TOPK];
    __shared__ int s_n_act;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int base_s = tok * topk;
    for (int k = warp; k < topk; k += ERGO_NORM_WARPS)
    {
        const int64_t r = load_idx(expert_idx, base_s + k);
        const float wt = load_wt(weights, base_s + k);
        const bool active = (r >= 0 && r < n_norms && wt != 0.0f);
        if (active)
        {
            const float4* x4 = slot4 + (size_t) (base_s + k) * H4;
            float ss = 0.0f;
            for (int v = lane; v < H4; v += 32)
            {
                const float4 d = x4[v];
                ss += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0)
            {
                s_wt[k] = wt * rsqrtf(ss / (float) H + eps);
                s_row[k] = r;
            }
        }
        else if (lane == 0)
        {
            s_wt[k] = 0.0f;
            s_row[k] = -1;
        }
    }
    __syncthreads();

    if (tid == 0)
    {
        int n = 0;
        for (int k = 0; k < topk; ++k)
        {
            if (s_row[k] >= 0)
            {
                s_act_k[n] = base_s + k;
                s_act_wt[n] = s_wt[k];
                s_act_row[n] = s_row[k];
                ++n;
            }
        }
        s_n_act = n;
    }
    __syncthreads();

    const int n_act = s_n_act;
    const float4* sh_row = shared4 ? (shared4 + (size_t) tok * H4) : nullptr;
    float4* dst = out4 + (size_t) tok * H4;

    if (n_act == 0)
    {
        const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
            dst[v] = sh_row ? sh_row[v] : zero4;
        return;
    }

    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        float4 acc = sh_row ? sh_row[v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int a = 0; a < n_act; ++a)
        {
            const float4 x = slot4[(size_t) s_act_k[a] * H4 + v];
            const float4 n = norm4[(size_t) s_act_row[a] * H4 + v];
            const float w = s_act_wt[a];
            acc.x += w * x.x * n.x;
            acc.y += w * x.y * n.y;
            acc.z += w * x.z * n.z;
            acc.w += w * x.w * n.w;
        }
        dst[v] = acc;
    }
}

template <typename IdxT>
__global__ __launch_bounds__(ERGO_NORM_THREADS)
void ergo_rms_norm_slots_kernel
(
    float4* __restrict__ slot4,
    const IdxT* __restrict__ slot_expert,
    const float4* __restrict__ norm4,
    const int H,
    const int H4,
    const int n_norms,
    const float eps
)
{
    __shared__ float s_warp_ss[ERGO_NORM_WARPS];
    __shared__ float s_inv_rms;

    const int s = blockIdx.x;
    const int64_t r = load_idx(slot_expert, s);
    if (r < 0 || r >= n_norms) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float4* row4 = slot4 + (size_t) s * H4;

    float ss = 0.0f;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 d = row4[v];
        ss += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) s_warp_ss[warp] = ss;
    __syncthreads();

    if (tid == 0)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < ERGO_NORM_WARPS; ++w) tot += s_warp_ss[w];
        s_inv_rms = rsqrtf(tot / (float) H + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const float4* nr4 = norm4 + (size_t) r * H4;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 x = row4[v];
        const float4 n = nr4[v];
        row4[v] = make_float4(
            x.x * inv_rms * n.x,
            x.y * inv_rms * n.y,
            x.z * inv_rms * n.z,
            x.w * inv_rms * n.w
        );
    }
}

}  // namespace

void ergo_expert_norm_reduce
(
    const at::Tensor& slot_out,
    const at::Tensor& expert_idx,
    const at::Tensor& weights,
    const at::Tensor& norm_scales,
    const c10::optional<at::Tensor>& shared_out,
    at::Tensor& out,
    double eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(slot_out, kFloat);
    TORCH_CHECK_DTYPE(norm_scales, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(out.is_contiguous() && out.dim() == 2, "ergo_expert_norm_reduce: out must be contiguous [bsz, H]");
    TORCH_CHECK(slot_out.is_contiguous() && slot_out.dim() >= 2 && slot_out.size(-1) == out.size(1),
                "ergo_expert_norm_reduce: slot_out shape mismatch");
    TORCH_CHECK(norm_scales.is_contiguous() && norm_scales.dim() == 2 && norm_scales.size(1) == out.size(1),
                "ergo_expert_norm_reduce: norm_scales must be [n_norms, H]");
    TORCH_CHECK(expert_idx.is_contiguous() && weights.is_contiguous() && expert_idx.dim() == 2 && weights.dim() == 2,
                "ergo_expert_norm_reduce: expert_idx and weights must be contiguous 2-D");
    TORCH_CHECK(expert_idx.sizes() == weights.sizes() && expert_idx.size(0) == out.size(0),
                "ergo_expert_norm_reduce: expert_idx / weights shape mismatch");

    const int bsz = (int) out.size(0);
    const int H = (int) out.size(1);
    const int topk = (int) expert_idx.size(1);
    if (!bsz || !H) return;
    TORCH_CHECK(H % 4 == 0, "ergo_expert_norm_reduce: H must be divisible by 4");
    TORCH_CHECK(topk >= 1 && topk <= ERGO_MAX_TOPK, "ergo_expert_norm_reduce: topk out of range");
    TORCH_CHECK(slot_out.numel() >= (int64_t) bsz * topk * H, "ergo_expert_norm_reduce: slot_out too small");

    const float4* shared4 = nullptr;
    if (shared_out.has_value())
    {
        const at::Tensor& sh = shared_out.value();
        TORCH_CHECK_DTYPE(sh, kFloat);
        TORCH_CHECK(sh.is_contiguous() && sh.sizes() == out.sizes(), "ergo_expert_norm_reduce: shared_out shape mismatch");
        shared4 = (const float4*) sh.data_ptr();
    }

    const int H4 = H / 4;
    const int n_norms = (int) norm_scales.size(0);
    const float feps = (float) eps;

    auto launch = [&](auto idx_tag, auto wt_tag)
    {
        using IdxT = decltype(idx_tag);
        using WtT = decltype(wt_tag);
        ergo_expert_norm_reduce_kernel<IdxT, WtT><<<bsz, ERGO_NORM_THREADS, 0, stream>>>(
            (const float4*) slot_out.data_ptr(),
            (const IdxT*) expert_idx.data_ptr(),
            (const WtT*) weights.data_ptr(),
            (const float4*) norm_scales.data_ptr(),
            shared4,
            (float4*) out.data_ptr(),
            topk, H, H4, n_norms, feps
        );
    };

    const auto itype = expert_idx.scalar_type();
    const auto wtype = weights.scalar_type();
    TORCH_CHECK(itype == at::kLong || itype == at::kInt, "ergo_expert_norm_reduce: expert_idx must be int64 or int32");
    if (itype == at::kLong)
    {
        if (wtype == at::kFloat) launch(int64_t{}, float{});
        else if (wtype == at::kHalf) launch(int64_t{}, half{});
        else if (wtype == at::kBFloat16) launch(int64_t{}, __nv_bfloat16{});
        else TORCH_CHECK(false, "ergo_expert_norm_reduce: weights must be f32, f16, or bf16");
    }
    else
    {
        if (wtype == at::kFloat) launch(int32_t{}, float{});
        else if (wtype == at::kHalf) launch(int32_t{}, half{});
        else if (wtype == at::kBFloat16) launch(int32_t{}, __nv_bfloat16{});
        else TORCH_CHECK(false, "ergo_expert_norm_reduce: weights must be f32, f16, or bf16");
    }
    cuda_check(cudaPeekAtLastError());
}

void ergo_rms_norm_slots_inplace
(
    at::Tensor slot_buf,
    const at::Tensor& slot_expert,
    const at::Tensor& norm_scales,
    double eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(slot_buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(slot_buf, kFloat);
    TORCH_CHECK_DTYPE(norm_scales, kFloat);
    TORCH_CHECK(slot_buf.is_contiguous() && slot_buf.dim() == 2, "ergo_rms_norm_slots_inplace: slot_buf must be [S, H]");
    TORCH_CHECK(slot_expert.is_contiguous() && slot_expert.dim() == 1 && slot_expert.size(0) == slot_buf.size(0),
                "ergo_rms_norm_slots_inplace: slot_expert must be [S]");
    TORCH_CHECK(norm_scales.is_contiguous() && norm_scales.dim() == 2 && norm_scales.size(1) == slot_buf.size(1),
                "ergo_rms_norm_slots_inplace: norm_scales must be [n_norms, H]");

    const int S = (int) slot_buf.size(0);
    const int H = (int) slot_buf.size(1);
    if (!S || !H) return;
    TORCH_CHECK(H % 4 == 0, "ergo_rms_norm_slots_inplace: H must be divisible by 4");

    const int H4 = H / 4;
    const int n_norms = (int) norm_scales.size(0);
    const float feps = (float) eps;

    if (slot_expert.scalar_type() == at::kLong)
    {
        ergo_rms_norm_slots_kernel<int64_t><<<S, ERGO_NORM_THREADS, 0, stream>>>(
            (float4*) slot_buf.data_ptr(),
            (const int64_t*) slot_expert.data_ptr(),
            (const float4*) norm_scales.data_ptr(),
            H, H4, n_norms, feps
        );
    }
    else if (slot_expert.scalar_type() == at::kInt)
    {
        ergo_rms_norm_slots_kernel<int32_t><<<S, ERGO_NORM_THREADS, 0, stream>>>(
            (float4*) slot_buf.data_ptr(),
            (const int32_t*) slot_expert.data_ptr(),
            (const float4*) norm_scales.data_ptr(),
            H, H4, n_norms, feps
        );
    }
    else
    {
        TORCH_CHECK(false, "ergo_rms_norm_slots_inplace: slot_expert must be int64 or int32");
    }
    cuda_check(cudaPeekAtLastError());
}

// =============================================================================================
// Fused Ergo Layer / Attention / Router / Prefill Kernels
// =============================================================================================
namespace {

template <typename T>
struct alignas(8) Vec4Pack {
    T v[4];
};

template <typename T>
__device__ __forceinline__ float4 load4_to_f32(const T* p, int idx4);

template <>
__device__ __forceinline__ float4 load4_to_f32<float>(const float* p, int idx4)
{
    return reinterpret_cast<const float4*>(p)[idx4];
}

template <>
__device__ __forceinline__ float4 load4_to_f32<__nv_bfloat16>(const __nv_bfloat16* p, int idx4)
{
    Vec4Pack<__nv_bfloat16> pack = reinterpret_cast<const Vec4Pack<__nv_bfloat16>*>(p)[idx4];
    return make_float4(
        __bfloat162float(pack.v[0]),
        __bfloat162float(pack.v[1]),
        __bfloat162float(pack.v[2]),
        __bfloat162float(pack.v[3])
    );
}

template <>
__device__ __forceinline__ float4 load4_to_f32<half>(const half* p, int idx4)
{
    Vec4Pack<half> pack = reinterpret_cast<const Vec4Pack<half>*>(p)[idx4];
    return make_float4(
        __half2float(pack.v[0]),
        __half2float(pack.v[1]),
        __half2float(pack.v[2]),
        __half2float(pack.v[3])
    );
}

template <typename T>
__device__ __forceinline__ void store4_from_f32(T* p, int idx4, float4 v);

template <>
__device__ __forceinline__ void store4_from_f32<float>(float* p, int idx4, float4 v)
{
    reinterpret_cast<float4*>(p)[idx4] = v;
}

template <>
__device__ __forceinline__ void store4_from_f32<__nv_bfloat16>(__nv_bfloat16* p, int idx4, float4 v)
{
    Vec4Pack<__nv_bfloat16> pack;
    pack.v[0] = __float2bfloat16_rn(v.x);
    pack.v[1] = __float2bfloat16_rn(v.y);
    pack.v[2] = __float2bfloat16_rn(v.z);
    pack.v[3] = __float2bfloat16_rn(v.w);
    reinterpret_cast<Vec4Pack<__nv_bfloat16>*>(p)[idx4] = pack;
}

template <>
__device__ __forceinline__ void store4_from_f32<half>(half* p, int idx4, float4 v)
{
    Vec4Pack<half> pack;
    pack.v[0] = __float2half_rn(v.x);
    pack.v[1] = __float2half_rn(v.y);
    pack.v[2] = __float2half_rn(v.z);
    pack.v[3] = __float2half_rn(v.w);
    reinterpret_cast<Vec4Pack<half>*>(p)[idx4] = pack;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* sh_warp)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, off);
    if (lane == 0) sh_warp[warp] = val;
    __syncthreads();
    __shared__ float s_total;
    if (tid == 0)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < ERGO_NORM_WARPS; ++w) tot += sh_warp[w];
        s_total = tot;
    }
    __syncthreads();
    return s_total;
}

template <typename InT, typename OutT>
__global__ __launch_bounds__(ERGO_NORM_THREADS)
void ergo_rms_norm_cast_kernel
(
    const InT* __restrict__ x,
    const float4* __restrict__ w4,
    OutT* __restrict__ out,
    const int H,
    const int H4,
    const float eps
)
{
    __shared__ float sh_warp[ERGO_NORM_WARPS];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const InT* x_row = x + (size_t) row * H;
    OutT* o_row = out + (size_t) row * H;

    float ss = 0.0f;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 d = load4_to_f32(x_row, v);
        ss += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    const float inv = rsqrtf(block_reduce_sum(ss, sh_warp) / (float) H + eps);
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 d = load4_to_f32(x_row, v);
        const float4 w = w4[v];
        store4_from_f32(o_row, v, make_float4(d.x * inv * w.x, d.y * inv * w.y, d.z * inv * w.z, d.w * inv * w.w));
    }
}

template <typename BranchT, bool WITH_PRE_NORM>
__global__ __launch_bounds__(ERGO_NORM_THREADS)
void ergo_post_norm_gate_kernel
(
    const BranchT* __restrict__ branch_in,
    const float4* __restrict__ post_w4,
    const float4* __restrict__ bg4,
    const float4* __restrict__ rg4,
    const float4* __restrict__ res4,
    const float4* __restrict__ pre_w4,
    float4* __restrict__ out_res4,
    __nv_bfloat16* __restrict__ out_pre_bf16,
    const int H,
    const int H4,
    const float eps
)
{
    __shared__ float sh_warp[ERGO_NORM_WARPS];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const BranchT* b_row = branch_in + (size_t) row * H;
    const float4* r4 = res4 + (size_t) row * H4;
    float4* o4 = out_res4 + (size_t) row * H4;

    float ss1 = 0.0f;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 b = load4_to_f32(b_row, v);
        ss1 += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
    const float inv1 = rsqrtf(block_reduce_sum(ss1, sh_warp) / (float) H + eps);

    float ss2 = 0.0f;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 b = load4_to_f32(b_row, v);
        const float4 pw = post_w4[v];
        const float4 bg = bg4[v];
        const float4 rg = rg4[v];
        const float4 rv = r4[v];
        const float4 nr = make_float4(
            fmaf(rv.x, rg.x, (b.x * inv1 * pw.x) * bg.x),
            fmaf(rv.y, rg.y, (b.y * inv1 * pw.y) * bg.y),
            fmaf(rv.z, rg.z, (b.z * inv1 * pw.z) * bg.z),
            fmaf(rv.w, rg.w, (b.w * inv1 * pw.w) * bg.w)
        );
        o4[v] = nr;
        if constexpr (WITH_PRE_NORM)
            ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
    }

    if constexpr (WITH_PRE_NORM)
    {
        const float inv2 = rsqrtf(block_reduce_sum(ss2, sh_warp) / (float) H + eps);
        __nv_bfloat16* p_row = out_pre_bf16 + (size_t) row * H;
        for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
        {
            const float4 nr = o4[v];
            const float4 prw = pre_w4[v];
            store4_from_f32(p_row, v, make_float4(nr.x * inv2 * prw.x, nr.y * inv2 * prw.y, nr.z * inv2 * prw.z, nr.w * inv2 * prw.w));
        }
    }
}

__global__ __launch_bounds__(32)
void ergo_qk_rmsnorm_split_kernel
(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const int64_t qkv_stride,
    const int num_qo_heads,
    const int num_kv_heads,
    const int head_dim,
    const float eps,
    const float gscale,
    const bool has_gscale
)
{
    const int t = blockIdx.x;
    const int h_abs = blockIdx.y;
    const int lane = threadIdx.x;
    const int q_dim = num_qo_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int d4 = head_dim >> 2;

    const __nv_bfloat16* base_in = qkv + (size_t) t * qkv_stride;
    if (h_abs >= num_qo_heads + num_kv_heads)
    {
        const int vh = h_abs - (num_qo_heads + num_kv_heads);
        const __nv_bfloat16* src = base_in + q_dim + kv_dim + (size_t) vh * head_dim;
        __nv_bfloat16* dst = v_out + (size_t) t * kv_dim + (size_t) vh * head_dim;
        for (int i = lane; i < d4; i += 32)
            reinterpret_cast<Vec4Pack<__nv_bfloat16>*>(dst)[i] = reinterpret_cast<const Vec4Pack<__nv_bfloat16>*>(src)[i];
        return;
    }

    const bool is_q = (h_abs < num_qo_heads);
    const int h_loc = is_q ? h_abs : (h_abs - num_qo_heads);
    const __nv_bfloat16* src = base_in + (is_q ? (size_t) h_loc * head_dim : (size_t) q_dim + (size_t) h_loc * head_dim);
    __nv_bfloat16* dst = is_q ? (q_out + (size_t) t * q_dim + (size_t) h_loc * head_dim)
                              : (k_out + (size_t) t * kv_dim + (size_t) h_loc * head_dim);
    const float4* nw4 = reinterpret_cast<const float4*>(is_q ? q_nw : k_nw);

    float ss = 0.0f;
    // head_dim == 128 -> d4 == 32 (1 iteration per warp lane, kept purely in registers)
    float4 reg_v = make_float4(0, 0, 0, 0);
    if (d4 <= 32)
    {
        if (lane < d4)
        {
            reg_v = load4_to_f32(src, lane);
            ss = reg_v.x * reg_v.x + reg_v.y * reg_v.y + reg_v.z * reg_v.z + reg_v.w * reg_v.w;
        }
    }
    else
    {
        for (int i = lane; i < d4; i += 32)
        {
            const float4 d = load4_to_f32(src, i);
            ss += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / (float) head_dim + eps);

    auto finish_elem = [&](float val, float w) -> __nv_bfloat16 {
        __nv_bfloat16 b = __float2bfloat16_rn(val * inv * w);
        if (has_gscale)
            b = __float2bfloat16_rn(__bfloat162float(b) * gscale);
        return b;
    };

    if (d4 <= 32)
    {
        if (lane < d4)
        {
            const float4 nw = nw4[lane];
            Vec4Pack<__nv_bfloat16> pack;
            pack.v[0] = finish_elem(reg_v.x, nw.x);
            pack.v[1] = finish_elem(reg_v.y, nw.y);
            pack.v[2] = finish_elem(reg_v.z, nw.z);
            pack.v[3] = finish_elem(reg_v.w, nw.w);
            reinterpret_cast<Vec4Pack<__nv_bfloat16>*>(dst)[lane] = pack;
        }
    }
    else
    {
        for (int i = lane; i < d4; i += 32)
        {
            const float4 d = load4_to_f32(src, i);
            const float4 nw = nw4[i];
            Vec4Pack<__nv_bfloat16> pack;
            pack.v[0] = finish_elem(d.x, nw.x);
            pack.v[1] = finish_elem(d.y, nw.y);
            pack.v[2] = finish_elem(d.z, nw.z);
            pack.v[3] = finish_elem(d.w, nw.w);
            reinterpret_cast<Vec4Pack<__nv_bfloat16>*>(dst)[i] = pack;
        }
    }
}

constexpr int ERGO_ROUTER_MAX_E = 1024;
constexpr int ERGO_ROUTER_MAX_K = 32;

__global__ __launch_bounds__(256)
void ergo_router_topk_kernel
(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ out_weights,
    int64_t* __restrict__ out_ids,
    const int E,
    const int top_k,
    const float scaling_factor
)
{
    __shared__ float sh_s[ERGO_ROUTER_MAX_E];
    __shared__ float sh_c[ERGO_ROUTER_MAX_E];
    __shared__ float sh_wval[8];
    __shared__ int sh_widx[8];
    __shared__ int sh_sel[ERGO_ROUTER_MAX_K];
    __shared__ float sh_sel_s[ERGO_ROUTER_MAX_K];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* log_row = logits + (size_t) row * E;
    for (int e = tid; e < E; e += 256)
    {
        const float s = 1.0f / (1.0f + expf(-log_row[e]));
        sh_s[e] = s;
        sh_c[e] = s + bias[e];
    }
    __syncthreads();

    auto better = [](float va, int ia, float vb, int ib) -> bool {
        return (va > vb) || (va == vb && ia < ib);
    };

    for (int k = 0; k < top_k; ++k)
    {
        float best_v = -INFINITY;
        int best_i = 0x7fffffff;
        for (int e = tid; e < E; e += 256)
        {
            const float c = sh_c[e];
            if (better(c, e, best_v, best_i))
            {
                best_v = c;
                best_i = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (better(ov, oi, best_v, best_i))
            {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0)
        {
            sh_wval[warp] = best_v;
            sh_widx[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0)
        {
            float fv = sh_wval[0];
            int fi = sh_widx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w)
            {
                if (better(sh_wval[w], sh_widx[w], fv, fi))
                {
                    fv = sh_wval[w];
                    fi = sh_widx[w];
                }
            }
            sh_sel[k] = fi;
            sh_sel_s[k] = sh_s[fi];
            sh_c[fi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        float sum_s = 0.0f;
        for (int k = 0; k < top_k; ++k)
            sum_s += sh_sel_s[k];
        const float inv_sum = 1.0f / (sum_s + 1e-20f) * scaling_factor;
        float* w_dst = out_weights + (size_t) row * top_k;
        int64_t* id_dst = out_ids + (size_t) row * top_k;
        for (int k = 0; k < top_k; ++k)
        {
            id_dst[k] = static_cast<int64_t>(sh_sel[k]);
            const float w = sh_sel_s[k] * inv_sum;
            w_dst[k] = __bfloat162float(__float2bfloat16_rn(w));
        }
    }
}

template <typename InT>
__global__ __launch_bounds__(256)
void ergo_relu2_scale_to_fp16_kernel
(
    const InT* __restrict__ in,
    half* __restrict__ out,
    const int64_t n4,
    const float inv_scale
)
{
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride)
    {
        const float4 d = load4_to_f32(in, (int) i);
        auto r2s = [&](float v) -> float {
            const float r = fmaxf(0.0f, v);
            return (r * r) * inv_scale;
        };
        store4_from_f32(out, (int) i, make_float4(r2s(d.x), r2s(d.y), r2s(d.z), r2s(d.w)));
    }
}

template <typename YT, typename IdxT, typename WtT>
__global__ __launch_bounds__(ERGO_NORM_THREADS)
void ergo_norm_weighted_scatter_add_kernel
(
    const YT* __restrict__ y,
    const IdxT* __restrict__ tok_idx,
    const WtT* __restrict__ tok_w,
    const float4* __restrict__ norm4,
    float4* __restrict__ out4,
    const int H,
    const int H4,
    const int out_rows,
    const float eps,
    const float pre_scale
)
{
    __shared__ float sh_warp[ERGO_NORM_WARPS];
    const int r = blockIdx.x;
    const int64_t dst_row = load_idx(tok_idx, r);
    if (dst_row < 0 || dst_row >= out_rows) return;

    const int tid = threadIdx.x;
    const YT* y_row = y + (size_t) r * H;
    float ss = 0.0f;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 d = load4_to_f32(y_row, v);
        const float x0 = d.x * pre_scale;
        const float x1 = d.y * pre_scale;
        const float x2 = d.z * pre_scale;
        const float x3 = d.w * pre_scale;
        ss += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }
    const float wt = load_wt(tok_w, r);
    const float scale = rsqrtf(block_reduce_sum(ss, sh_warp) / (float) H + eps) * wt * pre_scale;
    float4* dst4 = out4 + (size_t) dst_row * H4;
    for (int v = tid; v < H4; v += ERGO_NORM_THREADS)
    {
        const float4 d = load4_to_f32(y_row, v);
        const float4 n = norm4[v];
        float4 o = dst4[v];
        o.x = fmaf(d.x * n.x, scale, o.x);
        o.y = fmaf(d.y * n.y, scale, o.y);
        o.z = fmaf(d.z * n.z, scale, o.z);
        o.w = fmaf(d.w * n.w, scale, o.w);
        dst4[v] = o;
    }
}

}  // namespace

void ergo_rms_norm_cast
(
    const at::Tensor& x,
    const at::Tensor& weight,
    at::Tensor& out,
    double eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(weight, kFloat);
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && weight.is_contiguous(), "ergo_rms_norm_cast: contiguous required");
    TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes(), "ergo_rms_norm_cast: x/out shape mismatch");
    const int M = (int) x.size(0);
    const int H = (int) x.size(1);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == H, "ergo_rms_norm_cast: weight size mismatch");
    if (!M || !H) return;
    TORCH_CHECK(H % 4 == 0, "ergo_rms_norm_cast: H must be divisible by 4");
    const int H4 = H / 4;
    const float feps = (float) eps;

    auto launch = [&](auto in_tag, auto out_tag) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        ergo_rms_norm_cast_kernel<InT, OutT><<<M, ERGO_NORM_THREADS, 0, stream>>>(
            (const InT*) x.data_ptr(),
            (const float4*) weight.data_ptr(),
            (OutT*) out.data_ptr(),
            H, H4, feps
        );
    };
    const auto itype = x.scalar_type();
    const auto otype = out.scalar_type();
    if (otype == at::kBFloat16)
    {
        if (itype == at::kFloat) launch(float{}, __nv_bfloat16{});
        else if (itype == at::kBFloat16) launch(__nv_bfloat16{}, __nv_bfloat16{});
        else if (itype == at::kHalf) launch(half{}, __nv_bfloat16{});
        else TORCH_CHECK(false, "ergo_rms_norm_cast: unsupported input dtype");
    }
    else if (otype == at::kFloat)
    {
        if (itype == at::kFloat) launch(float{}, float{});
        else if (itype == at::kBFloat16) launch(__nv_bfloat16{}, float{});
        else if (itype == at::kHalf) launch(half{}, float{});
        else TORCH_CHECK(false, "ergo_rms_norm_cast: unsupported input dtype");
    }
    else
    {
        TORCH_CHECK(false, "ergo_rms_norm_cast: out must be bf16 or fp32");
    }
    cuda_check(cudaPeekAtLastError());
}

void ergo_post_norm_gate
(
    const at::Tensor& branch_in,
    const at::Tensor& post_w,
    const at::Tensor& bg,
    const at::Tensor& rg,
    const at::Tensor& res_in,
    at::Tensor& out_res,
    double eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(branch_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(post_w, kFloat);
    TORCH_CHECK_DTYPE(bg, kFloat);
    TORCH_CHECK_DTYPE(rg, kFloat);
    TORCH_CHECK_DTYPE(res_in, kFloat);
    TORCH_CHECK_DTYPE(out_res, kFloat);
    TORCH_CHECK(branch_in.is_contiguous() && res_in.is_contiguous() && out_res.is_contiguous(), "ergo_post_norm_gate: contiguous required");
    TORCH_CHECK(branch_in.dim() == 2 && res_in.sizes() == branch_in.sizes() && out_res.sizes() == branch_in.sizes(),
                "ergo_post_norm_gate: shape mismatch");
    const int M = (int) branch_in.size(0);
    const int H = (int) branch_in.size(1);
    TORCH_CHECK(post_w.numel() == H && bg.numel() == H && rg.numel() == H, "ergo_post_norm_gate: vector length mismatch");
    if (!M || !H) return;
    TORCH_CHECK(H % 4 == 0, "ergo_post_norm_gate: H must be divisible by 4");
    const int H4 = H / 4;
    const float feps = (float) eps;

    if (branch_in.scalar_type() == at::kFloat)
    {
        ergo_post_norm_gate_kernel<float, false><<<M, ERGO_NORM_THREADS, 0, stream>>>(
            (const float*) branch_in.data_ptr(),
            (const float4*) post_w.data_ptr(),
            (const float4*) bg.data_ptr(),
            (const float4*) rg.data_ptr(),
            (const float4*) res_in.data_ptr(),
            nullptr,
            (float4*) out_res.data_ptr(),
            nullptr,
            H, H4, feps
        );
    }
    else if (branch_in.scalar_type() == at::kBFloat16)
    {
        ergo_post_norm_gate_kernel<__nv_bfloat16, false><<<M, ERGO_NORM_THREADS, 0, stream>>>(
            (const __nv_bfloat16*) branch_in.data_ptr(),
            (const float4*) post_w.data_ptr(),
            (const float4*) bg.data_ptr(),
            (const float4*) rg.data_ptr(),
            (const float4*) res_in.data_ptr(),
            nullptr,
            (float4*) out_res.data_ptr(),
            nullptr,
            H, H4, feps
        );
    }
    else
    {
        TORCH_CHECK(false, "ergo_post_norm_gate: branch_in must be fp32 or bf16");
    }
    cuda_check(cudaPeekAtLastError());
}

void ergo_post_norm_gate_pre_norm
(
    const at::Tensor& branch_in,
    const at::Tensor& post_w,
    const at::Tensor& bg,
    const at::Tensor& rg,
    const at::Tensor& res_in,
    const at::Tensor& pre_w,
    at::Tensor& out_res,
    at::Tensor& out_pre_bf16,
    double eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(branch_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(post_w, kFloat);
    TORCH_CHECK_DTYPE(bg, kFloat);
    TORCH_CHECK_DTYPE(rg, kFloat);
    TORCH_CHECK_DTYPE(res_in, kFloat);
    TORCH_CHECK_DTYPE(pre_w, kFloat);
    TORCH_CHECK_DTYPE(out_res, kFloat);
    TORCH_CHECK_DTYPE(out_pre_bf16, kBFloat16);
    TORCH_CHECK(branch_in.is_contiguous() && res_in.is_contiguous() && out_res.is_contiguous() && out_pre_bf16.is_contiguous(),
                "ergo_post_norm_gate_pre_norm: contiguous required");
    TORCH_CHECK(branch_in.dim() == 2 && res_in.sizes() == branch_in.sizes() &&
                out_res.sizes() == branch_in.sizes() && out_pre_bf16.sizes() == branch_in.sizes(),
                "ergo_post_norm_gate_pre_norm: shape mismatch");
    const int M = (int) branch_in.size(0);
    const int H = (int) branch_in.size(1);
    TORCH_CHECK(post_w.numel() == H && bg.numel() == H && rg.numel() == H && pre_w.numel() == H,
                "ergo_post_norm_gate_pre_norm: vector length mismatch");
    if (!M || !H) return;
    TORCH_CHECK(H % 4 == 0, "ergo_post_norm_gate_pre_norm: H must be divisible by 4");
    const int H4 = H / 4;
    const float feps = (float) eps;

    if (branch_in.scalar_type() == at::kFloat)
    {
        ergo_post_norm_gate_kernel<float, true><<<M, ERGO_NORM_THREADS, 0, stream>>>(
            (const float*) branch_in.data_ptr(),
            (const float4*) post_w.data_ptr(),
            (const float4*) bg.data_ptr(),
            (const float4*) rg.data_ptr(),
            (const float4*) res_in.data_ptr(),
            (const float4*) pre_w.data_ptr(),
            (float4*) out_res.data_ptr(),
            (__nv_bfloat16*) out_pre_bf16.data_ptr(),
            H, H4, feps
        );
    }
    else if (branch_in.scalar_type() == at::kBFloat16)
    {
        ergo_post_norm_gate_kernel<__nv_bfloat16, true><<<M, ERGO_NORM_THREADS, 0, stream>>>(
            (const __nv_bfloat16*) branch_in.data_ptr(),
            (const float4*) post_w.data_ptr(),
            (const float4*) bg.data_ptr(),
            (const float4*) rg.data_ptr(),
            (const float4*) res_in.data_ptr(),
            (const float4*) pre_w.data_ptr(),
            (float4*) out_res.data_ptr(),
            (__nv_bfloat16*) out_pre_bf16.data_ptr(),
            H, H4, feps
        );
    }
    else
    {
        TORCH_CHECK(false, "ergo_post_norm_gate_pre_norm: branch_in must be fp32 or bf16");
    }
    cuda_check(cudaPeekAtLastError());
}

void ergo_qk_rmsnorm_split
(
    const at::Tensor& qkv,
    const at::Tensor& q_norm_w,
    const at::Tensor& k_norm_w,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    int64_t num_qo_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    double eps,
    double global_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(qkv, kBFloat16);
    TORCH_CHECK_DTYPE(q_norm_w, kFloat);
    TORCH_CHECK_DTYPE(k_norm_w, kFloat);
    TORCH_CHECK_DTYPE(q_out, kBFloat16);
    TORCH_CHECK_DTYPE(k_out, kBFloat16);
    TORCH_CHECK_DTYPE(v_out, kBFloat16);
    TORCH_CHECK(qkv.dim() == 2 && qkv.stride(1) == 1, "ergo_qk_rmsnorm_split: qkv must be 2D stride-1");
    TORCH_CHECK(q_out.is_contiguous() && k_out.is_contiguous() && v_out.is_contiguous(), "ergo_qk_rmsnorm_split: outputs must be contiguous");
    TORCH_CHECK(head_dim > 0 && (head_dim % 4 == 0), "ergo_qk_rmsnorm_split: head_dim must be divisible by 4");
    const int64_t T = qkv.size(0);
    if (!T) return;
    const int64_t total_heads = num_qo_heads + 2 * num_kv_heads;
    const float gscale = (float) global_scale;
    const bool has_gscale = (gscale != 1.0f);
    dim3 grid((unsigned int) T, (unsigned int) total_heads);
    ergo_qk_rmsnorm_split_kernel<<<grid, 32, 0, stream>>>(
        (const __nv_bfloat16*) qkv.data_ptr(),
        (const float*) q_norm_w.data_ptr(),
        (const float*) k_norm_w.data_ptr(),
        (__nv_bfloat16*) q_out.data_ptr(),
        (__nv_bfloat16*) k_out.data_ptr(),
        (__nv_bfloat16*) v_out.data_ptr(),
        qkv.stride(0),
        (int) num_qo_heads,
        (int) num_kv_heads,
        (int) head_dim,
        (float) eps,
        gscale,
        has_gscale
    );
    cuda_check(cudaPeekAtLastError());
}

void ergo_router_topk
(
    const at::Tensor& logits,
    const at::Tensor& bias,
    int64_t top_k,
    double scaling_factor,
    at::Tensor& out_weights,
    at::Tensor& out_ids
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_DTYPE(bias, kFloat);
    TORCH_CHECK_DTYPE(out_weights, kFloat);
    TORCH_CHECK_DTYPE(out_ids, kLong);
    TORCH_CHECK(logits.is_contiguous() && bias.is_contiguous() && out_weights.is_contiguous() && out_ids.is_contiguous(),
                "ergo_router_topk: contiguous required");
    const int M = (int) logits.size(0);
    const int E = (int) logits.size(1);
    TORCH_CHECK(E > 0 && E <= ERGO_ROUTER_MAX_E, "ergo_router_topk: num_experts out of range");
    TORCH_CHECK(top_k >= 1 && top_k <= ERGO_ROUTER_MAX_K && top_k <= E, "ergo_router_topk: top_k out of range");
    if (!M) return;
    ergo_router_topk_kernel<<<M, 256, 0, stream>>>(
        (const float*) logits.data_ptr(),
        (const float*) bias.data_ptr(),
        (float*) out_weights.data_ptr(),
        (int64_t*) out_ids.data_ptr(),
        E,
        (int) top_k,
        (float) scaling_factor
    );
    cuda_check(cudaPeekAtLastError());
}

void ergo_relu2_scale_to_fp16
(
    const at::Tensor& in,
    at::Tensor& out,
    double inv_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(in.is_contiguous() && out.is_contiguous() && in.numel() == out.numel(),
                "ergo_relu2_scale_to_fp16: contiguous same-numel mismatch");
    const int64_t n = in.numel();
    if (!n) return;
    TORCH_CHECK(n % 4 == 0, "ergo_relu2_scale_to_fp16: numel must be divisible by 4");
    const int64_t n4 = n / 4;
    const int grid = (int) std::min<int64_t>(65535, (n4 + 255) / 256);
    const float finv = (float) inv_scale;
    if (in.scalar_type() == at::kFloat)
        ergo_relu2_scale_to_fp16_kernel<float><<<grid, 256, 0, stream>>>((const float*) in.data_ptr(), (half*) out.data_ptr(), n4, finv);
    else if (in.scalar_type() == at::kHalf)
        ergo_relu2_scale_to_fp16_kernel<half><<<grid, 256, 0, stream>>>((const half*) in.data_ptr(), (half*) out.data_ptr(), n4, finv);
    else if (in.scalar_type() == at::kBFloat16)
        ergo_relu2_scale_to_fp16_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>((const __nv_bfloat16*) in.data_ptr(), (half*) out.data_ptr(), n4, finv);
    else
        TORCH_CHECK(false, "ergo_relu2_scale_to_fp16: unsupported input dtype");
    cuda_check(cudaPeekAtLastError());
}

void ergo_norm_weighted_scatter_add
(
    const at::Tensor& y,
    const at::Tensor& tok_idx,
    const at::Tensor& tok_w,
    const at::Tensor& norm_scale,
    at::Tensor& out,
    double eps,
    double pre_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(norm_scale, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(y.is_contiguous() && tok_idx.is_contiguous() && tok_w.is_contiguous() &&
                norm_scale.is_contiguous() && out.is_contiguous(),
                "ergo_norm_weighted_scatter_add: contiguous required");
    TORCH_CHECK(y.dim() == 2 && out.dim() == 2 && y.size(1) == out.size(1) && norm_scale.numel() == out.size(1),
                "ergo_norm_weighted_scatter_add: shape mismatch");
    const int m_e = (int) y.size(0);
    const int H = (int) y.size(1);
    const int out_rows = (int) out.size(0);
    TORCH_CHECK(tok_idx.numel() == m_e && tok_w.numel() == m_e, "ergo_norm_weighted_scatter_add: index/weight length mismatch");
    if (!m_e || !H) return;
    TORCH_CHECK(H % 4 == 0, "ergo_norm_weighted_scatter_add: H must be divisible by 4");
    const int H4 = H / 4;
    const float feps = (float) eps;
    const float fps = (float) pre_scale;

    auto launch = [&](auto y_tag, auto i_tag, auto w_tag) {
        using YT = decltype(y_tag);
        using IdxT = decltype(i_tag);
        using WtT = decltype(w_tag);
        ergo_norm_weighted_scatter_add_kernel<YT, IdxT, WtT><<<m_e, ERGO_NORM_THREADS, 0, stream>>>(
            (const YT*) y.data_ptr(),
            (const IdxT*) tok_idx.data_ptr(),
            (const WtT*) tok_w.data_ptr(),
            (const float4*) norm_scale.data_ptr(),
            (float4*) out.data_ptr(),
            H, H4, out_rows, feps, fps
        );
    };

    const auto yt = y.scalar_type();
    const auto it = tok_idx.scalar_type();
    const auto wt = tok_w.scalar_type();
    if (yt == at::kFloat && it == at::kLong && wt == at::kFloat)
        launch(float{}, int64_t{}, float{});
    else if (yt == at::kHalf && it == at::kLong && wt == at::kFloat)
        launch(half{}, int64_t{}, float{});
    else if (yt == at::kFloat && it == at::kInt && wt == at::kFloat)
        launch(float{}, int32_t{}, float{});
    else if (yt == at::kHalf && it == at::kInt && wt == at::kFloat)
        launch(half{}, int32_t{}, float{});
    else
        TORCH_CHECK(false, "ergo_norm_weighted_scatter_add: unsupported dtypes (expected y=f32/f16, idx=i64/i32, w=f32)");
    cuda_check(cudaPeekAtLastError());
}
