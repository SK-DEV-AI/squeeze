// gdn.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- Qwen3.5 GDN kernels (appended v1; eager, no graph capture yet) ----
// Equations mirror CPU arch/qwen35.rs (spec §1): depthwise causal conv4 +
// SiLU over flat [q|k|v], beta=sigmoid, alpha=exp(a*softplus(alpha_raw+dt)),
// L2-norm q/k (q scaled 1/sqrt(dk)), delta-rule scan in M=Sᵀ [dv][dk] layout
// (decay -> mem -> delta write -> read-after-write), gated RMSNorm.
// Scan mapping v1: one block per value head, one thread per dv row owning
// the full dk row (serial dk loop). Correct and simple; llama.cpp's
// warp-sharded column kernel is the perf follow-up if profiling demands.
__device__ __forceinline__ float q35_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float q35_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Depthwise causal conv1d step over all tokens: thread per channel, serial
// over T (history carried in registers, written back at the end).
// mixed: [T][mixed_stride] rows (fused qkvz or split u both work).
// hist: [K-1][C] oldest..newest, in/out. w rows: channel c -> taps [0..K).
extern "C" __global__ void q35_conv_kernel(const float* __restrict__ mixed, int mixed_stride,
                                           float* __restrict__ hist,
                                           const uint8_t* __restrict__ w, int w_ty, int w_row_bytes,
                                           float* __restrict__ out, int T, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float taps[8];
    float hs[7];
    for (int j = 0; j < K; ++j) taps[j] = dequant_elem(w + (size_t)c * w_row_bytes, w_ty, j);
    for (int j = 0; j < K - 1; ++j) hs[j] = hist[(size_t)j * C + c];
    for (int t = 0; t < T; ++t) {
        float u = mixed[(size_t)t * mixed_stride + c];
        float acc = taps[K - 1] * u;
        for (int j = 0; j < K - 1; ++j) acc += taps[j] * hs[j];
        out[(size_t)t * C + c] = q35_silu(acc);
        for (int j = 0; j < K - 2; ++j) hs[j] = hs[j + 1];
        hs[K - 2] = u;
    }
    for (int j = 0; j < K - 1; ++j) hist[(size_t)j * C + c] = hs[j];
}

// beta = sigmoid(beta_raw); alpha_exp = exp(a * softplus(alpha_raw + dt)).
// Fused form: beta_src=ba, alpha_src=ba+Hv, strides 2Hv. Split: separate
// [T][Hv] buffers with stride Hv.
extern "C" __global__ void q35_beta_alpha_kernel(const float* __restrict__ beta_src, int beta_stride,
                                                 const float* __restrict__ alpha_src, int alpha_stride,
                                                 int Hv,
                                                 const uint8_t* __restrict__ a_ptr, int a_ty,
                                                 const uint8_t* __restrict__ dt_ptr, int dt_ty,
                                                 float* __restrict__ beta, float* __restrict__ alpha_exp,
                                                 int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = i / Hv, hv = i % Hv;
    float b_raw = beta_src[(size_t)t * beta_stride + hv];
    float a_raw = alpha_src[(size_t)t * alpha_stride + hv];
    float a = dequant_elem(a_ptr, a_ty, hv);
    float dt = dequant_elem(dt_ptr, dt_ty, hv);
    beta[i] = 1.0f / (1.0f + expf(-b_raw));
    alpha_exp[i] = expf(a * q35_softplus(a_raw + dt));
}

// Warp-per-row L2 norm over q or k rows of post [T][C], in place:
// part rows are key_off=0 (q, scaled by `scale`) or key_off=key_dim (k, 1).
extern "C" __global__ void q35_l2norm_kernel(float* __restrict__ post, int T, int Hk, int dk,
                                             int key_off, int C, float scale, float eps) {
    int warp = (blockIdx.x * (blockDim.x / 32)) + (threadIdx.x / 32);
    int lane = threadIdx.x % 32;
    int rows = T * Hk;
    if (warp >= rows) return;
    int t = warp / Hk, h = warp % Hk;
    float* base = post + (size_t)t * C + key_off + h * dk;
    float ss = 0.0f;
    for (int j = lane; j < dk; j += 32) ss += base[j] * base[j];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    ss = __shfl_sync(0xffffffffu, ss, 0); // down-reduce leaves total only in lane 0
    float inv = rsqrtf(ss + eps) * scale;
    for (int j = lane; j < dk; j += 32) base[j] *= inv;
}

// Delta-rule scan: block per value head hv, thread per dv row (full dk row
// owned). State M [dv][dk] in/out at state + hv*dv*dk (host passes slot base).
// post: [T][C] post-conv (q/k already L2-normed in place by prep kernel).
extern "C" __global__ void q35_scan_kernel(float* __restrict__ state, const float* __restrict__ post,
                                           const float* __restrict__ beta, const float* __restrict__ alpha_exp,
                                           float* __restrict__ out,
                                           int T, int C, int Hk, int Hv, int dk, int dv,
                                           int key_dim, int value_dim) {
    int hv = blockIdx.x;
    int v = threadIdx.x;
    if (v >= dv) return;
    int kh = hv % Hk;
    float* row = state + ((size_t)hv * dv + v) * dk;
    float* orow = out + hv * dv + v;
    for (int t = 0; t < T; ++t) {
        float alpha = alpha_exp[(size_t)t * Hv + hv];
        float b = beta[(size_t)t * Hv + hv];
        const float* kt = post + (size_t)t * C + key_dim + kh * dk;
        const float* qt = post + (size_t)t * C + kh * dk;
        float vv = post[(size_t)t * C + 2 * key_dim + hv * dv + v];
        float mem = 0.0f;
        for (int kk = 0; kk < dk; ++kk) {
            row[kk] *= alpha;
            mem += row[kk] * kt[kk];
        }
        float delta = b * (vv - mem);
        float o = 0.0f;
        for (int kk = 0; kk < dk; ++kk) {
            row[kk] += kt[kk] * delta;
            o += row[kk] * qt[kk];
        }
        orow[(size_t)t * value_dim] = o;
    }
}

// Gated RMSNorm per (t, hv) row over dv, in place on o [T][value_dim]:
// o *= rsqrt(mean(o²)+eps) * dequant(norm)[idx] * silu(z[idx]).
extern "C" __global__ void q35_gated_norm_kernel(float* __restrict__ o, const float* __restrict__ z,
                                                 int z_stride, int z_off,
                                                 const uint8_t* __restrict__ norm_ptr, int norm_ty,
                                                 int T, int Hv, int dv, int value_dim, float eps) {
    int warp = (blockIdx.x * (blockDim.x / 32)) + (threadIdx.x / 32);
    int lane = threadIdx.x % 32;
    int rows = T * Hv;
    if (warp >= rows) return;
    int t = warp / Hv, hv = warp % Hv;
    float* obase = o + (size_t)t * value_dim + hv * dv;
    const float* zbase = z + (size_t)t * z_stride + z_off + hv * dv;
    float ss = 0.0f;
    for (int j = lane; j < dv; j += 32) ss += obase[j] * obase[j];
    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o2);
    ss = __shfl_sync(0xffffffffu, ss, 0); // down-reduce leaves total only in lane 0
    float inv = rsqrtf(ss / (float)dv + eps);
    for (int j = lane; j < dv; j += 32) {
        obase[j] *= inv * dequant_elem(norm_ptr, norm_ty, j) * q35_silu(zbase[j]);
    }
}

// BF16 producer-fused variant: identical f32 math (same expression
// order as q35_gated_norm_kernel), stores bf16 pairs via
// pack_bf16_pair — the same rounding f32_to_bf16_kernel applies, so
// GEMM inputs are bit-identical to norm-then-convert.
extern "C" __global__ void q35_gated_norm_bf16_kernel(uint16_t* __restrict__ out, const float* __restrict__ o,
                                                      const float* __restrict__ z,
                                                      int z_stride, int z_off,
                                                      const uint8_t* __restrict__ norm_ptr, int norm_ty,
                                                      int T, int Hv, int dv, int value_dim, float eps) {
    int warp = (blockIdx.x * (blockDim.x / 32)) + (threadIdx.x / 32);
    int lane = threadIdx.x % 32;
    int rows = T * Hv;
    if (warp >= rows) return;
    int t = warp / Hv, hv = warp % Hv;
    const float* obase = o + (size_t)t * value_dim + hv * dv;
    const float* zbase = z + (size_t)t * z_stride + z_off + hv * dv;
    float ss = 0.0f;
    for (int j = lane; j < dv; j += 32) ss += obase[j] * obase[j];
    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o2);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = rsqrtf(ss / (float)dv + eps);
    uint32_t* obase2 = (uint32_t*)(out + (size_t)t * value_dim + hv * dv);
    for (int i2 = lane; i2 < (dv + 1) / 2; i2 += 32) {
        int j = 2 * i2;
        float v0 = obase[j] * (inv * dequant_elem(norm_ptr, norm_ty, j) * q35_silu(zbase[j]));
        if (j + 1 < dv) {
            float v1 = obase[j + 1] * (inv * dequant_elem(norm_ptr, norm_ty, j + 1) * q35_silu(zbase[j + 1]));
            obase2[i2] = pack_bf16_pair(v0, v1);
        } else {
            ((uint16_t*)obase2)[j] = f32_to_bf16_bits(v0);
        }
    }
}

// De-interleave full-attention [q|gate] rows: qg [T][heads][2hd] -> q, gate [T][heads*hd].
extern "C" __global__ void q35_qgate_split_kernel(const float* __restrict__ qg,
                                                  float* __restrict__ q_out, float* __restrict__ gate_out,
                                                  int n, int hd, int q_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int t = i / q_dim, rem = i % q_dim, head = rem / hd, j = rem % hd;
    const float* src = qg + ((size_t)t * (2 * q_dim)) + head * 2 * hd + j;
    q_out[i] = src[0];
    gate_out[i] = src[hd];
}

// attn *= sigmoid(gate) elementwise.
extern "C" __global__ void q35_sigmoid_mul_kernel(float* __restrict__ x, const float* __restrict__ gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// Partial rotary (decode, single token): rotate first n_rot elems per head.
extern "C" __global__ void q35_rope_partial_kernel(float* __restrict__ v, int heads, int stride,
                                                   int n_rot, int pos,
                                                   const float* __restrict__ inv_freqs, float attn_factor) {
    int half = n_rot / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) return;
    int head = idx / half, i = idx % half;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + head * stride;
    float a = base[i], b = base[i + half];
    base[i] = a * c - b * s;
    base[i + half] = b * c + a * s;
}

// Partial rotary (batched prefill), mirrors rope_batched_kernel indexing.
extern "C" __global__ void q35_rope_partial_batched_kernel(float* __restrict__ v, int heads, int hd,
                                                           int n_rot, int pos0,
                                                           const float* __restrict__ inv_freqs, float attn_factor,
                                                           int tok_stride, int total_pairs) {
    int half = n_rot / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    int token = idx / (heads * half);
    int rem = idx % (heads * half);
    int head = rem / half, i = rem % half;
    int pos = pos0 + token;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + (size_t)token * tok_stride + head * hd;
    float a = base[i], b = base[i + half];
    base[i] = a * c - b * s;
    base[i + half] = b * c + a * s;
}

// Warp-sharded delta-rule scan (llama.cpp shape): warp split into 4 column
// segments of 8 lanes; each segment owns one dv column and shards the dk
// reduction across its lanes (segmented shuffle reduce + leader broadcast).
// State shard stays in registers across the whole T loop (one load/store
// per launch). Same math/order as q35_scan_kernel (decay -> mem -> delta
// write -> read-after-write), different parallel mapping.
template <int DK>
__device__ __forceinline__ void q35_scan2_impl(float* __restrict__ state, const float* __restrict__ post,
                                               const float* __restrict__ beta, const float* __restrict__ alpha_exp,
                                               float* __restrict__ out,
                                               int T, int C, int Hk, int Hv, int dv,
                                               int key_dim, int value_dim) {
    constexpr int LANES = 8;
    constexpr int COLS = 4;
    constexpr int RPL = DK / LANES;
    int lane = threadIdx.x % 32;
    int warp_in_block = threadIdx.x / 32;
    int warp_global = blockIdx.x * (blockDim.x / 32) + warp_in_block;
    int col_groups = (dv + COLS - 1) / COLS;
    int hv = warp_global / col_groups;
    int col_group = warp_global % col_groups;
    if (hv >= Hv) return;
    int col_in_warp = lane / LANES;
    int lane_in_col = lane % LANES;
    int col = col_group * COLS + col_in_warp;
    if (col >= dv) return;
    int kh = hv % Hk;
    float* srow = state + ((size_t)hv * dv + col) * DK;
    float s_shard[RPL];
    #pragma unroll
    for (int r = 0; r < RPL; ++r) s_shard[r] = srow[r * LANES + lane_in_col];
    for (int t = 0; t < T; ++t) {
        float alpha = alpha_exp[(size_t)t * Hv + hv];
        float b = beta[(size_t)t * Hv + hv];
        const float* kt = post + (size_t)t * C + key_dim + kh * DK;
        float k_reg[RPL];
        float mem = 0.0f;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) {
            int i = r * LANES + lane_in_col;
            k_reg[r] = kt[i];
            s_shard[r] *= alpha;
            mem += s_shard[r] * k_reg[r];
        }
        #pragma unroll
        for (int o = LANES / 2; o > 0; o >>= 1) {
            float up = __shfl_down_sync(0xffffffffu, mem, o);
            if (lane_in_col + o < LANES) mem += up;
        }
        mem = __shfl_sync(0xffffffffu, mem, col_in_warp * LANES);
        float vv = post[(size_t)t * C + 2 * key_dim + hv * dv + col];
        float delta = b * (vv - mem);
        const float* qt = post + (size_t)t * C + kh * DK;
        float o = 0.0f;
        #pragma unroll
        for (int r = 0; r < RPL; ++r) {
            int i = r * LANES + lane_in_col;
            s_shard[r] += k_reg[r] * delta;
            o += s_shard[r] * qt[i];
        }
        #pragma unroll
        for (int o2 = LANES / 2; o2 > 0; o2 >>= 1) {
            float up = __shfl_down_sync(0xffffffffu, o, o2);
            if (lane_in_col + o2 < LANES) o += up;
        }
        if (lane_in_col == 0) out[(size_t)t * value_dim + hv * dv + col] = o;
    }
    #pragma unroll
    for (int r = 0; r < RPL; ++r) srow[r * LANES + lane_in_col] = s_shard[r];
}

extern "C" __global__ void q35_scan2_dk128_kernel(float* __restrict__ state, const float* __restrict__ post,
                                                  const float* __restrict__ beta, const float* __restrict__ alpha_exp,
                                                  float* __restrict__ out,
                                                  int T, int C, int Hk, int Hv, int dk, int dv,
                                                  int key_dim, int value_dim) {
    q35_scan2_impl<128>(state, post, beta, alpha_exp, out, T, C, Hk, Hv, dv, key_dim, value_dim);
}

extern "C" __global__ void q35_scan2_dk16_kernel(float* __restrict__ state, const float* __restrict__ post,
                                                 const float* __restrict__ beta, const float* __restrict__ alpha_exp,
                                                 float* __restrict__ out,
                                                 int T, int C, int Hk, int Hv, int dk, int dv,
                                                 int key_dim, int value_dim) {
    q35_scan2_impl<16>(state, post, beta, alpha_exp, out, T, C, Hk, Hv, dv, key_dim, value_dim);
}

// Partial rotary with device-resident pos (decode graph variant of
// q35_rope_partial_kernel; mirrors rope_kernel_graph's arg shape).
extern "C" __global__ void q35_rope_partial_kernel_graph(float* __restrict__ v, int heads, int stride,
                                                         int n_rot, const int* __restrict__ pos_ptr,
                                                         const float* __restrict__ inv_freqs, float attn_factor) {
    int pos = *pos_ptr;
    int half = n_rot / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) return;
    int head = idx / half, i = idx % half;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + head * stride;
    float a = base[i], b = base[i + half];
    base[i] = a * c - b * s;
    base[i + half] = b * c + a * s;
}

// dst[i] += w * src[i] (MoE expert weighted accumulation, qwen3moe CUDA v1).
extern "C" __global__ void f32_axpy_kernel(const float* __restrict__ src, float* __restrict__ dst, float w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += w * src[i];
}

// ---- bf16 producer variants (arch transfer of the CudaQwen2 fused path) ----
// Same math as the f32 kernels; values rounded once via pack_bf16_pair.
extern "C" __global__ void gelu_mul_bf16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                uint16_t* __restrict__ out, int n) {
    uint32_t* o2 = (uint32_t*)out;
    // Odd-n tail (audit F5): bound (n+1)/2 with a guarded second element;
    // even n takes the identical path as before.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n + 1) / 2; i += gridDim.x * blockDim.x) {
        int j = 2 * i;
        float g0 = g[j];
        float v0 = (0.5f * g0 * (1.0f + tanhf(0.79788456f * g0 * (1.0f + 0.044715f * g0 * g0)))) * u[j];
        if (j + 1 < n) {
            float g1 = g[j + 1];
            float v1 = (0.5f * g1 * (1.0f + tanhf(0.79788456f * g1 * (1.0f + 0.044715f * g1 * g1)))) * u[j + 1];
            o2[i] = pack_bf16_pair(v0, v1);
        } else {
            out[j] = f32_to_bf16_bits(v0);
        }
    }
}

// q35 attn *= sigmoid(gate) with f32 sigmoid math, bf16 store (bitwise
// identical to q35_sigmoid_mul_kernel followed by f32_to_bf16_kernel).
extern "C" __global__ void q35_sigmoid_mul_bf16_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                                       uint16_t* __restrict__ out, int n) {
    uint32_t* o2 = (uint32_t*)out;
    // Odd-n tail (audit F5): see gelu_mul_bf16_kernel.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n + 1) / 2; i += gridDim.x * blockDim.x) {
        int j = 2 * i;
        float v0 = x[j] * (1.0f / (1.0f + expf(-gate[j])));
        if (j + 1 < n) {
            float v1 = x[j + 1] * (1.0f / (1.0f + expf(-gate[j + 1])));
            o2[i] = pack_bf16_pair(v0, v1);
        } else {
            out[j] = f32_to_bf16_bits(v0);
        }
    }
}

