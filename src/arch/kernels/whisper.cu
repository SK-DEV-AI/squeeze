// whisper.cu — section of the amalgamated cuda_kernels.cu (build.rs
// manifest order; single TU). Whisper seq2seq CUDA kernels (CPU lane:
// src/arch/whisper.rs; host: src/arch/cuda_whisper.rs).
//
// Shape assumptions are guarded host-side at construction (gotcha 19):
// head_dim % 8 == 0 and head_dim <= 128 (templated chunk sizes 8/10/16
// per lane-group of 8). LayerNorm here is true LN (mean/var + w/b) —
// NOT the rmsnorm used by the LLM trunks. GELU is erf-form by default
// (erff), tanh-form when tanh_flag != 0 (matches CPU env escape).
#include "common.cuh"

// ---- LayerNorm (batched rows; grid.x = rows, block 256) ----
extern "C" __global__ void whisper_ln_batched_kernel(const float* __restrict__ src,
                                                     const float* __restrict__ w,
                                                     const float* __restrict__ b,
                                                     float* __restrict__ dst,
                                                     int n, int stride, float eps) {
    const float* x = src + (size_t)blockIdx.x * stride;
    float* y = dst + (size_t)blockIdx.x * stride;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i];
    float mean = block_reduce_sum(sum) / (float)n;
    float vs = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float d = x[i] - mean; vs += d * d; }
    float var = block_reduce_sum(vs) / (float)n;
    float inv = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

// ---- bias + GELU (batched rows; width = per-row elements) ----
extern "C" __global__ void whisper_bias_gelu_kernel(float* __restrict__ dst,
                                                    const uint8_t* __restrict__ b, int b_ty,
                                                    int width, int total, int tanh_flag) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        int col = idx % width;
        float x = dst[idx] + dequant_elem(b, b_ty, col);
        float g = tanh_flag
            ? 0.5f * x * (1.0f + tanhf(0.79788456f * x * (1.0f + 0.044715f * x * x)))
            : 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
        dst[idx] = g;
    }
}

// ---- Conv1d im2col (k=3, pad=1): dst[t][ic*3+k] = src[t*stride+k-1][ic] ----
// `pitch` is the dst row stride in elements (>= in_ch*3; conv1 pads
// cols to a multiple of 32 for the GEMM contract, padding stays 0).
extern "C" __global__ void whisper_im2col_kernel(const float* __restrict__ src,
                                                 float* __restrict__ dst,
                                                 int t_in, int in_ch, int t_out, int stride, int pitch) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t_out * in_ch;
    if (idx >= total) return;
    int t = idx / in_ch;
    int ic = idx % in_ch;
    float* row = dst + (size_t)t * pitch + (size_t)ic * 3;
    for (int k = 0; k < 3; ++k) {
        int s = t * stride + k - 1;
        row[k] = (s >= 0 && s < t_in) ? src[(size_t)s * in_ch + ic] : 0.0f;
    }
}

// ---- group-of-8 shuffle helpers for the attention kernels ----
__device__ __forceinline__ float whisper_shfl_reduce8(float v) {
    // Butterfly (xor) within width-8 segments: every lane ends with
    // the segment sum. (A down-shuffle sequence double-counts under
    // width-segment no-wrap semantics — lane0 would add lane4 twice.)
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}
__device__ __forceinline__ float whisper_shfl_bcast8(float v) {
    return __shfl_sync(0xffffffffu, v, (threadIdx.x & ~7u), 8);
}

// ---- Encoder self-attention (batched, bidirectional, online softmax) ----
// grid: (ceil(tq/32), heads); block 256 = 32 groups of 8 lanes, one
// query row per group, lanes split head_dim into CHUNK-wide slices.
template<int CHUNK>
__device__ void whisper_attn_batched_impl(const float* __restrict__ q,
                                          const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          float* __restrict__ out,
                                          int tq, int tk, int hd, int dstride, float scale) {
    const int head = blockIdx.y;
    const int group = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + group;
    const bool active = row < tq;
    float qv[CHUNK];
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) {
        qv[j] = active ? q[(size_t)row * dstride + head * hd + lane * CHUNK + j] : 0.0f;
    }
    float acc[CHUNK];
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) acc[j] = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    for (int s = 0; s < tk; ++s) {
        float partial = 0.0f;
        if (active) {
            const float* krow = k + (size_t)s * dstride + head * hd + lane * CHUNK;
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) partial += qv[j] * krow[j];
        }
        float score = whisper_shfl_bcast8(whisper_shfl_reduce8(partial)) * scale;
        float m_new = fmaxf(m, score);
        float alpha = (m <= -1.0e29f) ? 0.0f : expf(m - m_new);
        float p = expf(score - m_new);
        if (active) {
            const float* vrow = v + (size_t)s * dstride + head * hd + lane * CHUNK;
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) acc[j] = acc[j] * alpha + p * vrow[j];
        }
        l = l * alpha + p;
        m = m_new;
    }
    if (active) {
        float inv = 1.0f / l;
        float* orow = out + (size_t)row * dstride + head * hd + lane * CHUNK;
        #pragma unroll
        for (int j = 0; j < CHUNK; ++j) orow[j] = acc[j] * inv;
    }
}

extern "C" __global__ void whisper_attn_batched8_kernel(const float* q, const float* k, const float* v,
                                                        float* out, int tq, int tk, int hd, int dstride, float scale) {
    whisper_attn_batched_impl<8>(q, k, v, out, tq, tk, hd, dstride, scale);
}
extern "C" __global__ void whisper_attn_batched10_kernel(const float* q, const float* k, const float* v,
                                                         float* out, int tq, int tk, int hd, int dstride, float scale) {
    whisper_attn_batched_impl<10>(q, k, v, out, tq, tk, hd, dstride, scale);
}
extern "C" __global__ void whisper_attn_batched16_kernel(const float* q, const float* k, const float* v,
                                                         float* out, int tq, int tk, int hd, int dstride, float scale) {
    whisper_attn_batched_impl<16>(q, k, v, out, tq, tk, hd, dstride, scale);
}

// ---- One-query attention (decoder self/cross step) ----
// grid: (heads); block 256 = 32 segments of 8 lanes over tk, online
// softmax per segment, merged through shared partials.
template<int CHUNK>
__device__ void whisper_attn_one_impl(const float* __restrict__ q,
                                      const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      float* __restrict__ out,
                                      int tk, int hd, int dstride, float scale) {
    const int head = blockIdx.x;
    const int seg = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    float qv[CHUNK];
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) qv[j] = q[head * hd + lane * CHUNK + j];
    float acc[CHUNK];
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) acc[j] = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    // Uniform loop over tk for every thread in the block: segments
    // are predicated (s % 32 == seg) rather than strided, because a
    // strided loop diverges within warps (segments 0..3 share a warp)
    // and __shfl_down_sync with a full mask then deadlocks.
    for (int s = 0; s < tk; ++s) {
        const bool mine = ((s & 31) == seg);
        float partial = 0.0f;
        if (mine) {
            const float* krow = k + (size_t)s * dstride + head * hd + lane * CHUNK;
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) partial += qv[j] * krow[j];
        }
        float score = whisper_shfl_bcast8(whisper_shfl_reduce8(partial)) * scale;
        if (mine) {
            float m_new = fmaxf(m, score);
            float alpha = (m <= -1.0e29f) ? 0.0f : expf(m - m_new);
            float p = expf(score - m_new);
            const float* vrow = v + (size_t)s * dstride + head * hd + lane * CHUNK;
            #pragma unroll
            for (int j = 0; j < CHUNK; ++j) acc[j] = acc[j] * alpha + p * vrow[j];
            l = l * alpha + p;
            m = m_new;
        }
    }
    __shared__ float sh_m[32];
    __shared__ float sh_l[32];
    __shared__ float sh_acc[32][8][16]; // [seg][lane][chunk_j]
    if (lane == 0) { sh_m[seg] = m; sh_l[seg] = l; }
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) sh_acc[seg][lane][j] = acc[j];
    __syncthreads();
    float mglob = -1.0e30f;
    #pragma unroll
    for (int s = 0; s < 32; ++s) {
        if (sh_l[s] > 0.0f) mglob = fmaxf(mglob, sh_m[s]);
    }
    float denom = 0.0f;
    #pragma unroll
    for (int s = 0; s < 32; ++s) {
        if (sh_l[s] > 0.0f) denom += sh_l[s] * expf(sh_m[s] - mglob);
    }
    float inv = 1.0f / denom;
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) {
        float a = 0.0f;
        #pragma unroll
        for (int s = 0; s < 32; ++s) {
            // acc_seg is already unnormalized (sum exp(score-m_seg)*v);
            // rebase to mglob by exp(m_seg-mglob) only — NOT times
            // l_seg (that factor belongs solely in the denominator).
            if (sh_l[s] > 0.0f) a += sh_acc[s][lane][j] * expf(sh_m[s] - mglob);
        }
        out[head * hd + lane * CHUNK + j] = a * inv;
    }
}

extern "C" __global__ void whisper_attn_one8_kernel(const float* q, const float* k, const float* v,
                                                    float* out, int tk, int hd, int dstride, float scale) {
    whisper_attn_one_impl<8>(q, k, v, out, tk, hd, dstride, scale);
}
extern "C" __global__ void whisper_attn_one10_kernel(const float* q, const float* k, const float* v,
                                                     float* out, int tk, int hd, int dstride, float scale) {
    whisper_attn_one_impl<10>(q, k, v, out, tk, hd, dstride, scale);
}
extern "C" __global__ void whisper_attn_one16_kernel(const float* q, const float* k, const float* v,
                                                     float* out, int tk, int hd, int dstride, float scale) {
    whisper_attn_one_impl<16>(q, k, v, out, tk, hd, dstride, scale);
}

// ---- Greedy argmax with special-token suppression ----
// out[0] = bitcast(best_id over [0, vocab_entries)), out[1] = logits[eot_id],
// out[2] = best_logit, out[3] = 0. Single block (1024 threads).
extern "C" __global__ void whisper_argmax_kernel(const float* __restrict__ logits,
                                                 float* __restrict__ out,
                                                 int vocab_entries, int eot_id) {
    __shared__ float sh_v[32];
    __shared__ int sh_i[32];
    float best = -1.0e30f;
    int bi = 0;
    for (int i = threadIdx.x; i < vocab_entries; i += blockDim.x) {
        float v = logits[i];
        if (v > best) { best = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sh_v[warp] = best; sh_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        best = (lane < nwarps) ? sh_v[lane] : -1.0e30f;
        bi = (lane < nwarps) ? sh_i[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (threadIdx.x == 0) {
            out[0] = __int_as_float(bi);
            out[1] = logits[eot_id];
            out[2] = best;
            out[3] = 0.0f;
        }
    }
}

// ---- Token embedding row + positional row (decoder input) ----
extern "C" __global__ void whisper_embed_kernel(const uint8_t* __restrict__ w, int ty, int id,
                                                int row_bytes, const float* __restrict__ pos,
                                                int pos_row, float* __restrict__ dst, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    const uint8_t* row = w + (size_t)id * row_bytes;
    dst[j] = dequant_elem(row, ty, j) + pos[(size_t)pos_row * d + j];
}

// ---- KV cache row store (one decoder step) ----
extern "C" __global__ void whisper_kv_store_kernel(float* __restrict__ kv,
                                                   const float* __restrict__ src,
                                                   int pos, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    kv[(size_t)pos * d + j] = src[j];
}
