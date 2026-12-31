// graph.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- CUDA-graph decode variants (appended; existing signatures unchanged) ----
// These read the token id / position from device memory instead of a baked
// host-computed pointer / by-value arg, which is what makes the decode step
// capturable: every pointer and scalar arg is then constant across replays,
// and all pos-dependent bounds are computed in-kernel from *pos_ptr.
extern "C" __global__ void copy_dequant_token_graph_kernel(const uint8_t* __restrict__ w,
                                                           const int* __restrict__ token_id,
                                                           float* __restrict__ out,
                                                           int ty, int cols, int row_bytes) {
    const uint8_t* row = w + (size_t)(*token_id) * (size_t)row_bytes;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
        out[i] = dequant_elem(row, ty, i);
    }
}

extern "C" __global__ void rope_kernel_graph(float* __restrict__ v, int heads, int hd,
                                             const int* __restrict__ pos_ptr,
                                             const float* __restrict__ inv_freqs, float attn_factor) {
    int pos = *pos_ptr;
    int half = hd / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) return;
    int head = idx / half, i = idx % half;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + head * hd;
    float a = base[i], b = base[i + half];
    base[i] = a * c - b * s;
    base[i + half] = b * c + a * s;
}

// Interleaved-pairing variant (GGML_ROPE_TYPE_NORMAL); see rope_kernel_il.
extern "C" __global__ void rope_kernel_graph_il(float* __restrict__ v, int heads, int hd,
                                                const int* __restrict__ pos_ptr,
                                                const float* __restrict__ inv_freqs, float attn_factor) {
    int pos = *pos_ptr;
    int half = hd / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) return;
    int head = idx / half, i = idx % half;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + head * hd;
    float a = base[2 * i], b = base[2 * i + 1];
    base[2 * i] = a * c - b * s;
    base[2 * i + 1] = b * c + a * s;
}

// KV store for one token: destination row computed device-side from *pos_ptr;
// codes_off/scales_off are the (capture-constant) per-layer base offsets.
extern "C" __global__ void quantize_q8_kv_graph_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                                                       float* __restrict__ scales, long long codes_off,
                                                       long long scales_off, const int* __restrict__ pos_ptr,
                                                       int cols) {
    int blk = blockIdx.x, lane = threadIdx.x;
    size_t dst = (size_t)codes_off + (size_t)(*pos_ptr) * (size_t)cols;
    size_t sdst = (size_t)scales_off + (size_t)(*pos_ptr) * (size_t)(cols / 32);
    float v = x[blk * 32 + lane];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    float scale = __shfl_sync(0xffffffffu, amax, 0) / 127.0f;
    if (lane == 0) scales[sdst + blk] = scale;
    int q = 0;
    if (scale > 0.0f) {
        q = (int)lrintf(v / scale);
        q = max(-127, min(127, q));
    }
    codes[dst + blk * 32 + lane] = (int8_t)q;
}

// Direct Q8 attention with device-resident pos (body mirrors attn_kernel_q8).
extern "C" __global__ void attn_kernel_q8_graph(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                const float* __restrict__ vs, float* __restrict__ out,
                                                const int* __restrict__ pos_ptr, int hd, int group, int kv_dim, int cap, float scale, int swa_window, float softcap) {
    int pos = *pos_ptr;
    __shared__ float scores[128];
    __shared__ float red[4];
    int head = blockIdx.x;
    int kvh = (head / group) * hd;
    int tid = threadIdx.x;
    int nps = kv_dim / 32;
    float m = -1e30f, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
    int start0 = (swa_window > 0 && pos - swa_window + 1 > 0) ? pos - swa_window + 1 : 0;
    for (int base = start0; base <= pos; base += 128) {
        int tt = base + tid;
        if (tt <= pos) {
            const float* qh = q + head * hd;
            const int8_t* krow = kc + (size_t)tt * kv_dim + kvh;
            const float* ksc = ks + (size_t)tt * nps;
            float s = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < hd; ++j) s += qh[j] * (float)krow[j] * ksc[(kvh + j) / 32];
            { float ss = s * scale; scores[tid] = (softcap > 0.0f) ? softcap * tanhf(ss / softcap) : ss; }
        } else {
            scores[tid] = -1e30f;
        }
        float tmax = block_reduce_max_128(scores[tid], red);
        float newm = fmaxf(m, tmax);
        float alpha = (m <= -1e29f) ? 0.0f : expf(m - newm);
        acc0 *= alpha; acc1 *= alpha; l *= alpha;
        float p = (tt <= pos) ? expf(scores[tid] - newm) : 0.0f;
        scores[tid] = p;
        l += block_reduce_sum_128(p, red);
        m = newm;
        __syncthreads();
        for (int tti = 0; tti < 128; ++tti) {
            int tt2 = base + tti;
            if (tt2 > pos) break;
            float pp = scores[tti];
            if (pp == 0.0f) continue;
            const int8_t* vrow = vc + (size_t)tt2 * kv_dim + kvh;
            const float* vsc = vs + (size_t)tt2 * nps;
            if (j0 < hd) acc0 += pp * (float)vrow[j0] * vsc[(kvh + j0) / 32];
            if (j1 < hd) acc1 += pp * (float)vrow[j1] * vsc[(kvh + j1) / 32];
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    if (j0 < hd) out[head * hd + j0] = acc0 * inv;
    if (j1 < hd) out[head * hd + j1] = acc1 * inv;
    (void)cap;
}

// Staged Q8 attention with device-resident pos (shares the templated impl).
extern "C" __global__ void attn_kernel_q8s128_graph(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                    const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                    const float* __restrict__ vs, float* __restrict__ out,
                                                    const int* __restrict__ pos_ptr, int hd, int group, int kv_dim, int cap, float scale, int swa_window, float softcap) {
    int head = blockIdx.x;
    attn_q8_staged_impl<128>(q + head * hd, kc, ks, vc, vs, out + head * hd, *pos_ptr, (head / group) * hd, kv_dim, scale, swa_window, softcap);
    (void)cap;
}

