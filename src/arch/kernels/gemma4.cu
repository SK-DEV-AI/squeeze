// gemma4.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- gemma4 appends (2026-12-27): PLE gate gelu, elementwise mul,
// weightless per-head V RMSNorm (grid: x = kv_heads, y = t_count). ----

extern "C" __global__ void gelu_kernel(const float* __restrict__ g, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gv = g[i];
        out[i] = 0.5f * gv * (1.0f + tanhf(0.79788456f * gv * (1.0f + 0.044715f * gv * gv)));
    }
}

extern "C" __global__ void mul_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                      float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = a[i] * b[i];
    }
}

// out[t*n + j] = a[t*n + j] * b[t*stride_b + off_b + j]  (in-place a == out ok)
extern "C" __global__ void mul_gather_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                             float* __restrict__ out, int n_per_row, int stride_b,
                                             int off_b, int rows) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * n_per_row;
    if (idx >= total) return;
    int j = idx % n_per_row;
    int t = idx / n_per_row;
    out[idx] = a[idx] * b[t * stride_b + off_b + j];
}

// Weightless per-head RMSNorm for V (gemma4): v *= rsqrt(mean(v^2) + eps)
// per head row; grid (heads_kv, t_count), row pitch = stride.
extern "C" __global__ void vnorm_kernel(float* __restrict__ v, int hd, int stride, float eps) {
    __shared__ float inv_s;
    float* base = v + (size_t)blockIdx.y * stride + blockIdx.x * hd;
    if (threadIdx.x == 0) {
        float ms = 0.0f;
        for (int j = 0; j < hd; ++j) { float x = base[j]; ms += x * x; }
        inv_s = rsqrtf(ms / (float)hd + eps);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        base[j] *= inv_s;
    }
}

// ---- gemma4 generic-hd attention (2026-12-27) ----
// attn_kernel_q8{,_graph} and attn_batched_kernel_q8 accumulate V into
// only two elements per thread (j0=tid, j1=tid+128), silently dropping
// head dims >= 256. These variants loop the accumulator over 256-wide
// chunks (4 accumulators => hd up to 1024) with otherwise identical
// math/order. Used when hd > 256 (gemma4 full layers, hd=512).

extern "C" __global__ void attn_kernel_q8g(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                           const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                           const float* __restrict__ vs, float* __restrict__ out,
                                           int pos, int hd, int group, int kv_dim, int cap, float scale, int swa_window, float softcap) {
    __shared__ float scores[128];
    __shared__ float red[4];
    int head = blockIdx.x;
    int kvh = (head / group) * hd;
    int tid = threadIdx.x;
    int nps = kv_dim / 32;
    float m = -1e30f, l = 0.0f;
    float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
        accs[0] *= alpha; accs[1] *= alpha; accs[2] *= alpha; accs[3] *= alpha; l *= alpha;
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
            for (int jb = 0; jb < hd; jb += 256) {
                int jj0 = jb + tid, jj1 = jb + tid + 128;
                if (jj0 < hd) accs[(jb >> 8) * 2 + 0] += pp * (float)vrow[jj0] * vsc[(kvh + jj0) / 32];
                if (jj1 < hd) accs[(jb >> 8) * 2 + 1] += pp * (float)vrow[jj1] * vsc[(kvh + jj1) / 32];
            }
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    for (int jb = 0; jb < hd; jb += 256) {
        int jj0 = jb + tid, jj1 = jb + tid + 128;
        if (jj0 < hd) out[head * hd + jj0] = accs[(jb >> 8) * 2 + 0] * inv;
        if (jj1 < hd) out[head * hd + jj1] = accs[(jb >> 8) * 2 + 1] * inv;
    }
    (void)cap;
}

extern "C" __global__ void attn_kernel_q8g_graph(const float* __restrict__ q, const int8_t* __restrict__ kc,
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
    float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
        accs[0] *= alpha; accs[1] *= alpha; accs[2] *= alpha; accs[3] *= alpha; l *= alpha;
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
            for (int jb = 0; jb < hd; jb += 256) {
                int jj0 = jb + tid, jj1 = jb + tid + 128;
                if (jj0 < hd) accs[(jb >> 8) * 2 + 0] += pp * (float)vrow[jj0] * vsc[(kvh + jj0) / 32];
                if (jj1 < hd) accs[(jb >> 8) * 2 + 1] += pp * (float)vrow[jj1] * vsc[(kvh + jj1) / 32];
            }
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    for (int jb = 0; jb < hd; jb += 256) {
        int jj0 = jb + tid, jj1 = jb + tid + 128;
        if (jj0 < hd) out[head * hd + jj0] = accs[(jb >> 8) * 2 + 0] * inv;
        if (jj1 < hd) out[head * hd + jj1] = accs[(jb >> 8) * 2 + 1] * inv;
    }
    (void)cap;
}

extern "C" __global__ void attn_batched_kernel_q8g(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                   const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                   const float* __restrict__ vs, float* __restrict__ out,
                                                   int pos0, int hd, int group, int kv_dim, int cap, float scale, int embd, int swa_window, float softcap) {
    __shared__ float scores[128];
    __shared__ float red[4];
    int head = blockIdx.x;
    int ttoken = blockIdx.y;
    int pos = pos0 + ttoken;
    int kvh = (head / group) * hd;
    int tid = threadIdx.x;
    int nps = kv_dim / 32;
    const float* qh = q + (size_t)ttoken * embd + head * hd;
    float m = -1e30f, l = 0.0f;
    float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int start0 = (swa_window > 0 && pos - swa_window + 1 > 0) ? pos - swa_window + 1 : 0;
    for (int base = start0; base <= pos; base += 128) {
        int tt = base + tid;
        if (tt <= pos) {
            const int8_t* krow = kc + (size_t)tt * kv_dim + kvh;
            float s = 0.0f;
            if (hd % 32 == 0) {
                const float* ksc = ks + (size_t)tt * nps + kvh / 32;
                for (int c = 0; c < hd / 32; ++c) {
                    float sc = ksc[c];
                    const int8_t* kr = krow + c * 32;
                    const float* qr = qh + c * 32;
                    #pragma unroll 8
                    for (int j = 0; j < 32; ++j) s += qr[j] * (float)kr[j] * sc;
                }
            } else {
                const float* ksc = ks + (size_t)tt * nps;
                #pragma unroll 8
                for (int j = 0; j < hd; ++j) s += qh[j] * (float)krow[j] * ksc[(kvh + j) / 32];
            }
            { float ss = s * scale; scores[tid] = (softcap > 0.0f) ? softcap * tanhf(ss / softcap) : ss; }
        } else {
            scores[tid] = -1e30f;
        }
        float tmax = block_reduce_max_128(scores[tid], red);
        float newm = fmaxf(m, tmax);
        float alpha = (m <= -1e29f) ? 0.0f : expf(m - newm);
        accs[0] *= alpha; accs[1] *= alpha; accs[2] *= alpha; accs[3] *= alpha; l *= alpha;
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
            if (hd % 32 == 0) {
                const float* vsc = vs + (size_t)tt2 * nps + kvh / 32;
                for (int jb = 0; jb < hd; jb += 256) {
                    int jj0 = jb + tid, jj1 = jb + tid + 128;
                    if (jj0 < hd) accs[(jb >> 8) * 2 + 0] += pp * (float)vrow[jj0] * vsc[jj0 / 32];
                    if (jj1 < hd) accs[(jb >> 8) * 2 + 1] += pp * (float)vrow[jj1] * vsc[jj1 / 32];
                }
            } else {
                const float* vsc = vs + (size_t)tt2 * nps;
                for (int jb = 0; jb < hd; jb += 256) {
                    int jj0 = jb + tid, jj1 = jb + tid + 128;
                    if (jj0 < hd) accs[(jb >> 8) * 2 + 0] += pp * (float)vrow[jj0] * vsc[(kvh + jj0) / 32];
                    if (jj1 < hd) accs[(jb >> 8) * 2 + 1] += pp * (float)vrow[jj1] * vsc[(kvh + jj1) / 32];
                }
            }
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (size_t)ttoken * embd + head * hd;
    for (int jb = 0; jb < hd; jb += 256) {
        int jj0 = jb + tid, jj1 = jb + tid + 128;
        if (jj0 < hd) orow[jj0] = accs[(jb >> 8) * 2 + 0] * inv;
        if (jj1 < hd) orow[jj1] = accs[(jb >> 8) * 2 + 1] * inv;
    }
    (void)cap;
}
// ---- gemma4 hd512 split-KV decode (2026-12-28 follow-ups) ----
// attn_split_impl<HD> stages [128][HD] tiles (66KB at HD=512, over the
// static shared limit) and accumulates 2 elems/thread (HD<=256). This
// variant stages 64-row tiles (33KB) and accumulates 4 elems/thread.
// Same partials contract as attn_split_kernel_q8_256 (unnormalized acc +
// running m/l; combine weights numerators by exp(m_s-M) only).
__device__ __forceinline__ void attn_split512_impl(
        const float* __restrict__ qh, const int8_t* __restrict__ kc, const float* __restrict__ ks,
        const int8_t* __restrict__ vc, const float* __restrict__ vs,
        int slice_start, int slice_end, int group_head_offset, int kv_dim,
        float scale, float softcap, float* __restrict__ part_acc,
        float* __restrict__ part_m, float* __restrict__ part_l) {
    const int HD = 512;
    const int ROWS = 64;
    __shared__ uint8_t tile[64][512 + 4];
    __shared__ float sct[64][512 / 32];
    __shared__ float scores[128];
    __shared__ float red[4];
    int tid = threadIdx.x;
    int kvh = group_head_offset;
    int nps = kv_dim / 32;
    float m = -1e30f, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int j0 = tid, j1 = tid + 128, j2 = tid + 256, j3 = tid + 384;
    for (int base = slice_start; base < slice_end; base += ROWS) {
        for (int idx = tid; idx < ROWS * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt < slice_end) ? (uint8_t)kc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < ROWS * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt < slice_end) ? ks[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        if (tid < ROWS) {
            int tt = base + tid;
            float s = 0.0f;
            if (tt < slice_end) {
                #pragma unroll 8
                for (int c = 0; c < HD / 32; ++c) {
                    float sc = sct[tid][c];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s += qh[c * 32 + j] * (float)(int8_t)tile[tid][c * 32 + j] * sc;
                }
                { float ss = s * scale; scores[tid] = (softcap > 0.0f) ? softcap * tanhf(ss / softcap) : ss; }
            } else {
                scores[tid] = -1e30f;
            }
        } else {
            scores[tid] = -1e30f;
        }
        float tmax = block_reduce_max_128(scores[tid], red);
        float newm = fmaxf(m, tmax);
        float alpha = (m <= -1e29f) ? 0.0f : expf(m - newm);
        acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha; l *= alpha;
        float p = (tid < ROWS && base + tid < slice_end) ? expf(scores[tid] - newm) : 0.0f;
        scores[tid] = p;
        l += block_reduce_sum_128(p, red);
        m = newm;
        __syncthreads();
        for (int idx = tid; idx < ROWS * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt < slice_end) ? (uint8_t)vc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < ROWS * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt < slice_end) ? vs[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        for (int tti = 0; tti < ROWS; ++tti) {
            int tt2 = base + tti;
            if (tt2 >= slice_end) break;
            float pp = scores[tti];
            if (pp == 0.0f) continue;
            acc0 += pp * (float)(int8_t)tile[tti][j0] * sct[tti][j0 / 32];
            acc1 += pp * (float)(int8_t)tile[tti][j1] * sct[tti][j1 / 32];
            acc2 += pp * (float)(int8_t)tile[tti][j2] * sct[tti][j2 / 32];
            acc3 += pp * (float)(int8_t)tile[tti][j3] * sct[tti][j3 / 32];
        }
        __syncthreads();
    }
    part_acc[j0] = acc0;
    part_acc[j1] = acc1;
    part_acc[j2] = acc2;
    part_acc[j3] = acc3;
    if (tid == 0) { *part_m = m; *part_l = l; }
}

extern "C" __global__ void attn_split_kernel_q8_512(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                    const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                    const float* __restrict__ vs, float* __restrict__ part_acc,
                                                    float* __restrict__ part_m, float* __restrict__ part_l,
                                                    int pos, int start0, int splits, int hd, int group,
                                                    int kv_dim, float scale, int swa_window, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = pos - start0 + 1;
    int slice_len = (total + splits - 1) / splits;
    int ss = start0 + split * slice_len;
    int se = min(ss + slice_len, pos + 1);
    attn_split512_impl(q + head * hd, kc, ks, vc, vs, ss, se, (head / group) * hd, kv_dim, scale, softcap,
                         part_acc + (size_t)(head * splits + split) * hd,
                         part_m + (head * splits + split), part_l + (head * splits + split));
    (void)swa_window;
}

// hd=512 combine: same weights as attn_split_combine_kernel (numerator
// exp(m_s-M) only, l in denominator), 4 elems/thread.
extern "C" __global__ void attn_split_combine512_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l,
                                                        float* __restrict__ out,
                                                        int hd, int splits) {
    __shared__ float coefs[16];
    __shared__ float denom_s;
    int head = blockIdx.x;
    int tid = threadIdx.x;
    if (tid == 0) {
        float M = -1e30f;
        for (int s = 0; s < splits; ++s) M = fmaxf(M, part_m[head * splits + s]);
        float denom = 0.0f;
        for (int s = 0; s < splits; ++s) {
            float ms = part_m[head * splits + s];
            float w = (ms <= -1e29f || M <= -1e29f) ? 0.0f : expf(ms - M);
            coefs[s] = w;
            denom += w * part_l[head * splits + s];
        }
        denom_s = denom;
    }
    __syncthreads();
    float inv = (denom_s > 0.0f) ? 1.0f / denom_s : 0.0f;
    int j0 = tid, j1 = tid + 128, j2 = tid + 256, j3 = tid + 384;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float c = coefs[s];
        if (c == 0.0f) continue;
        const float* pa = part_acc + ((size_t)(head * splits + s)) * hd;
        if (j0 < hd) a0 += c * pa[j0];
        if (j1 < hd) a1 += c * pa[j1];
        if (j2 < hd) a2 += c * pa[j2];
        if (j3 < hd) a3 += c * pa[j3];
    }
    if (j0 < hd) out[head * hd + j0] = a0 * inv;
    if (j1 < hd) out[head * hd + j1] = a1 * inv;
    if (j2 < hd) out[head * hd + j2] = a2 * inv;
    if (j3 < hd) out[head * hd + j3] = a3 * inv;
}
// gemma4 hd512 FA2 (2026-12-28 follow-ups): attn_fa2_impl with 64-row
// KV tiles (128-row tiles exceed static shared at HD=512).
template <bool BF16OUT = false>
__device__ __forceinline__ void attn_fa2_impl512(
        const float* __restrict__ q, const int8_t* __restrict__ kc, const float* __restrict__ ks,
        const int8_t* __restrict__ vc, const float* __restrict__ vs, float* __restrict__ out,
        int pos0, int t_count, int group, int kv_dim, float scale, float softcap,
        int swa_window, int qstride) {
    const int HD = 512;
    const int DPTH = HD / 32;
    __shared__ uint8_t tile[64][HD + 4];
    __shared__ float sct[64][HD / 32];
    __shared__ float scores[16][64];
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    int kvh = (head / group) * HD;
    int nps = kv_dim / 32;
    int pos_max = pos0 + min(t_count, t0 + 16) - 1;
    if (pos_max < pos0 + t0) return;
    int start0 = 0;
    if (swa_window > 0) {
        int s = pos0 + t0 - swa_window + 1;
        start0 = s > 0 ? s : 0;
    }
    // per-warp query state: 4 queries
    float qcache[4][DPTH];
    float acc[4][DPTH];
    float m_st[4], l_st[4];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        int gt = t0 + warp + 4 * qi;
        const float* qr = q + (size_t)gt * qstride + head * HD + lane * DPTH;
        #pragma unroll
        for (int d = 0; d < DPTH; ++d) qcache[qi][d] = (gt < t_count) ? qr[d] : 0.0f;
        #pragma unroll
        for (int d = 0; d < DPTH; ++d) acc[qi][d] = 0.0f;
        m_st[qi] = -1e30f;
        l_st[qi] = 0.0f;
    }
    for (int base = start0; base <= pos_max; base += 64) {
        // stage K tile + scales (coalesced cooperative load)
        for (int idx = tid; idx < 64 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? (uint8_t)kc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 64 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos_max) ? ks[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        // scores for this warp's 4 queries into shared scores[warp * 4 + qi][kt]
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            int pos_q = pos0 + gt;
            int start_q = (swa_window > 0 && pos_q - swa_window + 1 > 0) ? pos_q - swa_window + 1 : 0;
            float tile_max = -1e30f;
            for (int kt = 0; kt < 64; ++kt) {
                int tt = base + kt;
                float s = 0.0f;
                if (tt <= pos_q && tt >= start_q) {
                    #pragma unroll
                    for (int d = 0; d < DPTH; ++d) {
                        int loc = lane * DPTH + d;
                        s += qcache[qi][d] * (float)(int8_t)tile[kt][loc] * sct[kt][loc / 32];
                    }
                    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
                    s = __shfl_sync(0xffffffffu, s, 0);
                    float ss = s * scale;
                    if (softcap > 0.0f) ss = softcap * tanhf(ss / softcap);
                    if (lane == 0) {
                        scores[warp * 4 + qi][kt] = ss;
                        if (ss > tile_max) tile_max = ss;
                    }
                } else if (lane == 0) {
                    scores[warp * 4 + qi][kt] = -1e30f;
                }
            }
            float tmax = __shfl_sync(0xffffffffu, tile_max, 0);
            float newm = fmaxf(m_st[qi], tmax);
            if (newm > -1e29f) {
                float alpha = (m_st[qi] <= -1e29f) ? 0.0f : expf(m_st[qi] - newm);
                #pragma unroll
                for (int d = 0; d < DPTH; ++d) acc[qi][d] *= alpha;
                l_st[qi] *= alpha;
                m_st[qi] = newm;
                float psum = 0.0f;
                for (int idx = lane; idx < 64; idx += 32) {
                    float p = expf(scores[warp * 4 + qi][idx] - newm);
                    scores[warp * 4 + qi][idx] = p;
                    psum += p;
                }
                for (int o = 16; o > 0; o >>= 1) psum += __shfl_down_sync(0xffffffffu, psum, o);
                l_st[qi] += __shfl_sync(0xffffffffu, psum, 0);
            }
        }
        __syncthreads();
        // stage V tile into the same buffer (+ scales)
        for (int idx = tid; idx < 64 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? (uint8_t)vc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 64 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos_max) ? vs[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            for (int kt = 0; kt < 64; ++kt) {
                float p = scores[warp * 4 + qi][kt];
                if (p == 0.0f) continue;
                #pragma unroll
                for (int d = 0; d < DPTH; ++d) {
                    int loc = lane * DPTH + d;
                    acc[qi][d] += p * (float)(int8_t)tile[kt][loc] * sct[kt][loc / 32];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        int gt = t0 + warp + 4 * qi;
        if (gt >= t_count) continue;
        float inv = (l_st[qi] > 0.0f) ? 1.0f / l_st[qi] : 0.0f;
        if (BF16OUT) {
            // out points at a bf16 buffer (same element indexing as f32):
            // lane holds DPTH consecutive dims, pack them in pairs. Cast to
            // uint16_t* BEFORE offset arithmetic (float* would scale 2x).
            uint16_t* out16 = (uint16_t*)out;
            uint32_t* orow2 = (uint32_t*)(out16 + (size_t)gt * qstride + head * HD + lane * DPTH);
            #pragma unroll
            for (int d = 0; d < DPTH; d += 2) orow2[d / 2] = pack_bf16_pair(acc[qi][d] * inv, acc[qi][d + 1] * inv);
        } else {
            float* orow = out + (size_t)gt * qstride + head * HD + lane * DPTH;
            #pragma unroll
            for (int d = 0; d < DPTH; ++d) orow[d] = acc[qi][d] * inv;
        }
    }
}

extern "C" __global__ void attn_fa2_kernel_q8_512(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                  const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                  const float* __restrict__ vs, float* __restrict__ out,
                                                  int pos0, int t_count, int group, int kv_dim,
                                                  float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_impl512<false>(q, kc, ks, vc, vs, out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_bf16_kernel_q8_512(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                      const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                      const float* __restrict__ vs, float* __restrict__ out,
                                                      int pos0, int t_count, int group, int kv_dim,
                                                      float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_impl512<true>(q, kc, ks, vc, vs, out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
