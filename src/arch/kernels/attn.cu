// attn.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- GPU Q8_0 KV cache: quantize + online-softmax attention ----
// Block-reduce helpers (block = 128 threads = 4 warps in attn kernels below).
__device__ __forceinline__ float block_reduce_max_128(float v, float* ss) {
    __syncthreads(); // previous reduce's ss[0] must be fully consumed before overwrite
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (lane == 0) ss[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? ss[lane] : -1e30f;
        for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
        if (lane == 0) ss[0] = s;
    }
    __syncthreads();
    return ss[0];
}
__device__ __forceinline__ float block_reduce_sum_128(float v, float* ss) {
    __syncthreads();
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) ss[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? ss[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) ss[0] = s;
    }
    __syncthreads();
    return ss[0];
}

// Batched KV store: warp per (token, 32-block). src token-major [t][kv_dim],
// codes/scales already sliced by host to the layer+start offset.
extern "C" __global__ void quantize_q8_batched_kernel(const float* __restrict__ src, int8_t* __restrict__ codes,
                                                      float* __restrict__ scales, int t_count, int kv_dim) {
    int blk = blockIdx.x, lane = threadIdx.x;
    float v = src[(size_t)blk * 32 + lane];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    float scale = __shfl_sync(0xffffffffu, amax, 0) / 127.0f;
    if (lane == 0) scales[blk] = scale;
    int q = 0;
    if (scale > 0.0f) {
        q = (int)lrintf(v / scale);
        q = max(-127, min(127, q));
    }
    codes[(size_t)blk * 32 + lane] = (int8_t)q;
    (void)t_count;
}

// Online-softmax attention over Q8_0 KV (single pass, 128-position tiles;
// no shared-memory size limit on sequence length). Block 128, one head/block.
extern "C" __global__ void attn_kernel_q8(const float* __restrict__ q, const int8_t* __restrict__ kc,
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
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
    // SWA clamp (HF mask kv > q-window): first visible key position.
    int start0 = (swa_window > 0 && pos - swa_window + 1 > 0) ? pos - swa_window + 1 : 0;
    for (int base = start0; base <= pos; base += 128) {
        int tt = base + tid;
        if (tt <= pos) {
            const float* qh = q + head * hd;
            const int8_t* krow = kc + (size_t)tt * kv_dim + kvh;
            const float* ksc = ks + (size_t)tt * nps;
            float s = 0.0f;
            // element-indexed scale: correct also for head_dim % 32 != 0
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

// Batched variant: grid (heads, tokens); q/out token-major with stride embd.
extern "C" __global__ void attn_batched_kernel_q8(const float* __restrict__ q, const int8_t* __restrict__ kc,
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
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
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
            if (hd % 32 == 0) {
                const float* vsc = vs + (size_t)tt2 * nps + kvh / 32;
                if (j0 < hd) acc0 += pp * (float)vrow[j0] * vsc[j0 / 32];
                if (j1 < hd) acc1 += pp * (float)vrow[j1] * vsc[j1 / 32];
            } else {
                const float* vsc = vs + (size_t)tt2 * nps;
                if (j0 < hd) acc0 += pp * (float)vrow[j0] * vsc[(kvh + j0) / 32];
                if (j1 < hd) acc1 += pp * (float)vrow[j1] * vsc[(kvh + j1) / 32];
            }
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (size_t)ttoken * embd + head * hd;
    if (j0 < hd) orow[j0] = acc0 * inv;
    if (j1 < hd) orow[j1] = acc1 * inv;
    (void)cap;
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi); // def below (HMMA section)

// ---- FA2-style query-blocked prefill attention over Q8_0 KV ----
// Block (128 threads) handles 16 query tokens of one head; KV tiles of 128
// positions are staged into shared once and reused across all 16 queries
// (vs the direct kernel's per-token KV re-reads). Online softmax per query:
// running max/sum rescale as tiles stream by. Warp-per-query-group: each
// warp owns 4 queries, lanes split the head_dim (DPTH = HD/32 dims/lane).
template <int HD, bool BF16OUT = false>
__device__ __forceinline__ void attn_fa2_impl(
        const float* __restrict__ q, const int8_t* __restrict__ kc, const float* __restrict__ ks,
        const int8_t* __restrict__ vc, const float* __restrict__ vs, float* __restrict__ out,
        int pos0, int t_count, int group, int kv_dim, float scale, float softcap,
        int swa_window, int qstride) {
    const int DPTH = HD / 32;
    __shared__ uint8_t tile[128][HD + 4];
    __shared__ float sct[128][HD / 32];
    __shared__ float scores[16][128];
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
    for (int base = start0; base <= pos_max; base += 128) {
        // stage K tile + scales (coalesced cooperative load)
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? (uint8_t)kc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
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
            for (int kt = 0; kt < 128; ++kt) {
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
                for (int idx = lane; idx < 128; idx += 32) {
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
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? (uint8_t)vc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos_max) ? vs[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            for (int kt = 0; kt < 128; ++kt) {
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

extern "C" __global__ void attn_fa2_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                  const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                  const float* __restrict__ vs, float* __restrict__ out,
                                                  int pos0, int t_count, int group, int kv_dim,
                                                  float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_impl<128>(q, kc, ks, vc, vs, out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_kernel_q8_256(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                  const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                  const float* __restrict__ vs, float* __restrict__ out,
                                                  int pos0, int t_count, int group, int kv_dim,
                                                  float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_impl<256>(q, kc, ks, vc, vs, out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}

// Query-block variants (QB=32/48, KT=128 fixed): identical per-query
// accumulation/rescale order to attn_fa2_impl (same KV tile size and
// online-softmax sequence per row), only more queries share each staged
// KV tile. Shared: scores[QB][128] + tile[128][HD+4] + sct — QB32/hd128
// fits (~35KB); hd256 QB32 would exceed the 48KB static limit (33KB tile
// + 16KB scores), so QB variants are hd128-only for now.
template <int HD, int QB, bool BF16OUT = false>
__device__ __forceinline__ void attn_fa2_qb_impl(
        const float* __restrict__ q, const int8_t* __restrict__ kc, const float* __restrict__ ks,
        const int8_t* __restrict__ vc, const float* __restrict__ vs, float* __restrict__ out,
        int pos0, int t_count, int group, int kv_dim, float scale, float softcap,
        int swa_window, int qstride) {
    const int DPTH = HD / 32;
    const int QPW = QB / 4;
    __shared__ uint8_t tile[128][HD + 4];
    __shared__ float sct[128][HD / 32];
    __shared__ float scores[QB][128];
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int head = blockIdx.x;
    int t0 = blockIdx.y * QB;
    int kvh = (head / group) * HD;
    int nps = kv_dim / 32;
    int pos_max = pos0 + min(t_count, t0 + QB) - 1;
    if (pos_max < pos0 + t0) return;
    int start0 = 0;
    if (swa_window > 0) {
        int s = pos0 + t0 - swa_window + 1;
        start0 = s > 0 ? s : 0;
    }
    float qcache[QPW][DPTH];
    float acc[QPW][DPTH];
    float m_st[QPW], l_st[QPW];
    #pragma unroll
    for (int qi = 0; qi < QPW; ++qi) {
        int gt = t0 + warp + 4 * qi;
        const float* qr = q + (size_t)gt * qstride + head * HD + lane * DPTH;
        #pragma unroll
        for (int d = 0; d < DPTH; ++d) qcache[qi][d] = (gt < t_count) ? qr[d] : 0.0f;
        #pragma unroll
        for (int d = 0; d < DPTH; ++d) acc[qi][d] = 0.0f;
        m_st[qi] = -1e30f;
        l_st[qi] = 0.0f;
    }
    for (int base = start0; base <= pos_max; base += 128) {
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? (uint8_t)kc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos_max) ? ks[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            int pos_q = pos0 + gt;
            int start_q = (swa_window > 0 && pos_q - swa_window + 1 > 0) ? pos_q - swa_window + 1 : 0;
            float tile_max = -1e30f;
            for (int kt = 0; kt < 128; ++kt) {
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
                        scores[warp * QPW + qi][kt] = ss;
                        if (ss > tile_max) tile_max = ss;
                    }
                } else if (lane == 0) {
                    scores[warp * QPW + qi][kt] = -1e30f;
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
                for (int idx = lane; idx < 128; idx += 32) {
                    float p = expf(scores[warp * QPW + qi][idx] - newm);
                    scores[warp * QPW + qi][idx] = p;
                    psum += p;
                }
                for (int o = 16; o > 0; o >>= 1) psum += __shfl_down_sync(0xffffffffu, psum, o);
                l_st[qi] += __shfl_sync(0xffffffffu, psum, 0);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? (uint8_t)vc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos_max) ? vs[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            for (int kt = 0; kt < 128; ++kt) {
                float p = scores[warp * QPW + qi][kt];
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
    for (int qi = 0; qi < QPW; ++qi) {
        int gt = t0 + warp + 4 * qi;
        if (gt >= t_count) continue;
        float inv = (l_st[qi] > 0.0f) ? 1.0f / l_st[qi] : 0.0f;
        if (BF16OUT) {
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

extern "C" __global__ void attn_fa2_qb32_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                       const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                       const float* __restrict__ vs, float* __restrict__ out,
                                                       int pos0, int t_count, int group, int kv_dim,
                                                       float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_qb_impl<128, 32>(q, kc, ks, vc, vs, out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_qb48_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                       const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                       const float* __restrict__ vs, float* __restrict__ out,
                                                       int pos0, int t_count, int group, int kv_dim,
                                                       float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_qb_impl<128, 48>(q, kc, ks, vc, vs, out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_qb32_bf16_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                            const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                            const float* __restrict__ vs, uint16_t* __restrict__ out,
                                                            int pos0, int t_count, int group, int kv_dim,
                                                            float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_qb_impl<128, 32, true>(q, kc, ks, vc, vs, (float*)out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_qb48_bf16_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                            const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                            const float* __restrict__ vs, uint16_t* __restrict__ out,
                                                            int pos0, int t_count, int group, int kv_dim,
                                                            float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_qb_impl<128, 48, true>(q, kc, ks, vc, vs, (float*)out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}

// ---- Staged (shared-memory tiled) Q8_0 KV attention, head_dim templated ----
// Cooperative coalesced loads of K/V tiles into shared, then scores/accumulate
// from shared. Fixes the uncoalesced strided reads of the direct kernels at
// long positions. Online softmax over 128-position tiles, block 128.
template <int HD>
__device__ __forceinline__ void attn_q8_staged_impl(
        const float* __restrict__ qh, const int8_t* __restrict__ kc, const float* __restrict__ ks,
        const int8_t* __restrict__ vc, const float* __restrict__ vs, float* __restrict__ outh,
        int pos, int group_head_offset, int kv_dim, float scale, int swa_window, float softcap) {
    __shared__ uint8_t tile[128][HD + 4];
    __shared__ float sct[128][HD / 32];
    __shared__ float scores[128];
    __shared__ float red[4];
    int tid = threadIdx.x;
    int kvh = group_head_offset;
    int nps = kv_dim / 32;
    float m = -1e30f, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
    int start0 = (swa_window > 0 && pos - swa_window + 1 > 0) ? pos - swa_window + 1 : 0;
    for (int base = start0; base <= pos; base += 128) {
        // load K tile + scales (coalesced)
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos) ? (uint8_t)kc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos) ? ks[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        // scores from shared K
        if (tid < 128) {
            int tt = base + tid;
            float s = 0.0f;
            if (tt <= pos) {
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
        }
        float tmax = block_reduce_max_128(scores[tid], red);
        float newm = fmaxf(m, tmax);
        float alpha = (m <= -1e29f) ? 0.0f : expf(m - newm);
        acc0 *= alpha; acc1 *= alpha; l *= alpha;
        float p = (base + tid <= pos) ? expf(scores[tid] - newm) : 0.0f;
        scores[tid] = p;
        l += block_reduce_sum_128(p, red);
        m = newm;
        __syncthreads();
        // load V tile into the same buffer (+ scales), coalesced
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos) ? (uint8_t)vc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt <= pos) ? vs[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        for (int tti = 0; tti < 128; ++tti) {
            int tt2 = base + tti;
            if (tt2 > pos) break;
            float pp = scores[tti];
            if (pp == 0.0f) continue;
            if (j0 < HD) acc0 += pp * (float)(int8_t)tile[tti][j0] * sct[tti][j0 / 32];
            if (j1 < HD) acc1 += pp * (float)(int8_t)tile[tti][j1] * sct[tti][j1 / 32];
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    if (j0 < HD) outh[j0] = acc0 * inv;
    if (j1 < HD) outh[j1] = acc1 * inv;
    (void)group_head_offset;
}

extern "C" __global__ void attn_kernel_q8s128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                              const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                              const float* __restrict__ vs, float* __restrict__ out,
                                              int pos, int hd, int group, int kv_dim, int cap, float scale, int swa_window, float softcap) {
    int head = blockIdx.x;
    attn_q8_staged_impl<128>(q + head * hd, kc, ks, vc, vs, out + head * hd, pos, (head / group) * hd, kv_dim, scale, swa_window, softcap);
    (void)cap;
}
// ---- Split-KV decode attention (long-context): partials + combine ----
// Partial impl mirrors the staged kernel but scans only [slice_start,
// slice_end) and stores UNNORMALIZED acc + running (m, l) for the combine.
template <int HD>
__device__ __forceinline__ void attn_split_impl(
        const float* __restrict__ qh, const int8_t* __restrict__ kc, const float* __restrict__ ks,
        const int8_t* __restrict__ vc, const float* __restrict__ vs,
        int slice_start, int slice_end, int group_head_offset, int kv_dim,
        float scale, float softcap, float* __restrict__ part_acc,
        float* __restrict__ part_m, float* __restrict__ part_l) {
    __shared__ uint8_t tile[128][HD + 4];
    __shared__ float sct[128][HD / 32];
    __shared__ float scores[128];
    __shared__ float red[4];
    int tid = threadIdx.x;
    int kvh = group_head_offset;
    int nps = kv_dim / 32;
    float m = -1e30f, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
    for (int base = slice_start; base < slice_end; base += 128) {
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt < slice_end) ? (uint8_t)kc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt < slice_end) ? ks[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        if (tid < 128) {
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
        }
        float tmax = block_reduce_max_128(scores[tid], red);
        float newm = fmaxf(m, tmax);
        float alpha = (m <= -1e29f) ? 0.0f : expf(m - newm);
        acc0 *= alpha; acc1 *= alpha; l *= alpha;
        float p = (base + tid < slice_end) ? expf(scores[tid] - newm) : 0.0f;
        scores[tid] = p;
        l += block_reduce_sum_128(p, red);
        m = newm;
        __syncthreads();
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt < slice_end) ? (uint8_t)vc[(size_t)tt * kv_dim + kvh + j] : 0;
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            sct[tl][c] = (tt < slice_end) ? vs[(size_t)tt * nps + kvh / 32 + c] : 0.0f;
        }
        __syncthreads();
        for (int tti = 0; tti < 128; ++tti) {
            int tt2 = base + tti;
            if (tt2 >= slice_end) break;
            float pp = scores[tti];
            if (pp == 0.0f) continue;
            if (j0 < HD) acc0 += pp * (float)(int8_t)tile[tti][j0] * sct[tti][j0 / 32];
            if (j1 < HD) acc1 += pp * (float)(int8_t)tile[tti][j1] * sct[tti][j1 / 32];
        }
        __syncthreads();
    }
    if (j0 < HD) part_acc[j0] = acc0;
    if (j1 < HD) part_acc[j1] = acc1;
    if (tid == 0) { *part_m = m; *part_l = l; }
}

extern "C" __global__ void attn_split_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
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
    attn_split_impl<128>(q + head * hd, kc, ks, vc, vs, ss, se, (head / group) * hd, kv_dim, scale, softcap,
                         part_acc + (size_t)(head * splits + split) * hd,
                         part_m + (head * splits + split), part_l + (head * splits + split));
    (void)swa_window;
}
extern "C" __global__ void attn_split_kernel_q8_256(const float* __restrict__ q, const int8_t* __restrict__ kc,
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
    attn_split_impl<256>(q + head * hd, kc, ks, vc, vs, ss, se, (head / group) * hd, kv_dim, scale, softcap,
                         part_acc + (size_t)(head * splits + split) * hd,
                         part_m + (head * splits + split), part_l + (head * splits + split));
    (void)swa_window;
}

// Merge split partials: out = sum_s exp(m_s - M) * acc_s / sum_s exp(m_s - M) * l_s.
// (acc_s is already the exp(score-m_s)-weighted V sum; l_s belongs
// only in the denominator — the pre-2026-12-27 version folded l_s
// into the numerator weights too, corrupting every split>1 result.)
extern "C" __global__ void attn_split_combine_kernel(const float* __restrict__ part_acc,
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
            // Numerator weight is exp(m_s - M) only; part_l enters the
            // denominator exclusively (acc_s already sums exp(s-m_s)*v).
            float w = (ms <= -1e29f || M <= -1e29f) ? 0.0f : expf(ms - M);
            coefs[s] = w;
            denom += w * part_l[head * splits + s];
        }
        denom_s = denom;
    }
    __syncthreads();
    float inv = (denom_s > 0.0f) ? 1.0f / denom_s : 0.0f;
    int j0 = tid, j1 = tid + 128;
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float c = coefs[s];
        if (c == 0.0f) continue;
        const float* pa = part_acc + ((size_t)(head * splits + s)) * hd;
        if (j0 < hd) a0 += c * pa[j0];
        if (j1 < hd) a1 += c * pa[j1];
    }
    if (j0 < hd) out[head * hd + j0] = a0 * inv;
    if (j1 < hd) out[head * hd + j1] = a1 * inv;
}

// Warp-per-row int8 GEMV for q8_0/q5_0/q4_0 with Q8_0 activations (__dp4a).
extern "C" __global__ void gemv_int8_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                            const float* __restrict__ ascales, float* __restrict__ y,
                                            int rows, int cols, int ty, int row_bytes) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + row * row_bytes;
    float acc = 0.0f;
    int nb = cols / 32;
    for (int blk = lane; blk < nb; blk += 32) {
        int32_t packed[8];
        float dw;
        if (ty == 8) {
            int base = blk * 34;
            dw = half_at(rp, base);
            const uint8_t* p = rp + base + 2;
            for (int k = 0; k < 8; ++k)
                packed[k] = (int32_t)((uint32_t)p[k * 4] | ((uint32_t)p[k * 4 + 1] << 8) |
                                      ((uint32_t)p[k * 4 + 2] << 16) | ((uint32_t)p[k * 4 + 3] << 24));
        } else if (ty == 6) {
            int base = blk * 22;
            dw = half_at(rp, base);
            uint32_t qh = (uint32_t)rp[base + 2] | ((uint32_t)rp[base + 3] << 8) |
                          ((uint32_t)rp[base + 4] << 16) | ((uint32_t)rp[base + 5] << 24);
            for (int k = 0; k < 8; ++k) packed[k] = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t q = rp[base + 6 + j];
                int lo = (int)(q & 0xF) | (int)(((qh >> j) & 1u) << 4);
                int hi = (int)(q >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
                packed[j / 4] |= (int32_t)(uint32_t)(uint8_t)(lo - 16) << (8 * (j % 4));
                packed[4 + j / 4] |= (int32_t)(uint32_t)(uint8_t)(hi - 16) << (8 * (j % 4));
            }
        } else { // ty == 2 q4_0
            int base = blk * 18;
            dw = half_at(rp, base);
            for (int k = 0; k < 8; ++k) packed[k] = 0;
            for (int j = 0; j < 16; ++j) {
                uint8_t q = rp[base + 2 + j];
                int lo = (int)(q & 0xF) - 8;
                int hi = (int)(q >> 4) - 8;
                packed[j / 4] |= (int32_t)(uint32_t)(uint8_t)(lo) << (8 * (j % 4));
                packed[4 + j / 4] |= (int32_t)(uint32_t)(uint8_t)(hi) << (8 * (j % 4));
            }
        }
        const int32_t* ap = (const int32_t*)(codes + blk * 32);
        int32_t dot = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dot = __dp4a(packed[k], ap[k], dot);
        acc += (float)dot * dw * ascales[blk];
        (void)0;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// Per-head RMSNorm in place (Qwen3 QK-norm): grid (heads, tokens), block 128.
extern "C" __global__ void qknorm_kernel(float* __restrict__ v, const uint8_t* __restrict__ w, int w_ty,
                                         int hd, int stride, float eps) {
    __shared__ float inv_s;
    float* base = v + (size_t)blockIdx.y * stride + blockIdx.x * hd;
    if (threadIdx.x == 0) {
        float ms = 0.0f;
        for (int j = 0; j < hd; ++j) { float x = base[j]; ms += x * x; }
        inv_s = rsqrtf(ms / (float)hd + eps);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        base[j] *= inv_s * dequant_elem(w, w_ty, j);
    }
}

// Warp-per-row Q6_K int8 GEMV: lane strides 32-elem segments (8 per 256-block),
// per-16 scales via split dp4a halves.
extern "C" __global__ void gemv_q6k_int8_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                const float* __restrict__ ascales, float* __restrict__ y,
                                                int rows, int cols, int row_bytes) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + row * row_bytes;
    float acc = 0.0f;
    int nseg = cols / 32;
    for (int seg = lane; seg < nseg; seg += 32) {
        int blk256 = seg / 8, within = seg % 8;
        int chunk = within / 4, seg32 = within % 4;
        int base = blk256 * 210;
        float d = half_at(rp, base + 208);
        const uint8_t* ql = rp + base + chunk * 64;
        const uint8_t* qh = rp + base + 128 + chunk * 32;
        const int8_t* sc = (const int8_t*)(rp + base + 192 + chunk * 8);
        const int32_t* ap = (const int32_t*)(codes + seg * 32);
        // NOTE: 210B blocks are not 4B-aligned (odd block256) — assemble words manually.
        const uint8_t* qlb = ql + (seg32 % 2) * 32;
        int lshift = seg32 * 2;
        int32_t dot_lo = 0, dot_hi = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t qw = (uint32_t)qlb[4 * k] | ((uint32_t)qlb[4 * k + 1] << 8) |
                          ((uint32_t)qlb[4 * k + 2] << 16) | ((uint32_t)qlb[4 * k + 3] << 24);
            uint32_t hw = (uint32_t)qh[4 * k] | ((uint32_t)qh[4 * k + 1] << 8) |
                          ((uint32_t)qh[4 * k + 2] << 16) | ((uint32_t)qh[4 * k + 3] << 24);
            int32_t code = (seg32 < 2) ? (int32_t)(qw & 0x0F0F0F0Fu)
                                       : (int32_t)((qw >> 4) & 0x0F0F0F0Fu);
            code |= (int32_t)(((hw >> lshift) & 0x03030303u) << 4);
            // code bytes are unsigned 0..63; subtract 32 per element via dp4a(0xE0E0E0E0, .)
            if (k < 4) {
                dot_lo = __dp4a(code, ap[k], dot_lo);
                dot_lo = __dp4a((int32_t)0xE0E0E0E0, ap[k], dot_lo);
            } else {
                dot_hi = __dp4a(code, ap[k], dot_hi);
                dot_hi = __dp4a((int32_t)0xE0E0E0E0, ap[k], dot_hi);
            }
        }
        float s0 = d * (float)sc[seg32 * 2];
        float s1 = d * (float)sc[seg32 * 2 + 1];
        acc += ((float)dot_lo * s0 + (float)dot_hi * s1) * ascales[seg];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// Warp-per-row Q4_K int8 GEMV: lane strides 32-elem groups. Value per group:
// dw*nibble - mm, so dot = ascales[seg] * (dw*dp4a(nibbles,codes) - mm*sum(codes)).
extern "C" __global__ void gemv_q4k_int8_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                const float* __restrict__ ascales, float* __restrict__ y,
                                                int rows, int cols, int row_bytes) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + row * row_bytes;
    float acc = 0.0f;
    int nseg = cols / 32;
    for (int seg = lane; seg < nseg; seg += 32) {
        int blk256 = seg / 8, g = seg % 8;
        int chunk = g / 2, half = g % 2;
        int base = blk256 * 144;
        float d = half_at(rp, base), min = half_at(rp, base + 2);
        uint8_t sc, m;
        scale_min_k4(g, rp + base + 4, &sc, &m);
        float dw = d * (float)sc, mm = min * (float)m;
        const uint32_t* qsw = (const uint32_t*)(rp + base + 16 + chunk * 32);
        const int32_t* ap = (const int32_t*)(codes + seg * 32);
        int32_t dot = 0, sum_codes = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t w = qsw[k];
            int32_t nib = (half == 0) ? (int32_t)(w & 0x0F0F0F0Fu)
                                      : (int32_t)((w >> 4) & 0x0F0F0F0Fu);
            dot = __dp4a(nib, ap[k], dot);
            sum_codes = __dp4a((int32_t)0x01010101, ap[k], sum_codes);
        }
        acc += ascales[seg] * (dw * (float)dot - mm * (float)sum_codes);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}


// ---- Embed-only f32-KV batched attention (2026-12-29, feat/cuda-embed-f32kv) ----
// Direct online-softmax over exact f32 K/V buffers of ONE forward call
// (token-major [T][kv_dim]); mirrors attn_batched_kernel_q8's structure
// (128-position tiles, same rescale order) minus Q8 scales. Used only by
// the embedding trunk's skip-head hidden forward, where each call is a
// fresh single-shot sequence (start_pos=0 enforced host-side) so the
// call's own f32 K/V buffers ARE the whole KV history — no persistent
// KV cache needed. Grid (heads, T), block 128; 4 accumulators cover
// hd up to 1024. Generation paths never launch this kernel.
extern "C" __global__ void attn_batched_f32_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                   const float* __restrict__ v, float* __restrict__ out,
                                                   int pos0, int hd, int group, int kv_dim, float scale,
                                                   int qstride, int swa_window, float softcap) {
    __shared__ float scores[128];
    __shared__ float red[4];
    int head = blockIdx.x;
    int ttoken = blockIdx.y;
    int pos = pos0 + ttoken;
    int kvh = (head / group) * hd;
    int tid = threadIdx.x;
    const float* qh = q + (size_t)ttoken * qstride + head * hd;
    float m = -1e30f, l = 0.0f;
    float accs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int start0 = (swa_window > 0 && pos - swa_window + 1 > 0) ? pos - swa_window + 1 : 0;
    // Buffers are local to this call: local index = global pos - pos0.
    int lstart = start0 - pos0;
    if (lstart < 0) lstart = 0;
    for (int base = lstart; base <= ttoken; base += 128) {
        int tt = base + tid;
        if (tt <= ttoken) {
            const float* krow = k + (size_t)tt * kv_dim + kvh;
            float s = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < hd; ++j) s += qh[j] * krow[j];
            { float ss = s * scale; scores[tid] = (softcap > 0.0f) ? softcap * tanhf(ss / softcap) : ss; }
        } else {
            scores[tid] = -1e30f;
        }
        float tmax = block_reduce_max_128(scores[tid], red);
        float newm = fmaxf(m, tmax);
        float alpha = (m <= -1e29f) ? 0.0f : expf(m - newm);
        accs[0] *= alpha; accs[1] *= alpha; accs[2] *= alpha; accs[3] *= alpha; l *= alpha;
        float p = (tt <= ttoken) ? expf(scores[tid] - newm) : 0.0f;
        scores[tid] = p;
        l += block_reduce_sum_128(p, red);
        m = newm;
        __syncthreads();
        for (int tti = 0; tti < 128; ++tti) {
            int tt2 = base + tti;
            if (tt2 > ttoken) break;
            float pp = scores[tti];
            if (pp == 0.0f) continue;
            const float* vrow = v + (size_t)tt2 * kv_dim + kvh;
            for (int jb = 0; jb < hd; jb += 256) {
                int jj0 = jb + tid, jj1 = jb + tid + 128;
                if (jj0 < hd) accs[(jb >> 8) * 2 + 0] += pp * vrow[jj0];
                if (jj1 < hd) accs[(jb >> 8) * 2 + 1] += pp * vrow[jj1];
            }
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (size_t)ttoken * qstride + head * hd;
    for (int jb = 0; jb < hd; jb += 256) {
        int jj0 = jb + tid, jj1 = jb + tid + 128;
        if (jj0 < hd) orow[jj0] = accs[(jb >> 8) * 2 + 0] * inv;
        if (jj1 < hd) orow[jj1] = accs[(jb >> 8) * 2 + 1] * inv;
    }
}

// ---- Embed-only FA2-style query-blocked f32 attention (feat/embed-fa2f32) ----
// Same tiling/online-softmax structure as attn_fa2_impl (Q8) with exact
// f32 K/V tiles staged in shared memory: block (128 threads) handles 16
// query tokens of one head; each KT-position KV tile is read from global
// memory ONCE and reused across all 16 queries (vs the direct f32
// kernel's per-query re-reads — at long T the direct kernel is traffic
// bound: sum(pos) row reads per head). Local coordinates only: buffers
// hold exactly this call's [0,T) rows (host contract start_pos=0).
// KT sized to the 48KB static shared limit at f32 (KT=64 @HD128,
// KT=32 @HD256: ~33KB tile + scores). Embed trunk only; generation
// paths never launch this kernel.
template <int HD, int KT>
__device__ __forceinline__ void attn_fa2_f32_impl(
        const float* __restrict__ q, const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ out,
        int t_count, int group, int kv_dim, float scale, float softcap,
        int swa_window, int qstride) {
    const int DPTH = HD / 32;
    __shared__ float tile[KT][HD + 4];
    __shared__ float scores[16][KT];
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int head = blockIdx.x;
    int t0 = blockIdx.y * 16;
    int kvh = (head / group) * HD;
    int pos_max = min(t_count, t0 + 16) - 1;
    if (pos_max < t0) return;
    int start0 = 0;
    if (swa_window > 0) {
        int s = t0 - swa_window + 1;
        start0 = s > 0 ? s : 0;
    }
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
    for (int base = start0; base <= pos_max; base += KT) {
        // stage K tile (coalesced cooperative load)
        for (int idx = tid; idx < KT * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? k[(size_t)tt * kv_dim + kvh + j] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            int start_q = (swa_window > 0 && gt - swa_window + 1 > 0) ? gt - swa_window + 1 : 0;
            float tile_max = -1e30f;
            for (int kt = 0; kt < KT; ++kt) {
                int tt = base + kt;
                float s = 0.0f;
                if (tt <= gt && tt >= start_q) {
                    #pragma unroll
                    for (int d = 0; d < DPTH; ++d) {
                        int loc = lane * DPTH + d;
                        s += qcache[qi][d] * tile[kt][loc];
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
                for (int idx = lane; idx < KT; idx += 32) {
                    float p = expf(scores[warp * 4 + qi][idx] - newm);
                    scores[warp * 4 + qi][idx] = p;
                    psum += p;
                }
                for (int o = 16; o > 0; o >>= 1) psum += __shfl_down_sync(0xffffffffu, psum, o);
                l_st[qi] += __shfl_sync(0xffffffffu, psum, 0);
            }
        }
        __syncthreads();
        // stage V tile into the same buffer
        for (int idx = tid; idx < KT * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            tile[tl][j] = (tt <= pos_max) ? v[(size_t)tt * kv_dim + kvh + j] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            int gt = t0 + warp + 4 * qi;
            if (gt >= t_count) continue;
            for (int kt = 0; kt < KT; ++kt) {
                float p = scores[warp * 4 + qi][kt];
                if (p == 0.0f) continue;
                #pragma unroll
                for (int d = 0; d < DPTH; ++d) {
                    int loc = lane * DPTH + d;
                    acc[qi][d] += p * tile[kt][loc];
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
        float* orow = out + (size_t)gt * qstride + head * HD + lane * DPTH;
        #pragma unroll
        for (int d = 0; d < DPTH; ++d) orow[d] = acc[qi][d] * inv;
    }
}

extern "C" __global__ void attn_fa2_f32_kernel_128(const float* __restrict__ q, const float* __restrict__ k,
                                                   const float* __restrict__ v, float* __restrict__ out,
                                                   int t_count, int group, int kv_dim,
                                                   float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_f32_impl<128, 64>(q, k, v, out, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_f32_kernel_256(const float* __restrict__ q, const float* __restrict__ k,
                                                   const float* __restrict__ v, float* __restrict__ out,
                                                   int t_count, int group, int kv_dim,
                                                   float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_f32_impl<256, 32>(q, k, v, out, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
