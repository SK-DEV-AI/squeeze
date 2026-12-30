// moe.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- Grouped-by-expert GEMM for MoE prefill (bitwise vs per-token GEMV) ----
// Warp-per-row; up to 8 tokens (one expert group chunk) in registers via
// idx[] indirect addressing into token-major codes/x. Weight unpack happens
// once per row per chunk; per-token dp4a sequence, scaling expressions and
// warp reductions are verbatim gemv_int8/q6k/q4k/scalar, so Y[g][r] is
// bitwise identical to gemv on token idx[g]. Output is group-major.
template <int TT>
__device__ __forceinline__ void gemm_grouped_int8_impl(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                       const float* __restrict__ ascales, float* __restrict__ y,
                                                       const int* __restrict__ idx,
                                                       int rows, int cols, int ty, int row_bytes, int tn) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + row * row_bytes;
    float acc[TT];
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc[tt] = 0.0f;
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
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
            if (tt >= tn) break;
            int tok = idx[tt];
            const int32_t* ap = (const int32_t*)(codes + (size_t)tok * cols + blk * 32);
            int32_t dot = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot = __dp4a(packed[k], ap[k], dot);
            acc[tt] += (float)dot * dw * ascales[(size_t)tok * (cols / 32) + blk];
        }
        (void)0;
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        if (tt >= tn) break;
        float a = acc[tt];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)tt * rows + row] = a;
    }
}

template <int TT>
__device__ __forceinline__ void gemm_grouped_q6k_impl(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                      const float* __restrict__ ascales, float* __restrict__ y,
                                                      const int* __restrict__ idx,
                                                      int rows, int cols, int row_bytes, int tn) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + row * row_bytes;
    float acc[TT];
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc[tt] = 0.0f;
    int nseg = cols / 32;
    for (int seg = lane; seg < nseg; seg += 32) {
        int blk256 = seg / 8, within = seg % 8;
        int chunk = within / 4, seg32 = within % 4;
        int base = blk256 * 210;
        float d = half_at(rp, base + 208);
        const uint8_t* ql = rp + base + chunk * 64;
        const uint8_t* qh = rp + base + 128 + chunk * 32;
        const int8_t* sc = (const int8_t*)(rp + base + 192 + chunk * 8);
        const uint8_t* qlb = ql + (seg32 % 2) * 32;
        int lshift = seg32 * 2;
        float s0 = d * (float)sc[seg32 * 2];
        float s1 = d * (float)sc[seg32 * 2 + 1];
        uint32_t codew[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t qw = (uint32_t)qlb[4 * k] | ((uint32_t)qlb[4 * k + 1] << 8) |
                          ((uint32_t)qlb[4 * k + 2] << 16) | ((uint32_t)qlb[4 * k + 3] << 24);
            uint32_t hw = (uint32_t)qh[4 * k] | ((uint32_t)qh[4 * k + 1] << 8) |
                          ((uint32_t)qh[4 * k + 2] << 16) | ((uint32_t)qh[4 * k + 3] << 24);
            uint32_t code = (seg32 < 2) ? (qw & 0x0F0F0F0Fu) : ((qw >> 4) & 0x0F0F0F0Fu);
            code |= (((hw >> lshift) & 0x03030303u) << 4);
            codew[k] = code;
        }
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
            if (tt >= tn) break;
            int tok = idx[tt];
            const int32_t* ap = (const int32_t*)(codes + (size_t)tok * cols + seg * 32);
            int32_t dot_lo = 0, dot_hi = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int32_t code = (int32_t)codew[k];
                if (k < 4) {
                    dot_lo = __dp4a(code, ap[k], dot_lo);
                    dot_lo = __dp4a((int32_t)0xE0E0E0E0, ap[k], dot_lo);
                } else {
                    dot_hi = __dp4a(code, ap[k], dot_hi);
                    dot_hi = __dp4a((int32_t)0xE0E0E0E0, ap[k], dot_hi);
                }
            }
            acc[tt] += ((float)dot_lo * s0 + (float)dot_hi * s1) * ascales[(size_t)tok * (cols / 32) + seg];
        }
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        if (tt >= tn) break;
        float a = acc[tt];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)tt * rows + row] = a;
    }
}

template <int TT>
__device__ __forceinline__ void gemm_grouped_q4k_impl(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                      const float* __restrict__ ascales, float* __restrict__ y,
                                                      const int* __restrict__ idx,
                                                      int rows, int cols, int row_bytes, int tn) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + row * row_bytes;
    float acc[TT];
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc[tt] = 0.0f;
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
        uint32_t nibw[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t w = qsw[k];
            nibw[k] = (half == 0) ? (w & 0x0F0F0F0Fu) : ((w >> 4) & 0x0F0F0F0Fu);
        }
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
            if (tt >= tn) break;
            int tok = idx[tt];
            const int32_t* ap = (const int32_t*)(codes + (size_t)tok * cols + seg * 32);
            int32_t dot = 0, sum_codes = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot = __dp4a((int32_t)nibw[k], ap[k], dot);
                sum_codes = __dp4a((int32_t)0x01010101, ap[k], sum_codes);
            }
            acc[tt] += ascales[(size_t)tok * (cols / 32) + seg] * (dw * (float)dot - mm * (float)sum_codes);
        }
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        if (tt >= tn) break;
        float a = acc[tt];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)tt * rows + row] = a;
    }
}

template <int TT>
__device__ __forceinline__ void gemm_grouped_scalar_impl(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                         float* __restrict__ y, const int* __restrict__ idx,
                                                         int rows, int cols, int ty, int row_bytes, int tn) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* rowp = w + r * row_bytes;
    float acc[TT];
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc[tt] = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float wv = dequant_elem(rowp, ty, i);
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
            if (tt >= tn) break;
            acc[tt] += wv * x[(size_t)idx[tt] * cols + i];
        }
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        if (tt >= tn) break;
        float total = block_reduce_sum(acc[tt]);
        if (threadIdx.x == 0) y[(size_t)tt * rows + r] = total;
    }
}

extern "C" __global__ void gemm_grouped_int8_t8(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, const int* idx, int rows, int cols, int ty, int row_bytes, int tn) { gemm_grouped_int8_impl<8>(w, codes, ascales, y, idx, rows, cols, ty, row_bytes, tn); }
extern "C" __global__ void gemm_grouped_q6k_t8(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, const int* idx, int rows, int cols, int row_bytes, int tn) { gemm_grouped_q6k_impl<8>(w, codes, ascales, y, idx, rows, cols, row_bytes, tn); }
extern "C" __global__ void gemm_grouped_q4k_t8(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, const int* idx, int rows, int cols, int row_bytes, int tn) { gemm_grouped_q4k_impl<8>(w, codes, ascales, y, idx, rows, cols, row_bytes, tn); }
extern "C" __global__ void gemm_grouped_scalar_t8(const uint8_t* w, const float* x, float* y, const int* idx, int rows, int cols, int ty, int row_bytes, int tn) { gemm_grouped_scalar_impl<8>(w, x, y, idx, rows, cols, ty, row_bytes, tn); }

// dst[idx[g]*embd + i] = src[g*embd + i] (group-major -> slot-major scatter).
extern "C" __global__ void moe_scatter_copy_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                                   const int* __restrict__ idx, int embd, int g_count) {
    int g = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= g_count || i >= embd) return;
    dst[(size_t)idx[g] * embd + i] = src[(size_t)g * embd + i];
}

// Per-token combine in route order: acc = sum_j w[t][j]*slot[t][j][i] (+ shared).
extern "C" __global__ void moe_combine_kernel(const float* __restrict__ slots, const float* __restrict__ weights,
                                              const float* __restrict__ shared_out, const float* __restrict__ shared_gate,
                                              float* __restrict__ out, int embd, int topk, int use_shared) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= embd) return;
    float a = 0.0f;
    #pragma unroll
    for (int j = 0; j < topk; ++j) {
        a += weights[(size_t)t * topk + j] * slots[((size_t)t * topk + j) * embd + i];
    }
    if (use_shared) a += shared_gate[t] * shared_out[(size_t)t * embd + i];
    out[(size_t)t * embd + i] = a;
}

// ---- MoE device-side router + graph-capturable expert GEMV ----
// Mirrors host `moe_route` (arch/qwen3moe.rs) op-for-op in a single
// thread: gating probs, top-k by repeated argmax (prob desc, ties to
// lowest index — same order as the host sort), renorm, scale. The
// graph variants of the gemv kernels below compute the expert slice
// base in-kernel from a device-resident selection index, so every
// launch descriptor is capture-constant (llama.cpp #12859 analogue).

// Faithful port of host glibc 2.44 expf (__expf_finite, Szabolcs
// Nagy's double-precision exp2f core): same constants (extracted from
// libm.so.6 .rodata), same FMA sequence pinned with __fma_rn, same
// 32-entry 2^(i/32) table reconstruction. Verified BIT-EXACT vs host
// expf over 21.5M inputs (dense[-110,95], dense[-2,2] @2^-20,
// subnormal band, 4M random finite |x|<200, edges; 0 mismatches).
// NOTE: __fmul_rn(double,double) is broken on nvcc/GA107 (maps to a
// float path — measured 1M/1M mismatches); plain double mul is exact
// here (no contraction partner feeds it), __fma_rn(double) is exact.
__device__ __forceinline__ double moe_d_bits(unsigned long long u) {
    return __longlong_as_double((long long)u);
}
__device__ __forceinline__ float moe_expf_host(float x) {
    static const unsigned long long TAB[32] = {
        0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
        0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
        0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
        0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
        0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
        0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
        0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
        0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL};
    unsigned int bits = __float_as_uint(x);
    unsigned int ef = (bits >> 20) & 0x7ffu;
    if (ef > 0x42a) {
        // Host __expf_finite slow path, thresholds from libm .rodata.
        if (bits == 0xff800000u) return 0.0f;               // x == -inf
        if (ef > 0x7f7) return x + x;                       // +inf / NaN
        if (x > 88.72283172607422f) return INFINITY;        // __math_oflowf
        if (x < -103.97207641601562f) return 0.0f;          // __math_uflowf
        if (x < -103.27892303466797f) return (float)exp((double)x); // may-uflow band
        // else host rejoins the fast path — fall through
    }
    const double A = moe_d_bits(0x40471547652b82feULL);  // 32/ln2
    const double B = moe_d_bits(0x4338000000000000ULL);  // 1.5 * 2^52
    const double C1 = moe_d_bits(0x3ebc6af84b912394ULL); // z^3 coeff
    const double C2 = moe_d_bits(0x3f2ebfce50fac4f3ULL); // z^2 coeff
    const double C3 = moe_d_bits(0x3f962e42ff0c52d6ULL); // 1/A = ln2/32
    double xd = (double)x;
    double t = __fma_rn(A, xd, B);
    unsigned long long tb = (unsigned long long)__double_as_longlong(t);
    double y = t - B;
    unsigned int idx = (unsigned int)(tb & 31ull);
    unsigned long long sb = (tb << 47) + TAB[idx];
    double scale = moe_d_bits(sb);
    double z = __fma_rn(A, xd, -y);
    double p = __fma_rn(z, C1, C2);
    double zz = z * z;
    double q = __fma_rn(z, C3, 1.0);
    double r = __fma_rn(p, zz, q);
    double res = r * scale;
    return (float)res;
}

extern "C" __global__ void moe_router_kernel(const float* __restrict__ logits, float* __restrict__ probs,
                                             int* __restrict__ idx_out, float* __restrict__ w_out,
                                             int n, int topk, int gating, float norm_eps, float scale) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (gating == 0) { // Softmax: max-subtract, sequential sum
        float mx = logits[0];
        for (int i = 1; i < n; ++i) mx = fmaxf(mx, logits[i]);
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) { float e = moe_expf_host(logits[i] - mx); probs[i] = e; sum += e; }
        if (sum > 0.0f) { for (int i = 0; i < n; ++i) probs[i] /= sum; }
    } else if (gating == 1) { // Sigmoid
        for (int i = 0; i < n; ++i) {
            float x = logits[i];
            probs[i] = (x >= 0.0f) ? 1.0f / (1.0f + moe_expf_host(-x)) : (moe_expf_host(x) / (1.0f + moe_expf_host(x)));
        }
    } else { // SqrtSoftplus
        for (int i = 0; i < n; ++i) {
            float x = logits[i];
            float sp = (x > 20.0f) ? x : (x < -30.0f) ? moe_expf_host(x) : (float)log((double)(1.0f + moe_expf_host(x)));
            probs[i] = sqrtf(sp);
        }
    }
    for (int j = 0; j < topk; ++j) {
        float best = -INFINITY;
        int bi = 0;
        for (int i = 0; i < n; ++i) {
            if (probs[i] > best) { best = probs[i]; bi = i; }
        }
        idx_out[j] = bi;
        w_out[j] = best;
        probs[bi] = -INFINITY;
    }
    float sum = 0.0f;
    for (int j = 0; j < topk; ++j) sum += w_out[j];
    float denom = (norm_eps > 0.0f) ? (sum + norm_eps) : fmaxf(sum, 6.103515625e-5f);
    for (int j = 0; j < topk; ++j) w_out[j] = w_out[j] / denom * scale;
}

extern "C" __global__ void moe_sigmoid_kernel(float* __restrict__ v) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float x = *v;
    *v = (x >= 0.0f) ? 1.0f / (1.0f + moe_expf_host(-x)) : (moe_expf_host(x) / (1.0f + moe_expf_host(x)));
}

extern "C" __global__ void f32_axpy_dev_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                               const float* __restrict__ w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += (*w) * src[i];
}

extern "C" __global__ void gemv_kernel_graph(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                             float* __restrict__ y, int rows, int cols, int ty, int row_bytes,
                                             const int* __restrict__ expert_sel, long long per_expert_bytes) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* row = w + (size_t)(*expert_sel) * (size_t)per_expert_bytes + r * row_bytes;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += dequant_elem(row, ty, i) * x[i];
    }
    float total = block_reduce_sum(acc);
    if (threadIdx.x == 0) y[r] = total;
}

extern "C" __global__ void gemv_int8_kernel_graph(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                  const float* __restrict__ ascales, float* __restrict__ y,
                                                  int rows, int cols, int ty, int row_bytes,
                                                  const int* __restrict__ expert_sel, long long per_expert_bytes) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + (size_t)(*expert_sel) * (size_t)per_expert_bytes + row * row_bytes;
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

extern "C" __global__ void gemv_q6k_int8_kernel_graph(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                      const float* __restrict__ ascales, float* __restrict__ y,
                                                      int rows, int cols, int row_bytes,
                                                      const int* __restrict__ expert_sel, long long per_expert_bytes) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + (size_t)(*expert_sel) * (size_t)per_expert_bytes + row * row_bytes;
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

extern "C" __global__ void gemv_q4k_int8_kernel_graph(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                      const float* __restrict__ ascales, float* __restrict__ y,
                                                      int rows, int cols, int row_bytes,
                                                      const int* __restrict__ expert_sel, long long per_expert_bytes) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const uint8_t* rp = w + (size_t)(*expert_sel) * (size_t)per_expert_bytes + row * row_bytes;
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
            uint32_t wv = qsw[k];
            int32_t nib = (half == 0) ? (int32_t)(wv & 0x0F0F0F0Fu)
                                      : (int32_t)((wv >> 4) & 0x0F0F0F0Fu);
            dot = __dp4a(nib, ap[k], dot);
            sum_codes = __dp4a((int32_t)0x01010101, ap[k], sum_codes);
        }
        acc += ascales[seg] * (dw * (float)dot - mm * (float)sum_codes);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

