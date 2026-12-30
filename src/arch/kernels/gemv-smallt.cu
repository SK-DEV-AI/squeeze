// gemv-smallt.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- Batched small-T dp4a GEMV for MTP verify (bitwise vs gemv_* token loop) ----
// Warp-per-row, T tokens held in registers (template TT=2..4): the weight
// row is unpacked ONCE and the per-token __dp4a dot products run against
// each token's quantized activations. Per token, the segment order, dp4a
// grouping, float scaling expression, and warp reduction tree are exactly
// gemv_int8_kernel / gemv_q6k_int8_kernel / gemv_q4k_int8_kernel /
// gemv_kernel, so Y[t][r] is bitwise identical to one gemv_* call on
// token t. codes are [T][cols] i8, ascales [T][cols/32] f32 (from
// quantize_q8_batched_kernel, whose math is identical to
// quantize_q8_kernel).

template <int TT>
__device__ __forceinline__ void gemm_batched_int8_impl(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                       const float* __restrict__ ascales, float* __restrict__ y,
                                                       int rows, int cols, int ty, int row_bytes) {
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
            const int32_t* ap = (const int32_t*)(codes + (size_t)tt * cols + blk * 32);
            int32_t dot = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dot = __dp4a(packed[k], ap[k], dot);
            acc[tt] += (float)dot * dw * ascales[(size_t)tt * (cols / 32) + blk];
        }
        (void)0;
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float a = acc[tt];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)tt * rows + row] = a;
    }
}

template <int TT>
__device__ __forceinline__ void gemm_batched_q6k_impl(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                      const float* __restrict__ ascales, float* __restrict__ y,
                                                      int rows, int cols, int row_bytes) {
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
            const int32_t* ap = (const int32_t*)(codes + (size_t)tt * cols + seg * 32);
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
            acc[tt] += ((float)dot_lo * s0 + (float)dot_hi * s1) * ascales[(size_t)tt * (cols / 32) + seg];
        }
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float a = acc[tt];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)tt * rows + row] = a;
    }
}

template <int TT>
__device__ __forceinline__ void gemm_batched_q4k_impl(const uint8_t* __restrict__ w, const int8_t* __restrict__ codes,
                                                      const float* __restrict__ ascales, float* __restrict__ y,
                                                      int rows, int cols, int row_bytes) {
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
            const int32_t* ap = (const int32_t*)(codes + (size_t)tt * cols + seg * 32);
            int32_t dot = 0, sum_codes = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dot = __dp4a((int32_t)nibw[k], ap[k], dot);
                sum_codes = __dp4a((int32_t)0x01010101, ap[k], sum_codes);
            }
            acc[tt] += ascales[(size_t)tt * (cols / 32) + seg] * (dw * (float)dot - mm * (float)sum_codes);
        }
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float a = acc[tt];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)tt * rows + row] = a;
    }
}

template <int TT>
__device__ __forceinline__ void gemm_batched_scalar_impl(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                         float* __restrict__ y, int rows, int cols, int ty,
                                                         int row_bytes) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* rowp = w + r * row_bytes;
    float acc[TT];
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc[tt] = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float wv = dequant_elem(rowp, ty, i);
        #pragma unroll
        for (int tt = 0; tt < TT; ++tt) acc[tt] += wv * x[(size_t)tt * cols + i];
    }
    #pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        float total = block_reduce_sum(acc[tt]);
        if (threadIdx.x == 0) y[(size_t)tt * rows + r] = total;
    }
}

extern "C" __global__ void gemm_batched_int8_t2(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int ty, int row_bytes) { gemm_batched_int8_impl<2>(w, codes, ascales, y, rows, cols, ty, row_bytes); }
extern "C" __global__ void gemm_batched_int8_t3(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int ty, int row_bytes) { gemm_batched_int8_impl<3>(w, codes, ascales, y, rows, cols, ty, row_bytes); }
extern "C" __global__ void gemm_batched_int8_t4(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int ty, int row_bytes) { gemm_batched_int8_impl<4>(w, codes, ascales, y, rows, cols, ty, row_bytes); }
extern "C" __global__ void gemm_batched_q6k_t2(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int row_bytes) { gemm_batched_q6k_impl<2>(w, codes, ascales, y, rows, cols, row_bytes); }
extern "C" __global__ void gemm_batched_q6k_t3(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int row_bytes) { gemm_batched_q6k_impl<3>(w, codes, ascales, y, rows, cols, row_bytes); }
extern "C" __global__ void gemm_batched_q6k_t4(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int row_bytes) { gemm_batched_q6k_impl<4>(w, codes, ascales, y, rows, cols, row_bytes); }
extern "C" __global__ void gemm_batched_q4k_t2(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int row_bytes) { gemm_batched_q4k_impl<2>(w, codes, ascales, y, rows, cols, row_bytes); }
extern "C" __global__ void gemm_batched_q4k_t3(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int row_bytes) { gemm_batched_q4k_impl<3>(w, codes, ascales, y, rows, cols, row_bytes); }
extern "C" __global__ void gemm_batched_q4k_t4(const uint8_t* w, const int8_t* codes, const float* ascales, float* y, int rows, int cols, int row_bytes) { gemm_batched_q4k_impl<4>(w, codes, ascales, y, rows, cols, row_bytes); }

extern "C" __global__ void gemm_batched_scalar_t2(const uint8_t* w, const float* x, float* y, int rows, int cols, int ty, int row_bytes) { gemm_batched_scalar_impl<2>(w, x, y, rows, cols, ty, row_bytes); }
extern "C" __global__ void gemm_batched_scalar_t3(const uint8_t* w, const float* x, float* y, int rows, int cols, int ty, int row_bytes) { gemm_batched_scalar_impl<3>(w, x, y, rows, cols, ty, row_bytes); }
extern "C" __global__ void gemm_batched_scalar_t4(const uint8_t* w, const float* x, float* y, int rows, int cols, int ty, int row_bytes) { gemm_batched_scalar_impl<4>(w, x, y, rows, cols, ty, row_bytes); }

