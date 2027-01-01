// gemm.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- Batched prefill kernels ----
// RMSNorm per row: blockIdx.x = row, reads x[row*stride..], writes out[row*stride..]
// (out may be a single-row buffer when grid==1 and row selects the source row).
extern "C" __global__ void rmsnorm_batched_kernel(const float* __restrict__ x, const uint8_t* __restrict__ w, int w_ty,
                                                  float* __restrict__ out, int n, float eps, int stride) {
    __shared__ float ss[8];
    const float* xr = x + (size_t)blockIdx.x * stride;
    float* orow = out + (size_t)blockIdx.x * stride;
    float ms = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i]; ms += v * v; }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float v = ms;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) ss[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ss[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffu, s, o);
        if (lane == 0) ss[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(ss[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = xr[i] * inv * dequant_elem(w, w_ty, i);
    }
}

// Tiled GEMM: Y[t][r] = sum_c W[r][c] * X[t][c]. Block computes 32 rows x 32 tokens,
// looping 32-wide column chunks staged in shared memory (weights dequantised once).
extern "C" __global__ void gemm_tiled_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                             float* __restrict__ y, int rows, int cols, int ty,
                                             int row_bytes, int t_count) {
    // Stride 33 (padded) avoids 32-way shared bank conflicts in the FMA loop:
    // with stride 32 every lane's address bank == cc, serialising the warp.
    __shared__ float ws_tile[32 * 33];
    __shared__ float xs_tile[32 * 33];
    int r0 = blockIdx.x * 32;
    int t0 = blockIdx.y * 32;
    int tid = threadIdx.x;              // 256 threads
    int row_in_tile = tid / 8;          // 0..31
    int tok_sub = tid % 8;              // 0..7, tokens t0+tok_sub+8*m
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int nb = cols / 32;
    for (int blk = 0; blk < nb; ++blk) {
        // stage weight tile [32 rows][32 cols] (dequant once per tile)
        if (ty == 12) {
            // Packed-word staging: thread (rr=tid/8, k=tid%8) loads one qs word
            // (4 elems) for group blk; scale/min computed once per group.
            int rr = tid / 8, k = tid % 8;
            int grow = r0 + rr;
            float dw = 0.0f, mm = 0.0f;
            uint32_t qw = 0;
            if (grow < rows) {
                int g = blk % 8, chunk = g / 2, half = g % 2;
                const uint8_t* rp = w + (size_t)grow * row_bytes + (blk / 8) * 144;
                float d = half_at(rp, 0), mn = half_at(rp, 2);
                uint8_t sc, m;
                scale_min_k4(g, rp + 4, &sc, &m);
                dw = d * (float)sc; mm = mn * (float)m;
                qw = *(const uint32_t*)(rp + 16 + chunk * 32 + 4 * k);
                int sh = half * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    ws_tile[rr * 33 + 4 * k + i] = dw * (float)((qw >> (sh + 8 * i)) & 0xFu) - mm;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) ws_tile[rr * 33 + 4 * k + i] = 0.0f;
            }
            (void)dw; (void)mm; (void)qw;
        } else if (ty == 14) {
            // Packed-word staging (210B blocks unaligned: assemble words manually).
            int rr = tid / 8, k = tid % 8;
            int grow = r0 + rr;
            if (grow < rows) {
                int seg = blk % 8, chunk = seg / 4, seg32 = seg % 4;
                const uint8_t* rp = w + (size_t)grow * row_bytes + (blk / 8) * 210;
                float d = half_at(rp, 208);
                const uint8_t* ql = rp + chunk * 64 + (seg32 % 2) * 32 + 4 * k;
                const uint8_t* qh = rp + 128 + chunk * 32 + 4 * k;
                const int8_t* scb = (const int8_t*)(rp + 192 + chunk * 8);
                float s0 = d * (float)scb[seg32 * 2], s1 = d * (float)scb[seg32 * 2 + 1];
                int lshift = seg32 * 2;
                uint32_t qw = (uint32_t)ql[0] | ((uint32_t)ql[1] << 8) |
                              ((uint32_t)ql[2] << 16) | ((uint32_t)ql[3] << 24);
                uint32_t hw = (uint32_t)qh[0] | ((uint32_t)qh[1] << 8) |
                              ((uint32_t)qh[2] << 16) | ((uint32_t)qh[3] << 24);
                uint32_t codew = ((seg32 < 2) ? (qw & 0x0F0F0F0Fu) : ((qw >> 4) & 0x0F0F0F0Fu)) |
                                 (((hw >> lshift) & 0x03030303u) << 4);
                float s = (k < 4) ? s0 : s1;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    ws_tile[rr * 33 + 4 * k + i] = s * (float)((int)((codew >> (8 * i)) & 0x3Fu) - 32);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) ws_tile[rr * 33 + 4 * k + i] = 0.0f;
            }
        } else if (ty == 6) {
            // Q5_0 packed (BK=32 is one 22B block): thread k takes qs bytes
            // 2k,2k+1 -> lo elems 2k,2k+1 and hi elems 16+2k,16+2k+1.
            int rr = tid / 8, k = tid % 8;
            int grow = r0 + rr;
            if (grow < rows) {
                const uint8_t* rp = w + (size_t)grow * row_bytes + blk * 22;
                float d = half_at(rp, 0);
                uint32_t qh = (uint32_t)rp[2] | ((uint32_t)rp[3] << 8) |
                              ((uint32_t)rp[4] << 16) | ((uint32_t)rp[5] << 24);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t byte = rp[6 + 2 * k + j];
                    int e_lo = 2 * k + j;
                    int lo = (int)(byte & 0xFu) | (int)(((qh >> e_lo) & 1u) << 4);
                    int hi = (int)(byte >> 4) | (int)(((qh >> (16 + e_lo)) & 1u) << 4);
                    ws_tile[rr * 33 + e_lo] = (float)(lo - 16) * d;
                    ws_tile[rr * 33 + 16 + e_lo] = (float)(hi - 16) * d;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    ws_tile[rr * 33 + 2 * k + j] = 0.0f;
                    ws_tile[rr * 33 + 16 + 2 * k + j] = 0.0f;
                }
            }
        } else if (ty == 8) {
            // Q8_0 packed: thread k takes qs word (elems 4k..4k+3).
            int rr = tid / 8, k = tid % 8;
            int grow = r0 + rr;
            if (grow < rows) {
                const uint8_t* rp = w + (size_t)grow * row_bytes + blk * 34;
                float d = half_at(rp, 0);
                const uint8_t* qsb = rp + 2 + 4 * k;
                uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                              ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    ws_tile[rr * 33 + 4 * k + j] = (float)(int8_t)(uint8_t)((qw >> (8 * j)) & 0xFFu) * d;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) ws_tile[rr * 33 + 4 * k + j] = 0.0f;
            }
        } else {
            for (int e = tid; e < 32 * 32; e += 256) {
                int rr = e / 32, cc = e % 32;
                int grow = r0 + rr, gcol = blk * 32 + cc;
                float v = 0.0f;
                if (grow < rows) v = dequant_elem(w + grow * row_bytes, ty, gcol);
                ws_tile[rr * 33 + cc] = v;
            }
        }
        // stage activation tile [32 tokens][32 cols]
        for (int e = tid; e < 32 * 32; e += 256) {
            int tt = e / 32, cc = e % 32;
            int gt = t0 + tt;
            float v = 0.0f;
            if (gt < t_count) v = x[(size_t)gt * cols + blk * 32 + cc];
            xs_tile[tt * 33 + cc] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int cc = 0; cc < 32; ++cc) {
            float wv = ws_tile[row_in_tile * 33 + cc];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m] = fmaf(wv, xs_tile[(tok_sub + 8 * m) * 33 + cc], acc[m]);
            }
        }
        __syncthreads();
    }
    // tail columns (cols % 32) — only if needed (cols are multiples of 32 for quant types;
    // f32/f16 cols could differ): handled by caller guaranteeing cols%32==0 in tiled path.
    int grow = r0 + row_in_tile;
    if (grow < rows) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int gt = t0 + tok_sub + 8 * m;
            if (gt < t_count) y[(size_t)gt * rows + grow] = acc[m];
        }
    }
}

// ---- HMMA (mma.sync m16n8k16 bf16) tiled GEMM ----
// Fragment layout (verified empirically vs CPU matmul):
// lane -> gid=lane/4 (0..7), tig=lane%4 (0..3)
//   A (rows x k16): a0=(gid,2*tig..+1) a1=(gid+8,..) a2=(gid,8+2*tig..) a3=(gid+8,8+..)
//   B (k16 x n8): b0=(k=2*tig,2*tig+1 @ col gid) b1=(k=8+2*tig @ col gid)
//   C: c0=(gid,2*tig) c1=(gid,2*tig+1) c2=(gid+8,2*tig) c3=(gid+8,2*tig+1)
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Block tile BM rows x BN tokens, BK=32. 256 threads = 8 warps (WM x WN).
// Shared tiles hold bf16 pairs (stride 17 padded vs bank conflicts).
template <int BM, int BN>
__device__ __forceinline__ void gemm_stage_tile(int kb, uint32_t* Ws, uint32_t* Xs,
                                                const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                int r0, int t0, int tid, int rows, int cols, int ty,
                                                int row_bytes, int t_count) {
        int cb = kb / 32;
        // --- stage weights -> Ws[rr][pair] bf16 ---
        if (ty == 12) {
            for (int idx = tid; idx < BM * 8; idx += 256) {
                int rr = idx / 8, kw = idx % 8;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0;
                if (grow < rows) {
                    int g = cb % 8, chunk = g / 2, half = g % 2;
                    const uint8_t* rp = w + (size_t)grow * row_bytes + (cb / 8) * 144;
                    float d = half_at(rp, 0), mn = half_at(rp, 2);
                    uint8_t sc, m;
                    scale_min_k4(g, rp + 4, &sc, &m);
                    float dw = d * (float)sc, mm = mn * (float)m;
                    uint32_t qw = *(const uint32_t*)(rp + 16 + chunk * 32 + 4 * kw);
                    int sh = half * 4;
                    float v0 = dw * (float)((qw >> (sh)) & 0xFu) - mm;
                    float v1 = dw * (float)((qw >> (sh + 8)) & 0xFu) - mm;
                    float v2 = dw * (float)((qw >> (sh + 16)) & 0xFu) - mm;
                    float v3 = dw * (float)((qw >> (sh + 24)) & 0xFu) - mm;
                    p0 = pack_bf16_pair(v0, v1);
                    p1 = pack_bf16_pair(v2, v3);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
            }
        } else if (ty == 14) {
            for (int idx = tid; idx < BM * 8; idx += 256) {
                int rr = idx / 8, kw = idx % 8;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0;
                if (grow < rows) {
                    int seg = cb % 8, chunk = seg / 4, seg32 = seg % 4;
                    const uint8_t* rp = w + (size_t)grow * row_bytes + (cb / 8) * 210;
                    float d = half_at(rp, 208);
                    const uint8_t* ql = rp + chunk * 64 + (seg32 % 2) * 32 + 4 * kw;
                    const uint8_t* qh = rp + 128 + chunk * 32 + 4 * kw;
                    const int8_t* scb = (const int8_t*)(rp + 192 + chunk * 8);
                    float s0 = d * (float)scb[seg32 * 2], s1 = d * (float)scb[seg32 * 2 + 1];
                    int lshift = seg32 * 2;
                    uint32_t qw = (uint32_t)ql[0] | ((uint32_t)ql[1] << 8) |
                                  ((uint32_t)ql[2] << 16) | ((uint32_t)ql[3] << 24);
                    uint32_t hw = (uint32_t)qh[0] | ((uint32_t)qh[1] << 8) |
                                  ((uint32_t)qh[2] << 16) | ((uint32_t)qh[3] << 24);
                    uint32_t codew = ((seg32 < 2) ? (qw & 0x0F0F0F0Fu) : ((qw >> 4) & 0x0F0F0F0Fu)) |
                                     (((hw >> lshift) & 0x03030303u) << 4);
                    float s = (kw < 4) ? s0 : s1;
                    float v0 = s * (float)((int)(codew & 0x3Fu) - 32);
                    float v1 = s * (float)((int)((codew >> 8) & 0x3Fu) - 32);
                    float v2 = s * (float)((int)((codew >> 16) & 0x3Fu) - 32);
                    float v3 = s * (float)((int)((codew >> 24) & 0x3Fu) - 32);
                    p0 = pack_bf16_pair(v0, v1);
                    p1 = pack_bf16_pair(v2, v3);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
            }
        } else if (ty == 6) {
            // Q5_0 packed: BK=32 is exactly one 22B block. Thread kw loads
            // qs word (4 bytes = lo elems 4kw..4kw+3 as pairs 2kw,2kw+1 and
            // hi elems 16+4kw.. as pairs 8+2kw, 8+2kw+1); qh bit i -> elem i.
            // Values replicate dequant_elem case 6: (float)(code-16) * d.
            for (int idx = tid; idx < BM * 4; idx += 256) {
                int rr = idx / 4, kw = idx % 4;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if (grow < rows) {
                    const uint8_t* rp = w + (size_t)grow * row_bytes + cb * 22;
                    float d = half_at(rp, 0);
                    uint32_t qh = (uint32_t)rp[2] | ((uint32_t)rp[3] << 8) |
                                  ((uint32_t)rp[4] << 16) | ((uint32_t)rp[5] << 24);
                    const uint8_t* qsb = rp + 6 + 4 * kw;
                    uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                                  ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                    float vlo[4], vhi[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t byte = (qw >> (8 * j)) & 0xFFu;
                        int lo = (int)(byte & 0xFu) | (int)(((qh >> (4 * kw + j)) & 1u) << 4);
                        int hi = (int)(byte >> 4) | (int)(((qh >> (16 + 4 * kw + j)) & 1u) << 4);
                        vlo[j] = (float)(lo - 16) * d;
                        vhi[j] = (float)(hi - 16) * d;
                    }
                    p0 = pack_bf16_pair(vlo[0], vlo[1]);
                    p1 = pack_bf16_pair(vlo[2], vlo[3]);
                    p2 = pack_bf16_pair(vhi[0], vhi[1]);
                    p3 = pack_bf16_pair(vhi[2], vhi[3]);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
                Ws[rr * 20 + 8 + 2 * kw] = p2;
                Ws[rr * 20 + 8 + 2 * kw + 1] = p3;
            }
        } else if (ty == 8) {
            // Q8_0 packed: BK=32 is exactly one 34B block [d][i8*32].
            // Thread kw loads qs word (4 i8s = elems 4kw..4kw+3).
            for (int idx = tid; idx < BM * 8; idx += 256) {
                int rr = idx / 8, kw = idx % 8;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0;
                if (grow < rows) {
                    const uint8_t* rp = w + (size_t)grow * row_bytes + cb * 34;
                    float d = half_at(rp, 0);
                    const uint8_t* qsb = rp + 2 + 4 * kw;
                    uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                                  ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                    float v0 = (float)(int8_t)(uint8_t)(qw & 0xFFu) * d;
                    float v1 = (float)(int8_t)(uint8_t)((qw >> 8) & 0xFFu) * d;
                    float v2 = (float)(int8_t)(uint8_t)((qw >> 16) & 0xFFu) * d;
                    float v3 = (float)(int8_t)(uint8_t)((qw >> 24) & 0xFFu) * d;
                    p0 = pack_bf16_pair(v0, v1);
                    p1 = pack_bf16_pair(v2, v3);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
            }
        } else {
            for (int idx = tid; idx < BM * 16; idx += 256) {
                int rr = idx / 16, pr = idx % 16;
                int grow = r0 + rr;
                uint32_t p = 0;
                if (grow < rows) {
                    const uint8_t* row = w + (size_t)grow * row_bytes;
                    float v0 = dequant_elem(row, ty, kb + 2 * pr);
                    float v1 = dequant_elem(row, ty, kb + 2 * pr + 1);
                    p = pack_bf16_pair(v0, v1);
                }
                Ws[rr * 20 + pr] = p;
            }
        }
        // --- stage activations -> Xs[tt][pair] bf16 ---
        for (int idx = tid; idx < BN * 16; idx += 256) {
            int tt = idx / 16, pr = idx % 16;
            int gt = t0 + tt;
            uint32_t p = 0;
            if (gt < t_count) {
                const float* xr = x + (size_t)gt * cols + kb + 2 * pr;
                p = pack_bf16_pair(xr[0], xr[1]);
            }
            Xs[tt * 17 + pr] = p;
        }
}

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void gemm_mma_impl(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                              float* __restrict__ y, int rows, int cols, int ty,
                                              int row_bytes, int t_count) {
    const int MT = (BM / WM) / 16;
    const int NT = (BN / WN) / 8;
    __shared__ uint32_t Ws[BM * 20]; // stride 20 pairs = 80B: ldmatrix row alignment
    __shared__ uint32_t Xs[BN * 17];
    int r0 = blockIdx.x * BM;
    int t0 = blockIdx.y * BN;
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int gid = lane / 4, tig = lane % 4;
    int warp_m = warp / WN, warp_n = warp % WN;
    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    // Serial staging (double-buffering measured WORSE on SM86: doubled
    // shared memory cuts occupancy more than overlap gains — measured
    // 964 vs ~1058 tok/s @541 tok prefill; kept serial + ldmatrix loads).
    for (int kbase = 0; kbase < cols; kbase += 32) {
        gemm_stage_tile<BM, BN>(kbase, &Ws[0], &Xs[0], w, x, r0, t0, tid, rows, cols, ty, row_bytes, t_count);
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            int kp = kk / 2; // pair offset within BK
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int arow = warp_m * (MT * 16) + mt * 16;
                uint32_t af[4];
                {
                    // ldmatrix.x4 A-fragment (empirically verified mapping vs
                    // CPU matmul): addr = base + (lane&7)*80 + rb*640 + cb*16
                    const uint32_t* aptr = &Ws[arow * 20 + kp];
                    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(aptr);
                    int lrow = lane & 7;
                    int rb = (lane >> 3) & 1, cb = (lane >> 4) & 1;
                    uint32_t addr = saddr + (uint32_t)(lrow * 80 + rb * 640 + cb * 16);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(addr));
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int trow = warp_n * (NT * 8) + nt * 8;
                    uint32_t bf[2];
                    bf[0] = Xs[(trow + gid) * 17 + kp + tig];
                    bf[1] = Xs[(trow + gid) * 17 + kp + 4 + tig];
                    mma_bf16(acc[mt][nt], af, bf);
                }
            }
        }
        __syncthreads();
    }
    // --- store Y[t][r] ---
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int rbase = r0 + warp_m * (MT * 16) + mt * 16;
        int r1 = rbase + gid, r2 = r1 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tbase = t0 + warp_n * (NT * 8) + nt * 8;
            int gt1 = tbase + tig * 2, gt2 = gt1 + 1;
            if (gt1 < t_count) {
                if (r1 < rows) y[(size_t)gt1 * rows + r1] = acc[mt][nt][0];
                if (r2 < rows) y[(size_t)gt1 * rows + r2] = acc[mt][nt][2];
            }
            if (gt2 < t_count) {
                if (r1 < rows) y[(size_t)gt2 * rows + r1] = acc[mt][nt][1];
                if (r2 < rows) y[(size_t)gt2 * rows + r2] = acc[mt][nt][3];
            }
        }
    }
}

extern "C" __global__ void gemm_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                           float* __restrict__ y, int rows, int cols, int ty,
                                           int row_bytes, int t_count) {
    gemm_mma_impl<64, 64, 2, 4>(w, x, y, rows, cols, ty, row_bytes, t_count);
}
extern "C" __global__ void gemm_mma_128x64(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                           float* __restrict__ y, int rows, int cols, int ty,
                                           int row_bytes, int t_count) {
    gemm_mma_impl<128, 64, 2, 4>(w, x, y, rows, cols, ty, row_bytes, t_count);
}
extern "C" __global__ void gemm_mma_64x128(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                           float* __restrict__ y, int rows, int cols, int ty,
                                           int row_bytes, int t_count) {
    gemm_mma_impl<64, 128, 4, 2>(w, x, y, rows, cols, ty, row_bytes, t_count);
}
extern "C" __global__ void gemm_mma_128x128(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                            float* __restrict__ y, int rows, int cols, int ty,
                                            int row_bytes, int t_count) {
    gemm_mma_impl<128, 128, 4, 2>(w, x, y, rows, cols, ty, row_bytes, t_count);
}

// ---- BF16-activation MMA GEMM (prefill staging prototype, env-gated) ----
// Activations are converted f32->bf16 ONCE per GEMM call (f32_to_bf16_kernel)
// instead of once per (row-block, token-block) tile restage, then staged into
// shared with cp.async (16B/thread, bypasses registers; zero-fill for
// out-of-range tokens via src-size 0). Weight staging is identical to
// gemm_mma_impl (same packed-word paths into Ws stride-20), and the bf16
// activation values are bit-identical to the in-tile pack_bf16_pair staging,
// so outputs match the classic path exactly. Xs stride is 20 uint32 (80B
// rows: 16B-aligned cp.async destinations, conflict-free B-fragment reads).
extern "C" __global__ void f32_to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int n) {
    int n4 = n / 4;
    const float4* x4 = (const float4*)x;
    uint2* y2 = (uint2*)y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 v = x4[i];
        uint2 p;
        p.x = pack_bf16_pair(v.x, v.y);
        p.y = pack_bf16_pair(v.z, v.w);
        y2[i] = p;
    }
    // Remainder tail (audit F5): n % 4 elements via scalar stores from
    // block 0 (never a float4 over-read past the source buffer).
    if (blockIdx.x == 0) {
        for (int j = 4 * n4 + (int)threadIdx.x; j < n; j += blockDim.x) {
            y[j] = f32_to_bf16_bits(x[j]);
        }
    }
}

__device__ __forceinline__ void gemm_stage_weights_bf16x(int kb, uint32_t* Ws,
                                                         const uint8_t* __restrict__ w,
                                                         int r0, int tid, int rows, int ty,
                                                         int row_bytes) {
        int cb = kb / 32;
        if (ty == 12) {
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                int rr = idx / 8, kw = idx % 8;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0;
                if (grow < rows) {
                    int g = cb % 8, chunk = g / 2, half = g % 2;
                    const uint8_t* rp = w + (size_t)grow * row_bytes + (cb / 8) * 144;
                    float d = half_at(rp, 0), mn = half_at(rp, 2);
                    uint8_t sc, m;
                    scale_min_k4(g, rp + 4, &sc, &m);
                    float dw = d * (float)sc, mm = mn * (float)m;
                    uint32_t qw = *(const uint32_t*)(rp + 16 + chunk * 32 + 4 * kw);
                    int sh = half * 4;
                    float v0 = dw * (float)((qw >> (sh)) & 0xFu) - mm;
                    float v1 = dw * (float)((qw >> (sh + 8)) & 0xFu) - mm;
                    float v2 = dw * (float)((qw >> (sh + 16)) & 0xFu) - mm;
                    float v3 = dw * (float)((qw >> (sh + 24)) & 0xFu) - mm;
                    p0 = pack_bf16_pair(v0, v1);
                    p1 = pack_bf16_pair(v2, v3);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
            }
        } else if (ty == 14) {
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                int rr = idx / 8, kw = idx % 8;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0;
                if (grow < rows) {
                    int seg = cb % 8, chunk = seg / 4, seg32 = seg % 4;
                    const uint8_t* rp = w + (size_t)grow * row_bytes + (cb / 8) * 210;
                    float d = half_at(rp, 208);
                    const uint8_t* ql = rp + chunk * 64 + (seg32 % 2) * 32 + 4 * kw;
                    const uint8_t* qh = rp + 128 + chunk * 32 + 4 * kw;
                    const int8_t* scb = (const int8_t*)(rp + 192 + chunk * 8);
                    float s0 = d * (float)scb[seg32 * 2], s1 = d * (float)scb[seg32 * 2 + 1];
                    int lshift = seg32 * 2;
                    uint32_t qw = (uint32_t)ql[0] | ((uint32_t)ql[1] << 8) |
                                  ((uint32_t)ql[2] << 16) | ((uint32_t)ql[3] << 24);
                    uint32_t hw = (uint32_t)qh[0] | ((uint32_t)qh[1] << 8) |
                                  ((uint32_t)qh[2] << 16) | ((uint32_t)qh[3] << 24);
                    uint32_t codew = ((seg32 < 2) ? (qw & 0x0F0F0F0Fu) : ((qw >> 4) & 0x0F0F0F0Fu)) |
                                     (((hw >> lshift) & 0x03030303u) << 4);
                    float s = (kw < 4) ? s0 : s1;
                    float v0 = s * (float)((int)(codew & 0x3Fu) - 32);
                    float v1 = s * (float)((int)((codew >> 8) & 0x3Fu) - 32);
                    float v2 = s * (float)((int)((codew >> 16) & 0x3Fu) - 32);
                    float v3 = s * (float)((int)((codew >> 24) & 0x3Fu) - 32);
                    p0 = pack_bf16_pair(v0, v1);
                    p1 = pack_bf16_pair(v2, v3);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
            }
        } else if (ty == 6) {
            // Q5_0 packed (see gemm_stage_tile): word per thread, lo/hi split.
            for (int idx = tid; idx < 64 * 4; idx += 256) {
                int rr = idx / 4, kw = idx % 4;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if (grow < rows) {
                    const uint8_t* rp = w + (size_t)grow * row_bytes + cb * 22;
                    float d = half_at(rp, 0);
                    uint32_t qh = (uint32_t)rp[2] | ((uint32_t)rp[3] << 8) |
                                  ((uint32_t)rp[4] << 16) | ((uint32_t)rp[5] << 24);
                    const uint8_t* qsb = rp + 6 + 4 * kw;
                    uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                                  ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                    float vlo[4], vhi[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t byte = (qw >> (8 * j)) & 0xFFu;
                        int lo = (int)(byte & 0xFu) | (int)(((qh >> (4 * kw + j)) & 1u) << 4);
                        int hi = (int)(byte >> 4) | (int)(((qh >> (16 + 4 * kw + j)) & 1u) << 4);
                        vlo[j] = (float)(lo - 16) * d;
                        vhi[j] = (float)(hi - 16) * d;
                    }
                    p0 = pack_bf16_pair(vlo[0], vlo[1]);
                    p1 = pack_bf16_pair(vlo[2], vlo[3]);
                    p2 = pack_bf16_pair(vhi[0], vhi[1]);
                    p3 = pack_bf16_pair(vhi[2], vhi[3]);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
                Ws[rr * 20 + 8 + 2 * kw] = p2;
                Ws[rr * 20 + 8 + 2 * kw + 1] = p3;
            }
        } else if (ty == 8) {
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                int rr = idx / 8, kw = idx % 8;
                int grow = r0 + rr;
                uint32_t p0 = 0, p1 = 0;
                if (grow < rows) {
                    const uint8_t* rp = w + (size_t)grow * row_bytes + cb * 34;
                    float d = half_at(rp, 0);
                    const uint8_t* qsb = rp + 2 + 4 * kw;
                    uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                                  ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                    float v0 = (float)(int8_t)(uint8_t)(qw & 0xFFu) * d;
                    float v1 = (float)(int8_t)(uint8_t)((qw >> 8) & 0xFFu) * d;
                    float v2 = (float)(int8_t)(uint8_t)((qw >> 16) & 0xFFu) * d;
                    float v3 = (float)(int8_t)(uint8_t)((qw >> 24) & 0xFFu) * d;
                    p0 = pack_bf16_pair(v0, v1);
                    p1 = pack_bf16_pair(v2, v3);
                }
                Ws[rr * 20 + 2 * kw] = p0;
                Ws[rr * 20 + 2 * kw + 1] = p1;
            }
        } else {
            for (int idx = tid; idx < 64 * 16; idx += 256) {
                int rr = idx / 16, pr = idx % 16;
                int grow = r0 + rr;
                uint32_t p = 0;
                if (grow < rows) {
                    const uint8_t* row = w + (size_t)grow * row_bytes;
                    float v0 = dequant_elem(row, ty, kb + 2 * pr);
                    float v1 = dequant_elem(row, ty, kb + 2 * pr + 1);
                    p = pack_bf16_pair(v0, v1);
                }
                Ws[rr * 20 + pr] = p;
            }
        }
}

// ---- Marlin-style permuted Q4_K staging (SQUEEZE_REPACK_MARLIN=1) ----
// Weights uploaded in tile-major block order [tile_m][blk256][row_in_tile]
// with the 144B Q4_K blocks byte-identical (pure permutation, see
// cuda_common::permute_q4k_blocks). Per BK=32 step the 64 rows of the
// (tile_m, blk256) pair are contiguous, so warp loads coalesce, and the
// block header (dw/mm per row) is read once into shared instead of once
// per (row, kw) thread. Nibble math identical to the ty12 packed staging
// above, so bf16 tiles are bit-identical. Fixed BM=64 (wrapper below);
// host eligibility rows%64==0 && cols%256==0 (marlin_q4k_eligible).
__device__ __forceinline__ void gemm_stage_weights_mrpk(int kb, uint32_t* Ws,
                                                        const uint8_t* __restrict__ w,
                                                        int r0, int tid, int rows, int cols) {
        __shared__ float s_dw[64];
        __shared__ float s_mm[64];
        const int cb = kb / 32;
        const int g = cb % 8, chunk = g / 2, half = g % 2;
        const int nblk256 = cols / 256;
        const int tile_base = ((r0 / 64) * nblk256 + cb / 8) * 64;
        if (tid < 64) {
            const uint8_t* rp = w + (size_t)(tile_base + tid) * 144;
            float d = half_at(rp, 0), mn = half_at(rp, 2);
            uint8_t sc, m;
            scale_min_k4(g, rp + 4, &sc, &m);
            s_dw[tid] = d * (float)sc;
            s_mm[tid] = mn * (float)m;
        }
        __syncthreads();
        const int sh = half * 4;
        for (int idx = tid; idx < 64 * 8; idx += 256) {
            int rr = idx / 8, kw = idx % 8;
            uint32_t p0 = 0, p1 = 0;
            if (r0 + rr < rows) {
                const uint8_t* rp = w + (size_t)(tile_base + rr) * 144;
                uint32_t qw = *(const uint32_t*)(rp + 16 + chunk * 32 + 4 * kw);
                float dw = s_dw[rr], mm = s_mm[rr];
                float v0 = dw * (float)((qw >> sh) & 0xFu) - mm;
                float v1 = dw * (float)((qw >> (sh + 8)) & 0xFu) - mm;
                float v2 = dw * (float)((qw >> (sh + 16)) & 0xFu) - mm;
                float v3 = dw * (float)((qw >> (sh + 24)) & 0xFu) - mm;
                p0 = pack_bf16_pair(v0, v1);
                p1 = pack_bf16_pair(v2, v3);
            }
            Ws[rr * 20 + 2 * kw] = p0;
            Ws[rr * 20 + 2 * kw + 1] = p1;
        }
}

template <int BM, int BN, int WM, int WN, int GROUP_M = 0, int PERSIST = 0, int MARLIN = 0>
__device__ __forceinline__ void gemm_mma_bf16x_impl(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                    float* __restrict__ y, int rows, int cols, int ty,
                                                    int row_bytes, int t_count) {
    const int MT = (BM / WM) / 16;
    const int NT = (BN / WN) / 8;
    __shared__ uint32_t Ws[BM * 20];
    __shared__ uint32_t Xs[BN * 20];
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int gid = lane / 4, tig = lane % 4;
    int warp_m = warp / WN, warp_n = warp % WN;
    const int tiles_m_all = (rows + BM - 1) / BM;
    const int tiles_n_all = (t_count + BN - 1) / BN;
    // PERSIST: static strided tile loop over a 1D grid (host launches only
    // the resident block count; each block strides tiles in classic
    // row-major order). GROUP_M: single swizzled tile per block (below).
    // Neither: classic 2D grid, one tile per block.
    for (int tile_iter = 0; ; ++tile_iter) {
    int r0, t0;
    if (PERSIST) {
        const int lin = (int)blockIdx.x + tile_iter * (int)gridDim.x;
        if (lin >= tiles_m_all * tiles_n_all) break;
        r0 = (lin % tiles_m_all) * BM;
        t0 = (lin / tiles_m_all) * BN;
    } else if (GROUP_M > 0) {
        // Grouped (swizzled) tile scheduling: 1D grid, tiles ordered by
        // supergroups of GROUP_M row-tiles sweeping all token-tiles, so a
        // group's weight tiles stay L2-resident across token blocks
        // (CUTLASS grouped scheduling). Per-tile math unchanged.
        const int tiles_m = (rows + BM - 1) / BM;
        const int tiles_n = (t_count + BN - 1) / BN;
        const int linear = blockIdx.x;
        const int group_tiles = GROUP_M * tiles_n;
        const int group_id = linear / group_tiles;
        const int first_m = group_id * GROUP_M;
        const int group_size_m = min(tiles_m - first_m, GROUP_M);
        const int in_group = linear % group_tiles;
        const int tile_m = first_m + (in_group % group_size_m);
        const int tile_n = in_group / group_size_m;
        r0 = tile_m * BM;
        t0 = tile_n * BN;
    } else {
        r0 = blockIdx.x * BM;
        t0 = blockIdx.y * BN;
    }
    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    // Single-buffer cp.async (double-buffered Xs measured SLOWER here,
    // 1.14x vs 1.28x @541: doubled shared cuts occupancy — STATUS lesson).
    // Act copies are issued first so they fly during weight staging.
    for (int kbase = 0; kbase < cols; kbase += 32) {
        for (int idx = tid; idx < BN * 4; idx += 256) {
            int tt = idx / 4, ch = idx % 4;
            int gt = t0 + tt;
            const uint16_t* srcp = xb + (size_t)(gt < t_count ? gt : 0) * cols + kbase + ch * 8;
            uint32_t saddr = (uint32_t)__cvta_generic_to_shared(&Xs[tt * 20 + ch * 4]);
            int bytes = (gt < t_count) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(saddr), "l"((const void*)srcp), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        if (MARLIN) {
            // w points at the permuted (tile-major) Q4_K upload; ty/row_bytes
            // are unused on this branch (host dispatch guarantees ty==12).
            gemm_stage_weights_mrpk(kbase, &Ws[0], w, r0, tid, rows, cols);
        } else {
            gemm_stage_weights_bf16x(kbase, &Ws[0], w, r0, tid, rows, ty, row_bytes);
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            int kp = kk / 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int arow = warp_m * (MT * 16) + mt * 16;
                uint32_t af[4];
                {
                    const uint32_t* aptr = &Ws[arow * 20 + kp];
                    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(aptr);
                    int lrow = lane & 7;
                    int rb = (lane >> 3) & 1, cb = (lane >> 4) & 1;
                    uint32_t addr = saddr + (uint32_t)(lrow * 80 + rb * 640 + cb * 16);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(addr));
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int trow = warp_n * (NT * 8) + nt * 8;
                    uint32_t bf[2];
                    bf[0] = Xs[(trow + gid) * 20 + kp + tig];
                    bf[1] = Xs[(trow + gid) * 20 + kp + 4 + tig];
                    mma_bf16(acc[mt][nt], af, bf);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int rbase = r0 + warp_m * (MT * 16) + mt * 16;
        int r1 = rbase + gid, r2 = r1 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tbase = t0 + warp_n * (NT * 8) + nt * 8;
            int gt1 = tbase + tig * 2, gt2 = gt1 + 1;
            if (gt1 < t_count) {
                if (r1 < rows) y[(size_t)gt1 * rows + r1] = acc[mt][nt][0];
                if (r2 < rows) y[(size_t)gt1 * rows + r2] = acc[mt][nt][2];
            }
            if (gt2 < t_count) {
                if (r1 < rows) y[(size_t)gt2 * rows + r1] = acc[mt][nt][1];
                if (r2 < rows) y[(size_t)gt2 * rows + r2] = acc[mt][nt][3];
            }
        }
    }
    if (!PERSIST) break;
    } // tile loop
}

extern "C" __global__ void gemm_mma_bf16x_64x128(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                 float* __restrict__ y, int rows, int cols, int ty,
                                                 int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 128, 4, 2>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}
extern "C" __global__ void gemm_mma_bf16x_64x128swz8(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                    float* __restrict__ y, int rows, int cols, int ty,
                                                    int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 128, 4, 2, 8>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}
extern "C" __global__ void gemm_mma_bf16x_64x128swz16(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                     float* __restrict__ y, int rows, int cols, int ty,
                                                     int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 128, 4, 2, 16>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}
// Persistent static tile-scheduler variant: host launches a fixed resident
// block count (1D grid); each block strides over output tiles.
extern "C" __global__ void gemm_mma_bf16x_64x128persist(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                       float* __restrict__ y, int rows, int cols, int ty,
                                                       int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 128, 4, 2, 0, 1>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}

// ---- Q4_K offline repack (prototype, env-gated) ----
// repack_q4k_kernel expands one Q4_K tensor into (a) codes: u8 nibble
// values [rows][cols] (lossless: nibble extraction identical to
// dequant_elem case 12 indexing), and (b) scales: f32 pairs {dw, mm} per
// 32-group [rows][cols/32][2] precomputed with the same f32 muls the
// packed staging path uses. Staging then becomes cp.async byte copies +
// convert-from-shared, with v = dw*(float)byte - mm — the same expression
// as packed staging, so bf16 tiles are bitwise-identical.
extern "C" __global__ void repack_q4k_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ codes,
                                             float* __restrict__ scales, int rows, int cols, int row_bytes) {
    const int nblk = cols / 256;
    const int row = blockIdx.x / nblk;
    const int blk = blockIdx.x % nblk;
    if (row >= rows) return;
    const uint8_t* rp = w + (size_t)row * row_bytes + blk * 144;
    const int e = threadIdx.x; // 0..255 within the 256-block
    const int group2 = e / 64, local = e % 64;
    uint8_t q = rp[16 + group2 * 32 + (local & 31)];
    int nib = (local < 32) ? (q & 0xF) : (q >> 4);
    codes[(size_t)row * cols + blk * 256 + e] = (uint8_t)nib;
    if (e < 8) {
        float d = half_at(rp, 0), mn = half_at(rp, 2);
        uint8_t sc, m;
        scale_min_k4(e, rp + 4, &sc, &m);
        float* sp = scales + ((size_t)row * (cols / 32) + blk * 8 + e) * 2;
        sp[0] = d * (float)sc;
        sp[1] = mn * (float)m;
    }
}

// bf16x GEMM staging from repacked Q4_K codes: weights arrive via cp.async
// byte tiles into shared, then a convert loop writes the bf16 Ws tile
// (same values as gemm_stage_weights_bf16x ty12 packed path).
template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void gemm_mma_bf16xrpk_impl(const uint8_t* __restrict__ codes,
                                                       const float* __restrict__ scales,
                                                       const uint16_t* __restrict__ xb,
                                                       float* __restrict__ y, int rows, int cols, int t_count) {
    const int MT = (BM / WM) / 16;
    const int NT = (BN / WN) / 8;
    __shared__ uint32_t Ws[BM * 20];
    __shared__ uint32_t Xs[BN * 20];
    __align__(16) __shared__ uint8_t Bc[BM * 32];
    int r0 = blockIdx.x * BM;
    int t0 = blockIdx.y * BN;
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int gid = lane / 4, tig = lane % 4;
    int warp_m = warp / WN, warp_n = warp % WN;
    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    for (int kbase = 0; kbase < cols; kbase += 32) {
        for (int idx = tid; idx < BN * 4; idx += 256) {
            int tt = idx / 4, ch = idx % 4;
            int gt = t0 + tt;
            const uint16_t* srcp = xb + (size_t)(gt < t_count ? gt : 0) * cols + kbase + ch * 8;
            uint32_t saddr = (uint32_t)__cvta_generic_to_shared(&Xs[tt * 20 + ch * 4]);
            int bytes = (gt < t_count) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(saddr), "l"((const void*)srcp), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        for (int idx = tid; idx < BM * 2; idx += 256) {
            int rr = idx / 2, half = idx % 2;
            int grow = r0 + rr;
            const uint8_t* srcp = codes + (size_t)(grow < rows ? grow : 0) * cols + kbase + half * 16;
            uint32_t saddr = (uint32_t)__cvta_generic_to_shared(&Bc[rr * 32 + half * 16]);
            int bytes = (grow < rows) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(saddr), "l"((const void*)srcp), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        // convert Bc bytes -> Ws bf16 pairs (same expressions as packed staging)
        for (int idx = tid; idx < BM * 16; idx += 256) {
            int rr = idx / 16, pr = idx % 16;
            int grow = r0 + rr;
            float dw = 0.0f, mm = 0.0f;
            if (grow < rows) {
                const float* sp = scales + ((size_t)grow * (cols / 32) + kbase / 32) * 2;
                dw = sp[0];
                mm = sp[1];
            }
            float v0 = dw * (float)Bc[rr * 32 + 2 * pr] - mm;
            float v1 = dw * (float)Bc[rr * 32 + 2 * pr + 1] - mm;
            Ws[rr * 20 + pr] = pack_bf16_pair(v0, v1);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            int kp = kk / 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int arow = warp_m * (MT * 16) + mt * 16;
                uint32_t af[4];
                {
                    const uint32_t* aptr = &Ws[arow * 20 + kp];
                    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(aptr);
                    int lrow = lane & 7;
                    int rb = (lane >> 3) & 1, cb = (lane >> 4) & 1;
                    uint32_t addr = saddr + (uint32_t)(lrow * 80 + rb * 640 + cb * 16);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(addr));
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int trow = warp_n * (NT * 8) + nt * 8;
                    uint32_t bf[2];
                    bf[0] = Xs[(trow + gid) * 20 + kp + tig];
                    bf[1] = Xs[(trow + gid) * 20 + kp + 4 + tig];
                    mma_bf16(acc[mt][nt], af, bf);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int rbase = r0 + warp_m * (MT * 16) + mt * 16;
        int r1 = rbase + gid, r2 = r1 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tbase = t0 + warp_n * (NT * 8) + nt * 8;
            int gt1 = tbase + tig * 2, gt2 = gt1 + 1;
            if (gt1 < t_count) {
                if (r1 < rows) y[(size_t)gt1 * rows + r1] = acc[mt][nt][0];
                if (r2 < rows) y[(size_t)gt1 * rows + r2] = acc[mt][nt][2];
            }
            if (gt2 < t_count) {
                if (r1 < rows) y[(size_t)gt2 * rows + r1] = acc[mt][nt][1];
                if (r2 < rows) y[(size_t)gt2 * rows + r2] = acc[mt][nt][3];
            }
        }
    }
}

extern "C" __global__ void gemm_mma_bf16x_64x128rpk(const uint8_t* __restrict__ codes,
                                                   const float* __restrict__ scales,
                                                   const uint16_t* __restrict__ xb,
                                                   float* __restrict__ y, int rows, int cols, int t_count) {
    gemm_mma_bf16xrpk_impl<64, 128, 4, 2>(codes, scales, xb, y, rows, cols, t_count);
}

// Marlin-permuted variant: same signature as gemm_mma_bf16x_64x128, but w
// points at the tile-major permuted upload (ty/row_bytes ignored inside).
extern "C" __global__ void gemm_mma_bf16x_64x128mrpk(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                     float* __restrict__ y, int rows, int cols, int ty,
                                                     int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 128, 4, 2, 0, 0, 1>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}

// BN=256 variants (weight tiles restaged ceil(T/256) times instead of
// ceil(T/128) at the same BM=64). Same impl template; only the warp tiling
// differs (acc registers/thread identical: 64 floats). Xs shared grows to
// 256*20*4 = 20KB (+5KB Ws).
extern "C" __global__ void gemm_mma_bf16x_64x256(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                 float* __restrict__ y, int rows, int cols, int ty,
                                                 int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 256, 4, 2>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}
extern "C" __global__ void gemm_mma_bf16x_64x256w2(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                   float* __restrict__ y, int rows, int cols, int ty,
                                                   int row_bytes, int t_count) {
    gemm_mma_bf16x_impl<64, 256, 2, 4>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}

// BK=64 staging variant: stage 64 cols per barrier round (halves barrier
// count vs BK=32), stride 36 pairs (144B rows; 16B-aligned cp.async dests,
// ldmatrix row stride rederived for 144B). Shared grows (Ws 9KB + Xs 18KB
// at 64x128) — occupancy cost is the known risk (iter-1 double-buffer
// lesson); measured before any adoption consideration.
__device__ __forceinline__ void gemm_stage_weights_bf16x_bk64(int kb, uint32_t* Ws,
                                                              const uint8_t* __restrict__ w,
                                                              int r0, int tid, int rows, int ty,
                                                              int row_bytes) {
        if (ty == 12) {
            for (int sub = 0; sub < 2; ++sub) {
                int cb = (kb + sub * 32) / 32;
                for (int idx = tid; idx < 64 * 8; idx += 256) {
                    int rr = idx / 8, kw = idx % 8;
                    int grow = r0 + rr;
                    uint32_t p0 = 0, p1 = 0;
                    if (grow < rows) {
                        int g = cb % 8, chunk = g / 2, half = g % 2;
                        const uint8_t* rp = w + (size_t)grow * row_bytes + (cb / 8) * 144;
                        float d = half_at(rp, 0), mn = half_at(rp, 2);
                        uint8_t sc, m;
                        scale_min_k4(g, rp + 4, &sc, &m);
                        float dw = d * (float)sc, mm = mn * (float)m;
                        uint32_t qw = *(const uint32_t*)(rp + 16 + chunk * 32 + 4 * kw);
                        int sh = half * 4;
                        float v0 = dw * (float)((qw >> (sh)) & 0xFu) - mm;
                        float v1 = dw * (float)((qw >> (sh + 8)) & 0xFu) - mm;
                        float v2 = dw * (float)((qw >> (sh + 16)) & 0xFu) - mm;
                        float v3 = dw * (float)((qw >> (sh + 24)) & 0xFu) - mm;
                        p0 = pack_bf16_pair(v0, v1);
                        p1 = pack_bf16_pair(v2, v3);
                    }
                    Ws[rr * 36 + sub * 16 + 2 * kw] = p0;
                    Ws[rr * 36 + sub * 16 + 2 * kw + 1] = p1;
                }
            }
        } else if (ty == 14) {
            for (int sub = 0; sub < 2; ++sub) {
                int cb = (kb + sub * 32) / 32;
                for (int idx = tid; idx < 64 * 8; idx += 256) {
                    int rr = idx / 8, kw = idx % 8;
                    int grow = r0 + rr;
                    uint32_t p0 = 0, p1 = 0;
                    if (grow < rows) {
                        int seg = cb % 8, chunk = seg / 4, seg32 = seg % 4;
                        const uint8_t* rp = w + (size_t)grow * row_bytes + (cb / 8) * 210;
                        float d = half_at(rp, 208);
                        const uint8_t* ql = rp + chunk * 64 + (seg32 % 2) * 32 + 4 * kw;
                        const uint8_t* qh = rp + 128 + chunk * 32 + 4 * kw;
                        const int8_t* scb = (const int8_t*)(rp + 192 + chunk * 8);
                        float s0 = d * (float)scb[seg32 * 2], s1 = d * (float)scb[seg32 * 2 + 1];
                        int lshift = seg32 * 2;
                        uint32_t qw = (uint32_t)ql[0] | ((uint32_t)ql[1] << 8) |
                                      ((uint32_t)ql[2] << 16) | ((uint32_t)ql[3] << 24);
                        uint32_t hw = (uint32_t)qh[0] | ((uint32_t)qh[1] << 8) |
                                      ((uint32_t)qh[2] << 16) | ((uint32_t)qh[3] << 24);
                        uint32_t codew = ((seg32 < 2) ? (qw & 0x0F0F0F0Fu) : ((qw >> 4) & 0x0F0F0F0Fu)) |
                                         (((hw >> lshift) & 0x03030303u) << 4);
                        float s = (kw < 4) ? s0 : s1;
                        float v0 = s * (float)((int)(codew & 0x3Fu) - 32);
                        float v1 = s * (float)((int)((codew >> 8) & 0x3Fu) - 32);
                        float v2 = s * (float)((int)((codew >> 16) & 0x3Fu) - 32);
                        float v3 = s * (float)((int)((codew >> 24) & 0x3Fu) - 32);
                        p0 = pack_bf16_pair(v0, v1);
                        p1 = pack_bf16_pair(v2, v3);
                    }
                    Ws[rr * 36 + sub * 16 + 2 * kw] = p0;
                    Ws[rr * 36 + sub * 16 + 2 * kw + 1] = p1;
                }
            }
        } else if (ty == 6) {
            for (int sub = 0; sub < 2; ++sub) {
                int cb = (kb + sub * 32) / 32;
                for (int idx = tid; idx < 64 * 4; idx += 256) {
                    int rr = idx / 4, kw = idx % 4;
                    int grow = r0 + rr;
                    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                    if (grow < rows) {
                        const uint8_t* rp = w + (size_t)grow * row_bytes + cb * 22;
                        float d = half_at(rp, 0);
                        uint32_t qh = (uint32_t)rp[2] | ((uint32_t)rp[3] << 8) |
                                      ((uint32_t)rp[4] << 16) | ((uint32_t)rp[5] << 24);
                        const uint8_t* qsb = rp + 6 + 4 * kw;
                        uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                                      ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                        float vlo[4], vhi[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t byte = (qw >> (8 * j)) & 0xFFu;
                            int lo = (int)(byte & 0xFu) | (int)(((qh >> (4 * kw + j)) & 1u) << 4);
                            int hi = (int)(byte >> 4) | (int)(((qh >> (16 + 4 * kw + j)) & 1u) << 4);
                            vlo[j] = (float)(lo - 16) * d;
                            vhi[j] = (float)(hi - 16) * d;
                        }
                        p0 = pack_bf16_pair(vlo[0], vlo[1]);
                        p1 = pack_bf16_pair(vlo[2], vlo[3]);
                        p2 = pack_bf16_pair(vhi[0], vhi[1]);
                        p3 = pack_bf16_pair(vhi[2], vhi[3]);
                    }
                    Ws[rr * 36 + sub * 16 + 2 * kw] = p0;
                    Ws[rr * 36 + sub * 16 + 2 * kw + 1] = p1;
                    Ws[rr * 36 + sub * 16 + 8 + 2 * kw] = p2;
                    Ws[rr * 36 + sub * 16 + 8 + 2 * kw + 1] = p3;
                }
            }
        } else if (ty == 8) {
            for (int sub = 0; sub < 2; ++sub) {
                int cb = (kb + sub * 32) / 32;
                for (int idx = tid; idx < 64 * 8; idx += 256) {
                    int rr = idx / 8, kw = idx % 8;
                    int grow = r0 + rr;
                    uint32_t p0 = 0, p1 = 0;
                    if (grow < rows) {
                        const uint8_t* rp = w + (size_t)grow * row_bytes + cb * 34;
                        float d = half_at(rp, 0);
                        const uint8_t* qsb = rp + 2 + 4 * kw;
                        uint32_t qw = (uint32_t)qsb[0] | ((uint32_t)qsb[1] << 8) |
                                      ((uint32_t)qsb[2] << 16) | ((uint32_t)qsb[3] << 24);
                        float v0 = (float)(int8_t)(uint8_t)(qw & 0xFFu) * d;
                        float v1 = (float)(int8_t)(uint8_t)((qw >> 8) & 0xFFu) * d;
                        float v2 = (float)(int8_t)(uint8_t)((qw >> 16) & 0xFFu) * d;
                        float v3 = (float)(int8_t)(uint8_t)((qw >> 24) & 0xFFu) * d;
                        p0 = pack_bf16_pair(v0, v1);
                        p1 = pack_bf16_pair(v2, v3);
                    }
                    Ws[rr * 36 + sub * 16 + 2 * kw] = p0;
                    Ws[rr * 36 + sub * 16 + 2 * kw + 1] = p1;
                }
            }
        } else {
            for (int idx = tid; idx < 64 * 32; idx += 256) {
                int rr = idx / 32, pr = idx % 32;
                int grow = r0 + rr;
                uint32_t p = 0;
                if (grow < rows) {
                    const uint8_t* row = w + (size_t)grow * row_bytes;
                    float v0 = dequant_elem(row, ty, kb + 2 * pr);
                    float v1 = dequant_elem(row, ty, kb + 2 * pr + 1);
                    p = pack_bf16_pair(v0, v1);
                }
                Ws[rr * 36 + pr] = p;
            }
        }
}

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void gemm_mma_bf16x_bk64_impl(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                          float* __restrict__ y, int rows, int cols, int ty,
                                                          int row_bytes, int t_count) {
    const int MT = (BM / WM) / 16;
    const int NT = (BN / WN) / 8;
    __shared__ uint32_t Ws[BM * 36];
    __shared__ uint32_t Xs[BN * 36];
    int r0 = blockIdx.x * BM;
    int t0 = blockIdx.y * BN;
    int tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int gid = lane / 4, tig = lane % 4;
    int warp_m = warp / WN, warp_n = warp % WN;
    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.0f;

    for (int kbase = 0; kbase < cols; kbase += 64) {
        for (int idx = tid; idx < BN * 8; idx += 256) {
            int tt = idx / 8, ch = idx % 8;
            int gt = t0 + tt;
            const uint16_t* srcp = xb + (size_t)(gt < t_count ? gt : 0) * cols + kbase + ch * 8;
            uint32_t saddr = (uint32_t)__cvta_generic_to_shared(&Xs[tt * 36 + ch * 4]);
            int bytes = (gt < t_count) ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(saddr), "l"((const void*)srcp), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;\n");
        gemm_stage_weights_bf16x_bk64(kbase, &Ws[0], w, r0, tid, rows, ty, row_bytes);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int kp = kk / 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int arow = warp_m * (MT * 16) + mt * 16;
                uint32_t af[4];
                {
                    const uint32_t* aptr = &Ws[arow * 36 + kp];
                    uint32_t saddr = (uint32_t)__cvta_generic_to_shared(aptr);
                    int lrow = lane & 7;
                    int rb = (lane >> 3) & 1, cb = (lane >> 4) & 1;
                    uint32_t addr = saddr + (uint32_t)(lrow * 144 + rb * 1152 + cb * 16);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(addr));
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    int trow = warp_n * (NT * 8) + nt * 8;
                    uint32_t bf[2];
                    bf[0] = Xs[(trow + gid) * 36 + kp + tig];
                    bf[1] = Xs[(trow + gid) * 36 + kp + 4 + tig];
                    mma_bf16(acc[mt][nt], af, bf);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int rbase = r0 + warp_m * (MT * 16) + mt * 16;
        int r1 = rbase + gid, r2 = r1 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int tbase = t0 + warp_n * (NT * 8) + nt * 8;
            int gt1 = tbase + tig * 2, gt2 = gt1 + 1;
            if (gt1 < t_count) {
                if (r1 < rows) y[(size_t)gt1 * rows + r1] = acc[mt][nt][0];
                if (r2 < rows) y[(size_t)gt1 * rows + r2] = acc[mt][nt][2];
            }
            if (gt2 < t_count) {
                if (r1 < rows) y[(size_t)gt2 * rows + r1] = acc[mt][nt][1];
                if (r2 < rows) y[(size_t)gt2 * rows + r2] = acc[mt][nt][3];
            }
        }
    }
}

extern "C" __global__ void gemm_mma_bf16x_64x128k64(const uint8_t* __restrict__ w, const uint16_t* __restrict__ xb,
                                                    float* __restrict__ y, int rows, int cols, int ty,
                                                    int row_bytes, int t_count) {
    gemm_mma_bf16x_bk64_impl<64, 128, 4, 2>(w, xb, y, rows, cols, ty, row_bytes, t_count);
}

// ---- Fused producer kernels for the bf16-activation GEMM path ----
// Identical math to the f32 producers; the only change is the store rounds
// to bf16 via pack_bf16_pair (same rounding as f32_to_bf16_kernel), so the
// bf16 GEMM inputs are bit-identical to convert-then-GEMM.
extern "C" __global__ void rmsnorm_batched_bf16_kernel(const float* __restrict__ x, const uint8_t* __restrict__ w, int w_ty,
                                                       uint16_t* __restrict__ out, int n, float eps, int stride) {
    __shared__ float ss[8];
    const float* xr = x + (size_t)blockIdx.x * stride;
    float ms = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = xr[i]; ms += v * v; }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float v = ms;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) ss[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? ss[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffu, s, o);
        if (lane == 0) ss[0] = s;
    }
    __syncthreads();
    float inv = rsqrtf(ss[0] / (float)n + eps);
    uint32_t* orow2 = (uint32_t*)(out + (size_t)blockIdx.x * stride);
    // Odd-n tail (audit F5): bound (n+1)/2 with guarded second element.
    for (int i2 = threadIdx.x; i2 < (n + 1) / 2; i2 += blockDim.x) {
        int i = 2 * i2;
        float v0 = xr[i] * inv * dequant_elem(w, w_ty, i);
        if (i + 1 < n) {
            float v1 = xr[i + 1] * inv * dequant_elem(w, w_ty, i + 1);
            orow2[i2] = pack_bf16_pair(v0, v1);
        } else {
            ((uint16_t*)orow2)[i] = f32_to_bf16_bits(v0);
        }
    }
}

extern "C" __global__ void silu_mul_bf16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                uint16_t* __restrict__ out, int n) {
    uint32_t* o2 = (uint32_t*)out;
    // Odd-n tail (audit F5): see gelu_mul_bf16_kernel in gdn.cu.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n + 1) / 2; i += gridDim.x * blockDim.x) {
        int j = 2 * i;
        float g0 = g[j];
        float v0 = (g0 / (1.0f + expf(-g0))) * u[j];
        if (j + 1 < n) {
            float g1 = g[j + 1];
            float v1 = (g1 / (1.0f + expf(-g1))) * u[j + 1];
            o2[i] = pack_bf16_pair(v0, v1);
        } else {
            out[j] = f32_to_bf16_bits(v0);
        }
    }
}

// FA2 attention writing bf16 (out points at a u16 buffer; cast via float*
// only for the shared impl signature — element indexing is identical).
extern "C" __global__ void attn_fa2_bf16_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                       const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                       const float* __restrict__ vs, uint16_t* __restrict__ out,
                                                       int pos0, int t_count, int group, int kv_dim,
                                                       float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_impl<128, true>(q, kc, ks, vc, vs, (float*)out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}
extern "C" __global__ void attn_fa2_bf16_kernel_q8_256(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                       const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                       const float* __restrict__ vs, uint16_t* __restrict__ out,
                                                       int pos0, int t_count, int group, int kv_dim,
                                                       float scale, float softcap, int swa_window, int qstride) {
    attn_fa2_impl<256, true>(q, kc, ks, vc, vs, (float*)out, pos0, t_count, group, kv_dim, scale, softcap, swa_window, qstride);
}

extern "C" __global__ void add_bias_batched_kernel(float* __restrict__ dst, const uint8_t* __restrict__ b,
                                                   int b_ty, int n, int total_elems) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_elems;
         idx += gridDim.x * blockDim.x) {
        int col = idx % n;
        dst[idx] += dequant_elem(b, b_ty, col);
    }
}

extern "C" __global__ void rope_batched_kernel(float* __restrict__ v, int heads, int hd,
                                               int pos0, const float* __restrict__ inv_freqs, float attn_factor,
                                               int stride, int total_pairs) {
    int half = hd / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    int token = idx / (heads * half);
    int rem = idx % (heads * half);
    int head = rem / half, i = rem % half;
    int pos = pos0 + token;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + (size_t)token * stride + head * hd;
    float a = base[i], b = base[i + half];
    base[i] = a * c - b * s;
    base[i + half] = b * c + a * s;
}

// Interleaved-pairing variant (GGML_ROPE_TYPE_NORMAL); see rope_kernel_il.
extern "C" __global__ void rope_batched_kernel_il(float* __restrict__ v, int heads, int hd,
                                                  int pos0, const float* __restrict__ inv_freqs, float attn_factor,
                                                  int stride, int total_pairs) {
    int half = hd / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    int token = idx / (heads * half);
    int rem = idx % (heads * half);
    int head = rem / half, i = rem % half;
    int pos = pos0 + token;
    float ang = (float)pos * inv_freqs[i];
    float c = cosf(ang) * attn_factor, s = sinf(ang) * attn_factor;
    float* base = v + (size_t)token * stride + head * hd;
    float a = base[2 * i], b = base[2 * i + 1];
    base[2 * i] = a * c - b * s;
    base[2 * i + 1] = b * c + a * s;
}

extern "C" __global__ void copy_rows_dequant_kernel(const uint8_t* __restrict__ w, const int* __restrict__ ids,
                                                    float* __restrict__ out, int ty, int row_bytes,
                                                    int t_count, int cols) {
    int total = t_count * cols;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        int t = idx / cols, c = idx % cols;
        out[idx] = dequant_elem(w + (size_t)ids[t] * row_bytes, ty, c);
    }
}

