// window.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

// ---- Windowed KV prototype (feat/kv-window, env SQUEEZE_KV_WINDOW) ----
// Cold-tier packing per 32-elem group (megakernel preset-D style plain
// absmax grids): K6 = 24B codes + bf16 scale (26B), V5 = 20B + bf16 (22B).
// Codes unsigned, value = (code - MID) * scale, MID = 32 (6-bit) / 16 (5-bit).
// Demote: Q8_0 row (i8 codes + f32 scales) -> packed row, per group.
// Grid: x = groups per row, y = flat rows (layer * kv_cap + pos), block 32.

// Warp-parallel pack of one 32-elem group from Q8 codes+scale into
// packed codes + bf16 scale. Absmax via shuffle reduce (order-free,
// deterministic); every thread derives the identical bf16-rounded
// scale (RN-even on low 16 bits; codes use the rounded scale so
// readback is exact w.r.t. the stored scale); threads 0..PACKB
// extract disjoint packed bytes from shared codes.
template <int BITS>
__device__ __forceinline__ void kv_pack_group(const int8_t* codes_g, const float* scales_g, uint8_t* dst) {
    const int MID = 1 << (BITS - 1);
    const int QMAX = MID - 1;
    const int PACKB = 32 * BITS / 8;
    int t = threadIdx.x;
    __shared__ uint32_t scodes[32];
    float v = (float)codes_g[t] * scales_g[0];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
    amax = __shfl_sync(0xffffffffu, amax, 0);
    float sraw = (amax > 0.0f) ? amax / (float)QMAX : 1.0f;
    uint32_t sbits = (uint32_t)__float_as_uint(sraw);
    uint32_t rbias = 0x7fffu + ((sbits >> 16) & 1u);
    unsigned short hbits = (unsigned short)((sbits + rbias) >> 16);
    float s16 = __uint_as_float((uint32_t)hbits << 16);
    int c = (s16 > 0.0f) ? (int)lrintf(v / s16) : 0;
    c = max(-MID, min(QMAX, c));
    scodes[t] = (uint32_t)(c + MID);
    __syncthreads();
    if (t < PACKB) {
        uint32_t w = 0;
        for (int j = 0; j < 32; ++j) {
            int s = j * BITS - t * 8;
            if (s >= -7 && s < 8) w |= (s >= 0) ? (scodes[j] << s) : (scodes[j] >> -s);
        }
        dst[t] = (uint8_t)(w & 0xffu);
    }
    if (t == 0) *(unsigned short*)(dst + PACKB) = hbits;
    __syncthreads();
}

// Decode-time demote from the ring Q8 tier: grid x=groups, y=rows;
// source row = absolute position, read from ring slot row%ring_cap
// of the layer slice; dest = packed layer slice at absolute row.
template <int BITS>
__device__ __forceinline__ void kv_demote_ring_impl(const int8_t* codes_ring, const float* scales_ring, uint8_t* packed,
                                    int kv_dim, int ring_cap, int pos0, int row_bytes_lo) {
    int row = pos0 + blockIdx.y;
    int slot = row % ring_cap;
    kv_pack_group<BITS>(codes_ring + (size_t)slot * kv_dim + blockIdx.x * 32,
                        scales_ring + (size_t)slot * (kv_dim / 32) + blockIdx.x,
                        packed + (size_t)row * row_bytes_lo + blockIdx.x * (32 * BITS / 8 + 2));
}
extern "C" __global__ void kv_demote_ring_k6_kernel(const int8_t* codes, const float* scales8, uint8_t* packed,
                                                    int kv_dim, int ring_cap, int pos0, int row_bytes_lo) {
    kv_demote_ring_impl<6>(codes, scales8, packed, kv_dim, ring_cap, pos0, row_bytes_lo);
}
extern "C" __global__ void kv_demote_ring_k7_kernel(const int8_t* codes, const float* scales8, uint8_t* packed,
                                                    int kv_dim, int ring_cap, int pos0, int row_bytes_lo) {
    kv_demote_ring_impl<7>(codes, scales8, packed, kv_dim, ring_cap, pos0, row_bytes_lo);
}
extern "C" __global__ void kv_demote_ring_v5_kernel(const int8_t* codes, const float* scales8, uint8_t* packed,
                                                    int kv_dim, int ring_cap, int pos0, int row_bytes_lo) {
    kv_demote_ring_impl<5>(codes, scales8, packed, kv_dim, ring_cap, pos0, row_bytes_lo);
}

// Fused prefill store+demote (ring capacity == window): per position
// in block-sequential order, demote row apos-ring BEFORE storing row
// apos into the same slot (ring slot reuse is safe by construction).
// Host launches in <= ring-position chunks on one stream so demote
// reads always see rows stored by earlier chunks/launches.
// Grid: x = groups, y = 128-position blocks, block 32. Store math is
// identical to quantize_q8_batched_kernel.
template <int DBITS, bool DEMOTE = true>
__device__ __forceinline__ void kv_store_ring_impl(const float* __restrict__ src, int8_t* __restrict__ codes_ring,
                                   float* __restrict__ scales_ring, uint8_t* __restrict__ packed,
                                   int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    int g = blockIdx.x;
    int t = threadIdx.x;
    int p0 = blockIdx.y * 128;
    int p1 = min(p0 + 128, t_count);
    for (int p = p0; p < p1; ++p) {
        int apos = start_pos + p;
        if (DEMOTE && apos >= ring) {
            int dpos = apos - ring;
            int dslot = dpos % ring;
            kv_pack_group<DBITS>(codes_ring + (size_t)dslot * kv_dim + g * 32,
                                 scales_ring + (size_t)dslot * (kv_dim / 32) + g,
                                 packed + (size_t)dpos * row_bytes_lo + g * (32 * DBITS / 8 + 2));
        }
        float v = src[(size_t)p * kv_dim + g * 32 + t];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, off));
        amax = __shfl_sync(0xffffffffu, amax, 0);
        float scale = amax / 127.0f;
        int slot = apos % ring;
        if (t == 0) scales_ring[(size_t)slot * (kv_dim / 32) + g] = scale;
        int q = 0;
        if (scale > 0.0f) {
            q = (int)lrintf(v / scale);
            q = max(-127, min(127, q));
        }
        codes_ring[(size_t)slot * kv_dim + g * 32 + t] = (int8_t)q;
    }
}
extern "C" __global__ void kv_store_ring_k6_kernel(const float* src, int8_t* codes, float* scales, uint8_t* packed,
                                                   int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    kv_store_ring_impl<6>(src, codes, scales, packed, t_count, kv_dim, ring, start_pos, row_bytes_lo);
}
extern "C" __global__ void kv_store_ring_k7_kernel(const float* src, int8_t* codes, float* scales, uint8_t* packed,
                                                   int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    kv_store_ring_impl<7>(src, codes, scales, packed, t_count, kv_dim, ring, start_pos, row_bytes_lo);
}
extern "C" __global__ void kv_store_ring_v5_kernel(const float* src, int8_t* codes, float* scales, uint8_t* packed,
                                                   int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    kv_store_ring_impl<5>(src, codes, scales, packed, t_count, kv_dim, ring, start_pos, row_bytes_lo);
}

// No-demote store variants: outgoing rows were already demoted by the
// host's demote-before-attention pass (kv_demote_layer), so the fused
// demote would just re-pack identical bytes. Quantize+store only.
extern "C" __global__ void kv_store_ring_k6nd_kernel(const float* src, int8_t* codes, float* scales, uint8_t* packed,
                                                     int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    kv_store_ring_impl<6, false>(src, codes, scales, packed, t_count, kv_dim, ring, start_pos, row_bytes_lo);
}
extern "C" __global__ void kv_store_ring_k7nd_kernel(const float* src, int8_t* codes, float* scales, uint8_t* packed,
                                                     int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    kv_store_ring_impl<7, false>(src, codes, scales, packed, t_count, kv_dim, ring, start_pos, row_bytes_lo);
}
extern "C" __global__ void kv_store_ring_v5nd_kernel(const float* src, int8_t* codes, float* scales, uint8_t* packed,
                                                     int t_count, int kv_dim, int ring, int start_pos, int row_bytes_lo) {
    kv_store_ring_impl<5, false>(src, codes, scales, packed, t_count, kv_dim, ring, start_pos, row_bytes_lo);
}

// Low-bit split partials: attn_split_impl copy with tile loads unpacking
// packed K6/V5 groups. Tile holds (code-MID) int8 patterns; sct holds the
// per-group f16 scale as float — same score/accumulate math as Q8 path.
template <int HD, int KBITS = 6>
__device__ __forceinline__ void attn_split_lo_impl(
        const float* __restrict__ qh, const uint8_t* __restrict__ kc_lo, const uint8_t* __restrict__ vc_lo,
        int slice_start, int slice_end, int group_head_offset, int kv_dim,
        int k_row_bytes, int v_row_bytes, float scale, float softcap, float* __restrict__ part_acc,
        float* __restrict__ part_m, float* __restrict__ part_l) {
    const int KPACKB = 32 * KBITS / 8;       // packed code bytes per group
    const int KSTRIDE = KPACKB + 2;          // + bf16 scale
    const int KMID = 1 << (KBITS - 1);
    __shared__ uint8_t tile[128][HD + 4];
    __shared__ float sct[128][HD / 32];
    __shared__ float scores[128];
    __shared__ float red[4];
    int tid = threadIdx.x;
    int kvh = group_head_offset;
    float m = -1e30f, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
    for (int base = slice_start; base < slice_end; base += 128) {
        // Vectorized unpack: one word load per 4 elements. K6: 24 bits
        // byte-aligned at (jc%8)*3; K7: 28 bits at bitpos (jc%8)*28.
        for (int idx = tid; idx < 128 * (HD / 4); idx += 128) {
            int tl = idx / (HD / 4), jc = idx % (HD / 4);
            int tt = base + tl;
            if (tt < slice_end) {
                const uint8_t* pk = kc_lo + (size_t)tt * k_row_bytes + (kvh / 32 + jc / 8) * KSTRIDE + (jc % 8) * (4 * KBITS) / 8;
                uint32_t w = (uint32_t)pk[0] | ((uint32_t)pk[1] << 8) |
                             ((uint32_t)pk[2] << 16) | ((uint32_t)pk[3] << 24);
                int sh = ((jc % 8) * (4 * KBITS)) % 8;
                constexpr uint32_t KMASK = (KBITS == 7) ? 127u : 63u;
                tile[tl][jc * 4 + 0] = (uint8_t)(int8_t)((int)((w >> sh) & KMASK) - KMID);
                tile[tl][jc * 4 + 1] = (uint8_t)(int8_t)((int)((w >> (sh + KBITS)) & KMASK) - KMID);
                tile[tl][jc * 4 + 2] = (uint8_t)(int8_t)((int)((w >> (sh + 2 * KBITS)) & KMASK) - KMID);
                tile[tl][jc * 4 + 3] = (uint8_t)(int8_t)((int)((w >> (sh + 3 * KBITS)) & KMASK) - KMID);
            } else {
                tile[tl][jc * 4 + 0] = 0;
                tile[tl][jc * 4 + 1] = 0;
                tile[tl][jc * 4 + 2] = 0;
                tile[tl][jc * 4 + 3] = 0;
            }
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            if (tt < slice_end) {
                const uint8_t* pk = kc_lo + (size_t)tt * k_row_bytes + (kvh / 32 + c) * KSTRIDE + KPACKB;
                sct[tl][c] = __uint_as_float((uint32_t)(*(const unsigned short*)pk) << 16);
            } else {
                sct[tl][c] = 0.0f;
            }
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
        // Vectorized unpack (V5): 4 elems = 20 bits starting at bit
        // (jc%8)*20 within the group; one word load covers them.
        for (int idx = tid; idx < 128 * (HD / 4); idx += 128) {
            int tl = idx / (HD / 4), jc = idx % (HD / 4);
            int tt = base + tl;
            if (tt < slice_end) {
                int c4 = jc % 8;
                int bitpos = c4 * 20;
                const uint8_t* pk = vc_lo + (size_t)tt * v_row_bytes + (kvh / 32 + jc / 8) * 22 + bitpos / 8;
                uint32_t w = (uint32_t)pk[0] | ((uint32_t)pk[1] << 8) |
                             ((uint32_t)pk[2] << 16) | ((uint32_t)pk[3] << 24);
                int sh = bitpos % 8;
                tile[tl][jc * 4 + 0] = (uint8_t)(int8_t)((int)((w >> sh) & 31u) - 16);
                tile[tl][jc * 4 + 1] = (uint8_t)(int8_t)((int)((w >> (sh + 5)) & 31u) - 16);
                tile[tl][jc * 4 + 2] = (uint8_t)(int8_t)((int)((w >> (sh + 10)) & 31u) - 16);
                tile[tl][jc * 4 + 3] = (uint8_t)(int8_t)((int)((w >> (sh + 15)) & 31u) - 16);
            } else {
                tile[tl][jc * 4 + 0] = 0;
                tile[tl][jc * 4 + 1] = 0;
                tile[tl][jc * 4 + 2] = 0;
                tile[tl][jc * 4 + 3] = 0;
            }
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            if (tt < slice_end) {
                const uint8_t* pk = vc_lo + (size_t)tt * v_row_bytes + (kvh / 32 + c) * 22 + 20;
                sct[tl][c] = __uint_as_float((uint32_t)(*(const unsigned short*)pk) << 16);
            } else {
                sct[tl][c] = 0.0f;
            }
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

// Cold-tier wrapper: range [range_start, range_end) in packed K6/V5
// buffers (layer slice passed in), slots [slot_base, slot_base+splits)
// of a total_splits-wide per-head part layout.
extern "C" __global__ void attn_split_lo_kernel_q8_128(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                       const uint8_t* __restrict__ vc_lo, float* __restrict__ part_acc,
                                                       float* __restrict__ part_m, float* __restrict__ part_l,
                                                       int range_start, int range_end, int splits, int total_splits,
                                                       int slot_base, int hd, int group,
                                                       int kv_dim, int k_row_bytes, int v_row_bytes,
                                                       float scale, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = range_end - range_start;
    int slice_len = (total + splits - 1) / splits;
    int ss = range_start + split * slice_len;
    int se = min(ss + slice_len, range_end);
    attn_split_lo_impl<128>(q + head * hd, kc_lo, vc_lo, ss, se, (head / group) * hd, kv_dim,
                            k_row_bytes, v_row_bytes, scale, softcap,
                            part_acc + (size_t)(head * total_splits + slot_base + split) * hd,
                            part_m + (head * total_splits + slot_base + split),
                            part_l + (head * total_splits + slot_base + split));
}

// hd=64 variants (0.5B-class; same wrappers instantiated at <64>).
extern "C" __global__ void attn_split_lo_kernel_q8_64(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                      const uint8_t* __restrict__ vc_lo, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int range_start, int range_end, int splits, int total_splits,
                                                      int slot_base, int hd, int group,
                                                      int kv_dim, int k_row_bytes, int v_row_bytes,
                                                      float scale, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = range_end - range_start;
    int slice_len = (total + splits - 1) / splits;
    int ss = range_start + split * slice_len;
    int se = min(ss + slice_len, range_end);
    attn_split_lo_impl<64>(q + head * hd, kc_lo, vc_lo, ss, se, (head / group) * hd, kv_dim,
                           k_row_bytes, v_row_bytes, scale, softcap,
                           part_acc + (size_t)(head * total_splits + slot_base + split) * hd,
                           part_m + (head * total_splits + slot_base + split),
                           part_l + (head * total_splits + slot_base + split));
}

extern "C" __global__ void attn_split_q8off_kernel_q8_64(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                         const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                         const float* __restrict__ vs, float* __restrict__ part_acc,
                                                         float* __restrict__ part_m, float* __restrict__ part_l,
                                                         int range_start, int range_end, int splits, int total_splits,
                                                         int slot_base, int hd, int group,
                                                         int kv_dim, float scale, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = range_end - range_start;
    int slice_len = (total + splits - 1) / splits;
    int ss = range_start + split * slice_len;
    int se = min(ss + slice_len, range_end);
    attn_split_impl<64>(q + head * hd, kc, ks, vc, vs, ss, se, (head / group) * hd, kv_dim, scale, softcap,
                        part_acc + (size_t)(head * total_splits + slot_base + split) * hd,
                        part_m + (head * total_splits + slot_base + split),
                        part_l + (head * total_splits + slot_base + split));
}

// Hot-tier (Q8_0) wrapper with slot offset into a wider part layout.
extern "C" __global__ void attn_split_q8off_kernel_q8_128(const float* __restrict__ q, const int8_t* __restrict__ kc,
                                                          const float* __restrict__ ks, const int8_t* __restrict__ vc,
                                                          const float* __restrict__ vs, float* __restrict__ part_acc,
                                                          float* __restrict__ part_m, float* __restrict__ part_l,
                                                          int range_start, int range_end, int splits, int total_splits,
                                                          int slot_base, int hd, int group,
                                                          int kv_dim, float scale, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = range_end - range_start;
    int slice_len = (total + splits - 1) / splits;
    int ss = range_start + split * slice_len;
    int se = min(ss + slice_len, range_end);
    attn_split_impl<128>(q + head * hd, kc, ks, vc, vs, ss, se, (head / group) * hd, kv_dim, scale, softcap,
                         part_acc + (size_t)(head * total_splits + slot_base + split) * hd,
                         part_m + (head * total_splits + slot_base + split),
                         part_l + (head * total_splits + slot_base + split));
}

// K7 cold-tier variants (SQUEEZE_KV_KBITS=7; 30B/group vs K6 26B).
extern "C" __global__ void attn_split_lo7_kernel_q8_128(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                        const uint8_t* __restrict__ vc_lo, float* __restrict__ part_acc,
                                                        float* __restrict__ part_m, float* __restrict__ part_l,
                                                        int range_start, int range_end, int splits, int total_splits,
                                                        int slot_base, int hd, int group,
                                                        int kv_dim, int k_row_bytes, int v_row_bytes,
                                                        float scale, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = range_end - range_start;
    int slice_len = (total + splits - 1) / splits;
    int ss = range_start + split * slice_len;
    int se = min(ss + slice_len, range_end);
    attn_split_lo_impl<128, 7>(q + head * hd, kc_lo, vc_lo, ss, se, (head / group) * hd, kv_dim,
                               k_row_bytes, v_row_bytes, scale, softcap,
                               part_acc + (size_t)(head * total_splits + slot_base + split) * hd,
                               part_m + (head * total_splits + slot_base + split),
                               part_l + (head * total_splits + slot_base + split));
}

extern "C" __global__ void attn_split_lo7_kernel_q8_64(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                       const uint8_t* __restrict__ vc_lo, float* __restrict__ part_acc,
                                                       float* __restrict__ part_m, float* __restrict__ part_l,
                                                       int range_start, int range_end, int splits, int total_splits,
                                                       int slot_base, int hd, int group,
                                                       int kv_dim, int k_row_bytes, int v_row_bytes,
                                                       float scale, float softcap) {
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    int total = range_end - range_start;
    int slice_len = (total + splits - 1) / splits;
    int ss = range_start + split * slice_len;
    int se = min(ss + slice_len, range_end);
    attn_split_lo_impl<64, 7>(q + head * hd, kc_lo, vc_lo, ss, se, (head / group) * hd, kv_dim,
                              k_row_bytes, v_row_bytes, scale, softcap,
                              part_acc + (size_t)(head * total_splits + slot_base + split) * hd,
                              part_m + (head * total_splits + slot_base + split),
                              part_l + (head * total_splits + slot_base + split));
}

// Batched (prefill) windowed attention: direct-style online softmax
// per query (mirrors attn_batched_kernel_q8 geometry: grid
// (heads, t_count), block 128). Positions < cold_end(q)=max(start0,
// q+1-window) read packed low-bit tier; newer positions read the Q8
// ring at slot tt%ring_cap. Used by the chunk-major windowed prompt
// path for chunks whose queries reach into the cold tier.
template <int HD, int KBITS>
__device__ __forceinline__ void attn_batched_window_impl(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                         const uint8_t* __restrict__ vc_lo,
                                         const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                         const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                         const float* __restrict__ kc_src, const float* __restrict__ vc_src,
                                         float* __restrict__ out,
                                         int pos0, int group, int kv_dim, int ring_cap, int window,
                                         int k_row_bytes, int v_row_bytes, float scale, int qstride,
                                         int swa_window, float softcap) {
    const int KSTRIDE = 32 * KBITS / 8 + 2;
    const int KPACKB = 32 * KBITS / 8;
    const int KMID = 1 << (KBITS - 1);
    __shared__ float scores[128];
    __shared__ float red[4];
    int head = blockIdx.x;
    int ttoken = blockIdx.y;
    int pos = pos0 + ttoken;
    int kvh = (head / group) * HD;
    int tid = threadIdx.x;
    int nps = kv_dim / 32;
    const float* qh = q + (size_t)ttoken * qstride + head * HD;
    float m = -1e30f, l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    int j0 = tid, j1 = tid + 128;
    int start0 = (swa_window > 0 && pos - swa_window + 1 > 0) ? pos - swa_window + 1 : 0;
    int cold_end = max(start0, pos + 1 - window);
    for (int base = start0; base <= pos; base += 128) {
        int tt = base + tid;
        if (tt <= pos) {
            float s = 0.0f;
            if (tt < cold_end) {
                const uint8_t* krow = kc_lo + (size_t)tt * k_row_bytes + (kvh / 32) * KSTRIDE;
                #pragma unroll 8
                for (int c = 0; c < HD / 32; ++c) {
                    const uint8_t* pk = krow + c * KSTRIDE;
                    float sc = __uint_as_float((uint32_t)(*(const unsigned short*)(pk + KPACKB)) << 16);
                    #pragma unroll
                    for (int jj = 0; jj < 32; jj += 4) {
                        int bp = jj * KBITS;
                        uint32_t w = (uint32_t)pk[bp / 8] | ((uint32_t)pk[bp / 8 + 1] << 8) |
                                     ((uint32_t)pk[bp / 8 + 2] << 16) | ((uint32_t)pk[bp / 8 + 3] << 24);
                        int sh = bp % 8;
                        s += qh[c * 32 + jj + 0] * (float)((int)((w >> sh) & ((1u << KBITS) - 1u)) - KMID) * sc;
                        s += qh[c * 32 + jj + 1] * (float)((int)((w >> (sh + KBITS)) & ((1u << KBITS) - 1u)) - KMID) * sc;
                        s += qh[c * 32 + jj + 2] * (float)((int)((w >> (sh + 2 * KBITS)) & ((1u << KBITS) - 1u)) - KMID) * sc;
                        s += qh[c * 32 + jj + 3] * (float)((int)((w >> (sh + 3 * KBITS)) & ((1u << KBITS) - 1u)) - KMID) * sc;
                    }
                }
            } else if (tt < pos0) {
                int slot = tt % ring_cap;
                const int8_t* krow = kc_ring + (size_t)slot * kv_dim + kvh;
                const float* ksc = ks_ring + (size_t)slot * nps + kvh / 32;
                #pragma unroll 8
                for (int c = 0; c < HD / 32; ++c) {
                    float sc = ksc[c];
                    const int8_t* kr = krow + c * 32;
                    const float* qr = qh + c * 32;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s += qr[j] * (float)kr[j] * sc;
                }
            } else {
                // Current-chunk rows: read f32 chunk buffers (ring store
                // runs after attention; slots for older hot rows intact).
                const float* krow = kc_src + (size_t)(tt - pos0) * kv_dim + kvh;
                #pragma unroll 8
                for (int j = 0; j < HD; ++j) s += qh[j] * krow[j];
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
            if (tt2 < cold_end) {
                const uint8_t* vrow = vc_lo + (size_t)tt2 * v_row_bytes + (kvh / 32) * 22;
                if (j0 < HD) {
                    int ei0 = j0 % 32, bp0 = ei0 * 5;
                    const uint8_t* pk0 = vrow + (j0 / 32) * 22;
                    uint32_t w0 = (uint32_t)pk0[bp0 / 8] | ((uint32_t)pk0[bp0 / 8 + 1] << 8) |
                                  ((uint32_t)pk0[bp0 / 8 + 2] << 16) | ((uint32_t)pk0[bp0 / 8 + 3] << 24);
                    float sc0 = __uint_as_float((uint32_t)(*(const unsigned short*)(pk0 + 20)) << 16);
                    acc0 += pp * (float)((int)((w0 >> (bp0 % 8)) & 31u) - 16) * sc0;
                }
                if (j1 < HD) {
                    int ei1 = j1 % 32, bp1 = ei1 * 5;
                    const uint8_t* pk1 = vrow + (j1 / 32) * 22;
                    uint32_t w1 = (uint32_t)pk1[bp1 / 8] | ((uint32_t)pk1[bp1 / 8 + 1] << 8) |
                                  ((uint32_t)pk1[bp1 / 8 + 2] << 16) | ((uint32_t)pk1[bp1 / 8 + 3] << 24);
                    float sc1 = __uint_as_float((uint32_t)(*(const unsigned short*)(pk1 + 20)) << 16);
                    acc1 += pp * (float)((int)((w1 >> (bp1 % 8)) & 31u) - 16) * sc1;
                }
            } else if (tt2 < pos0) {
                int slot = tt2 % ring_cap;
                const int8_t* vrow = vc_ring + (size_t)slot * kv_dim + kvh;
                const float* vsc = vs_ring + (size_t)slot * nps + kvh / 32;
                if (j0 < HD) acc0 += pp * (float)vrow[j0] * vsc[j0 / 32];
                if (j1 < HD) acc1 += pp * (float)vrow[j1] * vsc[j1 / 32];
            } else {
                const float* vrow = vc_src + (size_t)(tt2 - pos0) * kv_dim + kvh;
                if (j0 < HD) acc0 += pp * vrow[j0];
                if (j1 < HD) acc1 += pp * vrow[j1];
            }
        }
        __syncthreads();
    }
    float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
    float* orow = out + (size_t)ttoken * qstride + head * HD;
    if (j0 < HD) orow[j0] = acc0 * inv;
    if (j1 < HD) orow[j1] = acc1 * inv;
}

extern "C" __global__ void attn_batched_window_kernel_q8_128(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                             const uint8_t* __restrict__ vc_lo,
                                                             const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                             const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                             const float* __restrict__ kc_src, const float* __restrict__ vc_src,
                                                             float* __restrict__ out,
                                                             int pos0, int group, int kv_dim, int ring_cap, int window,
                                                             int k_row_bytes, int v_row_bytes, float scale, int qstride,
                                                             int swa_window, float softcap) {
    attn_batched_window_impl<128, 6>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_src, vc_src, out,
                                     pos0, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, qstride,
                                     swa_window, softcap);
}
extern "C" __global__ void attn_batched_window_kernel_q8_64(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                            const uint8_t* __restrict__ vc_lo,
                                                            const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                            const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                            const float* __restrict__ kc_src, const float* __restrict__ vc_src,
                                                            float* __restrict__ out,
                                                            int pos0, int group, int kv_dim, int ring_cap, int window,
                                                            int k_row_bytes, int v_row_bytes, float scale, int qstride,
                                                            int swa_window, float softcap) {
    attn_batched_window_impl<64, 6>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_src, vc_src, out,
                                    pos0, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, qstride,
                                    swa_window, softcap);
}
extern "C" __global__ void attn_batched_window_kernel_q8_128k7(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                               const uint8_t* __restrict__ vc_lo,
                                                               const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                               const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                               const float* __restrict__ kc_src, const float* __restrict__ vc_src,
                                                               float* __restrict__ out,
                                                               int pos0, int group, int kv_dim, int ring_cap, int window,
                                                               int k_row_bytes, int v_row_bytes, float scale, int qstride,
                                                               int swa_window, float softcap) {
    attn_batched_window_impl<128, 7>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_src, vc_src, out,
                                     pos0, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, qstride,
                                     swa_window, softcap);
}
extern "C" __global__ void attn_batched_window_kernel_q8_64k7(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                              const uint8_t* __restrict__ vc_lo,
                                                              const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                              const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                              const float* __restrict__ kc_src, const float* __restrict__ vc_src,
                                                              float* __restrict__ out,
                                                              int pos0, int group, int kv_dim, int ring_cap, int window,
                                                              int k_row_bytes, int v_row_bytes, float scale, int qstride,
                                                              int swa_window, float softcap) {
    attn_batched_window_impl<64, 7>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_src, vc_src, out,
                                    pos0, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, qstride,
                                    swa_window, softcap);
}

// FA2-style windowed prefill attention: attn_fa2_impl geometry (16
// queries/head-block, 128-position KV tiles staged once in shared) with
// three tile sources staged per position: packed cold tier (tt <
// cold_end_blk, block-uniform boundary — straddle rows are read hot,
// which is value-correct: ring slots are intact pre-store and src rows
// are exact), Q8 ring (tt < pos0), and current-chunk rows pre-quantized
// into temp Q8 buffers by the host (tt >= pos0, linear layout).
// Grid (heads, ceil(t_count/16)).
template <int HD, int KBITS, bool BF16OUT = false>
__device__ __forceinline__ void attn_fa2_window_impl(
        const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
        const uint8_t* __restrict__ vc_lo,
        const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
        const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
        const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
        const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
        float* __restrict__ out,
        int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
        int k_row_bytes, int v_row_bytes, float scale, float softcap,
        int swa_window, int qstride) {
    const int DPTH = HD / 32;
    const int KSTRIDE = 32 * KBITS / 8 + 2;
    const int KPACKB = 32 * KBITS / 8;
    const int KMID = 1 << (KBITS - 1);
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
    int cold_end_blk = max(start0, pos0 + t0 + 1 - window);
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
        // ---- stage K tile ----
        // Cold rows: vectorized unpack (4 elems per word load, lo-kernel style).
        for (int idx = tid; idx < 128 * (HD / 4); idx += 128) {
            int tl = idx / (HD / 4), jc = idx % (HD / 4);
            int tt = base + tl;
            if (tt > pos_max || tt >= cold_end_blk) continue;
            const uint8_t* pk = kc_lo + (size_t)tt * k_row_bytes + (kvh / 32 + jc / 8) * KSTRIDE + (jc % 8) * (4 * KBITS) / 8;
            uint32_t w = (uint32_t)pk[0] | ((uint32_t)pk[1] << 8) |
                         ((uint32_t)pk[2] << 16) | ((uint32_t)pk[3] << 24);
            int sh = ((jc % 8) * (4 * KBITS)) % 8;
            constexpr uint32_t KMASKQ = (KBITS == 7) ? 127u : 63u;
            tile[tl][jc * 4 + 0] = (uint8_t)(int8_t)((int)((w >> sh) & KMASKQ) - KMID);
            tile[tl][jc * 4 + 1] = (uint8_t)(int8_t)((int)((w >> (sh + KBITS)) & KMASKQ) - KMID);
            tile[tl][jc * 4 + 2] = (uint8_t)(int8_t)((int)((w >> (sh + 2 * KBITS)) & KMASKQ) - KMID);
            tile[tl][jc * 4 + 3] = (uint8_t)(int8_t)((int)((w >> (sh + 3 * KBITS)) & KMASKQ) - KMID);
        }
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            if (tt > pos_max || tt < cold_end_blk) continue;
            if (tt < pos0) {
                int slot = tt % ring_cap;
                tile[tl][j] = (uint8_t)kc_ring[(size_t)slot * kv_dim + kvh + j];
            } else {
                tile[tl][j] = (uint8_t)kc_tmp[(size_t)(tt - pos0) * kv_dim + kvh + j];
            }
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            if (tt > pos_max) { sct[tl][c] = 0.0f; continue; }
            if (tt < cold_end_blk) {
                const uint8_t* pk = kc_lo + (size_t)tt * k_row_bytes + (kvh / 32 + c) * KSTRIDE;
                sct[tl][c] = __uint_as_float((uint32_t)(*(const unsigned short*)(pk + KPACKB)) << 16);
            } else if (tt < pos0) {
                int slot = tt % ring_cap;
                sct[tl][c] = ks_ring[(size_t)slot * nps + kvh / 32 + c];
            } else {
                sct[tl][c] = ks_tmp[(size_t)(tt - pos0) * nps + kvh / 32 + c];
            }
        }
        __syncthreads();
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
        // ---- stage V tile (same three sources) ----
        for (int idx = tid; idx < 128 * (HD / 4); idx += 128) {
            int tl = idx / (HD / 4), jc = idx % (HD / 4);
            int tt = base + tl;
            if (tt > pos_max || tt >= cold_end_blk) continue;
            int bitpos = (jc % 8) * 20;
            const uint8_t* pk = vc_lo + (size_t)tt * v_row_bytes + (kvh / 32 + jc / 8) * 22 + bitpos / 8;
            uint32_t w = (uint32_t)pk[0] | ((uint32_t)pk[1] << 8) |
                         ((uint32_t)pk[2] << 16) | ((uint32_t)pk[3] << 24);
            int sh = bitpos % 8;
            tile[tl][jc * 4 + 0] = (uint8_t)(int8_t)((int)((w >> sh) & 31u) - 16);
            tile[tl][jc * 4 + 1] = (uint8_t)(int8_t)((int)((w >> (sh + 5)) & 31u) - 16);
            tile[tl][jc * 4 + 2] = (uint8_t)(int8_t)((int)((w >> (sh + 10)) & 31u) - 16);
            tile[tl][jc * 4 + 3] = (uint8_t)(int8_t)((int)((w >> (sh + 15)) & 31u) - 16);
        }
        for (int idx = tid; idx < 128 * HD; idx += 128) {
            int tl = idx / HD, j = idx % HD;
            int tt = base + tl;
            if (tt > pos_max || tt < cold_end_blk) continue;
            if (tt < pos0) {
                int slot = tt % ring_cap;
                tile[tl][j] = (uint8_t)vc_ring[(size_t)slot * kv_dim + kvh + j];
            } else {
                tile[tl][j] = (uint8_t)vc_tmp[(size_t)(tt - pos0) * kv_dim + kvh + j];
            }
        }
        for (int idx = tid; idx < 128 * (HD / 32); idx += 128) {
            int tl = idx / (HD / 32), c = idx % (HD / 32);
            int tt = base + tl;
            if (tt > pos_max) { sct[tl][c] = 0.0f; continue; }
            if (tt < cold_end_blk) {
                const uint8_t* pk = vc_lo + (size_t)tt * v_row_bytes + (kvh / 32 + c) * 22;
                sct[tl][c] = __uint_as_float((uint32_t)(*(const unsigned short*)(pk + 20)) << 16);
            } else if (tt < pos0) {
                int slot = tt % ring_cap;
                sct[tl][c] = vs_ring[(size_t)slot * nps + kvh / 32 + c];
            } else {
                sct[tl][c] = vs_tmp[(size_t)(tt - pos0) * nps + kvh / 32 + c];
            }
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

extern "C" __global__ void attn_fa2_window_kernel_q8_128(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                         const uint8_t* __restrict__ vc_lo,
                                                         const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                         const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                         const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                         const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                         float* __restrict__ out,
                                                         int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                         int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                         int swa_window, int qstride) {
    attn_fa2_window_impl<128, 6>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, out,
                                 pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                 swa_window, qstride);
}
extern "C" __global__ void attn_fa2_window_kernel_q8_64(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                        const uint8_t* __restrict__ vc_lo,
                                                        const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                        const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                        const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                        const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                        float* __restrict__ out,
                                                        int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                        int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                        int swa_window, int qstride) {
    attn_fa2_window_impl<64, 6>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, out,
                                pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                swa_window, qstride);
}
extern "C" __global__ void attn_fa2_window_kernel_q8_128k7(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                           const uint8_t* __restrict__ vc_lo,
                                                           const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                           const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                           const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                           const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                           float* __restrict__ out,
                                                           int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                           int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                           int swa_window, int qstride) {
    attn_fa2_window_impl<128, 7>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, out,
                                 pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                 swa_window, qstride);
}
extern "C" __global__ void attn_fa2_window_kernel_q8_64k7(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                          const uint8_t* __restrict__ vc_lo,
                                                          const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                          const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                          const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                          const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                          float* __restrict__ out,
                                                          int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                          int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                          int swa_window, int qstride) {
    attn_fa2_window_impl<64, 7>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, out,
                                pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                swa_window, qstride);
}

// BF16-output variants (attn_fa2_impl<...,true> pattern): attn_out GEMM
// consumes bf16 activations directly, no f32->bf16 convert pass.
extern "C" __global__ void attn_fa2_window_bf16_kernel_q8_128(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                              const uint8_t* __restrict__ vc_lo,
                                                              const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                              const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                              const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                              const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                              uint16_t* __restrict__ out,
                                                              int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                              int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                              int swa_window, int qstride) {
    attn_fa2_window_impl<128, 6, true>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, (float*)out,
                                       pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                       swa_window, qstride);
}
extern "C" __global__ void attn_fa2_window_bf16_kernel_q8_64(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                             const uint8_t* __restrict__ vc_lo,
                                                             const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                             const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                             const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                             const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                             uint16_t* __restrict__ out,
                                                             int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                             int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                             int swa_window, int qstride) {
    attn_fa2_window_impl<64, 6, true>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, (float*)out,
                                      pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                      swa_window, qstride);
}
extern "C" __global__ void attn_fa2_window_bf16_kernel_q8_128k7(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                                const uint8_t* __restrict__ vc_lo,
                                                                const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                                const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                                const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                                const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                                uint16_t* __restrict__ out,
                                                                int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                                int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                                int swa_window, int qstride) {
    attn_fa2_window_impl<128, 7, true>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, (float*)out,
                                       pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                       swa_window, qstride);
}
extern "C" __global__ void attn_fa2_window_bf16_kernel_q8_64k7(const float* __restrict__ q, const uint8_t* __restrict__ kc_lo,
                                                               const uint8_t* __restrict__ vc_lo,
                                                               const int8_t* __restrict__ kc_ring, const float* __restrict__ ks_ring,
                                                               const int8_t* __restrict__ vc_ring, const float* __restrict__ vs_ring,
                                                               const int8_t* __restrict__ kc_tmp, const float* __restrict__ ks_tmp,
                                                               const int8_t* __restrict__ vc_tmp, const float* __restrict__ vs_tmp,
                                                               uint16_t* __restrict__ out,
                                                               int pos0, int t_count, int group, int kv_dim, int ring_cap, int window,
                                                               int k_row_bytes, int v_row_bytes, float scale, float softcap,
                                                               int swa_window, int qstride) {
    attn_fa2_window_impl<64, 7, true>(q, kc_lo, vc_lo, kc_ring, ks_ring, vc_ring, vs_ring, kc_tmp, ks_tmp, vc_tmp, vs_tmp, (float*)out,
                                      pos0, t_count, group, kv_dim, ring_cap, window, k_row_bytes, v_row_bytes, scale, softcap,
                                      swa_window, qstride);
}
