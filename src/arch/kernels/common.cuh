// squeeze SM86 kernels: scalar-per-element dequant GEMV (correctness first;
// dp4a/VNNI + tiled prefill are later squeezes). Types mirror ggml_type ids.
// Self-contained typedefs (NVRTC here has no host C++ include path):
using uint8_t = unsigned char;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using int8_t = signed char;
using int32_t = int;
// NVRTC gets no implicit math.h (nvcc does): the MoE expf port uses
// INFINITY. Guarded so the nvcc path (macro already defined) is a no-op.
#ifndef INFINITY
#define INFINITY (__uint_as_float(0x7f800000u))
#endif

__device__ __forceinline__ float half_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) return 0.0f * (sign ? -1.0f : 1.0f);
        float v = (float)frac * 5.960464477539063e-08f; // 2^-24
        return sign ? -v : v;
    }
    if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return __uint_as_float(bits);
}
__device__ __forceinline__ float half_at(const uint8_t* p, int off) {
    uint16_t h = (uint16_t)p[off] | ((uint16_t)p[off + 1] << 8);
    return half_to_float(h);
}
__device__ __forceinline__ float bf16_at(const uint8_t* p, int off) {
    uint32_t bits = ((uint32_t)p[off] | ((uint32_t)p[off + 1] << 8)) << 16;
    return __uint_as_float(bits);
}
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
__device__ __forceinline__ float dequant_elem(const uint8_t* __restrict__ row, int ty, int idx) {
    switch (ty) {
        case 0: { uint32_t bits = (uint32_t)row[idx * 4] | ((uint32_t)row[idx * 4 + 1] << 8) |
                                  ((uint32_t)row[idx * 4 + 2] << 16) | ((uint32_t)row[idx * 4 + 3] << 24);
                  return __uint_as_float(bits); }
        case 1: return half_at(row, idx * 2);
        case 30: return bf16_at(row, idx * 2);
        case 8: { int b = idx / 32, j = idx % 32; return (float)(int8_t)row[b * 34 + 2 + j] * half_at(row, b * 34); }
        case 9: { int b = idx / 32, j = idx % 32; return (float)(int8_t)row[b * 36 + 4 + j] * half_at(row, b * 36); }
        case 35: { // tq2_0: 66B [qs*64][d]; elem e: chunk=e/128, l=(e%128)/32, m=e%32; mirrors CPU dequant_tq2_0
            int b = idx / 256, e = idx % 256;
            int c = e / 128, l = (e % 128) / 32, mm = e % 32;
            int code = (row[b * 66 + c * 32 + mm] >> (2 * l)) & 3;
            return (float)(code - 1) * half_at(row, b * 66 + 64);
        }
        case 2: case 3: {
            int bs = (ty == 2) ? 18 : 20;
            int b = idx / 32, j = idx % 32;
            int base = b * bs;
            float d = half_at(row, base);
            float m = (ty == 3) ? half_at(row, base + 2) : 0.0f;
            int qb = base + ((ty == 2) ? 2 : 4);
            uint8_t q = row[qb + (j & 15)];
            int nib = (j < 16) ? (q & 0xF) : (q >> 4);
            return (ty == 2) ? (float)(nib - 8) * d : (float)nib * d + m;
        }
        case 6: case 7: {
            int bs = (ty == 6) ? 22 : 24;
            int b = idx / 32, j = idx % 32;
            int base = b * bs;
            float d = half_at(row, base);
            float m = (ty == 7) ? half_at(row, base + 2) : 0.0f;
            int qh_off = base + ((ty == 6) ? 2 : 4);
            uint32_t qh = (uint32_t)row[qh_off] | ((uint32_t)row[qh_off + 1] << 8) |
                          ((uint32_t)row[qh_off + 2] << 16) | ((uint32_t)row[qh_off + 3] << 24);
            uint8_t q = row[qh_off + 4 + (j & 15)];
            int nib;
            if (j < 16) nib = (q & 0xF) | (int)(((qh >> j) & 1u) << 4);
            else nib = (q >> 4) | (int)(((qh >> j) & 1u) << 4); // bit i -> element i
            return (ty == 6) ? (float)(nib - 16) * d : (float)nib * d + m;
        }
        case 10: { // q2_k: 84B block [scales*16][qs*64][d][dmin]; mirrors CPU dequant_q2_k
            int blk = idx / 256, e = idx % 256;
            int base = blk * 84;
            int g = e / 16, l = e % 16;
            int c = g / 8, j = (g % 8) / 2, half = g % 2;
            uint8_t sc = row[base + g];
            int code = (row[base + 16 + c * 32 + half * 16 + l] >> (2 * j)) & 3;
            return half_at(row, base + 80) * (float)(sc & 0xF) * (float)code
                 - half_at(row, base + 82) * (float)(sc >> 4);
        }
        case 11: { // q3_k: 110B block [hmask*32][qs*64][scales*12][d]; mirrors CPU dequant_q3_k
            int blk = idx / 256, e = idx % 256;
            int base = blk * 110;
            int g = e / 16, l = e % 16;
            int c = g / 8, j = (g % 8) / 2, half = g % 2;
            const uint8_t* sb = row + base + 96;
            int lo = (g < 8) ? (sb[g] & 0xF) : (sb[g - 8] >> 4);
            int hi = (sb[8 + (g % 4)] >> (2 * (g / 4))) & 3;
            float dl = half_at(row, base + 108) * (float)(((hi << 4) | lo) - 32);
            int code = (row[base + 32 + c * 32 + half * 16 + l] >> (2 * j)) & 3;
            int adj = ((row[base + half * 16 + l] >> (c * 4 + j)) & 1) ? 0 : 4;
            return dl * (float)(code - adj);
        }
        case 12: { // q4_k
            int blk = idx / 256, e = idx % 256;
            int base = blk * 144;
            float d = half_at(row, base), min = half_at(row, base + 2);
            int group = e / 64, local = e % 64;
            uint8_t sc, m;
            scale_min_k4(group * 2 + (local >= 32 ? 1 : 0), row + base + 4, &sc, &m);
            uint8_t q = row[base + 16 + group * 32 + (local & 31)];
            int nib = (local < 32) ? (q & 0xF) : (q >> 4);
            return d * (float)sc * (float)nib - min * (float)m;
        }
        case 13: { // q5_k: 176B block, scales copy q4_k. qh is ONE 32-byte
                   // bit-plane array: element e takes bit (e/32) of qh[e%32]
                   // (mirrors CPU dequant_q5_k rotating u1/u2 masks).
            int blk = idx / 256, e = idx % 256;
            int base = blk * 176;
            float d = half_at(row, base), min = half_at(row, base + 2);
            int group = e / 64, local = e % 64;
            uint8_t sc, m;
            scale_min_k4(group * 2 + (local >= 32 ? 1 : 0), row + base + 4, &sc, &m);
            uint8_t qh = row[base + 16 + (local & 31)];
            uint8_t u = (uint8_t)(1u << (2 * group + (local >= 32 ? 1 : 0)));
            uint8_t q = row[base + 48 + group * 32 + (local & 31)];
            int nib = ((local < 32) ? (q & 0xF) : (q >> 4)) + ((qh & u) ? 16 : 0);
            return d * (float)sc * (float)nib - min * (float)m;
        }
        case 14: { // q6_k
            static const int8_t dummy = 0; (void)dummy;
            int blk = idx / 256, e = idx % 256;
            int base = blk * 210;
            float d = half_at(row, base + 208);
            int chunk = e / 128, x = e % 128, seg = x / 32, l = x % 32;
            const uint8_t* ql = row + base + chunk * 64;
            const uint8_t* qh = row + base + 128 + chunk * 32;
            const int8_t* sc = (const int8_t*)(row + base + 192 + chunk * 8);
            int is = l / 16;
            int code;
            if (seg == 0) code = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (seg == 1) code = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (seg == 2) code = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else code = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            float scl = (float)sc[is + seg * 2];
            return d * scl * (float)(code - 32);
        }
        case 20: { // iq4_nl
            static const int8_t tbl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            int b = idx / 32, j = idx % 32;
            int base = b * 18;
            float d = half_at(row, base);
            uint8_t q = row[base + 2 + (j & 15)];
            int nib = (j < 16) ? (q & 0xF) : (q >> 4);
            return d * (float)tbl[nib];
        }
        case 23: { // iq4_xs
            static const int8_t tbl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
            int blk = idx / 256, e = idx % 256;
            int base = blk * 136;
            float d = half_at(row, base);
            uint16_t sh = (uint16_t)row[base + 2] | ((uint16_t)row[base + 3] << 8);
            int ib = e / 32, j = e % 32;
            int ls = ((row[base + 4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            uint8_t q = row[base + 8 + ib * 16 + (j & 15)];
            int nib = (j < 16) ? (q & 0xF) : (q >> 4);
            return dl * (float)tbl[nib];
        }
        default: return 0.0f;
    }
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? warp_sums[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffu, s, o);
        if (lane == 0) warp_sums[0] = s;
    }
    __syncthreads();
    return warp_sums[0];
}


// bf16 packing helpers (moved from the HMMA section root: shared by
// FA2/gemm staging; defined here so every section sees them first).
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}
__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    return (uint32_t)f32_to_bf16_bits(lo) | ((uint32_t)f32_to_bf16_bits(hi) << 16);
}

