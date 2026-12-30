// squeeze SM86 kernels: scalar-per-element dequant GEMV (correctness first;
// dp4a/VNNI + tiled prefill are later squeezes). Types mirror ggml_type ids.
// Self-contained typedefs (NVRTC here has no host C++ include path):
using uint8_t = unsigned char;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using int8_t = signed char;
using int32_t = int;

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

extern "C" __global__ void gemv_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                       float* __restrict__ y, int rows, int cols, int ty, int row_bytes) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* row = w + r * row_bytes;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        acc += dequant_elem(row, ty, i) * x[i];
    }
    float total = block_reduce_sum(acc);
    if (threadIdx.x == 0) y[r] = total;
}

extern "C" __global__ void copy_dequant_kernel(const uint8_t* __restrict__ w, float* __restrict__ out,
                                               int ty, int cols) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) {
        out[i] = dequant_elem(w, ty, i);
    }
}

extern "C" __global__ void rmsnorm_kernel(const float* __restrict__ x, const uint8_t* __restrict__ w, int w_ty,
                                          float* __restrict__ out, int n, float eps) {
    __shared__ float ss[8];
    float ms = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = x[i]; ms += v * v; }
    // block reduce (256 threads assumed)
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
        out[i] = x[i] * inv * dequant_elem(w, w_ty, i);
    }
}

extern "C" __global__ void add_bias_kernel(float* __restrict__ dst, const uint8_t* __restrict__ b, int b_ty, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        dst[i] += dequant_elem(b, b_ty, i);
    }
}
extern "C" __global__ void add_inplace_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += y[i];
}
extern "C" __global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                           float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}
extern "C" __global__ void gelu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                           float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gv = g[i];
        out[i] = (0.5f * gv * (1.0f + tanhf(0.79788456f * gv * (1.0f + 0.044715f * gv * gv)))) * u[i];
    }
}
extern "C" __global__ void mul_scalar_kernel(float* __restrict__ x, float s, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] *= s;
}
extern "C" __global__ void copy_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
extern "C" __global__ void rope_kernel(float* __restrict__ v, int heads, int hd, int pos,
                                       const float* __restrict__ inv_freqs, float attn_factor) {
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
// Quantise activations to Q8_0: one warp per 32-block.
extern "C" __global__ void quantize_q8_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                                              float* __restrict__ scales, int cols) {
    int blk = blockIdx.x, lane = threadIdx.x;
    float v = x[blk * 32 + lane];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
    float scale = __shfl_sync(0xffffffffu, amax, 0) / 127.0f;
    if (lane == 0) scales[blk] = scale;
    int q = 0;
    if (scale > 0.0f) {
        q = (int)lrintf(v / scale);
        q = max(-127, min(127, q));
    }
    codes[blk * 32 + lane] = (int8_t)q;
    (void)cols;
}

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
    int nb = kv_dim / 32;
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
    (void)t_count; (void)nb;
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
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}
__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    return (uint32_t)f32_to_bf16_bits(lo) | ((uint32_t)f32_to_bf16_bits(hi) << 16);
}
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

template <int BM, int BN, int WM, int WN, int GROUP_M = 0, int PERSIST = 0>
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
        gemm_stage_weights_bf16x(kbase, &Ws[0], w, r0, tid, rows, ty, row_bytes);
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
    for (int i2 = threadIdx.x; i2 < n / 2; i2 += blockDim.x) {
        int i = 2 * i2;
        float v0 = xr[i] * inv * dequant_elem(w, w_ty, i);
        float v1 = xr[i + 1] * inv * dequant_elem(w, w_ty, i + 1);
        orow2[i2] = pack_bf16_pair(v0, v1);
    }
}

extern "C" __global__ void silu_mul_bf16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                uint16_t* __restrict__ out, int n) {
    uint32_t* o2 = (uint32_t*)out;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 2; i += gridDim.x * blockDim.x) {
        int j = 2 * i;
        float g0 = g[j], g1 = g[j + 1];
        float v0 = (g0 / (1.0f + expf(-g0))) * u[j];
        float v1 = (g1 / (1.0f + expf(-g1))) * u[j + 1];
        o2[i] = pack_bf16_pair(v0, v1);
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

extern "C" __global__ void copy_rows_dequant_kernel(const uint8_t* __restrict__ w, const int* __restrict__ ids,
                                                    float* __restrict__ out, int ty, int row_bytes,
                                                    int t_count, int cols) {
    int total = t_count * cols;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        int t = idx / cols, c = idx % cols;
        out[idx] = dequant_elem(w + (size_t)ids[t] * row_bytes, ty, c);
    }
}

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
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 2; i += gridDim.x * blockDim.x) {
        int j = 2 * i;
        float g0 = g[j], g1 = g[j + 1];
        float v0 = (0.5f * g0 * (1.0f + tanhf(0.79788456f * g0 * (1.0f + 0.044715f * g0 * g0)))) * u[j];
        float v1 = (0.5f * g1 * (1.0f + tanhf(0.79788456f * g1 * (1.0f + 0.044715f * g1 * g1)))) * u[j + 1];
        o2[i] = pack_bf16_pair(v0, v1);
    }
}

// q35 attn *= sigmoid(gate) with f32 sigmoid math, bf16 store (bitwise
// identical to q35_sigmoid_mul_kernel followed by f32_to_bf16_kernel).
extern "C" __global__ void q35_sigmoid_mul_bf16_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                                                       uint16_t* __restrict__ out, int n) {
    uint32_t* o2 = (uint32_t*)out;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 2; i += gridDim.x * blockDim.x) {
        int j = 2 * i;
        float v0 = x[j] * (1.0f / (1.0f + expf(-gate[j])));
        float v1 = x[j + 1] * (1.0f / (1.0f + expf(-gate[j + 1])));
        o2[i] = pack_bf16_pair(v0, v1);
    }
}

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
