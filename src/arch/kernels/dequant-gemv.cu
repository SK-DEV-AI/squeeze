// dequant-gemv.cu — section of the former single-file cuda_kernels.cu.
// build.rs concatenates src/arch/kernels/ in fixed order into the
// generated amalgamation src/arch/cuda_kernels.cu (single TU).
#include "common.cuh"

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
// Interleaved-pairing variant (GGML_ROPE_TYPE_NORMAL, llama/smollm3):
// pairs are adjacent (2i, 2i+1) instead of halves (i, i+half).
extern "C" __global__ void rope_kernel_il(float* __restrict__ v, int heads, int hd, int pos,
                                          const float* __restrict__ inv_freqs, float attn_factor) {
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

