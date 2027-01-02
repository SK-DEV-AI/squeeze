// phi3.cu — section of the amalgamated cuda_kernels.cu (build.rs
// manifest order; single TU). Phi-3/Phi-4-mini partial-rotary kernels
// (host: src/arch/cuda_phi3.rs; CPU oracle: src/arch/phi3.rs).
// Partial rotary: only the first 2*half dims of each head rotate
// (NeoX halves pairing within the rotated subvector); dims
// [2*half, hd) pass through untouched. Frequencies/attn factor are
// host-selected per allocated ctx (Longrope short/long, config.rs
// rope_freqs_for_seq) and uploaded once at construction.
#include "common.cuh"

// Single-token rope: v is [heads*hd] in-place, one position.
extern "C" __global__ void phi3_rope_kernel(float* __restrict__ v,
                                            int heads, int hd, int half,
                                            int pos, const float* __restrict__ freqs,
                                            float attn, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int head = idx / half;
    int i = idx % half;
    float* p = v + head * hd;
    float ang = (float)pos * freqs[i];
    float c = cosf(ang) * attn;
    float s = sinf(ang) * attn;
    float a = p[i];
    float b = p[i + half];
    p[i] = a * c - b * s;
    p[i + half] = b * c + a * s;
}

// Batched-tokens rope: v is [T][row_stride], positions pos0+tok.
extern "C" __global__ void phi3_rope_batched_kernel(float* __restrict__ v,
                                                    int heads, int hd, int half,
                                                    int pos0, const float* __restrict__ freqs,
                                                    float attn, int row_stride, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int per_tok = heads * half;
    int tok = idx / per_tok;
    int rem = idx % per_tok;
    int head = rem / half;
    int i = rem % half;
    float* p = v + tok * row_stride + head * hd;
    float ang = (float)(pos0 + tok) * freqs[i];
    float c = cosf(ang) * attn;
    float s = sinf(ang) * attn;
    float a = p[i];
    float b = p[i + half];
    p[i] = a * c - b * s;
    p[i + half] = b * c + a * s;
}
