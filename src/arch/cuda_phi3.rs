//! Phi-3/Phi-4-mini dense forward on CUDA (SM86).
//!
//! Mirrors the CPU module (`arch/phi3.rs`) one-for-one: fused
//! `attn_qkv` (row slices Q|K|V via `gemv_slice`/`gemm_batched_slice`),
//! fused gate/up FFN (SiLU·up), partial rotary (first `rope.dimension_count`
//! dims per head, NeoX halves — kernels in `kernels/phi3.cu`), Longrope
//! short/long factor selection from `cfg.rope_freqs_for_seq` by allocated
//! ctx (llama.cpp `get_rope_factors` semantics, uploaded once at
//! construction), Q8_0 KV cache (same kernels/layout as cuda_qwen2).
//! Numerics: `bf16act` ON by default (measured bitwise-identical vs
//! the classic f32-act MMA path — same bf16 RNE staging, gemm.cu
//! f32_to_bf16 note — and +8% prefill on Phi-4-mini);
//! `SQUEEZE_PHI3_BF16ACT=0` escapes to the classic path.
//! Eager launches only (no graphs in v1 — same rationale as cuda_whisper).

use crate::arch::cuda_common::{CudaCommon, Res, BLOCK};
use crate::config::ArchConfig;
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaSlice, PushKernelArg};

const CHUNK: usize = 1024;

#[derive(Debug, Clone, Copy)]
struct PhiLayerDev {
    attn_norm: usize,
    attn_qkv: usize,
    attn_output: usize,
    ffn_norm: usize,
    ffn_up: usize,
    ffn_down: usize,
}

const PHI3_FNS: &[&str] = &[
    "gemv_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel", "gemv_q4k_int8_kernel",
    "quantize_q8_kernel", "quantize_q8_batched_kernel",
    "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128",
    "gemm_mma_128x128", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128",
    "add_bias_kernel", "add_bias_batched_kernel", "add_inplace_kernel",
    "rmsnorm_kernel", "rmsnorm_batched_kernel", "silu_mul_kernel",
    "copy_dequant_kernel", "copy_rows_dequant_kernel",
    "attn_kernel_q8", "attn_kernel_q8s128", "attn_batched_kernel_q8",
    "phi3_rope_kernel", "phi3_rope_batched_kernel",
];

pub struct CudaPhi3<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    common: CudaCommon,
    layers: Vec<PhiLayerDev>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    embd: usize,
    ff: usize,
    hd: usize,
    heads: usize,
    kv_heads: usize,
    kv_dim: usize,
    q_dim: usize,
    group: usize,
    n_rot: usize,
    half: usize,
    freqs_dev: CudaSlice<f32>,
    rope_attn: f32,
    kv_cap: usize,
    kv_k_codes: CudaSlice<i8>,
    kv_k_scales: CudaSlice<f32>,
    kv_v_codes: CudaSlice<i8>,
    kv_v_scales: CudaSlice<f32>,
    // decode buffers
    x: CudaSlice<f32>, h: CudaSlice<f32>, q: CudaSlice<f32>, k: CudaSlice<f32>,
    v: CudaSlice<f32>, attn: CudaSlice<f32>, tmp: CudaSlice<f32>,
    gate: CudaSlice<f32>, up: CudaSlice<f32>, mid: CudaSlice<f32>, logits_dev: CudaSlice<f32>,
    // prefill chunk buffers
    xbuf: CudaSlice<f32>, hbuf: CudaSlice<f32>, qbuf: CudaSlice<f32>,
    kbuf: CudaSlice<f32>, vbuf: CudaSlice<f32>, abuf: CudaSlice<f32>,
    tmpbuf: CudaSlice<f32>, gatebuf: CudaSlice<f32>, upbuf: CudaSlice<f32>,
    midbuf: CudaSlice<f32>, logits32: CudaSlice<f32>,
}

impl<'m> CudaPhi3<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "phi3" {
            return Err(format!("cuda phi3 module: unsupported arch {}", cfg.arch));
        }
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let hd = cfg.head_dim() as usize;
        let heads = cfg.head_count as usize;
        let kv_heads = cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;
        if kv_dim % 32 != 0 || q_dim != embd && heads * hd != embd {
            return Err(format!("cuda phi3: geometry q_dim {q_dim} kv_dim {kv_dim} embd {embd}"));
        }
        if q_dim % 32 != 0 || embd % 32 != 0 || ff % 32 != 0 {
            return Err("cuda phi3: embd/q_dim/ff must be multiples of 32 for GEMM contracts".into());
        }
        let n_rot = cfg.rope_dim_count.unwrap_or(hd as u64) as usize;
        if n_rot == 0 || n_rot % 2 != 0 || n_rot > hd {
            return Err(format!("cuda phi3: rope dimension_count {n_rot} invalid for head_dim {hd}"));
        }
        let (rope_freqs, rope_attn) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, n_rot, kv_cap);
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = crate::arch::cuda_common::new_stream(&ctx)?;
        let module = crate::arch::cuda_common::load_kernel_module(&ctx)?;
        let fns = crate::arch::cuda_common::load_fns(&module, PHI3_FNS)?;
        let nl = cfg.block_count as usize;
        let tensors_dev = crate::arch::cuda_common::upload_tensors(&stream, m, &(0..nl), nl)?;
        let mut common = CudaCommon::new(stream.clone(), module, fns, tensors_dev,
            m.tensors().iter().map(|t| t.ty).collect(),
            cfg.norm_rms_eps as f32, crate::arch::cuda_common::bf16x_tile_from_env())?;
        common.bf16act = std::env::var_os("SQUEEZE_PHI3_BF16ACT").map(|v| v != "0").unwrap_or(true);
        // bf16 activation scratch is pre-grown by contract (both
        // gemm_batched and gemm_batched_slice error rather than grow):
        // bound = CHUNK tokens x widest GEMM cols (ffn_down cols=ff).
        let act_cap = CHUNK * embd.max(ff);
        common.act_bf16 = unsafe { stream.alloc::<u16>(act_cap) }.map_err(|e| e.to_string())?;
        common.act_bf16_cap = act_cap;
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("cuda phi3: missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let qkv_dim = q_dim + 2 * kv_dim;
        let expect_dims = |ti: usize, cols: usize, rows: usize, what: &str| -> Res<()> {
            let t = &m.tensors()[ti];
            let (c, r) = (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 });
            if c != cols || r != rows {
                return Err(format!("cuda phi3 {what}: expected dims [{cols}, {rows}], got [{c}, {r}]"));
            }
            Ok(())
        };
        let mut layers = Vec::with_capacity(nl);
        for i in 0..nl {
            let p = |s: &str| format!("blk.{i}.{s}");
            let l = PhiLayerDev {
                attn_norm: idx(&p("attn_norm.weight"))?,
                attn_qkv: idx(&p("attn_qkv.weight"))?,
                attn_output: idx(&p("attn_output.weight"))?,
                ffn_norm: idx(&p("ffn_norm.weight"))?,
                ffn_up: idx(&p("ffn_up.weight"))?,
                ffn_down: idx(&p("ffn_down.weight"))?,
            };
            expect_dims(l.attn_qkv, embd, qkv_dim, &p("attn_qkv.weight"))?;
            expect_dims(l.attn_output, q_dim, embd, &p("attn_output.weight"))?;
            expect_dims(l.ffn_up, embd, 2 * ff, &p("ffn_up.weight"))?;
            expect_dims(l.ffn_down, ff, embd, &p("ffn_down.weight"))?;
            layers.push(l);
        }
        let freqs_dev = stream.clone_htod(&rope_freqs[..]).map_err(|e| e.to_string())?;
        let allocf = |n: usize| -> Res<CudaSlice<f32>> {
            stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string())
        };
        let alloc8 = |n: usize| -> Res<CudaSlice<i8>> {
            stream.alloc_zeros::<i8>(n).map_err(|e| e.to_string())
        };
        let group = (heads / kv_heads.max(1)).max(1);
        Ok(CudaPhi3 {
            m, cfg, common, layers, tok_embd,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            vocab, embd, ff, hd, heads, kv_heads, kv_dim, q_dim, group,
            n_rot, half: n_rot / 2, freqs_dev, rope_attn,
            kv_cap,
            kv_k_codes: alloc8(nl * kv_cap * kv_dim)?,
            kv_k_scales: allocf(nl * kv_cap * (kv_dim / 32))?,
            kv_v_codes: alloc8(nl * kv_cap * kv_dim)?,
            kv_v_scales: allocf(nl * kv_cap * (kv_dim / 32))?,
            x: allocf(embd)?, h: allocf(embd)?, q: allocf(q_dim)?, k: allocf(kv_dim)?,
            v: allocf(kv_dim)?, attn: allocf(q_dim)?, tmp: allocf(embd)?,
            gate: allocf(ff)?, up: allocf(ff)?, mid: allocf(ff)?, logits_dev: allocf(vocab)?,
            xbuf: allocf(CHUNK * embd)?, hbuf: allocf(CHUNK * embd)?,
            qbuf: allocf(CHUNK * q_dim)?, kbuf: allocf(CHUNK * kv_dim)?,
            vbuf: allocf(CHUNK * kv_dim)?, abuf: allocf(CHUNK * q_dim)?,
            tmpbuf: allocf(CHUNK * embd)?, gatebuf: allocf(CHUNK * ff)?,
            upbuf: allocf(CHUNK * ff)?, midbuf: allocf(CHUNK * ff)?,
            logits32: allocf(32 * vocab)?,
        })
    }

    fn silu_mul(&self, gate: &CudaSlice<f32>, up: &CudaSlice<f32>, out: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self.common, "silu_mul_kernel", (grid.max(1), 1, 1), BLOCK, 0,
                [gate, up, out, &ni]);
        Ok(())
    }

    /// One decode step; returns owned logits.
    pub fn decode_step(&mut self, token_id: u32, pos: usize) -> Res<Vec<f32>> {
        let (embd, ff, hd, kv_dim, q_dim) = (self.embd, self.ff, self.hd, self.kv_dim, self.q_dim);
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        {
            let ty = self.common.ty_of(self.tok_embd) as i32;
            let rb = self.common.row_bytes(self.tok_embd, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            let row = self.common.tensors_dev[self.tok_embd].slice(token_id as usize * rb..(token_id as usize + 1) * rb);
            crate::launch!(self.common, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&row, &mut self.x, &ty, &cols_i]);
        }
        let scale = (hd as f32).sqrt().recip();
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            self.common.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
            let (ty, rb) = (self.common.ty_of(l.attn_qkv), self.common.row_bytes(l.attn_qkv, embd));
            {
                let w = &self.common.tensors_dev[l.attn_qkv];
                self.common.gemv_slice(w, 0..q_dim * rb, ty, &self.h, &self.q, q_dim, embd)?;
                self.common.gemv_slice(w, q_dim * rb..(q_dim + kv_dim) * rb, ty, &self.h, &self.k, kv_dim, embd)?;
                self.common.gemv_slice(w, (q_dim + kv_dim) * rb..(q_dim + 2 * kv_dim) * rb, ty, &self.h, &self.v, kv_dim, embd)?;
            }
            {
                let (h_i, hd_i, half_i, pos_i) =
                    (self.heads as i32, hd as i32, self.half as i32, pos as i32);
                let tot_q = (self.heads * self.half) as i32;
                let grid_q = (((self.heads * self.half) as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "phi3_rope_kernel", (grid_q.max(1), 1, 1), BLOCK, 0,
                        [&mut self.q, &h_i, &hd_i, &half_i, &pos_i, &self.freqs_dev, &self.rope_attn, &tot_q]);
                let kh_i = self.kv_heads as i32;
                let tot_k = (self.kv_heads * self.half) as i32;
                let grid_k = (((self.kv_heads * self.half) as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "phi3_rope_kernel", (grid_k.max(1), 1, 1), BLOCK, 0,
                        [&mut self.k, &kh_i, &hd_i, &half_i, &pos_i, &self.freqs_dev, &self.rope_attn, &tot_k]);
            }
            {
                let ni = kv_dim as i32;
                let nps = (kv_dim / 32) as u32;
                let off = (li * self.kv_cap + pos) * kv_dim;
                let soff = (li * self.kv_cap + pos) * (kv_dim / 32);
                let mut kd = self.kv_k_codes.slice_mut(off..off + kv_dim);
                let mut ks = self.kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                let mut vd = self.kv_v_codes.slice_mut(off..off + kv_dim);
                let mut vs = self.kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
            }
            {
                let (pos_i, hd_i, kvd_i, cap_i, grp_i) =
                    (pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32, self.group as i32);
                let swin0 = 0i32;
                let soft0 = 0.0f32;
                let loff = li * self.kv_cap * kv_dim;
                let soff = li * self.kv_cap * (kv_dim / 32);
                let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                crate::launch!(self.common, aname, (self.heads as u32, 1, 1), 128, 0,
                        [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                         &pos_i, &hd_i, &grp_i, &kvd_i, &cap_i, &scale, &swin0, &soft0]);
            }
            self.common.gemv(l.attn_output, &self.attn, &self.tmp, embd, q_dim)?;
            self.common.add_inplace(&self.x, &self.tmp, embd)?;
            self.common.rmsnorm(&self.x, l.ffn_norm, &self.h, embd)?;
            let (ty2, rb2) = (self.common.ty_of(l.ffn_up), self.common.row_bytes(l.ffn_up, embd));
            {
                let w = &self.common.tensors_dev[l.ffn_up];
                self.common.gemv_slice(w, 0..ff * rb2, ty2, &self.h, &self.gate, ff, embd)?;
                self.common.gemv_slice(w, ff * rb2..2 * ff * rb2, ty2, &self.h, &self.up, ff, embd)?;
            }
            self.silu_mul(&self.gate, &self.up, &self.mid, ff)?;
            self.common.gemv(l.ffn_down, &self.mid, &self.tmp, embd, ff)?;
            self.common.add_inplace(&self.x, &self.tmp, embd)?;
        }
        self.common.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        // logits into dedicated buffer sized vocab (reuse gate-sized? use tmp-sized no:
        // allocate via existing `attn` is q_dim < vocab; use a fresh dtoh target below)
        let logits = self.finish_logits()?;
        Ok(logits)
    }

    fn finish_logits(&mut self) -> Res<Vec<f32>> {
        self.common.gemv(self.output, &self.h, &self.logits_dev, self.vocab, self.embd)?;
        self.common.bias(self.output_bias, &self.logits_dev, self.vocab)?;
        self.common.stream.clone_dtoh(&self.logits_dev).map_err(|e| e.to_string())
    }

    fn rmsnorm_batched(&self, src: &cudarc::driver::CudaView<f32>, ti: usize, dst: &CudaSlice<f32>, rows: usize) -> Res<()> {
        let ty = self.common.ty_of(ti) as i32;
        let (ni, stride) = (self.embd as i32, self.embd as i32);
        let eps = self.cfg.norm_rms_eps as f32;
        crate::launch!(self.common, "rmsnorm_batched_kernel", (rows as u32, 1, 1), BLOCK, 0,
                [src, &self.common.tensors_dev[ti], &ty, dst, &ni, &eps, &stride]);
        Ok(())
    }

    /// Chunked prefill over ids[start..] at absolute positions
    /// start_pos..; fills KV. If all_logits, also returns per-token
    /// logits [T][vocab] (host Vec); else returns last-token logits.
    pub fn prefill(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        let (embd, ff, hd, kv_dim, q_dim, vocab) =
            (self.embd, self.ff, self.hd, self.kv_dim, self.q_dim, self.vocab);
        if ids.is_empty() { return Err("empty prompt".into()); }
        if start_pos + ids.len() > self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let scale = (hd as f32).sqrt().recip();
        let mut all: Vec<f32> = Vec::new();
        let mut cpos = start_pos;
        let mut off = 0usize;
        let mut ct_last = 0usize;
        while off < ids.len() {
            let ct = CHUNK.min(ids.len() - off);
            ct_last = ct;
            // embed chunk rows
            {
                let ty = self.common.ty_of(self.tok_embd) as i32;
                let rb = self.common.row_bytes(self.tok_embd, embd) as i32;
                let ids_i32: Vec<i32> = ids[off..off + ct].iter().map(|&i| i as i32).collect();
                if ids_i32.iter().any(|&i| i as usize >= vocab) { return Err("token id out of vocab".into()); }
                let ids_dev = self.common.stream.clone_htod(&ids_i32[..]).map_err(|e| e.to_string())?;
                let (t_i, cols_i) = (ct as i32, embd as i32);
                let grid = (((ct * embd) as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "copy_rows_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.common.tensors_dev[self.tok_embd], &ids_dev, &mut self.xbuf, &ty, &rb, &t_i, &cols_i]);
            }
            for li in 0..self.layers.len() {
                let l = self.layers[li];
                self.rmsnorm_batched(&self.xbuf.slice(..), l.attn_norm, &self.hbuf, ct)?;
                let (ty, rb) = (self.common.ty_of(l.attn_qkv), self.common.row_bytes(l.attn_qkv, embd));
                {
                    let wfull = &self.common.tensors_dev[l.attn_qkv];
                    self.common.gemm_batched_slice(wfull, 0..q_dim * rb, ty, &self.hbuf, &self.qbuf, q_dim, embd, ct)?;
                    self.common.gemm_batched_slice(wfull, q_dim * rb..(q_dim + kv_dim) * rb, ty, &self.hbuf, &self.kbuf, kv_dim, embd, ct)?;
                    self.common.gemm_batched_slice(wfull, (q_dim + kv_dim) * rb..(q_dim + 2 * kv_dim) * rb, ty, &self.hbuf, &self.vbuf, kv_dim, embd, ct)?;
                }
                // partial rope (batched launches, inline for field borrows)
                {
                    let (h_i, hd_i, half_i, p0_i, rs_i) =
                        (self.heads as i32, hd as i32, self.half as i32, cpos as i32, q_dim as i32);
                    let total = (ct * self.heads * self.half) as i32;
                    let grid = (((ct * self.heads * self.half) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "phi3_rope_batched_kernel", (grid.max(1), 1, 1), BLOCK, 0,
                            [&mut self.qbuf, &h_i, &hd_i, &half_i, &p0_i, &self.freqs_dev, &self.rope_attn, &rs_i, &total]);
                    let (kh_i, rs_k) = (self.kv_heads as i32, kv_dim as i32);
                    let total_k = (ct * self.kv_heads * self.half) as i32;
                    let grid_k = (((ct * self.kv_heads * self.half) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "phi3_rope_batched_kernel", (grid_k.max(1), 1, 1), BLOCK, 0,
                            [&mut self.kbuf, &kh_i, &hd_i, &half_i, &p0_i, &self.freqs_dev, &self.rope_attn, &rs_k, &total_k]);
                }
                // KV store for this chunk (quantize into cache rows cpos..cpos+ct)
                {
                    let loff = li * self.kv_cap * kv_dim + cpos * kv_dim;
                    let soff = li * self.kv_cap * (kv_dim / 32) + cpos * (kv_dim / 32);
                    let t_i = ct as i32;
                    let kvd_i = kv_dim as i32;
                    let qgrid = (ct * (kv_dim / 32)) as u32;
                    let mut kc = self.kv_k_codes.slice_mut(loff..loff + ct * kv_dim);
                    let mut ks = self.kv_k_scales.slice_mut(soff..soff + ct * (kv_dim / 32));
                    crate::launch!(self.common, "quantize_q8_batched_kernel", (qgrid, 1, 1), 32, 0,
                            [&self.kbuf, &mut kc, &mut ks, &t_i, &kvd_i]);
                    let mut vc = self.kv_v_codes.slice_mut(loff..loff + ct * kv_dim);
                    let mut vs = self.kv_v_scales.slice_mut(soff..soff + ct * (kv_dim / 32));
                    crate::launch!(self.common, "quantize_q8_batched_kernel", (qgrid, 1, 1), 32, 0,
                            [&self.vbuf, &mut vc, &mut vs, &t_i, &kvd_i]);
                }
                // batched attention over the full cache (causal via pos0)
                {
                    let loff = li * self.kv_cap * kv_dim;
                    let soff = li * self.kv_cap * (kv_dim / 32);
                    let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let (pos_i, hd_i, kvd_i, cap_i, grp_i, qd_i) =
                        (cpos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32, self.group as i32, q_dim as i32);
                    let swin0 = 0i32;
                    let soft0 = 0.0f32;
                    crate::launch!(self.common, "attn_batched_kernel_q8", (self.heads as u32, ct as u32, 1), 128, 0,
                            [&self.qbuf, &kk, &ks, &vv, &vs, &mut self.abuf,
                             &pos_i, &hd_i, &grp_i, &kvd_i, &cap_i, &scale, &qd_i, &swin0, &soft0]);
                }
                self.common.gemm_batched(l.attn_output, &self.abuf, &self.tmpbuf, embd, q_dim, ct)?;
                self.common.add_inplace(&self.xbuf, &self.tmpbuf, ct * embd)?;
                self.rmsnorm_batched(&self.xbuf.slice(..), l.ffn_norm, &self.hbuf, ct)?;
                let (ty2, rb2) = (self.common.ty_of(l.ffn_up), self.common.row_bytes(l.ffn_up, embd));
                {
                    let wfull = &self.common.tensors_dev[l.ffn_up];
                    self.common.gemm_batched_slice(wfull, 0..ff * rb2, ty2, &self.hbuf, &self.gatebuf, ff, embd, ct)?;
                    self.common.gemm_batched_slice(wfull, ff * rb2..2 * ff * rb2, ty2, &self.hbuf, &self.upbuf, ff, embd, ct)?;
                }
                self.silu_mul(&self.gatebuf, &self.upbuf, &self.midbuf, ct * ff)?;
                self.common.gemm_batched(l.ffn_down, &self.midbuf, &self.tmpbuf, embd, ff, ct)?;
                self.common.add_inplace(&self.xbuf, &self.tmpbuf, ct * embd)?;
            }
            if all_logits {
                // per-token logits for this chunk in 32-row subchunks
                let mut sub = 0usize;
                while sub < ct {
                    let sct = 32.min(ct - sub);
                    let src = self.xbuf.slice(sub * embd..(sub + sct) * embd);
                    self.rmsnorm_batched(&src, self.output_norm, &self.hbuf, sct)?;
                    self.common.gemm_batched(self.output, &self.hbuf, &self.logits32, vocab, embd, sct)?;
                    self.common.bias_batched(self.output_bias, &self.logits32, vocab, sct)?;
                    let part: Vec<f32> = self.common.stream.clone_dtoh(&self.logits32)
                        .map_err(|e| e.to_string())?;
                    all.extend_from_slice(&part[..sct * vocab]);
                    sub += sct;
                }
            }
            cpos += ct;
            off += ct;
        }
        if all_logits { return Ok(all); }
        // last-token logits from xbuf's final row (chunk-local index:
        // xbuf holds only the final chunk's rows)
        let last = (ct_last - 1) * embd;
        let src = self.xbuf.slice(last..last + embd);
        {
            let ty = self.common.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            let eps = self.cfg.norm_rms_eps as f32;
            crate::launch!(self.common, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                    [&src, &self.common.tensors_dev[self.output_norm], &ty, &mut self.h, &ni, &eps]);
        }
        self.finish_logits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Longrope selection boundary (mirrors llama.cpp get_rope_factors):
    /// allocated ctx <= orig (4096) -> short factors, > orig -> long.
    /// Pure config logic, no GPU: guards the exact boundary the CUDA
    /// build consumes via rope_freqs_for_seq(kv_cap).
    #[test]
    fn longrope_selection_boundary_4096_8192() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../models/Phi-4-mini-instruct-Q4_K_M.gguf");
        let m = Model::open(&path).expect("Phi-4-mini model file (../models)");
        let cfg = ArchConfig::from_model(&m).expect("cfg");
        let n_rot = cfg.rope_dim_count.expect("phi3 rope_dim_count") as usize;
        assert_eq!(n_rot, 96);
        let (short_a, attn_a) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, n_rot, 4096);
        let (short_b, attn_b) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, n_rot, 4095);
        let (long_a, attn_l) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, n_rot, 8192);
        let (long_b, _) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, n_rot, 4097);
        assert_eq!(short_a, short_b, "ctx<=4096 must select short factors");
        assert_eq!(long_a, long_b, "ctx>4096 must select long factors");
        assert_ne!(short_a, long_a, "short/long factor sets must differ");
        assert_eq!(attn_a, attn_l, "longrope attn factor is set-independent");
        // partial rotary geometry the CUDA kernels are built for
        assert_eq!(cfg.head_dim(), 128);
        assert!(n_rot < cfg.head_dim() as usize, "partial rotary must be < full hd");
    }

    /// Kernel value test vs the CPU rope_rotate_partial formula at
    /// positions straddling the longrope orig boundary (4096) —
    /// angles computed host-side (f64 cos/sin) vs device cosf/sinf.
    #[test]
    #[ignore = "needs GPU + Phi-4-mini file (../models)"]
    fn phi3_rope_kernel_matches_cpu() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../models/Phi-4-mini-instruct-Q4_K_M.gguf");
        let m = Model::open(&path).expect("Phi-4-mini model file");
        let cfg = ArchConfig::from_model(&m).expect("cfg");
        let mut cuda = CudaPhi3::new(&m, cfg.clone(), 8192).expect("cuda phi3");
        let (hd, half) = (cuda.hd, cuda.half);
        let heads = 4usize;
        let row_len = heads * hd;
        let mut seed = 0x7777u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0
        };
        let orig: Vec<f32> = (0..row_len).map(|_| rnd()).collect();
        let (freqs, attn) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, cuda.n_rot, 8192);
        for &pos in &[0usize, 4095, 4096, 8191] {
            // CPU reference (same formula as Phi3::rope_rotate_partial)
            let mut expect = orig.clone();
            for h in 0..heads {
                let base = h * hd;
                for i in 0..half {
                    // CPU Phi3::rope_tables arithmetic: f32 angle, f32 cos/sin.
                    let ang = pos as f32 * freqs[i];
                    let (c, s) = (ang.cos() * attn, ang.sin() * attn);
                    let (a, b) = (expect[base + i], expect[base + i + half]);
                    expect[base + i] = a * c - b * s;
                    expect[base + i + half] = b * c + a * s;
                }
            }
            let mut buf = cuda.common.stream.clone_htod(&orig[..]).unwrap();
            let (h_i, hd_i, half_i, pos_i) = (heads as i32, hd as i32, half as i32, pos as i32);
            let total = (heads * half) as i32;
            let grid = (((heads * half) as u32) + BLOCK - 1) / BLOCK;
            {
                let f = cuda.common.fns.get("phi3_rope_kernel").expect("kernel");
                let mut b = cuda.common.stream.launch_builder(f);
                b.arg(&mut buf); b.arg(&h_i); b.arg(&hd_i); b.arg(&half_i); b.arg(&pos_i);
                b.arg(&cuda.freqs_dev); b.arg(&cuda.rope_attn); b.arg(&total);
                unsafe { b.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (grid.max(1), 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0,
                }) }.expect("rope launch");
            }
            let got: Vec<f32> = cuda.common.stream.clone_dtoh(&buf).unwrap();
            let md = expect.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("rope pos {pos}: maxdiff = {md:.3e}");
            assert!(md < 1e-4, "rope kernel mismatch at pos {pos}: {md}");
            // unrotated tail must be bit-identical
            for h in 0..heads {
                let tail = &got[h * hd + 2 * half..(h + 1) * hd];
                let tail0 = &orig[h * hd + 2 * half..(h + 1) * hd];
                assert_eq!(tail, tail0, "partial rotary tail mutated at pos {pos}");
            }
        }
    }

    /// bf16act on/off logit identity: sequential constructs (env read
    /// at construction), same prompt + greedy steps. The bf16x staging
    /// claims bit-identical activations vs the classic MMA path
    /// (gemm.cu f32_to_bf16 note), so maxdiff should be 0 or ~1e-6
    /// reassociation class; token sequence must match exactly.
    #[test]
    #[ignore = "needs GPU + Phi-4-mini file (../models)"]
    fn phi3_bf16act_on_off_logit_diff() {
        use crate::arch::Decoder as _;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../models/Phi-4-mini-instruct-Q4_K_M.gguf");
        let m = Model::open(&path).expect("Phi-4-mini model file");
        let cfg = ArchConfig::from_model(&m).expect("cfg");
        let prompt = "The capital of France is";
        let mut tok = crate::tokenizer::Tokenizer::from_model(&m).expect("tok");
        let ids = tok.encode(prompt, true);
        let run = |on: bool| -> (Vec<u32>, Vec<f32>) {
            unsafe { std::env::set_var("SQUEEZE_PHI3_BF16ACT", if on { "1" } else { "0" }) };
            let mut gpu = CudaPhi3::new(&m, cfg.clone(), 4096).expect("cuda phi3");
            assert_eq!(gpu.common.bf16act, on, "bf16act flag mismatch");
            let mut logits = gpu.forward_prompt(&ids, 0).expect("prompt");
            let mut seq = Vec::new();
            let mut cur = logits.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            for step in 0..8usize {
                seq.push(cur);
                logits = gpu.forward_token(cur, ids.len() + step).expect("step");
                cur = logits.iter().enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            }
            (seq, logits)
        };
        let (seq_off, logits_off) = run(false);
        let (seq_on, logits_on) = run(true);
        unsafe { std::env::remove_var("SQUEEZE_PHI3_BF16ACT") };
        let md = logits_off.iter().zip(&logits_on)
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("bf16act off-vs-on: seq_off={seq_off:?} seq_on={seq_on:?} final-logits maxdiff={md:.3e}");
        assert_eq!(seq_off, seq_on, "greedy sequence diverged bf16act on vs off");
        assert!(md < 1e-3, "final logits maxdiff {md} exceeds reassociation tolerance");
    }

    /// Full-model greedy parity vs CPU Phi3 at both longrope selections
    /// (kv_cap 4096 -> short factors, 8192 -> long factors), plus a
    /// forced-token position>4096 argmax comparison with kv_cap 8192.
    #[test]
    #[ignore = "needs GPU + Phi-4-mini file; slow CPU prefills (run serially)"]
    fn phi3_cuda_matches_cpu_greedy_and_longrope() {
        use crate::arch::Decoder as _;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../models/Phi-4-mini-instruct-Q4_K_M.gguf");
        let m = Model::open(&path).expect("Phi-4-mini model file");
        let cfg = ArchConfig::from_model(&m).expect("cfg");
        let prompt = "The capital of France is";
        for &cap in &[4096usize, 8192] {
            let mut cpu = crate::arch::phi3::Phi3::new(&m, cfg.clone(), cap).expect("cpu phi3");
            let mut gpu = CudaPhi3::new(&m, cfg.clone(), cap).expect("cuda phi3");
            let tok = crate::tokenizer::Tokenizer::from_model(&m).expect("tok");
            let mut tok = tok;
            let ids = tok.encode(prompt, true);
            let cl = cpu.forward_prompt(&ids, 0).expect("cpu prompt").to_vec();
            let gl = gpu.forward_prompt(&ids, 0).expect("cuda prompt");
            let carg = cl.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let garg = gl.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            eprintln!("cap {cap}: first-token cpu={carg} cuda={garg}");
            assert_eq!(carg, garg, "first-token argmax divergence at cap {cap}");
            // greedy continuation, both decoders fed their own argmax
            let mut cid = carg as u32;
            let mut gid = garg as u32;
            for step in 0..16usize {
                let pos = ids.len() + step;
                let cl = cpu.forward_token(cid, pos).expect("cpu step");
                let mut cpu2 = cl.to_vec();
                let _ = &mut cpu2;
                let gl2 = gpu.forward_token(gid, pos).expect("cuda step");
                let ca = cpu2.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                let ga = gl2.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                assert_eq!(ca, ga, "greedy divergence at cap {cap} step {step}");
                cid = ca as u32;
                gid = ga as u32;
            }
            eprintln!("cap {cap}: greedy 16 steps token-identical");
        }
    }
}

impl crate::arch::Decoder for CudaPhi3<'_> {
    fn vocab(&self) -> usize { self.vocab }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.prefill(ids, start_pos, false)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.prefill(ids, start_pos, true)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.decode_step(id, pos)
    }
}
