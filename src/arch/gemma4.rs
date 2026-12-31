//! Gemma4 dense forward (CPU) + multimodal embedding-override seam.
//! Equations derived independently
//! from vendored llama.cpp src/models/gemma4.cpp and HF
//! transformers modeling_gemma4.py (cross-checked 2026-12-27):
//! - Per-layer-type head dims: SWA layers use key_length_swa (256),
//!   full layers use key_length (512); rope widths likewise
//!   (rope.dimension_count_swa / proportional full rope, below).
//! - Shared-KV tail: layers >= block_count - shared_kv_layers carry no
//!   K/V tensors and read the KV of the last own-KV layer of the same
//!   SWA type (llama.cpp kv_source rule; HF shared_kv_states keyed by
//!   layer type — same semantics).
//! - Attention scale is 1.0 (both primaries agree); no attn softcap.
//! - V-norm is weightless RMSNorm; K-norm has weights (own-KV layers).
//! - Proportional rope on full layers: only the first
//!   `partial_rotary_factor` (1/4) of dims rotate, with inv_freqs over
//!   that sub-width. The GGUF rope_freqs tensor encodes the mask as
//!   freq divisors (1.0 = rotated, huge = identity); we count leading
//!   1.0 entries at load and compute inv_freqs over the rotated width.
//! - Per-layer embeddings (E2B/E4B): context projection of the scaled
//!   token embedding through per_layer_model_proj, RMSNormed per layer
//!   segment (eps' = eps * embd — the 1/sqrt(embd) input scale folded
//!   into the norm epsilon, llama.cpp project_per_layer_inputs), plus
//!   the token-identity rows scaled by sqrt(ple_dim)/sqrt(2), combined
//!   as (proj + identity) with the 1/sqrt(2) folded into the proj-norm
//!   weights. Per layer: gelu(inp_gate @ x) * ple_il, projected,
//!   post-normed, residual-added. Then optional layer_output_scale.
//! - FFN: GeGLU (ggml_gelu tanh-approx, HF `gelu_pytorch_tanh` — audit3
//!   H1), per-layer FFN widths (shared-KV tail is double-wide).
//! - Prompt path is batched layer-major like arch::gemma (matmat GEMM),
//!   restricted to ops whose batched math is bitwise-identical to the
//!   token loop (see do_matmat_or_rows); everything else falls back to
//!   per-token matvec rows inside the batched structure.

use crate::config::{ArchConfig, Gemma4Globals, Gemma4LayerTensors};
use crate::gguf::Model;
use crate::quant;
use super::qwen2::{attn_par_on, do_add_bias, do_matmat, do_matvec, do_rmsnorm, kv_accum, kv_dot,
                     qk_norm_inplace, run_attn_parallel, softmax, ATTN_PAR_MIN_POS, ATTN_PAR_MIN_WORK};

type Res<T> = Result<T, String>;

/// ggml_gelu_f32 (tanh approximation, ggml-cpu/vec.h:995) — the form
/// llama gemma4.cpp uses for both FFN (LLM_FFN_GELU) and PLE (ggml_gelu).
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * x * (1.0 + 0.044715 * x * x)).tanh())
}

/// Batched GEMM when its arithmetic is bitwise-identical to per-token
/// matvec, else per-token matvec rows (token-loop-identical by construction).
/// The integer-tile matmat paths for Q8_0/Q5_0/Q4_0 (cols <= 8192) quantise
/// activations per token exactly like matvec_scalar's fast path and use the
/// same per-block accumulation order -> identical bits. The generic
/// dequant-FMA paths (BF16/F32 weights, cols > 8192) reassociate
/// (AVX dot vs sequential chunk accumulation), so those stay row-wise.
/// (On a scalar-ISA build both generic paths differ anyway; this engine
/// targets the AVX2/VNNI box — see CODEMAP charter.)
fn do_matmat_or_rows(m: &Model, ti: usize, x: &[f32], t_count: usize, dst: &mut [f32], ws: &mut quant::Workspace) -> Res<()> {
    let t = &m.tensors()[ti];
    let cols = t.dims[0] as usize;
    let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
    if matches!(t.ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
        do_matmat(m, ti, x, t_count, dst, ws)
    } else if (t.ty == 2 && cols % 32 == 0) || t.ty == 30 {
        // Dequantize-once kernel for the two generic-path shapes gemma4
        // files actually carry (Q4_0 cols>8192 tail ffn_down, BF16 PLE
        // proj): same values and same global sequential accumulation
        // order as matvec_scalar's generic path -> bitwise identical,
        // but each weight row is dequantized once for all tokens.
        // Other fallback types keep literal per-token matvec.
        matmat_seq_rows(m, ti, x, t_count, dst)
    } else {
        for tok in 0..t_count {
            do_matvec(m, ti, &x[tok * cols..(tok + 1) * cols],
                      &mut dst[tok * rows..(tok + 1) * rows], ws)?;
        }
        Ok(())
    }
}

/// Bitwise-identical batched GEMM for generic-path tensors (Q4_0 with
/// cols>8192, BF16): dequantize each weight row once, then per token
/// accumulate in the matvec_scalar generic order (strictly sequential
/// over columns — any reassociation would change bits). Parallel over
/// output rows only; each output element's order is unchanged.
fn matmat_seq_rows(m: &Model, ti: usize, x: &[f32], t_count: usize, dst: &mut [f32]) -> Res<()> {
    let t = &m.tensors()[ti];
    let cols = t.dims[0] as usize;
    let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
    // C-lane SeqRows A/B (2026-12-30): pinned-pool variant measured no
    // >=3% win in interleaved pairs (rates tracked host load, not
    // variant) — caller reverted to scoped threads per the lane rule;
    // pool plumbing (Job::SeqRows, quant::matmat_seq_rows_pool) kept.
    let (per, bb, _) = crate::gguf::type_block(t.ty).ok_or_else(|| format!("matmat_seq_rows {}: bad type", t.name))?;
    let row_bytes = cols / per as usize * bb as usize;
    let weight = m.tensor_bytes(t);
    let work = (rows as u64) * (cols as u64) * (t_count as u64);
    let nthreads = crate::pool::prefill_threads().max(1).min(rows.max(1));
    if nthreads <= 1 || work < (1 << 20) {
        let mut buf = Vec::new();
        return run_range_on(weight, t.ty, &t.name, cols, row_bytes, x, t_count, rows, 0, rows, dst, &mut buf);
    }
    let dst_ptr = dst.as_mut_ptr() as usize;
    let per_rows = rows.div_ceil(nthreads);
    let mut result: Res<()> = Ok(());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut r0 = 0usize;
        while r0 < rows {
            let r1 = (r0 + per_rows).min(rows);
            handles.push(scope.spawn(move || {
                let mut buf = Vec::new();
                let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, t_count * rows) };
                run_range_on(weight, t.ty, &t.name, cols, row_bytes, x, t_count, rows, r0, r1, dst_slice, &mut buf)
            }));
            r0 = r1;
        }
        for h in handles {
            if let Ok(Err(e)) = h.join() { if result.is_ok() { result = Err(e); } }
        }
    });
    result
}

#[allow(clippy::too_many_arguments)]
fn run_range_on(weight: &[u8], ty: u32, name: &str, cols: usize, row_bytes: usize,
                x: &[f32], t_count: usize, rows: usize, r0: usize, r1: usize,
                dst: &mut [f32], buf: &mut Vec<f32>) -> Res<()> {
    buf.resize(cols, 0.0);
    for r in r0..r1 {
        let row = &weight[r * row_bytes..(r + 1) * row_bytes];
        quant::dequant_row(ty, row, buf).map_err(|e| format!("matmat_seq_rows {name}: {e}"))?;
        for tok in 0..t_count {
            let xs = &x[tok * cols..(tok + 1) * cols];
            let mut acc = 0f32;
            for j in 0..cols { acc += buf[j] * xs[j]; }
            dst[tok * rows + r] = acc;
        }
    }
    Ok(())
}

struct KvSlot {
    codes_k: Vec<i8>,
    scales_k: Vec<u16>,
    codes_v: Vec<i8>,
    scales_v: Vec<u16>,
    kv_dim: usize,
}

pub struct Gemma4<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    layers: Vec<Gemma4LayerTensors>,
    globals: Gemma4Globals,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    kv_cap: usize,
    slots: Vec<KvSlot>,
    slot_of_layer: Vec<Option<usize>>,
    out_scale: Vec<f32>,
    rope_dim_full: usize,
    full_inv_freq: Vec<f32>,
    ple_proj_norm_w: Vec<f32>,
    x: Vec<f32>, h: Vec<f32>, tmp: Vec<f32>,
    q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, attn: Vec<f32>,
    gate: Vec<f32>, up: Vec<f32>, mid: Vec<f32>,
    ple_all: Vec<f32>, ple_gate: Vec<f32>, ple_raw: Vec<f32>,
    norm_w: Vec<f32>, scores: Vec<f32>,
    rope_cos_swa: Vec<f32>, rope_sin_swa: Vec<f32>,
    rope_cos_full: Vec<f32>, rope_sin_full: Vec<f32>,
    ws: quant::Workspace,
    logits: Vec<f32>,
    // Persistent prompt-inner block buffers (take/putback per call, qwen35
    // pattern): previously q/k/v/a/g/u were allocated per layer per call
    // (final-pass A2 alloc hot spot). Dropped on early error, like qwen35.
    pbuf_q: Vec<f32>, pbuf_k: Vec<f32>, pbuf_v: Vec<f32>, pbuf_a: Vec<f32>,
    pbuf_g: Vec<f32>, pbuf_u: Vec<f32>,
    /// Effective SWA rope base: metadata `rope.freq_base_swa`, else the
    /// llama.cpp hparams default 10000 (audit3 M2 — previously a missing
    /// key left the SWA rope tables zero-filled = silent Q/K zeroing).
    swa_rope_base: f64,
}

impl<'m> Gemma4<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "gemma4" {
            return Err(format!("gemma4 module: unsupported arch {}", cfg.arch));
        }
        if cfg.shared_kv_layers > 0 && cfg.kv_from_start() < 2 {
            return Err("gemma4: shared_kv_layers leaves < 2 KV-owning layers".into());
        }
        let (layers, globals) = crate::config::resolve_gemma4_layers(m, &cfg)?;
        // PLE tensors are all-or-none per layer when per-layer embeddings
        // are enabled: a partial set would silently skip the PLE residual
        // in forward (audit3 M1). Globals completeness is checked in
        // resolve_gemma4_layers; enforce the per-layer triple here.
        if cfg.embd_per_layer > 0 {
            for (li, l) in layers.iter().enumerate() {
                let present = l.per_layer_inp_gate.is_some() as u8
                    + l.per_layer_proj.is_some() as u8
                    + l.per_layer_post_norm.is_some() as u8;
                if present != 3 {
                    return Err(format!(
                        "gemma4 layer {li}: per-layer embedding tensors partial ({present}/3 present); all of inp_gate/proj/post_norm are required when embedding_length_per_layer_input > 0"));
                }
            }
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let embd = cfg.embedding_length as usize;
        let nl = cfg.block_count as usize;
        let kv_heads = cfg.head_count_kv as usize;
        let heads = cfg.head_count as usize;
        let max_hd = (0..nl).map(|li| cfg.head_dim_for(li) as usize).max().unwrap_or(0);
        let ff_max = (0..nl).map(|li| cfg.ff_for(li) as usize).max().unwrap_or(0);
        let mut slots = Vec::new();
        let mut slot_of_layer: Vec<Option<usize>> = Vec::with_capacity(nl);
        for li in 0..nl {
            if cfg.has_kv(li) {
                let kv_dim = kv_heads * cfg.head_dim_for(li) as usize;
                if kv_dim % 32 != 0 {
                    return Err(format!("gemma4: kv_dim {kv_dim} for layer {li} not a multiple of 32 (Q8 KV scales are per-32-block; audit F3)"));
                }
                slot_of_layer.push(Some(slots.len()));
                slots.push(KvSlot {
                    codes_k: vec![0; kv_cap * kv_dim],
                    scales_k: vec![0; kv_cap * (kv_dim / 32)],
                    codes_v: vec![0; kv_cap * kv_dim],
                    scales_v: vec![0; kv_cap * (kv_dim / 32)],
                    kv_dim,
                });
            } else {
                slot_of_layer.push(None);
            }
        }
        let mut out_scale = vec![1.0f32; nl];
        for (li, l) in layers.iter().enumerate() {
            if let Some(ti) = l.out_scale {
                let t = &m.tensors()[ti];
                let mut v = [0f32; 1];
                quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v).map_err(|e| format!("layer_output_scale blk.{li}: {e}"))?;
                out_scale[li] = v[0];
            }
        }
        let rope_dim_full = match globals.rope_freqs {
            Some(ti) => {
                let t = &m.tensors()[ti];
                let n = t.dims[0] as usize;
                let mut ff = vec![0f32; n];
                quant::dequant_row(t.ty, m.tensor_bytes(t), &mut ff).map_err(|e| format!("rope_freqs: {e}"))?;
                let rotated_pairs = ff.iter().take_while(|&&v| v == 1.0).count();
                if rotated_pairs == 0 { return Err("gemma4: rope_freqs has no rotated pairs".into()); }
                2 * rotated_pairs
            }
            None => cfg.head_dim() as usize,
        };
        let full_inv_freq: Vec<f32> = (0..rope_dim_full / 2)
            .map(|i| (cfg.rope_freq_base).powf(-((2 * i) as f64) / rope_dim_full as f64) as f32)
            .collect();
        let ple_dim = cfg.embd_per_layer as usize;
        let ple_proj_norm_w = match globals.per_layer_proj_norm {
            Some(ti) => {
                let t = &m.tensors()[ti];
                let mut w = vec![0f32; ple_dim];
                quant::dequant_row(t.ty, m.tensor_bytes(t), &mut w).map_err(|e| format!("per_layer_proj_norm: {e}"))?;
                let s = 1.0 / std::f32::consts::SQRT_2;
                for v in w.iter_mut() { *v *= s; }
                w
            }
            None => Vec::new(),
        };
        let hd_swa = (0..nl).find(|&li| cfg.is_swa(li)).map(|li| cfg.head_dim_for(li) as usize).unwrap_or(max_hd);
        let swa_rope_base = cfg.rope_freq_base_swa.unwrap_or(10_000.0);
        Ok(Gemma4 {
            m, cfg, layers, globals, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            kv_cap, slots, slot_of_layer, out_scale, rope_dim_full, full_inv_freq, ple_proj_norm_w,
            x: vec![0.0; embd], h: vec![0.0; embd], tmp: vec![0.0; embd],
            q: vec![0.0; heads * max_hd],
            k: vec![0.0; kv_heads * max_hd], v: vec![0.0; kv_heads * max_hd],
            attn: vec![0.0; heads * max_hd],
            gate: vec![0.0; ff_max], up: vec![0.0; ff_max], mid: vec![0.0; ff_max],
            ple_all: vec![0.0; nl * ple_dim], ple_gate: vec![0.0; ple_dim], ple_raw: vec![0.0; nl * ple_dim],
            norm_w: vec![0.0; embd.max(max_hd)],
            scores: vec![0.0; kv_cap],
            rope_cos_swa: vec![0.0; hd_swa / 2], rope_sin_swa: vec![0.0; hd_swa / 2],
            rope_cos_full: vec![0.0; rope_dim_full / 2], rope_sin_full: vec![0.0; rope_dim_full / 2],
            ws: quant::Workspace::new(),
            logits: vec![0.0; vocab],
            pbuf_q: Vec::new(), pbuf_k: Vec::new(), pbuf_v: Vec::new(), pbuf_a: Vec::new(),
            pbuf_g: Vec::new(), pbuf_u: Vec::new(),
            swa_rope_base,
        })
    }

    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn vocab(&self) -> usize { self.vocab }

    fn rope_rotate_head(v: &mut [f32], rot_dim: usize, cos: &[f32], sin: &[f32]) {
        let half = rot_dim / 2;
        for i in 0..half {
            let (a, b) = (v[i], v[i + half]);
            let (c, s) = (cos[i], sin[i]);
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }

    /// One decode step; writes self.logits (valid until next call).
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<&[f32]> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        let cfg = &self.cfg;
        let embd = cfg.embedding_length as usize;
        let nl = cfg.block_count as usize;
        let heads = cfg.head_count as usize;
        let kv_heads = cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = cfg.norm_rms_eps as f32;
        let emb_scale = (embd as f32).sqrt();
        let ple_dim = cfg.embd_per_layer as usize;

        // embedding (scaled by sqrt(embd), Gemma-style)
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
            for v in self.x.iter_mut() { *v *= emb_scale; }
        }
        // Per-layer embedding inputs for this token (llama.cpp
        // project_per_layer_inputs equations, folded form).
        if ple_dim > 0 {
            let proj_ti = self.globals.per_layer_model_proj.unwrap();
            do_matvec(self.m, proj_ti, &self.x, &mut self.ple_all, &mut self.ws)?;
            let rt = &self.m.tensors()[self.globals.per_layer_tok_embd.unwrap()];
            let (per, bb, _) = crate::gguf::type_block(rt.ty).unwrap();
            let rb = nl * ple_dim / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(rt);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(rt.ty, row, &mut self.ple_raw).map_err(|e| e.to_string())?;
            let raw_scale = (ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            let proj_eps = eps * embd as f32;
            for il in 0..nl {
                let base = il * ple_dim;
                let seg = &mut self.ple_all[base..base + ple_dim];
                let ms: f32 = seg.iter().map(|v| v * v).sum::<f32>() / ple_dim as f32;
                let inv = (ms + proj_eps).sqrt().recip();
                for j in 0..ple_dim {
                    seg[j] = seg[j] * inv * self.ple_proj_norm_w[j] + self.ple_raw[base + j] * raw_scale;
                }
            }
        }
        // rope tables for this position
        {
            let hd_swa = self.rope_cos_swa.len() * 2;
            if hd_swa > 0 {
                let (freqs_swa, attn_swa) = cfg.rope_freqs(self.swa_rope_base, hd_swa);
                for i in 0..hd_swa / 2 {
                    let ang = pos as f32 * freqs_swa[i];
                    self.rope_cos_swa[i] = ang.cos() * attn_swa;
                    self.rope_sin_swa[i] = ang.sin() * attn_swa;
                }
            }
            for i in 0..self.rope_dim_full / 2 {
                let ang = pos as f32 * self.full_inv_freq[i];
                self.rope_cos_full[i] = ang.cos();
                self.rope_sin_full[i] = ang.sin();
            }
        }

        for li in 0..nl {
            let l = self.layers[li];
            let hd = cfg.head_dim_for(li) as usize;
            let q_dim = heads * hd;
            let kv_dim = kv_heads * hd;
            let is_swa = cfg.is_swa(li);
            do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.attn_q, &self.h, &mut self.q[..q_dim], &mut self.ws)?;
            if let Some(ti) = l.attn_q_norm {
                let t = &self.m.tensors()[ti];
                quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                let w: Vec<f32> = self.norm_w[..hd].to_vec();
                for h in 0..heads { qk_norm_inplace(&mut self.q[h * hd..(h + 1) * hd], &w, eps); }
            }
            // rope Q (SWA: full hd_swa width; full: proportional width)
            let (rot_dim, cos_s, sin_s): (usize, &[f32], &[f32]) = if is_swa {
                (hd, &self.rope_cos_swa[..], &self.rope_sin_swa[..])
            } else {
                (self.rope_dim_full, &self.rope_cos_full[..], &self.rope_sin_full[..])
            };
            for h in 0..heads {
                Self::rope_rotate_head(&mut self.q[h * hd..h * hd + rot_dim], rot_dim, cos_s, sin_s);
            }
            let src_layer = cfg.kv_source(li);
            let slot_idx = self.slot_of_layer[cfg.kv_source(li)].unwrap();
            if cfg.has_kv(li) {
                do_matvec(self.m, l.attn_k.unwrap(), &self.h, &mut self.k[..kv_dim], &mut self.ws)?;
                if let Some(ti) = l.attn_k_norm {
                    let t = &self.m.tensors()[ti];
                    quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                    let w: Vec<f32> = self.norm_w[..hd].to_vec();
                    for h in 0..kv_heads { qk_norm_inplace(&mut self.k[h * hd..(h + 1) * hd], &w, eps); }
                }
                for h in 0..kv_heads {
                    Self::rope_rotate_head(&mut self.k[h * hd..h * hd + rot_dim], rot_dim, cos_s, sin_s);
                }
                do_matvec(self.m, l.attn_v.unwrap(), &self.h, &mut self.v[..kv_dim], &mut self.ws)?;
                // weightless V RMSNorm per head
                for h in 0..kv_heads {
                    let seg = &mut self.v[h * hd..(h + 1) * hd];
                    let ms: f32 = seg.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                    let inv = (ms + eps).sqrt().recip();
                    for v in seg.iter_mut() { *v *= inv; }
                }
                // KV store into this layer's slot
                let kv_off = pos * kv_dim;
                let kv_soff = pos * (kv_dim / 32);
                let slot = &mut self.slots[slot_idx];
                for c in 0..kv_dim / 32 {
                    slot.scales_k[kv_soff + c] = quant::quantize_q8_0_block(
                        &self.k[c * 32..(c + 1) * 32], &mut slot.codes_k[kv_off + c * 32..kv_off + (c + 1) * 32]);
                    slot.scales_v[kv_soff + c] = quant::quantize_q8_0_block(
                        &self.v[c * 32..(c + 1) * 32], &mut slot.codes_v[kv_off + c * 32..kv_off + (c + 1) * 32]);
                }
            }
            // attention over the source slot's KV (own or shared)
            let start = match cfg.layer_window(li) {
                Some(w) => (pos + 1).saturating_sub(w as usize),
                None => 0,
            };
            let slot = &self.slots[slot_idx];
            debug_assert_eq!(slot.kv_dim, kv_dim);
            // Parallel-heads decode attention (pool; bitwise vs serial).
            if attn_par_on() && pos >= ATTN_PAR_MIN_POS && heads >= 2
                && crate::pool::decode_threads() > 1 {
                run_attn_parallel(
                    self.q.as_ptr() as usize, q_dim, hd, q_dim,
                    slot.codes_k.as_ptr() as usize,
                    slot.scales_k.as_ptr() as usize,
                    slot.codes_v.as_ptr() as usize,
                    slot.scales_v.as_ptr() as usize,
                    self.attn.as_mut_ptr() as usize, 0, 0,
                    self.kv_cap, kv_dim, hd, group,
                    pos, 0, 1, heads,
                    cfg.layer_window(li).unwrap_or(0) as usize,
                    1.0, 0.0, true)?;
            } else {
            for head in 0..heads {
                let kvh = head / group;
                let qb = head * hd;
                for t in start..=pos {
                    let row = t * kv_dim;
                    let srow = t * (kv_dim / 32);
                    let s = kv_dot(&self.q[qb..qb + hd], &slot.codes_k[row..row + kv_dim],
                                   &slot.scales_k[srow..srow + kv_dim / 32], kvh * hd, hd);
                    self.scores[t] = s; // scale = 1.0 (gemma4)
                }
                softmax(&mut self.scores[start..=pos]);
                self.attn[qb..qb + hd].fill(0.0);
                for t in start..=pos {
                    let p = self.scores[t];
                    if p == 0.0 { continue; }
                    let row = t * kv_dim;
                    let srow = t * (kv_dim / 32);
                    let (dst, vc, vs) = (&mut self.attn[qb..qb + hd],
                                         &slot.codes_v[row..row + kv_dim],
                                         &slot.scales_v[srow..srow + kv_dim / 32]);
                    kv_accum(dst, p, vc, vs, kvh * hd, hd);
                }
            }
            }
            let _ = src_layer;
            do_matvec(self.m, l.attn_out, &self.attn[..q_dim], &mut self.tmp, &mut self.ws)?;
            do_rmsnorm(self.m, l.attn_post_norm, eps, &self.tmp, &mut self.h, &mut self.norm_w)?;
            for i in 0..embd { self.x[i] += self.h[i]; }
            // ---- ffn ----
            let ff = cfg.ff_for(li) as usize;
            do_rmsnorm(self.m, l.ffn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.ffn_gate, &self.h, &mut self.gate[..ff], &mut self.ws)?;
            do_matvec(self.m, l.ffn_up, &self.h, &mut self.up[..ff], &mut self.ws)?;
            for i in 0..ff {
                self.mid[i] = gelu_tanh(self.gate[i]) * self.up[i];
            }
            do_matvec(self.m, l.ffn_down, &self.mid[..ff], &mut self.tmp, &mut self.ws)?;
            do_rmsnorm(self.m, l.ffn_post_norm, eps, &self.tmp, &mut self.h, &mut self.norm_w)?;
            for i in 0..embd { self.x[i] += self.h[i]; }
            // ---- per-layer embedding residual ----
            if ple_dim > 0 {
                if let (Some(gti), Some(pti), Some(nti)) = (l.per_layer_inp_gate, l.per_layer_proj, l.per_layer_post_norm) {
                    do_matvec(self.m, gti, &self.x, &mut self.ple_gate, &mut self.ws)?;
                    for j in 0..ple_dim {
                        self.ple_gate[j] = gelu_tanh(self.ple_gate[j]) * self.ple_all[li * ple_dim + j];
                    }
                    do_matvec(self.m, pti, &self.ple_gate, &mut self.tmp, &mut self.ws)?;
                    do_rmsnorm(self.m, nti, eps, &self.tmp, &mut self.h, &mut self.norm_w)?;
                    for i in 0..embd { self.x[i] += self.h[i]; }
                }
            }
            // layer output scale
            let sc = self.out_scale[li];
            if sc != 1.0 {
                for v in self.x.iter_mut() { *v *= sc; }
            }
        }
        do_rmsnorm(self.m, self.output_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, self.output, &self.h, &mut self.logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut self.logits, &mut self.ws.scratch)?;
        if let Some(sc) = cfg.final_logit_softcap {
            if sc > 0.0 {
                let sc = sc as f32;
                for l in self.logits.iter_mut() { *l = sc * (*l / sc).tanh(); }
            }
        }
        if std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
            let mut idx: Vec<usize> = (0..self.logits.len()).collect();
            idx.select_nth_unstable_by(4, |a, b| self.logits[*b].partial_cmp(&self.logits[*a]).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.3}", self.logits[i])).collect();
            eprintln!("pos{pos} tok{token_id} top5 {}", top.join(" "));
        }
        Ok(&self.logits)
    }

    /// Batched prefill (layer-major, like arch::gemma::forward_prompt_inner)
    /// with token-loop-identical arithmetic per row. Shared-KV layers skip
    /// K/V compute+store and attend over the source slot, whose rows for
    /// every prompt position were written by the earlier source layer.
    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool,
                            embd_overrides: &[(usize, &[f32])]) -> Res<Vec<f32>> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        let t_count = ids.len();
        for w in embd_overrides.windows(2) {
            if w[0].0 >= w[1].0 { return Err("image embedding overrides not strictly increasing".into()); }
        }
        if let Some(&(last, _)) = embd_overrides.last() {
            if last >= t_count { return Err("image embedding override index out of prompt".into()); }
        }
        let mut is_override = vec![false; t_count];
        for &(idx, row) in embd_overrides {
            if row.len() != self.cfg.embedding_length as usize {
                return Err(format!("image embedding row {idx}: {} dims, want {}", row.len(), self.cfg.embedding_length));
            }
            is_override[idx] = true;
        }
        if start_pos + t_count > self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let cfg = &self.cfg;
        let embd = cfg.embedding_length as usize;
        let nl = cfg.block_count as usize;
        let heads = cfg.head_count as usize;
        let kv_heads = cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = cfg.norm_rms_eps as f32;
        let emb_scale = (embd as f32).sqrt();
        let ple_dim = cfg.embd_per_layer as usize;
        let max_hd = self.q.len() / heads.max(1);
        let hd_swa = (0..nl).find(|&li| cfg.is_swa(li)).map(|li| cfg.head_dim_for(li) as usize).unwrap_or(max_hd);
        let mut x = vec![0.0f32; t_count * embd];
        let mut h = vec![0.0f32; t_count * embd];
        let mut p = vec![0.0f32; t_count * embd];
        // embedding rows
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let mut ov = embd_overrides.iter();
            for (idx, &id) in ids.iter().enumerate() {
                if id as usize >= self.vocab { return Err("token id out of vocab".into()); }
                // Multimodal override rows (projector output) replace the token
                // embedding verbatim — no sqrt(embd) scaling (llama.cpp
                // build_inp_embd bypass for encoded image embeddings).
                if ov.clone().next().is_some_and(|(oi, _)| *oi == idx) {
                    let (_, orow) = ov.next().unwrap();
                    x[idx * embd..(idx + 1) * embd].copy_from_slice(orow);
                    continue;
                }
                let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                quant::dequant_row(t.ty, row, &mut x[idx * embd..(idx + 1) * embd])
                    .map_err(|e| e.to_string())?;
                for v in x[idx * embd..(idx + 1) * embd].iter_mut() { *v *= emb_scale; }
            }
        }
        // per-layer embedding inputs for every token (same per-token math
        // as forward_token: proj matvec rows, raw rows, segment RMSNorm)
        let mut ple_all = vec![0.0f32; t_count * nl * ple_dim];
        if ple_dim > 0 {
            let mut ple_raw = vec![0.0f32; t_count * nl * ple_dim];
            do_matmat_or_rows(self.m, self.globals.per_layer_model_proj.unwrap(),
                              &x, t_count, &mut ple_all, &mut self.ws)?;
            let rt = &self.m.tensors()[self.globals.per_layer_tok_embd.unwrap()];
            let (per, bb, _) = crate::gguf::type_block(rt.ty).unwrap();
            let rb = nl * ple_dim / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(rt);
            for (idx, &id) in ids.iter().enumerate() {
                // Image positions have no token identity: llama.cpp feeds
                // multimodal ubatches token id 0 for the per-layer raw rows
                // (gemma4.cpp build_inp_per_layer, TAG_GEMMA4_IMG_PADDING);
                // the proj term still uses the actual (override) embedding
                // row via the matmat over x above.
                let pid = if is_override[idx] { 0 } else { id };
                let row = &bytes[pid as usize * rb..(pid as usize + 1) * rb];
                quant::dequant_row(rt.ty, row, &mut ple_raw[idx * nl * ple_dim..(idx + 1) * nl * ple_dim])
                    .map_err(|e| e.to_string())?;
            }
            let raw_scale = (ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            let proj_eps = eps * embd as f32;
            for idx in 0..t_count {
                for il in 0..nl {
                    let base = idx * nl * ple_dim + il * ple_dim;
                    let seg = &mut ple_all[base..base + ple_dim];
                    let ms: f32 = seg.iter().map(|v| v * v).sum::<f32>() / ple_dim as f32;
                    let inv = (ms + proj_eps).sqrt().recip();
                    for j in 0..ple_dim {
                        seg[j] = seg[j] * inv * self.ple_proj_norm_w[j]
                            + ple_raw[base + j] * raw_scale;
                    }
                }
            }
        }
        // rope tables for all positions
        let mut cos_swa = vec![0.0f32; t_count * (hd_swa / 2)];
        let mut sin_swa = vec![0.0f32; t_count * (hd_swa / 2)];
        {
            let (freqs_swa, attn_swa) = cfg.rope_freqs(self.swa_rope_base, hd_swa);
            for idx in 0..t_count {
                let pos = start_pos + idx;
                for i in 0..hd_swa / 2 {
                    let ang = pos as f32 * freqs_swa[i];
                    cos_swa[idx * (hd_swa / 2) + i] = ang.cos() * attn_swa;
                    sin_swa[idx * (hd_swa / 2) + i] = ang.sin() * attn_swa;
                }
            }
        }
        let mut cos_full = vec![0.0f32; t_count * (self.rope_dim_full / 2)];
        let mut sin_full = vec![0.0f32; t_count * (self.rope_dim_full / 2)];
        for idx in 0..t_count {
            let pos = start_pos + idx;
            for i in 0..self.rope_dim_full / 2 {
                let ang = pos as f32 * self.full_inv_freq[i];
                cos_full[idx * (self.rope_dim_full / 2) + i] = ang.cos();
                sin_full[idx * (self.rope_dim_full / 2) + i] = ang.sin();
            }
        }
        let mut ple_gate_buf = vec![0.0f32; t_count * ple_dim];
        // Persistent per-layer buffers (taken out, resized per layer,
        // put back at fn exit; dropped on early error like qwen35 pbufs).
        let mut qbuf = std::mem::take(&mut self.pbuf_q);
        let mut kbuf = std::mem::take(&mut self.pbuf_k);
        let mut vbuf = std::mem::take(&mut self.pbuf_v);
        let mut abuf = std::mem::take(&mut self.pbuf_a);
        let mut gbuf = std::mem::take(&mut self.pbuf_g);
        let mut ubuf = std::mem::take(&mut self.pbuf_u);
        for li in 0..nl {
            let l = self.layers[li];
            let hd = cfg.head_dim_for(li) as usize;
            let q_dim = heads * hd;
            let kv_dim = kv_heads * hd;
            let ff = cfg.ff_for(li) as usize;
            let is_swa = cfg.is_swa(li);
            let rot_dim = if is_swa { hd } else { self.rope_dim_full };
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            qbuf.resize(t_count * q_dim, 0.0);
            let q: &mut [f32] = &mut qbuf[..t_count * q_dim];
            do_matmat_or_rows(self.m, l.attn_q, &h, t_count, &mut *q, &mut self.ws)?;
            if cfg.has_kv(li) {
                kbuf.resize(t_count * kv_dim, 0.0);
                vbuf.resize(t_count * kv_dim, 0.0);
                do_matmat_or_rows(self.m, l.attn_k.unwrap(), &h, t_count, &mut kbuf[..t_count * kv_dim], &mut self.ws)?;
                do_matmat_or_rows(self.m, l.attn_v.unwrap(), &h, t_count, &mut vbuf[..t_count * kv_dim], &mut self.ws)?;
            }
            kbuf.resize(t_count * kv_dim, 0.0);
            vbuf.resize(t_count * kv_dim, 0.0);
            let k: &mut [f32] = &mut kbuf[..t_count * kv_dim];
            let v: &mut [f32] = &mut vbuf[..t_count * kv_dim];
            let qnw: Option<Vec<f32>> = match l.attn_q_norm {
                Some(ti) => {
                    let tref = &self.m.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(tref.ty, self.m.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                    Some(w)
                }
                None => None,
            };
            let knw: Option<Vec<f32>> = match l.attn_k_norm {
                Some(ti) => {
                    let tref = &self.m.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(tref.ty, self.m.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                    Some(w)
                }
                None => None,
            };
            let slot_idx = self.slot_of_layer[cfg.kv_source(li)].unwrap();
            for t in 0..t_count {
                let qb = t * q_dim;
                if let Some(w) = &qnw {
                    for hh in 0..heads { qk_norm_inplace(&mut q[qb + hh * hd..qb + (hh + 1) * hd], w, eps); }
                }
                let (cos_t, sin_t): (&[f32], &[f32]) = if is_swa {
                    (&cos_swa[t * (hd_swa / 2)..(t + 1) * (hd_swa / 2)],
                     &sin_swa[t * (hd_swa / 2)..(t + 1) * (hd_swa / 2)])
                } else {
                    (&cos_full[t * (self.rope_dim_full / 2)..(t + 1) * (self.rope_dim_full / 2)],
                     &sin_full[t * (self.rope_dim_full / 2)..(t + 1) * (self.rope_dim_full / 2)])
                };
                for hh in 0..heads {
                    Self::rope_rotate_head(&mut q[qb + hh * hd..qb + hh * hd + rot_dim], rot_dim, cos_t, sin_t);
                }
                if cfg.has_kv(li) {
                    let kb = t * kv_dim;
                    if let Some(w) = &knw {
                        for hh in 0..kv_heads { qk_norm_inplace(&mut k[kb + hh * hd..kb + (hh + 1) * hd], w, eps); }
                    }
                    for hh in 0..kv_heads {
                        Self::rope_rotate_head(&mut k[kb + hh * hd..kb + hh * hd + rot_dim], rot_dim, cos_t, sin_t);
                    }
                    // weightless V RMSNorm per head (identical scan as token loop)
                    for hh in 0..kv_heads {
                        let seg = &mut v[kb + hh * hd..kb + (hh + 1) * hd];
                        let ms: f32 = seg.iter().map(|vv| vv * vv).sum::<f32>() / hd as f32;
                        let inv = (ms + eps).sqrt().recip();
                        for vv in seg.iter_mut() { *vv *= inv; }
                    }
                    let pos = start_pos + t;
                    let kv_off = pos * kv_dim;
                    let kv_soff = pos * (kv_dim / 32);
                    let slot = &mut self.slots[slot_idx];
                    for c in 0..kv_dim / 32 {
                        slot.scales_k[kv_soff + c] = quant::quantize_q8_0_block(
                            &k[kb + c * 32..kb + (c + 1) * 32],
                            &mut slot.codes_k[kv_off + c * 32..kv_off + (c + 1) * 32]);
                        slot.scales_v[kv_soff + c] = quant::quantize_q8_0_block(
                            &v[kb + c * 32..kb + (c + 1) * 32],
                            &mut slot.codes_v[kv_off + c * 32..kv_off + (c + 1) * 32]);
                    }
                }
            }
            // attention (own slot rows, or shared source slot rows)
            abuf.resize(t_count * q_dim, 0.0);
            let a: &mut [f32] = &mut abuf[..t_count * q_dim];
            a.fill(0.0); // reused buffer: kv_accum adds into every head slice
            {
                let slot = &self.slots[slot_idx];
                debug_assert_eq!(slot.kv_dim, kv_dim);
                // Parallel prefill attention (pool; bitwise vs serial).
                let attn_work = t_count.saturating_mul(start_pos + t_count / 2);
                if attn_par_on() && attn_work >= ATTN_PAR_MIN_WORK
                    && crate::pool::prefill_threads() > 1 {
                    run_attn_parallel(
                        q.as_ptr() as usize, q_dim, hd, q_dim,
                        slot.codes_k.as_ptr() as usize,
                        slot.scales_k.as_ptr() as usize,
                        slot.codes_v.as_ptr() as usize,
                        slot.scales_v.as_ptr() as usize,
                        a.as_mut_ptr() as usize, 0, 0,
                        self.kv_cap, kv_dim, hd, group,
                        start_pos, 0, t_count, heads,
                        cfg.layer_window(li).unwrap_or(0) as usize,
                        1.0, 0.0, false)?;
                } else {
                for t in 0..t_count {
                    let pos = start_pos + t;
                    let start = match cfg.layer_window(li) {
                        Some(w) => (pos + 1).saturating_sub(w as usize),
                        None => 0,
                    };
                    for head in 0..heads {
                        let kvh = head / group;
                        let qb = head * hd;
                        for tt in start..=pos {
                            let row = tt * kv_dim;
                            let srow = tt * (kv_dim / 32);
                            let s = kv_dot(&q[t * q_dim + qb..t * q_dim + qb + hd],
                                           &slot.codes_k[row..row + kv_dim],
                                           &slot.scales_k[srow..srow + kv_dim / 32], kvh * hd, hd);
                            self.scores[tt] = s; // scale = 1.0 (gemma4)
                        }
                        softmax(&mut self.scores[start..=pos]);
                        for tt in start..=pos {
                            let pp = self.scores[tt];
                            if pp == 0.0 { continue; }
                            let row = tt * kv_dim;
                            let srow = tt * (kv_dim / 32);
                            let (dst, vc, vs) = (&mut a[t * q_dim + qb..t * q_dim + qb + hd],
                                                  &slot.codes_v[row..row + kv_dim],
                                                  &slot.scales_v[srow..srow + kv_dim / 32]);
                            kv_accum(dst, pp, vc, vs, kvh * hd, hd);
                        }
                    }
                }
                }
            }
            do_matmat_or_rows(self.m, l.attn_out, a, t_count, &mut h, &mut self.ws)?;
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_post_norm, eps, &h[t * embd..(t + 1) * embd],
                           &mut p[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            for i in 0..t_count * embd { x[i] += p[i]; }
            // ---- ffn ----
            for t in 0..t_count {
                do_rmsnorm(self.m, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            gbuf.resize(t_count * ff, 0.0);
            ubuf.resize(t_count * ff, 0.0);
            let g: &mut [f32] = &mut gbuf[..t_count * ff];
            let u: &mut [f32] = &mut ubuf[..t_count * ff];
            do_matmat_or_rows(self.m, l.ffn_gate, &h, t_count, &mut *g, &mut self.ws)?;
            do_matmat_or_rows(self.m, l.ffn_up, &h, t_count, &mut *u, &mut self.ws)?;
            for i in 0..t_count * ff {
                g[i] = gelu_tanh(g[i]) * u[i];
            }
            do_matmat_or_rows(self.m, l.ffn_down, g, t_count, &mut h, &mut self.ws)?;
            for t in 0..t_count {
                do_rmsnorm(self.m, l.ffn_post_norm, eps, &h[t * embd..(t + 1) * embd],
                           &mut p[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            for i in 0..t_count * embd { x[i] += p[i]; }
            // ---- per-layer embedding residual ----
            if ple_dim > 0 {
                if let (Some(gti), Some(pti), Some(nti)) = (l.per_layer_inp_gate, l.per_layer_proj, l.per_layer_post_norm) {
                    do_matmat_or_rows(self.m, gti, &x, t_count, &mut ple_gate_buf, &mut self.ws)?;
                    for t in 0..t_count {
                        let gb = t * ple_dim;
                        let pb = t * nl * ple_dim + li * ple_dim;
                        for j in 0..ple_dim {
                            ple_gate_buf[gb + j] = gelu_tanh(ple_gate_buf[gb + j]) * ple_all[pb + j];
                        }
                    }
                    do_matmat_or_rows(self.m, pti, &ple_gate_buf, t_count, &mut h, &mut self.ws)?;
                    for t in 0..t_count {
                        do_rmsnorm(self.m, nti, eps, &h[t * embd..(t + 1) * embd],
                                   &mut p[t * embd..(t + 1) * embd], &mut self.norm_w)?;
                    }
                    for i in 0..t_count * embd { x[i] += p[i]; }
                }
            }
            let sc = self.out_scale[li];
            if sc != 1.0 {
                for v in x.iter_mut() { *v *= sc; }
            }
        }
        if all_logits {
            for t in 0..t_count {
                do_rmsnorm(self.m, self.output_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            let mut all = vec![0.0f32; t_count * self.vocab];
            do_matmat_or_rows(self.m, self.output, &h, t_count, &mut all, &mut self.ws)?;
            for t in 0..t_count {
                do_add_bias(self.m, self.output_bias,
                            &mut all[t * self.vocab..(t + 1) * self.vocab], &mut self.ws.scratch)?;
            }
            if let Some(sc) = cfg.final_logit_softcap {
                if sc > 0.0 {
                    let sc = sc as f32;
                    for row in all.chunks_mut(self.vocab) {
                        for l in row.iter_mut() { *l = sc * (*l / sc).tanh(); }
                    }
                }
            }
            self.pbuf_q = qbuf; self.pbuf_k = kbuf; self.pbuf_v = vbuf; self.pbuf_a = abuf;
            self.pbuf_g = gbuf; self.pbuf_u = ubuf;
            return Ok(all);
        }
        let last = (t_count - 1) * embd;
        do_rmsnorm(self.m, self.output_norm, eps, &x[last..last + embd], &mut self.h, &mut self.norm_w)?;
        let mut logits = vec![0.0f32; self.vocab];
        do_matvec(self.m, self.output, &self.h, &mut logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut logits, &mut self.ws.scratch)?;
        if let Some(sc) = cfg.final_logit_softcap {
            if sc > 0.0 {
                let sc = sc as f32;
                for l in logits.iter_mut() { *l = sc * (*l / sc).tanh(); }
            }
        }
        self.pbuf_q = qbuf; self.pbuf_k = kbuf; self.pbuf_v = vbuf; self.pbuf_a = abuf;
        self.pbuf_g = gbuf; self.pbuf_u = ubuf;
        Ok(logits)
    }

    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false, &[])?;
        Ok(&self.logits)
    }

    /// Multimodal prefill: `overrides` maps prompt-relative positions to
    /// projector embedding rows (copied verbatim, unscaled; per-layer
    /// embedding raw rows use token 0 there, llama.cpp semantics).
    pub fn forward_prompt_embd(&mut self, ids: &[u32], start_pos: usize,
                               overrides: &[(usize, &[f32])]) -> Res<Vec<f32>> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false, overrides)?;
        Ok(self.logits.clone())
    }

    pub fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, true, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Batched prompt vs token loop on the tiny f32 fixture: generic f32
    /// matmat reassociates vs matvec, so bitwise equality is not expected
    /// here — argmax must agree (same discipline as the GPU parity test).
    #[test]
    fn prompt_matches_token_loop_argmax_tiny() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma4.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma4 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma4_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let ids = [1u32, 266, 315, 268, 277, 42, 7, 123];
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma4::new(&m, cfg, 64).unwrap();
        let lb = batched.forward_prompt(&ids, 0).unwrap().to_vec();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma4::new(&m, cfg, 64).unwrap();
        let mut lt = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            lt = tok.forward_token(id, i).unwrap().to_vec();
        }
        let maxdiff = lb.iter().zip(&lt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("tiny prompt-vs-tokenloop argmax batched={} token={} maxdiff={maxdiff}",
            crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(crate::sample::argmax(&lb), crate::sample::argmax(&lt));
    }

    /// Byte-identical batched-vs-token-loop on the Q4_0/BF16 tiny fixture:
    /// exercises do_matmat_or_rows' integer-tile branch (attn/ffn Q4_0,
    /// cols<=8192) and matmat_seq_rows (BF16 PLE proj) — the paths the
    /// f32 tiny fixture above never reaches (audit3 M4). Default suite.
    #[test]
    fn prompt_byte_identical_to_token_loop_tiny_q4() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma4-q4.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma4-q4 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma4_tiny_q4.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let ids = [1u32, 266, 315, 268, 277, 42, 7, 123];
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma4::new(&m, cfg, 64).unwrap();
        let lb = batched.forward_prompt(&ids, 0).unwrap().to_vec();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma4::new(&m, cfg, 64).unwrap();
        let mut lt = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            lt = tok.forward_token(id, i).unwrap().to_vec();
        }
        let maxdiff = lb.iter().zip(&lt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("tiny-q4 prompt-vs-tokenloop argmax batched={} token={} maxdiff={maxdiff}",
            crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(maxdiff, 0.0, "batched prefill not byte-identical to token loop (Q4_0/BF16 tiny)");
        // all-logits path (spec verify shapes)
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma4::new(&m, cfg, 64).unwrap();
        let ab = batched.forward_prompt_all(&ids, 0).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma4::new(&m, cfg, 64).unwrap();
        let mut at = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            at.extend_from_slice(tok.forward_token(id, i).unwrap());
        }
        let maxdiff = ab.iter().zip(&at).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("tiny-q4 all-logits maxdiff={maxdiff}");
        assert_eq!(maxdiff, 0.0, "all-logits batched prefill not byte-identical to token loop (Q4_0/BF16 tiny)");
    }

    /// E2B real-file bar: batched prefill is byte-identical to the token
    /// loop (maxdiff == 0.0) on the Q4_0 file, last-token and all-logits.
    #[test]
    #[ignore = "needs E2B model file: run with --ignored"]
    fn prompt_byte_identical_to_token_loop_e2b() {
        let path = "/home/sk/inference-research/models/gemma-4-E2B-it-Q4_0.gguf";
        assert!(std::path::Path::new(path).exists(), "E2B file missing at {path}");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        // "<bos>The quick brown fox jumps over the lazy dog." x2 (tokenizer ids)
        let ids: [u32; 21] = [2, 818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761,
                              669, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761];
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma4::new(&m, cfg, 64).unwrap();
        let lb = batched.forward_prompt(&ids, 0).unwrap().to_vec();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma4::new(&m, cfg, 64).unwrap();
        let mut lt = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            lt = tok.forward_token(id, i).unwrap().to_vec();
        }
        let maxdiff = lb.iter().zip(&lt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("E2B last-logits batched argmax={} token argmax={} maxdiff={maxdiff}",
            crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(maxdiff, 0.0, "batched prefill not byte-identical to token loop");
        // all-logits path (spec verify shapes)
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma4::new(&m, cfg, 64).unwrap();
        let ab = batched.forward_prompt_all(&ids, 0).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma4::new(&m, cfg, 64).unwrap();
        let mut at = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            at.extend_from_slice(tok.forward_token(id, i).unwrap());
        }
        let maxdiff = ab.iter().zip(&at).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("E2B all-logits maxdiff={maxdiff}");
        assert_eq!(maxdiff, 0.0, "all-logits batched prefill not byte-identical to token loop");
    }
}
