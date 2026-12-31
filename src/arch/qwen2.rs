//! Qwen2 dense forward (single-token decode step, token-by-token prefill).
//! Equations: HF transformers modeling_qwen2.py + llama.cpp src/models/qwen2.cpp
//! (read 2026-12-24): RMSNorm -> QKV(+bias) -> NeoX RoPE -> GQA attention ->
//! residual -> RMSNorm -> SwiGLU FFN -> residual; final RMSNorm -> lm_head.
//! All buffers preallocated; forward_token allocates nothing. Matvec calls
//! use disjoint-field borrows (model/h/scratch/q are separate fields).

use crate::config::ArchConfig;
use crate::gguf::{Model, TensorInfo};
use crate::quant;

type Layer = crate::config::LayerTensors;

pub struct Qwen2<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    layers: Vec<Layer>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    kv_cap: usize,
    // Q8_0 KV: [layer][pos][kv_dim] i8 codes + per-32 f16 scales.
    kv_k_codes: Vec<i8>,
    kv_k_scales: Vec<u16>,
    kv_v_codes: Vec<i8>,
    kv_v_scales: Vec<u16>,
    x: Vec<f32>, h: Vec<f32>, tmp: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
    attn: Vec<f32>, gate: Vec<f32>, up: Vec<f32>, mid: Vec<f32>,
    norm_w: Vec<f32>, scores: Vec<f32>, rope_cos: Vec<f32>, rope_sin: Vec<f32>,
    rope_cos_swa: Vec<f32>, rope_sin_swa: Vec<f32>,
    /// Rotated dims per head (`rope.dimension_count`, full hd when absent).
    n_rot: usize,
    ws: quant::Workspace, logits: Vec<f32>,
}

type Res<T> = Result<T, String>;

// ---- Parallel-heads CPU attention (productionized O1) ----
// Per-(t,head) score order, softmax, and V-accumulation order are IDENTICAL
// to the serial loops (each head's work is sequential over KV positions);
// only the scores scratch moves to worker-local Workspace storage, so output
// is bitwise-identical to serial (verified by regression tests). ggml
// precedent: ggml-cpu flash-attn splits query heads across threads
// (ops.cpp "Each thread reduces a subset of query heads"); its split-KV
// decode path reassociates partials and is deliberately NOT taken here.
// Escape hatch: SQUEEZE_CPU_ATTN_PAR=0 disables (default ON).

/// Parallel attention enabled (env: unset or non-"0" = on; "0" = off).
/// Read per call site (cheap getenv) so tests can toggle per-instance.
pub(crate) fn attn_par_on() -> bool {
    match std::env::var_os("SQUEEZE_CPU_ATTN_PAR") {
        None => true,
        Some(v) => v != "0",
    }
}

/// Decode crossover: parallel heads only pays once the visible KV range is
/// long enough to amortize a pool submit (~139µs measured crossover band;
/// see auditcand REPORT + lane measurements). Prefill uses its own
/// work-based gate at call sites.
pub(crate) const ATTN_PAR_MIN_POS: usize = 512;
/// Prefill crossover on total attention work (t_count × avg visible len):
/// below this the serial loop wins.
pub(crate) const ATTN_PAR_MIN_WORK: usize = 512 * 512;

/// Pool worker body for one AttnHeads job (called from pool::execute).
/// `ws.attn_scores` is the worker-local scores scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_heads_range(
    q: usize, q_stride: usize, q_hstride: usize, dst_stride: usize,
    kc: usize, ks: usize, vc: usize, vs: usize,
    attn: usize, gate: usize, gate_t_stride: usize,
    cap: usize, kv_dim: usize, hd: usize, group: usize,
    pos0: usize, t_start: usize, t_count: usize,
    head_start: usize, head_end: usize, window: usize,
    scale: f32, softcap: f32, ws: &mut quant::Workspace,
) -> Result<(), &'static str> {
    if t_count == 0 || head_start >= head_end { return Ok(()); }
    let q_len = (t_start + t_count) * q_stride;
    let qrows = unsafe { std::slice::from_raw_parts(q as *const f32, q_len) };
    let dst_len = (t_start + t_count) * dst_stride;
    let dst = unsafe { std::slice::from_raw_parts_mut(attn as *mut f32, dst_len) };
    let kc_all = unsafe { std::slice::from_raw_parts(kc as *const i8, cap * kv_dim) };
    let ks_all = unsafe { std::slice::from_raw_parts(ks as *const u16, cap * (kv_dim / 32)) };
    let vc_all = unsafe { std::slice::from_raw_parts(vc as *const i8, cap * kv_dim) };
    let vs_all = unsafe { std::slice::from_raw_parts(vs as *const u16, cap * (kv_dim / 32)) };
    let max_pos = pos0 + t_start + t_count; // exclusive bound for scores sizing
    if ws.attn_scores.len() < max_pos { ws.attn_scores.resize(max_pos, 0.0); }
    let scores = &mut ws.attn_scores;
    for ti in t_start..t_start + t_count {
        let abs_pos = pos0 + ti;
        let start = if window > 0 { (abs_pos + 1).saturating_sub(window) } else { 0 };
        let t_off_q = ti * q_stride;
        let t_off_d = ti * dst_stride;
        for head in head_start..head_end {
            let kvh = head / group;
            let qb_q = t_off_q + head * q_hstride;
            let qb = t_off_d + head * hd;
            for t in start..=abs_pos {
                let row = t * kv_dim;
                let srow = t * (kv_dim / 32);
                let s = kv_dot(&qrows[qb_q..qb_q + hd], &kc_all[row..row + kv_dim],
                               &ks_all[srow..srow + kv_dim / 32], kvh * hd, hd) * scale;
                scores[t] = if softcap > 0.0 { softcap * (s / softcap).tanh() } else { s };
            }
            softmax(&mut scores[start..=abs_pos]);
            dst[qb..qb + hd].fill(0.0);
            for t in start..=abs_pos {
                let p = scores[t];
                if p == 0.0 { continue; }
                let row = t * kv_dim;
                let srow = t * (kv_dim / 32);
                let (d, vcc, vss) = (&mut dst[qb..qb + hd],
                                     &vc_all[row..row + kv_dim],
                                     &vs_all[srow..srow + kv_dim / 32]);
                kv_accum(d, p, vcc, vss, kvh * hd, hd);
            }
            if gate != 0 {
                let gate_rows = unsafe { std::slice::from_raw_parts(
                    gate as *const f32, (ti + 1) * gate_t_stride) };
                let goff = ti * gate_t_stride + head * 2 * hd + hd;
                for j in 0..hd {
                    let x = gate_rows[goff + j];
                    dst[qb + j] *= 1.0 / (1.0 + (-x).exp());
                }
            }
        }
    }
    Ok(())
}

/// Submit parallel-attention jobs over the pool. `split_heads=true` chunks
/// heads (decode, t_count==1); false chunks query rows (prefill).
/// Returns Err only from pool submission (never in practice: jobs are
/// infallible arithmetic on caller-owned buffers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_attn_parallel(
    q: usize, q_stride: usize, q_hstride: usize, dst_stride: usize,
    kc: usize, ks: usize, vc: usize, vs: usize,
    attn: usize, gate: usize, gate_t_stride: usize,
    cap: usize, kv_dim: usize, hd: usize, group: usize,
    pos0: usize, t_start: usize, t_count: usize,
    heads: usize, window: usize, scale: f32, softcap: f32,
    split_heads: bool,
) -> Result<(), String> {
    let nthreads = if split_heads {
        crate::pool::decode_threads().min(heads)
    } else {
        crate::pool::prefill_threads().min(t_count)
    }.max(1);
    if nthreads <= 1 { return Err("run_attn_parallel: single thread requested".into()); }
    let mk = |ts: usize, tc: usize, hs: usize, he: usize| crate::pool::Job::AttnHeads {
        q, q_stride, q_hstride, dst_stride, kc, ks, vc, vs, attn, gate, gate_t_stride,
        cap, kv_dim, hd, group, pos0, t_start: ts, t_count: tc,
        head_start: hs, head_end: he, window,
        scale_bits: scale.to_bits(), softcap_bits: softcap.to_bits(),
    };
    let mut jobs: Vec<crate::pool::Job> = Vec::with_capacity(nthreads);
    if split_heads {
        let per = heads.div_ceil(nthreads);
        for hs in (0..heads).step_by(per) {
            jobs.push(mk(t_start, t_count, hs, (hs + per).min(heads)));
        }
    } else {
        let per = t_count.div_ceil(nthreads);
        let mut done = 0usize;
        while done < t_count {
            let tc = per.min(t_count - done);
            jobs.push(mk(t_start + done, tc, 0, heads));
            done += tc;
        }
    }
    crate::pool::pool().submit(&jobs).map_err(|e| e.to_string())
}

pub(crate) fn do_matvec(m: &Model, ti: usize, x: &[f32], dst: &mut [f32], ws: &mut quant::Workspace) -> Res<()> {
    let t: &TensorInfo = &m.tensors()[ti];
    let cols = t.dims[0] as usize;
    let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
    quant::matvec(t.ty, m.tensor_bytes(t), rows, cols, x, dst, ws)
        .map_err(|e| format!("matvec {}: {e}", t.name))
}

pub(crate) fn do_matmat(m: &Model, ti: usize, x: &[f32], t_count: usize, dst: &mut [f32],
             ws: &mut quant::Workspace) -> Res<()> {
    let t: &TensorInfo = &m.tensors()[ti];
    let cols = t.dims[0] as usize;
    let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
    quant::matmat(t.ty, m.tensor_bytes(t), rows, cols, x, t_count, dst, ws)
        .map_err(|e| format!("matmat {}: {e}", t.name))
}

pub(crate) fn do_add_bias(m: &Model, ti: Option<usize>, dst: &mut [f32], scratch: &mut [f32]) -> Res<()> {
    let Some(ti) = ti else { return Ok(()) };
    let t = &m.tensors()[ti];
    quant::add_dequantized(t.ty, m.tensor_bytes(t), dst, scratch)
        .map_err(|e| format!("bias {}: {e}", t.name))
}

pub(crate) fn do_rmsnorm(m: &Model, ti: usize, eps: f32, x: &[f32], dst: &mut [f32], w: &mut [f32]) -> Res<()> {
    let t = &m.tensors()[ti];
    quant::dequant_row(t.ty, m.tensor_bytes(t), &mut w[..x.len()])
        .map_err(|e| format!("norm {}: {e}", t.name))?;
    rmsnorm_into(x, &w[..x.len()], eps, dst);
    Ok(())
}

impl<'m> Qwen2<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if !matches!(cfg.arch.as_str(), "qwen2" | "qwen3" | "llama" | "smollm3") {
            return Err(format!("qwen2 module: unsupported arch {}", cfg.arch));
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let layers = crate::config::resolve_layers(m, cfg.block_count)?;
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let kv_dim = (cfg.head_count_kv * cfg.head_dim()) as usize;
        if kv_dim % 32 != 0 {
            return Err(format!("qwen2: kv_dim {kv_dim} not a multiple of 32 (Q8 KV scales are per-32-block; audit F3)"));
        }
        // Partial rotary (F2): rotate only the first n_rot dims (ggml
        // n_dims semantics: theta_scale = base^(-2/n_rot), pair offset
        // n_rot/2, remaining dims passthrough). A differing SWA width is
        // not implemented here — loud error instead of silent full rotary.
        let hd_all = cfg.head_dim() as usize;
        let n_rot = cfg.rope_dim_count.map(|v| v as usize).unwrap_or(hd_all);
        if n_rot == 0 || n_rot % 2 != 0 || n_rot > hd_all {
            return Err(format!("qwen2: rope dimension_count {n_rot} invalid for head_dim {hd_all}"));
        }
        if let Some(swa) = cfg.rope_dim_count_swa {
            if swa as usize != n_rot {
                return Err(format!("qwen2: rope dimension_count_swa {swa} != dimension_count {n_rot} (partial SWA rotary width not implemented)"));
            }
        }
        // q_dim may differ from embd when key_length is explicit (hd != embd/heads).
        let q_dim = (cfg.head_count * cfg.head_dim()) as usize;
        let nl = cfg.block_count as usize;
        let rope_half = (cfg.head_dim() / 2) as usize;
        Ok(Qwen2 {
            m, cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            kv_cap,
            kv_k_codes: vec![0; nl * kv_cap * kv_dim],
            kv_k_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            kv_v_codes: vec![0; nl * kv_cap * kv_dim],
            kv_v_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            x: vec![0.0; embd], h: vec![0.0; embd], tmp: vec![0.0; embd],
            q: vec![0.0; q_dim], k: vec![0.0; kv_dim], v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim], gate: vec![0.0; ff], up: vec![0.0; ff], mid: vec![0.0; ff],
            norm_w: vec![0.0; embd], scores: vec![0.0; kv_cap],
            rope_cos: vec![0.0; rope_half],
            rope_sin: vec![0.0; rope_half],
            rope_cos_swa: vec![0.0; rope_half],
            rope_sin_swa: vec![0.0; rope_half],
            n_rot,
            ws: quant::Workspace::new(), logits: vec![0.0; vocab],
        })
    }

    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn vocab(&self) -> usize { self.vocab }

    fn rope_rotate(v: &mut [f32], heads: usize, hd: usize, n_rot: usize, cos: &[f32], sin: &[f32], interleaved: bool) {
        let half = n_rot / 2;
        for h in 0..heads {
            let base = h * hd;
            for i in 0..half {
                let (ia, ib) = if interleaved { (base + 2 * i, base + 2 * i + 1) } else { (base + i, base + i + half) };
                let (a, b) = (v[ia], v[ib]);
                let (c, s) = (cos[i], sin[i]);
                v[ia] = a * c - b * s;
                v[ib] = b * c + a * s;
            }
        }
    }

    /// One decode step. Returns borrowed logits (valid until next call).
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<&[f32]> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        self.embed_pos(token_id, pos)?;
        self.run_layers(0..self.layers.len(), pos)?;
        self.finish_logits()
    }

    /// Embedding lookup + rope tables for one position (split-decode prefix).
    pub fn embed_pos(&mut self, token_id: u32, pos: usize) -> Res<()> {
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        // embedding row
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
        }
        // rope tables (main + SWA variant when a different SWA base is configured)
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, self.n_rot);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), self.n_rot)
        } else { (Vec::new(), 1.0) };
        for i in 0..freqs_main.len() {
            let ang = pos as f32 * freqs_main[i];
            self.rope_cos[i] = ang.cos() * attn_main;
            self.rope_sin[i] = ang.sin() * attn_main;
            if need_swa_rope {
                let ang_s = pos as f32 * freqs_swa[i];
                self.rope_cos_swa[i] = ang_s.cos() * attn_swa;
                self.rope_sin_swa[i] = ang_s.sin() * attn_swa;
            }
        }
        Ok(())
    }

    /// Run decoder layers [range] for the embedded token at pos (x in self.x).
    pub fn run_layers(&mut self, range: std::ops::Range<usize>, pos: usize) -> Res<()> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));

        for li in range {
            let l = self.layers[li];
            // ---- attention ----
            do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.attn_q, &self.h, &mut self.q, &mut self.ws)?;
            do_add_bias(self.m, l.attn_q_b, &mut self.q, &mut self.ws.scratch)?;
            if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                eprintln!("CPU L0 h[0..4]={:?} q[0..4]={:?}", &self.h[..4], &self.q[..4]);
            }
            do_matvec(self.m, l.attn_k, &self.h, &mut self.k, &mut self.ws)?;
            do_add_bias(self.m, l.attn_k_b, &mut self.k, &mut self.ws.scratch)?;
            do_matvec(self.m, l.attn_v, &self.h, &mut self.v, &mut self.ws)?;
            do_add_bias(self.m, l.attn_v_b, &mut self.v, &mut self.ws.scratch)?;
            // Qwen3 QK-norm (per-head RMSNorm before RoPE; absent on qwen2)
            if let Some(ti) = l.attn_q_norm {
                let t = &self.m.tensors()[ti];
                quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                let w: Vec<f32> = self.norm_w[..hd].to_vec();
                for h in 0..heads { qk_norm_inplace(&mut self.q[h * hd..(h + 1) * hd], &w, eps); }
            }
            if let Some(ti) = l.attn_k_norm {
                let t = &self.m.tensors()[ti];
                quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                let w: Vec<f32> = self.norm_w[..hd].to_vec();
                for h in 0..kv_heads { qk_norm_inplace(&mut self.k[h * hd..(h + 1) * hd], &w, eps); }
            }
            if !self.cfg.is_no_rope_layer(li) {
                if need_swa_rope && self.cfg.is_swa(li) {
                    Self::rope_rotate(&mut self.q, heads, hd, self.n_rot, &self.rope_cos_swa, &self.rope_sin_swa, self.cfg.rope_interleaved);
                    Self::rope_rotate(&mut self.k, kv_heads, hd, self.n_rot, &self.rope_cos_swa, &self.rope_sin_swa, self.cfg.rope_interleaved);
                } else {
                    Self::rope_rotate(&mut self.q, heads, hd, self.n_rot, &self.rope_cos, &self.rope_sin, self.cfg.rope_interleaved);
                    Self::rope_rotate(&mut self.k, kv_heads, hd, self.n_rot, &self.rope_cos, &self.rope_sin, self.cfg.rope_interleaved);
                }
            }
            let kv_off = (li * self.kv_cap + pos) * kv_dim;
            let kv_soff = (li * self.kv_cap + pos) * (kv_dim / 32);
            for c in 0..kv_dim / 32 {
                self.kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.k[c * 32..(c + 1) * 32], &mut self.kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                self.kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.v[c * 32..(c + 1) * 32], &mut self.kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
            }
            let scale = (hd as f32).sqrt().recip();
            // SWA clamp (HF mask: kv > q - window): first visible position.
            let start = match self.cfg.layer_window(li) {
                Some(w) => (pos + 1).saturating_sub(w as usize),
                None => 0,
            };
            // Parallel-heads decode attention (pool; bitwise vs serial —
            // see attn_heads_range). Serial fallback below crossover.
            let attn_par = attn_par_on() && pos >= ATTN_PAR_MIN_POS && heads >= 2
                && crate::pool::decode_threads() > 1;
            if attn_par {
                let lo = li * self.kv_cap * kv_dim;
                let so = li * self.kv_cap * (kv_dim / 32);
                run_attn_parallel(
                    self.q.as_ptr() as usize, heads * hd, hd, heads * hd,
                    unsafe { self.kv_k_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_k_scales.as_ptr().add(so) } as usize,
                    unsafe { self.kv_v_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_v_scales.as_ptr().add(so) } as usize,
                    self.attn.as_mut_ptr() as usize, 0, 0,
                    self.kv_cap, kv_dim, hd, group,
                    pos, 0, 1, heads,
                    self.cfg.layer_window(li).unwrap_or(0) as usize,
                    scale, 0.0, true)?;
            } else {
            for head in 0..heads {
                let kvh = head / group;
                let qb = head * hd;
                for t in start..=pos {
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    let s = kv_dot(&self.q[qb..qb + hd], &self.kv_k_codes[row..row + kv_dim],
                                   &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                    self.scores[t] = s * scale;
                }
                softmax(&mut self.scores[start..=pos]);
                self.attn[qb..qb + hd].fill(0.0);
                for t in start..=pos {
                    let p = self.scores[t];
                    if p == 0.0 { continue; }
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    let (dst, vc, vs) = (&mut self.attn[qb..qb + hd],
                                         &self.kv_v_codes[row..row + kv_dim],
                                         &self.kv_v_scales[srow..srow + kv_dim / 32]);
                    kv_accum(dst, p, vc, vs, kvh * hd, hd);
                }
            }
            }
            do_matvec(self.m, l.attn_out, &self.attn, &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.x[i] += self.tmp[i]; }
            // ---- ffn ----
            do_rmsnorm(self.m, l.ffn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.ffn_gate, &self.h, &mut self.gate, &mut self.ws)?;
            do_matvec(self.m, l.ffn_up, &self.h, &mut self.up, &mut self.ws)?;
            for i in 0..ff {
                let g = self.gate[i];
                self.mid[i] = (g / (1.0 + (-g).exp())) * self.up[i];
            }
            do_matvec(self.m, l.ffn_down, &self.mid, &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.x[i] += self.tmp[i]; }
            if li < 3 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                eprintln!("CPU L{li} x[0..4]={:?}", &self.x[..4]);
            }
        }
        Ok(())
    }

    /// Final norm + lm_head for the current hidden state.
    pub fn finish_logits(&mut self) -> Res<&[f32]> {
        let eps = self.cfg.norm_rms_eps as f32;
        do_rmsnorm(self.m, self.output_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, self.output, &self.h, &mut self.logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut self.logits, &mut self.ws.scratch)?;
        Ok(&self.logits)
    }

    /// Current hidden state (split-decode handoff).
    pub fn take_hidden(&self) -> Vec<f32> { self.x.clone() }
    pub fn set_hidden(&mut self, x: &[f32]) -> Res<()> {
        if x.len() != self.x.len() { return Err("hidden size mismatch".into()); }
        self.x.copy_from_slice(x);
        Ok(())
    }

    /// Batched prefill: process all prompt tokens layer-by-layer with GEMM
    /// weights read once. Fills KV cache at start_pos.., returns logits for
    /// the LAST prompt token only (earlier logits are never needed).
    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool,
                            range: std::ops::Range<usize>, x_in: Option<Vec<f32>>,
                            skip_head: bool) -> Res<(Vec<f32>, Vec<f32>)> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        let t_count = ids.len();
        if start_pos + t_count > self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let half = hd / 2;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let q_dim = heads * hd;
        let mut x = vec![0.0f32; t_count * embd];
        let mut h = vec![0.0f32; t_count * embd];
        let mut q = vec![0.0f32; t_count * q_dim];
        let mut k = vec![0.0f32; t_count * kv_dim];
        let mut v = vec![0.0f32; t_count * kv_dim];
        let mut a = vec![0.0f32; t_count * q_dim];
        let mut g = vec![0.0f32; t_count * ff];
        let mut u = vec![0.0f32; t_count * ff];
        let mut cos = vec![0.0f32; t_count * half];
        let mut sin = vec![0.0f32; t_count * half];
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, self.n_rot);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), self.n_rot)
        } else { (Vec::new(), 1.0) };
        let mut cos_swa = vec![0.0f32; t_count * half];
        let mut sin_swa = vec![0.0f32; t_count * half];
        // embedding rows (or caller-provided hidden states for split decode)
        if let Some(xin) = x_in {
            if xin.len() != t_count * embd { return Err("prompt x_in size mismatch".into()); }
            x = xin;
        } else {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            for (idx, &id) in ids.iter().enumerate() {
                if id as usize >= self.vocab { return Err("token id out of vocab".into()); }
                let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                quant::dequant_row(t.ty, row, &mut x[idx * embd..(idx + 1) * embd])
                    .map_err(|e| e.to_string())?;
            }
        }
        // rope tables for all positions in block
        for idx in 0..t_count {
            let pos = start_pos + idx;
            for i in 0..freqs_main.len() {
                let ang = pos as f32 * freqs_main[i];
                cos[idx * half + i] = ang.cos() * attn_main;
                sin[idx * half + i] = ang.sin() * attn_main;
                if need_swa_rope {
                    let ang_s = pos as f32 * freqs_swa[i];
                    cos_swa[idx * half + i] = ang_s.cos() * attn_swa;
                    sin_swa[idx * half + i] = ang_s.sin() * attn_swa;
                }
            }
        }
        for li in range.clone() {
            let l = self.layers[li];
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.attn_q, &h, t_count, &mut q, &mut self.ws)?;
            do_matmat(self.m, l.attn_k, &h, t_count, &mut k, &mut self.ws)?;
            do_matmat(self.m, l.attn_v, &h, t_count, &mut v, &mut self.ws)?;
            // Qwen3 QK-norm weights (dequantised once per layer)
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
            for t in 0..t_count {
                do_add_bias(self.m, l.attn_q_b, &mut q[t * q_dim..(t + 1) * q_dim], &mut self.ws.scratch)?;
                do_add_bias(self.m, l.attn_k_b, &mut k[t * kv_dim..(t + 1) * kv_dim], &mut self.ws.scratch)?;
                do_add_bias(self.m, l.attn_v_b, &mut v[t * kv_dim..(t + 1) * kv_dim], &mut self.ws.scratch)?;
                if let Some(w) = &qnw {
                    for hh in 0..heads {
                        qk_norm_inplace(&mut q[t * q_dim + hh * hd..t * q_dim + (hh + 1) * hd], w, eps);
                    }
                }
                if let Some(w) = &knw {
                    for hh in 0..kv_heads {
                        qk_norm_inplace(&mut k[t * kv_dim + hh * hd..t * kv_dim + (hh + 1) * hd], w, eps);
                    }
                }
                if !self.cfg.is_no_rope_layer(li) {
                    if need_swa_rope && self.cfg.is_swa(li) {
                        Self::rope_rotate(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd, self.n_rot,
                                          &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                        Self::rope_rotate(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd, self.n_rot,
                                          &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                    } else {
                        Self::rope_rotate(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd, self.n_rot,
                                          &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                        Self::rope_rotate(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd, self.n_rot,
                                          &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                    }
                }
                let off = (li * self.kv_cap + start_pos + t) * kv_dim;
                let soff = (li * self.kv_cap + start_pos + t) * (kv_dim / 32);
                for c in 0..kv_dim / 32 {
                    self.kv_k_scales[soff + c] = quant::quantize_q8_0_block(
                        &k[t * kv_dim + c * 32..t * kv_dim + (c + 1) * 32],
                        &mut self.kv_k_codes[off + c * 32..off + (c + 1) * 32]);
                    self.kv_v_scales[soff + c] = quant::quantize_q8_0_block(
                        &v[t * kv_dim + c * 32..t * kv_dim + (c + 1) * 32],
                        &mut self.kv_v_codes[off + c * 32..off + (c + 1) * 32]);
                }
            }
            let scale = (hd as f32).sqrt().recip();
            // Parallel prefill attention (pool; split over query rows,
            // per-(t,head) order identical to serial -> bitwise).
            let attn_work = t_count.saturating_mul(start_pos + t_count / 2);
            if attn_par_on() && attn_work >= ATTN_PAR_MIN_WORK
                && crate::pool::prefill_threads() > 1 {
                let lo = li * self.kv_cap * kv_dim;
                let so = li * self.kv_cap * (kv_dim / 32);
                run_attn_parallel(
                    q.as_ptr() as usize, q_dim, hd, q_dim,
                    unsafe { self.kv_k_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_k_scales.as_ptr().add(so) } as usize,
                    unsafe { self.kv_v_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_v_scales.as_ptr().add(so) } as usize,
                    a.as_mut_ptr() as usize, 0, 0,
                    self.kv_cap, kv_dim, hd, group,
                    start_pos, 0, t_count, heads,
                    self.cfg.layer_window(li).unwrap_or(0) as usize,
                    scale, 0.0, false)?;
            } else {
            for t in 0..t_count {
                let pos = start_pos + t;
                let start = match self.cfg.layer_window(li) {
                    Some(w) => (pos + 1).saturating_sub(w as usize),
                    None => 0,
                };
                for head in 0..heads {
                    let kvh = head / group;
                    let qb = head * hd;
                    for tt in start..=pos {
                        let row = (li * self.kv_cap + tt) * kv_dim;
                        let srow = (li * self.kv_cap + tt) * (kv_dim / 32);
                        let s = kv_dot(&q[t * q_dim + qb..t * q_dim + qb + hd],
                                       &self.kv_k_codes[row..row + kv_dim],
                                       &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                        self.scores[tt] = s * scale;
                    }
                    softmax(&mut self.scores[start..=pos]);
                    a[t * q_dim + qb..t * q_dim + qb + hd].fill(0.0);
                    for tt in start..=pos {
                        let p = self.scores[tt];
                        if p == 0.0 { continue; }
                        let row = (li * self.kv_cap + tt) * kv_dim;
                        let srow = (li * self.kv_cap + tt) * (kv_dim / 32);
                        let vc = &self.kv_v_codes[row..row + kv_dim];
                        let vs = &self.kv_v_scales[srow..srow + kv_dim / 32];
                        kv_accum(&mut a[t * q_dim + qb..t * q_dim + qb + hd], p, vc, vs, kvh * hd, hd);
                    }
                }
            }
            }
            do_matmat(self.m, l.attn_out, &a, t_count, &mut h, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += h[i]; }
            for t in 0..t_count {
                do_rmsnorm(self.m, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.ffn_gate, &h, t_count, &mut g, &mut self.ws)?;
            do_matmat(self.m, l.ffn_up, &h, t_count, &mut u, &mut self.ws)?;
            for i in 0..t_count * ff {
                let gv = g[i];
                g[i] = (gv / (1.0 + (-gv).exp())) * u[i];
            }
            do_matmat(self.m, l.ffn_down, &g, t_count, &mut h, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += h[i]; }
        }
        if range.end != self.layers.len() || skip_head {
            // Split-decode prefix: no head; caller continues on other backend.
            // skip_head: embedding callers discard logits entirely (the
            // tied lm_head matvec over vocab is pure waste there).
            return Ok((Vec::new(), x));
        }
        if all_logits {
            for t in 0..t_count {
                do_rmsnorm(self.m, self.output_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            let mut all = vec![0.0f32; t_count * self.vocab];
            do_matmat(self.m, self.output, &h, t_count, &mut all, &mut self.ws)?;
            for t in 0..t_count {
                do_add_bias(self.m, self.output_bias,
                            &mut all[t * self.vocab..(t + 1) * self.vocab], &mut self.ws.scratch)?;
            }
            return Ok((all, x));
        }
        let last = (t_count - 1) * embd;
        do_rmsnorm(self.m, self.output_norm, eps, &x[last..last + embd], &mut self.h, &mut self.norm_w)?;
        let mut logits = vec![0.0f32; self.vocab];
        do_matvec(self.m, self.output, &self.h, &mut logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut logits, &mut self.ws.scratch)?;
        Ok((logits, x))
    }

    /// Batched prompt over a layer range (split decode). With x_in=None the
    /// embedding is computed here; returns (logits-if-final-range, hidden).
    pub fn forward_prompt_range(&mut self, ids: &[u32], start_pos: usize, all_logits: bool,
                                range: std::ops::Range<usize>, x_in: Option<Vec<f32>>) -> Res<(Vec<f32>, Vec<f32>)> {
        self.forward_prompt_inner(ids, start_pos, all_logits, range, x_in, false)
    }

    /// Hidden rows for every position ([T][embd], pre-final-norm) with no
    /// lm_head computation — the embedding path. Generation numerics are
    /// untouched (all generation callers pass skip_head=false above).
    pub fn forward_prompt_hidden(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        Ok(self.forward_prompt_inner(ids, start_pos, false, 0..self.layers.len(), None, true)?.1)
    }

    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false, 0..self.layers.len(), None, false)?.0;
        Ok(&self.logits)
    }

    /// Logits for every input position ([T][vocab]) — speculative verify.
    pub fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        Ok(self.forward_prompt_inner(ids, start_pos, true, 0..self.layers.len(), None, false)?.0)
    }
}

/// Dot product of a query head against one Q8_0 KV row. `codes`/`scales` are
/// the full position row (kv_dim codes, kv_dim/32 scales); `kvh_off` is the
/// head's element offset within the row. Handles head_dim % 32 != 0 (scales
/// are per-32 over the flattened row, so a head may span partial blocks).
pub(crate) fn kv_dot(qh: &[f32], codes: &[i8], scales: &[u16], kvh_off: usize, hd: usize) -> f32 {
    let mut s = 0f32;
    if hd % 32 == 0 {
        for c in 0..hd / 32 {
            let sc = quant::f16_to_f32(scales[kvh_off / 32 + c]);
            for j in 0..32 {
                s += qh[c * 32 + j] * codes[kvh_off + c * 32 + j] as f32 * sc;
            }
        }
    } else {
        for j in 0..hd {
            let idx = kvh_off + j;
            s += qh[j] * codes[idx] as f32 * quant::f16_to_f32(scales[idx / 32]);
        }
    }
    s
}

/// dst[j] += p * V_row[kvh_off + j] (Q8_0 dequantised).
pub(crate) fn kv_accum(dst: &mut [f32], p: f32, codes: &[i8], scales: &[u16], kvh_off: usize, hd: usize) {
    if hd % 32 == 0 {
        for c in 0..hd / 32 {
            let sc = quant::f16_to_f32(scales[kvh_off / 32 + c]);
            for j in 0..32 {
                dst[c * 32 + j] += p * codes[kvh_off + c * 32 + j] as f32 * sc;
            }
        }
    } else {
        for j in 0..hd {
            let idx = kvh_off + j;
            dst[j] += p * codes[idx] as f32 * quant::f16_to_f32(scales[idx / 32]);
        }
    }
}

pub fn qk_norm_inplace(v: &mut [f32], w: &[f32], eps: f32) {
    let ms: f32 = v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32;
    let inv = (ms + eps).sqrt().recip();
    for (x, wi) in v.iter_mut().zip(w) { *x *= inv * wi; }
}

pub fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, dst: &mut [f32]) {
    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (ms + eps).sqrt().recip();
    for i in 0..x.len() { dst[i] = x[i] * inv * w[i]; }
}

pub fn softmax(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() { *x = (*x - max).exp(); sum += *x; }
    if sum > 0.0 { for x in v.iter_mut() { *x /= sum; } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rmsnorm_known() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let mut out = [0f32; 4];
        rmsnorm_into(&x, &w, 0.0, &mut out);
        let inv = (30.0f32 / 4.0).sqrt().recip();
        assert!((out[0] - inv).abs() < 1e-6);
        assert!((out[3] - 4.0 * inv).abs() < 1e-6);
    }
    #[test]
    fn rope_rotation_formula() {
        // hd=4, halves [1,2]|[3,4], cos=0.5 sin=0.866 per pair
        let mut v = [1.0f32, 2.0, 3.0, 4.0];
        Qwen2::rope_rotate(&mut v, 1, 4, 4, &[0.5, 0.5], &[0.8660254, 0.8660254], false);
        // Interleaved (llama/smollm3 GGUF layout): pairs (0,1),(2,3)
        let mut vi = [1.0f32, 2.0, 3.0, 4.0];
        Qwen2::rope_rotate(&mut vi, 1, 4, 4, &[0.5, 0.5], &[0.8660254, 0.8660254], true);
        // Partial rotary (F2): hd=8, n_rot=4 — only pair (0,2) rotates
        // (NeoX offset n_rot/2=2); dims 4..8 passthrough untouched.
        let mut vp = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        Qwen2::rope_rotate(&mut vp, 1, 8, 4, &[0.5, 0.5], &[0.8660254, 0.8660254], false);
        assert!((vp[0] - (0.5 - 3.0 * 0.8660254)).abs() < 1e-6);
        assert!((vp[2] - (1.5 + 0.8660254)).abs() < 1e-6);
        assert!((vp[1] - (1.0 - 4.0 * 0.8660254)).abs() < 1e-6);
        assert!((vp[3] - (2.0 + 2.0 * 0.8660254)).abs() < 1e-6);
        assert_eq!(&vp[4..], &[5.0, 6.0, 7.0, 8.0]);
        assert!((vi[0] - (0.5 - 2.0 * 0.8660254)).abs() < 1e-6);
        assert!((vi[1] - (2.0 * 0.5 + 0.8660254)).abs() < 1e-6);
        assert!((vi[2] - (3.0 * 0.5 - 4.0 * 0.8660254)).abs() < 1e-6);
        assert!((v[0] - (0.5 - 3.0 * 0.8660254)).abs() < 1e-6);
        assert!((v[2] - (1.5 + 0.8660254)).abs() < 1e-6);
    }
    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1.0f32, 2.0, 3.0];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(v[2] > v[0]);
    }
}
