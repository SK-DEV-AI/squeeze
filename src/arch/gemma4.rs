//! Gemma4 dense forward (CPU), text-only. Equations derived independently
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
//! - FFN: GeGLU (erf GELU, ggml parity like gemma.rs), per-layer FFN
//!   widths (shared-KV tail is double-wide).
//! - Prompt path is token-by-token for now (correctness first; batched
//!   prefill is a perf follow-up — decode-step equations are shared).

use crate::config::{ArchConfig, Gemma4Globals, Gemma4LayerTensors};
use crate::gguf::Model;
use crate::quant;
use super::qwen2::{do_add_bias, do_matvec, do_rmsnorm, kv_accum, kv_dot, qk_norm_inplace, softmax};

type Res<T> = Result<T, String>;

/// erf approximation (Abramowitz-Stegun 7.1.26) — same as arch::gemma.
fn erf_approx(x: f32) -> f32 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}
fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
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
            if hd_swa > 0 && cfg.rope_freq_base_swa.is_some() {
                let (freqs_swa, attn_swa) = cfg.rope_freqs(cfg.rope_freq_base_swa.unwrap(), hd_swa);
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
                self.mid[i] = gelu_erf(self.gate[i]) * self.up[i];
            }
            do_matvec(self.m, l.ffn_down, &self.mid[..ff], &mut self.tmp, &mut self.ws)?;
            do_rmsnorm(self.m, l.ffn_post_norm, eps, &self.tmp, &mut self.h, &mut self.norm_w)?;
            for i in 0..embd { self.x[i] += self.h[i]; }
            // ---- per-layer embedding residual ----
            if ple_dim > 0 {
                if let (Some(gti), Some(pti), Some(nti)) = (l.per_layer_inp_gate, l.per_layer_proj, l.per_layer_post_norm) {
                    do_matvec(self.m, gti, &self.x, &mut self.ple_gate, &mut self.ws)?;
                    for j in 0..ple_dim {
                        self.ple_gate[j] = gelu_erf(self.ple_gate[j]) * self.ple_all[li * ple_dim + j];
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

    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        let mut out: Vec<f32> = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let logits = self.forward_token(id, start_pos + i)?.to_vec();
            if all_logits { out.extend_from_slice(&logits); }
            else if i + 1 == ids.len() { out = logits; }
        }
        if ids.is_empty() { return Err("empty prompt".into()); }
        Ok(out)
    }

    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false)?;
        Ok(&self.logits)
    }

    pub fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, true)
    }
}
