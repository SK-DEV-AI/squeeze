//! Gemma2/Gemma3 dense forward (CPU), text-only.
//! Equations derived from HF modeling_gemma3.py / modeling_gemma2.py and
//! cross-checked against vendored llama.cpp src/models/gemma{2,3}.cpp:
//! - RMSNorm weights in GGUF are pre-folded (+1 applied at conversion), so
//!   runtime norm is the standard x * rsqrt(var+eps) * w.
//! - Embedding scaled by sqrt(hidden_size) (f32).
//! - Four norms per layer: input, post-attention, pre-FFN, post-FFN
//!   (post norms apply to the branch output BEFORE the residual add).
//! - Gemma3 only: per-head QK RMSNorm before RoPE.
//! - Attention scale: 1/sqrt(head_dim), except the 27B shapes
//!   (gemma2: 46 layers, gemma3: 62 layers) where llama.cpp uses
//!   1/sqrt(embedding/heads) — mirrors HF query_pre_attn_scalar there.
//! - Optional attn/final logit softcapping: sc * tanh(x / sc).
//! - FFN: GeGLU with ggml_gelu (tanh approximation; HF
//!   `hidden_activation="gelu_pytorch_tanh"` and llama.cpp `LLM_FFN_GELU`
//!   agree on this form — audit3 H1: erf here was a misreading, fixed).

use crate::config::{ArchConfig, LayerTensors};
use crate::gguf::Model;
use crate::quant;
use super::qwen2::{attn_par_on, do_add_bias, do_matmat, do_matvec, do_rmsnorm, kv_accum, kv_dot,
                     qk_norm_inplace, run_attn_parallel, softmax, ATTN_PAR_MIN_POS, ATTN_PAR_MIN_WORK};

pub struct Gemma<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    layers: Vec<LayerTensors>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    kv_cap: usize,
    attn_scale: f32,
    kv_k_codes: Vec<i8>,
    kv_k_scales: Vec<u16>,
    kv_v_codes: Vec<i8>,
    kv_v_scales: Vec<u16>,
    x: Vec<f32>, h: Vec<f32>, tmp: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
    attn: Vec<f32>, gate: Vec<f32>, up: Vec<f32>, mid: Vec<f32>,
    norm_w: Vec<f32>, scores: Vec<f32>, rope_cos: Vec<f32>, rope_sin: Vec<f32>,
    rope_cos_swa: Vec<f32>, rope_sin_swa: Vec<f32>,
    ws: quant::Workspace, logits: Vec<f32>,
}

type Res<T> = Result<T, String>;

/// ggml_gelu_f32 (tanh approximation, ggml-cpu/vec.h:995): the form both
/// primaries use for Gemma FFN (HF gelu_pytorch_tanh ≡ llama LLM_FFN_GELU).
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * x * (1.0 + 0.044715 * x * x)).tanh())
}

impl<'m> Gemma<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "gemma2" && cfg.arch != "gemma3" {
            return Err(format!("gemma module: unsupported arch {}", cfg.arch));
        }
        // Post-norm tensors are required by the Gemma equations; resolve_layers
        // records them as Option for dense-family sharing — require presence.
        let layers = crate::config::resolve_layers(m, cfg.block_count)?;
        for (i, l) in layers.iter().enumerate() {
            if l.attn_post_norm.is_none() || l.ffn_post_norm.is_none() {
                return Err(format!("gemma layer {i}: missing post-norm tensors"));
            }
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let kv_dim = (cfg.head_count_kv * cfg.head_dim()) as usize;
        if kv_dim % 32 != 0 {
            return Err(format!("gemma: kv_dim {kv_dim} not a multiple of 32 (Q8 KV scales are per-32-block; audit F3)"));
        }
        let nl = cfg.block_count as usize;
        let rope_half = (cfg.head_dim() / 2) as usize;
        // llama.cpp rule (gemma2.cpp/gemma3.cpp load_arch_hparams): 27B shapes
        // scale by embedding/heads, everything else by head_dim.
        let is_27b = (cfg.arch == "gemma3" && cfg.block_count == 62)
            || (cfg.arch == "gemma2" && cfg.block_count == 46);
        let attn_scale = if is_27b {
            1.0 / (cfg.embedding_length as f32 / cfg.head_count.max(1) as f32).sqrt()
        } else {
            1.0 / (cfg.head_dim() as f32).sqrt()
        };
        let q_dim = cfg.head_count as usize * cfg.head_dim() as usize;
        Ok(Gemma {
            m, cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            kv_cap, attn_scale,
            kv_k_codes: vec![0; nl * kv_cap * kv_dim],
            kv_k_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            kv_v_codes: vec![0; nl * kv_cap * kv_dim],
            kv_v_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            x: vec![0.0; embd], h: vec![0.0; embd], tmp: vec![0.0; embd],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim], v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            gate: vec![0.0; ff], up: vec![0.0; ff], mid: vec![0.0; ff],
            norm_w: vec![0.0; embd], scores: vec![0.0; kv_cap],
            rope_cos: vec![0.0; rope_half],
            rope_sin: vec![0.0; rope_half],
            rope_cos_swa: vec![0.0; rope_half],
            rope_sin_swa: vec![0.0; rope_half],
            ws: quant::Workspace::new(), logits: vec![0.0; vocab],
        })
    }

    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn vocab(&self) -> usize { self.vocab }

    fn rope_rotate(v: &mut [f32], heads: usize, hd: usize, cos: &[f32], sin: &[f32]) {
        let half = hd / 2;
        for h in 0..heads {
            let base = h * hd;
            for i in 0..half {
                let (a, b) = (v[base + i], v[base + i + half]);
                let (c, s) = (cos[i], sin[i]);
                v[base + i] = a * c - b * s;
                v[base + i + half] = b * c + a * s;
            }
        }
    }

    fn score_transform(&self, s: f32) -> f32 {
        let s = s * self.attn_scale;
        match self.cfg.attn_logit_softcap {
            Some(sc) if sc > 0.0 => (sc as f32) * (s / sc as f32).tanh(),
            _ => s,
        }
    }

    fn apply_final_softcap(logits: &mut [f32], softcap: Option<f64>) {
        if let Some(sc) = softcap {
            if sc > 0.0 {
                let sc = sc as f32;
                for l in logits.iter_mut() { *l = sc * (*l / sc).tanh(); }
            }
        }
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<&[f32]> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let emb_scale = (embd as f32).sqrt();

        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
            for v in self.x.iter_mut() { *v *= emb_scale; }
        }
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, hd);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), hd)
        } else { (Vec::new(), 1.0) };
        for i in 0..hd / 2 {
            let ang = pos as f32 * freqs_main[i];
            self.rope_cos[i] = ang.cos() * attn_main;
            self.rope_sin[i] = ang.sin() * attn_main;
            if need_swa_rope {
                let ang_s = pos as f32 * freqs_swa[i];
                self.rope_cos_swa[i] = ang_s.cos() * attn_swa;
                self.rope_sin_swa[i] = ang_s.sin() * attn_swa;
            }
        }

        for li in 0..self.layers.len() {
            let l = self.layers[li];
            do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.attn_q, &self.h, &mut self.q, &mut self.ws)?;
            do_add_bias(self.m, l.attn_q_b, &mut self.q, &mut self.ws.scratch)?;
            do_matvec(self.m, l.attn_k, &self.h, &mut self.k, &mut self.ws)?;
            do_add_bias(self.m, l.attn_k_b, &mut self.k, &mut self.ws.scratch)?;
            do_matvec(self.m, l.attn_v, &self.h, &mut self.v, &mut self.ws)?;
            do_add_bias(self.m, l.attn_v_b, &mut self.v, &mut self.ws.scratch)?;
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
            if need_swa_rope && self.cfg.is_swa(li) {
                Self::rope_rotate(&mut self.q, heads, hd, &self.rope_cos_swa, &self.rope_sin_swa);
                Self::rope_rotate(&mut self.k, kv_heads, hd, &self.rope_cos_swa, &self.rope_sin_swa);
            } else {
                Self::rope_rotate(&mut self.q, heads, hd, &self.rope_cos, &self.rope_sin);
                Self::rope_rotate(&mut self.k, kv_heads, hd, &self.rope_cos, &self.rope_sin);
            }
            let kv_off = (li * self.kv_cap + pos) * kv_dim;
            let kv_soff = (li * self.kv_cap + pos) * (kv_dim / 32);
            for c in 0..kv_dim / 32 {
                self.kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.k[c * 32..(c + 1) * 32], &mut self.kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                self.kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.v[c * 32..(c + 1) * 32], &mut self.kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
            }
            let start = match self.cfg.layer_window(li) {
                Some(w) => (pos + 1).saturating_sub(w as usize),
                None => 0,
            };
            // Parallel-heads decode attention (pool; bitwise vs serial).
            if attn_par_on() && pos >= ATTN_PAR_MIN_POS && heads >= 2
                && crate::pool::decode_threads() > 1 {
                let lo = li * self.kv_cap * kv_dim;
                let so = li * self.kv_cap * (kv_dim / 32);
                let softcap = self.cfg.attn_logit_softcap.filter(|&sc| sc > 0.0).unwrap_or(0.0) as f32;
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
                    self.attn_scale, softcap, true)?;
            } else {
            for head in 0..heads {
                let kvh = head / group;
                let qb = head * hd;
                for t in start..=pos {
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    let s = kv_dot(&self.q[qb..qb + hd], &self.kv_k_codes[row..row + kv_dim],
                                   &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                    self.scores[t] = self.score_transform(s);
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
            // post-attention norm on the branch output, then residual add
            do_rmsnorm(self.m, l.attn_post_norm.unwrap(), eps, &self.tmp, &mut self.h, &mut self.norm_w)?;
            for i in 0..embd { self.x[i] += self.h[i]; }
            // ---- ffn ----
            do_rmsnorm(self.m, l.ffn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.ffn_gate, &self.h, &mut self.gate, &mut self.ws)?;
            do_matvec(self.m, l.ffn_up, &self.h, &mut self.up, &mut self.ws)?;
            for i in 0..ff {
                self.mid[i] = gelu_tanh(self.gate[i]) * self.up[i];
            }
            do_matvec(self.m, l.ffn_down, &self.mid, &mut self.tmp, &mut self.ws)?;
            do_rmsnorm(self.m, l.ffn_post_norm.unwrap(), eps, &self.tmp, &mut self.h, &mut self.norm_w)?;
            for i in 0..embd { self.x[i] += self.h[i]; }
        }
        do_rmsnorm(self.m, self.output_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, self.output, &self.h, &mut self.logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut self.logits, &mut self.ws.scratch)?;
        let sc = self.cfg.final_logit_softcap;
        Self::apply_final_softcap(&mut self.logits, sc);
        Ok(&self.logits)
    }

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
        let emb_scale = (embd as f32).sqrt();
        let q_dim = heads * hd;
        let mut x = vec![0.0f32; t_count * embd];
        let mut h = vec![0.0f32; t_count * embd];
        let mut q = vec![0.0f32; t_count * q_dim];
        let mut k = vec![0.0f32; t_count * kv_dim];
        let mut v = vec![0.0f32; t_count * kv_dim];
        let mut a = vec![0.0f32; t_count * q_dim];
        let mut p = vec![0.0f32; t_count * embd];
        let mut g = vec![0.0f32; t_count * ff];
        let mut u = vec![0.0f32; t_count * ff];
        let mut cos = vec![0.0f32; t_count * half];
        let mut sin = vec![0.0f32; t_count * half];
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, hd);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), hd)
        } else { (Vec::new(), 1.0) };
        let mut cos_swa = vec![0.0f32; t_count * half];
        let mut sin_swa = vec![0.0f32; t_count * half];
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
                let overridden = ov.clone().next().is_some_and(|(oi, _)| *oi == idx);
                if overridden {
                    let (_, orow) = ov.next().unwrap();
                    if orow.len() != embd {
                        return Err(format!("image embedding row {idx}: {} dims, want {embd}", orow.len()));
                    }
                    x[idx * embd..(idx + 1) * embd].copy_from_slice(orow);
                } else {
                    let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                    quant::dequant_row(t.ty, row, &mut x[idx * embd..(idx + 1) * embd])
                        .map_err(|e| e.to_string())?;
                    for val in x[idx * embd..(idx + 1) * embd].iter_mut() { *val *= emb_scale; }
                }
                let pos = start_pos + idx;
                for i in 0..half {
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
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.attn_q, &h, t_count, &mut q, &mut self.ws)?;
            do_matmat(self.m, l.attn_k, &h, t_count, &mut k, &mut self.ws)?;
            do_matmat(self.m, l.attn_v, &h, t_count, &mut v, &mut self.ws)?;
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
                if need_swa_rope && self.cfg.is_swa(li) {
                    Self::rope_rotate(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd,
                                      &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half]);
                    Self::rope_rotate(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd,
                                      &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half]);
                } else {
                    Self::rope_rotate(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd,
                                      &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half]);
                    Self::rope_rotate(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd,
                                      &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half]);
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
            // Parallel prefill attention (pool; bitwise vs serial).
            let attn_work = t_count.saturating_mul(start_pos + t_count / 2);
            if attn_par_on() && attn_work >= ATTN_PAR_MIN_WORK
                && crate::pool::prefill_threads() > 1 {
                let lo = li * self.kv_cap * kv_dim;
                let so = li * self.kv_cap * (kv_dim / 32);
                let softcap = self.cfg.attn_logit_softcap.filter(|&sc| sc > 0.0).unwrap_or(0.0) as f32;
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
                    self.attn_scale, softcap, false)?;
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
                        self.scores[tt] = self.score_transform(s);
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
            // post-attention norm per token (h -> p), then residual
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_post_norm.unwrap(), eps, &h[t * embd..(t + 1) * embd],
                           &mut p[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            for i in 0..t_count * embd { x[i] += p[i]; }
            for t in 0..t_count {
                do_rmsnorm(self.m, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.ffn_gate, &h, t_count, &mut g, &mut self.ws)?;
            do_matmat(self.m, l.ffn_up, &h, t_count, &mut u, &mut self.ws)?;
            for i in 0..t_count * ff {
                let gv = g[i];
                g[i] = gelu_tanh(gv) * u[i];
            }
            do_matmat(self.m, l.ffn_down, &g, t_count, &mut h, &mut self.ws)?;
            for t in 0..t_count {
                do_rmsnorm(self.m, l.ffn_post_norm.unwrap(), eps, &h[t * embd..(t + 1) * embd],
                           &mut p[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            for i in 0..t_count * embd { x[i] += p[i]; }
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
            let sc = self.cfg.final_logit_softcap;
            for t in 0..t_count {
                Self::apply_final_softcap(&mut all[t * self.vocab..(t + 1) * self.vocab], sc);
            }
            return Ok(all);
        }
        let last = (t_count - 1) * embd;
        do_rmsnorm(self.m, self.output_norm, eps, &x[last..last + embd], &mut self.h, &mut self.norm_w)?;
        let mut logits = vec![0.0f32; self.vocab];
        do_matvec(self.m, self.output, &self.h, &mut logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut logits, &mut self.ws.scratch)?;
        let sc = self.cfg.final_logit_softcap;
        Self::apply_final_softcap(&mut logits, sc);
        Ok(logits)
    }

    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false, &[])?;
        Ok(&self.logits)
    }

    /// Multimodal prefill: `overrides` maps prompt-relative positions to
    /// projector embedding rows (copied verbatim, unscaled).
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

    /// Batched prompt vs token loop on the tiny f32 fixture (final-quality
    /// lane Q): matmat reassociates vs matvec, so bitwise equality is not
    /// claimed — argmax must agree and maxdiff stays in the measured
    /// reassociation class (bound set from measurement, see report).
    #[test]
    fn prompt_matches_token_loop_tiny() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma3.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma3 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma3_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let ids = [1u32, 266, 315, 268, 277];
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma::new(&m, cfg, 64).unwrap();
        let lb = batched.forward_prompt(&ids, 0).unwrap().to_vec();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma::new(&m, cfg, 64).unwrap();
        let mut lt = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            lt = tok.forward_token(id, i).unwrap().to_vec();
        }
        let maxdiff = lb.iter().zip(&lt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("gemma3 tiny prompt-vs-tokenloop argmax batched={} token={} maxdiff={maxdiff}",
            crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert!(maxdiff < 5e-5, "prompt-vs-tokenloop maxdiff {maxdiff} outside measured class (measured 2.9e-6)");
        // all-logits path
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Gemma::new(&m, cfg, 64).unwrap();
        let ab = batched.forward_prompt_all(&ids, 0).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Gemma::new(&m, cfg, 64).unwrap();
        let mut at = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            at.extend_from_slice(tok.forward_token(id, i).unwrap());
        }
        let maxdiff = ab.iter().zip(&at).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("gemma3 tiny all-logits maxdiff={maxdiff}");
        assert!(maxdiff < 5e-5, "all-logits maxdiff {maxdiff} outside measured class (measured 3.7e-6)");
    }

    #[test]
    fn gelu_tanh_spot_and_sweep() {
        assert!(gelu_tanh(0.0).abs() < 1e-7);
        // tanh-approx gelu values (ggml_gelu_f32 reference, computed in f64):
        // gelu_tanh(1) ~= 0.8413447 (matches erf to ~1e-3); the sweep below
        // pins OUR formula to the ggml constants, not to erf.
        assert!((gelu_tanh(1.0) - 0.8413447).abs() < 2e-3, "{}", gelu_tanh(1.0));
        assert!((gelu_tanh(-1.0) + 0.15865525).abs() < 2e-3, "{}", gelu_tanh(-1.0));
        // Dense sweep vs independent f64 evaluation of the ggml formula:
        // same formula, f32 rounding class only (~1e-6 abs).
        let mut maxdiff = 0.0f32;
        for i in -800..=800 {
            let x = i as f64 * 0.01;
            let expect = (0.5 * x * (1.0 + (0.7978845608028654 * x * (1.0 + 0.044715 * x * x)).tanh())) as f32;
            let got = gelu_tanh(x as f32);
            maxdiff = maxdiff.max((got - expect).abs());
        }
        assert!(maxdiff < 2e-6, "gelu_tanh sweep maxdiff {maxdiff}");
    }

    /// Parallel-heads attention must be BITWISE identical to serial
    /// (per-head score/softmax/accumulation order unchanged; only the
    /// scores scratch is worker-local). Decode at pos>=512 (parallel
    /// crossover) and prefill T>=600, tiny-gemma3 fixture, exact equality.
    /// Env toggling is race-safe: every other test's output is identical
    /// with the parallel path on or off by construction.
    #[test]
    fn attn_parallel_bitwise_matches_serial_tiny() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma3.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma3 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma3_tiny.py");
        let ids: Vec<u32> = (0..600u32).map(|i| 1 + (i * 37) % 300).collect();
        let run_decode = |par: bool| -> Vec<f32> {
            unsafe { std::env::set_var("SQUEEZE_CPU_ATTN_PAR", if par { "1" } else { "0" }) };
            let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
            let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
            let mut g = Gemma::new(&m, cfg, 700).unwrap();
            let mut lg = Vec::new();
            for (pos, &id) in ids.iter().enumerate() {
                lg = g.forward_token(id, pos).unwrap().to_vec();
            }
            lg
        };
        let run_prompt = |par: bool| -> Vec<f32> {
            unsafe { std::env::set_var("SQUEEZE_CPU_ATTN_PAR", if par { "1" } else { "0" }) };
            let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
            let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
            let mut g = Gemma::new(&m, cfg, 700).unwrap();
            g.forward_prompt(&ids, 0).unwrap().to_vec()
        };
        let d0 = run_decode(false);
        let d1 = run_decode(true);
        assert_eq!(d0, d1, "parallel decode logits must be bitwise-identical to serial");
        let p0 = run_prompt(false);
        let p1 = run_prompt(true);
        assert_eq!(p0, p1, "parallel prefill logits must be bitwise-identical to serial");
        unsafe { std::env::remove_var("SQUEEZE_CPU_ATTN_PAR") };
    }
}

