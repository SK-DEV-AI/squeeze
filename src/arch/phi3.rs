//! Phi-3/Phi-4-mini dense forward (CPU): fused attn_qkv + fused gate/up
//! FFN (llama.cpp phi3.cpp tensor layout), partial rotary (first
//! `rope.dimension_count` of each head, NeoX halves pairing —
//! LLM_ARCH_PHI3 → LLAMA_ROPE_TYPE_NEOX in llama.cpp), Longrope scaling
//! via rope_factors_short/long tensors selected by allocated ctx
//! (llama.cpp get_rope_factors: n_ctx_seq > orig → long factors).
//! SWA is disabled upstream in llama.cpp's phi3 loader (n_swa forced 0);
//! our config resolves phi3 layers all-Full, matching that.
//! CPU-only in v1: CUDA registration deferred (trigger: CUDA phi3 graph
//! with partial-rope + longrope factors; kernels.cu untouched by design).

use crate::arch::qwen2::{attn_par_on, do_matmat, do_matvec, do_rmsnorm, kv_accum, kv_dot,
                         rmsnorm_into, run_attn_parallel, softmax, ATTN_PAR_MIN_POS, ATTN_PAR_MIN_WORK};
use crate::config::ArchConfig;
use crate::gguf::Model;
use crate::quant;

type Res<T> = Result<T, String>;

#[derive(Debug, Clone, Copy)]
struct PhiLayer {
    attn_norm: usize,
    attn_qkv: usize,
    attn_output: usize,
    ffn_norm: usize,
    ffn_up: usize,
    ffn_down: usize,
}

pub struct Phi3<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    layers: Vec<PhiLayer>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    kv_cap: usize,
    kv_k_codes: Vec<i8>,
    kv_k_scales: Vec<u16>,
    kv_v_codes: Vec<i8>,
    kv_v_scales: Vec<u16>,
    x: Vec<f32>, h: Vec<f32>, tmp: Vec<f32>,
    qkv: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
    attn: Vec<f32>, gate_up: Vec<f32>, mid: Vec<f32>,
    norm_w: Vec<f32>, scores: Vec<f32>, rope_cos: Vec<f32>, rope_sin: Vec<f32>,
    rope_freqs: Vec<f32>,
    n_rot: usize,
    ws: quant::Workspace,
    logits: Vec<f32>,
}

impl<'m> Phi3<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "phi3" {
            return Err(format!("phi3 module: unsupported arch {}", cfg.arch));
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
        let ff = cfg.feed_forward_length as usize;
        let hd = cfg.head_dim() as usize;
        let q_dim = cfg.head_count as usize * hd;
        let kv_dim = cfg.head_count_kv as usize * hd;
        if kv_dim % 32 != 0 {
            return Err(format!("phi3: kv_dim {kv_dim} not a multiple of 32 (Q8 KV)"));
        }
        let qkv_dim = q_dim + 2 * kv_dim;
        let expect_dims = |ti: usize, cols: usize, rows: usize, what: &str| -> Res<()> {
            let t = &m.tensors()[ti];
            let (c, r) = (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 });
            if c != cols || r != rows {
                return Err(format!("phi3 {what}: expected dims [{cols}, {rows}], got [{c}, {r}]"));
            }
            Ok(())
        };
        let mut layers = Vec::with_capacity(cfg.block_count as usize);
        for i in 0..cfg.block_count as usize {
            let p = |s: &str| format!("blk.{i}.{s}");
            let l = PhiLayer {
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
        let n_rot = cfg.rope_dim_count.unwrap_or(hd as u64) as usize;
        if n_rot == 0 || n_rot % 2 != 0 || n_rot > hd {
            return Err(format!("phi3: rope dimension_count {n_rot} invalid for head_dim {hd}"));
        }
        // Longrope factor selection by ALLOCATED ctx (llama.cpp
        // get_rope_factors semantics: n_ctx_seq > orig → long factors).
        let (rope_freqs, rope_attn) = cfg.rope_freqs_for_seq(cfg.rope_freq_base, n_rot, kv_cap);
        let _ = rope_attn; // applied into cos/sin tables at embed time
        let nl = layers.len();
        Ok(Phi3 {
            m, cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            kv_cap,
            kv_k_codes: vec![0; nl * kv_cap * kv_dim],
            kv_k_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            kv_v_codes: vec![0; nl * kv_cap * kv_dim],
            kv_v_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            x: vec![0.0; embd], h: vec![0.0; embd], tmp: vec![0.0; embd],
            qkv: vec![0.0; qkv_dim], q: vec![0.0; q_dim], k: vec![0.0; kv_dim], v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim], gate_up: vec![0.0; 2 * ff], mid: vec![0.0; ff],
            norm_w: vec![0.0; embd], scores: vec![0.0; kv_cap],
            rope_cos: vec![0.0; n_rot / 2], rope_sin: vec![0.0; n_rot / 2],
            rope_freqs, n_rot,
            ws: quant::Workspace::new(), logits: vec![0.0; vocab],
        })
    }

    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn vocab(&self) -> usize { self.vocab }

    /// Partial rotary: rotate only the first n_rot dims of each head
    /// (NeoX halves pairing within the rotated subvector).
    fn rope_rotate_partial(v: &mut [f32], heads: usize, hd: usize, n_rot: usize, cos: &[f32], sin: &[f32]) {
        let half = n_rot / 2;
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

    fn rope_tables(&self, pos: usize, cos: &mut [f32], sin: &mut [f32]) {
        let (_, attn) = self.cfg.rope_freqs_for_seq(self.cfg.rope_freq_base, self.n_rot, self.kv_cap);
        for i in 0..self.n_rot / 2 {
            let ang = pos as f32 * self.rope_freqs[i];
            cos[i] = ang.cos() * attn;
            sin[i] = ang.sin() * attn;
        }
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<&[f32]> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        let embd = self.cfg.embedding_length as usize;
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
        }
        let mut cos = vec![0.0f32; self.n_rot / 2];
        let mut sin = vec![0.0f32; self.n_rot / 2];
        self.rope_tables(pos, &mut cos, &mut sin);
        self.run_layers(pos, &cos, &sin)?;
        self.finish_logits()
    }

    fn run_layers(&mut self, pos: usize, cos: &[f32], sin: &[f32]) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let kv_dim = kv_heads * hd;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)).max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.attn_qkv, &self.h, &mut self.qkv, &mut self.ws)?;
            self.q.copy_from_slice(&self.qkv[..q_dim]);
            self.k.copy_from_slice(&self.qkv[q_dim..q_dim + kv_dim]);
            self.v.copy_from_slice(&self.qkv[q_dim + kv_dim..]);
            Self::rope_rotate_partial(&mut self.q, heads, hd, self.n_rot, cos, sin);
            Self::rope_rotate_partial(&mut self.k, kv_heads, hd, self.n_rot, cos, sin);
            let kv_off = (li * self.kv_cap + pos) * kv_dim;
            let kv_soff = (li * self.kv_cap + pos) * (kv_dim / 32);
            for c in 0..kv_dim / 32 {
                self.kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.k[c * 32..(c + 1) * 32], &mut self.kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                self.kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.v[c * 32..(c + 1) * 32], &mut self.kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
            }
            let scale = (hd as f32).sqrt().recip();
            // Parallel-heads decode attention (pool; bitwise vs serial).
            // Phi3 has no SWA (config resolves all-Full) -> window 0.
            if attn_par_on() && pos >= ATTN_PAR_MIN_POS && heads >= 2
                && crate::pool::decode_threads() > 1 {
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
                    pos, 0, 1, heads, 0,
                    scale, 0.0, true)?;
            } else {
            for head in 0..heads {
                let kvh = head / group;
                let qb = head * hd;
                for t in 0..=pos {
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    self.scores[t] = kv_dot(&self.q[qb..qb + hd], &self.kv_k_codes[row..row + kv_dim],
                        &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd) * scale;
                }
                softmax(&mut self.scores[..=pos]);
                self.attn[qb..qb + hd].fill(0.0);
                for t in 0..=pos {
                    let p = self.scores[t];
                    if p == 0.0 { continue; }
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    let vc = &self.kv_v_codes[row..row + kv_dim];
                    let vs = &self.kv_v_scales[srow..srow + kv_dim / 32];
                    kv_accum(&mut self.attn[qb..qb + hd], p, vc, vs, kvh * hd, hd);
                }
            }
            }
            do_matvec(self.m, l.attn_output, &self.attn, &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.x[i] += self.tmp[i]; }
            do_rmsnorm(self.m, l.ffn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.ffn_up, &self.h, &mut self.gate_up, &mut self.ws)?;
            for i in 0..ff {
                let g = self.gate_up[i];
                self.mid[i] = (g / (1.0 + (-g).exp())) * self.gate_up[ff + i];
            }
            do_matvec(self.m, l.ffn_down, &self.mid, &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.x[i] += self.tmp[i]; }
        }
        Ok(())
    }

    pub fn finish_logits(&mut self) -> Res<&[f32]> {
        let eps = self.cfg.norm_rms_eps as f32;
        do_rmsnorm(self.m, self.output_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, self.output, &self.h, &mut self.logits, &mut self.ws)?;
        if let Some(ti) = self.output_bias {
            let t = &self.m.tensors()[ti];
            quant::add_dequantized(t.ty, self.m.tensor_bytes(t), &mut self.logits, &mut self.ws.scratch)
                .map_err(|e| format!("output.bias: {e}"))?;
        }
        Ok(&self.logits)
    }

    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<(Vec<f32>, Vec<f32>)> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        let t_count = ids.len();
        if start_pos + t_count > self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let half_n = self.n_rot / 2;
        let kv_dim = self.cfg.head_count_kv as usize * hd;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)).max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let q_dim = heads * hd;
        let qkv_dim = q_dim + 2 * kv_dim;
        let mut x = vec![0.0f32; t_count * embd];
        {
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
        let (_, attn_f) = self.cfg.rope_freqs_for_seq(self.cfg.rope_freq_base, self.n_rot, self.kv_cap);
        let mut cos = vec![0.0f32; t_count * half_n];
        let mut sin = vec![0.0f32; t_count * half_n];
        for idx in 0..t_count {
            let p = (start_pos + idx) as f32;
            for i in 0..half_n {
                let ang = p * self.rope_freqs[i];
                cos[idx * half_n + i] = ang.cos() * attn_f;
                sin[idx * half_n + i] = ang.sin() * attn_f;
            }
        }
        let mut h = vec![0.0f32; t_count * embd];
        let mut qkv = vec![0.0f32; t_count * qkv_dim];
        let mut q = vec![0.0f32; t_count * q_dim];
        let mut k = vec![0.0f32; t_count * kv_dim];
        let mut v = vec![0.0f32; t_count * kv_dim];
        let mut a = vec![0.0f32; t_count * q_dim];
        let mut gu = vec![0.0f32; t_count * 2 * ff];
        let mut mid = vec![0.0f32; t_count * ff];
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.attn_qkv, &h, t_count, &mut qkv, &mut self.ws)?;
            for t in 0..t_count {
                q[t * q_dim..(t + 1) * q_dim].copy_from_slice(&qkv[t * qkv_dim..t * qkv_dim + q_dim]);
                k[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&qkv[t * qkv_dim + q_dim..t * qkv_dim + q_dim + kv_dim]);
                v[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&qkv[t * qkv_dim + q_dim + kv_dim..(t + 1) * qkv_dim]);
                Self::rope_rotate_partial(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd, self.n_rot,
                    &cos[t * half_n..(t + 1) * half_n], &sin[t * half_n..(t + 1) * half_n]);
                Self::rope_rotate_partial(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd, self.n_rot,
                    &cos[t * half_n..(t + 1) * half_n], &sin[t * half_n..(t + 1) * half_n]);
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
            // Parallel prefill attention (pool; bitwise vs serial).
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
                    start_pos, 0, t_count, heads, 0,
                    scale, 0.0, false)?;
            } else {
            for t in 0..t_count {
                let pos = start_pos + t;
                for head in 0..heads {
                    let kvh = head / group;
                    let qb = head * hd;
                    for tt in 0..=pos {
                        let row = (li * self.kv_cap + tt) * kv_dim;
                        let srow = (li * self.kv_cap + tt) * (kv_dim / 32);
                        self.scores[tt] = kv_dot(&q[t * q_dim + qb..t * q_dim + qb + hd],
                            &self.kv_k_codes[row..row + kv_dim],
                            &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd) * scale;
                    }
                    softmax(&mut self.scores[..=pos]);
                    a[t * q_dim + qb..t * q_dim + qb + hd].fill(0.0);
                    for tt in 0..=pos {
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
            do_matmat(self.m, l.attn_output, &a, t_count, &mut h, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += h[i]; }
            for t in 0..t_count {
                do_rmsnorm(self.m, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.ffn_up, &h, t_count, &mut gu, &mut self.ws)?;
            for t in 0..t_count {
                for i in 0..ff {
                    let g = gu[t * 2 * ff + i];
                    mid[t * ff + i] = (g / (1.0 + (-g).exp())) * gu[t * 2 * ff + ff + i];
                }
            }
            do_matmat(self.m, l.ffn_down, &mid, t_count, &mut h, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += h[i]; }
        }
        if all_logits {
            for t in 0..t_count {
                do_rmsnorm(self.m, self.output_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            let mut all = vec![0.0f32; t_count * self.vocab];
            do_matmat(self.m, self.output, &h, t_count, &mut all, &mut self.ws)?;
            if let Some(ti) = self.output_bias {
                for t in 0..t_count {
                    let tref = &self.m.tensors()[ti];
                    quant::add_dequantized(tref.ty, self.m.tensor_bytes(tref),
                        &mut all[t * self.vocab..(t + 1) * self.vocab], &mut self.ws.scratch)
                        .map_err(|e| format!("output.bias: {e}"))?;
                }
            }
            return Ok((all, x));
        }
        let last = (t_count - 1) * embd;
        do_rmsnorm(self.m, self.output_norm, eps, &x[last..last + embd], &mut self.h, &mut self.norm_w)?;
        let mut logits = vec![0.0f32; self.vocab];
        do_matvec(self.m, self.output, &self.h, &mut logits, &mut self.ws)?;
        if let Some(ti) = self.output_bias {
            let t = &self.m.tensors()[ti];
            quant::add_dequantized(t.ty, self.m.tensor_bytes(t), &mut logits, &mut self.ws.scratch)
                .map_err(|e| format!("output.bias: {e}"))?;
        }
        Ok((logits, x))
    }

    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false)?.0;
        Ok(&self.logits)
    }

    pub fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        Ok(self.forward_prompt_inner(ids, start_pos, true)?.0)
    }
}

impl<'m> crate::arch::Decoder for Phi3<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(Phi3::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Phi3::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(Phi3::forward_token(self, id, pos)?.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rope_partial_rotates_only_rotated_dims() {
        // hd=8, n_rot=4: only dims 0..4 rotate (halves pairs (0,2),(1,3))
        let mut v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        Phi3::rope_rotate_partial(&mut v, 1, 8, 4, &[0.5, 0.5], &[0.8660254, 0.8660254]);
        assert!((v[0] - (0.5 - 3.0 * 0.8660254)).abs() < 1e-6);
        assert!((v[2] - (3.0 * 0.5 + 0.8660254)).abs() < 1e-6);
        assert_eq!(&v[4..], &[5.0, 6.0, 7.0, 8.0]);
    }
}
