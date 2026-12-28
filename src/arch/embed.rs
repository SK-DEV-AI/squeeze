//! Embedding + reranking over the CPU dense (qwen2/qwen3/llama) trunk.
//!
//! First target (measured on this box, see lane report): Qwen3-Embedding-0.6B
//! (official Qwen GGUF, arch `qwen3`, `{arch}.pooling_type` = 3 = LAST) and
//! Qwen3-Reranker-0.6B (ggml-org GGUF, pooling_type = 4 = RANK, `cls.output`
//! = the lm_head yes/no rows, labels ["yes", "no"]). Both reuse the tested
//! CPU `Qwen2` forward: `forward_prompt_range` returns every position's
//! pre-final-norm hidden row; we apply the model's own final RMSNorm
//! (`output_norm.weight`) to the pooled row(s), exactly as llama.cpp pools
//! from `result_norm` and as HF/ST pool from `last_hidden_state` (which is
//! post-norm in Qwen3Model). Pooling + L2-normalisation follow the model's
//! sentence-transformers config (`1_Pooling/config.json` lasttoken +
//! `2_Normalize`); the rerank score follows llama.cpp's RANK graph
//! (last-token row -> cls_out -> softmax -> prob of the "yes" label) and
//! HF's Qwen3-Reranker recipe (log_softmax over the yes/no logits).
//!
//! CPU-only by design (brief: CPU-first, no new kernels). The trunk forward
//! also computes one lm_head matvec for the last token (discarded) — the
//! price of reusing `forward_prompt_range` unchanged; see STATUS debt.
//!
//! Compute modes (env-selected, default = batched int8-activation trunk):
//! - default: `forward_prompt_range` (matmat prefill; identical numerics to
//!   the token loop on this box — max abs diff 0.0 on the parity texts).
//!   Measured cosine vs HF (f32 load of the bf16 safetensors checkpoint):
//!   0.9967–0.9985; vs llama.cpp --embedding on the same GGUF: 0.9967–0.9986.
//! - `SQUEEZE_EMBED_TOKENLOOP=1`: token-by-token matvec (same numerics here).
//! - `SQUEEZE_EMBED_F32=1`: f32-activation token loop (dequant-on-fly dots,
//!   Q8_0 KV kept): vs HF 0.9974–0.9985 at ~1.7 tok/s — diagnostic only.
//! - `SQUEEZE_EMBED_F32=1 SQUEEZE_EMBED_F32KV=1`: exact mode (f32 K/V too):
//!   vs HF 0.99955–0.99972 and vs llama.cpp 0.99955–0.99972 on 4 texts
//!   (8–89 tokens) — proves equations/pooling/EOS/norm; the default-mode gap
//!   is Q8-KV + int8-activation decorrelation (llama.cpp itself scores
//!   0.9990–0.9994 vs HF on the same GGUF, and 0.9992–0.9994 against itself
//!   across KV/batch configs).
//! `SQUEEZE_EMBED_NO_EOS=1` skips the GGUF-flagged EOS append (diagnostic).
//! Exact-mode speedup (vectorised dequant-dot) is debt, trigger: a measured
//! recall@k regression of the default path, or a production exact-parity need.

use crate::arch::qwen2::{rmsnorm_into, Qwen2};
use crate::config::ArchConfig;
use crate::gguf::Model;
use crate::quant;
use crate::tokenizer::Tokenizer;

type Res<T> = Result<T, String>;

/// GGUF `{arch}.pooling_type` values (llama.cpp `LLAMA_POOLING_TYPE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    None,
    Mean,
    Cls,
    Last,
    Rank,
}

impl Pooling {
    pub fn from_gguf(v: u64) -> Res<Self> {
        Ok(match v {
            0 => Pooling::None,
            1 => Pooling::Mean,
            2 => Pooling::Cls,
            3 => Pooling::Last,
            4 => Pooling::Rank,
            other => return Err(format!("unsupported pooling_type {other} (0 none, 1 mean, 2 cls, 3 last, 4 rank)")),
        })
    }
    pub fn name(&self) -> &'static str {
        match self {
            Pooling::None => "none",
            Pooling::Mean => "mean",
            Pooling::Cls => "cls",
            Pooling::Last => "last",
            Pooling::Rank => "rank",
        }
    }
}

/// Pooling declared by a GGUF, if any (`{arch}.pooling_type`).
pub fn pooling_of(m: &Model, cfg: &ArchConfig) -> Res<Pooling> {
    match m.get_u64(&format!("{}.pooling_type", cfg.arch)) {
        Some(v) => Pooling::from_gguf(v),
        None => Ok(Pooling::None),
    }
}

/// L2-normalise in place; a zero vector is returned unchanged (a visible
/// degenerate case rather than NaNs).
pub fn l2_normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() { *x /= n; }
    }
}

/// Pool normed hidden rows `[T][embd]` per `pooling`, then L2-normalise.
/// Mean = average over all positions (single sequence, no padding);
/// Cls = row 0; Last = row T-1.
pub fn pool_hidden(rows: &[f32], t_count: usize, embd: usize, pooling: Pooling) -> Res<Vec<f32>> {
    if t_count == 0 || rows.len() != t_count * embd {
        return Err(format!("pool_hidden: rows {} != {t_count}*{embd}", rows.len()));
    }
    let last = &rows[(t_count - 1) * embd..t_count * embd];
    let mut out = match pooling {
        Pooling::Cls => rows[..embd].to_vec(),
        Pooling::Last => last.to_vec(),
        Pooling::Mean => {
            let mut acc = vec![0.0f32; embd];
            for t in 0..t_count {
                for i in 0..embd { acc[i] += rows[t * embd + i]; }
            }
            for x in &mut acc { *x /= t_count as f32; }
            acc
        }
        Pooling::Rank => return Err("rank-pooling model: use rerank_score (see /v1/rerank), not embeddings".into()),
        Pooling::None => return Err("pooling_type none: not an embedding model".into()),
    };
    l2_normalize(&mut out);
    Ok(out)
}

/// Softmax probability of index `idx` in a logit slice.
pub fn softmax_prob(logits: &[f32], idx: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &l in logits { sum += (l - max).exp(); }
    if sum <= 0.0 || idx >= logits.len() { return 0.0; }
    (logits[idx] - max).exp() / sum
}

/// Substitute `{query}` / `{document}` in a rerank template (llama.cpp
/// `format_rerank_template` semantics).
pub fn format_rerank_prompt(tmpl: &str, query: &str, document: &str) -> String {
    let mut out = String::with_capacity(tmpl.len() + query.len() + document.len());
    let mut rest = tmpl;
    loop {
        if let Some(p) = rest.find("{query}") {
            out.push_str(&rest[..p]);
            out.push_str(query);
            rest = &rest[p + 7..];
        } else if let Some(p) = rest.find("{document}") {
            out.push_str(&rest[..p]);
            out.push_str(document);
            rest = &rest[p + 10..];
        } else {
            out.push_str(rest);
            break;
        }
    }
    out
}

/// HF Qwen3-Reranker default prompt (Qwen/Qwen3-Reranker-0.6B README,
/// Transformers recipe). Used only when the GGUF carries no
/// `tokenizer.chat_template.rerank` (the ggml-org GGUF does).
pub const HF_RERANK_TEMPLATE: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

pub struct Embedder<'m> {
    model: &'m Model,
    inner: Qwen2<'m>,
    cfg: ArchConfig,
    pooling: Pooling,
    embd: usize,
    kv_cap: usize,
    output_norm: usize,
    cls_out: Option<usize>,
    cls_labels: Vec<String>,
    add_eos: bool,
    rerank_template: Option<String>,
    ws: quant::Workspace,
    // f32-activation path state (SQUEEZE_EMBED_F32=1), allocated lazily.
    layers: Vec<crate::config::LayerTensors>,
    tok_embd: usize,
    kvf_k_f32: Vec<f32>,
    kvf_v_f32: Vec<f32>,
    kvf_k_codes: Vec<i8>,
    kvf_k_scales: Vec<u16>,
    kvf_v_codes: Vec<i8>,
    kvf_v_scales: Vec<u16>,
}

impl<'m> Embedder<'m> {
    /// Build for an embedding/reranker GGUF. Loud errors: unsupported arch,
    /// no/unknown pooling_type, missing output_norm, bad cls head geometry.
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        let pooling = pooling_of(m, &cfg)?;
        if pooling == Pooling::None {
            return Err(format!("not an embedding/reranker model: no {}.pooling_type in GGUF", cfg.arch));
        }
        let embd = cfg.embedding_length as usize;
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let output_norm = idx("output_norm.weight")?;
        let cls_out = m.tensors().iter().position(|t| t.name == "cls.output.weight");
        let cls_labels: Vec<String> = m.string_array(&format!("{}.classifier.output_labels", cfg.arch))
            .map(|a| a.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect())
            .unwrap_or_default();
        if let Some(ti) = cls_out {
            let t = &m.tensors()[ti];
            let (cols, rows) = (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 });
            if cols != embd || rows == 0 {
                return Err(format!("cls.output.weight: expected cols {embd} and rows>0, got [{cols}, {rows}]"));
            }
            if !cls_labels.is_empty() && cls_labels.len() != rows {
                return Err(format!("classifier.output_labels len {} != cls.output rows {rows}", cls_labels.len()));
            }
        }
        let rerank_template = m.get_str("tokenizer.chat_template.rerank").map(|s| s.to_string());
        let add_eos = m.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false);
        let layers = crate::config::resolve_layers(m, cfg.block_count)?;
        let tok_embd = idx("token_embd.weight")?;
        let inner = Qwen2::new(m, cfg.clone(), kv_cap)?;
        Ok(Embedder {
            model: m, inner, cfg, pooling, embd, kv_cap, output_norm,
            cls_out, cls_labels, add_eos, rerank_template,
            ws: quant::Workspace::new(), layers, tok_embd,
            kvf_k_f32: Vec::new(), kvf_v_f32: Vec::new(),
            kvf_k_codes: Vec::new(), kvf_k_scales: Vec::new(),
            kvf_v_codes: Vec::new(), kvf_v_scales: Vec::new(),
        })
    }

    pub fn pooling(&self) -> Pooling { self.pooling }
    pub fn dim(&self) -> usize { self.embd }
    pub fn is_reranker(&self) -> bool { self.cls_out.is_some() }
    pub fn labels(&self) -> &[String] { &self.cls_labels }

    /// Tokenise one embedding input the way llama.cpp tokenises embedding
    /// requests for this GGUF: BOS per `tokenizer.ggml.add_bos_token`
    /// (handled inside `Tokenizer::encode`), EOS appended iff
    /// `tokenizer.ggml.add_eos_token` is set in the file.
    pub fn prepare_ids(&self, tok: &mut Tokenizer, text: &str) -> Res<Vec<u32>> {
        let mut ids = tok.encode(text, true);
        if self.add_eos && std::env::var_os("SQUEEZE_EMBED_NO_EOS").is_none() {
            if let Some(e) = tok.eos_id { ids.push(e); }
        }
        self.check_len(&ids)?;
        Ok(ids)
    }

    fn check_len(&self, ids: &[u32]) -> Res<()> {
        if ids.is_empty() { return Err("empty input".into()); }
        if ids.len() > self.kv_cap {
            return Err(format!("input has {} tokens, exceeds embedding ctx {} (raise --ctx; model context is {})",
                ids.len(), self.kv_cap, self.cfg.context_length));
        }
        Ok(())
    }

    /// f32-activation matvec: dequantise each row on the fly and dot in
    /// f32 (no Q8 activation quantisation). Slower than `quant::matvec`
    /// but removes the int8-activation noise that decorrelates embeddings
    /// from a reference implementation at the ~2e-3 cosine level.
    fn matvec_f32(&self, ti: usize, x: &[f32], dst: &mut [f32], row_scratch: &mut [f32]) -> Res<()> {
        let t = &self.model.tensors()[ti];
        let cols = t.dims[0] as usize;
        let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
        if x.len() != cols || dst.len() < rows || row_scratch.len() < cols {
            return Err(format!("matvec_f32 {}: shape mismatch", t.name));
        }
        let (per, bb, _) = crate::gguf::type_block(t.ty).ok_or_else(|| format!("matvec_f32 {}: bad type", t.name))?;
        let rb = cols / per as usize * bb as usize;
        let bytes = self.model.tensor_bytes(t);
        for r in 0..rows {
            quant::dequant_row(t.ty, &bytes[r * rb..(r + 1) * rb], &mut row_scratch[..cols])
                .map_err(|e| format!("matvec_f32 {} row {r}: {e}", t.name))?;
            dst[r] = row_scratch[..cols].iter().zip(x).map(|(w, a)| w * a).sum();
        }
        Ok(())
    }

    fn rope_rotate_local(v: &mut [f32], heads: usize, hd: usize, cos: &[f32], sin: &[f32]) {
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

    /// Token-loop forward with f32 activations (equations mirror
    /// `Qwen2::run_layers`; KV stays Q8_0 like the trunk). Returns
    /// pre-final-norm hidden rows [T][embd].
    fn hidden_f32(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        let embd = self.embd;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let kv_dim = kv_heads * hd;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)).max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let nl = self.layers.len();
        // SQUEEZE_EMBED_F32KV=1: exact f32 K/V storage instead of Q8_0 KV
        // (diagnostic exact-parity mode; memory 8x the Q8 KV).
        let f32_kv = std::env::var_os("SQUEEZE_EMBED_F32KV").is_some();
        if self.kvf_k_codes.is_empty() {
            self.kvf_k_codes = vec![0; nl * self.kv_cap * kv_dim];
            self.kvf_k_scales = vec![0; nl * self.kv_cap * (kv_dim / 32)];
            self.kvf_v_codes = vec![0; nl * self.kv_cap * kv_dim];
            self.kvf_v_scales = vec![0; nl * self.kv_cap * (kv_dim / 32)];
        }
        if f32_kv && self.kvf_k_f32.is_empty() {
            self.kvf_k_f32 = vec![0.0f32; nl * self.kv_cap * kv_dim];
            self.kvf_v_f32 = vec![0.0f32; nl * self.kv_cap * kv_dim];
        }
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..nl).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, hd);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), hd)
        } else { (Vec::new(), 1.0) };
        let vocab = self.model.tensors()[self.tok_embd].dims[1] as usize;
        let mut row_scratch = vec![0.0f32; embd.max(ff).max(q_dim).max(kv_dim)];
        let mut bias_scratch = vec![0.0f32; q_dim.max(kv_dim)];
        let mut norm_w = vec![0.0f32; embd];
        let mut x = vec![0.0f32; embd];
        let mut h = vec![0.0f32; embd];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn = vec![0.0f32; q_dim];
        let mut tmp = vec![0.0f32; embd];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut mid = vec![0.0f32; ff];
        let mut scores = vec![0.0f32; self.kv_cap];
        let mut out = vec![0.0f32; ids.len() * embd];
        for (pos, &id) in ids.iter().enumerate() {
            if id as usize >= vocab { return Err("token id out of vocab".into()); }
            // embedding row
            {
                let t = &self.model.tensors()[self.tok_embd];
                let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
                let rb = embd / per as usize * bb as usize;
                let bytes = self.model.tensor_bytes(t);
                quant::dequant_row(t.ty, &bytes[id as usize * rb..(id as usize + 1) * rb], &mut x)
                    .map_err(|e| e.to_string())?;
            }
            let mut cos = vec![0.0f32; hd / 2];
            let mut sin = vec![0.0f32; hd / 2];
            let mut cos_s = vec![0.0f32; hd / 2];
            let mut sin_s = vec![0.0f32; hd / 2];
            for i in 0..hd / 2 {
                let ang = pos as f32 * freqs_main[i];
                cos[i] = ang.cos() * attn_main;
                sin[i] = ang.sin() * attn_main;
                if need_swa_rope {
                    let ang_s = pos as f32 * freqs_swa[i];
                    cos_s[i] = ang_s.cos() * attn_swa;
                    sin_s[i] = ang_s.sin() * attn_swa;
                }
            }
            for li in 0..nl {
                let l = self.layers[li];
                crate::arch::qwen2::do_rmsnorm(self.model, l.attn_norm, eps, &x, &mut h, &mut norm_w)?;
                self.matvec_f32(l.attn_q, &h, &mut q, &mut row_scratch)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_q_b, &mut q, &mut bias_scratch)?;
                self.matvec_f32(l.attn_k, &h, &mut k, &mut row_scratch)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_k_b, &mut k, &mut bias_scratch)?;
                self.matvec_f32(l.attn_v, &h, &mut v, &mut row_scratch)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_v_b, &mut v, &mut bias_scratch)?;
                if let Some(ti) = l.attn_q_norm {
                    let t = &self.model.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(t.ty, self.model.tensor_bytes(t), &mut w).map_err(|e| e.to_string())?;
                    for hh in 0..heads {
                        crate::arch::qwen2::qk_norm_inplace(&mut q[hh * hd..(hh + 1) * hd], &w, eps);
                    }
                }
                if let Some(ti) = l.attn_k_norm {
                    let t = &self.model.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(t.ty, self.model.tensor_bytes(t), &mut w).map_err(|e| e.to_string())?;
                    for hh in 0..kv_heads {
                        crate::arch::qwen2::qk_norm_inplace(&mut k[hh * hd..(hh + 1) * hd], &w, eps);
                    }
                }
                if need_swa_rope && self.cfg.is_swa(li) {
                    Self::rope_rotate_local(&mut q, heads, hd, &cos_s, &sin_s);
                    Self::rope_rotate_local(&mut k, kv_heads, hd, &cos_s, &sin_s);
                } else {
                    Self::rope_rotate_local(&mut q, heads, hd, &cos, &sin);
                    Self::rope_rotate_local(&mut k, kv_heads, hd, &cos, &sin);
                }
                let kv_off = (li * self.kv_cap + pos) * kv_dim;
                let kv_soff = (li * self.kv_cap + pos) * (kv_dim / 32);
                if f32_kv {
                    self.kvf_k_f32[kv_off..kv_off + kv_dim].copy_from_slice(&k);
                    self.kvf_v_f32[kv_off..kv_off + kv_dim].copy_from_slice(&v);
                } else {
                    for c in 0..kv_dim / 32 {
                        self.kvf_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                            &k[c * 32..(c + 1) * 32], &mut self.kvf_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                        self.kvf_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                            &v[c * 32..(c + 1) * 32], &mut self.kvf_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                    }
                }
                let scale = (hd as f32).sqrt().recip();
                let start = match self.cfg.layer_window(li) {
                    Some(w) => (pos + 1).saturating_sub(w as usize),
                    None => 0,
                };
                for head in 0..heads {
                    let kvh = head / group;
                    let qb = head * hd;
                    if f32_kv {
                        for t in start..=pos {
                            let row = (li * self.kv_cap + t) * kv_dim + kvh * hd;
                            scores[t] = self.kvf_k_f32[row..row + hd].iter()
                                .zip(&q[qb..qb + hd]).map(|(a, b)| a * b).sum::<f32>() * scale;
                        }
                        crate::arch::qwen2::softmax(&mut scores[start..=pos]);
                        attn[qb..qb + hd].fill(0.0);
                        for t in start..=pos {
                            let p = scores[t];
                            if p == 0.0 { continue; }
                            let row = (li * self.kv_cap + t) * kv_dim + kvh * hd;
                            for j in 0..hd { attn[qb + j] += p * self.kvf_v_f32[row + j]; }
                        }
                    } else {
                        for t in start..=pos {
                            let row = (li * self.kv_cap + t) * kv_dim;
                            let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                            scores[t] = crate::arch::qwen2::kv_dot(&q[qb..qb + hd], &self.kvf_k_codes[row..row + kv_dim],
                                &self.kvf_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd) * scale;
                        }
                        crate::arch::qwen2::softmax(&mut scores[start..=pos]);
                        attn[qb..qb + hd].fill(0.0);
                        for t in start..=pos {
                            let p = scores[t];
                            if p == 0.0 { continue; }
                            let row = (li * self.kv_cap + t) * kv_dim;
                            let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                            let (dst, vc, vs) = (&mut attn[qb..qb + hd],
                                                 &self.kvf_v_codes[row..row + kv_dim],
                                                 &self.kvf_v_scales[srow..srow + kv_dim / 32]);
                            crate::arch::qwen2::kv_accum(dst, p, vc, vs, kvh * hd, hd);
                        }
                    }
                }
                self.matvec_f32(l.attn_out, &attn, &mut tmp, &mut row_scratch)?;
                for i in 0..embd { x[i] += tmp[i]; }
                crate::arch::qwen2::do_rmsnorm(self.model, l.ffn_norm, eps, &x, &mut h, &mut norm_w)?;
                self.matvec_f32(l.ffn_gate, &h, &mut gate, &mut row_scratch)?;
                self.matvec_f32(l.ffn_up, &h, &mut up, &mut row_scratch)?;
                for i in 0..ff {
                    let g = gate[i];
                    mid[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                self.matvec_f32(l.ffn_down, &mid, &mut tmp, &mut row_scratch)?;
                for i in 0..embd { x[i] += tmp[i]; }
            }
            out[pos * embd..(pos + 1) * embd].copy_from_slice(&x);
        }
        Ok(out)
    }

    /// Forward + final RMSNorm for every position -> rows [T][embd].
    /// (Norming every row is O(T*embd) and trivial next to the trunk.)
    fn normed_hidden(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        let nl = self.cfg.block_count as usize;
        // SQUEEZE_EMBED_TOKENLOOP=1: token-by-token matvec forward instead
        // of the batched matmat prefill (slower; diagnostic/fallback path —
        // the two paths' numerics differ at the 1e-3 cosine level).
        let x = if std::env::var_os("SQUEEZE_EMBED_F32").is_some() {
            self.hidden_f32(ids)?
        } else if std::env::var_os("SQUEEZE_EMBED_TOKENLOOP").is_some() {
            let mut acc = vec![0.0f32; ids.len() * self.embd];
            for (pos, &id) in ids.iter().enumerate() {
                self.inner.embed_pos(id, pos)?;
                self.inner.run_layers(0..nl, pos)?;
                acc[pos * self.embd..(pos + 1) * self.embd].copy_from_slice(&self.inner.take_hidden());
            }
            acc
        } else {
            self.inner.forward_prompt_range(ids, 0, false, 0..nl, None)?.1
        };
        if x.len() != ids.len() * self.embd {
            return Err(format!("hidden rows {} != {}*{}", x.len(), ids.len(), self.embd));
        }
        let eps = self.cfg.norm_rms_eps as f32;
        let t = &self.model.tensors()[self.output_norm];
        let mut w = vec![0.0f32; self.embd];
        quant::dequant_row(t.ty, self.model.tensor_bytes(t), &mut w)
            .map_err(|e| format!("output_norm: {e}"))?;
        let mut out = vec![0.0f32; x.len()];
        for r in 0..ids.len() {
            rmsnorm_into(&x[r * self.embd..(r + 1) * self.embd], &w, eps,
                         &mut out[r * self.embd..(r + 1) * self.embd]);
        }
        Ok(out)
    }

    /// One embedding (pooled + L2-normalised) for a token sequence.
    pub fn embed_ids(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        self.check_len(ids)?;
        let rows = self.normed_hidden(ids)?;
        pool_hidden(&rows, ids.len(), self.embd, self.pooling)
    }

    /// Embeddings for many sequences, sequentially (each is a fresh
    /// forward from position 0 over this Embedder's own KV buffers).
    pub fn embed_seqs(&mut self, seqs: &[Vec<u32>]) -> Res<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(seqs.len());
        for s in seqs { out.push(self.embed_ids(s)?); }
        Ok(out)
    }

    /// Relevance score in (0, 1): softmax probability of the "yes" label
    /// from the cls head over the last token's normed hidden row.
    /// Falls back to label row 0 when no labels are recorded.
    pub fn rerank_score_ids(&mut self, ids: &[u32]) -> Res<f32> {
        self.check_len(ids)?;
        let Some(ti) = self.cls_out else {
            return Err("not a reranker model: no cls.output.weight tensor".into());
        };
        let rows = self.normed_hidden(ids)?;
        let last = &rows[(ids.len() - 1) * self.embd..ids.len() * self.embd];
        let t = &self.model.tensors()[ti];
        let nrows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
        let mut logits = vec![0.0f32; nrows];
        quant::matvec(t.ty, self.model.tensor_bytes(t), nrows, self.embd, last, &mut logits, &mut self.ws)
            .map_err(|e| format!("cls.output matvec: {e}"))?;
        let yes_idx = self.cls_labels.iter()
            .position(|l| l.eq_ignore_ascii_case("yes")).unwrap_or(0);
        Ok(softmax_prob(&logits, yes_idx))
    }

    /// The full rerank prompt for one pair (GGUF template or HF default).
    pub fn rerank_prompt(&self, query: &str, document: &str) -> String {
        let tmpl = self.rerank_template.as_deref().unwrap_or(HF_RERANK_TEMPLATE);
        format_rerank_prompt(tmpl, query, document)
    }

    /// Score one (query, document) pair through the rerank template.
    pub fn rerank_score(&mut self, tok: &mut Tokenizer, query: &str, document: &str) -> Res<f32> {
        let prompt = self.rerank_prompt(query, document);
        let ids = tok.encode(&prompt, true);
        self.rerank_score_ids(&ids)
    }

    /// Score documents against one query, in input order.
    pub fn rerank_scores(&mut self, tok: &mut Tokenizer, query: &str, documents: &[String]) -> Res<Vec<f32>> {
        let mut out = Vec::with_capacity(documents.len());
        for d in documents { out.push(self.rerank_score(tok, query, d)?); }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_modes() {
        // rows: [1,0], [0,1], [3,4] -- norms per row irrelevant (already "normed")
        let rows = [1.0f32, 0.0, 0.0, 1.0, 3.0, 4.0];
        let last = pool_hidden(&rows, 3, 2, Pooling::Last).unwrap();
        assert!((last[0] - 0.6).abs() < 1e-6 && (last[1] - 0.8).abs() < 1e-6);
        let cls = pool_hidden(&rows, 3, 2, Pooling::Cls).unwrap();
        assert!((cls[0] - 1.0).abs() < 1e-6 && cls[1].abs() < 1e-6);
        let mean = pool_hidden(&rows, 3, 2, Pooling::Mean).unwrap();
        // mean = [4/3, 5/3], normalised = [4,5]/sqrt(41)
        let n = 41f32.sqrt();
        assert!((mean[0] - 4.0 / n).abs() < 1e-6 && (mean[1] - 5.0 / n).abs() < 1e-6);
        assert!(pool_hidden(&rows, 3, 2, Pooling::Rank).is_err());
        assert!(pool_hidden(&rows, 3, 2, Pooling::None).is_err());
        assert!(pool_hidden(&rows, 2, 2, Pooling::Last).is_err());
    }

    #[test]
    fn softmax_prob_known() {
        // prob of idx0 for logits [2, 0] = e^2/(e^2+1)
        let p = softmax_prob(&[2.0, 0.0], 0);
        assert!((p - 0.880797).abs() < 1e-5, "p={p}");
        assert!((softmax_prob(&[0.0, 0.0], 1) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rerank_template_substitution() {
        let s = format_rerank_prompt("<Q>: {query}\n<D>: {document}?", "cats", "dogs");
        assert_eq!(s, "<Q>: cats\n<D>: dogs?");
        let s2 = format_rerank_prompt(HF_RERANK_TEMPLATE, "q?", "d.");
        assert!(s2.contains("<Query>: q?\n<Document>: d.<|im_end|>"));
        assert!(s2.contains("<think>\n\n</think>"));
    }

    #[test]
    fn pooling_gguf_enum() {
        assert_eq!(Pooling::from_gguf(3).unwrap(), Pooling::Last);
        assert_eq!(Pooling::from_gguf(4).unwrap(), Pooling::Rank);
        assert!(Pooling::from_gguf(9).is_err());
    }
}
