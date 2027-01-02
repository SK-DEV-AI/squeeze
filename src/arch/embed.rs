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
//! CPU by default (brief: CPU-first, no new kernels). The trunk
//! forward runs with skip-logits (`forward_prompt_hidden`): no lm_head
//! matvec is computed for embedding sequences (v1 discarded one).
//! CUDA trunk (`forward_prompt_cuda_hidden_f32kv`, feat/cuda-embed-f32kv):
//! DEFAULT-ON whenever CUDA is requested (`SQUEEZE_CUDA=1` / server
//! `--cuda`); `SQUEEZE_EMBED_CUDA=0` escapes to the CPU path. The trunk
//! uses an embed-only exact-f32-KV attention kernel (fresh KV per call),
//! meeting the CPU-default ≥0.999-class parity the Q8-KV CUDA trunk
//! missed (0.997 class, CUDA-EMBED-REPORT). Explicit
//! `SQUEEZE_EMBED_CUDA=1` without `SQUEEZE_CUDA` is a loud error.
//!
//! Compute modes (env-selected):
//! - default (hardening lane): `hidden_batched_f32kv` — trunk int8-act
//!   matmats + exact f32 K/V. Measured cosine vs HF (f32 load of the bf16
//!   safetensors checkpoint) 0.9990–0.9995 on the v1 isolation texts at
//!   batched-trunk speed. Isolation result driving this: f32 KV alone
//!   (int8 acts kept) closes nearly all of the v1 default-mode gap
//!   (0.9991–0.9994 tokenloop); activation quantisation contributes only
//!   ~3e-4. Memory: transient f32 KV = 2·nl·T·kv_dim·4 B per sequence
//!   (~229 KB/token for Qwen3-0.6B; 55 MB at T=242, 470 MB at T=2048).
//! - `SQUEEZE_EMBED_Q8KV=1`: v1 default — trunk batched forward with Q8_0
//!   KV (`forward_prompt_hidden`, skip-logits). Cosine vs HF 0.9967–0.9985.
//! - `SQUEEZE_EMBED_TOKENLOOP=1`: trunk token-by-token matvec (same
//!   numerics as Q8KV batched on the parity texts, max diff 0.0).
//! - `SQUEEZE_EMBED_F32=1`: scalar f32-activation token loop (dequant-on-
//!   fly dots; Q8_0 KV unless `SQUEEZE_EMBED_F32KV=1`): ~1.7 tok/s.
//! - `SQUEEZE_EMBED_F32=1 SQUEEZE_EMBED_F32KV=1`: exact mode (f32 K/V too):
//!   vs HF 0.99955–0.99972 — proves equations/pooling/EOS/norm.
//!   (`llama.cpp itself scores 0.9990–0.9994 vs HF on the same GGUF`.)
//! `SQUEEZE_EMBED_NO_EOS=1` skips the GGUF-flagged EOS append (diagnostic).
//! `SQUEEZE_EMBED_INT8ACT=1` (with F32) swaps the scalar f32 dots for the
//! trunk int8 kernels — the candidate-B measurement path.

use crate::arch::bert::BertEncoder;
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

/// Dot product with 4 partial sums (ILP; reassociation at f32-rounding
/// level only — same class as the split-KV exception in EXPERIMENTS.md).
fn dot4(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n4 = a.len() & !3;
    for i in (0..n4).step_by(4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for i in n4..a.len() { s += a[i] * b[i]; }
    s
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

/// Trunk dispatch: decoder trunk (Qwen3-Embedding/Reranker, existing
/// path, unchanged) vs BERT-family encoder (nomic-bert/bert, CPU).
pub enum Trunk<'m> {
    Qwen(Qwen2<'m>),
    Bert(BertEncoder<'m>),
}

/// CUDA embedder gate: on whenever CUDA is requested server/CLI-wide
/// (`SQUEEZE_CUDA` set and != "0"), unless explicitly escaped with
/// `SQUEEZE_EMBED_CUDA=0`. Diagnostic CPU env modes (F32/TOKENLOOP/Q8KV)
/// keep precedence in `normed_hidden`.
fn cuda_embed_wanted() -> bool {
    std::env::var_os("SQUEEZE_CUDA").is_some_and(|v| v != "0")
        && std::env::var("SQUEEZE_EMBED_CUDA").map(|v| v != "0").unwrap_or(true)
}

pub struct Embedder<'m> {
    model: &'m Model,
    trunk: Trunk<'m>,
    /// Lazily constructed CUDA trunk for SQUEEZE_EMBED_CUDA mode
    /// (cuda-embed lane; Qwen trunk only): construction uploads all
    /// weights, so it is cached across calls instead of rebuilt per sequence.
    cuda_inner: Option<crate::arch::cuda_qwen2::CudaQwen2>,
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
        // BERT-family encoder path (nomic-bert/bert): bidirectional
        // encoder trunk, no output_norm/cls head; pooling from GGUF.
        if cfg.arch == "nomic-bert" || cfg.arch == "bert" {
            if pooling == Pooling::Rank {
                return Err("bert: rank pooling (reranker) not supported".into());
            }
            let bert = BertEncoder::new(m, &cfg)?;
            return Ok(Embedder {
                model: m, trunk: Trunk::Bert(bert), cuda_inner: None, cfg, pooling, embd, kv_cap,
                output_norm: 0, cls_out: None, cls_labels: Vec::new(),
                add_eos: m.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false),
                rerank_template: None, ws: quant::Workspace::new(), layers: Vec::new(),
                tok_embd: 0,
                kvf_k_f32: Vec::new(), kvf_v_f32: Vec::new(),
                kvf_k_codes: Vec::new(), kvf_k_scales: Vec::new(),
                kvf_v_codes: Vec::new(), kvf_v_scales: Vec::new(),
            });
        }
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
            model: m, trunk: Trunk::Qwen(inner), cuda_inner: None, cfg, pooling, embd, kv_cap, output_norm,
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

    /// Projection dispatch for the f32-token-loop path: int8-activation
    /// trunk kernel when `int8_act` (SQUEEZE_EMBED_INT8ACT=1), else the
    /// f32 dequant-dot. Used to measure mixed-precision candidates
    /// (int8 act + f32 KV) against the exact path.
    fn proj(&mut self, ti: usize, x: &[f32], dst: &mut [f32], row_scratch: &mut [f32], int8_act: bool) -> Res<()> {
        if int8_act {
            crate::arch::qwen2::do_matvec(self.model, ti, x, dst, &mut self.ws)
        } else {
            self.matvec_f32(ti, x, dst, row_scratch)
        }
    }

    fn rope_rotate_local(v: &mut [f32], heads: usize, hd: usize, cos: &[f32], sin: &[f32], interleaved: bool) {
        let half = hd / 2;
        for h in 0..heads {
            let base = h * hd;
            for i in 0..half {
                // GGML_ROPE_TYPE_NORMAL (llama/smollm3): adjacent pairs;
                // NEOX: split halves. Mirrors trunk Qwen2::rope_rotate.
                let (ia, ib) = if interleaved { (base + 2 * i, base + 2 * i + 1) } else { (base + i, base + i + half) };
                let (a, b) = (v[ia], v[ib]);
                let (c, s) = (cos[i], sin[i]);
                v[ia] = a * c - b * s;
                v[ib] = b * c + a * s;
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
        let int8_act = std::env::var_os("SQUEEZE_EMBED_INT8ACT").is_some();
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
                self.proj(l.attn_q, &h, &mut q, &mut row_scratch, int8_act)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_q_b, &mut q, &mut bias_scratch)?;
                self.proj(l.attn_k, &h, &mut k, &mut row_scratch, int8_act)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_k_b, &mut k, &mut bias_scratch)?;
                self.proj(l.attn_v, &h, &mut v, &mut row_scratch, int8_act)?;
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
                if !self.cfg.is_no_rope_layer(li) {
                    if need_swa_rope && self.cfg.is_swa(li) {
                        Self::rope_rotate_local(&mut q, heads, hd, &cos_s, &sin_s, self.cfg.rope_interleaved);
                        Self::rope_rotate_local(&mut k, kv_heads, hd, &cos_s, &sin_s, self.cfg.rope_interleaved);
                    } else {
                        Self::rope_rotate_local(&mut q, heads, hd, &cos, &sin, self.cfg.rope_interleaved);
                        Self::rope_rotate_local(&mut k, kv_heads, hd, &cos, &sin, self.cfg.rope_interleaved);
                    }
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
                self.proj(l.attn_out, &attn, &mut tmp, &mut row_scratch, int8_act)?;
                for i in 0..embd { x[i] += tmp[i]; }
                crate::arch::qwen2::do_rmsnorm(self.model, l.ffn_norm, eps, &x, &mut h, &mut norm_w)?;
                self.proj(l.ffn_gate, &h, &mut gate, &mut row_scratch, int8_act)?;
                self.proj(l.ffn_up, &h, &mut up, &mut row_scratch, int8_act)?;
                for i in 0..ff {
                    let g = gate[i];
                    mid[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                self.proj(l.ffn_down, &mid, &mut tmp, &mut row_scratch, int8_act)?;
                for i in 0..embd { x[i] += tmp[i]; }
            }
            out[pos * embd..(pos + 1) * embd].copy_from_slice(&x);
        }
        Ok(out)
    }

    /// Batched forward with trunk int8-activation matmats but f32 K/V
    /// storage (equations mirror `Qwen2::forward_prompt_inner`; KV is
    /// kept exact f32 instead of Q8_0). Measured on the v1 isolation set:
    /// cosine vs HF 0.9991–0.9994 (candidate B math at batched speed) —
    /// KV precision, not activation quantisation, is the dominant
    /// decorrelation term. Returns pre-final-norm rows [ΣT][embd] for
    /// the concatenation of `seqs` (cross-text batching: one matmat pass
    /// over all tokens, per-sequence positions/attention slices).
    fn hidden_batched_f32kv_multi(&mut self, seqs: &[Vec<u32>]) -> Res<Vec<f32>> {
        let t_count: usize = seqs.iter().map(|s| s.len()).sum();
        let mut seq_start: Vec<usize> = Vec::with_capacity(seqs.len());
        let mut pos_of: Vec<usize> = Vec::with_capacity(t_count);
        let mut seq_of: Vec<usize> = Vec::with_capacity(t_count);
        {
            let mut off = 0usize;
            for (si, s) in seqs.iter().enumerate() {
                seq_start.push(off);
                pos_of.extend(0..s.len());
                seq_of.extend(std::iter::repeat(si).take(s.len()));
                off += s.len();
            }
        }
        let embd = self.embd;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let half = hd / 2;
        let kv_dim = self.cfg.head_count_kv as usize * hd;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)).max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let q_dim = heads * hd;
        let nl = self.layers.len();
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..nl).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, hd);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), hd)
        } else { (Vec::new(), 1.0) };
        let vocab = self.model.tensors()[self.tok_embd].dims[1] as usize;
        let mut x = vec![0.0f32; t_count * embd];
        {
            let t = &self.model.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.model.tensor_bytes(t);
            let mut idx = 0usize;
            for s in seqs {
                for &id in s {
                    if id as usize >= vocab { return Err("token id out of vocab".into()); }
                    let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                    quant::dequant_row(t.ty, row, &mut x[idx * embd..(idx + 1) * embd])
                        .map_err(|e| e.to_string())?;
                    idx += 1;
                }
            }
        }
        let mut cos = vec![0.0f32; t_count * half];
        let mut sin = vec![0.0f32; t_count * half];
        let mut cos_swa = vec![0.0f32; t_count * half];
        let mut sin_swa = vec![0.0f32; t_count * half];
        for idx in 0..t_count {
            let p = pos_of[idx] as f32;
            for i in 0..half {
                let ang = p * freqs_main[i];
                cos[idx * half + i] = ang.cos() * attn_main;
                sin[idx * half + i] = ang.sin() * attn_main;
                if need_swa_rope {
                    let ang_s = p * freqs_swa[i];
                    cos_swa[idx * half + i] = ang_s.cos() * attn_swa;
                    sin_swa[idx * half + i] = ang_s.sin() * attn_swa;
                }
            }
        }
        let mut h = vec![0.0f32; t_count * embd];
        let mut q = vec![0.0f32; t_count * q_dim];
        let mut k = vec![0.0f32; t_count * kv_dim];
        let mut v = vec![0.0f32; t_count * kv_dim];
        let mut a = vec![0.0f32; t_count * q_dim];
        let mut g = vec![0.0f32; t_count * ff];
        let mut u = vec![0.0f32; t_count * ff];
        let mut norm_w = vec![0.0f32; embd];
        // f32 KV for this sequence only: [nl][T][kv_dim]
        let mut kv_k = vec![0.0f32; nl * t_count * kv_dim];
        let mut kv_v = vec![0.0f32; nl * t_count * kv_dim];
        let mut scores = vec![0.0f32; t_count];
        for li in 0..nl {
            let l = self.layers[li];
            for t in 0..t_count {
                crate::arch::qwen2::do_rmsnorm(self.model, l.attn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut norm_w)?;
            }
            crate::arch::qwen2::do_matmat(self.model, l.attn_q, &h, t_count, &mut q, &mut self.ws)?;
            crate::arch::qwen2::do_matmat(self.model, l.attn_k, &h, t_count, &mut k, &mut self.ws)?;
            crate::arch::qwen2::do_matmat(self.model, l.attn_v, &h, t_count, &mut v, &mut self.ws)?;
            let qnw: Option<Vec<f32>> = match l.attn_q_norm {
                Some(ti) => {
                    let tref = &self.model.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(tref.ty, self.model.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                    Some(w)
                }
                None => None,
            };
            let knw: Option<Vec<f32>> = match l.attn_k_norm {
                Some(ti) => {
                    let tref = &self.model.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(tref.ty, self.model.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                    Some(w)
                }
                None => None,
            };
            for t in 0..t_count {
                crate::arch::qwen2::do_add_bias(self.model, l.attn_q_b, &mut q[t * q_dim..(t + 1) * q_dim], &mut self.ws.scratch)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_k_b, &mut k[t * kv_dim..(t + 1) * kv_dim], &mut self.ws.scratch)?;
                crate::arch::qwen2::do_add_bias(self.model, l.attn_v_b, &mut v[t * kv_dim..(t + 1) * kv_dim], &mut self.ws.scratch)?;
                if let Some(w) = &qnw {
                    for hh in 0..heads {
                        crate::arch::qwen2::qk_norm_inplace(&mut q[t * q_dim + hh * hd..t * q_dim + (hh + 1) * hd], w, eps);
                    }
                }
                if let Some(w) = &knw {
                    for hh in 0..kv_heads {
                        crate::arch::qwen2::qk_norm_inplace(&mut k[t * kv_dim + hh * hd..t * kv_dim + (hh + 1) * hd], w, eps);
                    }
                }
                if !self.cfg.is_no_rope_layer(li) {
                    if need_swa_rope && self.cfg.is_swa(li) {
                        Self::rope_rotate_local(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd,
                                          &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                        Self::rope_rotate_local(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd,
                                          &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                    } else {
                        Self::rope_rotate_local(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd,
                                          &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                        Self::rope_rotate_local(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd,
                                          &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half], self.cfg.rope_interleaved);
                    }
                }
                let off = (li * t_count + t) * kv_dim;
                kv_k[off..off + kv_dim].copy_from_slice(&k[t * kv_dim..(t + 1) * kv_dim]);
                kv_v[off..off + kv_dim].copy_from_slice(&v[t * kv_dim..(t + 1) * kv_dim]);
            }
            let scale = (hd as f32).sqrt().recip();
            for t in 0..t_count {
                // attention restricted to this token's own sequence slice
                let lo_in_seq = match self.cfg.layer_window(li) {
                    Some(w) => (pos_of[t] + 1).saturating_sub(w as usize),
                    None => 0,
                };
                let start = seq_start[seq_of[t]] + lo_in_seq;
                for head in 0..heads {
                    let kvh = head / group;
                    let qb = head * hd;
                    let qrow = &q[t * q_dim + qb..t * q_dim + qb + hd];
                    for tt in start..=t {
                        let row = (li * t_count + tt) * kv_dim + kvh * hd;
                        scores[tt] = dot4(&kv_k[row..row + hd], qrow) * scale;
                    }
                    crate::arch::qwen2::softmax(&mut scores[start..=t]);
                    a[t * q_dim + qb..t * q_dim + qb + hd].fill(0.0);
                    for tt in start..=t {
                        let p = scores[tt];
                        if p == 0.0 { continue; }
                        let row = (li * t_count + tt) * kv_dim + kvh * hd;
                        let dst = &mut a[t * q_dim + qb..t * q_dim + qb + hd];
                        for j in 0..hd { dst[j] += p * kv_v[row + j]; }
                    }
                }
            }
            crate::arch::qwen2::do_matmat(self.model, l.attn_out, &a, t_count, &mut h, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += h[i]; }
            for t in 0..t_count {
                crate::arch::qwen2::do_rmsnorm(self.model, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut h[t * embd..(t + 1) * embd], &mut norm_w)?;
            }
            crate::arch::qwen2::do_matmat(self.model, l.ffn_gate, &h, t_count, &mut g, &mut self.ws)?;
            crate::arch::qwen2::do_matmat(self.model, l.ffn_up, &h, t_count, &mut u, &mut self.ws)?;
            for i in 0..t_count * ff {
                let gv = g[i];
                g[i] = (gv / (1.0 + (-gv).exp())) * u[i];
            }
            crate::arch::qwen2::do_matmat(self.model, l.ffn_down, &g, t_count, &mut h, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += h[i]; }
        }
        Ok(x)
    }

    fn hidden_batched_f32kv(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        self.hidden_batched_f32kv_multi(&[ids.to_vec()])
    }

    /// Final RMSNorm (output_norm weights) over [T][embd] rows.
    fn apply_final_norm(&self, x: &[f32], t_count: usize) -> Res<Vec<f32>> {
        let eps = self.cfg.norm_rms_eps as f32;
        let t = &self.model.tensors()[self.output_norm];
        let mut w = vec![0.0f32; self.embd];
        quant::dequant_row(t.ty, self.model.tensor_bytes(t), &mut w)
            .map_err(|e| format!("output_norm: {e}"))?;
        let mut out = vec![0.0f32; x.len()];
        for r in 0..t_count {
            rmsnorm_into(&x[r * self.embd..(r + 1) * self.embd], &w, eps,
                         &mut out[r * self.embd..(r + 1) * self.embd]);
        }
        Ok(out)
    }

    /// Default-mode multi-sequence normed hidden rows (one batch forward
    /// per chunk; chunk token cap bounds transient f32 KV memory).
    fn normed_hidden_multi_f32kv(&mut self, seqs: &[Vec<u32>]) -> Res<Vec<Vec<f32>>> {
        let x = self.hidden_batched_f32kv_multi(seqs)?;
        let t_count: usize = seqs.iter().map(|s| s.len()).sum();
        let normed = self.apply_final_norm(&x, t_count)?;
        let mut out = Vec::with_capacity(seqs.len());
        let mut off = 0usize;
        for s in seqs {
            out.push(normed[off * self.embd..(off + s.len()) * self.embd].to_vec());
            off += s.len();
        }
        Ok(out)
    }

    /// Forward + final RMSNorm for every position -> rows [T][embd].
    /// (Norming every row is O(T*embd) and trivial next to the trunk.)
    fn normed_hidden(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        // BERT-family encoder: rows are already post-final-LN (last
        // layer's layer_output_norm); no output_norm RMSNorm applies.
        if matches!(self.trunk, Trunk::Bert(_)) {
            let Trunk::Bert(b) = &mut self.trunk else { unreachable!() };
            let x = b.forward(ids)?;
            if x.len() != ids.len() * self.embd {
                return Err(format!("bert hidden rows {} != {}*{}", x.len(), ids.len(), self.embd));
            }
            return Ok(x);
        }
        let nl = self.cfg.block_count as usize;
        // Mode precedence: F32 (scalar exact-ish token loop) >
        // TOKENLOOP (trunk matvec, Q8 KV) > CUDA (trunk batched, Q8 KV —
        // env opt-in, parity-capped) > Q8KV (trunk batched, Q8 KV)
        // > default batched f32-KV. See module header.
        let x = if std::env::var_os("SQUEEZE_EMBED_F32").is_some() {
            self.hidden_f32(ids)?
        } else if std::env::var_os("SQUEEZE_EMBED_TOKENLOOP").is_some() {
            let Trunk::Qwen(inner) = &mut self.trunk else { unreachable!() };
            let mut acc = vec![0.0f32; ids.len() * self.embd];
            for (pos, &id) in ids.iter().enumerate() {
                inner.embed_pos(id, pos)?;
                inner.run_layers(0..nl, pos)?;
                acc[pos * self.embd..(pos + 1) * self.embd].copy_from_slice(&inner.take_hidden());
            }
            acc
        } else if cuda_embed_wanted() {
            // CUDA trunk via the hidden seam with exact f32 KV
            // (parity class of the CPU default — see module header);
            // loud construction errors name the cause, never silent vectors.
            if self.cuda_inner.is_none() {
                let cfg2 = self.cfg.clone();
                // Window-KV ring buffers are sized for generation reuse;
                // the plain prompt path's per-layer KV slices assume
                // linear rows and panic (slice_mut unwrap) against
                // ring-sized buffers. Embedding forwards are fresh-KV
                // per call (short inputs), so disable ring for this
                // construction only (serialized by the server model
                // mutex / single-threaded CLI).
                let prev_win = std::env::var_os("SQUEEZE_KV_WINDOW");
                // SAFETY: embed calls are serialized (server model mutex /
                // single-threaded CLI); no other thread reads the env here.
                unsafe { std::env::set_var("SQUEEZE_KV_WINDOW", "0"); }
                // Cap the trunk's kv_cap at 4096: the f32-KV embed path
                // never touches the Q8 buffers (fresh single-shot KV), so
                // sizing them by the user ctx (up to 32768) wastes >1.5GB
                // VRAM and OOMs long-doc embeds. Length enforcement stays
                // host-side (check_len vs self.kv_cap).
                let gpu_new = crate::arch::cuda_qwen2::CudaQwen2::new(self.model, cfg2, self.kv_cap.min(4096));
                unsafe {
                    match prev_win {
                        Some(v) => std::env::set_var("SQUEEZE_KV_WINDOW", v),
                        None => std::env::remove_var("SQUEEZE_KV_WINDOW"),
                    }
                }
                self.cuda_inner = Some(gpu_new.map_err(|e| format!("CUDA embedder unavailable: {e}"))?);
            }
            self.cuda_inner.as_mut().unwrap().forward_prompt_cuda_hidden_f32kv(ids, 0)?
        } else if std::env::var("SQUEEZE_EMBED_CUDA").map(|v| v != "0").unwrap_or(false)
            && std::env::var_os("SQUEEZE_CUDA").is_none() {
            return Err("SQUEEZE_EMBED_CUDA=1 requires SQUEEZE_CUDA=1 (CUDA embedder requested explicitly)".into());
        } else if std::env::var_os("SQUEEZE_EMBED_Q8KV").is_some() {
            // v1 default: skip-logits trunk forward, Q8_0 KV.
            match &mut self.trunk {
                Trunk::Qwen(inner) => inner.forward_prompt_hidden(ids, 0)?,
                Trunk::Bert(_) => unreachable!(),
            }
        } else {
            self.hidden_batched_f32kv(ids)?
        };
        if x.len() != ids.len() * self.embd {
            return Err(format!("hidden rows {} != {}*{}", x.len(), ids.len(), self.embd));
        }
        self.apply_final_norm(&x, ids.len())
    }

    /// One embedding (pooled + L2-normalised) for a token sequence.
    pub fn embed_ids(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        self.check_len(ids)?;
        let rows = self.normed_hidden(ids)?;
        pool_hidden(&rows, ids.len(), self.embd, self.pooling)
    }

    /// Embeddings for many sequences. Default mode: cross-text batched
    /// forwards (one matmat pass per chunk of ≤ EMBED_BATCH_TOKENS tokens,
    /// chunk cap bounds transient f32 KV memory). Diagnostic env modes
    /// keep the sequential per-sequence forwards.
    pub fn embed_seqs(&mut self, seqs: &[Vec<u32>]) -> Res<Vec<Vec<f32>>> {
        const EMBED_BATCH_TOKENS: usize = 1024;
        let default_batched = std::env::var_os("SQUEEZE_EMBED_F32").is_none()
            && std::env::var_os("SQUEEZE_EMBED_TOKENLOOP").is_none()
            && std::env::var_os("SQUEEZE_EMBED_Q8KV").is_none()
            && !cuda_embed_wanted()
            && matches!(self.trunk, Trunk::Qwen(_)); // BERT: sequential per-seq forwards
        if default_batched && !seqs.is_empty() {
            for s in seqs { self.check_len(s)?; }
            let mut out: Vec<Vec<f32>> = Vec::with_capacity(seqs.len());
            let mut i = 0usize;
            while i < seqs.len() {
                let mut j = i;
                let mut sum = 0usize;
                while j < seqs.len() && (sum + seqs[j].len() <= EMBED_BATCH_TOKENS || j == i) {
                    sum += seqs[j].len();
                    j += 1;
                }
                let chunk = &seqs[i..j];
                let rows = self.normed_hidden_multi_f32kv(chunk)?;
                for (r, s) in rows.iter().zip(chunk.iter()) {
                    out.push(pool_hidden(r, s.len(), self.embd, self.pooling)?);
                }
                i = j;
            }
            return Ok(out);
        }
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
    fn rope_rotate_local_pairing_modes() {
        // F4: embedder rope must honor cfg.rope_interleaved (llama-family
        // embedding checkpoints store adjacent pairs; halves otherwise).
        let hd = 8usize;
        let heads = 2usize;
        let cos: Vec<f32> = (0..hd / 2).map(|i| (0.3 * i as f32).cos()).collect();
        let sin: Vec<f32> = (0..hd / 2).map(|i| (0.3 * i as f32).sin()).collect();
        let orig: Vec<f32> = (0..heads * hd).map(|i| i as f32 * 0.7 - 3.0).collect();
        // Interleaved reference: pairs (2i, 2i+1) per head.
        let mut expect_il = orig.clone();
        for h in 0..heads {
            for i in 0..hd / 2 {
                let (a, b) = (orig[h * hd + 2 * i], orig[h * hd + 2 * i + 1]);
                expect_il[h * hd + 2 * i] = a * cos[i] - b * sin[i];
                expect_il[h * hd + 2 * i + 1] = b * cos[i] + a * sin[i];
            }
        }
        let mut got = orig.clone();
        Embedder::rope_rotate_local(&mut got, heads, hd, &cos, &sin, true);
        assert_eq!(got, expect_il, "interleaved pairing mismatch");
        // Halves reference: pairs (i, i+half) per head.
        let mut expect_h = orig.clone();
        for h in 0..heads {
            for i in 0..hd / 2 {
                let (a, b) = (orig[h * hd + i], orig[h * hd + i + hd / 2]);
                expect_h[h * hd + i] = a * cos[i] - b * sin[i];
                expect_h[h * hd + i + hd / 2] = b * cos[i] + a * sin[i];
            }
        }
        let mut got = orig.clone();
        Embedder::rope_rotate_local(&mut got, heads, hd, &cos, &sin, false);
        assert_eq!(got, expect_h, "halves pairing mismatch");
        assert_ne!(expect_il, expect_h, "modes must actually differ");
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
