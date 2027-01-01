//! BERT-family encoder (nomic-bert / bert) for embeddings — CPU.
//!
//! Equations mirror vendored llama.cpp (`src/models/bert.cpp` graph +
//! `nomic-bert.cpp` tensor loading):
//! - input: token_embd + token_types row 0 (sentence A, hardcoded like
//!   llama.cpp) [+ learned pos_embd for plain `bert` arch] -> LayerNorm
//!   (token_embd_norm w/b).
//! - per layer (post-LN): fused QKV (`attn_qkv.weight`, split Q|K|V by
//!   output rows; optional fused bias) -> RoPE for nomic-bert only ->
//!   bidirectional attention (no mask, no cache) -> attn_output(+bias)
//!   -> residual -> LayerNorm(attn_output_norm).
//! - FFN: SwiGLU (gate+up, SiLU) for nomic-bert; plain GELU FFN (up/down)
//!   for bert arch — selected by presence of `ffn_gate.weight`.
//! - residual -> LayerNorm(layer_output_norm).
//! No q/k norm support (absent in nomic GGUFs): present tensors are a
//! loud error, never silently skipped (llama.cpp applies them).
//!
//! Projections use the trunk int8-activation matmat (same numerics class
//! as the Qwen3 embedder default mode); attention itself is exact f32.

use crate::gguf::Model;
use crate::quant;

type Res<T> = Result<T, String>;

struct BertLayer {
    qkv_w: usize,
    qkv_b: Option<usize>,
    wo_w: usize,
    wo_b: Option<usize>,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    ffn_gate: Option<usize>,
    ffn_gate_b: Option<usize>,
    ffn_up: usize,
    ffn_up_b: Option<usize>,
    ffn_down: usize,
    ffn_down_b: Option<usize>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
}

pub struct BertEncoder<'m> {
    m: &'m Model,
    embd: usize,
    heads: usize,
    hd: usize,
    ff: usize,
    eps: f32,
    rope_freqs: Vec<f32>,
    rope_attn: f32,
    tok_embd: usize,
    vocab: usize,
    type_embd: Option<usize>,
    pos_embd: Option<usize>,
    tok_norm_w: Vec<f32>,
    tok_norm_b: Vec<f32>,
    layers: Vec<BertLayer>,
    ws: quant::Workspace,
}

fn layernorm_into(x: &[f32], w: &[f32], b: &[f32], eps: f32, dst: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(dst.len(), n);
    let mean: f32 = x.iter().sum::<f32>() / n as f32;
    let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        dst[i] = (x[i] - mean) * inv * w.get(i).copied().unwrap_or(1.0) + b.get(i).copied().unwrap_or(0.0);
    }
}

impl<'m> BertEncoder<'m> {
    pub fn new(m: &'m Model, cfg: &crate::config::ArchConfig) -> Res<Self> {
        let arch = cfg.arch.as_str();
        if arch != "nomic-bert" && arch != "bert" {
            return Err(format!("bert module: unsupported arch {arch} (nomic-bert/bert only)"));
        }
        let embd = cfg.embedding_length as usize;
        let heads = cfg.head_count as usize;
        let hd = cfg.head_dim() as usize;
        let ff = cfg.feed_forward_length as usize;
        let nl = cfg.block_count as usize;
        if heads == 0 || hd == 0 || heads * hd != embd {
            return Err(format!("bert: embd {embd} != heads {heads} * head_dim {hd}"));
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("bert: missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let deq1d = |ti: usize| -> Res<Vec<f32>> {
            let t = &m.tensors()[ti];
            let n = t.dims[..t.n_dims as usize].iter().product::<u64>() as usize;
            let mut v = vec![0.0f32; n];
            quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v)
                .map_err(|e| format!("bert {}: {e}", t.name))?;
            Ok(v)
        };
        let tok_embd = idx("token_embd.weight")?;
        let type_embd = idx_opt("token_types.weight");
        let pos_embd = if arch == "bert" { Some(idx("pos_embd.weight")?) } else { None };
        let tok_norm_w = deq1d(idx("token_embd_norm.weight")?)?;
        let tok_norm_b = deq1d(idx("token_embd_norm.bias")?)?;
        // Learned-position rows count bounds sequence length for plain bert.
        let mut layers = Vec::with_capacity(nl);
        for i in 0..nl {
            let p = format!("blk.{i}");
            if idx_opt(&format!("{p}.attn_q_norm.weight")).is_some()
                || idx_opt(&format!("{p}.attn_k_norm.weight")).is_some() {
                return Err(format!("bert layer {i}: attn_q/k_norm present but not implemented (nomic-bert GGUFs carry none)"));
            }
            let qkv_w = idx(&format!("{p}.attn_qkv.weight"))?;
            {
                let t = &m.tensors()[qkv_w];
                let (cols, rows) = (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 });
                if cols != embd || rows != 3 * embd {
                    return Err(format!("bert {p}.attn_qkv.weight: expected [{embd}, {}], got [{cols}, {rows}]", 3 * embd));
                }
            }
            layers.push(BertLayer {
                qkv_w,
                qkv_b: idx_opt(&format!("{p}.attn_qkv.bias")),
                wo_w: idx(&format!("{p}.attn_output.weight"))?,
                wo_b: idx_opt(&format!("{p}.attn_output.bias")),
                attn_norm_w: deq1d(idx(&format!("{p}.attn_output_norm.weight"))?)?,
                attn_norm_b: deq1d(idx(&format!("{p}.attn_output_norm.bias"))?)?,
                ffn_gate: idx_opt(&format!("{p}.ffn_gate.weight")),
                ffn_gate_b: idx_opt(&format!("{p}.ffn_gate.bias")),
                ffn_up: idx(&format!("{p}.ffn_up.weight"))?,
                ffn_up_b: idx_opt(&format!("{p}.ffn_up.bias")),
                ffn_down: idx(&format!("{p}.ffn_down.weight"))?,
                ffn_down_b: idx_opt(&format!("{p}.ffn_down.bias")),
                out_norm_w: deq1d(idx(&format!("{p}.layer_output_norm.weight"))?)?,
                out_norm_b: deq1d(idx(&format!("{p}.layer_output_norm.bias"))?)?,
            });
        }
        let eps = m.get_f64(&format!("{arch}.attention.layer_norm_epsilon")).unwrap_or(1e-12) as f32;
        let (rope_freqs, rope_attn) = if arch == "nomic-bert" {
            cfg.rope_freqs(cfg.rope_freq_base, hd)
        } else { (Vec::new(), 1.0) };
        let vocab = {
            let t = &m.tensors()[tok_embd];
            if t.n_dims > 1 { t.dims[1] as usize } else { 0 }
        };
        Ok(BertEncoder {
            m, embd, heads, hd, ff, eps, rope_freqs, rope_attn,
            tok_embd, vocab, type_embd, pos_embd, tok_norm_w, tok_norm_b, layers,
            ws: quant::Workspace::new(),
        })
    }

    fn matmat_tok(&mut self, ti: usize, x: &[f32], t_count: usize, dst: &mut [f32]) -> Res<()> {
        let t = &self.m.tensors()[ti];
        let cols = t.dims[0] as usize;
        let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
        quant::matmat(t.ty, self.m.tensor_bytes(t), rows, cols, x, t_count, dst, &mut self.ws)
            .map_err(|e| format!("bert {} matmat: {e}", t.name))
    }

    fn add_bias_rows(&self, ti: Option<usize>, x: &mut [f32], t_count: usize, width: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let t = &self.m.tensors()[ti];
        let n = t.dims[..t.n_dims as usize].iter().product::<u64>() as usize;
        if n != width {
            return Err(format!("bert {} bias len {n} != width {width}", t.name));
        }
        let mut b = vec![0.0f32; n];
        quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut b)
            .map_err(|e| format!("bert {}: {e}", t.name))?;
        for tok in 0..t_count {
            for j in 0..width { x[tok * width + j] += b[j]; }
        }
        Ok(())
    }

    /// Full bidirectional forward: returns post-final-LN rows [T][embd].
    pub fn forward(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        let (embd, hd, heads, ff) = (self.embd, self.hd, self.heads, self.ff);
        let t_count = ids.len();
        if t_count == 0 { return Err("bert: empty input".into()); }
        // input embeddings (+ type row 0, + learned pos for plain bert)
        let mut x = vec![0.0f32; t_count * embd];
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let vocab = if t.n_dims > 1 { t.dims[1] as usize } else { 0 };
            let bytes = self.m.tensor_bytes(t);
            let mut type_row = vec![0.0f32; embd];
            if let Some(ti) = self.type_embd {
                let tt = &self.m.tensors()[ti];
                let (p2, b2, _) = crate::gguf::type_block(tt.ty).unwrap();
                let rb2 = embd / p2 as usize * b2 as usize;
                quant::dequant_row(tt.ty, &self.m.tensor_bytes(tt)[..rb2], &mut type_row)
                    .map_err(|e| format!("bert token_types: {e}"))?;
            }
            let mut pos_rows: Vec<f32> = Vec::new();
            if let Some(ti) = self.pos_embd {
                let tt = &self.m.tensors()[ti];
                let (p2, b2, _) = crate::gguf::type_block(tt.ty).unwrap();
                let rb2 = embd / p2 as usize * b2 as usize;
                let npos = if tt.n_dims > 1 { tt.dims[1] as usize } else { 0 };
                if t_count > npos {
                    return Err(format!("bert: input len {t_count} exceeds learned positions {npos}"));
                }
                pos_rows = vec![0.0f32; npos * embd];
                quant::dequant_row(tt.ty, self.m.tensor_bytes(tt), &mut pos_rows)
                    .map_err(|e| format!("bert pos_embd: {e}"))?;
                let _ = rb2;
            }
            for (tok, &id) in ids.iter().enumerate() {
                if id as usize >= vocab {
                    return Err(format!("bert: token id {id} out of vocab {vocab}"));
                }
                let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                let dst = &mut x[tok * embd..(tok + 1) * embd];
                quant::dequant_row(t.ty, row, dst).map_err(|e| e.to_string())?;
                for j in 0..embd { dst[j] += type_row[j]; }
                if !pos_rows.is_empty() {
                    for j in 0..embd { dst[j] += pos_rows[tok * embd + j]; }
                }
            }
        }
        // embed LayerNorm
        {
            let mut y = vec![0.0f32; t_count * embd];
            for tok in 0..t_count {
                layernorm_into(&x[tok * embd..(tok + 1) * embd], &self.tok_norm_w, &self.tok_norm_b, self.eps,
                               &mut y[tok * embd..(tok + 1) * embd]);
            }
            x = y;
        }
        // Debug stage dumps (env-gated, parity diagnosis): writes rows
        // after embed-LN (stage0) and after each layer to {prefix}{i}.bin.
        let dump = std::env::var("SQUEEZE_BERT_DUMP").ok();
        let write_stage = |stage: usize, rows: &[f32]| {
            if let Some(p) = &dump {
                let path = format!("{p}{stage}.bin");
                if let Ok(mut f) = std::fs::File::create(&path) {
                    use std::io::Write;
                    let _ = f.write_all(unsafe {
                        std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4)
                    });
                }
            }
        };
        write_stage(0, &x);
        let is_nomic = self.m.get_str("general.architecture").map(|a| a == "nomic-bert").unwrap_or(false);
        let mut cos = vec![0.0f32; t_count * (hd / 2)];
        let mut sin = vec![0.0f32; t_count * (hd / 2)];
        if is_nomic {
            for tok in 0..t_count {
                for i in 0..hd / 2 {
                    let ang = tok as f32 * self.rope_freqs[i];
                    cos[tok * (hd / 2) + i] = ang.cos() * self.rope_attn;
                    sin[tok * (hd / 2) + i] = ang.sin() * self.rope_attn;
                }
            }
        }
        let mut qkv = vec![0.0f32; t_count * 3 * embd];
        let mut attn = vec![0.0f32; t_count * embd];
        let mut scores = vec![0.0f32; t_count];
        for li in 0..self.layers.len() {
            let (qkv_w, qkv_b, wo_w, wo_b, ffn_gate, ffn_gate_b, ffn_up, ffn_up_b, ffn_down, ffn_down_b) = {
                let l = &self.layers[li];
                (l.qkv_w, l.qkv_b, l.wo_w, l.wo_b, l.ffn_gate, l.ffn_gate_b, l.ffn_up, l.ffn_up_b, l.ffn_down, l.ffn_down_b)
            };
            let inp = x.clone();
            self.matmat_tok(qkv_w, &inp, t_count, &mut qkv)?;
            self.add_bias_rows(qkv_b, &mut qkv, t_count, 3 * embd)?;
            // RoPE (nomic-bert only): NeoX halves over the full head_dim.
            if is_nomic {
                let half = hd / 2;
                for off in [0usize, embd] {
                    for tok in 0..t_count {
                        let row = &mut qkv[tok * 3 * embd + off..tok * 3 * embd + off + embd];
                        for h in 0..heads {
                            let b = h * hd;
                            for i in 0..half {
                                let (a, b_) = (row[b + i], row[b + i + half]);
                                let (c, s) = (cos[tok * half + i], sin[tok * half + i]);
                                row[b + i] = a * c - b_ * s;
                                row[b + i + half] = b_ * c + a * s;
                            }
                        }
                    }
                }
            }
            // Bidirectional attention per head (exact f32, no cache).
            let scale = 1.0 / (hd as f32).sqrt();
            for tok in 0..t_count {
                for h in 0..heads {
                    let qb = tok * 3 * embd + h * hd;
                    for s in 0..t_count {
                        let kb = s * 3 * embd + embd + h * hd;
                        let mut acc = 0.0f32;
                        for j in 0..hd { acc += qkv[kb + j] * qkv[qb + j]; }
                        scores[s] = acc * scale;
                    }
                    crate::arch::qwen2::softmax(&mut scores);
                    let ob = tok * embd + h * hd;
                    attn[ob..ob + hd].fill(0.0);
                    for s in 0..t_count {
                        let p = scores[s];
                        if p == 0.0 { continue; }
                        let vb = s * 3 * embd + 2 * embd + h * hd;
                        for j in 0..hd { attn[ob + j] += p * qkv[vb + j]; }
                    }
                }
            }
            let mut cur = vec![0.0f32; t_count * embd];
            self.matmat_tok(wo_w, &attn, t_count, &mut cur)?;
            self.add_bias_rows(wo_b, &mut cur, t_count, embd)?;
            for i in 0..cur.len() { cur[i] += inp[i]; }
            {
                let mut y = vec![0.0f32; t_count * embd];
                for tok in 0..t_count {
                    let (nw, nb) = (&self.layers[li].attn_norm_w, &self.layers[li].attn_norm_b);
                    layernorm_into(&cur[tok * embd..(tok + 1) * embd], nw, nb, self.eps,
                                   &mut y[tok * embd..(tok + 1) * embd]);
                }
                cur = y;
            }
            let ffn_inp = cur.clone();
            let ffn_out = if let Some(gt) = ffn_gate {
                let mut g = vec![0.0f32; t_count * ff];
                let mut u = vec![0.0f32; t_count * ff];
                self.matmat_tok(gt, &cur, t_count, &mut g)?;
                self.add_bias_rows(ffn_gate_b, &mut g, t_count, ff)?;
                self.matmat_tok(ffn_up, &cur, t_count, &mut u)?;
                self.add_bias_rows(ffn_up_b, &mut u, t_count, ff)?;
                for i in 0..g.len() {
                    let gv = g[i];
                    g[i] = (gv / (1.0 + (-gv).exp())) * u[i];
                }
                let mut d = vec![0.0f32; t_count * embd];
                self.matmat_tok(ffn_down, &g, t_count, &mut d)?;
                self.add_bias_rows(ffn_down_b, &mut d, t_count, embd)?;
                d
            } else {
                // Plain BERT GELU FFN (exact erf per ggml_gelu_erf in the
                // vendored graph for LLM_ARCH_BERT's FFN_GELU path is the
                // tanh approximation in ggml-cpu vec.h — use tanh form via
                // the same formula as gemma gelu_tanh for consistency with
                // llama.cpp's LLM_FFN_GELU on CPU.)
                let mut u = vec![0.0f32; t_count * ff];
                self.matmat_tok(ffn_up, &cur, t_count, &mut u)?;
                self.add_bias_rows(ffn_up_b, &mut u, t_count, ff)?;
                for v in u.iter_mut() {
                    *v = 0.5 * *v * (1.0 + (0.79788456 * *v * (1.0 + 0.044715 * *v * *v)).tanh());
                }
                let mut d = vec![0.0f32; t_count * embd];
                self.matmat_tok(ffn_down, &u, t_count, &mut d)?;
                self.add_bias_rows(ffn_down_b, &mut d, t_count, embd)?;
                d
            };
            for i in 0..x.len() { x[i] = ffn_out[i] + ffn_inp[i]; }
            let mut y = vec![0.0f32; t_count * embd];
            for tok in 0..t_count {
                layernorm_into(&x[tok * embd..(tok + 1) * embd], &self.layers[li].out_norm_w, &self.layers[li].out_norm_b, self.eps,
                               &mut y[tok * embd..(tok + 1) * embd]);
            }
            x = y;
            write_stage(li + 1, &x);
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "oracle: needs ../test-fixtures/tiny-nomic-bert.gguf (mk_tiny_nomic.py)"]
    fn tiny_nomic_matches_numpy_oracle() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let m = crate::gguf::Model::open(&dir.join("tiny-nomic-bert.gguf")).expect("tiny fixture");
        let cfg = crate::config::ArchConfig::from_model(&m).expect("cfg");
        let mut enc = BertEncoder::new(&m, &cfg).expect("bert new");
        let rows = enc.forward(&[1, 4, 5, 2]).expect("forward");
        let pooled = crate::arch::embed::pool_hidden(&rows, 4, 32, crate::arch::embed::Pooling::Mean)
            .expect("pool");
        let txt = std::fs::read_to_string(dir.join("bert-oracle/tiny-nomic-reference.json")).expect("ref json");
        let v = crate::json::parse(&txt).expect("ref parse");
        let arr = v.get("embeddings").and_then(|e| e.as_arr()).expect("embeddings arr");
        let exp0 = arr[0].as_arr().expect("emb0");
        assert_eq!(pooled.len(), exp0.len());
        let dot: f32 = pooled.iter().zip(exp0.iter()).map(|(a, b)| a * b.as_f64().unwrap_or(0.0) as f32).sum();
        assert!(dot > 0.9999, "cosine vs oracle = {dot}");
    }
}

/// Embedding-only stub Decoder: BERT GGUFs are served for embeddings;
/// generation methods fail loudly (never silently fabricate logits).
/// Exists so `make_decoder`/server loading succeeds for embed-only
/// archs without a generation trunk.
impl crate::arch::Decoder for BertEncoder<'_> {
    fn vocab(&self) -> usize { self.vocab }
    fn forward_prompt(&mut self, _ids: &[u32], _start_pos: usize) -> Result<Vec<f32>, String> {
        Err("bert: embedding-only encoder model, no generation".into())
    }
    fn forward_prompt_all(&mut self, _ids: &[u32], _start_pos: usize) -> Result<Vec<f32>, String> {
        Err("bert: embedding-only encoder model, no generation".into())
    }
    fn forward_token(&mut self, _id: u32, _pos: usize) -> Result<Vec<f32>, String> {
        Err("bert: embedding-only encoder model, no generation".into())
    }
}
