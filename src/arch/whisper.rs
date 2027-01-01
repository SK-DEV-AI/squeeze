//! Whisper standalone seq2seq ASR (CPU v1) — legacy GGML files.
//!
//! Format/load path: `gguf::Model::open_legacy_whisper` (whisper.cpp
//! `whisper_model_load` layout). Equations mirror whisper.cpp's graph
//! builders (`whisper_build_graph_conv/encoder/cross/decoder` in
//! ggml-org/whisper.cpp `src/whisper.cpp`), cross-checked against
//! llama.cpp mtmd `whisper-enc.cpp` (conv stem + ViT encoder):
//! - Encoder: Conv1d(k3, pad1, GELU) -> Conv1d(k3, stride2, pad1,
//!   GELU) -> + learned positional embedding -> pre-LN blocks
//!   (LN->MHSA(biased Q/V, unbiased K)->out+bias->+residual;
//!    LN->FFN(GELU-erf default)->+residual) -> final LN.
//! - Cross K/V per decoder layer are precomputed once per window
//!   from the encoder output (K scaled hd^-0.25, no bias; V + bias),
//!   exactly whisper.cpp's `whisper_build_graph_cross` cache.
//! - Decoder: token + positional embeddings -> per layer pre-LN
//!   causal self-attention (own KV cache, Q/K each scaled hd^-0.25
//!   == scores x hd^-0.5) -> residual -> pre-LN cross-attention ->
//!   residual -> pre-LN GELU FFN -> residual; final LN; tied
//!   lm_head = token embedding matrix.
//! - Decode: greedy per 30 s window, prompt
//!   [SOT, lang?, transcribe, <|notimestamps|>] (whisper.cpp
//!   `prompt_init`), special tokens (all ids >= vocab entries except
//!   EOT-as-stop) suppressed so they never leak into text.
//!
//! GELU note: whisper.cpp standalone calls ggml `gelu` (the tanh
//! approximation, ggml-cpu/vec.h `ggml_gelu_f32`); llama.cpp mtmd's
//! whisper-enc uses `ggml_gelu_erf`; HF PyTorch uses exact erf.
//! Default here is erf-GELU (brief + mtmd + HF); `SQUEEZE_WHISPER_TANH=1`
//! selects the tanh form for whisper.cpp-binary parity A/B. Both are
//! value-tested below.
//!
//! The `Decoder` trait impl is deliberately loud: generation methods
//! error (seq2seq models are driven via `transcribe` /
//! `transcribe_audio`, exposed to the server through the trait), and
//! `set_encoder_output` accepts the encoder output rows [T][d] as the
//! seam mirror of `forward_prompt_embd`.

use crate::gguf::Model;
use crate::quant;
use std::sync::OnceLock;

type Res<T> = Result<T, String>;

/// One decoded 30 s window (segment times are window bounds in v1 —
/// no token timestamps are decoded).
#[derive(Debug, Clone)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Transcription {
    pub text: String,
    pub language: String,
    pub duration: f32,
    pub segments: Vec<Segment>,
}

/// whisper.cpp `g_lang` table (code by language id), extracted from
/// ggml-org/whisper.cpp src/whisper.cpp.
pub(crate) const LANG_CODES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar",
    "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu",
    "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa",
    "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn",
    "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
    "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
    "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw",
    "su", "yue",
];

fn use_tanh_gelu() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("SQUEEZE_WHISPER_TANH").is_some_and(|v| v != "0"))
}

/// Abramowitz-Stegun 7.1.26 erf (abs error <= 1.5e-7), f64 core.
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 6.0 { return sign; }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t * (-ax * ax).exp();
    sign * y
}

pub fn gelu_erf(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_f64(xd / std::f64::consts::SQRT_2))) as f32
}

pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * x * (1.0 + 0.044715 * x * x)).tanh())
}

fn gelu(x: f32) -> f32 {
    if use_tanh_gelu() { gelu_tanh(x) } else { gelu_erf(x) }
}

fn layernorm_into(x: &[f32], w: &[f32], b: &[f32], eps: f32, dst: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(dst.len(), n);
    let mean: f32 = x.iter().sum::<f32>() / n as f32;
    let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        dst[i] = (x[i] - mean) * inv * w.get(i).copied().unwrap_or(1.0)
            + b.get(i).copied().unwrap_or(0.0);
    }
}

fn f32_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

#[derive(Clone)]
struct EncLayer {
    attn_ln_w: Vec<f32>, attn_ln_b: Vec<f32>,
    q_w: usize, q_b: Vec<f32>, k_w: usize, v_w: usize, v_b: Vec<f32>,
    o_w: usize, o_b: Vec<f32>,
    mlp_ln_w: Vec<f32>, mlp_ln_b: Vec<f32>,
    mlp0_w: usize, mlp0_b: Vec<f32>, mlp1_w: usize, mlp1_b: Vec<f32>,
}

#[derive(Clone)]
struct DecLayer {
    attn_ln_w: Vec<f32>, attn_ln_b: Vec<f32>,
    q_w: usize, q_b: Vec<f32>, k_w: usize, v_w: usize, v_b: Vec<f32>,
    o_w: usize, o_b: Vec<f32>,
    cross_ln_w: Vec<f32>, cross_ln_b: Vec<f32>,
    cq_w: usize, cq_b: Vec<f32>, ck_w: usize, cv_w: usize, cv_b: Vec<f32>,
    co_w: usize, co_b: Vec<f32>,
    mlp_ln_w: Vec<f32>, mlp_ln_b: Vec<f32>,
    mlp0_w: usize, mlp0_b: Vec<f32>, mlp1_w: usize, mlp1_b: Vec<f32>,
}

pub struct WhisperDecoder<'m> {
    m: &'m Model,
    // hparams
    n_vocab: usize,
    n_audio_ctx: usize,
    d: usize,
    enc_heads: usize,
    hd_enc: usize,
    n_enc_layer: usize,
    n_text_ctx: usize,
    dec_heads: usize,
    hd_dec: usize,
    n_dec_layer: usize,
    n_mel: usize,
    multilingual: bool,
    num_languages: usize,
    vocab_entries: usize,
    // specials (whisper.cpp whisper_vocab defaults + multilingual shift)
    tok_eot: u32,
    tok_sot: u32,
    tok_transcribe: u32,
    tok_not: u32,
    // tensors
    tok_embd: usize,
    enc_pos: Vec<f32>,
    dec_pos: Vec<f32>,
    conv1_w: usize, conv1_b: Vec<f32>,
    conv2_w: usize, conv2_b: Vec<f32>,
    enc_layers: Vec<EncLayer>,
    dec_layers: Vec<DecLayer>,
    enc_ln_w: Vec<f32>, enc_ln_b: Vec<f32>,
    dec_ln_w: Vec<f32>, dec_ln_b: Vec<f32>,
    ws: quant::Workspace,
    // runtime state
    enc_out: Option<Vec<f32>>,
    cross_k: Vec<Vec<f32>>, // [dec_layer] [n_audio_ctx][d]
    cross_v: Vec<Vec<f32>>,
    kv_k: Vec<Vec<f32>>, // [dec_layer] [n_text_ctx][d]
    kv_v: Vec<Vec<f32>>,
    kv_len: usize,
}

impl<'m> WhisperDecoder<'m> {
    pub fn new(m: &'m Model) -> Res<Self> {
        let meta = m.legacy_whisper()
            .ok_or("whisper: not a legacy GGML whisper file (no legacy header parsed)")?;
        let hp = meta.hparams;
        let (n_vocab, n_audio_ctx, d, enc_heads, n_enc_layer,
             n_text_ctx, d_text, dec_heads, n_dec_layer, n_mel) =
            (hp[0] as usize, hp[1] as usize, hp[2] as usize, hp[3] as usize,
             hp[4] as usize, hp[5] as usize, hp[6] as usize, hp[7] as usize,
             hp[8] as usize, hp[9] as usize);
        if d_text != d {
            return Err(format!("whisper: text/audio state mismatch ({d_text} != {d})"));
        }
        if enc_heads == 0 || dec_heads == 0 || d % enc_heads != 0 || d % dec_heads != 0 {
            return Err("whisper: head count does not divide state dim".into());
        }
        let hd_enc = d / enc_heads;
        let hd_dec = d / dec_heads;
        let multilingual = n_vocab >= 51865;
        let num_languages = if multilingual { n_vocab - 51765 - 1 } else { 0 };
        // whisper_vocab specials (loader shifts for multilingual).
        let (mut tok_eot, mut tok_sot, mut tok_transcribe, mut tok_not) =
            (50256u32, 50257u32, 50358u32, 50362u32);
        if multilingual {
            tok_eot += 1;
            tok_sot += 1;
            let dt = (num_languages as i64 - 98) as u32;
            tok_transcribe += dt;
            tok_not += dt;
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("whisper: missing tensor {name}"))
        };
        let deq1d = |ti: usize| -> Res<Vec<f32>> {
            let t = &m.tensors()[ti];
            let n = t.dims[..t.n_dims as usize].iter().product::<u64>() as usize;
            let mut v = vec![0.0f32; n];
            quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v)
                .map_err(|e| format!("whisper {}: {e}", t.name))?;
            Ok(v)
        };
        let tok_embd = idx("decoder.token_embedding.weight")?;
        {
            let t = &m.tensors()[tok_embd];
            let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 0 };
            if rows != n_vocab || t.dims[0] as usize != d {
                return Err(format!(
                    "whisper decoder.token_embedding.weight: dims [{}, {}], want [{d}, {n_vocab}]",
                    t.dims[0], t.dims[1]));
            }
        }
        let enc_pos = deq1d(idx("encoder.positional_embedding")?)?;
        let dec_pos = deq1d(idx("decoder.positional_embedding")?)?;
        if enc_pos.len() != n_audio_ctx * d {
            return Err(format!("whisper encoder.positional_embedding len {} != {n_audio_ctx}*{d}", enc_pos.len()));
        }
        if dec_pos.len() != n_text_ctx * d {
            return Err(format!("whisper decoder.positional_embedding len {} != {n_text_ctx}*{d}", dec_pos.len()));
        }
        let conv1_w = idx("encoder.conv1.weight")?;
        let conv1_b = deq1d(idx("encoder.conv1.bias")?)?;
        let conv2_w = idx("encoder.conv2.weight")?;
        let conv2_b = deq1d(idx("encoder.conv2.bias")?)?;
        {
            let t = &m.tensors()[conv1_w];
            if t.n_dims != 3 || t.dims[0] != 3 || t.dims[1] as usize != n_mel
                || t.dims[2] as usize != d {
                return Err(format!("whisper encoder.conv1.weight dims {:?}, want [3, {n_mel}, {d}]",
                    &t.dims[..t.n_dims as usize]));
            }
            let t = &m.tensors()[conv2_w];
            if t.n_dims != 3 || t.dims[0] != 3 || t.dims[1] as usize != d
                || t.dims[2] as usize != d {
                return Err("whisper encoder.conv2.weight dims mismatch".into());
            }
        }
        let mut enc_layers = Vec::with_capacity(n_enc_layer);
        for i in 0..n_enc_layer {
            let p = format!("encoder.blocks.{i}");
            enc_layers.push(EncLayer {
                attn_ln_w: deq1d(idx(&format!("{p}.attn_ln.weight"))?)?,
                attn_ln_b: deq1d(idx(&format!("{p}.attn_ln.bias"))?)?,
                q_w: idx(&format!("{p}.attn.query.weight"))?,
                q_b: deq1d(idx(&format!("{p}.attn.query.bias"))?)?,
                k_w: idx(&format!("{p}.attn.key.weight"))?,
                v_w: idx(&format!("{p}.attn.value.weight"))?,
                v_b: deq1d(idx(&format!("{p}.attn.value.bias"))?)?,
                o_w: idx(&format!("{p}.attn.out.weight"))?,
                o_b: deq1d(idx(&format!("{p}.attn.out.bias"))?)?,
                mlp_ln_w: deq1d(idx(&format!("{p}.mlp_ln.weight"))?)?,
                mlp_ln_b: deq1d(idx(&format!("{p}.mlp_ln.bias"))?)?,
                mlp0_w: idx(&format!("{p}.mlp.0.weight"))?,
                mlp0_b: deq1d(idx(&format!("{p}.mlp.0.bias"))?)?,
                mlp1_w: idx(&format!("{p}.mlp.2.weight"))?,
                mlp1_b: deq1d(idx(&format!("{p}.mlp.2.bias"))?)?,
            });
        }
        let mut dec_layers = Vec::with_capacity(n_dec_layer);
        for i in 0..n_dec_layer {
            let p = format!("decoder.blocks.{i}");
            dec_layers.push(DecLayer {
                attn_ln_w: deq1d(idx(&format!("{p}.attn_ln.weight"))?)?,
                attn_ln_b: deq1d(idx(&format!("{p}.attn_ln.bias"))?)?,
                q_w: idx(&format!("{p}.attn.query.weight"))?,
                q_b: deq1d(idx(&format!("{p}.attn.query.bias"))?)?,
                k_w: idx(&format!("{p}.attn.key.weight"))?,
                v_w: idx(&format!("{p}.attn.value.weight"))?,
                v_b: deq1d(idx(&format!("{p}.attn.value.bias"))?)?,
                o_w: idx(&format!("{p}.attn.out.weight"))?,
                o_b: deq1d(idx(&format!("{p}.attn.out.bias"))?)?,
                cross_ln_w: deq1d(idx(&format!("{p}.cross_attn_ln.weight"))?)?,
                cross_ln_b: deq1d(idx(&format!("{p}.cross_attn_ln.bias"))?)?,
                cq_w: idx(&format!("{p}.cross_attn.query.weight"))?,
                cq_b: deq1d(idx(&format!("{p}.cross_attn.query.bias"))?)?,
                ck_w: idx(&format!("{p}.cross_attn.key.weight"))?,
                cv_w: idx(&format!("{p}.cross_attn.value.weight"))?,
                cv_b: deq1d(idx(&format!("{p}.cross_attn.value.bias"))?)?,
                co_w: idx(&format!("{p}.cross_attn.out.weight"))?,
                co_b: deq1d(idx(&format!("{p}.cross_attn.out.bias"))?)?,
                mlp_ln_w: deq1d(idx(&format!("{p}.mlp_ln.weight"))?)?,
                mlp_ln_b: deq1d(idx(&format!("{p}.mlp_ln.bias"))?)?,
                mlp0_w: idx(&format!("{p}.mlp.0.weight"))?,
                mlp0_b: deq1d(idx(&format!("{p}.mlp.0.bias"))?)?,
                mlp1_w: idx(&format!("{p}.mlp.2.weight"))?,
                mlp1_b: deq1d(idx(&format!("{p}.mlp.2.bias"))?)?,
            });
        }
        Ok(WhisperDecoder {
            m, n_vocab, n_audio_ctx, d, enc_heads, hd_enc, n_enc_layer,
            n_text_ctx, dec_heads, hd_dec, n_dec_layer, n_mel,
            multilingual, num_languages,
            vocab_entries: meta.vocab.len(),
            tok_eot, tok_sot, tok_transcribe, tok_not,
            tok_embd, enc_pos, dec_pos,
            conv1_w, conv1_b, conv2_w, conv2_b,
            enc_layers, dec_layers,
            enc_ln_w: deq1d(idx("encoder.ln_post.weight")?)?,
            enc_ln_b: deq1d(idx("encoder.ln_post.bias")?)?,
            dec_ln_w: deq1d(idx("decoder.ln.weight")?)?,
            dec_ln_b: deq1d(idx("decoder.ln.bias")?)?,
            ws: quant::Workspace::new(),
            enc_out: None,
            cross_k: Vec::new(), cross_v: Vec::new(),
            kv_k: Vec::new(), kv_v: Vec::new(), kv_len: 0,
        })
    }

    fn matmat_tok(&mut self, ti: usize, x: &[f32], t_count: usize, dst: &mut [f32]) -> Res<()> {
        let t = &self.m.tensors()[ti];
        let cols = t.dims[0] as usize;
        let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
        quant::matmat(t.ty, self.m.tensor_bytes(t), rows, cols, x, t_count, dst, &mut self.ws)
            .map_err(|e| format!("whisper {} matmat: {e}", t.name))
    }

    fn matvec_tok(&mut self, ti: usize, x: &[f32], dst: &mut [f32]) -> Res<()> {
        let t = &self.m.tensors()[ti];
        let cols = t.dims[0] as usize;
        let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
        quant::matvec(t.ty, self.m.tensor_bytes(t), rows, cols, x, dst, &mut self.ws)
            .map_err(|e| format!("whisper {} matvec: {e}", t.name))
    }

    fn add_bias_rows(&self, b: &[f32], x: &mut [f32], t_count: usize, width: usize) -> Res<()> {
        if b.len() != width {
            return Err(format!("whisper bias len {} != {width}", b.len()));
        }
        for tok in 0..t_count {
            for j in 0..width { x[tok * width + j] += b[j]; }
        }
        Ok(())
    }

    /// Conv1d(k=3, pad=1) via im2col + the quant matmat in row layout
    /// [out_ch][in_ch][k] (the file's flat ne0-fastest order). Stride
    /// `stride`, input [t_in][in_ch], output [t_out][out_ch].
    fn conv1d(&mut self, ti: usize, bias: &[f32], x: &[f32], t_in: usize,
              in_ch: usize, out_ch: usize, stride: usize) -> Res<Vec<f32>> {
        let t_out = t_in.div_ceil(stride);
        let cols = in_ch * 3;
        let mut col = vec![0.0f32; t_out * cols];
        for t in 0..t_out {
            for k in 0..3 {
                let src = t * stride + k;
                if src >= 1 && src - 1 < t_in {
                    let srow = &x[(src - 1) * in_ch..src * in_ch];
                    for ic in 0..in_ch {
                        col[t * cols + ic * 3 + k] = srow[ic];
                    }
                }
            }
        }
        let tinfo = &self.m.tensors()[ti];
        let mut y = vec![0.0f32; t_out * out_ch];
        quant::matmat(tinfo.ty, self.m.tensor_bytes(tinfo), out_ch, cols, &col, t_out,
                      &mut y, &mut self.ws)
            .map_err(|e| format!("whisper conv {}: {e}", tinfo.name))?;
        if bias.len() != out_ch {
            return Err(format!("whisper conv bias len {} != {out_ch}", bias.len()));
        }
        for row in y.chunks_exact_mut(out_ch) {
            for j in 0..out_ch { row[j] += bias[j]; }
            for v in row.iter_mut() { *v = gelu(*v); }
        }
        Ok(y)
    }

    /// Encoder forward: mel [3000][n_mel] -> [n_audio_ctx][d].
    pub fn encode(&mut self, mel: &[f32]) -> Res<Vec<f32>> {
        let (d, t_mel) = (self.d, crate::arch::mel::N_FRAMES);
        if mel.len() != t_mel * self.n_mel {
            return Err(format!("whisper encode: mel len {} != {t_mel}x{}", mel.len(), self.n_mel));
        }
        let mut x = self.conv1d(self.conv1_w, &self.conv1_b.clone(), mel, t_mel, self.n_mel, d, 1)?;
        x = self.conv1d(self.conv2_w, &self.conv2_b.clone(), &x, t_mel, d, d, 2)?;
        let t = self.n_audio_ctx;
        if x.len() != t * d {
            return Err(format!("whisper encode: conv output len {} != {t}*{d}", x.len()));
        }
        for i in 0..x.len() { x[i] += self.enc_pos[i]; }
        let eps = 1e-5f32;
        let (heads, hd) = (self.enc_heads, self.hd_enc);
        let scale = 1.0 / (hd as f32).sqrt();
        for li in 0..self.n_enc_layer {
            let layer = self.enc_layers[li].clone();
            let mut ln = vec![0.0f32; t * d];
            for tok in 0..t {
                layernorm_into(&x[tok * d..(tok + 1) * d], &layer.attn_ln_w, &layer.attn_ln_b,
                               eps, &mut ln[tok * d..(tok + 1) * d]);
            }
            let mut q = vec![0.0f32; t * d];
            let mut k = vec![0.0f32; t * d];
            let mut v = vec![0.0f32; t * d];
            self.matmat_tok(layer.q_w, &ln, t, &mut q)?;
            self.add_bias_rows(&layer.q_b, &mut q, t, d)?;
            self.matmat_tok(layer.k_w, &ln, t, &mut k)?;
            self.matmat_tok(layer.v_w, &ln, t, &mut v)?;
            self.add_bias_rows(&layer.v_b, &mut v, t, d)?;
            // Attention scores/PV through the quant GEMM (f32 weights):
            // per head, scores = Q_h @ K_h^T, out_h = P @ V_h.
            let mut attn = vec![0.0f32; t * d];
            let mut qh = vec![0.0f32; t * hd];
            let mut kh = vec![0.0f32; t * hd];
            let mut vh = vec![0.0f32; t * hd];
            let mut scores = vec![0.0f32; t * t];
            let mut oh = vec![0.0f32; t * hd];
            for h in 0..heads {
                let base = h * hd;
                for tok in 0..t {
                    qh[tok * hd..(tok + 1) * hd].copy_from_slice(&q[tok * d + base..tok * d + base + hd]);
                    kh[tok * hd..(tok + 1) * hd].copy_from_slice(&k[tok * d + base..tok * d + base + hd]);
                    vh[tok * hd..(tok + 1) * hd].copy_from_slice(&v[tok * d + base..tok * d + base + hd]);
                }
                quant::matmat(0, f32_bytes(&kh), t, hd, &qh, t, &mut scores, &mut self.ws)
                    .map_err(|e| format!("whisper enc attn scores: {e}"))?;
                for row in scores.chunks_exact_mut(t) {
                    let mut mx = f32::NEG_INFINITY;
                    for s in row.iter_mut() {
                        *s *= scale;
                        if *s > mx { mx = *s; }
                    }
                    let mut sum = 0.0f32;
                    for s in row.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    for s in row.iter_mut() { *s *= inv; }
                }
                // out[t][j] = sum_s P[t][s] * V[s][j]: matmat form
                // Y[t][r] = sum_c W[r][c] X[t][c] with W = V^T [j][s],
                // X = P [t][s].
                let mut vt = vec![0.0f32; hd * t];
                for s in 0..t {
                    for j in 0..hd {
                        vt[j * t + s] = vh[s * hd + j];
                    }
                }
                quant::matmat(0, f32_bytes(&vt), hd, t, &scores, t, &mut oh, &mut self.ws)
                    .map_err(|e| format!("whisper enc attn pv: {e}"))?;
                for tok in 0..t {
                    attn[tok * d + base..tok * d + base + hd]
                        .copy_from_slice(&oh[tok * hd..(tok + 1) * hd]);
                }
            }
            let mut proj = vec![0.0f32; t * d];
            self.matmat_tok(layer.o_w, &attn, t, &mut proj)?;
            self.add_bias_rows(&layer.o_b, &mut proj, t, d)?;
            for i in 0..x.len() { x[i] += proj[i]; }
            // FFN (pre-LN on the residual stream).
            let inp_ff = x.clone();
            let mut ln2 = vec![0.0f32; t * d];
            for tok in 0..t {
                layernorm_into(&inp_ff[tok * d..(tok + 1) * d], &layer.mlp_ln_w,
                               &layer.mlp_ln_b, eps, &mut ln2[tok * d..(tok + 1) * d]);
            }
            let ff = layer.mlp0_b.len();
            let mut up = vec![0.0f32; t * ff];
            self.matmat_tok(layer.mlp0_w, &ln2, t, &mut up)?;
            self.add_bias_rows(&layer.mlp0_b, &mut up, t, ff)?;
            for v in up.iter_mut() { *v = gelu(*v); }
            let mut dn = vec![0.0f32; t * d];
            self.matmat_tok(layer.mlp1_w, &up, t, &mut dn)?;
            self.add_bias_rows(&layer.mlp1_b, &mut dn, t, d)?;
            for i in 0..x.len() { x[i] = dn[i] + inp_ff[i]; }
        }
        let mut y = vec![0.0f32; t * d];
        for tok in 0..t {
            layernorm_into(&x[tok * d..(tok + 1) * d], &self.enc_ln_w, &self.enc_ln_b,
                           eps, &mut y[tok * d..(tok + 1) * d]);
        }
        Ok(y)
    }

    /// Precompute + cache per-layer cross-attention K/V from encoder
    /// output rows [n_audio_ctx][d] (whisper.cpp graph_cross).
    fn build_cross_kv(&mut self, enc: &[f32]) -> Res<()> {
        let (t, d) = (self.n_audio_ctx, self.d);
        if enc.len() != t * d {
            return Err(format!("whisper cross kv: enc len {} != {t}*{d}", enc.len()));
        }
        self.cross_k.clear();
        self.cross_v.clear();
        for li in 0..self.n_dec_layer {
            let layer = self.dec_layers[li].clone();
            let mut kc = vec![0.0f32; t * d];
            self.matmat_tok(layer.ck_w, enc, t, &mut kc)?;
            let mut vc = vec![0.0f32; t * d];
            self.matmat_tok(layer.cv_w, enc, t, &mut vc)?;
            self.add_bias_rows(&layer.cv_b, &mut vc, t, d)?;
            self.cross_k.push(kc);
            self.cross_v.push(vc);
        }
        self.enc_out = Some(enc.to_vec());
        Ok(())
    }

    fn reset_decoder_kv(&mut self) {
        let (nl, cap, d) = (self.n_dec_layer, self.n_text_ctx, self.d);
        self.kv_k = vec![vec![0.0f32; cap * d]; nl];
        self.kv_v = vec![vec![0.0f32; cap * d]; nl];
        self.kv_len = 0;
    }

    /// One decoder step: consume token `id` at `pos`, return logits
    /// for the next token. Requires cross KV built (`build_cross_kv`).
    fn decode_step(&mut self, id: u32, pos: usize) -> Res<Vec<f32>> {
        let (d, eps) = (self.d, 1e-5f32);
        if pos >= self.n_text_ctx {
            return Err(format!("whisper decode: pos {pos} >= text ctx {}", self.n_text_ctx));
        }
        if self.cross_k.is_empty() {
            return Err("whisper decode: encoder output not set (set_encoder_output first)".into());
        }
        if id as usize >= self.n_vocab {
            return Err(format!("whisper decode: token id {id} >= vocab {}", self.n_vocab));
        }
        // x = tok_embd[id] + dec_pos[pos]
        let tok_ti = self.tok_embd;
        let tinfo = &self.m.tensors()[tok_ti];
        let row_bytes = d / crate::gguf::type_block(tinfo.ty).map(|b| b.0).unwrap_or(1) as usize
            * crate::gguf::type_block(tinfo.ty).map(|b| b.1).unwrap_or(4) as usize;
        let mut x = vec![0.0f32; d];
        quant::dequant_row(tinfo.ty,
            &self.m.tensor_bytes(tinfo)[id as usize * row_bytes..(id as usize + 1) * row_bytes],
            &mut x).map_err(|e| format!("whisper tok_embd row: {e}"))?;
        for j in 0..d { x[j] += self.dec_pos[pos * d + j]; }

        let (heads, hd) = (self.dec_heads, self.hd_dec);
        let scale = 1.0 / (hd as f32).sqrt();
        let n_kv = pos + 1;
        for li in 0..self.n_dec_layer {
            let layer = self.dec_layers[li].clone();
            let inp_l = x.clone();
            // self-attention (pre-LN, causal via kv_len)
            let mut ln = vec![0.0f32; d];
            layernorm_into(&inp_l, &layer.attn_ln_w, &layer.attn_ln_b, eps, &mut ln);
            let mut q = vec![0.0f32; d];
            let mut k = vec![0.0f32; d];
            let mut v = vec![0.0f32; d];
            self.matvec_tok(layer.q_w, &ln, &mut q)?;
            for j in 0..d { q[j] += layer.q_b[j]; }
            self.matvec_tok(layer.k_w, &ln, &mut k)?;
            self.matvec_tok(layer.v_w, &ln, &mut v)?;
            for j in 0..d { v[j] += layer.v_b[j]; }
            self.kv_k[li][pos * d..(pos + 1) * d].copy_from_slice(&k);
            self.kv_v[li][pos * d..(pos + 1) * d].copy_from_slice(&v);
            let mut attn = vec![0.0f32; d];
            for h in 0..heads {
                let base = h * hd;
                let mut scores = vec![0.0f32; n_kv];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..n_kv {
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += q[base + j] * self.kv_k[li][s * d + base + j];
                    }
                    scores[s] = dot * scale;
                    if scores[s] > mx { mx = scores[s]; }
                }
                let mut sum = 0.0f32;
                for s in 0..n_kv {
                    scores[s] = (scores[s] - mx).exp();
                    sum += scores[s];
                }
                let inv = 1.0 / sum;
                for s in 0..n_kv {
                    let p = scores[s] * inv;
                    for j in 0..hd {
                        attn[base + j] += p * self.kv_v[li][s * d + base + j];
                    }
                }
            }
            let mut proj = vec![0.0f32; d];
            self.matvec_tok(layer.o_w, &attn, &mut proj)?;
            for j in 0..d { proj[j] += layer.o_b[j]; }
            let inp_ca: Vec<f32> = proj.iter().zip(&inp_l).map(|(a, b)| a + b).collect();
            // cross-attention (pre-LN on inpCA, cached K/V)
            let mut ln2 = vec![0.0f32; d];
            layernorm_into(&inp_ca, &layer.cross_ln_w, &layer.cross_ln_b, eps, &mut ln2);
            let mut cq = vec![0.0f32; d];
            self.matvec_tok(layer.cq_w, &ln2, &mut cq)?;
            for j in 0..d { cq[j] += layer.cq_b[j]; }
            let t_enc = self.n_audio_ctx;
            let mut cattn = vec![0.0f32; d];
            for h in 0..heads {
                let base = h * hd;
                let mut scores = vec![0.0f32; t_enc];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..t_enc {
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += cq[base + j] * self.cross_k[li][s * d + base + j];
                    }
                    scores[s] = dot * scale;
                    if scores[s] > mx { mx = scores[s]; }
                }
                let mut sum = 0.0f32;
                for s in 0..t_enc {
                    scores[s] = (scores[s] - mx).exp();
                    sum += scores[s];
                }
                let inv = 1.0 / sum;
                for s in 0..t_enc {
                    let p = scores[s] * inv;
                    for j in 0..hd {
                        cattn[base + j] += p * self.cross_v[li][s * d + base + j];
                    }
                }
            }
            let mut cproj = vec![0.0f32; d];
            self.matvec_tok(layer.co_w, &cattn, &mut cproj)?;
            for j in 0..d { cproj[j] += layer.co_b[j]; }
            let inp_ff: Vec<f32> = cproj.iter().zip(&inp_ca).map(|(a, b)| a + b).collect();
            // FFN (pre-LN)
            let mut ln3 = vec![0.0f32; d];
            layernorm_into(&inp_ff, &layer.mlp_ln_w, &layer.mlp_ln_b, eps, &mut ln3);
            let ff = layer.mlp0_b.len();
            let mut up = vec![0.0f32; ff];
            self.matvec_tok(layer.mlp0_w, &ln3, &mut up)?;
            for j in 0..ff { up[j] += layer.mlp0_b[j]; }
            for v in up.iter_mut() { *v = gelu(*v); }
            let mut dn = vec![0.0f32; d];
            self.matvec_tok(layer.mlp1_w, &up, &mut dn)?;
            for j in 0..d { dn[j] += layer.mlp1_b[j]; }
            x = dn.iter().zip(&inp_ff).map(|(a, b)| a + b).collect();
        }
        self.kv_len = n_kv;
        let mut ln = vec![0.0f32; d];
        layernorm_into(&x, &self.dec_ln_w, &self.dec_ln_b, eps, &mut ln);
        let mut logits = vec![0.0f32; self.n_vocab];
        self.matvec_tok(self.tok_embd, &ln, &mut logits)?;
        Ok(logits)
    }

    fn lang_token(&self, lang_id: usize) -> u32 {
        self.tok_sot + 1 + lang_id as u32
    }

    fn lang_id_of(&self, code: &str) -> Res<usize> {
        LANG_CODES.iter().position(|c| *c == code)
            .ok_or_else(|| format!("whisper: unknown language code {code:?}"))
    }

    /// Greedy-decode one window given a full prompt (prompt tokens are
    /// fed first; generation continues to EOT or the text-ctx cap).
    fn decode_window(&mut self, prompt: &[u32]) -> Res<Vec<u8>> {
        self.reset_decoder_kv();
        let mut logits = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            logits = self.decode_step(tok, i)?;
        }
        let meta = self.m.legacy_whisper().expect("legacy meta");
        let mut out: Vec<u8> = Vec::new();
        let mut pos = prompt.len();
        loop {
            // argmax with special-token suppression (all ids beyond
            // the file vocab except EOT, which stops the window).
            let mut best: Option<usize> = None;
            for (id, &v) in logits.iter().enumerate() {
                let idu = id as u32;
                if idu == self.tok_eot { continue; }
                if id >= self.vocab_entries { continue; }
                if best.is_none() || v > logits[best.unwrap()] { best = Some(id); }
            }
            let eot_logit = logits.get(self.tok_eot as usize).copied().unwrap_or(f32::NEG_INFINITY);
            let best_id = best.unwrap_or(self.tok_eot as usize);
            if eot_logit >= logits[best_id] { break; }
            if pos >= self.n_text_ctx { break; }
            out.extend_from_slice(&meta.vocab[best_id]);
            logits = self.decode_step(best_id as u32, pos)?;
            pos += 1;
        }
        Ok(out)
    }

    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> Res<Transcription> {
        let filters = self.m.legacy_whisper()
            .ok_or("whisper: no legacy header")?.mel_filters.clone();
        let duration = samples.len() as f32 / crate::arch::mel::SAMPLE_RATE as f32;
        // Distilled first-release models require no_timestamps
        // (whisper.cpp prompt_init guard); we always seed it in v1.
        let lang_code: String = match language {
            Some(c) => c.to_string(),
            None => {
                if self.multilingual {
                    // Language detection: decode [SOT] and take the
                    // argmax over language tokens (whisper.cpp-style).
                    let mel0 = crate::arch::mel::log_mel_window(
                        &samples[..samples.len().min(crate::arch::mel::WINDOW_SAMPLES)],
                        &filters, self.n_mel)?;
                    let enc = self.encode(&mel0)?;
                    self.build_cross_kv(&enc)?;
                    self.reset_decoder_kv();
                    let logits = self.decode_step(self.tok_sot, 0)?;
                    let mut best = (0usize, f32::NEG_INFINITY);
                    for lid in 0..self.num_languages.min(LANG_CODES.len()) {
                        let v = logits[self.lang_token(lid) as usize];
                        if v > best.1 { best = (lid, v); }
                    }
                    LANG_CODES[best.0].to_string()
                } else {
                    "en".to_string()
                }
            }
        };
        let mut prompt: Vec<u32> = vec![self.tok_sot];
        if self.multilingual {
            prompt.push(self.lang_token(self.lang_id_of(&lang_code)?));
            prompt.push(self.tok_transcribe);
        }
        prompt.push(self.tok_not);
        let win = crate::arch::mel::WINDOW_SAMPLES;
        let mut texts: Vec<String> = Vec::new();
        let mut segments: Vec<Segment> = Vec::new();
        let mut start = 0usize;
        while start < samples.len().max(1) {
            let end = (start + win).min(samples.len());
            let chunk = if samples.is_empty() { &[][..] } else { &samples[start..end] };
            let mel = crate::arch::mel::log_mel_window(chunk, &filters, self.n_mel)?;
            let enc = self.encode(&mel)?;
            self.build_cross_kv(&enc)?;
            let bytes = self.decode_window(&prompt)?;
            let text = String::from_utf8_lossy(&bytes).trim().to_string();
            let t0 = start as f32 / crate::arch::mel::SAMPLE_RATE as f32;
            let t1 = if samples.is_empty() { 0.0 } else { end as f32 / crate::arch::mel::SAMPLE_RATE as f32 };
            if !text.is_empty() {
                segments.push(Segment { start: t0, end: t1, text: text.clone() });
                texts.push(text);
            }
            if end >= samples.len() { break; }
            start = end;
        }
        Ok(Transcription {
            text: texts.join(" "),
            language: lang_code,
            duration,
            segments,
        })
    }
}

#[cfg(test)]
impl WhisperDecoder<'_> {
    /// Test-only seam for CPU-vs-CUDA stage comparison (cuda_whisper tests).
    pub(crate) fn test_set_cross(&mut self, enc: &[f32]) -> Res<()> {
        self.build_cross_kv(enc)
    }
    pub(crate) fn test_step_logits(&mut self, id: u32, pos: usize) -> Res<Vec<f32>> {
        if self.kv_k.is_empty() { self.reset_decoder_kv(); }
        self.decode_step(id, pos)
    }
}

impl crate::arch::Decoder for WhisperDecoder<'_> {
    fn vocab(&self) -> usize { self.n_vocab }

    fn set_encoder_output(&mut self, rows: &[(usize, &[f32])]) -> Result<(), String> {
        if rows.len() != 1 || rows[0].0 != 0 {
            return Err(format!(
                "whisper set_encoder_output: want exactly one row block (0, enc), got {} blocks",
                rows.len()));
        }
        self.build_cross_kv(rows[0].1)
    }

    fn transcribe_audio(&mut self, samples: &[f32], language: Option<&str>)
        -> Result<Transcription, String> {
        self.transcribe(samples, language)
    }

    fn forward_prompt(&mut self, _ids: &[u32], _start_pos: usize) -> Result<Vec<f32>, String> {
        Err("whisper: seq2seq model, no text generation — use POST /v1/audio/transcriptions or `squeeze transcribe`".into())
    }
    fn forward_prompt_all(&mut self, _ids: &[u32], _start_pos: usize) -> Result<Vec<f32>, String> {
        Err("whisper: seq2seq model, no text generation — use POST /v1/audio/transcriptions or `squeeze transcribe`".into())
    }
    fn forward_token(&mut self, _id: u32, _pos: usize) -> Result<Vec<f32>, String> {
        Err("whisper: seq2seq model, no text generation — use POST /v1/audio/transcriptions or `squeeze transcribe`".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_erf_values() {
        // Reference values (exact erf): gelu(x) = x*Phi(x).
        let cases = [
            (0.0f32, 0.0f32),
            (1.0, 0.841344746),
            (-1.0, -0.158655254),
            (2.0, 1.954499736),
            (-2.0, -0.045500264),
            (0.5, 0.34573123),
        ];
        for (x, want) in cases {
            let got = gelu_erf(x);
            assert!((got - want).abs() < 2e-6, "gelu_erf({x}) = {got}, want {want}");
        }
        // tanh approximation stays within ~2e-3 of erf form and agrees at 0.
        assert!(gelu_tanh(0.0).abs() < 1e-7);
        for (x, want) in cases {
            let got = gelu_tanh(x);
            assert!((got - want).abs() < 3e-3, "gelu_tanh({x}) = {got}, want {want}");
        }
    }

    #[test]
    #[ignore = "oracle: needs ../test-fixtures/ggml-tiny-whisper-q5_1.bin + jfk.wav fixtures"]
    fn tiny_transcribes_jfk() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let m = Model::open_legacy_whisper(&dir.join("ggml-tiny-whisper-q5_1.bin"))
            .expect("tiny whisper fixture");
        let mut dec = WhisperDecoder::new(&m).expect("whisper new");
        let samples = crate::arch::mel::read_wav_file(&dir.join("jfk.wav")).expect("jfk");
        let r = dec.transcribe(&samples, Some("en")).expect("transcribe");
        eprintln!("transcript: {}", r.text);
        let norm: String = r.text.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == ' ').collect();
        assert!(norm.contains("ask not what your country can do for you"),
            "unexpected transcript: {}", r.text);
    }
}
