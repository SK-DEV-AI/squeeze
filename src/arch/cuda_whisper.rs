//! Whisper standalone seq2seq ASR on CUDA (SM86) — encoder + decoder.
//!
//! Equations mirror the CPU implementation in `arch/whisper.rs`
//! one-for-one (same graph: conv stem im2col+GEMM, pre-LN ViT encoder,
//! cached per-layer cross-attention K/V, causal self-attention KV,
//! tied lm_head, greedy loop with special-token suppression). The mel
//! frontend stays host-side (Rust, `arch/mel.rs`); only the networks
//! run on device. Kernel set lives in `kernels/whisper.cu` (LN is true
//! LayerNorm here, unlike the LLM trunks' RMSNorm).
//!
//! GEMM numerics: `common.bf16act` defaults OFF for whisper (classic
//! f32-activation MMA path in `gemm_batched`), chosen for CPU parity;
//! `SQUEEZE_WHISPER_BF16ACT=1` enables the bf16-activation producer
//! path, `SQUEEZE_NO_MMA=1` forces the scalar tiled f32 GEMM. Decoder
//! projections use the existing `gemv` dispatch (dp4a int8 where the
//! type supports it, scalar dequant GEMV otherwise — q5_1 files).
//!
//! No CUDA graphs v1: encoder shapes are fixed (3000 mel frames ->
//! 1500 tokens) and graph capture would be legal, but eager launch
//! overhead (~200 launches/clip) is ~1 ms against tens of ms of GPU
//! work; the decoder's variable position makes per-step graphs a
//! bucketing problem (see lane report). Eager first, measure, then
//! decide.

use crate::arch::cuda_common::CudaCommon;
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaSlice, PushKernelArg};

type R<T> = Result<T, String>;
type Res<T> = Result<T, String>;

struct LnDev {
    w: CudaSlice<f32>,
    b: CudaSlice<f32>,
}

struct EncLayerDev {
    attn_ln: LnDev,
    q_w: usize, q_b: usize, k_w: usize, v_w: usize, v_b: usize,
    o_w: usize, o_b: usize,
    mlp_ln: LnDev,
    mlp0_w: usize, mlp0_b: usize, mlp1_w: usize, mlp1_b: usize,
}

struct DecLayerDev {
    attn_ln: LnDev,
    q_w: usize, q_b: usize, k_w: usize, v_w: usize, v_b: usize,
    o_w: usize, o_b: usize,
    cross_ln: LnDev,
    cq_w: usize, cq_b: usize, ck_w: usize, cv_w: usize, cv_b: usize,
    co_w: usize, co_b: usize,
    mlp_ln: LnDev,
    mlp0_w: usize, mlp0_b: usize, mlp1_w: usize, mlp1_b: usize,
}

pub struct CudaWhisper<'m> {
    m: &'m Model,
    common: CudaCommon,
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
    ff: usize,
    multilingual: bool,
    num_languages: usize,
    vocab_entries: usize,
    tok_eot: u32,
    tok_sot: u32,
    tok_transcribe: u32,
    tok_not: u32,
    tanh_gelu: bool,
    // tensor indices
    tok_embd: usize,
    conv1_w: usize, conv1_b: usize, conv1_cols: usize, // padded to %32 for GEMM contract
    conv2_w: usize, conv2_b: usize,
    enc_layers: Vec<EncLayerDev>,
    dec_layers: Vec<DecLayerDev>,
    enc_ln: LnDev,
    dec_ln: LnDev,
    enc_pos_dev: CudaSlice<f32>,
    dec_pos_dev: CudaSlice<f32>,
    // device buffers
    mel_dev: CudaSlice<f32>,       // [3000][n_mel]
    col1: CudaSlice<f32>,          // [3000][3*n_mel]
    conv1_out: CudaSlice<f32>,     // [3000][d]
    col2: CudaSlice<f32>,          // [1500][3d]
    x_enc: CudaSlice<f32>,         // [1500][d] encoder stream
    ln_buf: CudaSlice<f32>,        // [1500][d] (also final encoder output)
    q_buf: CudaSlice<f32>,
    k_buf: CudaSlice<f32>,
    v_buf: CudaSlice<f32>,
    attn_buf: CudaSlice<f32>,
    proj_buf: CudaSlice<f32>,
    ff_buf: CudaSlice<f32>,        // [1500][ff]
    cross_k: Vec<CudaSlice<f32>>,  // per dec layer [1500][d]
    cross_v: Vec<CudaSlice<f32>>,
    kv_k: Vec<CudaSlice<f32>>,     // per dec layer [n_text_ctx][d]
    kv_v: Vec<CudaSlice<f32>>,
    x1: CudaSlice<f32>,
    ln1: CudaSlice<f32>,
    q1: CudaSlice<f32>,
    k1: CudaSlice<f32>,
    v1: CudaSlice<f32>,
    attn1: CudaSlice<f32>,
    proj1: CudaSlice<f32>,
    cq1: CudaSlice<f32>,
    up1: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_out: CudaSlice<f32>,    // 4 floats
}

const WHISPER_FNS: &[&str] = &[
    "gemv_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel", "gemv_q4k_int8_kernel",
    "quantize_q8_kernel", "quantize_q8_batched_kernel",
    "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128",
    "gemm_mma_128x128", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128",
    "add_bias_kernel", "add_bias_batched_kernel", "add_inplace_kernel",
    "whisper_ln_batched_kernel", "whisper_bias_gelu_kernel", "whisper_im2col_kernel",
    "whisper_attn_batched8_kernel", "whisper_attn_batched10_kernel", "whisper_attn_batched16_kernel",
    "whisper_attn_one8_kernel", "whisper_attn_one10_kernel", "whisper_attn_one16_kernel",
    "whisper_argmax_kernel", "whisper_embed_kernel", "whisper_kv_store_kernel",
];

impl<'m> CudaWhisper<'m> {
    pub fn new(m: &'m Model, cfg: crate::config::ArchConfig) -> Res<Self> {
        if cfg.arch != "whisper" {
            return Err(format!("cuda whisper module: unsupported arch {}", cfg.arch));
        }
        let meta = m.legacy_whisper()
            .ok_or("cuda whisper: not a legacy GGML whisper file (no legacy header parsed)")?;
        let hp = meta.hparams;
        let (n_vocab, n_audio_ctx, d, enc_heads, n_enc_layer,
             n_text_ctx, d_text, dec_heads, n_dec_layer, n_mel) =
            (hp[0] as usize, hp[1] as usize, hp[2] as usize, hp[3] as usize,
             hp[4] as usize, hp[5] as usize, hp[6] as usize, hp[7] as usize,
             hp[8] as usize, hp[9] as usize);
        if d_text != d || enc_heads == 0 || dec_heads == 0 || d % enc_heads != 0 || d % dec_heads != 0 {
            return Err("cuda whisper: geometry mismatch in legacy hparams".into());
        }
        let hd_enc = d / enc_heads;
        let hd_dec = d / dec_heads;
        // Kernel geometry guard (gotcha 19): attention kernels are
        // templated for lane-group chunks of 8/10/16 (hd 64/80/128).
        for (hd, what) in [(hd_enc, "encoder"), (hd_dec, "decoder")] {
            if !matches!(hd, 64 | 80 | 128) {
                return Err(format!(
                    "cuda whisper: {what} head_dim {hd} unsupported by templated attention kernels (64/80/128); use CPU backend"));
            }
        }
        let multilingual = n_vocab >= 51865;
        let num_languages = if multilingual { n_vocab - 51765 - 1 } else { 0 };
        let (mut tok_eot, mut tok_sot, mut tok_transcribe, mut tok_not) =
            (50256u32, 50257u32, 50358u32, 50362u32);
        if multilingual {
            tok_eot += 1;
            tok_sot += 1;
            let dt = (num_languages as i64 - 98) as u32;
            tok_transcribe += dt;
            tok_not += dt;
        }
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = crate::arch::cuda_common::new_stream(&ctx)?;
        let module = crate::arch::cuda_common::load_kernel_module(&ctx)?;
        let fns = crate::arch::cuda_common::load_fns(&module, WHISPER_FNS)?;
        let nl = cfg.block_count as usize;
        let tensors_dev = crate::arch::cuda_common::upload_tensors(&stream, m, &(0..nl), nl)?;
        let mut common = CudaCommon::new(stream.clone(), module, fns, tensors_dev,
            m.tensors().iter().map(|t| t.ty).collect(),
            1e-5, crate::arch::cuda_common::bf16x_tile_from_env())?;
        // Parity-first numerics: classic f32-activation MMA unless the
        // operator opts into the bf16 producer path explicitly.
        common.bf16act = std::env::var_os("SQUEEZE_WHISPER_BF16ACT").is_some_and(|v| v != "0");
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("cuda whisper: missing tensor {name}"))
        };
        let deq1d = |ti: usize| -> Res<Vec<f32>> {
            let t = &m.tensors()[ti];
            let n = t.dims[..t.n_dims as usize].iter().product::<u64>() as usize;
            let mut v = vec![0.0f32; n];
            crate::quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v)
                .map_err(|e| format!("cuda whisper {}: {e}", t.name))?;
            Ok(v)
        };
        let ln_dev = |wp: &str, bp: &str| -> Res<LnDev> {
            Ok(LnDev {
                w: stream.clone_htod(&deq1d(idx(wp)?)?[..]).map_err(|e| e.to_string())?,
                b: stream.clone_htod(&deq1d(idx(bp)?)?[..]).map_err(|e| e.to_string())?,
            })
        };
        let tok_embd = idx("decoder.token_embedding.weight")?;
        let conv1_w = idx("encoder.conv1.weight")?;
        // Conv1 GEMM cols = 3*n_mel (240 for 80-mel models) violates
        // gemm_batched's cols%32 contract: pad the uploaded f16 rows
        // to a multiple of 32 with zeros (im2col pitch matches; the
        // GEMM sums the same products + 0*0 pads).
        let conv1_cols = {
            let raw = 3 * n_mel;
            let padded = raw.div_ceil(32) * 32;
            if padded != raw {
                let t = &m.tensors()[conv1_w];
                if t.ty != 1 {
                    return Err(format!("cuda whisper: conv1 weight ty {} != f16; padding path needs f16 rows", t.ty));
                }
                let src = m.tensor_bytes(t);
                let row_b = raw * 2;
                let mut buf = vec![0u8; d * padded * 2];
                for r in 0..d {
                    buf[r * padded * 2..r * padded * 2 + row_b]
                        .copy_from_slice(&src[r * row_b..(r + 1) * row_b]);
                }
                let dev = stream.clone_htod(&buf[..]).map_err(|e| e.to_string())?;
                common.tensors_dev[conv1_w] = dev;
            }
            padded
        };
        let conv1_b = idx("encoder.conv1.bias")?;
        let conv2_w = idx("encoder.conv2.weight")?;
        let conv2_b = idx("encoder.conv2.bias")?;
        let mut enc_layers = Vec::with_capacity(n_enc_layer);
        for i in 0..n_enc_layer {
            let p = format!("encoder.blocks.{i}");
            enc_layers.push(EncLayerDev {
                attn_ln: ln_dev(&format!("{p}.attn_ln.weight"), &format!("{p}.attn_ln.bias"))?,
                q_w: idx(&format!("{p}.attn.query.weight"))?,
                q_b: idx(&format!("{p}.attn.query.bias"))?,
                k_w: idx(&format!("{p}.attn.key.weight"))?,
                v_w: idx(&format!("{p}.attn.value.weight"))?,
                v_b: idx(&format!("{p}.attn.value.bias"))?,
                o_w: idx(&format!("{p}.attn.out.weight"))?,
                o_b: idx(&format!("{p}.attn.out.bias"))?,
                mlp_ln: ln_dev(&format!("{p}.mlp_ln.weight"), &format!("{p}.mlp_ln.bias"))?,
                mlp0_w: idx(&format!("{p}.mlp.0.weight"))?,
                mlp0_b: idx(&format!("{p}.mlp.0.bias"))?,
                mlp1_w: idx(&format!("{p}.mlp.2.weight"))?,
                mlp1_b: idx(&format!("{p}.mlp.2.bias"))?,
            });
        }
        let mut dec_layers = Vec::with_capacity(n_dec_layer);
        for i in 0..n_dec_layer {
            let p = format!("decoder.blocks.{i}");
            dec_layers.push(DecLayerDev {
                attn_ln: ln_dev(&format!("{p}.attn_ln.weight"), &format!("{p}.attn_ln.bias"))?,
                q_w: idx(&format!("{p}.attn.query.weight"))?,
                q_b: idx(&format!("{p}.attn.query.bias"))?,
                k_w: idx(&format!("{p}.attn.key.weight"))?,
                v_w: idx(&format!("{p}.attn.value.weight"))?,
                v_b: idx(&format!("{p}.attn.value.bias"))?,
                o_w: idx(&format!("{p}.attn.out.weight"))?,
                o_b: idx(&format!("{p}.attn.out.bias"))?,
                cross_ln: ln_dev(&format!("{p}.cross_attn_ln.weight"), &format!("{p}.cross_attn_ln.bias"))?,
                cq_w: idx(&format!("{p}.cross_attn.query.weight"))?,
                cq_b: idx(&format!("{p}.cross_attn.query.bias"))?,
                ck_w: idx(&format!("{p}.cross_attn.key.weight"))?,
                cv_w: idx(&format!("{p}.cross_attn.value.weight"))?,
                cv_b: idx(&format!("{p}.cross_attn.value.bias"))?,
                co_w: idx(&format!("{p}.cross_attn.out.weight"))?,
                co_b: idx(&format!("{p}.cross_attn.out.bias"))?,
                mlp_ln: ln_dev(&format!("{p}.mlp_ln.weight"), &format!("{p}.mlp_ln.bias"))?,
                mlp0_w: idx(&format!("{p}.mlp.0.weight"))?,
                mlp0_b: idx(&format!("{p}.mlp.0.bias"))?,
                mlp1_w: idx(&format!("{p}.mlp.2.weight"))?,
                mlp1_b: idx(&format!("{p}.mlp.2.bias"))?,
            });
        }
        let ff = {
            let t = &m.tensors()[dec_layers[0].mlp0_w];
            if t.n_dims > 1 { t.dims[1] as usize } else { 0 }
        };
        let enc_ln = ln_dev("encoder.ln_post.weight", "encoder.ln_post.bias")?;
        let dec_ln = ln_dev("decoder.ln.weight", "decoder.ln.bias")?;
        let enc_pos_dev = stream.clone_htod(&deq1d(idx("encoder.positional_embedding")?)?[..])
            .map_err(|e| e.to_string())?;
        let dec_pos_dev = stream.clone_htod(&deq1d(idx("decoder.positional_embedding")?)?[..])
            .map_err(|e| e.to_string())?;
        if enc_pos_dev.len() != n_audio_ctx * d || dec_pos_dev.len() != n_text_ctx * d {
            return Err("cuda whisper: positional embedding size mismatch".into());
        }
        let alloc = |n: usize| -> Res<CudaSlice<f32>> {
            stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string())
        };
        let (t_enc, t_mel) = (n_audio_ctx, crate::arch::mel::N_FRAMES);
        let mut cross_k = Vec::with_capacity(n_dec_layer);
        let mut cross_v = Vec::with_capacity(n_dec_layer);
        let mut kv_k = Vec::with_capacity(n_dec_layer);
        let mut kv_v = Vec::with_capacity(n_dec_layer);
        for _ in 0..n_dec_layer {
            cross_k.push(alloc(t_enc * d)?);
            cross_v.push(alloc(t_enc * d)?);
            kv_k.push(alloc(n_text_ctx * d)?);
            kv_v.push(alloc(n_text_ctx * d)?);
        }
        Ok(CudaWhisper {
            m, common,
            n_vocab, n_audio_ctx, d, enc_heads, hd_enc, n_enc_layer,
            n_text_ctx, dec_heads, hd_dec, n_dec_layer, n_mel, ff,
            multilingual, num_languages,
            vocab_entries: meta.vocab.len(),
            tok_eot, tok_sot, tok_transcribe, tok_not,
            tanh_gelu: std::env::var_os("SQUEEZE_WHISPER_TANH").is_some_and(|v| v != "0"),
            tok_embd, conv1_w, conv1_b, conv1_cols, conv2_w, conv2_b,
            enc_layers, dec_layers, enc_ln, dec_ln, enc_pos_dev, dec_pos_dev,
            mel_dev: alloc(t_mel * n_mel)?,
            col1: alloc(t_mel * conv1_cols)?,
            conv1_out: alloc(t_mel * d)?,
            col2: alloc(t_enc * 3 * d)?,
            x_enc: alloc(t_enc * d)?,
            ln_buf: alloc(t_enc * d)?,
            q_buf: alloc(t_enc * d)?,
            k_buf: alloc(t_enc * d)?,
            v_buf: alloc(t_enc * d)?,
            attn_buf: alloc(t_enc * d)?,
            proj_buf: alloc(t_enc * d)?,
            ff_buf: alloc(t_enc * ff)?,
            cross_k, cross_v, kv_k, kv_v,
            x1: alloc(d)?, ln1: alloc(d)?, q1: alloc(d)?, k1: alloc(d)?,
            v1: alloc(d)?, attn1: alloc(d)?, proj1: alloc(d)?, cq1: alloc(d)?,
            up1: alloc(ff)?,
            logits: alloc(n_vocab)?,
            argmax_out: alloc(4)?,
        })
    }

    fn dims_of(&self, ti: usize) -> (usize, usize) {
        let t = &self.m.tensors()[ti];
        (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 })
    }

    fn ln_batched(&self, src: &CudaSlice<f32>, ln: &LnDev, dst: &CudaSlice<f32>, rows: usize, width: usize) -> Res<()> {
        let (ni, si) = (width as i32, width as i32);
        let eps = 1e-5f32;
        crate::launch!(self.common, "whisper_ln_batched_kernel", (rows as u32, 1, 1), 256, 0,
                [src, &ln.w, &ln.b, dst, &ni, &si, &eps]);
        Ok(())
    }

    fn bias_gelu(&self, dst: &CudaSlice<f32>, ti: usize, width: usize, total: usize) -> Res<()> {
        let ty = self.common.ty_of(ti) as i32;
        let (wi, ti_i) = (width as i32, total as i32);
        let tanh_flag = self.tanh_gelu as i32;
        let grid = (((total as u32) + 255) / 256).max(1);
        crate::launch!(self.common, "whisper_bias_gelu_kernel", (grid, 1, 1), 256, 0,
                [dst, &self.common.tensors_dev[ti], &ty, &wi, &ti_i, &tanh_flag]);
        Ok(())
    }

    fn im2col(&self, src: &CudaSlice<f32>, dst: &CudaSlice<f32>, t_in: usize, in_ch: usize, t_out: usize, stride: usize, pitch: usize) -> Res<()> {
        let (a, b, c, s, p) = (t_in as i32, in_ch as i32, t_out as i32, stride as i32, pitch as i32);
        let total = t_out * in_ch;
        let grid = (((total as u32) + 255) / 256).max(1);
        crate::launch!(self.common, "whisper_im2col_kernel", (grid, 1, 1), 256, 0,
                [src, dst, &a, &b, &c, &s, &p]);
        Ok(())
    }

    fn attn_batched(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                    out: &CudaSlice<f32>, tq: usize) -> Res<()> {
        let name = match self.hd_enc { 64 => "whisper_attn_batched8_kernel", 80 => "whisper_attn_batched10_kernel", _ => "whisper_attn_batched16_kernel" };
        let (tq_i, tk_i, hd_i, ds_i) = (tq as i32, tq as i32, self.hd_enc as i32, self.d as i32);
        let scale = 1.0 / (self.hd_enc as f32).sqrt();
        let grid = (((tq as u32) + 31) / 32, self.enc_heads as u32, 1);
        crate::launch!(self.common, name, grid, 256, 0,
                [q, k, v, out, &tq_i, &tk_i, &hd_i, &ds_i, &scale]);
        Ok(())
    }

    fn attn_one(&self, q: &CudaSlice<f32>, k: &CudaSlice<f32>, v: &CudaSlice<f32>,
                out: &CudaSlice<f32>, tk: usize, hd: usize) -> Res<()> {
        let name = match hd { 64 => "whisper_attn_one8_kernel", 80 => "whisper_attn_one10_kernel", _ => "whisper_attn_one16_kernel" };
        let (tk_i, hd_i, ds_i) = (tk as i32, hd as i32, self.d as i32);
        let scale = 1.0 / (hd as f32).sqrt();
        crate::launch!(self.common, name, (self.dec_heads as u32, 1, 1), 256, 0,
                [q, k, v, out, &tk_i, &hd_i, &ds_i, &scale]);
        Ok(())
    }

    // NOTE: no `gemm` helper method — `gemm_batched` needs
    // `&mut self.common` while operands borrow other fields; call
    // sites inline `self.common.gemm_batched(ti, &self.x_buf, ...)`
    // so disjoint-field borrows apply (and never clone() a
    // CudaSlice output buffer — gotcha 1).


    /// Encoder forward on device. `mel` is host [3000][n_mel]; the
    /// final encoder output lands in `ln_buf` ([1500][d]).
    fn encode(&mut self, mel: &[f32]) -> Res<()> {
        let (d, t_enc, t_mel) = (self.d, self.n_audio_ctx, crate::arch::mel::N_FRAMES);
        if mel.len() != t_mel * self.n_mel {
            return Err(format!("cuda whisper encode: mel len {} != {t_mel}x{}", mel.len(), self.n_mel));
        }
        self.common.stream.memcpy_htod(mel, &mut self.mel_dev).map_err(|e| e.to_string())?;
        // conv stem (weights stored [out][in][k] flat = [out][in*3] rows)
        self.im2col(&self.mel_dev, &self.col1, t_mel, self.n_mel, t_mel, 1, self.conv1_cols)?;
        // Conv weights are 3-D [3, in_ch, out_ch] with flat ne0-fastest
        // layout == row-major [out_ch][in_ch*3]; pass explicit shape.
        self.common.gemm_batched(self.conv1_w, &self.col1, &self.conv1_out, d, self.conv1_cols, t_mel)?;
        self.bias_gelu(&self.conv1_out, self.conv1_b, d, t_mel * d)?;
        self.im2col(&self.conv1_out, &self.col2, t_mel, d, t_enc, 2, 3 * d)?;
        self.common.gemm_batched(self.conv2_w, &self.col2, &self.x_enc, d, 3 * d, t_enc)?;
        self.bias_gelu(&self.x_enc, self.conv2_b, d, t_enc * d)?;
        self.common.add_inplace(&self.x_enc, &self.enc_pos_dev, t_enc * d)?;
        for li in 0..self.n_enc_layer {
            let (qw, qb, kw, vw, vb, ow, ob, m0w, m0b, m1w, m1b) = {
                let l = &self.enc_layers[li];
                (l.q_w, l.q_b, l.k_w, l.v_w, l.v_b, l.o_w, l.o_b, l.mlp0_w, l.mlp0_b, l.mlp1_w, l.mlp1_b)
            };
            self.ln_batched(&self.x_enc, &self.enc_layers[li].attn_ln, &self.ln_buf, t_enc, d)?;
            {
                let (c, r) = self.dims_of(qw);
                self.common.gemm_batched(qw, &self.ln_buf, &self.q_buf, r, c, t_enc)?;
            }
            self.common.bias_batched(Some(qb), &self.q_buf, d, t_enc)?;
            {
                let (c, r) = self.dims_of(kw);
                self.common.gemm_batched(kw, &self.ln_buf, &self.k_buf, r, c, t_enc)?;
            }
            {
                let (c, r) = self.dims_of(vw);
                self.common.gemm_batched(vw, &self.ln_buf, &self.v_buf, r, c, t_enc)?;
            }
            self.common.bias_batched(Some(vb), &self.v_buf, d, t_enc)?;
            self.attn_batched(&self.q_buf, &self.k_buf, &self.v_buf, &self.attn_buf, t_enc)?;
            {
                let (c, r) = self.dims_of(ow);
                self.common.gemm_batched(ow, &self.attn_buf, &self.proj_buf, r, c, t_enc)?;
            }
            self.common.bias_batched(Some(ob), &self.proj_buf, d, t_enc)?;
            self.common.add_inplace(&self.x_enc, &self.proj_buf, t_enc * d)?;
            self.ln_batched(&self.x_enc, &self.enc_layers[li].mlp_ln, &self.ln_buf, t_enc, d)?;
            {
                let (c, r) = self.dims_of(m0w);
                self.common.gemm_batched(m0w, &self.ln_buf, &self.ff_buf, r, c, t_enc)?;
            }
            self.bias_gelu(&self.ff_buf, m0b, self.ff, t_enc * self.ff)?;
            {
                let (c, r) = self.dims_of(m1w);
                self.common.gemm_batched(m1w, &self.ff_buf, &self.proj_buf, r, c, t_enc)?;
            }
            self.common.bias_batched(Some(m1b), &self.proj_buf, d, t_enc)?;
            self.common.add_inplace(&self.x_enc, &self.proj_buf, t_enc * d)?;
        }
        self.ln_batched(&self.x_enc, &self.enc_ln, &self.ln_buf, t_enc, d)?;
        Ok(())
    }

    /// Build per-layer cross-attention K/V from the device encoder
    /// output in `ln_buf` (whisper.cpp graph_cross semantics: K
    /// unbiased, V + bias; score scale applied in the attn kernel).
    fn build_cross_kv(&mut self) -> Res<()> {
        let t = self.n_audio_ctx;
        for li in 0..self.n_dec_layer {
            let (ck, cv, cvb) = (self.dec_layers[li].ck_w, self.dec_layers[li].cv_w, self.dec_layers[li].cv_b);
            let (c, r) = self.dims_of(ck);
            self.common.gemm_batched(ck, &self.ln_buf, &self.cross_k[li], r, c, t)?;
            let (c, r) = self.dims_of(cv);
            self.common.gemm_batched(cv, &self.ln_buf, &self.cross_v[li], r, c, t)?;
            self.common.bias_batched(Some(cvb), &self.cross_v[li], self.d, t)?;
        }
        Ok(())
    }



    fn ln_single(&self, src: &CudaSlice<f32>, ln: &LnDev, dst: &CudaSlice<f32>) -> Res<()> {
        self.ln_batched(src, ln, dst, 1, self.d)
    }

    /// One decoder step; returns (next_id_suppressed, eot_logit, best_logit).
    fn decode_step(&mut self, id: u32, pos: usize) -> R<(u32, f32, f32)> {
        let d = self.d;
        if pos >= self.n_text_ctx {
            return Err(format!("cuda whisper decode: pos {pos} >= text ctx {}", self.n_text_ctx));
        }
        if id as usize >= self.n_vocab {
            return Err(format!("cuda whisper decode: token id {id} >= vocab {}", self.n_vocab));
        }
        // x = tok_embd[id] + dec_pos[pos]
        {
            let (cols, _) = self.dims_of(self.tok_embd);
            let row_bytes = self.common.row_bytes(self.tok_embd, cols) as i32;
            let ty = self.common.ty_of(self.tok_embd) as i32;
            let (id_i, pos_i, d_i) = (id as i32, pos as i32, d as i32);
            let grid = (((d as u32) + 255) / 256).max(1);
            crate::launch!(self.common, "whisper_embed_kernel", (grid, 1, 1), 256, 0,
                    [&self.common.tensors_dev[self.tok_embd], &ty, &id_i, &row_bytes,
                     &self.dec_pos_dev, &pos_i, &self.x1, &d_i]);
        }
        for li in 0..self.n_dec_layer {
            let (qw, qb, kw, vw, vb, ow, ob, cqw, cqb, cow, cob, m0w, m0b, m1w, m1b) = {
                let l = &self.dec_layers[li];
                (l.q_w, l.q_b, l.k_w, l.v_w, l.v_b, l.o_w, l.o_b,
                 l.cq_w, l.cq_b, l.co_w, l.co_b, l.mlp0_w, l.mlp0_b, l.mlp1_w, l.mlp1_b)
            };
            // self-attention
            self.ln_single(&self.x1, &self.dec_layers[li].attn_ln, &self.ln1)?;
            self.common.gemv(qw, &self.ln1, &self.q1, d, d)?;
            self.common.bias(Some(qb), &self.q1, d)?;
            self.common.gemv(kw, &self.ln1, &self.k1, d, d)?;
            self.common.gemv(vw, &self.ln1, &self.v1, d, d)?;
            self.common.bias(Some(vb), &self.v1, d)?;
            {
                let (pos_i, d_i) = (pos as i32, d as i32);
                let grid = (((d as u32) + 255) / 256).max(1);
                crate::launch!(self.common, "whisper_kv_store_kernel", (grid, 1, 1), 256, 0,
                        [&self.kv_k[li], &self.k1, &pos_i, &d_i]);
                crate::launch!(self.common, "whisper_kv_store_kernel", (grid, 1, 1), 256, 0,
                        [&self.kv_v[li], &self.v1, &pos_i, &d_i]);
            }
            self.attn_one(&self.q1, &self.kv_k[li], &self.kv_v[li], &self.attn1, pos + 1, self.hd_dec)?;
            self.common.gemv(ow, &self.attn1, &self.proj1, d, d)?;
            self.common.bias(Some(ob), &self.proj1, d)?;
            self.common.add_inplace(&self.x1, &self.proj1, d)?;
            // cross-attention
            self.ln_single(&self.x1, &self.dec_layers[li].cross_ln, &self.ln1)?;
            self.common.gemv(cqw, &self.ln1, &self.cq1, d, d)?;
            self.common.bias(Some(cqb), &self.cq1, d)?;
            self.attn_one(&self.cq1, &self.cross_k[li], &self.cross_v[li], &self.attn1, self.n_audio_ctx, self.hd_dec)?;
            self.common.gemv(cow, &self.attn1, &self.proj1, d, d)?;
            self.common.bias(Some(cob), &self.proj1, d)?;
            self.common.add_inplace(&self.x1, &self.proj1, d)?;
            // FFN
            self.ln_single(&self.x1, &self.dec_layers[li].mlp_ln, &self.ln1)?;
            self.common.gemv(m0w, &self.ln1, &self.up1, self.ff, d)?;
            self.bias_gelu(&self.up1, m0b, self.ff, self.ff)?;
            self.common.gemv(m1w, &self.up1, &self.proj1, d, self.ff)?;
            self.common.bias(Some(m1b), &self.proj1, d)?;
            self.common.add_inplace(&self.x1, &self.proj1, d)?;
        }
        self.ln_single(&self.x1, &self.dec_ln, &self.ln1)?;
        self.common.gemv(self.tok_embd, &self.ln1, &self.logits, self.n_vocab, d)?;
        let (ve_i, eot_i) = (self.vocab_entries as i32, self.tok_eot as i32);
        crate::launch!(self.common, "whisper_argmax_kernel", (1, 1, 1), 1024, 0,
                [&self.logits, &self.argmax_out, &ve_i, &eot_i]);
        let out: Vec<f32> = self.common.stream.clone_dtoh(&self.argmax_out).map_err(|e| e.to_string())?;
        let best_id = f32::to_bits(out[0]) as u32;
        Ok((best_id, out[1], out[2]))
    }

    /// Full logits for one step (language detection only).
    fn decode_step_logits(&mut self, id: u32, pos: usize) -> R<Vec<f32>> {
        let _ = self.decode_step(id, pos)?;
        self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }

    fn lang_token(&self, lang_id: usize) -> u32 {
        self.tok_sot + 1 + lang_id as u32
    }

    fn lang_id_of(&self, code: &str) -> R<usize> {
        crate::arch::whisper::LANG_CODES.iter().position(|c| *c == code)
            .ok_or_else(|| format!("whisper: unknown language code {code:?}"))
    }

    fn decode_window(&mut self, prompt: &[u32]) -> R<Vec<u8>> {
        // Feed the prompt; the last step's argmax predicts token 1.
        // Loop invariant mirrors the CPU path exactly: stop when the
        // EOT logit wins over the best suppressed-domain logit.
        let mut cur = (self.tok_eot, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, &tok) in prompt.iter().enumerate() {
            cur = self.decode_step(tok, i)?;
        }
        let meta = self.m.legacy_whisper().expect("legacy meta");
        let mut out: Vec<u8> = Vec::new();
        let mut pos = prompt.len();
        loop {
            let (best_id, eot_l, best_l) = cur;
            if eot_l >= best_l || pos >= self.n_text_ctx { break; }
            out.extend_from_slice(&meta.vocab[best_id as usize]);
            cur = self.decode_step(best_id, pos)?;
            pos += 1;
        }
        Ok(out)
    }

    pub fn transcribe(&mut self, samples: &[f32], language: Option<&str>) -> R<crate::arch::whisper::Transcription> {
        let filters = self.m.legacy_whisper()
            .ok_or("cuda whisper: no legacy header")?.mel_filters.clone();
        let duration = samples.len() as f32 / crate::arch::mel::SAMPLE_RATE as f32;
        let lang_code: String = match language {
            Some(c) => c.to_string(),
            None => {
                if self.multilingual {
                    let mel0 = crate::arch::mel::log_mel_window(
                        &samples[..samples.len().min(crate::arch::mel::WINDOW_SAMPLES)],
                        &filters, self.n_mel)?;
                    self.encode(&mel0)?;
                    self.build_cross_kv()?;
                    let logits = self.decode_step_logits(self.tok_sot, 0)?;
                    let mut best = (0usize, f32::NEG_INFINITY);
                    for lid in 0..self.num_languages.min(crate::arch::whisper::LANG_CODES.len()) {
                        let v = logits[self.lang_token(lid) as usize];
                        if v > best.1 { best = (lid, v); }
                    }
                    crate::arch::whisper::LANG_CODES[best.0].to_string()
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
        let mut segments: Vec<crate::arch::whisper::Segment> = Vec::new();
        let mut start = 0usize;
        while start < samples.len().max(1) {
            let end = (start + win).min(samples.len());
            let chunk = if samples.is_empty() { &[][..] } else { &samples[start..end] };
            let mel = crate::arch::mel::log_mel_window(chunk, &filters, self.n_mel)?;
            self.encode(&mel)?;
            self.build_cross_kv()?;
            let bytes = self.decode_window(&prompt)?;
            let text = String::from_utf8_lossy(&bytes).trim().to_string();
            let t0 = start as f32 / crate::arch::mel::SAMPLE_RATE as f32;
            let t1 = if samples.is_empty() { 0.0 } else { end as f32 / crate::arch::mel::SAMPLE_RATE as f32 };
            if !text.is_empty() {
                segments.push(crate::arch::whisper::Segment { start: t0, end: t1, text: text.clone() });
                texts.push(text);
            }
            if end >= samples.len() { break; }
            start = end;
        }
        Ok(crate::arch::whisper::Transcription {
            text: texts.join(" "),
            language: lang_code,
            duration,
            segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs GPU + ../test-fixtures tiny whisper + jfk fixtures"]
    fn cuda_encoder_matches_cpu() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let m = Model::open_legacy_whisper(&dir.join("ggml-tiny-whisper-q5_1.bin")).expect("fixture");
        let samples = crate::arch::mel::read_wav_file(&dir.join("jfk.wav")).expect("jfk");
        let meta = m.legacy_whisper().expect("meta");
        let mel = crate::arch::mel::log_mel_window(&samples, &meta.mel_filters, meta.hparams[9] as usize)
            .expect("mel");
        let mut cpu = crate::arch::whisper::WhisperDecoder::new(&m).expect("cpu new");
        let cpu_enc = cpu.encode(&mel).expect("cpu encode");
        let cfg = crate::config::ArchConfig::from_model(&m).expect("cfg");
        let mut cuda = CudaWhisper::new(&m, cfg).expect("cuda new");
        cuda.encode(&mel).expect("cuda encode");
        let cuda_enc: Vec<f32> = cuda.common.stream.clone_dtoh(&cuda.ln_buf).expect("dtoh");
        assert_eq!(cuda_enc.len(), cpu_enc.len());
        let (d, rows) = (cuda.d, cuda.n_audio_ctx);
        let mut maxdiff = 0.0f32;
        let mut cos_sum = 0.0f64;
        for r in 0..rows {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..d {
                let (a, b) = (cpu_enc[r * d + j] as f64, cuda_enc[r * d + j] as f64);
                dot += a * b; na += a * a; nb += b * b;
                maxdiff = maxdiff.max((a - b).abs() as f32);
            }
            cos_sum += dot / (na.sqrt() * nb.sqrt());
        }
        let worst = (0..cpu_enc.len())
            .max_by(|&a, &b| (cpu_enc[a] - cuda_enc[a]).abs().partial_cmp(&(cpu_enc[b] - cuda_enc[b]).abs()).unwrap())
            .unwrap_or(0);
        eprintln!("encoder CPU-vs-CUDA: mean row cosine = {:.6}, maxdiff = {maxdiff:.3e} at row {} col {} (cpu {:.3} cuda {:.3})",
                  cos_sum / rows as f64, worst / d, worst % d, cpu_enc[worst], cuda_enc[worst]);
        eprintln!("cpu[0..4] = {:?}", &cpu_enc[..4]);
        eprintln!("cuda[0..4] = {:?}", &cuda_enc[..4]);
        assert!(cos_sum / rows as f64 > 0.999, "encoder divergence");
    }

    #[test]
    #[ignore = "needs GPU + ../test-fixtures tiny whisper + jfk fixtures"]
    fn cuda_vs_cpu_first_logits() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let m = Model::open_legacy_whisper(&dir.join("ggml-tiny-whisper-q5_1.bin")).expect("fixture");
        let samples = crate::arch::mel::read_wav_file(&dir.join("jfk.wav")).expect("jfk");
        let meta = m.legacy_whisper().expect("meta");
        let mel = crate::arch::mel::log_mel_window(&samples, &meta.mel_filters, meta.hparams[9] as usize)
            .expect("mel");
        let mut cpu = crate::arch::whisper::WhisperDecoder::new(&m).expect("cpu");
        let cpu_enc = cpu.encode(&mel).expect("cpu encode");
        cpu.test_set_cross(&cpu_enc).expect("cpu cross");
        let cfg = crate::config::ArchConfig::from_model(&m).expect("cfg");
        let mut cuda = CudaWhisper::new(&m, cfg).expect("cuda");
        cuda.encode(&mel).expect("cuda encode");
        cuda.build_cross_kv().expect("cuda cross");
        for pos in 0..2u32 {
            let id = if pos == 0 { 50258 } else { 50259 };
            let cl = cpu.test_step_logits(id, pos as usize).expect("cpu step");
            let gl = cuda.decode_step_logits(id, pos as usize).expect("cuda step");
            assert_eq!(cl.len(), gl.len());
            let (mut dot, mut na, mut nb, mut md) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for i in 0..cl.len() {
                let (a, b) = (cl[i] as f64, gl[i] as f64);
                dot += a * b; na += a * a; nb += b * b;
                md = md.max((a - b).abs() as f32);
            }
            let carg = cl.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let garg = gl.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            eprintln!("pos {pos}: logits cos = {:.6} maxdiff = {md:.3e} cpu_argmax = {carg} cuda_argmax = {garg}",
                      dot / (na.sqrt() * nb.sqrt()));
            eprintln!("cpu[0..4] = {:?} cuda[0..4] = {:?}", &cl[..4], &gl[..4]);
        }
    }

    #[test]
    #[ignore = "needs GPU (attn_one kernel value test)"]
    fn attn_one_matches_cpu() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let m = Model::open_legacy_whisper(&dir.join("ggml-tiny-whisper-q5_1.bin")).expect("fixture");
        let cfg = crate::config::ArchConfig::from_model(&m).expect("cfg");
        let mut cuda = CudaWhisper::new(&m, cfg).expect("cuda");
        for tk in [1usize, 2, 32, 33, 64, 128, 1500] {
            attn_one_check(&mut cuda, tk);
        }
    }

    fn attn_one_check(cuda: &mut CudaWhisper, tk: usize) {
        let (heads, hd) = (cuda.dec_heads, cuda.hd_dec);
        let d = cuda.d;
        let mut seed = 0xABCD1234u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 2.0
        };
        let q: Vec<f32> = (0..d).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..tk * d).map(|_| rnd()).collect();
        let v: Vec<f32> = (0..tk * d).map(|_| rnd()).collect();
        // CPU reference (exact f32, CPU-path semantics).
        let scale = 1.0 / (hd as f32).sqrt();
        let mut expect = vec![0.0f32; d];
        for h in 0..heads {
            let base = h * hd;
            let mut mx = f32::NEG_INFINITY;
            let mut scores = vec![0.0f32; tk];
            for s in 0..tk {
                let mut dot = 0.0f32;
                for j in 0..hd { dot += q[base + j] * k[s * d + base + j]; }
                scores[s] = dot * scale;
                if scores[s] > mx { mx = scores[s]; }
            }
            let mut sum = 0.0f32;
            for s in 0..tk { scores[s] = (scores[s] - mx).exp(); sum += scores[s]; }
            for s in 0..tk {
                let p = scores[s] / sum;
                for j in 0..hd { expect[base + j] += p * v[s * d + base + j]; }
            }
        }
        let qs = cuda.common.stream.clone_htod(&q[..]).unwrap();
        let ks = cuda.common.stream.clone_htod(&k[..]).unwrap();
        let vs = cuda.common.stream.clone_htod(&v[..]).unwrap();
        let out_s = cuda.common.stream.alloc_zeros::<f32>(d).unwrap();
        cuda.attn_one(&qs, &ks, &vs, &out_s, tk, hd).expect("attn_one");
        let got: Vec<f32> = cuda.common.stream.clone_dtoh(&out_s).unwrap();
        let md = expect.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..d { dot += expect[i] as f64 * got[i] as f64; na += (expect[i] as f64).powi(2); nb += (got[i] as f64).powi(2); }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let ratio = if expect[0].abs() > 1e-6 { got[0] / expect[0] } else { 0.0 };
        eprintln!("attn_one tk={tk}: cos = {cos:.6} maxdiff = {md:.3e} ratio0 = {ratio:.3}");
        assert!(cos > 0.9999, "attn_one mismatch tk={tk}");
    }

    #[test]
    #[ignore = "needs GPU + ../test-fixtures tiny whisper + jfk fixtures"]
    fn cuda_transcribes_jfk() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let m = Model::open_legacy_whisper(&dir.join("ggml-tiny-whisper-q5_1.bin")).expect("fixture");
        let cfg = crate::config::ArchConfig::from_model(&m).expect("cfg");
        let mut cuda = CudaWhisper::new(&m, cfg).expect("cuda new");
        let samples = crate::arch::mel::read_wav_file(&dir.join("jfk.wav")).expect("jfk");
        let r = cuda.transcribe(&samples, Some("en")).expect("transcribe");
        eprintln!("cuda transcript: {}", r.text);
        let norm: String = r.text.to_lowercase()
            .chars().filter(|c| c.is_alphanumeric() || *c == ' ').collect();
        assert!(norm.contains("ask not what your country can do for you"),
            "unexpected transcript: {}", r.text);
    }
}

impl crate::arch::Decoder for CudaWhisper<'_> {
    fn vocab(&self) -> usize { self.n_vocab }

    fn set_encoder_output(&mut self, rows: &[(usize, &[f32])]) -> Result<(), String> {
        if rows.len() != 1 || rows[0].0 != 0 {
            return Err(format!(
                "cuda whisper set_encoder_output: want exactly one row block (0, enc), got {} blocks",
                rows.len()));
        }
        let want = self.n_audio_ctx * self.d;
        if rows[0].1.len() != want {
            return Err(format!("cuda whisper set_encoder_output: rows len {} != {want}", rows[0].1.len()));
        }
        let mut buf = self.common.stream.clone_htod(rows[0].1).map_err(|e| e.to_string())?;
        std::mem::swap(&mut buf, &mut self.ln_buf);
        self.build_cross_kv()
    }

    fn transcribe_audio(&mut self, samples: &[f32], language: Option<&str>)
        -> Result<crate::arch::whisper::Transcription, String> {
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
