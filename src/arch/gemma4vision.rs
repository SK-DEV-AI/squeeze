//! Gemma4 vision tower (gemma4v projector, CPU): Gemma4MultimodalEmbedder
//! over the Gemma4VisionModel ViT. Equations mirror vendored llama.cpp mtmd
//! (`tools/mtmd/models/gemma4v.cpp`, `build_vit`/`build_ffn`/`build_attn` in
//! mtmd-graph.cpp, `mtmd_image_preprocessor_dyn_size` in mtmd-image.cpp,
//! GEMMA4V hparams in mtmd-model.cpp), cross-checked against HF transformers
//! `modeling_gemma4.py` (Gemma4ClippableLinear, Gemma4VisionPooler) and
//! `processing_gemma4.py` (boi/image_token/eoi expansion):
//! - preprocessing: aspect-preserving resize (align patch*merge, min/max
//!   pixel clamps) with Pillow bicubic, normalize (mean/std), then the
//!   graph's scale_bias 2*x-1 (identity mean/std on E2B -> [-1, 1]).
//! - patch embed: Conv2D patch x patch stride patch, NO bias, + separate
//!   x/y learned position tables (pos_x = column, pos_y = row).
//! - 16 ViT blocks: RMS(ln1) -> clamped QKV/cast -> per-head RMS Q/K ->
//!   2D NEOX rope (first half of head dim by pos_x, second by pos_y,
//!   theta 100) -> weightless per-head RMS V -> bidirectional MHSA
//!   (scale 1.0; no SWA/window in the vision tower) -> clamped out ->
//!   RMS(attn_post_norm) -> residual -> RMS(ln2) -> clamped gate/up ->
//!   GeGLU (ggml tanh GELU) -> clamped down -> RMS(ffn_post_norm) ->
//!   residual. Every linear is a Gemma4ClippableLinear: clamp input by
//!   scalar bounds, matmul, clamp output (bounds are per-tensor f32[1]
//!   `*.input_min/max`, `*.output_min/max`; absent = unbounded).
//! - pooler: n_merge x n_merge (3) average pool over the patch grid,
//!   scale by sqrt(embd), optional (x - std_bias) * std_scale
//!   standardization (absent on E2B), weightless RMSNorm, then the
//!   ClippableLinear projector to the text embedding dim (no clamps on
//!   the E2B projector tensor: bounds default to +-inf, as in llama.cpp's
//!   clamp_info_map defaults).
//! Output rows replace the `<|image|>` placeholder embeddings between
//! `<|image>` (boi) and `<image|>` (eoi) in the text tower verbatim.
//!
//! CPU-only tower (text tower may be CUDA via the embd-override hook, the
//! Gemma3-4B split shape). Token count is image-dependent (dynamic-size
//! preprocessing): callers derive it from the encoded row count.

use crate::arch::multimodal::{attn_all_heads, bytemuck_f32, dump_f32, f32_bytes, gelu_slice, gemm_w};
use crate::arch::qwen2::do_matmat;
use crate::gguf::Model;
use crate::quant;

type Res<T> = Result<T, String>;

/// GEMMA4V hparams (mtmd-model.cpp): token limits before the default cap.
const TOKEN_MIN: usize = 70;
const TOKEN_MAX_NATIVE: usize = 1120;
const TOKEN_MAX_DEFAULT: usize = 280;
const ROPE_THETA: f32 = 100.0;

/// Gemma4ClippableLinear scalar bounds (input_min, input_max, output_min,
/// output_max); absent tensors default to unbounded, mirroring llama.cpp's
/// `get_scalar(name, +-FLT_MAX)` clamp_info_map construction.
#[derive(Clone, Copy)]
struct Clamp {
    in_min: f32,
    in_max: f32,
    out_min: f32,
    out_max: f32,
}

impl Clamp {
    fn unbounded() -> Self {
        Clamp { in_min: f32::NEG_INFINITY, in_max: f32::INFINITY,
                out_min: f32::NEG_INFINITY, out_max: f32::INFINITY }
    }
    fn clamp_in(&self, v: &mut [f32]) {
        if self.in_min.is_finite() || self.in_max.is_finite() {
            for x in v.iter_mut() { *x = x.clamp(self.in_min, self.in_max); }
        }
    }
    fn clamp_out(&self, v: &mut [f32]) {
        if self.out_min.is_finite() || self.out_max.is_finite() {
            for x in v.iter_mut() { *x = x.clamp(self.out_min, self.out_max); }
        }
    }
}

struct Glayer {
    ln1_w: Vec<f32>,
    ln2_w: Vec<f32>,
    attn_post_w: Vec<f32>,
    ffn_post_w: Vec<f32>,
    qn_w: Vec<f32>,
    kn_w: Vec<f32>,
    q_w: usize, k_w: usize, v_w: usize, o_w: usize,
    gate_w: usize, up_w: usize, down_w: usize,
    clamp_q: Clamp, clamp_k: Clamp, clamp_v: Clamp, clamp_o: Clamp,
    clamp_gate: Clamp, clamp_up: Clamp, clamp_down: Clamp,
}

pub struct Gemma4VisionTower<'m> {
    m: &'m Model,
    patch: usize,
    merge: usize,
    embd: usize,
    proj_dim: usize,
    n_layer: usize,
    n_head: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    min_pixels: i64,
    max_pixels: i64,
    patch_w: usize,
    patch_b: Option<usize>,
    patch_bias_v: Vec<f32>,
    patch_gemm_w: Vec<f32>,
    /// Position tables [2][pos_size][embd] (x table first, then y).
    pos_v: Vec<f32>,
    pos_size: usize,
    post_ln_w: Option<Vec<f32>>,
    post_ln_b: Option<Vec<f32>>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    input_proj_w: usize,
    clamp_proj: Clamp,
    layers: Vec<Glayer>,
}

impl<'m> Gemma4VisionTower<'m> {
    pub fn new(m: &'m Model) -> Res<Self> {
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("mmproj: missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let meta_u = |key: &str| -> Res<usize> {
            m.get_u64(key).map(|v| v as usize)
                .ok_or_else(|| format!("mmproj: missing metadata {key}"))
        };
        // E2B mmproj stores clip.vision.projector_type (gemma3 files use
        // clip.projector_type); accept either spelling.
        let projector = m.get_str("clip.vision.projector_type")
            .or_else(|| m.get_str("clip.projector_type")).unwrap_or("");
        if projector != "gemma4v" {
            return Err(format!("mmproj: unsupported projector_type {projector:?} (only gemma4v in this module)"));
        }
        let patch = meta_u("clip.vision.patch_size")?;
        let embd = meta_u("clip.vision.embedding_length")?;
        let proj_dim = meta_u("clip.vision.projection_dim")?;
        let n_layer = meta_u("clip.vision.block_count")?;
        let n_head = meta_u("clip.vision.attention.head_count")?;
        let merge = m.get_u64("clip.vision.projector.scale_factor").map(|v| v as usize).unwrap_or(3);
        let eps = m.get_f64("clip.vision.attention.layer_norm_epsilon")
            .ok_or("mmproj: missing clip.vision.attention.layer_norm_epsilon")? as f32;
        let mean_arr = m.f32_array("clip.vision.image_mean")
            .ok_or("mmproj: missing clip.vision.image_mean")?;
        let std_arr = m.f32_array("clip.vision.image_std")
            .ok_or("mmproj: missing clip.vision.image_std")?;
        if mean_arr.len() < 3 || std_arr.len() < 3 {
            return Err("mmproj: image_mean/std need 3 elements".into());
        }
        if embd % n_head != 0 || merge == 0 {
            return Err("mmproj: embedding/heads not integral or zero merge".into());
        }
        // Pixel limits (mtmd-model.cpp GEMMA4V: set_limit_image_tokens(70,
        // 1120) then set_default_max_tokens(280) lowering the cap).
        let patch_area = (patch * merge * patch * merge) as i64;
        let min_pixels = TOKEN_MIN as i64 * patch_area;
        let max_pixels = (TOKEN_MAX_NATIVE.min(TOKEN_MAX_DEFAULT) as i64) * patch_area;

        let scalar = |name: &str| -> Res<f32> {
            let ti = idx(name)?;
            let t = &m.tensors()[ti];
            let mut v = [0f32; 1];
            quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v).map_err(|e| format!("mmproj tensor {name}: {e}"))?;
            Ok(v[0])
        };
        let clamp_of = |base: &str| -> Res<Clamp> {
            let mut c = Clamp::unbounded();
            if let Some(ti) = idx_opt(&format!("{base}.input_min")) {
                let _ = ti;
                c.in_min = scalar(&format!("{base}.input_min"))?;
            }
            if idx_opt(&format!("{base}.input_max")).is_some() {
                c.in_max = scalar(&format!("{base}.input_max"))?;
            }
            if idx_opt(&format!("{base}.output_min")).is_some() {
                c.out_min = scalar(&format!("{base}.output_min"))?;
            }
            if idx_opt(&format!("{base}.output_max")).is_some() {
                c.out_max = scalar(&format!("{base}.output_max"))?;
            }
            Ok(c)
        };
        let vec_row = |ti: usize, n: usize| -> Res<Vec<f32>> {
            let t = &m.tensors()[ti];
            let mut out = vec![0.0f32; n];
            quant::dequant_row(t.ty, m.tensor_bytes(t), &mut out)
                .map_err(|e| format!("mmproj tensor {}: {e}", t.name))?;
            Ok(out)
        };

        let hd = embd / n_head;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("v.blk.{i}");
            layers.push(Glayer {
                ln1_w: vec_row(idx(&format!("{p}.ln1.weight"))?, embd)?,
                ln2_w: vec_row(idx(&format!("{p}.ln2.weight"))?, embd)?,
                attn_post_w: vec_row(idx(&format!("{p}.attn_post_norm.weight"))?, embd)?,
                ffn_post_w: vec_row(idx(&format!("{p}.ffn_post_norm.weight"))?, embd)?,
                qn_w: vec_row(idx(&format!("{p}.attn_q_norm.weight"))?, hd)?,
                kn_w: vec_row(idx(&format!("{p}.attn_k_norm.weight"))?, hd)?,
                q_w: idx(&format!("{p}.attn_q.weight"))?,
                k_w: idx(&format!("{p}.attn_k.weight"))?,
                v_w: idx(&format!("{p}.attn_v.weight"))?,
                o_w: idx(&format!("{p}.attn_out.weight"))?,
                gate_w: idx(&format!("{p}.ffn_gate.weight"))?,
                up_w: idx(&format!("{p}.ffn_up.weight"))?,
                down_w: idx(&format!("{p}.ffn_down.weight"))?,
                clamp_q: clamp_of(&format!("{p}.attn_q"))?,
                clamp_k: clamp_of(&format!("{p}.attn_k"))?,
                clamp_v: clamp_of(&format!("{p}.attn_v"))?,
                clamp_o: clamp_of(&format!("{p}.attn_out"))?,
                clamp_gate: clamp_of(&format!("{p}.ffn_gate"))?,
                clamp_up: clamp_of(&format!("{p}.ffn_up"))?,
                clamp_down: clamp_of(&format!("{p}.ffn_down"))?,
            });
        }

        let patch_w = idx("v.patch_embd.weight")?;
        let patch_b = idx_opt("v.patch_embd.bias");
        let patch_bias_v = match patch_b {
            Some(ti) => vec_row(ti, embd)?,
            None => Vec::new(),
        };
        // Patch weight repacked [oc][ic][ky][kx] (ggml conv storage ne0=kx
        // fastest, oc outermost) for one GEMM; same layout the Gemma3
        // tower validated against llama dumps.
        let patch_gemm_w = {
            let tw = &m.tensors()[patch_w];
            if tw.ty != 0 { return Err("mmproj: patch weight must be f32 for gemma4v".into()); }
            let w = bytemuck_f32(m.tensor_bytes(tw));
            let kk = 3 * patch * patch;
            if w.len() < embd * kk {
                return Err(format!("mmproj: patch weight {} elems, want {}", w.len(), embd * kk));
            }
            let mut wt = vec![0.0f32; embd * kk];
            for o in 0..embd {
                for c in 0..3 {
                    for dy in 0..patch {
                        for dx in 0..patch {
                            wt[o * kk + (c * patch + dy) * patch + dx] =
                                w[o * kk + (c * patch + dy) * patch + dx];
                        }
                    }
                }
            }
            wt
        };
        let pos_w = idx("v.position_embd.weight")?;
        let pos_t = &m.tensors()[pos_w];
        let pos_size = if pos_t.n_dims >= 2 { pos_t.dims[1] as usize } else { 0 };
        if pos_size == 0 || pos_t.n_dims < 3 || pos_t.dims[2] as usize != 2 {
            return Err(format!("mmproj: position_embd dims {:?}, want [embd, pos_size, 2]",
                               &pos_t.dims[..pos_t.n_dims as usize]));
        }
        let pos_v = vec_row(pos_w, 2 * pos_size * embd)?;
        let post_ln = idx_opt("v.post_ln.weight");
        let post_ln_w = match post_ln {
            Some(ti) => Some(vec_row(ti, embd)?),
            None => None,
        };
        let post_ln_b = match idx_opt("v.post_ln.bias") {
            Some(ti) => Some(vec_row(ti, embd)?),
            None => None,
        };
        let std_bias = match idx_opt("v.std_bias") {
            Some(ti) => Some(vec_row(ti, embd)?),
            None => None,
        };
        let std_scale = match idx_opt("v.std_scale") {
            Some(ti) => Some(vec_row(ti, embd)?),
            None => None,
        };
        if std_bias.is_some() != std_scale.is_some() {
            return Err("mmproj: std_bias/std_scale must come as a pair".into());
        }
        let input_proj_w = idx("mm.input_projection.weight")?;
        let clamp_proj = clamp_of("mm.input_projection")?;
        let ff = meta_u("clip.vision.feed_forward_length")?;
        let _ = ff;

        Ok(Gemma4VisionTower {
            m, patch, merge, embd, proj_dim, n_layer, n_head, eps,
            mean: [mean_arr[0], mean_arr[1], mean_arr[2]],
            std: [std_arr[0], std_arr[1], std_arr[2]],
            min_pixels, max_pixels,
            patch_w, patch_b, patch_bias_v, patch_gemm_w,
            pos_v, pos_size, post_ln_w, post_ln_b,
            std_bias, std_scale, input_proj_w, clamp_proj, layers,
        })
    }

    pub fn proj_dim(&self) -> usize { self.proj_dim }

    /// Dynamic-size target (mtmd_image_preprocessor_dyn_size +
    /// calc_size_preserved_ratio): align patch*merge, min/max pixel
    /// clamps, limit_long_edge tail. Returns (width, height) in pixels.
    pub fn target_size(&self, sw: usize, sh: usize) -> (usize, usize) {
        calc_size_preserved_ratio(sw, sh, (self.patch * self.merge) as i64,
                                  self.min_pixels, self.max_pixels)
    }

    /// Number of soft tokens `encode_image` will produce for an sw x sh
    /// source image (for callers that must size placeholders first).
    pub fn n_soft_tokens_for(&self, sw: usize, sh: usize) -> usize {
        let (tw, th) = self.target_size(sw, sh);
        let gx = tw / self.patch / self.merge;
        let gy = th / self.patch / self.merge;
        gx * gy
    }

    /// Encode one JPEG/PNG image (raw file bytes) to
    /// [n_soft_tokens][proj_dim] f32 rows in text-embedding space.
    pub fn encode_image(&self, bytes: &[u8]) -> Res<Vec<f32>> {
        let prof = std::env::var_os("SQUEEZE_VISION_PROFILE").is_some();
        let t_all = std::time::Instant::now();
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("image decode failed: {e}"))?.to_rgb8();
        let (sw, sh) = (img.width() as usize, img.height() as usize);
        let (tw, th) = self.target_size(sw, sh);
        let resized = resize_bicubic_u8(img.as_raw(), sw, sh, tw, th);
        // normalize (mean/std), then graph scale_bias: 2*x - 1.
        let mut px = vec![0.0f32; tw * th * 3];
        for i in 0..tw * th {
            for c in 0..3 {
                let x = (resized[i * 3 + c] as f32 / 255.0 - self.mean[c]) / self.std[c];
                px[i * 3 + c] = 2.0 * x - 1.0;
            }
        }
        if prof {
            eprintln!("vision(g4) profile: decode+preprocess {:.3}s ({}x{} -> {}x{})",
                      t_all.elapsed().as_secs_f64(), sw, sh, tw, th);
        }
        if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
            let _ = dump_f32(&format!("{dir}/canvas.bin"), &px);
        }
        let embd = self.embd;
        let patch = self.patch;
        let pgx = tw / patch;
        let pgy = th / patch;
        let n_tok = pgx * pgy;
        if pgx > self.pos_size || pgy > self.pos_size {
            return Err(format!("image grid {pgx}x{pgy} exceeds position table size {}", self.pos_size));
        }

        // ---- patch embedding as one GEMM (non-overlapping patches) ----
        let t_patch = std::time::Instant::now();
        let mut x = vec![0.0f32; n_tok * embd];
        {
            let kk = 3 * patch * patch;
            let mut cols = vec![0.0f32; n_tok * kk];
            for py in 0..pgy {
                for px_ in 0..pgx {
                    let p = py * pgx + px_;
                    for c in 0..3 {
                        for dy in 0..patch {
                            let src = ((py * patch + dy) * tw + px_ * patch) * 3 + c;
                            let dst = p * kk + (c * patch + dy) * patch;
                            for dx in 0..patch {
                                cols[dst + dx] = px[src + dx * 3];
                            }
                        }
                    }
                }
            }
            quant::matmat(0, f32_bytes(&self.patch_gemm_w), embd, kk, &cols, n_tok, &mut x,
                          &mut quant::Workspace::new())
                .map_err(|e| format!("patch-embed GEMM: {e}"))?;
            let has_bias = self.patch_b.is_some();
            for p in 0..n_tok {
                let gx = p % pgx;
                let gy = p / pgx;
                let dst = &mut x[p * embd..(p + 1) * embd];
                let tx = &self.pos_v[gx * embd..(gx + 1) * embd];
                let tyv = &self.pos_v[(self.pos_size + gy) * embd..(self.pos_size + gy + 1) * embd];
                for o in 0..embd {
                    dst[o] += tx[o] + tyv[o];
                    if has_bias { dst[o] += self.patch_bias_v[o]; }
                }
            }
        }
        if prof {
            eprintln!("vision(g4) profile: patch-embed {:.3}s", t_patch.elapsed().as_secs_f64());
        }
        if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
            let _ = dump_f32(&format!("{dir}/patch.bin"), &x);
        }
        let _ = self.patch_w;

        // ---- ViT blocks ----
        let t_vit = std::time::Instant::now();
        let ff = self.layers.first().map(|l| {
            let t = &self.m.tensors()[l.gate_w];
            t.dims[1] as usize
        }).unwrap_or(0);
        let hd = embd / self.n_head;
        let mut h = vec![0.0f32; n_tok * embd];
        let mut q = vec![0.0f32; n_tok * embd];
        let mut k = vec![0.0f32; n_tok * embd];
        let mut v = vec![0.0f32; n_tok * embd];
        let mut attn = vec![0.0f32; n_tok * embd];
        let mut gate = vec![0.0f32; n_tok * ff];
        let mut up = vec![0.0f32; n_tok * ff];
        let mut tmp = vec![0.0f32; n_tok * embd];
        let mut scratch: Vec<f32> = Vec::new();

        for li in 0..self.n_layer {
            let l = &self.layers[li];
            rmsnorm_rows(&x, &mut h, Some(&l.ln1_w), None, self.eps, n_tok, embd);
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/ln1-0.bin"), &h);
                }
            }
            gemm_clamped(self.m, l.q_w, l.clamp_q, &h, n_tok, &mut q, &mut scratch)?;
            gemm_clamped(self.m, l.k_w, l.clamp_k, &h, n_tok, &mut k, &mut scratch)?;
            gemm_clamped(self.m, l.v_w, l.clamp_v, &h, n_tok, &mut v, &mut scratch)?;
            rms_heads_inplace(&mut q, n_tok, embd, self.n_head, hd, Some(&l.qn_w), self.eps);
            rms_heads_inplace(&mut k, n_tok, embd, self.n_head, hd, Some(&l.kn_w), self.eps);
            rope2d_inplace(&mut q, n_tok, embd, self.n_head, hd, pgx);
            rope2d_inplace(&mut k, n_tok, embd, self.n_head, hd, pgx);
            // Gemma4Vision V: weightless per-head RMSNorm (mtmd-graph
            // build_vit PROJECTOR_TYPE_GEMMA4V arm).
            rms_heads_inplace(&mut v, n_tok, embd, self.n_head, hd, None, self.eps);
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/Qcur-0.bin"), &q);
                    let _ = dump_f32(&format!("{dir}/Kcur-0.bin"), &k);
                    let _ = dump_f32(&format!("{dir}/Vcur-0.bin"), &v);
                }
            }
            attn_all_heads(&q, &k, &v, &mut attn, n_tok, embd, self.n_head, hd, 1.0);
            gemm_clamped(self.m, l.o_w, l.clamp_o, &attn, n_tok, &mut tmp, &mut scratch)?;
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/attn_out-0.bin"), &tmp);
                }
            }
            // attn_post_norm (RMS w/ weight, no bias) then residual.
            rmsnorm_rows(&tmp, &mut h, Some(&l.attn_post_w), None, self.eps, n_tok, embd);
            for i in 0..x.len() { x[i] += h[i]; }

            rmsnorm_rows(&x, &mut h, Some(&l.ln2_w), None, self.eps, n_tok, embd);
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/ln2-0.bin"), &h);
                }
            }
            gemm_clamped(self.m, l.gate_w, l.clamp_gate, &h, n_tok, &mut gate, &mut scratch)?;
            gemm_clamped(self.m, l.up_w, l.clamp_up, &h, n_tok, &mut up, &mut scratch)?;
            gelu_slice(&mut gate);
            for i in 0..gate.len() { gate[i] *= up[i]; }
            gemm_clamped(self.m, l.down_w, l.clamp_down, &gate, n_tok, &mut tmp, &mut scratch)?;
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/ffn_out-0.bin"), &tmp);
                }
            }
            rmsnorm_rows(&tmp, &mut h, Some(&l.ffn_post_w), None, self.eps, n_tok, embd);
            for i in 0..x.len() { x[i] += h[i]; }
            if let Ok(list) = std::env::var("SQUEEZE_VISION_DUMP_LAYERS") {
                if list.split(',').any(|s| s.trim() == li.to_string()) {
                    if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                        let _ = dump_f32(&format!("{dir}/layer_out-{li}.bin"), &x);
                    }
                }
            }
        }
        if let Some(w) = &self.post_ln_w {
            rmsnorm_rows(&x, &mut h, Some(w), self.post_ln_b.as_deref(), self.eps, n_tok, embd);
            x = h.clone();
        }
        if prof {
            eprintln!("vision(g4) profile: vit-layers {:.3}s ({} layers)",
                      t_vit.elapsed().as_secs_f64(), self.n_layer);
        }

        // ---- pooler: merge x merge avg pool, * sqrt(embd), std, RMS, project ----
        let t_proj = std::time::Instant::now();
        let merge = self.merge;
        if pgx % merge != 0 || pgy % merge != 0 {
            return Err(format!("patch grid {pgx}x{pgy} not divisible by merge {merge}"));
        }
        let ogx = pgx / merge;
        let ogy = pgy / merge;
        let n_out = ogx * ogy;
        let mut pooled = vec![0.0f32; n_out * embd];
        let inv = 1.0 / (merge * merge) as f32;
        for oy in 0..ogy {
            for ox in 0..ogx {
                let o = oy * ogx + ox;
                for dy in 0..merge {
                    for dx in 0..merge {
                        let p = (oy * merge + dy) * pgx + (ox * merge + dx);
                        for j in 0..embd {
                            pooled[o * embd + j] += x[p * embd + j];
                        }
                    }
                }
                for j in 0..embd { pooled[o * embd + j] *= inv; }
            }
        }
        let embd_scale = (embd as f32).sqrt();
        for v in pooled.iter_mut() { *v *= embd_scale; }
        if let (Some(b), Some(s)) = (&self.std_bias, &self.std_scale) {
            for tok in pooled.chunks_exact_mut(embd) {
                for j in 0..embd { tok[j] = (tok[j] - b[j]) * s[j]; }
            }
        }
        if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
            let _ = dump_f32(&format!("{dir}/pooled.bin"), &pooled);
        }
        // Weightless RMSNorm (embedding_pre_projection_norm), then the
        // ClippableLinear projector (unbounded on E2B).
        rmsnorm_rows(&pooled.clone(), &mut pooled, None, None, self.eps, n_out, embd);
        self.clamp_proj.clamp_in(&mut pooled);
        let pdim = self.proj_dim;
        let mut out = vec![0.0f32; n_out * pdim];
        do_matmat(self.m, self.input_proj_w, &pooled, n_out, &mut out,
                  &mut quant::Workspace::new())
            .map_err(|e| format!("gemma4v projector: {e}"))?;
        self.clamp_proj.clamp_out(&mut out);
        if prof {
            eprintln!("vision(g4) profile: projector {:.3}s; total {:.3}s ({} soft tokens)",
                      t_proj.elapsed().as_secs_f64(), t_all.elapsed().as_secs_f64(), n_out);
        }
        if let Ok(path) = std::env::var("SQUEEZE_VISION_DUMP") {
            let _ = dump_f32(&path, &out);
        }
        if std::env::var_os("SQUEEZE_VISION_DEBUG").is_some() {
            for r in [0usize, 1, n_out - 1] {
                if r >= n_out { continue; }
                let row = &out[r * pdim..(r + 1) * pdim];
                let mean = row.iter().sum::<f32>() / pdim as f32;
                let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / pdim as f32;
                eprintln!("vision(g4) row {r}: mean={mean:.5} std={:.5} first3={:?}",
                          var.sqrt(), &row[..3]);
            }
        }
        Ok(out)
    }
}

/// ClippableLinear GEMM: clamp input rows, GEMM, clamp output rows.
fn gemm_clamped(m: &Model, ti: usize, clamp: Clamp, src: &[f32], t_count: usize,
                dst: &mut [f32], scratch: &mut Vec<f32>) -> Res<()> {
    scratch.clear();
    scratch.extend_from_slice(src);
    clamp.clamp_in(scratch);
    gemm_w(m, ti, scratch, t_count, dst)?;
    clamp.clamp_out(dst);
    Ok(())
}

/// Row RMSNorm with optional weight/bias (llama.cpp build_norm RMS arm:
/// rms_norm(x) * w + b). Sequential f32 accumulation.
fn rmsnorm_rows(x: &[f32], dst: &mut [f32], w: Option<&[f32]>, b: Option<&[f32]>,
                eps: f32, n_tok: usize, dim: usize) {
    for tok in 0..n_tok {
        let row = &x[tok * dim..(tok + 1) * dim];
        let mut ms = 0.0f32;
        for v in row { ms += v * v; }
        ms /= dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        let out = &mut dst[tok * dim..(tok + 1) * dim];
        for j in 0..dim {
            let mut v = row[j] * inv;
            if let Some(w) = w { v *= w[j]; }
            if let Some(b) = b { v += b[j]; }
            out[j] = v;
        }
    }
}

/// Per-head RMSNorm in place over [n_tok][embd] (head slices of hd).
fn rms_heads_inplace(buf: &mut [f32], n_tok: usize, embd: usize, n_head: usize,
                     hd: usize, w: Option<&[f32]>, eps: f32) {
    for tok in 0..n_tok {
        for head in 0..n_head {
            let base = tok * embd + head * hd;
            let seg = &mut buf[base..base + hd];
            let mut ms = 0.0f32;
            for v in seg.iter() { ms += v * v; }
            ms /= hd as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for j in 0..hd {
                let mut v = seg[j] * inv;
                if let Some(w) = w { v *= w[j]; }
                seg[j] = v;
            }
        }
    }
}

/// 2D NEOX rope (gemma4v add_pos): dims [0, hd/2) rotate by pos_x pairs
/// (i, i + hd/4) for i < hd/4, dims [hd/2, hd) likewise by pos_y; freq for
/// pair i is theta^(-2i/(hd/2)). Matches ggml_rope_ext NEOX with
/// n_dims = hd/2, offset 0 / hd/2 (ggml-cpu ops.cpp rotate_pairs).
fn rope2d_inplace(buf: &mut [f32], n_tok: usize, embd: usize, n_head: usize,
                  hd: usize, pgx: usize) {
    let half = hd / 2;
    let pairs = half / 2;
    let mut freqs = vec![0.0f32; pairs];
    for i in 0..pairs {
        freqs[i] = ROPE_THETA.powf(-2.0 * i as f32 / half as f32);
    }
    for tok in 0..n_tok {
        let px = (tok % pgx) as f32;
        let py = (tok / pgx) as f32;
        for head in 0..n_head {
            let base = tok * embd + head * hd;
            for i in 0..pairs {
                let ang = px * freqs[i];
                let (c, s) = (ang.cos(), ang.sin());
                let (a, b) = (buf[base + i], buf[base + pairs + i]);
                buf[base + i] = a * c - b * s;
                buf[base + pairs + i] = b * c + a * s;
            }
            for i in 0..pairs {
                let ang = py * freqs[i];
                let (c, s) = (ang.cos(), ang.sin());
                let (a, b) = (buf[base + half + i], buf[base + half + pairs + i]);
                buf[base + half + i] = a * c - b * s;
                buf[base + half + pairs + i] = b * c + a * s;
            }
        }
    }
}

/// calc_size_preserved_ratio (mtmd-image.cpp) with longest_edge disabled:
/// align-up first via round_by_factor, then max/min pixel rescale, then
/// limit_long_edge. All integer math mirrors the C++ (truncating division).
fn calc_size_preserved_ratio(sw: usize, sh: usize, align: i64, min_px: i64, max_px: i64) -> (usize, usize) {
    let (width, height) = (sw as i64, sh as i64);
    if width <= 0 || height <= 0 { return (0, 0); }
    let round_by = |x: i64| -> i64 { (((x as f32) / (align as f32)).round() as i64) * align };
    let ceil_by = |x: f32| -> i64 { (((x / align as f32).ceil()) as i64) * align };
    let floor_by = |x: f32| -> i64 { (((x / align as f32).floor()) as i64) * align };
    let mut w_bar = align.max(round_by(width));
    let mut h_bar = align.max(round_by(height));
    if max_px > 0 && w_bar * h_bar > max_px {
        let beta = ((height * width) as f32 / max_px as f32).sqrt();
        h_bar = align.max(floor_by(height as f32 / beta));
        w_bar = align.max(floor_by(width as f32 / beta));
    } else if min_px > 0 && w_bar * h_bar < min_px {
        let beta = (min_px as f32 / (height * width) as f32).sqrt();
        h_bar = ceil_by(height as f32 * beta);
        w_bar = ceil_by(width as f32 * beta);
    }
    if max_px > 0 && w_bar * h_bar > max_px {
        // limit_long_edge
        if w_bar > h_bar {
            w_bar = align.max(max_px / h_bar / align * align);
        } else {
            h_bar = align.max(max_px / w_bar / align * align);
        }
    }
    (w_bar as usize, h_bar as usize)
}

/// Pillow-compatible separable bicubic resize (Catmull-Rom a=-0.5, support
/// 2*filterscale; llama resize_pillow RESIZE_ALGO_BICUBIC with f64 weights
/// instead of 22-bit fixed point — same rounding class the Gemma3 lane
/// accepted for bilinear). Returns RGB8 [dh][dw] row-major, u8-rounded
/// between passes like Pillow.
fn resize_bicubic_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    fn bicubic(x: f64) -> f64 {
        let a = -0.5f64;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    }
    fn axis_weights(in_n: usize, out_n: usize) -> Vec<(usize, Vec<f64>)> {
        let scale = in_n as f64 / out_n as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        let mut out = Vec::with_capacity(out_n);
        for i in 0..out_n {
            let center = (i as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i32).max(0) as usize;
            let xmax = (((center + support + 0.5) as i32).max(0) as usize).min(in_n);
            let mut ws = Vec::with_capacity(xmax - xmin);
            let mut sum = 0.0f64;
            for x in xmin..xmax {
                let w = bicubic(((x as f64 - center + 0.5) / filterscale).abs());
                ws.push(w);
                sum += w;
            }
            if sum != 0.0 { for w in ws.iter_mut() { *w /= sum; } }
            out.push((xmin, ws));
        }
        out
    }
    if sw == dw && sh == dh { return src.to_vec(); }
    let xw = axis_weights(sw, dw);
    let yw = axis_weights(sh, dh);
    let mut tmp = vec![0u8; sh * dw * 3];
    for y in 0..sh {
        for (ox, (xmin, ws)) in xw.iter().enumerate() {
            for c in 0..3 {
                let mut acc = 0.0f64;
                for (j, &w) in ws.iter().enumerate() {
                    acc += src[(y * sw + xmin + j) * 3 + c] as f64 * w;
                }
                tmp[(y * dw + ox) * 3 + c] = (acc + 0.5).floor().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let mut dst = vec![0u8; dh * dw * 3];
    for (oy, (ymin, ws)) in yw.iter().enumerate() {
        for x in 0..dw {
            for c in 0..3 {
                let mut acc = 0.0f64;
                for (j, &w) in ws.iter().enumerate() {
                    acc += tmp[((ymin + j) * dw + x) * 3 + c] as f64 * w;
                }
                dst[(oy * dw + x) * 3 + c] = (acc + 0.5).floor().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// Expand Gemma4 template image placeholders: each `image_token` id in
/// `ids` becomes [boi, image_token x count_i, eoi] (HF
/// Gemma4Processor.replace_image_token). Returns expanded ids and the
/// start index of each image's placeholder run, in order.
pub fn expand_gemma4_spans(ids: &[u32], boi_id: u32, image_token_id: u32, eoi_id: u32,
                           counts: &[usize]) -> Res<(Vec<u32>, Vec<usize>)> {
    let mut out: Vec<u32> = Vec::with_capacity(ids.len());
    let mut spans = Vec::new();
    let mut next = 0usize;
    for &id in ids {
        if id == image_token_id {
            if next >= counts.len() {
                return Err("more <|image|> placeholders than images".into());
            }
            out.push(boi_id);
            spans.push(out.len());
            out.extend(std::iter::repeat(image_token_id).take(counts[next]));
            out.push(eoi_id);
            next += 1;
        } else {
            out.push(id);
        }
    }
    if next != counts.len() {
        return Err(format!("prompt has {next} image placeholder(s) but {} image(s) were sent", counts.len()));
    }
    Ok((out, spans))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_size_cases() {
        // align 48, min 161280, max 645120 (E2B gemma4v limits).
        let t = |sw: usize, sh: usize| calc_size_preserved_ratio(sw, sh, 48, 161280, 645120);
        // Small square: round48(224)=240; area 57600 < min -> scale up to 432.
        assert_eq!(t(224, 224), (432, 432));
        // Large photo: 3984x3024 -> max-pixel rescale 912x672.
        assert_eq!(t(4000, 3000), (912, 672));
        // Identity-ish mid size already aligned and in range.
        let (w, h) = t(500, 375);
        assert_eq!((w % 48, h % 48), (0, 0));
        assert!(w * h >= 161280 && w * h <= 645120, "{w}x{h}");
        // Extreme aspect: long edge limited after max-pixel rescale.
        let (w, h) = t(10000, 100);
        assert_eq!((w % 48, h % 48), (0, 0));
        assert!(w * h <= 645120 || h == 48, "limit_long_edge: {w}x{h}");
    }

    #[test]
    fn bicubic_identity_and_flat() {
        let src: Vec<u8> = (0..4 * 4 * 3).map(|i| i as u8).collect();
        assert_eq!(resize_bicubic_u8(&src, 4, 4, 4, 4), src);
        // Flat field stays flat under any resize.
        let flat = vec![128u8; 8 * 8 * 3];
        let out = resize_bicubic_u8(&flat, 8, 8, 5, 3);
        assert!(out.iter().all(|&v| v == 128), "flat field not preserved: {:?}", &out[..9]);
    }

    #[test]
    fn rope2d_spot() {
        // hd=64, 1 head, pgx=2: token0 at (0,0) identity; token1 at (1,0)
        // rotates first-half pair i=0 by angle 1.0 (freq 1), second half 0.
        let mut buf = vec![0.0f32; 2 * 64];
        buf[0] = 1.0; buf[16] = 0.0; // pair 0 of token0 first half
        buf[64] = 1.0; buf[64 + 16] = 0.0; // pair 0 of token1 first half
        buf[64 + 32] = 1.0; buf[64 + 48] = 0.0; // pair 0 of token1 second half (pos_y=0)
        rope2d_inplace(&mut buf, 2, 64, 1, 64, 2);
        let (c, s) = (1.0f32.cos(), 1.0f32.sin());
        assert!((buf[64] - c).abs() < 1e-6 && (buf[64 + 16] - s).abs() < 1e-6,
                "token1 pair0 {} {}", buf[64], buf[64 + 16]);
        assert!((buf[64 + 32] - 1.0).abs() < 1e-6 && buf[64 + 48].abs() < 1e-6,
                "token1 second half must be identity at pos_y=0");
        assert!((buf[0] - 1.0).abs() < 1e-6 && buf[16].abs() < 1e-6);
    }

    #[test]
    fn clamp_spot() {
        let c = Clamp { in_min: -2.0, in_max: 3.0, out_min: -1.0, out_max: 1.0 };
        let mut v = vec![-5.0f32, 0.5, 9.0];
        c.clamp_in(&mut v);
        assert_eq!(v, vec![-2.0, 0.5, 3.0]);
        c.clamp_out(&mut v);
        assert_eq!(v, vec![-1.0, 0.5, 1.0]);
        let u = Clamp::unbounded();
        let mut w = vec![-100.0f32, 100.0];
        u.clamp_in(&mut w); u.clamp_out(&mut w);
        assert_eq!(w, vec![-100.0, 100.0]);
    }

    #[test]
    fn expand_spans_basic() {
        // [boi, img x2, eoi] replaces single image_token; counts per image.
        let (ids, spans) = expand_gemma4_spans(&[7, 10, 8, 10, 9], 1, 10, 2, &[2, 3]).unwrap();
        assert_eq!(ids, vec![7, 1, 10, 10, 2, 8, 1, 10, 10, 10, 2, 9]);
        assert_eq!(spans, vec![2, 7]);
        assert!(expand_gemma4_spans(&[10], 1, 10, 2, &[]).is_err());
        assert!(expand_gemma4_spans(&[10], 1, 10, 2, &[1, 1]).is_err());
    }

    /// Gemma4v projector rows vs the llama.cpp mtmd reference dump
    /// (gemma4_dump harness, CPU/NOFA): spot values embedded from
    /// gemma4-dumps-llama/final-embd.bin + full cosine/rms when the dump
    /// exists. Ignored: ~3 s encode + external files.
    /// Measured class (2026-12-30 lane): cos 0.99878, rms 0.0375 vs NOFA;
    /// llama's own FA-vs-NOFA self-distance is cos 0.99937 / rms 0.0271 —
    /// same inherent accumulation-order class (stage dumps match to
    /// ~1e-3 rel through layer 5, drift compounds in late layers with
    /// large activations). No equation deviation.
    #[test]
    #[ignore = "needs mmproj + test image + dumps: run with --ignored"]
    fn projector_rows_match_llama_dump_g4() {
        let mmproj_path = "/home/sk/inference-research/models/mmproj-gemma-4-E2B-it-Q8_0.gguf";
        let img_path = "/home/sk/inference-research/vendor-ref/llama.cpp/tools/mtmd/test-1.jpeg";
        assert!(std::path::Path::new(mmproj_path).exists(), "mmproj missing at {mmproj_path}");
        assert!(std::path::Path::new(img_path).exists(), "test image missing at {img_path}");
        let m = crate::gguf::Model::open(std::path::Path::new(mmproj_path)).unwrap();
        let tower = Gemma4VisionTower::new(&m).unwrap();
        let bytes = std::fs::read(img_path).unwrap();
        let out = tower.encode_image(&bytes).unwrap();
        let dim = tower.proj_dim();
        assert_eq!(out.len() % dim, 0);
        let n_tok = out.len() / dim;
        assert_eq!(n_tok, 130, "test-1.jpeg 624x480 -> 130 soft tokens (llama-verified)");
        // Spot values from the llama NOFA dump (rows 0/last, first 8).
        // Tolerance is the measured accumulation class (row maxdiff 0.048/0.079).
        let row0_ref = [-0.009067f32, 0.689112, 0.292787, -0.524781, -0.211131, 0.759352, -0.142555, 0.311113];
        let rowl_ref = [-0.065271f32, -0.041726, 0.080215, 0.650877, 0.182000, 0.884309, 0.170925, 0.807440];
        for (j, &r) in row0_ref.iter().enumerate() {
            assert!((out[j] - r).abs() < 0.06, "row0[{j}] {} vs llama {r}", out[j]);
        }
        let basel = (n_tok - 1) * dim;
        for (j, &r) in rowl_ref.iter().enumerate() {
            assert!((out[basel + j] - r).abs() < 0.10, "rowL[{j}] {} vs llama {r}", out[basel + j]);
        }
        let dump_path = "/home/sk/inference-research/multimodal-research/gemma4-dumps-llama/final-embd.bin";
        if std::path::Path::new(dump_path).exists() {
            let raw = std::fs::read(dump_path).unwrap();
            let dump = bytemuck_f32(&raw);
            assert_eq!(dump.len(), out.len(), "dump size mismatch: {} vs {}", dump.len(), out.len());
            let (mut dot, mut na, mut nb, mut se) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (a, b) in out.iter().zip(dump.iter()) {
                dot += *a as f64 * *b as f64;
                na += (*a as f64) * (*a as f64);
                nb += (*b as f64) * (*b as f64);
                se += ((*a - *b) as f64).powi(2);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let rms = (se / out.len() as f64).sqrt();
            eprintln!("gemma4v projector vs llama dump: cos={cos:.6} rms={rms:.6}");
            assert!(cos > 0.9985, "cosine {cos} below measured class 0.99878");
            assert!(rms < 0.045, "rms diff {rms} above measured class 0.0375");
        }
    }
}
