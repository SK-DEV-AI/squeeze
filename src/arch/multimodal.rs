//! Multimodal vision base: SigLIP tower + Gemma3 projector (CPU).
//! Equations mirror vendored llama.cpp mtmd (`tools/mtmd/models/siglip.cpp`,
//! `build_vit`/`build_ffn`/`build_attn` in mtmd-graph.cpp, fixed-size
//! preprocessor + Pillow bilinear resize in mtmd-image.cpp):
//! - preprocessing: aspect-preserving bilinear resize (PAD_CEIL onto a black
//!   square canvas, centered), then (px/255 - mean)/std per channel.
//! - patch embed: Conv2D patch_size x patch_size stride patch_size + bias,
//!   + learned position embeddings.
//! - 27 ViT layers: LayerNorm1 -> QKV(+bias) -> MHSA (scale 1/sqrt(d_head),
//!   bidirectional) -> out(+bias) -> residual -> LayerNorm2 ->
//!   GELU(ffn_up+bias) -> ffn_down+bias -> residual; final post LayerNorm.
//!   (`clip.use_gelu` selects ggml's tanh GELU; otherwise GELU-quick.)
//! - projector (GEMMA3): 4x4 average pool over the patch grid (n_merge=4,
//!   hard-coded per mtmd-model.cpp PROJECTOR_TYPE_GEMMA3) -> RMSNorm x
//!   mm_soft_emb_norm_w -> mm_input_projection to the text embedding dim.
//! Output rows replace the <image_soft_token> placeholder embeddings in the
//! text tower verbatim (llama.cpp `build_inp_embd` without the sqrt scale).
//!
//! CPU-only base lane: the CUDA text tower has no embedding-override hook
//! yet, so multimodal requests run on the CPU Gemma decoder.

use crate::arch::qwen2::{do_add_bias, do_matmat, softmax};
use crate::gguf::Model;
use crate::quant;

type Res<T> = Result<T, String>;

/// 2D average-pool factor for PROJECTOR_TYPE_GEMMA3 (mtmd-model.cpp:655).
pub const GEMMA3_N_MERGE: usize = 4;

pub struct VisionTower<'m> {
    m: &'m Model,
    image_size: usize,
    patch: usize,
    embd: usize,
    ff: usize,
    proj_dim: usize,
    n_layer: usize,
    n_head: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    use_gelu: bool,
    patch_w: usize,
    patch_b: usize,
    pos_w: usize,
    post_ln_w: usize,
    post_ln_b: usize,
    soft_norm_w: usize,
    input_proj_w: usize,
    // per-layer tensor indices: (ln1_w, ln1_b, q_w, q_b, k_w, k_b, v_w, v_b,
    // out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b)
    layers: Vec<[usize; 16]>,
}

impl<'m> VisionTower<'m> {
    pub fn new(m: &'m Model) -> Res<Self> {
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("mmproj: missing tensor {name}"))
        };
        let meta_u = |key: &str| -> Res<usize> {
            m.get_u64(key).map(|v| v as usize)
                .ok_or_else(|| format!("mmproj: missing metadata {key}"))
        };
        let projector = m.get_str("clip.projector_type").unwrap_or("");
        if projector != "gemma3" {
            return Err(format!("mmproj: unsupported projector_type {projector:?} (only gemma3 in this lane)"));
        }
        let image_size = meta_u("clip.vision.image_size")?;
        let patch = meta_u("clip.vision.patch_size")?;
        let embd = meta_u("clip.vision.embedding_length")?;
        let ff = meta_u("clip.vision.feed_forward_length")?;
        let proj_dim = meta_u("clip.vision.projection_dim")?;
        let n_layer = meta_u("clip.vision.block_count")?;
        let n_head = meta_u("clip.vision.attention.head_count")?;
        let eps = m.get_f64("clip.vision.attention.layer_norm_epsilon")
            .ok_or("mmproj: missing clip.vision.attention.layer_norm_epsilon")? as f32;
        let mean_arr = m.f32_array("clip.vision.image_mean")
            .ok_or("mmproj: missing clip.vision.image_mean")?;
        let std_arr = m.f32_array("clip.vision.image_std")
            .ok_or("mmproj: missing clip.vision.image_std")?;
        if mean_arr.len() < 3 || std_arr.len() < 3 {
            return Err("mmproj: image_mean/std need 3 elements".into());
        }
        if image_size % patch != 0 || embd % n_head != 0 {
            return Err("mmproj: image_size/patch or embedding/heads not integral".into());
        }
        let grid = image_size / patch;
        if grid % GEMMA3_N_MERGE != 0 {
            return Err("mmproj: patch grid not divisible by pool factor 4".into());
        }
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("v.blk.{i}");
            // GEMMA3 mmproj files store ffn_up/ffn_down swapped (llama.cpp
            // mtmd-model.cpp:1841-1870 swaps when ff_down_w->ne[0]==n_embd).
            // Resolve by shape: the up projection is the one whose innermost
            // dim (input features) equals the vision embedding dim.
            let (fu_w, fu_b, fd_w, fd_b) = (
                idx(&format!("{p}.ffn_up.weight"))?, idx(&format!("{p}.ffn_up.bias"))?,
                idx(&format!("{p}.ffn_down.weight"))?, idx(&format!("{p}.ffn_down.bias"))?);
            let (up_w, up_b, down_w, down_b) =
                if m.tensors()[fd_w].dims[0] as usize == embd {
                    (fd_w, fd_b, fu_w, fu_b)
                } else {
                    (fu_w, fu_b, fd_w, fd_b)
                };
            layers.push([
                idx(&format!("{p}.ln1.weight"))?, idx(&format!("{p}.ln1.bias"))?,
                idx(&format!("{p}.attn_q.weight"))?, idx(&format!("{p}.attn_q.bias"))?,
                idx(&format!("{p}.attn_k.weight"))?, idx(&format!("{p}.attn_k.bias"))?,
                idx(&format!("{p}.attn_v.weight"))?, idx(&format!("{p}.attn_v.bias"))?,
                idx(&format!("{p}.attn_out.weight"))?, idx(&format!("{p}.attn_out.bias"))?,
                idx(&format!("{p}.ln2.weight"))?, idx(&format!("{p}.ln2.bias"))?,
                up_w, up_b, down_w, down_b,
            ]);
        }
        Ok(VisionTower {
            m, image_size, patch, embd, ff, proj_dim, n_layer, n_head, eps,
            mean: [mean_arr[0], mean_arr[1], mean_arr[2]],
            std: [std_arr[0], std_arr[1], std_arr[2]],
            use_gelu: m.get_bool("clip.use_gelu").unwrap_or(false),
            patch_w: idx("v.patch_embd.weight")?,
            patch_b: idx("v.patch_embd.bias")?,
            pos_w: idx("v.position_embd.weight")?,
            post_ln_w: idx("v.post_ln.weight")?,
            post_ln_b: idx("v.post_ln.bias")?,
            soft_norm_w: idx("mm.soft_emb_norm.weight")?,
            input_proj_w: idx("mm.input_projection.weight")?,
            layers,
        })
    }

    /// Number of soft tokens one image produces: (grid/n_merge)^2.
    pub fn n_soft_tokens(&self) -> usize {
        let g = (self.image_size / self.patch) / GEMMA3_N_MERGE;
        g * g
    }

    pub fn proj_dim(&self) -> usize { self.proj_dim }

    fn vec_row(&self, ti: usize, n: usize) -> Res<Vec<f32>> {
        let t = &self.m.tensors()[ti];
        let mut out = vec![0.0f32; n];
        quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut out)
            .map_err(|e| format!("mmproj tensor {}: {e}", t.name))?;
        Ok(out)
    }

    /// Encode one JPEG/PNG image (raw file bytes) to [n_soft_tokens][proj_dim]
    /// f32 rows in text-embedding space.
    pub fn encode_image(&self, bytes: &[u8]) -> Res<Vec<f32>> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("image decode failed: {e}"))?.to_rgb8();
        let (sw, sh) = (img.width() as usize, img.height() as usize);
        let px = preprocess(&img.as_raw(), sw, sh, self.image_size, &self.mean, &self.std);
        let embd = self.embd;
        let ff = self.ff;
        let patch = self.patch;
        let grid = self.image_size / patch;
        let n_tok = grid * grid;

        // ---- patch embedding (conv2d patch x patch, stride patch) + bias + pos ----
        let mut x = vec![0.0f32; n_tok * embd];
        {
            let tw = &self.m.tensors()[self.patch_w];
            if tw.ty != 0 { return Err("mmproj: patch weight must be f32 in this lane".into()); }
            let wbytes = self.m.tensor_bytes(tw);
            let w: &[f32] = bytemuck_f32(wbytes);
            // dims (innermost-first): [kx=patch, ky=patch, ic=3, oc=embd]
            let bias = self.vec_row(self.patch_b, embd)?;
            let pos = self.vec_row(self.pos_w, n_tok * embd)?;
            for py in 0..grid {
                for px_ in 0..grid {
                    let p = py * grid + px_;
                    let dst = &mut x[p * embd..(p + 1) * embd];
                    for o in 0..embd { dst[o] = bias[o] + pos[p * embd + o]; }
                    for c in 0..3 {
                        for dy in 0..patch {
                            let row = (py * patch + dy) * self.image_size + px_ * patch;
                            for dx in 0..patch {
                                let v = px[(row + dx) * 3 + c];
                                if v == 0.0 { continue; }
                                let wbase = (c * patch + dy) * patch + dx;
                                // w layout: index(((o*3 + c)*patch + dy)*patch + dx)
                                for o in 0..embd {
                                    dst[o] += v * w[o * patch * patch * 3 + wbase];
                                }
                            }
                        }
                    }
                }
            }
        }

        let hd = embd / self.n_head;
        let mut h = vec![0.0f32; n_tok * embd];
        let mut q = vec![0.0f32; n_tok * embd];
        let mut k = vec![0.0f32; n_tok * embd];
        let mut v = vec![0.0f32; n_tok * embd];
        let mut attn = vec![0.0f32; n_tok * embd];
        let mut gate = vec![0.0f32; n_tok * ff];
        let mut tmp = vec![0.0f32; n_tok * embd];
        let mut scores = vec![0.0f32; n_tok * n_tok];
        let mut ws = quant::Workspace::new();
        let scale = 1.0 / (hd as f32).sqrt();

        for li in 0..self.n_layer {
            let lt = self.layers[li];
            layernorm_rows(self, lt[0], lt[1], &x, &mut h, n_tok, embd)?;
            do_matmat(self.m, lt[2], &h, n_tok, &mut q, &mut ws)?;
            add_bias_rows(self.m, Some(lt[3]), &mut q, n_tok, embd, &mut ws)?;
            do_matmat(self.m, lt[4], &h, n_tok, &mut k, &mut ws)?;
            add_bias_rows(self.m, Some(lt[5]), &mut k, n_tok, embd, &mut ws)?;
            do_matmat(self.m, lt[6], &h, n_tok, &mut v, &mut ws)?;
            add_bias_rows(self.m, Some(lt[7]), &mut v, n_tok, embd, &mut ws)?;

            // bidirectional MHSA per head via f32 matmat (scores = K Q^T, out = P V)
            let mut kh = vec![0.0f32; n_tok * hd];
            let mut qh = vec![0.0f32; n_tok * hd];
            let mut vh = vec![0.0f32; n_tok * hd];
            let mut vt = vec![0.0f32; hd * n_tok];
            for head in 0..self.n_head {
                let off = head * hd;
                for t in 0..n_tok {
                    kh[t * hd..(t + 1) * hd].copy_from_slice(&k[t * embd + off..t * embd + off + hd]);
                    qh[t * hd..(t + 1) * hd].copy_from_slice(&q[t * embd + off..t * embd + off + hd]);
                    vh[t * hd..(t + 1) * hd].copy_from_slice(&v[t * embd + off..t * embd + off + hd]);
                }
                for s in 0..n_tok {
                    for d in 0..hd { vt[d * n_tok + s] = vh[s * hd + d]; }
                }
                // scores[t][s] = dot(K[s], Q[t]) * scale
                quant::matmat(0, f32_bytes(&kh), n_tok, hd, &qh, n_tok, &mut scores, &mut ws)
                    .map_err(|e| format!("vit attn scores: {e}"))?;
                for row in scores.chunks_exact_mut(n_tok) {
                    for s in row.iter_mut() { *s *= scale; }
                    softmax(row);
                }
                // out[t][d] = sum_s scores[t][s] * V[s][d]
                let mut oh = vec![0.0f32; n_tok * hd];
                quant::matmat(0, f32_bytes(&vt), hd, n_tok, &scores, n_tok, &mut oh, &mut ws)
                    .map_err(|e| format!("vit attn pv: {e}"))?;
                for t in 0..n_tok {
                    attn[t * embd + off..t * embd + off + hd]
                        .copy_from_slice(&oh[t * hd..(t + 1) * hd]);
                }
            }
            do_matmat(self.m, lt[8], &attn, n_tok, &mut tmp, &mut ws)?;
            add_bias_rows(self.m, Some(lt[9]), &mut tmp, n_tok, embd, &mut ws)?;
            for i in 0..x.len() { x[i] += tmp[i]; }

            layernorm_rows(self, lt[10], lt[11], &x, &mut h, n_tok, embd)?;
            do_matmat(self.m, lt[12], &h, n_tok, &mut gate, &mut ws)?;
            add_bias_rows(self.m, Some(lt[13]), &mut gate, n_tok, ff, &mut ws)?;
            for val in gate.iter_mut() {
                *val = if self.use_gelu { gelu_tanh(*val) } else { gelu_quick(*val) };
            }
            do_matmat(self.m, lt[14], &gate, n_tok, &mut tmp, &mut ws)?;
            add_bias_rows(self.m, Some(lt[15]), &mut tmp, n_tok, embd, &mut ws)?;
            for i in 0..x.len() { x[i] += tmp[i]; }
        }

        layernorm_rows(self, self.post_ln_w, self.post_ln_b, &x, &mut h, n_tok, embd)?;
        x = h;

        // ---- projector: 4x4 avg pool -> RMSNorm x soft_emb_norm_w -> input proj ----
        let merge = GEMMA3_N_MERGE;
        let og = grid / merge;
        let n_out = og * og;
        let mut pooled = vec![0.0f32; n_out * embd];
        for oy in 0..og {
            for ox in 0..og {
                let o = oy * og + ox;
                for dy in 0..merge {
                    for dx in 0..merge {
                        let p = (oy * merge + dy) * grid + (ox * merge + dx);
                        for j in 0..embd {
                            pooled[o * embd + j] += x[p * embd + j];
                        }
                    }
                }
                let inv = 1.0 / (merge * merge) as f32;
                for j in 0..embd { pooled[o * embd + j] *= inv; }
            }
        }
        let w = self.vec_row(self.soft_norm_w, embd)?;
        for tok in pooled.chunks_exact_mut(embd) {
            let ms = tok.iter().map(|v| v * v).sum::<f32>() / embd as f32;
            let r = 1.0 / (ms + self.eps).sqrt();
            for (j, v) in tok.iter_mut().enumerate() { *v = *v * r * w[j]; }
        }
        // mm.input_projection.weight is stored [proj_dim, embd] (out-major);
        // siglip.cpp transposes before mul_mat. Transpose once to [r][c].
        let pdim = self.proj_dim;
        let tw = &self.m.tensors()[self.input_proj_w];
        if tw.dims[0] as usize != pdim || tw.dims[1] as usize != embd {
            return Err(format!("mmproj: input_projection dims {:?}, want [{pdim}, {embd}]",
                               &tw.dims[..tw.n_dims as usize]));
        }
        let wflat = self.vec_row(self.input_proj_w, pdim * embd)?;
        let mut wt = vec![0.0f32; pdim * embd];
        for c in 0..embd {
            for r in 0..pdim { wt[r * embd + c] = wflat[c * pdim + r]; }
        }
        let mut out = vec![0.0f32; n_out * pdim];
        for t in 0..n_out {
            let invec = &pooled[t * embd..(t + 1) * embd];
            for r in 0..pdim {
                let wrow = &wt[r * embd..(r + 1) * embd];
                out[t * pdim + r] = invec.iter().zip(wrow.iter()).map(|(a, b)| a * b).sum();
            }
        }
        let _ = &mut ws;
        if std::env::var_os("SQUEEZE_VISION_DEBUG").is_some() {
            for r in [0usize, 1, 128, n_out - 1] {
                let row = &out[r * pdim..(r + 1) * pdim];
                let mean = row.iter().sum::<f32>() / pdim as f32;
                let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / pdim as f32;
                eprintln!("vision row {r}: mean={mean:.5} std={:.5} first3={:?}",
                    var.sqrt(), &row[..3]);
            }
        }
        Ok(out)
    }
}

fn bytemuck_f32(b: &[u8]) -> &[f32] {
    // SAFETY: GGUF f32 tensor bytes are 4-byte aligned in the mmap (tensor
    // offsets are alignment multiples) and the byte length is a multiple of 4.
    debug_assert_eq!(b.len() % 4, 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding; the byte view covers exactly the elements.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn layernorm_rows(t: &VisionTower, wi: usize, bi: usize, x: &[f32], dst: &mut [f32],
                  n_tok: usize, embd: usize) -> Res<()> {
    let w = t.vec_row(wi, embd)?;
    let b = t.vec_row(bi, embd)?;
    for tok in 0..n_tok {
        let row = &x[tok * embd..(tok + 1) * embd];
        let mean = row.iter().sum::<f32>() / embd as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / embd as f32;
        let r = 1.0 / (var + t.eps).sqrt();
        let out = &mut dst[tok * embd..(tok + 1) * embd];
        for j in 0..embd { out[j] = (row[j] - mean) * r * w[j] + b[j]; }
    }
    Ok(())
}

fn add_bias_rows(m: &Model, ti: Option<usize>, dst: &mut [f32], n_tok: usize, row: usize,
                 ws: &mut quant::Workspace) -> Res<()> {
    let Some(ti) = ti else { return Ok(()) };
    for tok in 0..n_tok {
        do_add_bias(m, Some(ti), &mut dst[tok * row..(tok + 1) * row], &mut ws.scratch)?;
    }
    Ok(())
}

/// ggml_gelu (tanh approximation, ggml-cpu vec.h ggml_gelu_f32).
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * x * (1.0 + 0.044715 * x * x)).tanh())
}
/// ggml_gelu_quick_f32.
fn gelu_quick(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

/// Pillow-compatible separable bilinear resize (float64 weights; llama.cpp's
/// fixed-point variant differs by at most rounding, noted in the lane report).
/// Returns RGB8 [dw][dh] row-major.
fn resize_bilinear_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    fn axis_weights(in_n: usize, out_n: usize) -> Vec<(usize, Vec<f64>)> {
        let scale = in_n as f64 / out_n as f64;
        let filterscale = scale.max(1.0);
        let support = filterscale;
        let mut out = Vec::with_capacity(out_n);
        for i in 0..out_n {
            let center = (i as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i32).max(0) as usize;
            let xmax = (((center + support + 0.5) as i32).max(0) as usize).min(in_n);
            let mut ws = Vec::with_capacity(xmax - xmin);
            let mut sum = 0.0f64;
            for x in xmin..xmax {
                let d = ((x as f64 - center + 0.5) / filterscale).abs();
                let w = if d < 1.0 { 1.0 - d } else { 0.0 };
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
    // horizontal pass: [sh][dw] u8 (Pillow rounds between passes)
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

/// mtmd fixed-size preprocessing for Gemma3: PAD_CEIL aspect-preserving resize
/// onto a black square canvas (centered), channel normalize. Returns f32 RGB
/// packed [size*size*3].
fn preprocess(rgb: &[u8], sw: usize, sh: usize, size: usize,
              mean: &[f32; 3], std: &[f32; 3]) -> Vec<f32> {
    let scale = (size as f32 / sw as f32).min(size as f32 / sh as f32);
    let new_w = ((sw as f32 * scale).ceil() as usize).min(size).max(1);
    let new_h = ((sh as f32 * scale).ceil() as usize).min(size).max(1);
    let resized = resize_bilinear_u8(rgb, sw, sh, new_w, new_h);
    let off_x = (size - new_w) / 2;
    let off_y = (size - new_h) / 2;
    let mut out = vec![0.0f32; size * size * 3];
    // pad pixels are 0 u8 -> normalized -mean/std
    for i in 0..size * size {
        for c in 0..3 { out[i * 3 + c] = (0.0f32 - mean[c]) / std[c]; }
    }
    for y in 0..new_h {
        for x in 0..new_w {
            let d = ((off_y + y) * size + (off_x + x)) * 3;
            let s = (y * new_w + x) * 3;
            for c in 0..3 {
                out[d + c] = (resized[s + c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
    out
}

/// Expand `<start_of_image> <end_of_image>` marker pairs in a tokenized prompt
/// with `n_per_image` placeholder ids between them (the caller overrides
/// those positions' embeddings with projector output). Returns the expanded
/// ids and the start index of each image's placeholder run, in order.
pub fn expand_image_spans(ids: &[u32], start_id: u32, end_id: u32, placeholder: u32,
                          n_per_image: usize) -> Res<(Vec<u32>, Vec<usize>)> {
    if ids.iter().filter(|&&id| id == start_id).count()
        != ids.iter().filter(|&&id| id == end_id).count() {
        return Err("unbalanced <start_of_image>/<end_of_image> markers".into());
    }
    let mut out: Vec<u32> = Vec::with_capacity(ids.len());
    let mut spans = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == start_id {
            if i + 1 >= ids.len() || ids[i + 1] != end_id {
                return Err("<start_of_image> not immediately followed by <end_of_image>".into());
            }
            out.push(start_id);
            spans.push(out.len());
            out.extend(std::iter::repeat(placeholder).take(n_per_image));
            out.push(end_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    Ok((out, spans))
}

/// Minimal strict base64 decoder (std has none; data-URI image payloads).
pub fn decode_base64(s: &str) -> Res<Vec<u8>> {
    fn val(c: u8) -> Res<u32> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            b'=' => Ok(0),
            _ => Err("invalid base64 character".into()),
        }
    }
    let b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    if b.len() % 4 != 0 { return Err("base64 length not a multiple of 4".into()); }
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for chunk in b.chunks(4) {
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        if pad > 2 { return Err("bad base64 padding".into()); }
        let n = (val(chunk[0])? << 18) | (val(chunk[1])? << 12) | (val(chunk[2])? << 6) | val(chunk[3])?;
        out.push((n >> 16) as u8);
        if pad < 2 { out.push((n >> 8) as u8); }
        if pad < 1 { out.push(n as u8); }
    }
    Ok(out)
}

/// Decode a `data:<mime>;base64,<payload>` URI to raw bytes. Remote URLs are
/// rejected loudly (this server never fetches the network on a client's word).
pub fn decode_data_uri(url: &str) -> Res<Vec<u8>> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("only data: URIs supported for image_url (remote fetch refused)".into());
    };
    let Some((_, payload)) = rest.split_once(",") else {
        return Err("malformed data URI".into());
    };
    if !rest[..rest.len() - payload.len() - 1].contains(";base64") {
        return Err("only base64 data URIs supported".into());
    }
    decode_base64(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base64_roundtrip() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("aGVsbG8").is_err(), true);
        assert_eq!(decode_base64("AAEC").unwrap(), vec![0u8, 1, 2]);
        assert_eq!(decode_data_uri("data:image/png;base64,aGVsbG8=").unwrap(), b"hello");
        assert!(decode_data_uri("https://example.com/x.png").is_err());
    }
    #[test]
    fn expand_spans_basic() {
        let (ids, spans) = expand_image_spans(&[1, 10, 11, 2], 10, 11, 99, 3).unwrap();
        assert_eq!(ids, vec![1, 10, 99, 99, 99, 11, 2]);
        assert_eq!(spans, vec![2]);
        assert!(expand_image_spans(&[10, 2], 10, 11, 99, 3).is_err());
    }
    #[test]
    fn gelu_spot() {
        assert!(gelu_tanh(0.0).abs() < 1e-7);
        // tanh-approx gelu(1) ~= 0.8413 (ggml_gelu parity)
        assert!((gelu_tanh(1.0) - 0.8413447).abs() < 2e-3, "{}", gelu_tanh(1.0));
        assert!((gelu_quick(1.0) - 0.8458).abs() < 2e-3, "{}", gelu_quick(1.0));
    }
    #[test]
    fn resize_identity_and_downscale() {
        let src: Vec<u8> = (0..4 * 4 * 3).map(|i| i as u8).collect();
        assert_eq!(resize_bilinear_u8(&src, 4, 4, 4, 4), src);
        let out = resize_bilinear_u8(&src, 4, 4, 2, 2);
        assert_eq!(out.len(), 2 * 2 * 3);
    }
}
