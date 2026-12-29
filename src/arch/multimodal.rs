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

use crate::arch::qwen2::do_matmat;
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
    // Small vectors (LN weights/biases, matmul biases) dequantized ONCE at
    // load (speed lane: previously re-dequantized per layer-call/per token).
    small: Vec<LayerSmall>,
    post_ln_w_v: Vec<f32>,
    post_ln_b_v: Vec<f32>,
    patch_bias_v: Vec<f32>,
    soft_norm_w_v: Vec<f32>,
    // Patch-embed weight repacked [oc][ic*patch*patch] for one GEMM.
    patch_gemm_w: Vec<f32>,
}

struct LayerSmall {
    ln1w: Vec<f32>, ln1b: Vec<f32>,
    qb: Vec<f32>, kb: Vec<f32>, vb: Vec<f32>, ob: Vec<f32>,
    ln2w: Vec<f32>, ln2b: Vec<f32>,
    ub: Vec<f32>, db: Vec<f32>,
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
        let tower = VisionTower {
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
            small: Vec::new(),
            post_ln_w_v: Vec::new(),
            post_ln_b_v: Vec::new(),
            patch_bias_v: Vec::new(),
            soft_norm_w_v: Vec::new(),
            patch_gemm_w: Vec::new(),
        };
        // Dequantize small vectors once; repack patch weight for GEMM.
        let mut small = Vec::with_capacity(n_layer);
        for lt in &tower.layers {
            small.push(LayerSmall {
                ln1w: tower.vec_row(lt[0], embd)?, ln1b: tower.vec_row(lt[1], embd)?,
                qb: tower.vec_row(lt[3], embd)?, kb: tower.vec_row(lt[5], embd)?,
                vb: tower.vec_row(lt[7], embd)?, ob: tower.vec_row(lt[9], embd)?,
                ln2w: tower.vec_row(lt[10], embd)?, ln2b: tower.vec_row(lt[11], embd)?,
                ub: tower.vec_row(lt[13], ff)?, db: tower.vec_row(lt[15], embd)?,
            });
        }
        let patch_gemm_w = {
            let tw = &m.tensors()[tower.patch_w];
            if tw.ty != 0 { return Err("mmproj: patch weight must be f32 in this lane".into()); }
            let w = bytemuck_f32(m.tensor_bytes(tw));
            let kk = 3 * patch * patch;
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
        Ok(VisionTower {
            small,
            post_ln_w_v: tower.vec_row(tower.post_ln_w, embd)?,
            post_ln_b_v: tower.vec_row(tower.post_ln_b, embd)?,
            patch_bias_v: tower.vec_row(tower.patch_b, embd)?,
            soft_norm_w_v: tower.vec_row(tower.soft_norm_w, embd)?,
            patch_gemm_w,
            ..tower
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
        let prof = std::env::var_os("SQUEEZE_VISION_PROFILE").is_some();
        let t_all = std::time::Instant::now();
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("image decode failed: {e}"))?.to_rgb8();
        let (sw, sh) = (img.width() as usize, img.height() as usize);
        let px = preprocess(&img.as_raw(), sw, sh, self.image_size, &self.mean, &self.std);
        if prof {
            eprintln!("vision profile: decode+preprocess {:.3}s", t_all.elapsed().as_secs_f64());
        }
        if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
            let _ = dump_f32(&format!("{dir}/canvas.bin"), &px);
        }
        let t_patch = std::time::Instant::now();
        let embd = self.embd;
        let ff = self.ff;
        let patch = self.patch;
        let grid = self.image_size / patch;
        let n_tok = grid * grid;

        // ---- patch embedding as one GEMM (non-overlapping patches = im2col
        // is a pure copy) + bias + position embeddings ----
        let mut x = vec![0.0f32; n_tok * embd];
        {
            let kk = 3 * patch * patch;
            let mut cols = vec![0.0f32; n_tok * kk];
            for py in 0..grid {
                for px_ in 0..grid {
                    let p = py * grid + px_;
                    for c in 0..3 {
                        for dy in 0..patch {
                            let src = ((py * patch + dy) * self.image_size + px_ * patch) * 3 + c;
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
            let pos = self.vec_row(self.pos_w, n_tok * embd)?;
            for p in 0..n_tok {
                let dst = &mut x[p * embd..(p + 1) * embd];
                let pb = &pos[p * embd..(p + 1) * embd];
                for o in 0..embd { dst[o] += self.patch_bias_v[o] + pb[o]; }
            }
        }

        if prof {
            eprintln!("vision profile: patch-embed {:.3}s", t_patch.elapsed().as_secs_f64());
        }
        if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
            let _ = dump_f32(&format!("{dir}/patch.bin"), &x);
        }
        let t_vit = std::time::Instant::now();
        let hd = embd / self.n_head;
        let mut h = vec![0.0f32; n_tok * embd];
        let mut q = vec![0.0f32; n_tok * embd];
        let mut k = vec![0.0f32; n_tok * embd];
        let mut v = vec![0.0f32; n_tok * embd];
        let mut attn = vec![0.0f32; n_tok * embd];
        let mut gate = vec![0.0f32; n_tok * ff];
        let mut tmp = vec![0.0f32; n_tok * embd];
        let mut ws = quant::Workspace::new();
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut prof_attn, mut prof_ffn) = (0.0f64, 0.0f64);
        let (mut prof_ln, mut prof_gemm, mut prof_gelu) = (0.0f64, 0.0f64, 0.0f64);

        for li in 0..self.n_layer {
            let lt = self.layers[li];
            let sm = &self.small[li];
            let t_ln = std::time::Instant::now();
            layernorm_rows(&x, &mut h, &sm.ln1w, &sm.ln1b, self.eps, n_tok, embd);
            if prof { prof_ln += t_ln.elapsed().as_secs_f64(); }
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/ln1-0.bin"), &h.clone());
                }
            }
            let t_g = std::time::Instant::now();
            do_matmat(self.m, lt[2], &h, n_tok, &mut q, &mut ws)?;
            add_bias_rows(&mut q, &sm.qb, n_tok, embd);
            do_matmat(self.m, lt[4], &h, n_tok, &mut k, &mut ws)?;
            add_bias_rows(&mut k, &sm.kb, n_tok, embd);
            do_matmat(self.m, lt[6], &h, n_tok, &mut v, &mut ws)?;
            add_bias_rows(&mut v, &sm.vb, n_tok, embd);
            if prof { prof_gemm += t_g.elapsed().as_secs_f64(); }
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/Qcur-0.bin"), &q.clone());
                    let _ = dump_f32(&format!("{dir}/Kcur-0.bin"), &k.clone());
                    let _ = dump_f32(&format!("{dir}/Vcur-0.bin"), &v.clone());
                }
            }

            // Bidirectional MHSA: blocked online-softmax attention, parallel
            // over (head, query-block) jobs (speed lane; was per-head f32
            // matmat with full [4096x4096] scores + per-head allocations).
            let t_attn = std::time::Instant::now();
            attn_all_heads(&q, &k, &v, &mut attn, n_tok, embd, self.n_head, hd, scale);
            if prof { prof_attn += t_attn.elapsed().as_secs_f64(); }
            let t_g = std::time::Instant::now();
            do_matmat(self.m, lt[8], &attn, n_tok, &mut tmp, &mut ws)?;
            add_bias_rows(&mut tmp, &sm.ob, n_tok, embd);
            if prof { prof_gemm += t_g.elapsed().as_secs_f64(); }
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/attn_out-0.bin"), &tmp.clone());
                }
            }
            for i in 0..x.len() { x[i] += tmp[i]; }

            let t_ffn = std::time::Instant::now();
            let t_ln = std::time::Instant::now();
            layernorm_rows(&x, &mut h, &sm.ln2w, &sm.ln2b, self.eps, n_tok, embd);
            if prof { prof_ln += t_ln.elapsed().as_secs_f64(); }
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/ln2-0.bin"), &h.clone());
                }
            }
            let t_g = std::time::Instant::now();
            do_matmat(self.m, lt[12], &h, n_tok, &mut gate, &mut ws)?;
            add_bias_rows(&mut gate, &sm.ub, n_tok, ff);
            if prof { prof_gemm += t_g.elapsed().as_secs_f64(); }
            let gelu_table = self.use_gelu && gelu_table_enabled();
            let t_gl = std::time::Instant::now();
            if gelu_table {
                for val in gate.iter_mut() { *val = gelu_fp16_table(*val); }
            } else if self.use_gelu {
                gelu_slice(&mut gate);
            } else {
                for val in gate.iter_mut() { *val = gelu_quick(*val); }
            }
            if prof { prof_gelu += t_gl.elapsed().as_secs_f64(); }
            let t_g = std::time::Instant::now();
            do_matmat(self.m, lt[14], &gate, n_tok, &mut tmp, &mut ws)?;
            add_bias_rows(&mut tmp, &sm.db, n_tok, embd);
            if prof { prof_gemm += t_g.elapsed().as_secs_f64(); }
            if prof { prof_ffn += t_ffn.elapsed().as_secs_f64(); }
            if li == 0 {
                if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                    let _ = dump_f32(&format!("{dir}/ffn_out-0.bin"), &tmp.clone());
                }
            }
            for i in 0..x.len() { x[i] += tmp[i]; }
            if let Ok(list) = std::env::var("SQUEEZE_VISION_DUMP_LAYERS") {
                if list.split(',').any(|s| s.trim() == li.to_string()) {
                    if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
                        let _ = dump_f32(&format!("{dir}/layer_out-{li}.bin"), &x);
                    }
                }
            }
        }

        if prof {
            eprintln!("vision profile: vit-layers {:.3}s ({} layers; attn {:.3}s, ffn+ln2 {:.3}s, ln {:.3}s, gemm {:.3}s, gelu {:.3}s)",
                t_vit.elapsed().as_secs_f64(), self.n_layer, prof_attn, prof_ffn, prof_ln, prof_gemm, prof_gelu);
        }
        let t_proj = std::time::Instant::now();
        layernorm_rows(&x, &mut h, &self.post_ln_w_v, &self.post_ln_b_v, self.eps, n_tok, embd);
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
        if let Ok(dir) = std::env::var("SQUEEZE_VISION_DUMP_STAGES") {
            let _ = dump_f32(&format!("{dir}/pooled-raw.bin"), &pooled);
        }
        let w = &self.soft_norm_w_v;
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
        if prof {
            eprintln!("vision profile: projector {:.3}s; total {:.3}s",
                t_proj.elapsed().as_secs_f64(), t_all.elapsed().as_secs_f64());
        }
        if let Ok(path) = std::env::var("SQUEEZE_VISION_DUMP") {
            let _ = dump_f32(&path, &out);
        }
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

fn dump_f32(path: &str, v: &[f32]) -> Res<()> {
    std::fs::write(path, f32_bytes(v)).map_err(|e| format!("dump {path}: {e}"))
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

/// 8-lane partial sums (deterministic; FP addition is not reassociated by
/// the compiler, so explicit partials are also the fast sequential form).
fn sum8(row: &[f32]) -> f32 {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut chunks = row.chunks_exact(8);
    for c in &mut chunks {
        a0 += c[0]; a1 += c[1]; a2 += c[2]; a3 += c[3];
        a4 += c[4]; a5 += c[5]; a6 += c[6]; a7 += c[7];
    }
    let mut s = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for &v in chunks.remainder() { s += v; }
    s
}

fn layernorm_rows(x: &[f32], dst: &mut [f32], w: &[f32], b: &[f32], eps: f32,
                  n_tok: usize, embd: usize) {
    for tok in 0..n_tok {
        let row = &x[tok * embd..(tok + 1) * embd];
        let mean = sum8(row) / embd as f32;
        let mut v0 = 0.0f32; let mut v1 = 0.0f32; let mut v2 = 0.0f32; let mut v3 = 0.0f32;
        let mut v4 = 0.0f32; let mut v5 = 0.0f32; let mut v6 = 0.0f32; let mut v7 = 0.0f32;
        let mut chunks = row.chunks_exact(8);
        for c in &mut chunks {
            let d0 = c[0] - mean; let d1 = c[1] - mean; let d2 = c[2] - mean; let d3 = c[3] - mean;
            let d4 = c[4] - mean; let d5 = c[5] - mean; let d6 = c[6] - mean; let d7 = c[7] - mean;
            v0 += d0 * d0; v1 += d1 * d1; v2 += d2 * d2; v3 += d3 * d3;
            v4 += d4 * d4; v5 += d5 * d5; v6 += d6 * d6; v7 += d7 * d7;
        }
        let mut var = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        for &v in chunks.remainder() { let d = v - mean; var += d * d; }
        var /= embd as f32;
        let r = 1.0 / (var + eps).sqrt();
        let out = &mut dst[tok * embd..(tok + 1) * embd];
        for j in 0..embd { out[j] = (row[j] - mean) * r * w[j] + b[j]; }
    }
}

fn add_bias_rows(dst: &mut [f32], bias: &[f32], n_tok: usize, row: usize) {
    debug_assert_eq!(bias.len(), row);
    for tok in 0..n_tok {
        let d = &mut dst[tok * row..(tok + 1) * row];
        for (dv, bv) in d.iter_mut().zip(bias.iter()) { *dv += bv; }
    }
}

/// Dot product with 8 partial accumulators (hd-sized slices).
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        s0 += x[0] * y[0]; s1 += x[1] * y[1]; s2 += x[2] * y[2]; s3 += x[3] * y[3];
        s4 += x[4] * y[4]; s5 += x[5] * y[5]; s6 += x[6] * y[6]; s7 += x[7] * y[7];
    }
    let mut s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (x, y) in ca.remainder().iter().zip(cb.remainder().iter()) { s += x * y; }
    s
}

/// Bidirectional MHSA for all heads: blocked online softmax over query
/// blocks of 64, jobs = (head, qblock) pulled from an atomic counter by
/// scoped threads. `attn` rows are written disjointly per job (raw pointer,
/// same pattern as quant::matmat pool jobs).
fn attn_all_heads(q: &[f32], k: &[f32], v: &[f32], attn: &mut [f32],
                  n_tok: usize, embd: usize, n_head: usize, hd: usize, scale: f32) {
    const QB: usize = 64;
    const SB: usize = 512;
    let n_qb = n_tok.div_ceil(QB);
    let n_jobs = n_head * n_qb;
    let n_threads = crate::pool::prefill_threads().min(n_jobs).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out_ptr = attn.as_mut_ptr() as usize;
    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let next = &next;
            scope.spawn(move || {
                let mut scores = vec![0.0f32; QB * SB];
                let mut acc = vec![0.0f32; QB * hd];
                let mut m = [0.0f32; QB];
                let mut l = [0.0f32; QB];
                loop {
                    let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if job >= n_jobs { break; }
                    let head = job / n_qb;
                    let q0 = (job % n_qb) * QB;
                    let qb_len = QB.min(n_tok - q0);
                    let off = head * hd;
                    for qi in 0..qb_len { m[qi] = f32::NEG_INFINITY; l[qi] = 0.0; }
                    acc[..qb_len * hd].fill(0.0);
                    let out_base = out_ptr as *mut f32;
                    let kk = &k[(0)..n_tok * embd];
                    let vv = &v[(0)..n_tok * embd];
                    let qq = &q[(0)..n_tok * embd];
                    let mut s0 = 0;
                    while s0 < n_tok {
                        let sb_len = SB.min(n_tok - s0);
                        for si in 0..sb_len {
                            let krow = &kk[(s0 + si) * embd + off..(s0 + si) * embd + off + hd];
                            for qi in 0..qb_len {
                                let qrow = &qq[(q0 + qi) * embd + off..(q0 + qi) * embd + off + hd];
                                scores[qi * SB + si] = dot8(qrow, krow) * scale;
                            }
                        }
                        for qi in 0..qb_len {
                            let m_old = m[qi];
                            let mut m_new = m_old;
                            for si in 0..sb_len {
                                let s = scores[qi * SB + si];
                                if s > m_new { m_new = s; }
                            }
                            let rescale = if m_old == f32::NEG_INFINITY { 0.0 } else { exp_approx(m_old - m_new) };
                            if rescale != 1.0 {
                                for av in &mut acc[qi * hd..(qi + 1) * hd] { *av *= rescale; }
                                l[qi] *= rescale;
                            }
                            m[qi] = m_new;
                            let arow = &mut acc[qi * hd..(qi + 1) * hd];
                            let srow = &mut scores[qi * SB..qi * SB + sb_len];
                            for sv in srow.iter_mut() { *sv -= m_new; }
                            exp_slice(srow);
                            let mut lsum = l[qi];
                            for si in 0..sb_len {
                                let p = srow[si];
                                lsum += p;
                                let vrow = &vv[(s0 + si) * embd + off..(s0 + si) * embd + off + hd];
                                for d in 0..hd { arow[d] += p * vrow[d]; }
                            }
                            l[qi] = lsum;
                        }
                        s0 += SB;
                    }
                    for qi in 0..qb_len {
                        let inv = 1.0 / l[qi];
                        let dst = unsafe { std::slice::from_raw_parts_mut(
                            out_base.add((q0 + qi) * embd + off), hd) };
                        let arow = &acc[qi * hd..(qi + 1) * hd];
                        for d in 0..hd { dst[d] = arow[d] * inv; }
                    }
                }
            });
        }
    });
}

/// ggml_gelu (tanh approximation, ggml-cpu vec.h ggml_gelu_f32).
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * x * (1.0 + 0.044715 * x * x)).tanh())
}
/// ggml_gelu_quick_f32.
fn gelu_quick(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

/// Fast exp for the vision softmax/GELU paths (speed lane): range reduction
/// k = round(x*log2e), exp(r) by degree-7 Taylor on |r| <= 0.347 (err ~5e-9),
/// scaled by 2^k via bit construction; x clamped to [-87, 87]. AVX2+FMA
/// kernel processes 8-wide; scalar fallback identical math. Measured class
/// vs libm expf: ~1e-6 rel — final-row cosine vs baseline is the gate.
fn exp_approx(x: f32) -> f32 {
    let x = x.clamp(-87.0, 87.0);
    let k = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - k * std::f32::consts::LN_2;
    exp_approx_r(r) * f32::from_bits(((k as i32 + 127) << 23) as u32)
}

fn exp_approx_r(r: f32) -> f32 {
    // Horner, degree 7 Taylor (1 + r + r^2/2! + ... + r^7/7!)
    let mut y = 1.0f32 / 5040.0;
    y = y * r + 1.0 / 720.0;
    y = y * r + 1.0 / 120.0;
    y = y * r + 1.0 / 24.0;
    y = y * r + 1.0 / 6.0;
    y = y * r + 0.5;
    y = y * r + 1.0;
    y * r + 1.0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_slice_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let half = _mm256_set1_ps(0.5);
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let c7 = _mm256_set1_ps(1.0 / 5040.0);
    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);
    let bias127 = _mm256_set1_epi32(127);
    let (chunks, rem) = v.split_at_mut(v.len() - v.len() % 8);
    for chunk in chunks.chunks_exact_mut(8) {
        let mut x = _mm256_loadu_ps(chunk.as_ptr());
        x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
        let k = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, half));
        let r = _mm256_fnmadd_ps(k, ln2, x);
        let mut y = c7;
        y = _mm256_fmadd_ps(y, r, c6);
        y = _mm256_fmadd_ps(y, r, c5);
        y = _mm256_fmadd_ps(y, r, c4);
        y = _mm256_fmadd_ps(y, r, c3);
        y = _mm256_fmadd_ps(y, r, c2);
        y = _mm256_fmadd_ps(y, r, c1);
        y = _mm256_fmadd_ps(y, r, c1);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvtps_epi32(k), bias127), 23));
        y = _mm256_mul_ps(y, pow2);
        _mm256_storeu_ps(chunk.as_mut_ptr(), y);
    }
    for x in rem.iter_mut() { *x = exp_approx(*x); }
}

/// In-place approximate exp over a slice (AVX2 when available).
fn exp_slice(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { exp_slice_avx2(v) };
            return;
        }
    }
    for x in v.iter_mut() { *x = exp_approx(*x); }
}

/// In-place tanh-approx GELU over a slice, vectorized exp path:
/// gelu(x) = 0.5x(1 + tanh(z)), z = 0.79788456x(1 + 0.044715x^2),
/// tanh(z) = 1 - 2/(exp(2z) + 1) for z in [-10, 10], saturated outside
/// (matches gelu_tanh to ~1e-6 rel; scalar reference stays for tests).
fn gelu_slice(v: &mut [f32]) {
    let mut scratch = vec![0.0f32; v.len().min(8192)];
    for chunk in v.chunks_mut(8192) {
        let s = &mut scratch[..chunk.len()];
        for (si, xi) in s.iter_mut().zip(chunk.iter()) {
            let z = 0.79788456 * xi * (1.0 + 0.044715 * xi * xi);
            *si = (2.0 * z).clamp(-20.0, 20.0);
        }
        exp_slice(s);
        for (xi, ei) in chunk.iter_mut().zip(s.iter()) {
            let th = 1.0 - 2.0 / (ei + 1.0);
            *xi = 0.5 * *xi * (1.0 + th);
        }
    }
}

/// ggml CPU GELU is f16-table quantized (GGML_GELU_FP16 hard-defined,
/// ggml-cpu/vec.h:46; table filled at ggml-cpu.c:4092 as
/// f16(gelu_tanh(f32(pattern))): y = f16(gelu_tanh(f16(x))) with the
/// [-10, 10] clamps from ggml_vec_gelu_f32. Parity fix candidate: this is
/// llama.cpp's own accepted approximation (measured: ~0.5% embedding rms
/// vs exact formula after 27 layers). Escape hatch SQUEEZE_VISION_GELU_TABLE=0.
fn gelu_table_enabled() -> bool {
    // Default OFF (exact formula): measured 2026-12-28 — table variant moved
    // final rows only 0.0027 rms and did NOT reduce distance to llama
    // (0.0087 vs 0.0083 rms vs llama-NOFA). Kept as opt-in for experiments.
    std::env::var("SQUEEZE_VISION_GELU_TABLE").map(|v| v != "0").unwrap_or(false)
}

fn gelu_fp16_table(x: f32) -> f32 {
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x
    } else {
        let xi = quant::f16_to_f32(quant::f32_to_f16_bits(x));
        quant::f16_to_f32(quant::f32_to_f16_bits(gelu_tanh(xi)))
    }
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
    fn exp_approx_accuracy() {
        for &x in &[-40.0f32, -10.0, -3.0, -1.0, -0.1, 0.0, 0.1, 0.9, 3.0, 10.0, 40.0] {
            let a = exp_approx(x);
            let e = x.exp();
            let rel = (a - e).abs() / e.max(1e-30);
            assert!(rel < 1e-5, "exp_approx({x})={a} vs {e} rel={rel}");
        }
        let mut v: Vec<f32> = (-20..20).map(|i| i as f32 * 0.77).collect();
        let orig = v.clone();
        exp_slice(&mut v);
        for (a, &x) in v.iter().zip(orig.iter()) {
            let e = x.exp();
            assert!((a - e).abs() / e < 1e-5, "exp_slice({x})={a} vs {e}");
        }
        let mut g: Vec<f32> = (-30..30).map(|i| i as f32 * 0.43).collect();
        let orig = g.clone();
        gelu_slice(&mut g);
        for (a, &x) in g.iter().zip(orig.iter()) {
            let e = gelu_tanh(x);
            let tol = 1e-4 * (1.0 + e.abs());
            assert!((a - e).abs() < tol, "gelu_slice({x})={a} vs {e}");
        }
    }
    #[test]
    fn resize_identity_and_downscale() {
        let src: Vec<u8> = (0..4 * 4 * 3).map(|i| i as u8).collect();
        assert_eq!(resize_bilinear_u8(&src, 4, 4, 4, 4), src);
        let out = resize_bilinear_u8(&src, 4, 4, 2, 2);
        assert_eq!(out.len(), 2 * 2 * 3);
    }
}
