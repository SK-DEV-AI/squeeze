//! CUDA (SM86) qwen3moe forward: equations mirror `arch::qwen3moe` CPU
//! exactly (dense attention + per-layer MoE FFN). Weights uploaded once;
//! stacked expert tensors stay device-resident and selected experts are
//! addressed by byte-slice views into them (existing dp4a/quantized GEMV
//! kernels reused unchanged). Router logits are copied to host per layer
//! (n_expert floats) for top-k/renorm — the same host-sync pattern
//! llama.cpp's mul_mat_id uses, which is also why graphs are skipped in
//! v1 (documented limitation). Prompt path: batched attention (MMA GEMM)
//! + per-token expert dispatch, mirroring CPU v1 scope.
//!
//! VRAM guard: total upload bytes are checked against free device memory
//! at load; an oversized checkpoint (e.g. official Qwen3-30B-A3B Q4
//! ≈17 GB on this 4 GiB card) fails with a loud error — never a silent
//! CPU fallback.

use crate::arch::qwen3moe::moe_route;
use crate::config::ArchConfig;
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

type Res<T> = Result<T, String>;
const SRC: &str = include_str!("cuda_kernels.cu");
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cuda_kernels.cubin"));
const BLOCK: u32 = 256;

fn load_kernel_module(ctx: &Arc<CudaContext>) -> Res<Arc<cudarc::driver::CudaModule>> {
    let force_nvrtc = std::env::var("SQUEEZE_NVRTC").map(|v| v != "0" && !v.is_empty()).unwrap_or(false);
    if !force_nvrtc && !CUBIN.is_empty() {
        match ctx.load_module(cudarc::nvrtc::Ptx::from_binary(CUBIN.to_vec())) {
            Ok(m) => return Ok(m),
            Err(e) => eprintln!("squeeze: cubin load failed ({e}), falling back to runtime NVRTC"),
        }
    }
    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/opt/cuda".into());
    let opts = cudarc::nvrtc::CompileOptions {
        arch: Some("sm_86"),
        include_paths: vec![format!("{cuda_home}/include")],
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(SRC, opts).map_err(|e| e.to_string())?;
    ctx.load_module(ptx).map_err(|e| e.to_string())
}

#[derive(Clone, Copy)]
struct MoeTensors {
    gate_inp: usize, gate_inp_b: Option<usize>,
    gate_exps: usize, up_exps: usize, down_exps: usize,
}
#[derive(Clone, Copy)]
struct SharedTensors {
    gate_inp_shexp: Option<usize>,
    gate_shexp: usize, up_shexp: usize, down_shexp: usize,
}
#[derive(Clone, Copy)]
struct MoeLayer {
    attn_norm: usize, attn_q: usize, attn_q_b: Option<usize>,
    attn_q_norm: Option<usize>, attn_k_norm: Option<usize>,
    attn_k: usize, attn_k_b: Option<usize>, attn_v: usize, attn_v_b: Option<usize>,
    attn_out: usize, ffn_norm: usize,
    moe: Option<MoeTensors>,
    shared: Option<SharedTensors>,
    dense: Option<(usize, usize, usize)>,
}

pub struct CudaQwen3Moe {
    cfg: ArchConfig,
    layers: Vec<MoeLayer>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    tensors_dev: Vec<CudaSlice<u8>>,
    ty_cache: Vec<u32>,
    dense_dims: Vec<[u64; 4]>,
    fns: HashMap<&'static str, CudaFunction>,
    _module: Arc<cudarc::driver::CudaModule>,
    stream: Arc<CudaStream>,
    kv_cap: usize,
    freqs_main_dev: CudaSlice<f32>,
    freqs_swa_dev: Option<CudaSlice<f32>>,
    attn_main: f32,
    attn_swa: f32,
    n_expert: usize,
    topk: usize,
    ff_exp: usize,
    shared_ff: usize,
    x: CudaSlice<f32>, h: CudaSlice<f32>, tmp: CudaSlice<f32>,
    q: CudaSlice<f32>, k: CudaSlice<f32>, v: CudaSlice<f32>, attn: CudaSlice<f32>,
    e_gate: CudaSlice<f32>, e_up: CudaSlice<f32>, e_mid: CudaSlice<f32>,
    acc: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    sh_gate: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    act_codes: CudaSlice<i8>,
    act_scales: CudaSlice<f32>,
    kv_k_codes: CudaSlice<i8>, kv_k_scales: CudaSlice<f32>,
    kv_v_codes: CudaSlice<i8>, kv_v_scales: CudaSlice<f32>,
}

macro_rules! launch {
    ($self:ident, $name:expr, $grid:expr, $block:expr, $shared:expr, [$($arg:expr),* $(,)?]) => {{
        let f = $self.fns.get($name).expect("kernel");
        let mut b = $self.stream.launch_builder(f);
        $(b.arg($arg);)*
        unsafe { b.launch(LaunchConfig {
            grid_dim: $grid, block_dim: ($block, 1, 1), shared_mem_bytes: $shared,
        }) }.map_err(|e| e.to_string())?;
    }};
}

impl CudaQwen3Moe {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "qwen3moe" {
            return Err(format!("cuda qwen3moe module: unsupported arch {}", cfg.arch));
        }
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = ctx.new_stream().map_err(|e| e.to_string())?;
        unsafe { ctx.disable_event_tracking() };
        // VRAM guard: refuse loudly when weights cannot fit (no silent fallback).
        let total_bytes: u64 = m.tensors().iter().map(|t| t.size_bytes).sum();
        let (mut free_bytes, mut total_mem) = (0usize, 0usize);
        let rc = unsafe { cudarc::driver::sys::cuMemGetInfo_v2(&mut free_bytes, &mut total_mem) };
        if rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            // Reserve headroom for KV + activations + workspace.
            let reserve: u64 = 256 * 1024 * 1024;
            if total_bytes + reserve > free_bytes as u64 {
                return Err(format!(
                    "qwen3moe: weights need {total_bytes} bytes but only {free_bytes} free on GPU \
                     ({} total) — stacked experts do not fit this card; run on CPU instead \
                     (official Qwen3-30B-A3B Q4 ~17GB cannot fit 4GiB VRAM)",
                    total_mem));
            }
        }
        let module = load_kernel_module(&ctx)?;
        let mut fns = HashMap::new();
        for name in ["gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
                     "add_inplace_kernel", "silu_mul_kernel", "copy_f32_kernel", "rope_kernel",
                     "attn_kernel_q8", "attn_batched_kernel_q8", "attn_fa2_kernel_q8_128", "attn_fa2_kernel_q8_256",
                     "attn_kernel_q8s128", "quantize_q8_batched_kernel", "quantize_q8_kernel",
                     "gemv_int8_kernel", "gemv_q6k_int8_kernel", "gemv_q4k_int8_kernel",
                     "rmsnorm_batched_kernel", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64",
                     "gemm_mma_64x128", "gemm_mma_128x128", "add_bias_batched_kernel", "qknorm_kernel",
                     "rope_batched_kernel", "copy_rows_dequant_kernel", "f32_axpy_kernel",
                     "gemm_grouped_int8_t8", "gemm_grouped_q6k_t8", "gemm_grouped_q4k_t8", "gemm_grouped_scalar_t8",
                     "moe_scatter_copy_kernel", "moe_combine_kernel"] {
            let f = module.load_function(name).map_err(|e| e.to_string())?;
            fns.insert(name, f);
        }
        let mut tensors_dev = Vec::with_capacity(m.tensors().len());
        for t in m.tensors() {
            tensors_dev.push(stream.clone_htod(m.tensor_bytes(t)).map_err(|e| e.to_string())?);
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
        let n_expert = cfg.expert_count as usize;
        let topk = cfg.num_experts_per_tok as usize;
        let mut layers: Vec<MoeLayer> = Vec::with_capacity(cfg.block_count as usize);
        let mut ff_exp: usize = 0;
        let mut shared_ff: usize = 0;
        let mut dense_ff_max: usize = 0;
        for i in 0..cfg.block_count {
            let p = |s: &str| format!("blk.{i}.{s}");
            if idx_opt(&p("exp_probs_b.weight")).is_some() || idx_opt(&p("exp_probs_b.bias")).is_some() {
                return Err(format!("{}: exp_probs_b router bias tensors are not supported (DeepSeek-style routing)", p("exp_probs_b")));
            }
            let mut layer = MoeLayer {
                attn_norm: idx(&p("attn_norm.weight"))?,
                attn_q: idx(&p("attn_q.weight"))?, attn_q_b: idx_opt(&p("attn_q.bias")),
                attn_q_norm: idx_opt(&p("attn_q_norm.weight")), attn_k_norm: idx_opt(&p("attn_k_norm.weight")),
                attn_k: idx(&p("attn_k.weight"))?, attn_k_b: idx_opt(&p("attn_k.bias")),
                attn_v: idx(&p("attn_v.weight"))?, attn_v_b: idx_opt(&p("attn_v.bias")),
                attn_out: idx(&p("attn_output.weight"))?,
                ffn_norm: idx(&p("ffn_norm.weight"))?,
                moe: None, shared: None, dense: None,
            };
            if let Some(gate_shexp) = idx_opt(&p("ffn_gate_shexp.weight")) {
                let up_shexp = idx(&p("ffn_up_shexp.weight"))?;
                let down_shexp = idx(&p("ffn_down_shexp.weight"))?;
                let gt = &m.tensors()[gate_shexp];
                if gt.n_dims != 2 || gt.dims[0] as usize != embd {
                    return Err(format!("{}: expected dims [embd, shared_ff]", p("ffn_gate_shexp.weight")));
                }
                let sff = gt.dims[1] as usize;
                if shared_ff == 0 { shared_ff = sff; }
                if sff != shared_ff {
                    return Err(format!("layer {i}: shared_ff {sff} != {shared_ff} (uniform shared size required in v1)"));
                }
                layer.shared = Some(SharedTensors {
                    gate_inp_shexp: idx_opt(&p("ffn_gate_inp_shexp.weight")),
                    gate_shexp, up_shexp, down_shexp,
                });
            }
            if let Some(gate_exps) = idx_opt(&p("ffn_gate_exps.weight")) {
                if n_expert == 0 {
                    return Err(format!("layer {i}: MoE tensors present but expert_count is 0"));
                }
                if topk == 0 || topk > n_expert {
                    return Err(format!("layer {i}: expert_used_count {topk} out of range 1..={n_expert}"));
                }
                let up_exps = idx(&p("ffn_up_exps.weight"))?;
                let down_exps = idx(&p("ffn_down_exps.weight"))?;
                let gate_inp = idx(&p("ffn_gate_inp.weight"))?;
                let gi = &m.tensors()[gate_inp];
                if gi.n_dims != 2 || gi.dims[0] as usize != embd || gi.dims[1] as usize != n_expert {
                    return Err(format!("{}: expected dims [embd, n_expert]=[{embd}, {n_expert}]", p("ffn_gate_inp.weight")));
                }
                let gt = &m.tensors()[gate_exps];
                if gt.n_dims != 3 || gt.dims[0] as usize != embd || gt.dims[2] as usize != n_expert {
                    return Err(format!("{}: expected dims [embd, ff_exp, n_expert]", p("ffn_gate_exps.weight")));
                }
                let fe = gt.dims[1] as usize;
                if ff_exp == 0 { ff_exp = fe; }
                if fe != ff_exp {
                    return Err(format!("layer {i}: ff_exp {fe} != {ff_exp} (uniform expert size required in v1)"));
                }
                let dt = &m.tensors()[down_exps];
                if dt.n_dims != 3 || dt.dims[0] as usize != fe || dt.dims[1] as usize != embd || dt.dims[2] as usize != n_expert {
                    return Err(format!("{}: expected dims [ff_exp, embd, n_expert]", p("ffn_down_exps.weight")));
                }
                layer.moe = Some(MoeTensors {
                    gate_inp, gate_inp_b: idx_opt(&p("ffn_gate_inp.bias")),
                    gate_exps, up_exps, down_exps,
                });
            } else if let Some(g) = idx_opt(&p("ffn_gate.weight")) {
                let u = idx(&p("ffn_up.weight"))?;
                let d = idx(&p("ffn_down.weight"))?;
                let gt = &m.tensors()[g];
                if gt.n_dims != 2 || gt.dims[0] as usize != embd {
                    return Err(format!("{}: expected dims [embd, ff]", p("ffn_gate.weight")));
                }
                dense_ff_max = dense_ff_max.max(gt.dims[1] as usize);
                layer.dense = Some((g, u, d));
            } else {
                return Err(format!("layer {i}: neither ffn_gate_exps.weight nor ffn_gate.weight present"));
            }
            layers.push(layer);
        }
        if ff_exp > 0 {
            if let Some(want) = cfg.expert_ff_length {
                if want as usize != ff_exp {
                    return Err(format!("expert_feed_forward_length {want} != tensor ff_exp {ff_exp}"));
                }
            }
        }
        let kv_dim = (cfg.head_count_kv * cfg.head_dim()) as usize;
        let nl = layers.len();
        let hd_n = cfg.head_dim() as usize;
        let q_dim = cfg.head_count as usize * hd_n;
        let max_inter = ff_exp.max(shared_ff).max(dense_ff_max);
        let (freqs_main, attn_main) = cfg.rope_freqs(cfg.rope_freq_base, hd_n);
        let freqs_main_dev = stream.clone_htod(&freqs_main[..]).map_err(|e| e.to_string())?;
        let (freqs_swa_dev, attn_swa) = match cfg.rope_freq_base_swa {
            Some(base_swa) => {
                let (fs, a) = cfg.rope_freqs(base_swa, hd_n);
                (Some(stream.clone_htod(&fs[..]).map_err(|e| e.to_string())?), a)
            }
            None => (None, 1.0),
        };
        let alloc_stream = stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        Ok(CudaQwen3Moe {
            cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            tensors_dev, ty_cache: m.tensors().iter().map(|t| t.ty).collect(),
            dense_dims: m.tensors().iter().map(|t| t.dims).collect(),
            fns, _module: module, stream, kv_cap,
            freqs_main_dev, freqs_swa_dev, attn_main, attn_swa,
            n_expert, topk, ff_exp, shared_ff,
            x: alloc(embd)?, h: alloc(embd)?, tmp: alloc(embd)?,
            q: alloc(q_dim)?, k: alloc(kv_dim)?, v: alloc(kv_dim)?, attn: alloc(q_dim)?,
            e_gate: alloc(max_inter)?, e_up: alloc(max_inter)?, e_mid: alloc(max_inter)?,
            acc: alloc(embd)?,
            router_logits: alloc(n_expert.max(1))?,
            sh_gate: alloc(1)?,
            logits: alloc(vocab)?,
            act_codes: alloc_stream.alloc_zeros::<i8>(8192).map_err(|e| e.to_string())?,
            act_scales: alloc(256)?,
            kv_k_codes: alloc_stream.alloc_zeros::<i8>(nl * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_k_scales: alloc(nl * kv_cap * (kv_dim / 32))?,
            kv_v_codes: alloc_stream.alloc_zeros::<i8>(nl * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_v_scales: alloc(nl * kv_cap * (kv_dim / 32))?,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn config(&self) -> &ArchConfig { &self.cfg }

    fn ty_of(&self, ti: usize) -> u32 { self.ty_cache[ti] }
    fn row_bytes(&self, ti: usize, cols: usize) -> usize {
        let (per, bb, _) = crate::gguf::type_block(self.ty_of(ti)).unwrap();
        cols / per as usize * bb as usize
    }
    fn expert_bytes(&self, ti: usize, rows: usize, cols: usize) -> Res<usize> {
        let (per, bb, _) = crate::gguf::type_block(self.ty_of(ti)).unwrap();
        let elems = rows.checked_mul(cols).ok_or("expert size overflow")?;
        if elems % per as usize != 0 {
            return Err(format!("expert tensor {}: {elems} elems not divisible by block {per}", ti));
        }
        Ok(elems / per as usize * bb as usize)
    }

    fn gemv(&self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>, rows: usize, cols: usize) -> Res<()> {
        macro_rules! dispatch {
            ($w:expr) => {{
                let ty = self.ty_of(ti);
                let ty_i = ty as i32;
                let (per, bb, _) = crate::gguf::type_block(ty).unwrap();
                let row_bytes = (cols / per as usize * bb as usize) as i32;
                let (rows_i, cols_i) = (rows as i32, cols as i32);
                if ty == 14 && cols % 256 == 0 && cols <= 8192 {
                    launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                            [x, &self.act_codes, &self.act_scales, &cols_i]);
                    launch!(self, "gemv_q6k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                            [$w, &self.act_codes, &self.act_scales, y, &rows_i, &cols_i, &row_bytes]);
                } else if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
                    launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                            [x, &self.act_codes, &self.act_scales, &cols_i]);
                    launch!(self, "gemv_int8_kernel", (rows as u32, 1, 1), 32, 0,
                            [$w, &self.act_codes, &self.act_scales, y, &rows_i, &cols_i, &ty_i, &row_bytes]);
                } else if ty == 12 && cols % 256 == 0 && cols <= 8192 {
                    launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                            [x, &self.act_codes, &self.act_scales, &cols_i]);
                    launch!(self, "gemv_q4k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                            [$w, &self.act_codes, &self.act_scales, y, &rows_i, &cols_i, &row_bytes]);
                } else {
                    launch!(self, "gemv_kernel", (rows as u32, 1, 1), BLOCK, 0,
                            [$w, x, y, &rows_i, &cols_i, &ty_i, &row_bytes]);
                }
                Ok::<(), String>(())
            }};
        }
        dispatch!(&self.tensors_dev[ti])
    }
    fn gemv_expert(&self, ti: usize, expert: usize, rows: usize, cols: usize,
                   x: &CudaSlice<f32>, y: &CudaSlice<f32>) -> Res<()> {
        let per = self.expert_bytes(ti, rows, cols)?;
        let total = self.tensors_dev[ti].len();
        if total != per * self.n_expert {
            return Err(format!("expert tensor {ti}: {total} bytes != {} experts x {per}", self.n_expert));
        }
        let w = self.tensors_dev[ti].slice(expert * per..(expert + 1) * per);
        // Same dispatch as gemv(), over the expert byte-slice view.
        let ty = self.ty_of(ti);
        let ty_i = ty as i32;
        let (per_b, bb, _) = crate::gguf::type_block(ty).unwrap();
        let row_bytes = (cols / per_b as usize * bb as usize) as i32;
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        if ty == 14 && cols % 256 == 0 && cols <= 8192 {
            launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            launch!(self, "gemv_q6k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&w, &self.act_codes, &self.act_scales, y, &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
            launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            launch!(self, "gemv_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&w, &self.act_codes, &self.act_scales, y, &rows_i, &cols_i, &ty_i, &row_bytes]);
            return Ok(());
        }
        if ty == 12 && cols % 256 == 0 && cols <= 8192 {
            launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            launch!(self, "gemv_q4k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&w, &self.act_codes, &self.act_scales, y, &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        launch!(self, "gemv_kernel", (rows as u32, 1, 1), BLOCK, 0,
                [&w, x, y, &rows_i, &cols_i, &ty_i, &row_bytes]);
        Ok(())
    }
    fn bias(&self, ti: Option<usize>, dst: &CudaSlice<f32>, n: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let ty = self.ty_of(ti) as i32;
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        launch!(self, "add_bias_kernel", (grid, 1, 1), BLOCK, 0,
                [dst, &self.tensors_dev[ti], &ty, &ni]);
        Ok(())
    }
    fn qknorm(&self, ti: Option<usize>, v: &CudaSlice<f32>, heads: usize, hd: usize,
              stride: usize, t_count: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let ty = self.ty_of(ti) as i32;
        let (hd_i, stride_i, eps) = (hd as i32, stride as i32, self.cfg.norm_rms_eps as f32);
        launch!(self, "qknorm_kernel", (heads as u32, t_count as u32, 1), 128, 0,
                [v, &self.tensors_dev[ti], &ty, &hd_i, &stride_i, &eps]);
        Ok(())
    }
    fn rmsnorm(&self, src: &CudaSlice<f32>, ti: usize, dst: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ty = self.ty_of(ti) as i32;
        let ni = n as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        launch!(self, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                [src, &self.tensors_dev[ti], &ty, dst, &ni, &eps]);
        Ok(())
    }
    fn gemm_batched(&self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>,
                    rows: usize, cols: usize, t_count: usize) -> Res<()> {
        if cols % 32 != 0 { return Err("gemm_batched: cols%32!=0".into()); }
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        if std::env::var_os("SQUEEZE_NO_MMA").is_none() {
            let (name, bm, bn): (&str, u32, u32) = match std::env::var("SQUEEZE_MMA_CFG").ok().as_deref() {
                Some("128x64") => ("gemm_mma_128x64", 128, 64),
                Some("64x128") => ("gemm_mma_64x128", 64, 128),
                Some("128x128") => ("gemm_mma_128x128", 128, 128),
                Some("64x64") => ("gemm_mma_kernel", 64, 64),
                _ => ("gemm_mma_64x128", 64, 128),
            };
            let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
            launch!(self, name, grid, BLOCK, 0,
                    [&self.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
            return Ok(());
        }
        let grid = (((rows as u32) + 31) / 32, ((t_count as u32) + 31) / 32, 1);
        launch!(self, "gemm_tiled_kernel", grid, BLOCK, 0,
                [&self.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
        Ok(())
    }
    fn bias_batched(&self, ti: Option<usize>, dst: &CudaSlice<f32>, n_per_row: usize, t_count: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let ty = self.ty_of(ti) as i32;
        let ni = n_per_row as i32;
        let total_i = (n_per_row * t_count) as i32;
        let grid = (((n_per_row * t_count) as u32) + BLOCK - 1) / BLOCK;
        launch!(self, "add_bias_batched_kernel", (grid, 1, 1), BLOCK, 0,
                [dst, &self.tensors_dev[ti], &ty, &ni, &total_i]);
        Ok(())
    }
    fn add_inplace(&self, x: &CudaSlice<f32>, y: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        launch!(self, "add_inplace_kernel", (grid, 1, 1), BLOCK, 0, [x, y, &ni]);
        Ok(())
    }
    fn axpy(&self, src: &CudaSlice<f32>, dst: &CudaSlice<f32>, w: f32, n: usize) -> Res<()> {
        let (ni, wf) = (n as i32, w);
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        launch!(self, "f32_axpy_kernel", (grid, 1, 1), BLOCK, 0, [src, dst, &wf, &ni]);
        Ok(())
    }
    /// Grouped-by-expert GEMM dispatch mirroring gemv()/gemv_expert()
    /// type conditions. codes/ascales must be pre-quantized by the caller
    /// (token-major [T][cols]); groups are processed in chunks of 8
    /// tokens (kernel template width) with idx indirect addressing.
    /// Output is group-major [len(idx)][rows], bitwise-identical per
    /// token to gemv/gemv_expert.
    fn gemm_grouped(&self, ti: usize, expert: Option<usize>,
                    codes: &CudaSlice<i8>, ascales: &CudaSlice<f32>, x: &CudaSlice<f32>,
                    y: &CudaSlice<f32>, idx_all: &CudaSlice<i32>,
                    rows: usize, cols: usize, tn_total: usize) -> Res<()> {
        let ty = self.ty_of(ti);
        let ty_i = ty as i32;
        let (per_b, bb, _) = crate::gguf::type_block(ty).unwrap();
        let row_bytes = (cols / per_b as usize * bb as usize) as i32;
        let wfull = &self.tensors_dev[ti];
        let per = if expert.is_some() { self.expert_bytes(ti, rows, cols)? } else { 0 };
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        let mut start = 0usize;
        while start < tn_total {
            let tn = (tn_total - start).min(8);
            let tn_i = tn as i32;
            let idx = idx_all.slice(start..start + tn);
            let yv = y.slice(start * rows..(start + tn) * rows);
            let w = match expert {
                Some(e) => wfull.slice(e * per..(e + 1) * per),
                None => wfull.slice(0..wfull.len()),
            };
            if ty == 14 && cols % 256 == 0 && cols <= 8192 {
                launch!(self, "gemm_grouped_q6k_t8", (rows as u32, 1, 1), 32, 0,
                        [&w, codes, ascales, &yv, &idx, &rows_i, &cols_i, &row_bytes, &tn_i]);
            } else if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
                launch!(self, "gemm_grouped_int8_t8", (rows as u32, 1, 1), 32, 0,
                        [&w, codes, ascales, &yv, &idx, &rows_i, &cols_i, &ty_i, &row_bytes, &tn_i]);
            } else if ty == 12 && cols % 256 == 0 && cols <= 8192 {
                launch!(self, "gemm_grouped_q4k_t8", (rows as u32, 1, 1), 32, 0,
                        [&w, codes, ascales, &yv, &idx, &rows_i, &cols_i, &row_bytes, &tn_i]);
            } else {
                launch!(self, "gemm_grouped_scalar_t8", (rows as u32, 1, 1), BLOCK, 0,
                        [&w, x, &yv, &idx, &rows_i, &cols_i, &ty_i, &row_bytes, &tn_i]);
            }
            start += tn;
        }
        Ok(())
    }

    fn silu_mul(&self, g: &CudaSlice<f32>, u: &CudaSlice<f32>, dst: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        launch!(self, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0, [g, u, dst, &ni]);
        Ok(())
    }

    /// MoE/dense FFN block for the token in self.h; result accumulates into
    /// self.acc (zeroed here). Router runs on host (small dtoh per layer).
    fn moe_block(&mut self, li: usize) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let l = self.layers[li];
        self.stream.memset_zeros(&mut self.acc).map_err(|e| e.to_string())?;
        if let Some(moe) = l.moe {
            self.gemv(moe.gate_inp, &self.h, &self.router_logits, self.n_expert, embd)?;
            self.bias(moe.gate_inp_b, &self.router_logits, self.n_expert)?;
            let logits: Vec<f32> = self.stream.clone_dtoh(&self.router_logits).map_err(|e| e.to_string())?;
            let (mut idx, mut w) = (Vec::new(), Vec::new());
            moe_route(&logits, self.topk, self.cfg.expert_gating,
                      self.cfg.expert_weights_norm_eps as f32, self.cfg.expert_weights_scale,
                      &mut idx, &mut w);
            let ff = self.ff_exp;
            for (j, &e) in idx.iter().enumerate() {
                let e = e as usize;
                self.gemv_expert(moe.gate_exps, e, ff, embd, &self.h, &self.e_gate)?;
                self.gemv_expert(moe.up_exps, e, ff, embd, &self.h, &self.e_up)?;
                self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, ff)?;
                self.gemv_expert(moe.down_exps, e, embd, ff, &self.e_mid, &self.tmp)?;
                self.axpy(&self.tmp, &self.acc, w[j], embd)?;
            }
        } else if let Some((g, u, d)) = l.dense {
            let ff = self.m_dims(g)[1] as usize;
            self.gemv(g, &self.h, &self.e_gate, ff, embd)?;
            self.gemv(u, &self.h, &self.e_up, ff, embd)?;
            self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, ff)?;
            self.gemv(d, &self.e_mid, &self.tmp, embd, ff)?;
            self.axpy(&self.tmp, &self.acc, 1.0, embd)?;
        }
        if let Some(sh) = l.shared {
            let gate_s = match sh.gate_inp_shexp {
                Some(gi) => {
                    self.gemv(gi, &self.h, &self.sh_gate, 1, embd)?;
                    let v: Vec<f32> = self.stream.clone_dtoh(&self.sh_gate).map_err(|e| e.to_string())?;
                    sigmoid(v[0])
                }
                None => 1.0,
            };
            let sff = self.shared_ff;
            self.gemv(sh.gate_shexp, &self.h, &self.e_gate, sff, embd)?;
            self.gemv(sh.up_shexp, &self.h, &self.e_up, sff, embd)?;
            self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, sff)?;
            self.gemv(sh.down_shexp, &self.e_mid, &self.tmp, embd, sff)?;
            self.axpy(&self.tmp, &self.acc, gate_s, embd)?;
        }
        Ok(())
    }
    fn m_dims(&self, ti: usize) -> [u64; 4] {
        self.dense_dims[ti]
    }

    fn quantize_batched(&self, x: &CudaSlice<f32>, codes: &mut CudaSlice<i8>,
                        scales: &mut CudaSlice<f32>, t_count: usize, cols: usize) -> Res<()> {
        // cols<32 (e.g. tiny shared FFN) can only take the scalar grouped
        // path, which never reads codes; skip instead of a grid-0 launch.
        if cols % 32 != 0 { return Ok(()); }
        let (t_i, cols_i) = (t_count as i32, cols as i32);
        launch!(self, "quantize_q8_batched_kernel", ((t_count * (cols / 32)) as u32, 1, 1), 32, 0,
                [x, codes, scales, &t_i, &cols_i]);
        Ok(())
    }

    /// Grouped-by-expert FFN for the prompt path (T>=32): router batched
    /// once (one dtoh per layer), tokens grouped per expert on host,
    /// per-expert gate/up/down via gemm_grouped (bitwise vs per-token
    /// GEMV), scatter into slot buffers, then a route-order combine that
    /// replicates the per-token axpy accumulation sequence exactly.
    fn moe_grouped_ffn(&mut self, li: usize, hbuf: &CudaSlice<f32>, xbuf: &mut CudaSlice<f32>,
                       t_count: usize) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let l = self.layers[li];
        let alloc_stream = self.stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let ff_max = if l.moe.is_some() {
            self.ff_exp.max(l.shared.map(|_| self.shared_ff).unwrap_or(0))
        } else if let Some((g, _, _)) = l.dense {
            self.m_dims(g)[1] as usize
        } else { embd };
        let mut codes_h = alloc_stream.alloc_zeros::<i8>(t_count * embd).map_err(|e| e.to_string())?;
        let mut scales_h = alloc(t_count * (embd / 32))?;
        self.quantize_batched(hbuf, &mut codes_h, &mut scales_h, t_count, embd)?;
        let mut codes_mid = alloc_stream.alloc_zeros::<i8>(t_count * ff_max).map_err(|e| e.to_string())?;
        let mut scales_mid = alloc(t_count * (ff_max / 32))?;
        let mut gout = alloc(t_count * ff_max)?;
        let mut uout = alloc(t_count * ff_max)?;
        let mut mout = alloc(t_count * ff_max)?;
        let mut dout = alloc(t_count * embd)?;
        let idx_all_vec: Vec<i32> = (0..t_count as i32).collect();
        let idx_all = self.stream.clone_htod(&idx_all_vec[..]).map_err(|e| e.to_string())?;
        if let Some(moe) = l.moe {
            let mut rlogits = alloc(t_count * self.n_expert)?;
            self.gemm_grouped(moe.gate_inp, None, &codes_h, &scales_h, hbuf, &rlogits,
                              &idx_all, self.n_expert, embd, t_count)?;
            self.bias_batched(moe.gate_inp_b, &rlogits, self.n_expert, t_count)?;
            let logits = self.stream.clone_dtoh(&rlogits).map_err(|e| e.to_string())?;
            let mut per_expert: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_expert];
            let mut weights = vec![0f32; t_count * self.topk];
            {
                let mut idx1: Vec<u32> = Vec::new();
                let mut w1: Vec<f32> = Vec::new();
                for t in 0..t_count {
                    moe_route(&logits[t * self.n_expert..(t + 1) * self.n_expert], self.topk,
                              self.cfg.expert_gating, self.cfg.expert_weights_norm_eps as f32,
                              self.cfg.expert_weights_scale, &mut idx1, &mut w1);
                    for (j, &e) in idx1.iter().enumerate() {
                        per_expert[e as usize].push((t as u32, j as u32));
                        weights[t * self.topk + j] = w1[j];
                    }
                }
            }
            let mut slotbuf = alloc(t_count * self.topk * embd)?;
            for e in 0..self.n_expert {
                let list = &per_expert[e];
                if list.is_empty() { continue; }
                let g = list.len();
                let idx_vec: Vec<i32> = list.iter().map(|&(t, _)| t as i32).collect();
                let sidx_vec: Vec<i32> = list.iter().map(|&(t, j)| (t * self.topk as u32 + j) as i32).collect();
                let idx_dev = self.stream.clone_htod(&idx_vec[..]).map_err(|e| e.to_string())?;
                let sidx_dev = self.stream.clone_htod(&sidx_vec[..]).map_err(|e| e.to_string())?;
                self.gemm_grouped(moe.gate_exps, Some(e), &codes_h, &scales_h, hbuf, &gout,
                                  &idx_dev, self.ff_exp, embd, g)?;
                self.gemm_grouped(moe.up_exps, Some(e), &codes_h, &scales_h, hbuf, &uout,
                                  &idx_dev, self.ff_exp, embd, g)?;
                self.silu_mul(&gout, &uout, &mout, g * self.ff_exp)?;
                self.quantize_batched(&mout, &mut codes_mid, &mut scales_mid, g, self.ff_exp)?;
                // codes_mid is group-major: identity indices over group rows.
                self.gemm_grouped(moe.down_exps, Some(e), &codes_mid, &scales_mid, &mout, &dout,
                                  &idx_all, embd, self.ff_exp, g)?;
                let (embd_i, g_i) = (embd as i32, g as i32);
                launch!(self, "moe_scatter_copy_kernel", (((embd as u32) + 255) / 256, g as u32, 1), BLOCK, 0,
                        [&mut slotbuf, &dout, &sidx_dev, &embd_i, &g_i]);
            }
            let mut shared_out = alloc(t_count * embd)?;
            let mut use_shared = 0i32;
            let mut sgate = vec![1.0f32; t_count];
            if let Some(sh) = l.shared {
                use_shared = 1;
                if let Some(gi) = sh.gate_inp_shexp {
                    let mut sg = alloc(t_count)?;
                    self.gemm_grouped(gi, None, &codes_h, &scales_h, hbuf, &sg, &idx_all, 1, embd, t_count)?;
                    let sgv = self.stream.clone_dtoh(&sg).map_err(|e| e.to_string())?;
                    for t in 0..t_count { sgate[t] = sigmoid(sgv[t]); }
                }
                let sff = self.shared_ff;
                self.gemm_grouped(sh.gate_shexp, None, &codes_h, &scales_h, hbuf, &gout,
                                  &idx_all, sff, embd, t_count)?;
                self.gemm_grouped(sh.up_shexp, None, &codes_h, &scales_h, hbuf, &uout,
                                  &idx_all, sff, embd, t_count)?;
                self.silu_mul(&gout, &uout, &mout, t_count * sff)?;
                self.quantize_batched(&mout, &mut codes_mid, &mut scales_mid, t_count, sff)?;
                self.gemm_grouped(sh.down_shexp, None, &codes_mid, &scales_mid, &mout, &shared_out,
                                  &idx_all, embd, sff, t_count)?;
            }
            let weights_dev = self.stream.clone_htod(&weights[..]).map_err(|e| e.to_string())?;
            let sgate_dev = self.stream.clone_htod(&sgate[..]).map_err(|e| e.to_string())?;
            let mut accbuf = alloc(t_count * embd)?;
            let (embd_i, topk_i) = (embd as i32, self.topk as i32);
            launch!(self, "moe_combine_kernel", (((embd as u32) + 255) / 256, t_count as u32, 1), BLOCK, 0,
                    [&slotbuf, &weights_dev, &shared_out, &sgate_dev, &mut accbuf, &embd_i, &topk_i, &use_shared]);
            self.add_inplace(xbuf, &accbuf, t_count * embd)?;
        } else if let Some((g_ti, u_ti, d_ti)) = l.dense {
            let ff = self.m_dims(g_ti)[1] as usize;
            self.gemm_grouped(g_ti, None, &codes_h, &scales_h, hbuf, &gout, &idx_all, ff, embd, t_count)?;
            self.gemm_grouped(u_ti, None, &codes_h, &scales_h, hbuf, &uout, &idx_all, ff, embd, t_count)?;
            self.silu_mul(&gout, &uout, &mout, t_count * ff)?;
            self.quantize_batched(&mout, &mut codes_mid, &mut scales_mid, t_count, ff)?;
            self.gemm_grouped(d_ti, None, &codes_mid, &scales_mid, &mout, &dout, &idx_all, embd, ff, t_count)?;
            self.add_inplace(xbuf, &dout, t_count * embd)?;
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<Vec<f32>> {
        if pos >= self.kv_cap { return Err("kv cap exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        // embedding row
        {
            let ty = self.ty_of(self.tok_embd) as i32;
            let rb = self.row_bytes(self.tok_embd, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            let row = self.tensors_dev[self.tok_embd].slice(token_id as usize * rb..(token_id as usize + 1) * rb);
            launch!(self, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&row, &mut self.x, &ty, &cols_i]);
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            self.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
            self.gemv(l.attn_q, &self.h, &self.q, heads * hd, embd)?;
            self.bias(l.attn_q_b, &self.q, heads * hd)?;
            self.gemv(l.attn_k, &self.h, &self.k, kv_dim, embd)?;
            self.bias(l.attn_k_b, &self.k, kv_dim)?;
            self.gemv(l.attn_v, &self.h, &self.v, kv_dim, embd)?;
            self.bias(l.attn_v_b, &self.v, kv_dim)?;
            self.qknorm(l.attn_q_norm, &self.q, heads, hd, heads * hd, 1)?;
            self.qknorm(l.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
            {
                let use_swa = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
                let freqs_dev: &CudaSlice<f32> = if use_swa { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev };
                let attn_f = if use_swa { self.attn_swa } else { self.attn_main };
                let pos_i = pos as i32;
                let (h_i, hd_i) = (heads as i32, hd as i32);
                let pairs = (heads * hd / 2) as u32;
                launch!(self, "rope_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut self.q, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                let (kh_i, pairs_k) = (kv_heads as i32, (kv_heads * hd / 2) as u32);
                launch!(self, "rope_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut self.k, &kh_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
            }
            {
                let ni = kv_dim as i32;
                let nps = (kv_dim / 32) as u32;
                let off = (li * self.kv_cap + pos) * kv_dim;
                let soff = (li * self.kv_cap + pos) * (kv_dim / 32);
                let mut kd = self.kv_k_codes.slice_mut(off..off + kv_dim);
                let mut ks = self.kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                let mut vd = self.kv_v_codes.slice_mut(off..off + kv_dim);
                let mut vs = self.kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
            }
            {
                let (pos_i, hd_i, kvd_i, cap_i) = (pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32);
                let scale = (hd as f32).sqrt().recip();
                let loff = li * self.kv_cap * kv_dim;
                let soff = li * self.kv_cap * (kv_dim / 32);
                let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                let softcap0 = 0.0f32;
                let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                launch!(self, aname, (heads as u32, 1, 1), 128, 0,
                        [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                         &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
            }
            self.gemv(l.attn_out, &self.attn, &self.tmp, embd, heads * hd)?;
            self.add_inplace(&self.x, &self.tmp, embd)?;
            self.rmsnorm(&self.x, l.ffn_norm, &self.h, embd)?;
            self.moe_block(li)?;
            self.add_inplace(&self.x, &self.acc, embd)?;
        }
        self.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.bias(self.output_bias, &self.logits, self.vocab)?;
        self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }

    pub fn forward_prompt_cuda(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, false)
    }
    pub fn forward_prompt_cuda_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, true)
    }
    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        let t_count = ids.len();
        if t_count == 0 { return Err("empty prompt".into()); }
        if start_pos + t_count > self.kv_cap { return Err("kv cap exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let alloc = |n: usize| self.stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut qbuf = alloc(t_count * q_dim)?;
        let mut kbuf = alloc(t_count * kv_dim)?;
        let vbuf = alloc(t_count * kv_dim)?;
        let mut abuf = alloc(t_count * q_dim)?;
        {
            let ty = self.ty_of(self.tok_embd) as i32;
            let rb = self.row_bytes(self.tok_embd, embd) as i32;
            let ids_i32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
            let ids_dev = self.stream.clone_htod(&ids_i32[..]).map_err(|e| e.to_string())?;
            let total = (t_count * embd) as u32;
            let grid = (total + BLOCK - 1) / BLOCK;
            let (t_i, cols_i) = (t_count as i32, embd as i32);
            launch!(self, "copy_rows_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.tensors_dev[self.tok_embd], &ids_dev, &mut xbuf, &ty, &rb, &t_i, &cols_i]);
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            let use_swa_rope = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
            let freqs_dev: &CudaSlice<f32> = if use_swa_rope { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev };
            let attn_f = if use_swa_rope { self.attn_swa } else { self.attn_main };
            {
                let ty = self.ty_of(l.attn_norm) as i32;
                let (ni, stride) = (embd as i32, embd as i32);
                launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
            }
            self.gemm_batched(l.attn_q, &hbuf, &qbuf, q_dim, embd, t_count)?;
            self.bias_batched(l.attn_q_b, &qbuf, q_dim, t_count)?;
            self.gemm_batched(l.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count)?;
            self.bias_batched(l.attn_k_b, &kbuf, kv_dim, t_count)?;
            self.gemm_batched(l.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count)?;
            self.bias_batched(l.attn_v_b, &vbuf, kv_dim, t_count)?;
            self.qknorm(l.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
            self.qknorm(l.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
            {
                let (h_i, hd_i, pos_i, stride_q) = (heads as i32, hd as i32, start_pos as i32, q_dim as i32);
                let pairs = (t_count * heads * hd / 2) as u32;
                let pairs_i = pairs as i32;
                launch!(self, "rope_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut qbuf, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f, &stride_q, &pairs_i]);
                let (kh_i, stride_k) = (kv_heads as i32, kv_dim as i32);
                let pairs_k = (t_count * kv_heads * hd / 2) as u32;
                let pairs_k_i = pairs_k as i32;
                launch!(self, "rope_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut kbuf, &kh_i, &hd_i, &pos_i, freqs_dev, &attn_f, &stride_k, &pairs_k_i]);
            }
            {
                let loff = li * self.kv_cap * kv_dim + start_pos * kv_dim;
                let soff = li * self.kv_cap * (kv_dim / 32) + start_pos * (kv_dim / 32);
                let (t_i, kvd_i) = (t_count as i32, kv_dim as i32);
                let grid = (t_count * (kv_dim / 32)) as u32;
                let mut kd = self.kv_k_codes.slice_mut(loff..loff + t_count * kv_dim);
                let mut ks = self.kv_k_scales.slice_mut(soff..soff + t_count * (kv_dim / 32));
                launch!(self, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                        [&kbuf, &mut kd, &mut ks, &t_i, &kvd_i]);
                let mut vd = self.kv_v_codes.slice_mut(loff..loff + t_count * kv_dim);
                let mut vs = self.kv_v_scales.slice_mut(soff..soff + t_count * (kv_dim / 32));
                launch!(self, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                        [&vbuf, &mut vd, &mut vs, &t_i, &kvd_i]);
            }
            {
                let loff = li * self.kv_cap * kv_dim;
                let soff = li * self.kv_cap * (kv_dim / 32);
                let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let (pos_i, hd_i, kvd_i, cap_i, embd_i) =
                    (start_pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32, embd as i32);
                let scale = (hd as f32).sqrt().recip();
                let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                let softcap0 = 0.0f32;
                if (hd == 128 || hd == 256) && std::env::var_os("SQUEEZE_NO_FA2").is_none() {
                    // FA2 kernel assumes q stride == embd (heads*hd == embd);
                    // fall back to the direct kernel when they differ.
                    if q_dim == embd {
                        let fa2name = if hd == 128 { "attn_fa2_kernel_q8_128" } else { "attn_fa2_kernel_q8_256" };
                        let t_i = t_count as i32;
                        let grid_y = ((t_count as u32) + 15) / 16;
                        launch!(self, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &embd_i]);
                    } else {
                        // Kernel's `embd` param is the q/out row stride (= q_dim).
                        let qdim_i = q_dim as i32;
                        launch!(self, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qdim_i, &swin, &softcap0]);
                    }
                } else {
                    let qdim_i = q_dim as i32;
                    launch!(self, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                            [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qdim_i, &swin, &softcap0]);
                }
            }
            self.gemm_batched(l.attn_out, &abuf, &hbuf, embd, q_dim, t_count)?;
            self.add_inplace(&xbuf, &hbuf, t_count * embd)?;
            {
                let ty = self.ty_of(l.ffn_norm) as i32;
                let (ni, stride) = (embd as i32, embd as i32);
                launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.tensors_dev[l.ffn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
            }
            // FFN: grouped-by-expert batched dispatch for large T
            // (bitwise vs per-token GEMV path), else per-token dispatch.
            if t_count >= 32 && std::env::var_os("SQUEEZE_NO_GROUPED_MOE").is_none() {
                self.moe_grouped_ffn(li, &hbuf, &mut xbuf, t_count)?;
                continue;
            }
            for t in 0..t_count {
                let ni = embd as i32;
                let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
                let src = hbuf.slice(t * embd..(t + 1) * embd);
                launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.h, &ni]);
                self.moe_block(li)?;
                let mut dst = xbuf.slice_mut(t * embd..(t + 1) * embd);
                launch!(self, "add_inplace_kernel", (grid, 1, 1), BLOCK, 0, [&mut dst, &self.acc, &ni]);
            }
        }
        {
            let ty = self.ty_of(self.output_norm) as i32;
            let (ni, stride) = (embd as i32, embd as i32);
            launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
        }
        if all_logits {
            let all = self.stream.alloc_zeros::<f32>(t_count * self.vocab).map_err(|e| e.to_string())?;
            self.gemm_batched(self.output, &hbuf, &all, self.vocab, embd, t_count)?;
            self.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
            return self.stream.clone_dtoh(&all).map_err(|e| e.to_string());
        }
        {
            let last = (t_count - 1) * embd;
            let src = hbuf.slice(last..last + embd);
            let ni = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.h, &ni]);
        }
        self.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.bias(self.output_bias, &self.logits, self.vocab)?;
        self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "needs GPU + tiny fixture: run with --ignored"]
    fn gpu_matches_cpu_logits() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-qwen3moe.gguf";
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::qwen3moe::Qwen3Moe::new(&m, cfg, 64).unwrap();
        let mut gpu = CudaQwen3Moe::new(&m, cfg2, 64).unwrap();
        for (pos, tok) in [266u32, 265].iter().enumerate() {
            let lc = cpu.forward_token(*tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(*tok, pos).unwrap();
            let ac = crate::sample::argmax(&lc);
            let ag = crate::sample::argmax(&lg);
            eprintln!("pos{pos} tok{tok} cpu_top={ac} gpu_top={ag}");
            assert_eq!(ac, ag, "pos {pos} cpu {ac} gpu {ag}");
        }
        let cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::qwen3moe::Qwen3Moe::new(&m, cfg3, 64).unwrap();
        let mut gpu2 = CudaQwen3Moe::new(&m, cfg4, 64).unwrap();
        let ids = [1u32, 266, 265, 277, 277];
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        let ac = crate::sample::argmax(&lc);
        let ag = crate::sample::argmax(&lg);
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
    }
}
