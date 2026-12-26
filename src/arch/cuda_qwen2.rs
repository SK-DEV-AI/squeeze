//! CUDA (SM86) qwen2 forward: same equations as arch::qwen2 CPU path.
//! Weights uploaded once at construction; activations/KV resident on GPU;
//! one host sync per token (logits dtoh) — CUDA graphs later (ZINC lesson:
//! stream discipline from day 1, no per-op syncs inside the step).

use crate::config::ArchConfig;
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

type Res<T> = Result<T, String>;
const SRC: &str = include_str!("cuda_kernels.cu");
/// sm_86 cubin produced by build.rs (nvcc at build time); empty when nvcc was
/// unavailable at build time — then the runtime NVRTC path below is used.
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cuda_kernels.cubin"));
const BLOCK: u32 = 256;

/// Load the kernel module: AOT cubin by default (build.rs), runtime NVRTC when
/// SQUEEZE_NVRTC is set (dev path), the cubin is empty, or cubin load fails
/// (e.g. driver/toolkit mismatch — PTX JIT via NVRTC is more portable).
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

type LayerIdx = crate::config::LayerTensors;

/// `CudaGraph` holds raw CUgraph pointers and is not `Send`, but `CudaQwen2`
/// must be (server `Decoder: Send`). Sending is safe here: the graph is only
/// ever touched under `&mut CudaQwen2` (capture/launch/drop are exclusive),
/// which is the external serialization cudarc's graph docs require.
struct GraphHandle(Option<CudaGraph>);
unsafe impl Send for GraphHandle {}

pub struct CudaQwen2 {
    cfg: ArchConfig,
    layers: Vec<LayerIdx>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    tensors_dev: Vec<CudaSlice<u8>>,
    ty_cache: Vec<u32>,
    fns: HashMap<&'static str, CudaFunction>,
    _module: Arc<cudarc::driver::CudaModule>,
    stream: Arc<CudaStream>,
    kv_cap: usize,
    freqs_main_dev: CudaSlice<f32>,
    freqs_swa_dev: Option<CudaSlice<f32>>,
    attn_main: f32,
    attn_swa: f32,
    // GPU buffers
    x: CudaSlice<f32>, h: CudaSlice<f32>, tmp: CudaSlice<f32>,
    q: CudaSlice<f32>, k: CudaSlice<f32>, v: CudaSlice<f32>, attn: CudaSlice<f32>,
    gate: CudaSlice<f32>, up: CudaSlice<f32>, mid: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    act_codes: CudaSlice<i8>,
    act_scales: CudaSlice<f32>,
    // Pre-converted bf16 activations for the cp.async GEMM path
    // (default on; SQUEEZE_MMA_BF16ACT=0 disables): persistent scratch, grown on demand, so a
    // queued GEMM never reads freed memory.
    act_bf16: CudaSlice<u16>,
    act_bf16_cap: usize,
    // GPU Q8_0 KV: [layer][pos][kv_dim] i8 codes + f32 scales [layer][pos][kv_dim/32]
    kv_k_codes: CudaSlice<i8>, kv_k_scales: CudaSlice<f32>,
    kv_v_codes: CudaSlice<i8>, kv_v_scales: CudaSlice<f32>,
    // Split-KV decode scratch: [heads][16 splits][hd] partials + m/l.
    part_acc: CudaSlice<f32>, part_m: CudaSlice<f32>, part_l: CudaSlice<f32>,
    // CUDA-graph decode state. dev_state[0]=token_id, dev_state[1]=pos, updated
    // per replay (one 8-byte async htod on the decode stream, before launch).
    // Bucket policy: a single graph covers the whole [0, kv_cap) pos range —
    // after the device-side token/pos transforms no launch geometry (grid,
    // block, shared) depends on pos (attention loop bounds are in-kernel), so
    // there is nothing to bucket by. Captured lazily after two warm tokens
    // (eager, then graph-kernel eager) and replayed until failure disables it.
    dev_state: CudaSlice<i32>,
    graph: GraphHandle,
    graph_stage: u8, // 0=warm token 1 (eager) next, 1=warm token 2 (graph kernels eager) next, 2=capture attempted
    graphs_enabled: bool,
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

impl CudaQwen2 {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        let nl = cfg.block_count as usize;
        Self::new_range(m, cfg, kv_cap, 0..nl)
    }

    /// Construct with only layers in `layer_range` uploaded (split offload):
    /// non-layer tensors upload iff needed by the range (embedding when the
    /// range starts at 0, head tensors when it ends at block_count).
    pub fn new_range(m: &Model, cfg: ArchConfig, kv_cap: usize, layer_range: std::ops::Range<usize>) -> Res<Self> {
        if cfg.arch != "qwen2" && cfg.arch != "qwen3" && cfg.arch != "llama" {
            return Err(format!("cuda qwen2 module: unsupported arch {}", cfg.arch));
        }
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        // Not ctx.default_stream(): the legacy null stream cannot be captured
        // (cuStreamBeginCapture -> CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED).
        // This module is single-stream by design, so own a real stream and
        // disable cudarc event tracking before allocating anything: with
        // tracking on, every launch would emit stream-wait/event-record calls
        // that are not capture-safe (same setup as cudarc's own graph test).
        let stream = ctx.new_stream().map_err(|e| e.to_string())?;
        unsafe { ctx.disable_event_tracking() };
        let module = load_kernel_module(&ctx)?;
        let mut fns = HashMap::new();
        for name in ["gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
                     "add_inplace_kernel", "silu_mul_kernel", "copy_f32_kernel", "rope_kernel",
                     "attn_kernel_q8", "attn_batched_kernel_q8", "attn_fa2_kernel_q8_128", "attn_fa2_kernel_q8_256", "attn_split_kernel_q8_128", "attn_split_kernel_q8_256", "attn_split_combine_kernel", "attn_kernel_q8s128", "quantize_q8_batched_kernel", "quantize_q8_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel",
                     "rmsnorm_batched_kernel", "rmsnorm_batched_bf16_kernel", "silu_mul_bf16_kernel", "attn_fa2_bf16_kernel_q8_128", "attn_fa2_bf16_kernel_q8_256", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128", "gemm_mma_128x128", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128", "gemm_mma_bf16x_64x256", "gemm_mma_bf16x_64x256w2", "gemm_mma_bf16x_64x128k64", "add_bias_batched_kernel", "qknorm_kernel", "gemv_q4k_int8_kernel",
                     "rope_batched_kernel", "copy_rows_dequant_kernel",
                     "copy_dequant_token_graph_kernel", "rope_kernel_graph",
                     "quantize_q8_kv_graph_kernel", "attn_kernel_q8_graph", "attn_kernel_q8s128_graph"] {
            let f = module.load_function(name).map_err(|e| e.to_string())?;
            fns.insert(name, f);
        }
        // upload weights for layers in range (+ globals as needed)
        let nl = cfg.block_count as usize;
        let upload_head = layer_range.end == nl;
        let need_embed = layer_range.start == 0;
        let mut tensors_dev = Vec::with_capacity(m.tensors().len());
        for t in m.tensors() {
            let needed = match t.name.strip_prefix("blk.") {
                Some(rest) => {
                    let li: usize = rest.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
                    layer_range.contains(&li)
                }
                None => {
                    if t.name == "token_embd.weight" { need_embed } else { upload_head }
                }
            };
            if needed {
                tensors_dev.push(stream.clone_htod(m.tensor_bytes(t)).map_err(|e| e.to_string())?);
            } else {
                tensors_dev.push(stream.alloc_zeros::<u8>(0).map_err(|e| e.to_string())?);
            }
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let layers = crate::config::resolve_layers(m, cfg.block_count)?;
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let kv_dim = (cfg.head_count_kv * cfg.head_dim()) as usize;
        let nl = cfg.block_count as usize;
        let (freqs_main, attn_main) = cfg.rope_freqs(cfg.rope_freq_base, cfg.head_dim() as usize);
        let freqs_main_dev = stream.clone_htod(&freqs_main[..]).map_err(|e| e.to_string())?;
        let (freqs_swa_dev, attn_swa) = match cfg.rope_freq_base_swa {
            Some(base_swa) => {
                let (fs, a) = cfg.rope_freqs(base_swa, cfg.head_dim() as usize);
                (Some(stream.clone_htod(&fs[..]).map_err(|e| e.to_string())?), a)
            }
            None => (None, 1.0),
        };
        let alloc_stream = stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let n_heads = cfg.head_count as usize;
        let hd_n = cfg.head_dim() as usize;
        Ok(CudaQwen2 {
            cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            tensors_dev, ty_cache: m.tensors().iter().map(|t| t.ty).collect(),
            fns, _module: module, stream, kv_cap, freqs_main_dev, freqs_swa_dev, attn_main, attn_swa,
            x: alloc(embd)?, h: alloc(embd)?, tmp: alloc(embd)?,
            q: alloc(n_heads * hd_n)?, k: alloc(kv_dim)?, v: alloc(kv_dim)?, attn: alloc(n_heads * hd_n)?,
            gate: alloc(ff)?, up: alloc(ff)?, mid: alloc(ff)?,
            logits: alloc(vocab)?,
            act_codes: alloc_stream.alloc_zeros::<i8>(8192).map_err(|e| e.to_string())?,
            act_scales: alloc(256)?,
            act_bf16: alloc_stream.alloc_zeros::<u16>(0).map_err(|e| e.to_string())?,
            act_bf16_cap: 0,
            kv_k_codes: alloc_stream.alloc_zeros::<i8>(nl * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_k_scales: alloc(nl * kv_cap * (kv_dim / 32))?,
            kv_v_codes: alloc_stream.alloc_zeros::<i8>(nl * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_v_scales: alloc(nl * kv_cap * (kv_dim / 32))?,
            part_acc: alloc(n_heads * 16 * hd_n)?,
            part_m: alloc(n_heads * 16)?,
            part_l: alloc(n_heads * 16)?,
            dev_state: alloc_stream.alloc_zeros::<i32>(2).map_err(|e| e.to_string())?,
            graph: GraphHandle(None),
            graph_stage: 0,
            // Escape hatch SQUEEZE_NO_GRAPHS=1; debug dtoh paths (SQUEEZE_DEBUG_LOGITS)
            // are host syncs and must never run inside capture, so they bypass graphs.
            graphs_enabled: std::env::var("SQUEEZE_NO_GRAPHS").map(|v| v == "0" || v.is_empty()).unwrap_or(true)
                && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_none(),
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn config(&self) -> &ArchConfig { &self.cfg }

    fn gemv(&self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>, rows: usize, cols: usize)
        -> Res<()>
    {
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        if ty == 14 && cols % 256 == 0 && cols <= 8192 {
            launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            launch!(self, "gemv_q6k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&self.tensors_dev[ti], &self.act_codes, &self.act_scales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
            launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            launch!(self, "gemv_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&self.tensors_dev[ti], &self.act_codes, &self.act_scales, y,
                     &rows_i, &cols_i, &ty, &row_bytes]);
            return Ok(());
        }
        if ty == 12 && cols % 256 == 0 && cols <= 8192 {
            launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            launch!(self, "gemv_q4k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&self.tensors_dev[ti], &self.act_codes, &self.act_scales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        launch!(self, "gemv_kernel", (rows as u32, 1, 1), BLOCK, 0,
                [&self.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes]);
        Ok(())
    }
    fn ty_of(&self, ti: usize) -> u32 {
        // stored during construction via tensor metadata cache below
        self.ty_cache[ti]
    }
    fn row_bytes(&self, ti: usize, cols: usize) -> usize {
        let (per, bb, _) = crate::gguf::type_block(self.ty_of(ti)).unwrap();
        cols / per as usize * bb as usize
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
    /// bf16-activation cp.async GEMM path gate (single source of truth for
    /// producer fusion + GEMM dispatch): DEFAULT ON (measured 1.34x @541 /
    /// 1.15x @2161 prefill, bitwise-identical MMA inputs — coordinator flip
    /// after lane's 1.35x bar missed by 0.7%); SQUEEZE_MMA_BF16ACT=0
    /// disables; SQUEEZE_NO_MMA always wins (scalar path is f32).
    fn bf16act_enabled(&self) -> bool {
        std::env::var_os("SQUEEZE_NO_MMA").is_none()
            && std::env::var("SQUEEZE_MMA_BF16ACT")
                .map(|v| v != "0").unwrap_or(true)
    }
    /// bf16x tile selection (BN256/BK64 exploration): SQUEEZE_MMA_CFG=
    /// 64x256 | 64x256w2 | 64x128k64 pick prototype tiles; anything else
    /// (incl. unset) is the shipped 64x128 default. Only the bf16act paths
    /// consult this; the classic MMA dispatch below ignores the new values.
    fn bf16x_tile(&self) -> (&'static str, u32, u32) {
        match std::env::var("SQUEEZE_MMA_CFG").ok().as_deref() {
            Some("64x256") => ("gemm_mma_bf16x_64x256", 64, 256),
            Some("64x256w2") => ("gemm_mma_bf16x_64x256w2", 64, 256),
            Some("64x128k64") => ("gemm_mma_bf16x_64x128k64", 64, 128),
            _ => ("gemm_mma_bf16x_64x128", 64, 128),
        }
    }
    /// GEMM with pre-converted bf16 activations (producer-fused path).
    fn gemm_batched_bf16(&self, ti: usize, xb: &CudaSlice<u16>, y: &CudaSlice<f32>,
                         rows: usize, cols: usize, t_count: usize) -> Res<()> {
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        let (name, bm, bn) = self.bf16x_tile();
        let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
        launch!(self, name, grid, BLOCK, 0,
                [&self.tensors_dev[ti], xb, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
        Ok(())
    }
    fn gemm_batched(&mut self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>,
                    rows: usize, cols: usize, t_count: usize) -> Res<()> {
        if cols % 32 != 0 { return Err("gemm_batched: cols%32!=0".into()); }
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        if cols % 32 == 0 && std::env::var_os("SQUEEZE_NO_MMA").is_none() {
            // Prefill staging (bf16act path, default on): producers write
            // bf16 activations, staged via cp.async in a 64x128 MMA tile.
            // Bit-identical numerics to the classic path by construction
            // (same bf16 rounding, same weight staging). Remaining f32
            // inputs reaching here are ones no producer fusion covers
            // (lm head on the all-logits path).
            if self.bf16act_enabled() {
                let n = t_count * cols;
                if n > self.act_bf16_cap {
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    self.act_bf16 = unsafe { self.stream.alloc::<u16>(n) }.map_err(|e| e.to_string())?;
                    self.act_bf16_cap = n;
                }
                let n_i = n as i32;
                let n4 = (n / 4) as u32;
                let cgrid = (((n4 + BLOCK - 1) / BLOCK).min(2048), 1, 1);
                launch!(self, "f32_to_bf16_kernel", cgrid, BLOCK, 0,
                        [x, &self.act_bf16, &n_i]);
                let (name, bm, bn) = self.bf16x_tile();
                let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
                launch!(self, name, grid, BLOCK, 0,
                        [&self.tensors_dev[ti], &self.act_bf16, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
                return Ok(());
            }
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

    #[cfg(test)]
    pub fn test_rmsnorm(&self, x: &[f32], w: &[f32]) -> Result<Vec<f32>, String> {
        let xs = self.stream.clone_htod(x).map_err(|e| e.to_string())?;
        let ws = self.stream.clone_htod(w).map_err(|e| e.to_string())?;
        let out = self.stream.alloc_zeros::<f32>(x.len()).map_err(|e| e.to_string())?;
        let ty: i32 = 0;
        let ni = x.len() as i32;
        let eps: f32 = 1e-6;
        let f = self.fns.get("rmsnorm_kernel").unwrap();
        let mut b = self.stream.launch_builder(f);
        b.arg(&xs); b.arg(&ws); b.arg(&ty); b.arg(&out); b.arg(&ni); b.arg(&eps);
        unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }
            .map_err(|e| e.to_string())?;
        self.stream.clone_dtoh(&out).map_err(|e| e.to_string())
    }

    /// Enqueue the device-side [token_id, pos] pair graph kernels read.
    /// cudarc's memcpy_htod consumes the host source within the call.
    fn update_dev_state(&mut self, token_id: u32, pos: usize) -> Res<()> {
        let vals = [token_id as i32, pos as i32];
        self.stream.memcpy_htod(&vals[..], &mut self.dev_state).map_err(|e| e.to_string())
    }

    /// Capture the decode step (graph-kernel launches only, no execution, no
    /// host syncs) into `self.graph`. Any failure disables graphs permanently
    /// for this instance; the caller has already produced correct logits
    /// eagerly for the current token, so failure only costs future speed.
    fn try_capture_graph(&mut self, token_id: u32, pos: usize) {
        use cudarc::driver::sys;
        // dev_state values must be enqueued BEFORE capture begins: inside the
        // graph they would be recorded as a memcpy from this stack array.
        if self.update_dev_state(token_id, pos).is_err() {
            self.graphs_enabled = false;
            return;
        }
        if let Err(e) = self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
            eprintln!("squeeze: cuda graph begin_capture failed ({e}); continuing eager");
            self.graphs_enabled = false;
            return;
        }
        let launched = self.forward_token_launch(token_id, pos, true, 0..self.layers.len(), true);
        if let Err(e) = launched {
            eprintln!("squeeze: cuda graph capture launch failed ({e}); continuing eager");
            // Terminate the (invalidated) capture so the stream is usable again.
            let _ = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
            let _ = self.stream.synchronize();
            self.graphs_enabled = false;
            return;
        }
        match self.stream.end_capture(sys::CUgraphInstantiate_flags(0)) {
            Ok(Some(g)) => {
                if let Err(e) = g.upload() {
                    eprintln!("squeeze: cuda graph upload failed ({e}); continuing eager");
                    self.graphs_enabled = false;
                    return;
                }
                self.graph.0 = Some(g);
            }
            Ok(None) => {
                eprintln!("squeeze: cuda graph capture produced no graph; continuing eager");
                self.graphs_enabled = false;
            }
            Err(e) => {
                eprintln!("squeeze: cuda graph end_capture failed ({e}); continuing eager");
                self.graphs_enabled = false;
            }
        }
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<Vec<f32>> {
        if pos >= self.kv_cap { return Err("kv cap exceeded".into()); }
        // Long-context decode uses split-KV eager path (graphs bypassed).
        let split_active = pos >= 4096 && matches!(self.cfg.head_dim(), 128 | 256)
            && std::env::var_os("SQUEEZE_NO_SPLITKV").is_none();
        if self.graphs_enabled && !split_active {
            if self.graph.0.is_some() {
                // Replay: update device token/pos, launch, logits dtoh stays
                // outside the graph (one sync per token, as eager).
                self.update_dev_state(token_id, pos)?;
                let g = self.graph.0.as_ref().unwrap();
                if let Err(e) = g.launch() {
                    eprintln!("squeeze: cuda graph launch failed ({e}); falling back to eager");
                    self.graph.0 = None;
                    self.graphs_enabled = false;
                } else {
                    return self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string());
                }
            } else if self.graph_stage == 0 {
                // Warm token 1: execute the classic eager kernels once so every
                // kernel in the module is loaded before any capture attempt.
                self.forward_token_launch(token_id, pos, false, 0..self.layers.len(), true)?;
                let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.graph_stage = 1;
                return Ok(logits);
            } else if self.graph_stage == 1 {
                // Warm token 2: execute the graph-kernel variants eagerly (this
                // is the token's real execution, not extra work), then capture
                // the same launch sequence record-only for replay from token 3.
                self.update_dev_state(token_id, pos)?;
                self.forward_token_launch(token_id, pos, true, 0..self.layers.len(), true)?;
                let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.try_capture_graph(token_id, pos);
                self.graph_stage = 2;
                return Ok(logits);
            }
        }
        self.forward_token_launch(token_id, pos, false, 0..self.layers.len(), true)?;
        self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }

    /// Split-decode suffix: hidden state preset from host (CPU prefix),
    /// runs layers in `range` (must end at block_count) + head. Eager only.
    pub fn forward_token_suffix(&mut self, x_host: &[f32], pos: usize, range: std::ops::Range<usize>) -> Res<Vec<f32>> {
        if x_host.len() != self.x.len() { return Err("hidden size mismatch".into()); }
        self.stream.memcpy_htod(x_host, &mut self.x).map_err(|e| e.to_string())?;
        self.forward_token_launch(0, pos, false, range, false)?;
        self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }

    /// All decode launches, no dtoh. `graph_mode` selects the variants whose
    /// token/pos inputs live in device memory (capture-safe); the classic
    /// variants bake host values into launches and are used eagerly.
    fn forward_token_launch(&mut self, token_id: u32, pos: usize, graph_mode: bool,
                            range: std::ops::Range<usize>, embed: bool) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let _ = eps;
        // embedding (skipped for split suffix: hidden state preset by caller)
        if embed {
            let ty = self.ty_of(self.tok_embd) as i32;
            let rb = self.row_bytes(self.tok_embd, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            if graph_mode {
                // Row offset computed in-kernel from the device token buffer:
                // the launch pointer (whole embedding table) is capture-constant.
                let tok_view = self.dev_state.slice(0..1);
                let rb_i = rb as i32;
                launch!(self, "copy_dequant_token_graph_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.tensors_dev[self.tok_embd], &tok_view, &mut self.x, &ty, &cols_i, &rb_i]);
            } else {
                let row = self.tensors_dev[self.tok_embd].slice(
                    token_id as usize * rb..(token_id as usize + 1) * rb);
                launch!(self, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&row, &mut self.x, &ty, &cols_i]);
            }
            if !graph_mode && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let xh: Vec<f32> = self.stream.clone_dtoh(&self.x).map_err(|e| e.to_string())?;
                let ms: f32 = xh.iter().map(|v| v * v).sum::<f32>() / xh.len() as f32;
                eprintln!("emb tok={token_id} x[0..4]={:?} x[32..36]={:?} x[100..104]={:?} ms={ms}", &xh[..4], &xh[32..36], &xh[100..104]);
            }
        }
        for li in range.clone() {
            // need owned layer copy (Copy)
            let (l_attn_norm, l_q, l_qb, l_k, l_kb, l_v, l_vb, l_out, l_fn, l_gate, l_up, l_down, l_qn, l_kn) = {
                let l = self.layers[li];
                (l.attn_norm, l.attn_q, l.attn_q_b, l.attn_k, l.attn_k_b, l.attn_v, l.attn_v_b,
                 l.attn_out, l.ffn_norm, l.ffn_gate, l.ffn_up, l.ffn_down, l.attn_q_norm, l.attn_k_norm)
            };
            self.rmsnorm(&self.x, l_attn_norm, &self.h, embd)?;
            self.gemv(l_q, &self.h, &self.q, embd, embd)?;
            if !graph_mode && li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let hh: Vec<f32> = self.stream.clone_dtoh(&self.h).map_err(|e| e.to_string())?;
                let qq: Vec<f32> = self.stream.clone_dtoh(&self.q).map_err(|e| e.to_string())?;
                eprintln!("L0 h[0..4]={:?} q[0..4]={:?}", &hh[..4], &qq[..4]);
            }
            self.bias(l_qb, &self.q, embd)?;
            self.gemv(l_k, &self.h, &self.k, kv_dim, embd)?;
            self.bias(l_kb, &self.k, kv_dim)?;
            self.gemv(l_v, &self.h, &self.v, kv_dim, embd)?;
            self.bias(l_vb, &self.v, kv_dim)?;
            self.qknorm(l_qn, &self.q, heads, hd, embd, 1)?;
            self.qknorm(l_kn, &self.k, kv_heads, hd, kv_dim, 1)?;
            // rope q,k
            {
                let use_swa = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
                let freqs_dev: &CudaSlice<f32> = if use_swa { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev };
                let attn_f = if use_swa { self.attn_swa } else { self.attn_main };
                let (h_i, hd_i) = (heads as i32, hd as i32);
                let pairs = (heads * hd / 2) as u32;
                if graph_mode {
                    let pos_view = self.dev_state.slice(1..2);
                    launch!(self, "rope_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.q, &h_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                    let (kh_i, pairs_k) = (kv_heads as i32, (kv_heads * hd / 2) as u32);
                    launch!(self, "rope_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.k, &kh_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                } else {
                    let pos_i = pos as i32;
                    launch!(self, "rope_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.q, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                    let (kh_i, pairs_k) = (kv_heads as i32, (kv_heads * hd / 2) as u32);
                    launch!(self, "rope_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.k, &kh_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                }
            }
            // kv store (Q8_0 quantize)
            {
                let ni = kv_dim as i32;
                let nps = (kv_dim / 32) as u32;
                if graph_mode {
                    // Destination row from device pos; layer offsets are
                    // capture-constant scalars, pointers are the full buffers.
                    let pos_view = self.dev_state.slice(1..2);
                    let co = (li * self.kv_cap * kv_dim) as i64;
                    let so = (li * self.kv_cap * (kv_dim / 32)) as i64;
                    launch!(self, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                            [&self.k, &self.kv_k_codes, &self.kv_k_scales, &co, &so, &pos_view, &ni]);
                    launch!(self, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                            [&self.v, &self.kv_v_codes, &self.kv_v_scales, &co, &so, &pos_view, &ni]);
                } else {
                    let off = (li * self.kv_cap + pos) * kv_dim;
                    let soff = (li * self.kv_cap + pos) * (kv_dim / 32);
                    let mut kd = self.kv_k_codes.slice_mut(off..off + kv_dim);
                    let mut ks = self.kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                    launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                    let mut vd = self.kv_v_codes.slice_mut(off..off + kv_dim);
                    let mut vs = self.kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                    launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
                }
            }
            // attention: grid (heads), KV pointers sliced to this layer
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
                let use_split = !graph_mode && pos >= 4096 && (hd == 128 || hd == 256)
                    && std::env::var_os("SQUEEZE_NO_SPLITKV").is_none();
                if use_split {
                    let start0 = match self.cfg.layer_window(li) {
                        Some(w) => (pos + 1).saturating_sub(w as usize),
                        None => 0,
                    } as i32;
                    let visible = pos as i32 - start0 + 1;
                    let splits = ((visible + 1023) / 1024).clamp(1, 16);
                    let pname = if hd == 128 { "attn_split_kernel_q8_128" } else { "attn_split_kernel_q8_256" };
                    let (pos_i2, splits_i) = (pos as i32, splits);
                    launch!(self, pname, (heads as u32 * splits as u32, 1, 1), 128, 0,
                            [&self.q, &kk, &ks, &vv, &vs, &mut self.part_acc, &mut self.part_m, &mut self.part_l,
                             &pos_i2, &start0, &splits_i, &hd_i, &group, &kvd_i, &scale, &swin, &softcap0]);
                    launch!(self, "attn_split_combine_kernel", (heads as u32, 1, 1), 128, 0,
                            [&self.part_acc, &self.part_m, &self.part_l, &mut self.attn, &hd_i, &splits_i]);
                } else if graph_mode {
                    let pos_view = self.dev_state.slice(1..2);
                    let aname = if hd == 128 { "attn_kernel_q8s128_graph" } else { "attn_kernel_q8_graph" };
                    launch!(self, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                             &pos_view, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                } else {
                    let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                    launch!(self, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                             &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                }
            }
            self.gemv(l_out, &self.attn, &self.tmp, embd, embd)?;
            self.add_inplace(&self.x, &self.tmp, embd)?;
            self.rmsnorm(&self.x, l_fn, &self.h, embd)?;
            self.gemv(l_gate, &self.h, &self.gate, ff, embd)?;
            self.gemv(l_up, &self.h, &self.up, ff, embd)?;
            {
                let ni = ff as i32;
                let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
                launch!(self, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.gate, &self.up, &mut self.mid, &ni]);
            }
            self.gemv(l_down, &self.mid, &self.tmp, embd, ff)?;
            self.add_inplace(&self.x, &self.tmp, embd)?;
            if !graph_mode && li < 3 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let xx: Vec<f32> = self.stream.clone_dtoh(&self.x).map_err(|e| e.to_string())?;
                eprintln!("GPU L{li} x[0..4]={:?}", &xx[..4]);
            }
        }
        self.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.bias(self.output_bias, &self.logits, self.vocab)?;
        Ok(())
    }

    /// Batched prefill over all prompt tokens; returns last-token logits.
    pub fn forward_prompt_cuda(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        Ok(self.forward_prompt_cuda_inner(ids, start_pos, false, 0..self.layers.len(), None)?.0)
    }
    pub fn forward_prompt_cuda_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        Ok(self.forward_prompt_cuda_inner(ids, start_pos, true, 0..self.layers.len(), None)?.0)
    }
    /// Batched prompt over a layer range (split decode). With x_in=None the
    /// embedding is computed here; returns (logits-if-final-range, hidden).
    pub fn forward_prompt_cuda_range(&mut self, ids: &[u32], start_pos: usize, all_logits: bool,
                                     range: std::ops::Range<usize>, x_in: Option<&[f32]>) -> Res<(Vec<f32>, Vec<f32>)> {
        self.forward_prompt_cuda_inner(ids, start_pos, all_logits, range, x_in)
    }
    fn forward_prompt_cuda_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool,
                                 range: std::ops::Range<usize>, x_in: Option<&[f32]>) -> Res<(Vec<f32>, Vec<f32>)> {
        let t_count = ids.len();
        if t_count == 0 { return Err("empty prompt".into()); }
        if start_pos + t_count > self.kv_cap { return Err("kv cap exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let alloc = |n: usize| self.stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut qbuf = alloc(t_count * embd)?;
        let mut kbuf = alloc(t_count * kv_dim)?;
        let vbuf = alloc(t_count * kv_dim)?;
        let mut abuf = alloc(t_count * embd)?;
        let gbuf = alloc(t_count * ff)?;
        let ubuf = alloc(t_count * ff)?;
        let mut mbuf = alloc(t_count * ff)?;
        // Producer-fused bf16 activations (iteration 2): norms/silu/FA2 write
        // bf16 directly, eliminating per-GEMM convert passes for qkv,
        // gate/up and down inputs. Values are bit-identical to converting
        // the f32 producer outputs (same pack_bf16_pair rounding).
        let bf16act = self.bf16act_enabled();
        let alloc16 = |n: usize| self.stream.alloc_zeros::<u16>(n).map_err(|e| e.to_string());
        let mut hbf16 = if bf16act { alloc16(t_count * embd)? } else { alloc16(0)? };
        let mut abf16 = if bf16act { alloc16(t_count * embd)? } else { alloc16(0)? };
        let mut mbf16 = if bf16act { alloc16(t_count * ff)? } else { alloc16(0)? };
        let fa2_ok = (hd == 128 || hd == 256) && std::env::var_os("SQUEEZE_NO_FA2").is_none();
        let fa2_bf16 = bf16act && fa2_ok;
        // embedding rows (or caller-provided hidden states for split decode)
        if let Some(xin) = x_in {
            if xin.len() != t_count * embd { return Err("prompt x_in size mismatch".into()); }
            self.stream.memcpy_htod(xin, &mut xbuf).map_err(|e| e.to_string())?;
        } else {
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
        for li in range.clone() {
            let l = self.layers[li];
            let use_swa_rope = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
            let attn_f = if use_swa_rope { self.attn_swa } else { self.attn_main };
            // rmsnorm batched x -> h (bf16 directly when fused path is on)
            {
                let ty = self.ty_of(l.attn_norm) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                if bf16act {
                    launch!(self, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.attn_norm], &ty, &mut hbf16, &ni, &eps, &stride]);
                } else {
                    launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
                }
            }
            if bf16act {
                self.gemm_batched_bf16(l.attn_q, &hbf16, &qbuf, embd, embd, t_count)?;
                self.gemm_batched_bf16(l.attn_k, &hbf16, &kbuf, kv_dim, embd, t_count)?;
                self.gemm_batched_bf16(l.attn_v, &hbf16, &vbuf, kv_dim, embd, t_count)?;
            } else {
                self.gemm_batched(l.attn_q, &hbuf, &qbuf, embd, embd, t_count)?;
                self.gemm_batched(l.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count)?;
                self.gemm_batched(l.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count)?;
            }
            self.bias_batched(l.attn_q_b, &qbuf, embd, t_count)?;
            self.bias_batched(l.attn_k_b, &kbuf, kv_dim, t_count)?;
            self.bias_batched(l.attn_v_b, &vbuf, kv_dim, t_count)?;
            self.qknorm(l.attn_q_norm, &qbuf, heads, hd, embd, t_count)?;
            self.qknorm(l.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
            // rope batched q,k
            {
                let (h_i, hd_i, pos_i, stride_q) = (heads as i32, hd as i32, start_pos as i32, embd as i32);
                let pairs = (t_count * heads * hd / 2) as u32;
                let pairs_i = pairs as i32;
                launch!(self, "rope_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut qbuf, &h_i, &hd_i, &pos_i, if use_swa_rope { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev }, &attn_f, &stride_q, &pairs_i]);
                let (kh_i, stride_k) = (kv_heads as i32, kv_dim as i32);
                let pairs_k = (t_count * kv_heads * hd / 2) as u32;
                let pairs_k_i = pairs_k as i32;
                launch!(self, "rope_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut kbuf, &kh_i, &hd_i, &pos_i, if use_swa_rope { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev }, &attn_f, &stride_k, &pairs_k_i]);
            }
            // kv store batched (Q8_0 quantize)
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
            // attention batched: grid (heads, t_count)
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
                // Batched (prefill) attention: FA2 query-blocked kernel for
                // hd 128/256 (KV tiles staged once per 16-query block); direct
                // kernel fallback for other head dims.
                let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                let softcap0 = 0.0f32;
                if fa2_ok {
                    let t_i = t_count as i32;
                    let grid_y = ((t_count as u32) + 15) / 16;
                    if fa2_bf16 {
                        let fa2name = if hd == 128 { "attn_fa2_bf16_kernel_q8_128" } else { "attn_fa2_bf16_kernel_q8_256" };
                        launch!(self, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abf16, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &embd_i]);
                    } else {
                        let fa2name = if hd == 128 { "attn_fa2_kernel_q8_128" } else { "attn_fa2_kernel_q8_256" };
                        launch!(self, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &embd_i]);
                    }
                } else {
                    launch!(self, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                            [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &embd_i, &swin, &softcap0]);
                }
            }
            if fa2_bf16 {
                self.gemm_batched_bf16(l.attn_out, &abf16, &hbuf, embd, embd, t_count)?;
            } else {
                // f32 abuf: gemm_batched's internal convert handles bf16act.
                self.gemm_batched(l.attn_out, &abuf, &hbuf, embd, embd, t_count)?;
            }
            self.add_inplace(&xbuf, &hbuf, t_count * embd)?;
            // ffn
            {
                let ty = self.ty_of(l.ffn_norm) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                if bf16act {
                    launch!(self, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.ffn_norm], &ty, &mut hbf16, &ni, &eps, &stride]);
                } else {
                    launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.ffn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
                }
            }
            if bf16act {
                self.gemm_batched_bf16(l.ffn_gate, &hbf16, &gbuf, ff, embd, t_count)?;
                self.gemm_batched_bf16(l.ffn_up, &hbf16, &ubuf, ff, embd, t_count)?;
            } else {
                self.gemm_batched(l.ffn_gate, &hbuf, &gbuf, ff, embd, t_count)?;
                self.gemm_batched(l.ffn_up, &hbuf, &ubuf, ff, embd, t_count)?;
            }
            {
                let ni = (t_count * ff) as i32;
                if bf16act {
                    let grid = ((((t_count * ff) / 2) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "silu_mul_bf16_kernel", (grid, 1, 1), BLOCK, 0,
                            [&gbuf, &ubuf, &mut mbf16, &ni]);
                } else {
                    let grid = (((t_count * ff) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&gbuf, &ubuf, &mut mbuf, &ni]);
                }
            }
            if bf16act {
                self.gemm_batched_bf16(l.ffn_down, &mbf16, &hbuf, embd, ff, t_count)?;
            } else {
                self.gemm_batched(l.ffn_down, &mbuf, &hbuf, embd, ff, t_count)?;
            }
            self.add_inplace(&xbuf, &hbuf, t_count * embd)?;
        }
        if range.end != self.layers.len() {
            // Split-decode prefix on GPU (unused by current hybrid wiring,
            // which runs the prefix on CPU): hidden states back to host.
            let x = self.stream.clone_dtoh(&xbuf).map_err(|e| e.to_string())?;
            return Ok((Vec::new(), x));
        }
        // final norm (all rows into h)
        {
            let ty = self.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            let stride = embd as i32;
            launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
        }
        if all_logits {
            let all = self.stream.alloc_zeros::<f32>(t_count * self.vocab)
                .map_err(|e| e.to_string())?;
            self.gemm_batched(self.output, &hbuf, &all, self.vocab, embd, t_count)?;
            self.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
            return Ok((self.stream.clone_dtoh(&all).map_err(|e| e.to_string())?, Vec::new()));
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
        Ok((self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?, Vec::new()))
    }
}

/// Split CPU/GPU decoder (U4 v1): CPU runs layers [0, split), GPU runs
/// [split, end) + head. One hidden-state handoff per token/prompt.
pub struct HybridQwen2<'m> {
    cpu: crate::arch::qwen2::Qwen2<'m>,
    gpu: CudaQwen2,
    split: usize,
}

impl<'m> HybridQwen2<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize, split: usize) -> Res<Self> {
        let nl = cfg.block_count as usize;
        if split == 0 || split >= nl {
            return Err(format!("hybrid split {split} out of range 1..{nl}"));
        }
        let cpu = crate::arch::qwen2::Qwen2::new(m, cfg.clone(), kv_cap)?;
        let gpu = CudaQwen2::new_range(m, cfg, kv_cap, split..nl)?;
        Ok(HybridQwen2 { cpu, gpu, split })
    }
    pub fn vocab(&self) -> usize { self.gpu.vocab() }
    pub fn forward_token_h(&mut self, token_id: u32, pos: usize) -> Res<Vec<f32>> {
        self.cpu.embed_pos(token_id, pos)?;
        self.cpu.run_layers(0..self.split, pos)?;
        let x = self.cpu.take_hidden();
        let nl = self.gpu.cfg.block_count as usize;
        self.gpu.forward_token_suffix(&x, pos, self.split..nl)
    }
    pub fn forward_prompt_h(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        let (_, x) = self.cpu.forward_prompt_range(ids, start_pos, all_logits, 0..self.split, None)?;
        let nl = self.gpu.cfg.block_count as usize;
        let (logits, _) = self.gpu.forward_prompt_cuda_range(ids, start_pos, all_logits, self.split..nl, Some(&x))?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "needs GPU + model file: run with --ignored"]
    fn gpu_matches_cpu_logits() {
        let path = "/home/sk/inference-research/models/qwen2.5-0.5b-instruct-q4_k_m.gguf";
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::qwen2::Qwen2::new(&m, cfg, 64).unwrap();
        let mut gpu = CudaQwen2::new(&m, cfg2, 64).unwrap();
        for (pos, tok) in [785u32, 2701].iter().enumerate() {
            let lc = cpu.forward_token(*tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(*tok, pos).unwrap();
            let ac = crate::sample::argmax(&lc);
            let ag = crate::sample::argmax(&lg);
            eprintln!("pos{pos} tok{tok} cpu_top={ac} gpu_top={ag} cpu_logit[ac]={} gpu_logit[ac]={} gpu_logit[ag]={}",
                lc[ac as usize], lg[ac as usize], lg[ag as usize]);
            assert_eq!(ac, ag, "pos {pos} cpu {ac} gpu {ag}");
        }
        // batched prefill comparison on a fresh pair of models
        let cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::qwen2::Qwen2::new(&m, cfg3, 64).unwrap();
        let mut gpu2 = CudaQwen2::new(&m, cfg4, 64).unwrap();
        let ids = [785u32, 6722, 315, 9625, 374];
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        let ac = crate::sample::argmax(&lc);
        let ag = crate::sample::argmax(&lg);
        let maxdiff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("prompt cpu_top={ac} gpu_top={ag} maxdiff={maxdiff} cpu_logit[ac]={} gpu_logit[ac]={}",
            lc[ac as usize], lg[ac as usize]);
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
    }
    #[test]
    #[ignore = "needs GPU: run with --ignored"]
    fn rmsnorm_gpu() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let module = load_kernel_module(&ctx).unwrap();
        let f = module.load_function("rmsnorm_kernel").unwrap();
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32, 1.0, 1.0, 1.0];
        let xs = stream.clone_htod(&x[..]).unwrap();
        let ws = stream.clone_htod(&w[..]).unwrap();
        let out = stream.alloc_zeros::<f32>(4).unwrap();
        let ty: i32 = 0;
        let ni: i32 = 4;
        let eps: f32 = 1e-6;
        let mut b = stream.launch_builder(&f);
        b.arg(&xs); b.arg(&ws); b.arg(&ty); b.arg(&out); b.arg(&ni); b.arg(&eps);
        unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let got: Vec<f32> = stream.clone_dtoh(&out).unwrap();
        let inv = (30.0f32 / 4.0 + 1e-6).sqrt().recip();
        for i in 0..4 { assert!((got[i] - x[i] * inv).abs() < 1e-5, "i{i}: {} vs {}", got[i], x[i] * inv); }
        // n=896 case
        let x2: Vec<f32> = (0..896).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let w2 = vec![1.0f32; 896];
        let xs2 = stream.clone_htod(&x2[..]).unwrap();
        let ws2 = stream.clone_htod(&w2[..]).unwrap();
        let out2 = stream.alloc_zeros::<f32>(896).unwrap();
        let ni2: i32 = 896;
        let mut b2 = stream.launch_builder(&f);
        b2.arg(&xs2); b2.arg(&ws2); b2.arg(&ty); b2.arg(&out2); b2.arg(&ni2); b2.arg(&eps);
        unsafe { b2.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let got2: Vec<f32> = stream.clone_dtoh(&out2).unwrap();
        let ms: f32 = x2.iter().map(|v| v * v).sum::<f32>() / 896.0;
        let inv2 = (ms + 1e-6).sqrt().recip();
        eprintln!("n896 got[0]={} expect={}", got2[0], x2[0] * inv2);
        for i in 0..896 { assert!((got2[i] - x2[i] * inv2).abs() < 1e-4, "i{i}: {} vs {}", got2[i], x2[i] * inv2); }
        // real model tensors: embedding row 785 + blk.0 attn_norm
        let m = crate::gguf::Model::open(std::path::Path::new(
            "/home/sk/inference-research/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")).unwrap();
        let emb = m.tensor("token_embd.weight").unwrap();
        let (per, bb, _) = crate::gguf::type_block(emb.ty).unwrap();
        let rb = emb.dims[0] as usize / per as usize * bb as usize;
        let mut x3 = vec![0f32; 896];
        crate::quant::dequant_row(emb.ty, &m.tensor_bytes(emb)[785 * rb..786 * rb], &mut x3).unwrap();
        let nw = m.tensor("blk.0.attn_norm.weight").unwrap();
        let xs3 = stream.clone_htod(&x3[..]).unwrap();
        let ws3 = stream.clone_htod(m.tensor_bytes(nw)).unwrap();
        let out3 = stream.alloc_zeros::<f32>(896).unwrap();
        let mut b3 = stream.launch_builder(&f);
        b3.arg(&xs3); b3.arg(&ws3); b3.arg(&ty); b3.arg(&out3); b3.arg(&ni2); b3.arg(&eps);
        unsafe { b3.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let got3: Vec<f32> = stream.clone_dtoh(&out3).unwrap();
        let mut w3 = vec![0f32; 896];
        crate::quant::dequant_row(nw.ty, m.tensor_bytes(nw), &mut w3).unwrap();
        let ms3: f32 = x3.iter().map(|v| v * v).sum::<f32>() / 896.0;
        let inv3 = (ms3 + 1e-6).sqrt().recip();
        eprintln!("real got[0..3]={:?} expect={:?}", &got3[..3], &x3[..3].iter().zip(&w3[..3]).map(|(a, b)| a * inv3 * b).collect::<Vec<_>>());
        for i in 0..896 {
            assert!((got3[i] - x3[i] * inv3 * w3[i]).abs() < 1e-4, "i{i}: {} vs {}", got3[i], x3[i] * inv3 * w3[i]);
        }
    }
}
