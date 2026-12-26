//! CUDA (SM86) qwen35 hybrid forward: same equations as arch::qwen35 CPU
//! path. GDN layers use new `q35_*` kernels (conv1d state update, delta-rule
//! scan, gated norm — eager only in v1; decode graphs are a follow-up: the
//! scan/conv kernels are already capture-shaped (all args constant, state
//! in persistent device buffers), only rope/attn/KV-store/embed need the
//! dev_state variants that already exist for qwen2/gemma plus a partial-rope
//! graph variant). Full-attention layers reuse the existing Q8-KV/FA2
//! machinery after a q/gate de-interleave split.

use crate::config::{ArchConfig, GdnCfg, HybridLayerTensors, LayerKind, MtpTensors};
use crate::gguf::{Model, TensorInfo};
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
/// SQUEEZE_NVRTC is set (dev path), the cubin is empty, or cubin load fails.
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

/// `CudaGraph` holds raw CUgraph pointers and is not `Send`, but `CudaQwen35`
/// must be (server `Decoder: Send`). Sending is safe here: the graph is only
/// ever touched under `&mut CudaQwen35` (capture/launch/drop are exclusive),
/// which is the external serialization cudarc's graph docs require.
struct GraphHandle(Option<CudaGraph>);
unsafe impl Send for GraphHandle {}

pub struct CudaQwen35 {
    cfg: ArchConfig,
    layers: Vec<HybridLayerTensors>,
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
    freqs_dev: CudaSlice<f32>,
    rope_attn: f32,
    // GDN geometry (dk == dv asserted at load, mirrors CPU module).
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    d_conv: usize,
    n_rot: usize,
    attn_scale: f32,
    kv_slot_of_layer: Vec<Option<usize>>,
    gdn_slot_of_layer: Vec<Option<usize>>,
    // GPU buffers (decode scratch; prefill allocs per call like siblings)
    x: CudaSlice<f32>, h: CudaSlice<f32>, tmp: CudaSlice<f32>,
    qgate: CudaSlice<f32>, q: CudaSlice<f32>, gate_attn: CudaSlice<f32>,
    k: CudaSlice<f32>, v: CudaSlice<f32>, attn: CudaSlice<f32>,
    gate: CudaSlice<f32>, up: CudaSlice<f32>, mid: CudaSlice<f32>,
    qkvz: CudaSlice<f32>, u_buf: CudaSlice<f32>, ba: CudaSlice<f32>,
    beta_buf: CudaSlice<f32>, alpha_buf: CudaSlice<f32>, zbuf: CudaSlice<f32>,
    beta_raw: CudaSlice<f32>, alpha_raw: CudaSlice<f32>,
    qkv_post: CudaSlice<f32>, o_buf: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    act_codes: CudaSlice<i8>,
    act_scales: CudaSlice<f32>,
    // bf16 conversion scratch (convert-inside GEMM fallbacks; mirrors
    // CudaQwen2's fused bf16-activation prefill staging).
    act_bf16: CudaSlice<u16>,
    act_bf16_cap: usize,
    // GPU Q8_0 KV for full-attention layers only (compact slots):
    // [slot][pos][kv_dim] i8 codes + f32 scales [slot][pos][kv_dim/32]
    kv_k_codes: CudaSlice<i8>, kv_k_scales: CudaSlice<f32>,
    kv_v_codes: CudaSlice<i8>, kv_v_scales: CudaSlice<f32>,
    // Recurrent state: [g][hv][dv][dk] f32 + conv history [g][K-1][conv_dim].
    gdn_state: CudaSlice<f32>,
    conv_hist: CudaSlice<f32>,
    state_pos: usize,
    // Device-side snapshot slot (d2d on the same stream; the dtoh snapshot
    // would stall the async stream on the MTP verify hot path).
    gdn_state_snap: CudaSlice<f32>,
    conv_hist_snap: CudaSlice<f32>,
    mtp_pending_snap: CudaSlice<f32>,
    snap_has: bool,
    snap_pos: usize,
    snap_pending_valid: bool,
    // MTP (NextN) draft block (mirrors CPU Qwen35): own Q8_0 KV for the one
    // layer; the pending trunk hidden row stays DEVICE-resident
    // (mtp_pending_dev), pending_host is its dtoh cache for the trait's
    // &[f32] view (refreshed after each forward's logit dtoh sync).
    mtp: Option<MtpTensors>,
    mtp_active: bool,
    mtp_kv_k_codes: CudaSlice<i8>, mtp_kv_k_scales: CudaSlice<f32>,
    mtp_kv_v_codes: CudaSlice<i8>, mtp_kv_v_scales: CudaSlice<f32>,
    mtp_pending_dev: CudaSlice<f32>,
    mtp_hprev: CudaSlice<f32>,
    mtp_concat: CudaSlice<f32>,
    mtp_hout: CudaSlice<f32>,
    pending_host: Vec<f32>,
    pending_valid: bool,
    // CUDA-graph decode state (mirrors CudaQwen2/CudaGemma): dev_state[0]=
    // token_id, dev_state[1]=pos, updated per replay (one 8-byte async htod
    // on the decode stream). Single graph covers [0, kv_cap). GDN kernels
    // are capture-constant as-is (state in persistent device buffers);
    // only embedding/rope/KV-store/attention need *_graph variants.
    dev_state: CudaSlice<i32>,
    graph: GraphHandle,
    graph_stage: u8,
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

fn dims_of(m: &Model, ti: usize) -> (usize, usize) {
    let t: &TensorInfo = &m.tensors()[ti];
    (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 })
}

fn expect_rows(m: &Model, ti: usize, what: &str, rows: usize) -> Res<()> {
    let (_, r) = dims_of(m, ti);
    if r != rows {
        return Err(format!("{what}: expected {rows} rows, tensor {} has {r}", m.tensors()[ti].name));
    }
    Ok(())
}

impl CudaQwen35 {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "qwen35" {
            return Err(format!("cuda qwen35 module: unsupported arch {}", cfg.arch));
        }
        // Geometry validation mirrors the CPU module (shared validation in
        // config.rs is the follow-up dedup; see lane report).
        let g: GdnCfg = cfg.gdn.ok_or("qwen35: missing ssm geometry metadata")?;
        let (hk, hv) = (g.n_group as usize, g.dt_rank as usize);
        let dk = g.d_state as usize;
        if hk == 0 || hv == 0 || dk == 0 || g.d_conv < 2 {
            return Err(format!("qwen35: degenerate ssm geometry {g:?}"));
        }
        if g.d_inner as usize % hv != 0 {
            return Err(format!("qwen35: ssm.inner_size {} not divisible by time_step_rank {hv}", g.d_inner));
        }
        let dv = g.d_inner as usize / hv;
        if dv != dk {
            return Err(format!("qwen35: dk ({dk}) != dv ({dv}); v1 supports dk == dv only"));
        }
        let (key_dim, value_dim) = (hk * dk, hv * dv);
        let conv_dim = 2 * key_dim + value_dim;
        let d_conv = g.d_conv as usize;
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        // Owned real stream (legacy null stream is uncapturable; single-stream
        // design + tracking disabled before any allocation, as in siblings).
        let stream = ctx.new_stream().map_err(|e| e.to_string())?;
        unsafe { ctx.disable_event_tracking() };
        let module = load_kernel_module(&ctx)?;
        let mut fns = HashMap::new();
        for name in ["gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
                     "add_inplace_kernel", "silu_mul_kernel", "mul_scalar_kernel", "copy_f32_kernel",
                     "attn_kernel_q8", "attn_batched_kernel_q8", "attn_fa2_kernel_q8_128", "attn_fa2_kernel_q8_256", "attn_kernel_q8s128", "quantize_q8_batched_kernel", "quantize_q8_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel",
                     "rmsnorm_batched_kernel", "rmsnorm_batched_bf16_kernel", "silu_mul_bf16_kernel", "q35_sigmoid_mul_bf16_kernel", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128", "gemm_mma_128x128", "add_bias_batched_kernel", "qknorm_kernel", "gemv_q4k_int8_kernel",
                     "copy_rows_dequant_kernel",
                     "q35_conv_kernel", "q35_beta_alpha_kernel", "q35_l2norm_kernel", "q35_scan_kernel", "q35_scan2_dk128_kernel", "q35_scan2_dk16_kernel",
                     "q35_gated_norm_kernel", "q35_qgate_split_kernel", "q35_sigmoid_mul_kernel",
                     "q35_rope_partial_kernel", "q35_rope_partial_batched_kernel",
                     "copy_dequant_token_graph_kernel", "quantize_q8_kv_graph_kernel",
                     "attn_kernel_q8_graph", "attn_kernel_q8s128_graph", "q35_rope_partial_kernel_graph",
                      "gemm_batched_int8_t2", "gemm_batched_int8_t3", "gemm_batched_int8_t4",
                      "gemm_batched_q6k_t2", "gemm_batched_q6k_t3", "gemm_batched_q6k_t4",
                      "gemm_batched_q4k_t2", "gemm_batched_q4k_t3", "gemm_batched_q4k_t4",
                      "gemm_batched_scalar_t2", "gemm_batched_scalar_t3", "gemm_batched_scalar_t4"] {
            let f = module.load_function(name).map_err(|e| e.to_string())?;
            fns.insert(name, f);
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let layers = crate::config::resolve_hybrid_layers(m, &cfg)?;
        let mtp = crate::config::resolve_mtp_block(m, &cfg)?;
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let hd = cfg.head_dim() as usize;
        let kv_dim = (cfg.head_count_kv * hd as u64) as usize;
        let q_dim = cfg.head_count as usize * hd;
        if kv_dim % 32 != 0 {
            return Err(format!("qwen35: kv_dim {kv_dim} not a multiple of 32 (Q8 KV)"));
        }
        let n_rot = match cfg.rope_dim_count {
            Some(v) => v as usize,
            None => {
                eprintln!("squeeze: qwen35 rope.dimension_count missing; defaulting to head_dim/4 (HF qwen35 partial_rotary_factor=0.25)");
                hd / 4
            }
        };
        if n_rot == 0 || n_rot % 2 != 0 || n_rot > hd {
            return Err(format!("qwen35: rope dimension_count {n_rot} invalid for head_dim {hd}"));
        }
        let (freqs_host, rope_attn) = cfg.rope_freqs(cfg.rope_freq_base, n_rot);
        let freqs_dev = stream.clone_htod(&freqs_host[..]).map_err(|e| e.to_string())?;
        let mut kv_slot_of_layer = Vec::with_capacity(layers.len());
        let mut gdn_slot_of_layer = Vec::with_capacity(layers.len());
        let mut n_full = 0usize;
        let mut n_gdn = 0usize;
        for (li, l) in layers.iter().enumerate() {
            match cfg.layer_kind(li) {
                LayerKind::Gdn => {
                    let gt = l.gdn.expect("resolver sets gdn for Gdn layers");
                    if let Some(ti) = gt.qkvz {
                        expect_rows(m, ti, "attn_qkv_gate", 2 * key_dim + 2 * value_dim)?;
                    } else {
                        expect_rows(m, gt.qkv.unwrap(), "attn_qkv", conv_dim)?;
                        expect_rows(m, gt.gate_z.unwrap(), "attn_gate", value_dim)?;
                    }
                    if let Some(ti) = gt.beta_alpha {
                        expect_rows(m, ti, "ssm_beta_alpha", 2 * hv)?;
                    } else {
                        expect_rows(m, gt.beta.unwrap(), "ssm_beta", hv)?;
                        expect_rows(m, gt.alpha.unwrap(), "ssm_alpha", hv)?;
                    }
                    let (cc, cr) = dims_of(m, gt.conv1d);
                    if cc != d_conv || cr != conv_dim {
                        return Err(format!("ssm_conv1d blk.{li}: expected dims [{d_conv}, {conv_dim}], got [{cc}, {cr}]"));
                    }
                    let (oc, orr) = dims_of(m, gt.out);
                    if oc != value_dim || orr != embd {
                        return Err(format!("ssm_out blk.{li}: expected dims [{value_dim}, {embd}], got [{oc}, {orr}]"));
                    }
                    for (ti, what) in [(gt.conv1d, "ssm_conv1d"), (gt.a, "ssm_a"), (gt.dt_bias, "ssm_dt"), (gt.norm, "ssm_norm")] {
                        let t = &m.tensors()[ti];
                        if !matches!(t.ty, 0 | 1 | 30) {
                            return Err(format!("{what} {}: type {} not supported (expected f32/f16/bf16)", t.name, t.type_name()));
                        }
                    }
                    gdn_slot_of_layer.push(Some(n_gdn));
                    kv_slot_of_layer.push(None);
                    n_gdn += 1;
                }
                _ => {
                    let f = l.full.expect("resolver sets full for Full layers");
                    expect_rows(m, f.attn_q, "attn_q", 2 * q_dim)?;
                    expect_rows(m, f.attn_k, "attn_k", kv_dim)?;
                    expect_rows(m, f.attn_v, "attn_v", kv_dim)?;
                    let (oc, _) = dims_of(m, f.attn_out);
                    if oc != q_dim {
                        return Err(format!("attn_output blk.{li}: expected cols {q_dim}, got {oc}"));
                    }
                    kv_slot_of_layer.push(Some(n_full));
                    gdn_slot_of_layer.push(None);
                    n_full += 1;
                }
            }
        }
        // MTP block geometry validation (mirrors CPU module).
        if let Some(mt) = &mtp {
            let l = &mt.layer;
            expect_rows(m, l.attn_q, "mtp attn_q", 2 * q_dim)?;
            expect_rows(m, l.attn_k, "mtp attn_k", kv_dim)?;
            expect_rows(m, l.attn_v, "mtp attn_v", kv_dim)?;
            let (oc, _) = dims_of(m, l.attn_out);
            if oc != q_dim {
                return Err(format!("mtp attn_output: expected cols {q_dim}, got {oc}"));
            }
            let (ec, er) = dims_of(m, mt.eh_proj);
            if ec != 2 * embd || er != embd {
                return Err(format!("nextn.eh_proj: expected dims [{}, {embd}], got [{ec}, {er}]", 2 * embd));
            }
            for (ti, what) in [(mt.enorm, "nextn.enorm"), (mt.hnorm, "nextn.hnorm")] {
                let (c1, _) = dims_of(m, ti);
                if c1 != embd {
                    return Err(format!("{what}: expected len {embd}, got {c1}"));
                }
            }
            if let Some(ti) = mt.shared_head_norm {
                let (c1, _) = dims_of(m, ti);
                if c1 != embd {
                    return Err(format!("nextn.shared_head_norm: expected len {embd}, got {c1}"));
                }
            }
            for (oti, what) in [(mt.embed_tokens, "nextn.embed_tokens"), (mt.shared_head_head, "nextn.shared_head_head")] {
                if let Some(ti) = oti {
                    let (c1, r1) = dims_of(m, ti);
                    if c1 != embd || r1 != vocab {
                        return Err(format!("{what}: expected dims [{embd}, {vocab}], got [{c1}, {r1}]"));
                    }
                }
            }
        }
        let mtp_active = mtp.is_some() && std::env::var_os("SQUEEZE_NO_SPEC").is_none();
        // upload all weights once (siblings do wholesale; selective upload
        // for VL-class files is a follow-up, see spec §4.3)
        let mut tensors_dev = Vec::with_capacity(m.tensors().len());
        for t in m.tensors() {
            tensors_dev.push(stream.clone_htod(m.tensor_bytes(t)).map_err(|e| e.to_string())?);
        }
        let alloc_stream = stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        Ok(CudaQwen35 {
            cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            tensors_dev, ty_cache: m.tensors().iter().map(|t| t.ty).collect(),
            fns, _module: module, stream, kv_cap,
            hk, hv, dk, dv, key_dim, value_dim, conv_dim, d_conv, n_rot, freqs_dev, rope_attn,
            attn_scale: (hd as f32).sqrt().recip(),
            kv_slot_of_layer, gdn_slot_of_layer,
            x: alloc(embd)?, h: alloc(embd)?, tmp: alloc(embd)?,
            qgate: alloc(2 * q_dim)?, q: alloc(q_dim)?, gate_attn: alloc(q_dim)?,
            k: alloc(kv_dim)?, v: alloc(kv_dim)?, attn: alloc(q_dim)?,
            gate: alloc(ff)?, up: alloc(ff)?, mid: alloc(ff)?,
            qkvz: alloc(2 * key_dim + 2 * value_dim)?, u_buf: alloc(conv_dim)?,
            ba: alloc(2 * hv)?, beta_buf: alloc(hv)?, alpha_buf: alloc(hv)?,
            beta_raw: alloc(hv)?, alpha_raw: alloc(hv)?,
            zbuf: alloc(value_dim)?, qkv_post: alloc(conv_dim)?, o_buf: alloc(value_dim)?,
            logits: alloc(vocab)?,
            act_codes: alloc_stream.alloc_zeros::<i8>(8192).map_err(|e| e.to_string())?,
            act_scales: alloc(256)?,
            act_bf16: alloc_stream.alloc_zeros::<u16>(0).map_err(|e| e.to_string())?,
            act_bf16_cap: 0,
            kv_k_codes: alloc_stream.alloc_zeros::<i8>(n_full * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_k_scales: alloc(n_full * kv_cap * (kv_dim / 32))?,
            kv_v_codes: alloc_stream.alloc_zeros::<i8>(n_full * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_v_scales: alloc(n_full * kv_cap * (kv_dim / 32))?,
            gdn_state: alloc(n_gdn * hv * dv * dk)?,
            conv_hist: alloc(n_gdn * (d_conv - 1) * conv_dim)?,
            state_pos: 0,
            gdn_state_snap: alloc(n_gdn * hv * dv * dk)?,
            conv_hist_snap: alloc(n_gdn * (d_conv - 1) * conv_dim)?,
            mtp_pending_snap: alloc(embd)?,
            snap_has: false,
            snap_pos: 0,
            snap_pending_valid: false,
            mtp, mtp_active,
            mtp_kv_k_codes: alloc_stream.alloc_zeros::<i8>(kv_cap * kv_dim).map_err(|e| e.to_string())?,
            mtp_kv_k_scales: alloc(kv_cap * (kv_dim / 32))?,
            mtp_kv_v_codes: alloc_stream.alloc_zeros::<i8>(kv_cap * kv_dim).map_err(|e| e.to_string())?,
            mtp_kv_v_scales: alloc(kv_cap * (kv_dim / 32))?,
            mtp_pending_dev: alloc(embd)?,
            mtp_hprev: alloc(embd)?,
            mtp_concat: alloc(2 * embd)?,
            mtp_hout: alloc(embd)?,
            pending_host: vec![0.0; embd],
            pending_valid: false,
            dev_state: alloc_stream.alloc_zeros::<i32>(2).map_err(|e| e.to_string())?,
            graph: GraphHandle(None),
            graph_stage: 0,
            // Escape hatch SQUEEZE_NO_GRAPHS=1; debug dtoh paths bypass graphs.
            // MTP catch-up hooks after every forward, so decode graphs stay
            // off in MTP mode (eager v1; draft steps are never captured).
            graphs_enabled: std::env::var("SQUEEZE_NO_GRAPHS").map(|v| v == "0" || v.is_empty()).unwrap_or(true)
                && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_none() && !mtp_active,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn state_pos(&self) -> usize { self.state_pos }

    /// Warp-sharded scan (q35_scan2_*), DEFAULT ON (measured 3.6x prefill,
    /// byte-identical output on real file); disable via SQUEEZE_NO_Q35_SCAN2=1
    /// or SQUEEZE_Q35_SCAN2=0. Kernel templates exist only for dk=16/128 and
    /// require dv % 4 == 0 (column grouping); otherwise scan1 fallback.
    fn scan2_enabled(&self) -> bool {
        std::env::var_os("SQUEEZE_NO_Q35_SCAN2").is_none()
            && !std::env::var("SQUEEZE_Q35_SCAN2").map(|v| v == "0").unwrap_or(false)
            && (self.dk == 128 || self.dk == 16)
            && self.dv % 4 == 0
    }

    pub fn reset_state(&mut self) -> Res<()> {
        let zero = 0.0f32;
        let n1 = self.gdn_state.len() as i32;
        if n1 > 0 {
            let g1 = ((n1 as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "mul_scalar_kernel", (g1, 1, 1), BLOCK, 0, [&mut self.gdn_state, &zero, &n1]);
        }
        let n2 = self.conv_hist.len() as i32;
        if n2 > 0 {
            let g2 = ((n2 as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "mul_scalar_kernel", (g2, 1, 1), BLOCK, 0, [&mut self.conv_hist, &zero, &n2]);
        }
        // MTP KV + pending (codes are i8: bulk-zero via htod; rare path).
        if self.mtp_kv_k_codes.len() > 0 {
            let z = vec![0i8; self.mtp_kv_k_codes.len()];
            self.stream.memcpy_htod(&z[..], &mut self.mtp_kv_k_codes).map_err(|e| e.to_string())?;
        }
        if self.mtp_kv_v_codes.len() > 0 {
            let z = vec![0i8; self.mtp_kv_v_codes.len()];
            self.stream.memcpy_htod(&z[..], &mut self.mtp_kv_v_codes).map_err(|e| e.to_string())?;
        }
        // scales are f32 buffers; zero via mul_scalar.
        if self.mtp_kv_k_scales.len() > 0 {
            let n = self.mtp_kv_k_scales.len() as i32;
            let g = ((self.mtp_kv_k_scales.len() as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "mul_scalar_kernel", (g, 1, 1), BLOCK, 0, [&mut self.mtp_kv_k_scales, &zero, &n]);
        }
        if self.mtp_kv_v_scales.len() > 0 {
            let n = self.mtp_kv_v_scales.len() as i32;
            let g = ((self.mtp_kv_v_scales.len() as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "mul_scalar_kernel", (g, 1, 1), BLOCK, 0, [&mut self.mtp_kv_v_scales, &zero, &n]);
        }
        self.pending_valid = false;
        self.state_pos = 0;
        Ok(())
    }

    /// Device-side snapshot (d2d on the compute stream, no host round-trip):
    /// GDN state + conv history + MTP pending row. MTP KV rows are NOT
    /// snapshotted: replay rewrites them by position (CPU module trick).
    pub fn snapshot_state(&mut self) -> Res<()> {
        let st = self.stream.clone();
        if self.gdn_state.len() > 0 {
            st.memcpy_dtod(&self.gdn_state, &mut self.gdn_state_snap).map_err(|e| e.to_string())?;
        }
        if self.conv_hist.len() > 0 {
            st.memcpy_dtod(&self.conv_hist, &mut self.conv_hist_snap).map_err(|e| e.to_string())?;
        }
        st.memcpy_dtod(&self.mtp_pending_dev, &mut self.mtp_pending_snap).map_err(|e| e.to_string())?;
        self.snap_pos = self.state_pos;
        self.snap_pending_valid = self.pending_valid;
        self.snap_has = true;
        Ok(())
    }

    pub fn restore_state(&mut self) -> Res<()> {
        if self.snap_has {
            let st = self.stream.clone();
            if self.gdn_state.len() > 0 {
                st.memcpy_dtod(&self.gdn_state_snap, &mut self.gdn_state).map_err(|e| e.to_string())?;
            }
            if self.conv_hist.len() > 0 {
                st.memcpy_dtod(&self.conv_hist_snap, &mut self.conv_hist).map_err(|e| e.to_string())?;
            }
            st.memcpy_dtod(&self.mtp_pending_snap, &mut self.mtp_pending_dev).map_err(|e| e.to_string())?;
            self.state_pos = self.snap_pos;
            self.pending_valid = self.snap_pending_valid;
            self.snap_has = false;
            self.pending_host = self.stream.clone_dtoh(&self.mtp_pending_dev).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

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
    /// Batched small-T GEMM mirroring gemv()'s dispatch exactly (same
    /// type conditions, same quantize math, same warp accumulation order):
    /// Y[t][r] is bitwise identical to calling gemv(ti, x_t, y_t, ..) per
    /// token. codes/scales are [T][cols] / [T][cols/32] scratch.
    fn gemm_batched_dp4a(&self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>,
                         rows: usize, cols: usize, t_count: usize,
                         codes: &CudaSlice<i8>, ascales: &CudaSlice<f32>) -> Res<()> {
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        let grid = (rows as u32, 1, 1);
        let (k_int8, k_q6k, k_q4k, k_scalar): (&'static str, &'static str, &'static str, &'static str) = match t_count {
            2 => ("gemm_batched_int8_t2", "gemm_batched_q6k_t2", "gemm_batched_q4k_t2", "gemm_batched_scalar_t2"),
            3 => ("gemm_batched_int8_t3", "gemm_batched_q6k_t3", "gemm_batched_q4k_t3", "gemm_batched_scalar_t3"),
            4 => ("gemm_batched_int8_t4", "gemm_batched_q6k_t4", "gemm_batched_q4k_t4", "gemm_batched_scalar_t4"),
            _ => return Err(format!("dp4a batched: unsupported T={t_count}")),
        };
        let quantize = |this: &Self| -> Res<()> {
            let ni = cols_i;
            if cols % 32 != 0 { return Err("dp4a batched: cols%32!=0".into()); }
            launch!(this, "quantize_q8_batched_kernel", ((t_count * (cols / 32)) as u32, 1, 1), 32, 0,
                    [x, codes, ascales, &t_i, &ni]);
            Ok(())
        };
        if ty == 14 && cols % 256 == 0 && cols <= 8192 {
            quantize(self)?;
            launch!(self, k_q6k, grid, 32, 0,
                    [&self.tensors_dev[ti], codes, ascales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
            quantize(self)?;
            launch!(self, k_int8, grid, 32, 0,
                    [&self.tensors_dev[ti], codes, ascales, y,
                     &rows_i, &cols_i, &ty, &row_bytes]);
            return Ok(());
        }
        if ty == 12 && cols % 256 == 0 && cols <= 8192 {
            quantize(self)?;
            launch!(self, k_q4k, grid, 32, 0,
                    [&self.tensors_dev[ti], codes, ascales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        launch!(self, k_scalar, grid, BLOCK, 0,
                [&self.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes]);
        Ok(())
    }
    fn ty_of(&self, ti: usize) -> u32 { self.ty_cache[ti] }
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
    /// bf16-activation cp.async GEMM gate — same semantics as CudaQwen2
    /// (default ON, SQUEEZE_MMA_BF16ACT=0 disables, SQUEEZE_NO_MMA wins).
    /// Duplicated per arch module (no shared Rust helper location is owned
    /// by the CUDA arch files; keep the predicate textually identical).
    fn bf16act_enabled(&self) -> bool {
        std::env::var_os("SQUEEZE_NO_MMA").is_none()
            && std::env::var("SQUEEZE_MMA_BF16ACT")
                .map(|v| v != "0").unwrap_or(true)
    }
    /// GEMM with pre-converted bf16 activations (producer-fused path).
    fn gemm_batched_bf16(&self, ti: usize, xb: &CudaSlice<u16>, y: &CudaSlice<f32>,
                         rows: usize, cols: usize, t_count: usize) -> Res<()> {
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        let grid = (((rows as u32) + 63) / 64, ((t_count as u32) + 127) / 128, 1);
        launch!(self, "gemm_mma_bf16x_64x128", grid, BLOCK, 0,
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
            // bf16act convert-inside fallback for f32 inputs no producer
            // fusion covers (GDN gated-norm out, lm head all-logits).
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
                let grid = (((rows as u32) + 63) / 64, ((t_count as u32) + 127) / 128, 1);
                launch!(self, "gemm_mma_bf16x_64x128", grid, BLOCK, 0,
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
                [dst, &self.tensors_dev[ti], &ni, &total_i]);
        Ok(())
    }
    fn add_inplace(&self, x: &CudaSlice<f32>, y: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        launch!(self, "add_inplace_kernel", (grid, 1, 1), BLOCK, 0, [x, y, &ni]);
        Ok(())
    }

    pub fn mtp_available(&self) -> bool { self.mtp_active }

    pub fn mtp_pending_h(&self) -> Option<&[f32]> {
        if self.mtp_active && self.pending_valid { Some(&self.pending_host[..]) } else { None }
    }

    /// One MTP block step (mirrors CPU mtp_step): embed `token_id`, fuse with
    /// the staged `mtp_hprev` (trunk hidden at pos-1) via eh_proj, run the
    /// full-attention block writing MTP KV at `pos`, leave the
    /// post-shared_head_norm hidden in `mtp_hout`. No LM head here —
    /// catch-up callers skip it; `mtp_draft` adds the head.
    fn mtp_step_launch(&mut self, token_id: u32, pos: usize) -> Res<()> {
        let mt = self.mtp.expect("mtp_step_launch requires resolved MTP block");
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        // embed token (dedicated nextn table if present, else trunk)
        let emb_ti = mt.embed_tokens.unwrap_or(self.tok_embd);
        {
            let ty = self.ty_of(emb_ti) as i32;
            let rb = self.row_bytes(emb_ti, embd);
            let cols_i = embd as i32;
            let row = self.tensors_dev[emb_ti].slice(token_id as usize * rb..(token_id as usize + 1) * rb);
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&row, &mut self.x, &ty, &cols_i]);
        }
        {
            let (ni, ty_e, ty_h) = (embd as i32, self.ty_of(mt.enorm) as i32, self.ty_of(mt.hnorm) as i32);
            let e_out = self.mtp_concat.slice(0..embd);
            let h_out = self.mtp_concat.slice(embd..2 * embd);
            launch!(self, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                    [&self.x, &self.tensors_dev[mt.enorm], &ty_e, &e_out, &ni, &eps]);
            launch!(self, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                    [&self.mtp_hprev, &self.tensors_dev[mt.hnorm], &ty_h, &h_out, &ni, &eps]);
        }
        self.gemv(mt.eh_proj, &self.mtp_concat, &self.x, embd, 2 * embd)?;
        let l = mt.layer;
        self.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
        self.gemv(l.attn_q, &self.h, &self.qgate, 2 * q_dim, embd)?;
        self.gemv(l.attn_k, &self.h, &self.k, kv_dim, embd)?;
        self.gemv(l.attn_v, &self.h, &self.v, kv_dim, embd)?;
        {
            let (hd_i, qd_i) = (hd as i32, q_dim as i32);
            let n = q_dim as i32;
            let grid = ((n as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.qgate, &mut self.q, &mut self.gate_attn, &n, &hd_i, &qd_i]);
        }
        self.qknorm(l.attn_q_norm, &self.q, heads, hd, q_dim, 1)?;
        self.qknorm(l.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
        {
            let (pos_i, nr_i) = (pos as i32, self.n_rot as i32);
            let (h_i, kh_i, hd_i) = (heads as i32, kv_heads as i32, hd as i32);
            let pairs = (heads * self.n_rot / 2) as u32;
            let pairs_k = (kv_heads * self.n_rot / 2) as u32;
            launch!(self, "q35_rope_partial_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                    [&mut self.q, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
            launch!(self, "q35_rope_partial_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                    [&mut self.k, &kh_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
        }
        // MTP KV store at pos (single layer, offset 0)
        {
            let off = pos * kv_dim;
            let soff = pos * (kv_dim / 32);
            let ni = kv_dim as i32;
            let nps = (kv_dim / 32) as u32;
            let mut kd = self.mtp_kv_k_codes.slice_mut(off..off + kv_dim);
            let mut ks = self.mtp_kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
            launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
            let mut vd = self.mtp_kv_v_codes.slice_mut(off..off + kv_dim);
            let mut vs = self.mtp_kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
            launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
        }
        {
            let (pos_i, hd_i, kvd_i, cap_i) = (pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32);
            let scale = self.attn_scale;
            let loff = 0usize;
            let soff = 0usize;
            let kk = self.mtp_kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
            let ks = self.mtp_kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
            let vv = self.mtp_kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
            let vs = self.mtp_kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
            let swin = 0i32; // MTP block is full-attention (mirrors CPU)
            let softcap0 = 0.0f32;
            let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
            launch!(self, aname, (heads as u32, 1, 1), 128, 0,
                    [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                     &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
        }
        {
            let ni = q_dim as i32;
            let grid = ((q_dim as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut self.attn, &self.gate_attn, &ni]);
        }
        self.gemv(l.attn_out, &self.attn, &self.tmp, embd, q_dim)?;
        self.add_inplace(&self.x, &self.tmp, embd)?;
        self.rmsnorm(&self.x, l.ffn_norm, &self.h, embd)?;
        self.gemv(l.ffn_gate, &self.h, &self.gate, ff, embd)?;
        self.gemv(l.ffn_up, &self.h, &self.up, ff, embd)?;
        {
            let ni = ff as i32;
            let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
            launch!(self, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.gate, &self.up, &mut self.mid, &ni]);
        }
        self.gemv(l.ffn_down, &self.mid, &self.tmp, embd, ff)?;
        self.add_inplace(&self.x, &self.tmp, embd)?;
        let norm_ti = mt.shared_head_norm.unwrap_or(self.output_norm);
        self.rmsnorm(&self.x, norm_ti, &self.mtp_hout, embd)?;
        Ok(())
    }

    /// Greedy MTP draft step: stage host `h_prev`, run the block for
    /// `token_id` at `pos`, project through the shared head, return
    /// (argmax token, h_out) for chaining the next draft step.
    pub fn mtp_draft(&mut self, token_id: u32, h_prev: &[f32], pos: usize) -> Res<(u32, Vec<f32>)> {
        if !self.mtp_active { return Err("mtp not available".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        if h_prev.len() != embd { return Err(format!("mtp_draft: h_prev len {} != embd {embd}", h_prev.len())); }
        self.stream.memcpy_htod(h_prev, &mut self.mtp_hprev).map_err(|e| e.to_string())?;
        self.mtp_step_launch(token_id, pos)?;
        let mt = self.mtp.expect("mtp_active implies resolved block");
        let head_ti = mt.shared_head_head.unwrap_or(self.output);
        self.gemv(head_ti, &self.mtp_hout, &self.logits, self.vocab, embd)?;
        if head_ti == self.output {
            self.bias(self.output_bias, &self.logits, self.vocab)?;
        }
        let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        let h_out = self.stream.clone_dtoh(&self.mtp_hout).map_err(|e| e.to_string())?;
        Ok((crate::sample::argmax(&logits), h_out))
    }

    /// Decode catch-up: trunk launch already done and `self.h` holds the
    /// final-norm row h_t. Stage previous pending as hprev, publish h_t as
    /// the new pending (device-resident), then run the shifted step.
    fn mtp_catchup_token(&mut self, token_id: u32, pos: usize) -> Res<()> {
        if !self.mtp_active { return Ok(()); }
        let embd = self.cfg.embedding_length as usize;
        let ni = embd as i32;
        let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
        let was_valid = self.pending_valid;
        {
            let src = self.mtp_pending_dev.slice(0..embd);
            launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_hprev, &ni]);
        }
        {
            let src = self.h.slice(0..embd);
            launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_pending_dev, &ni]);
        }
        self.pending_valid = true;
        if was_valid {
            self.mtp_step_launch(token_id, pos)?;
        }
        Ok(())
    }

    /// Batched-prompt catch-up over `hbuf` rows (final-norm rows for ids at
    /// start_pos..): shifted (token_t, h_{t-1}) pairs; first token uses the
    /// device pending row (skipped when none, mirroring CPU). Publishes the
    /// last row as pending. Sequential per-token steps (v1; a batched
    /// catch-up layer pass is the follow-up if long prompts profile hot).
    fn mtp_catchup_rows(&mut self, ids: &[u32], hbuf: &CudaSlice<f32>, start_pos: usize) -> Res<()> {
        if !self.mtp_active || ids.is_empty() { return Ok(()); }
        let embd = self.cfg.embedding_length as usize;
        let ni = embd as i32;
        let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
        for t in 0..ids.len() {
            if t == 0 {
                if !self.pending_valid { continue; }
                let src = self.mtp_pending_dev.slice(0..embd);
                launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_hprev, &ni]);
            } else {
                let src = hbuf.slice((t - 1) * embd..t * embd);
                launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_hprev, &ni]);
            }
            self.mtp_step_launch(ids[t], start_pos + t)?;
        }
        let last = (ids.len() - 1) * embd;
        let src = hbuf.slice(last..last + embd);
        launch!(self, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_pending_dev, &ni]);
        self.pending_valid = true;
        Ok(())
    }

    fn mtp_refresh_pending_host(&mut self) -> Res<()> {
        if self.mtp_active {
            self.pending_host = self.stream.clone_dtoh(&self.mtp_pending_dev).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Enqueue the device-side [token_id, pos] pair graph kernels read.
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
        if self.update_dev_state(token_id, pos).is_err() {
            self.graphs_enabled = false;
            return;
        }
        if let Err(e) = self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
            eprintln!("squeeze: cuda graph begin_capture failed ({e}); continuing eager");
            self.graphs_enabled = false;
            return;
        }
        let launched = self.forward_token_launch(token_id, pos, true);
        if let Err(e) = launched {
            eprintln!("squeeze: cuda graph capture launch failed ({e}); continuing eager");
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
        if pos != self.state_pos {
            return Err(format!("qwen35 state_pos mismatch: pos {pos} != state_pos {} (reset_state first)", self.state_pos));
        }
        if self.mtp_active {
            // Eager + catch-up (graphs disabled in MTP mode, see new()).
            self.forward_token_launch(token_id, pos, false)?;
            self.mtp_catchup_token(token_id, pos)?;
            let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
            self.mtp_refresh_pending_host()?;
            self.state_pos += 1;
            return Ok(logits);
        }
        if self.graphs_enabled {
            if self.graph.0.is_some() {
                self.update_dev_state(token_id, pos)?;
                let g = self.graph.0.as_ref().unwrap();
                if let Err(e) = g.launch() {
                    eprintln!("squeeze: cuda graph launch failed ({e}); falling back to eager");
                    self.graph.0 = None;
                    self.graphs_enabled = false;
                } else {
                    let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                    self.state_pos += 1;
                    return Ok(logits);
                }
            } else if self.graph_stage == 0 {
                // Warm token 1: classic eager kernels (loads every kernel).
                self.forward_token_launch(token_id, pos, false)?;
                let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.state_pos += 1;
                self.graph_stage = 1;
                return Ok(logits);
            } else if self.graph_stage == 1 {
                // Warm token 2: graph-kernel variants eagerly, then capture.
                self.update_dev_state(token_id, pos)?;
                self.forward_token_launch(token_id, pos, true)?;
                let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.state_pos += 1;
                self.try_capture_graph(token_id, pos);
                self.graph_stage = 2;
                return Ok(logits);
            }
        }
        self.forward_token_launch(token_id, pos, false)?;
        let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        self.state_pos += 1;
        Ok(logits)
    }

    /// All decode launches, no dtoh. `graph_mode` selects variants whose
    /// token/pos inputs live in device memory; GDN q35_* kernels are already
    /// capture-constant (recurrent state in persistent device buffers) and
    /// run identically in both modes.
    fn forward_token_launch(&mut self, token_id: u32, pos: usize, graph_mode: bool) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let (hk, hv, conv_dim) = (self.hk, self.hv, self.conv_dim);
        let (key_dim, value_dim) = (self.key_dim, self.value_dim);
        // embedding
        {
            let ty = self.ty_of(self.tok_embd) as i32;
            let rb = self.row_bytes(self.tok_embd, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            if graph_mode {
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
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            self.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
            if let Some(f) = l.full {
                self.gemv(f.attn_q, &self.h, &self.qgate, 2 * q_dim, embd)?;
                self.gemv(f.attn_k, &self.h, &self.k, kv_dim, embd)?;
                self.gemv(f.attn_v, &self.h, &self.v, kv_dim, embd)?;
                // split [q|gate] -> compact q + gate buffers (norm/rope/attn
                // kernels then apply unchanged; per-head ops commute with split)
                {
                    let (hd_i, qd_i) = (hd as i32, q_dim as i32);
                    let n = q_dim as i32;
                    let grid = ((n as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                            [&self.qgate, &mut self.q, &mut self.gate_attn, &n, &hd_i, &qd_i]);
                }
                self.qknorm(f.attn_q_norm, &self.q, heads, hd, q_dim, 1)?;
                self.qknorm(f.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
                {
                    let (pos_i, nr_i) = (pos as i32, self.n_rot as i32);
                    let (h_i, kh_i, hd_i2) = (heads as i32, kv_heads as i32, hd as i32);
                    let pairs = (heads * self.n_rot / 2) as u32;
                    let pairs_k = (kv_heads * self.n_rot / 2) as u32;
                    if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        launch!(self, "q35_rope_partial_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i2, &nr_i, &pos_view, &self.freqs_dev, &self.rope_attn]);
                        launch!(self, "q35_rope_partial_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.k, &kh_i, &hd_i2, &nr_i, &pos_view, &self.freqs_dev, &self.rope_attn]);
                    } else {
                        launch!(self, "q35_rope_partial_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i2, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
                        launch!(self, "q35_rope_partial_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.k, &kh_i, &hd_i2, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
                    }
                }
                let slot = self.kv_slot_of_layer[li].unwrap();
                {
                    let ni = kv_dim as i32;
                    let nps = (kv_dim / 32) as u32;
                    if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        let co = (slot * self.kv_cap * kv_dim) as i64;
                        let so = (slot * self.kv_cap * (kv_dim / 32)) as i64;
                        launch!(self, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                                [&self.k, &self.kv_k_codes, &self.kv_k_scales, &co, &so, &pos_view, &ni]);
                        launch!(self, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                                [&self.v, &self.kv_v_codes, &self.kv_v_scales, &co, &so, &pos_view, &ni]);
                    } else {
                        let off = (slot * self.kv_cap + pos) * kv_dim;
                        let soff = (slot * self.kv_cap + pos) * (kv_dim / 32);
                        let mut kd = self.kv_k_codes.slice_mut(off..off + kv_dim);
                        let mut ks = self.kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                        launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                        let mut vd = self.kv_v_codes.slice_mut(off..off + kv_dim);
                        let mut vs = self.kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                        launch!(self, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
                    }
                }
                {
                    let (pos_i, hd_i, kvd_i, cap_i) = (pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32);
                    let scale = self.attn_scale;
                    let loff = slot * self.kv_cap * kv_dim;
                    let soff = slot * self.kv_cap * (kv_dim / 32);
                    let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                    let softcap0 = 0.0f32;
                    if graph_mode {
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
                {
                    let ni = q_dim as i32;
                    let grid = ((q_dim as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&mut self.attn, &self.gate_attn, &ni]);
                }
                self.gemv(f.attn_out, &self.attn, &self.tmp, embd, q_dim)?;
                self.add_inplace(&self.x, &self.tmp, embd)?;
            } else if let Some(gt) = l.gdn {
                let slot = self.gdn_slot_of_layer[li].unwrap();
                if let Some(ti) = gt.qkvz {
                    self.gemv(ti, &self.h, &self.qkvz, 2 * key_dim + 2 * value_dim, embd)?;
                } else {
                    self.gemv(gt.qkv.unwrap(), &self.h, &self.u_buf, conv_dim, embd)?;
                    self.gemv(gt.gate_z.unwrap(), &self.h, &self.zbuf, value_dim, embd)?;
                }
                if let Some(ti) = gt.beta_alpha {
                    self.gemv(ti, &self.h, &self.ba, 2 * hv, embd)?;
                } else {
                    self.gemv(gt.beta.unwrap(), &self.h, &self.beta_raw, hv, embd)?;
                    self.gemv(gt.alpha.unwrap(), &self.h, &self.alpha_raw, hv, embd)?;
                }
                // conv1d (T=1): hist slice per slot, mixed fused/split unified via stride
                {
                    let fused = gt.qkvz.is_some();
                    let mixed_stride = (if fused { 2 * key_dim + 2 * value_dim } else { conv_dim }) as i32;
                    let hist_lo = slot * (self.d_conv - 1) * conv_dim;
                    let hist = self.conv_hist.slice(hist_lo..hist_lo + (self.d_conv - 1) * conv_dim);
                    let w_ty = self.ty_of(gt.conv1d) as i32;
                    let w_rb = self.row_bytes(gt.conv1d, self.d_conv) as i32;
                    let (t_i, c_i, k_i) = (1i32, conv_dim as i32, self.d_conv as i32);
                    let grid = ((conv_dim as u32) + BLOCK - 1) / BLOCK;
                    if fused {
                        launch!(self, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.qkvz, &mixed_stride, &hist, &self.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut self.qkv_post, &t_i, &c_i, &k_i]);
                    } else {
                        launch!(self, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.u_buf, &mixed_stride, &hist, &self.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut self.qkv_post, &t_i, &c_i, &k_i]);
                    }
                }
                // beta/alpha from ba (fused interleaved or split buffers)
                {
                    let (hv_i, n_i) = (hv as i32, hv as i32);
                    let a_ty = self.ty_of(gt.a) as i32;
                    let dt_ty = self.ty_of(gt.dt_bias) as i32;
                    let grid = ((hv as u32) + BLOCK - 1) / BLOCK;
                    if gt.beta_alpha.is_some() {
                        let (bs_i, as_i) = ((2 * hv) as i32, (2 * hv) as i32);
                        let alpha_src = self.ba.slice(hv..2 * hv);
                        launch!(self, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.ba, &bs_i, &alpha_src, &as_i, &hv_i,
                                 &self.tensors_dev[gt.a], &a_ty, &self.tensors_dev[gt.dt_bias], &dt_ty,
                                 &mut self.beta_buf, &mut self.alpha_buf, &n_i]);
                    } else {
                        let (bs_i, as_i) = (hv as i32, hv as i32);
                        launch!(self, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.beta_raw, &bs_i, &self.alpha_raw, &as_i, &hv_i,
                                 &self.tensors_dev[gt.a], &a_ty, &self.tensors_dev[gt.dt_bias], &dt_ty,
                                 &mut self.beta_buf, &mut self.alpha_buf, &n_i]);
                    }
                }
                // l2norm q (scaled) and k on post-conv activations
                {
                    let q_scale = (self.dk as f32).sqrt().recip();
                    let grid = ((hk as u32) + 3) / 4;
                    let (t_i, hk_i, dk_i, c_i) = (1i32, hk as i32, self.dk as i32, conv_dim as i32);
                    let (off0, offk) = (0i32, key_dim as i32);
                    launch!(self, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                            [&mut self.qkv_post, &t_i, &hk_i, &dk_i, &off0, &c_i, &q_scale, &eps]);
                    let one = 1.0f32;
                    launch!(self, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                            [&mut self.qkv_post, &t_i, &hk_i, &dk_i, &offk, &c_i, &one, &eps]);
                }
                // delta-rule scan (T=1)
                {
                    let st_lo = slot * hv * self.dv * self.dk;
                    let state = self.gdn_state.slice(st_lo..st_lo + hv * self.dv * self.dk);
                    let (t_i, c_i, hk_i, hv_i, dk_i, dv_i, kd_i, vd_i) =
                        (1i32, conv_dim as i32, hk as i32, hv as i32, self.dk as i32, self.dv as i32,
                         key_dim as i32, value_dim as i32);
                    if self.scan2_enabled() {
                        let col_groups = ((self.dv as u32) + 3) / 4;
                        let grid = (hv as u32 * col_groups + 3) / 4;
                        let sname = if self.dk == 128 { "q35_scan2_dk128_kernel" } else { "q35_scan2_dk16_kernel" };
                        launch!(self, sname, (grid, 1, 1), 128, 0,
                                [&state, &self.qkv_post, &self.beta_buf, &self.alpha_buf, &mut self.o_buf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    } else {
                        launch!(self, "q35_scan_kernel", (hv as u32, 1, 1), 128, 0,
                                [&state, &self.qkv_post, &self.beta_buf, &self.alpha_buf, &mut self.o_buf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    }
                }
                // gated norm
                {
                    let fused = gt.qkvz.is_some();
                    let (z_stride, z_off) = if fused { ((2 * key_dim + 2 * value_dim) as i32, conv_dim as i32) }
                                            else { (value_dim as i32, 0i32) };
                    let norm_ty = self.ty_of(gt.norm) as i32;
                    let grid = ((hv as u32) + 3) / 4;
                    let (t_i, hv_i, dv_i, vd_i) = (1i32, hv as i32, self.dv as i32, value_dim as i32);
                    if fused {
                        launch!(self, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut self.o_buf, &self.qkvz, &z_stride, &z_off,
                                 &self.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    } else {
                        launch!(self, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut self.o_buf, &self.zbuf, &z_stride, &z_off,
                                 &self.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    }
                }
                self.gemv(gt.out, &self.o_buf, &self.tmp, embd, value_dim)?;
                self.add_inplace(&self.x, &self.tmp, embd)?;
            }
            // ---- ffn ----
            self.rmsnorm(&self.x, l.post_norm, &self.h, embd)?;
            self.gemv(l.ffn_gate, &self.h, &self.gate, ff, embd)?;
            self.gemv(l.ffn_up, &self.h, &self.up, ff, embd)?;
            {
                let ni = ff as i32;
                let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
                launch!(self, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.gate, &self.up, &mut self.mid, &ni]);
            }
            self.gemv(l.ffn_down, &self.mid, &self.tmp, embd, ff)?;
            self.add_inplace(&self.x, &self.tmp, embd)?;
        }
        self.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.bias(self.output_bias, &self.logits, self.vocab)?;
        Ok(())
    }

    pub fn forward_prompt_cuda(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_cuda_inner(ids, start_pos, false)
    }
    /// Batched small-T forward for MTP verify/replay: GEMMs go through the
    /// dp4a batched kernels (bitwise vs token-loop GEMV by construction);
    /// everything else either is per-row elementwise/norm (bitwise) or is
    /// launched per token with the exact decode kernels (attention staged,
    /// conv, l2norm, scan, gated norm at T=1 on row slices). Returns
    /// logits for every position; advances state + MTP catch-up exactly
    /// like the token loop.
    fn forward_prompt_dp4a_batched(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        let t_count = ids.len();
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let (hk, hv) = (self.hk, self.hv);
        let (key_dim, value_dim, conv_dim) = (self.key_dim, self.value_dim, self.conv_dim);
        let alloc_stream = self.stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut tmpbuf = alloc(t_count * embd)?;
        let mut qgbuf = alloc(t_count * 2 * q_dim)?;
        let mut qbuf = alloc(t_count * q_dim)?;
        let mut gatebuf = alloc(t_count * q_dim)?;
        let mut kbuf = alloc(t_count * kv_dim)?;
        let mut vbuf = alloc(t_count * kv_dim)?;
        let mut abuf = alloc(t_count * q_dim)?;
        let mut gbuf = alloc(t_count * ff)?;
        let mut ubuf = alloc(t_count * ff)?;
        let mut mbuf = alloc(t_count * ff)?;
        let mut qkvzbuf = alloc(t_count * (2 * key_dim + 2 * value_dim))?;
        let mut gdnubuf = alloc(t_count * conv_dim)?;
        let mut babuf = alloc(t_count * 2 * hv)?;
        let mut betabuf = alloc(t_count * hv)?;
        let mut alphabuf = alloc(t_count * hv)?;
        let mut zbuf = alloc(t_count * value_dim)?;
        let mut postbuf = alloc(t_count * conv_dim)?;
        let mut obuf = alloc(t_count * value_dim)?;
        let max_cols = embd.max(ff);
        let mut act_codes = alloc_stream.alloc_zeros::<i8>(t_count * max_cols).map_err(|e| e.to_string())?;
        let mut act_scales = alloc(t_count * (max_cols / 32))?;
        // embedding rows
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
            {
                let ty = self.ty_of(l.attn_norm) as i32;
                let ni = embd as i32;
                launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
            }
            if let Some(f) = l.full {
                self.gemm_batched_dp4a(f.attn_q, &hbuf, &qgbuf, 2 * q_dim, embd, t_count, &act_codes, &act_scales)?;
                self.gemm_batched_dp4a(f.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count, &act_codes, &act_scales)?;
                self.gemm_batched_dp4a(f.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count, &act_codes, &act_scales)?;
                {
                    let (hd_i, qd_i) = (hd as i32, q_dim as i32);
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                            [&qgbuf, &mut qbuf, &mut gatebuf, &n, &hd_i, &qd_i]);
                }
                self.qknorm(f.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
                self.qknorm(f.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
                {
                    let pairs = (t_count * heads * self.n_rot / 2) as u32;
                    let pairs_i = pairs as i32;
                    let (pos_i, nr_i) = (start_pos as i32, self.n_rot as i32);
                    let (h_i, hd_i, sq_i) = (heads as i32, hd as i32, q_dim as i32);
                    launch!(self, "q35_rope_partial_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut qbuf, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn, &sq_i, &pairs_i]);
                    let pairs_k = (t_count * kv_heads * self.n_rot / 2) as u32;
                    let pairs_k_i = pairs_k as i32;
                    let (kh_i, sk_i) = (kv_heads as i32, kv_dim as i32);
                    launch!(self, "q35_rope_partial_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut kbuf, &kh_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn, &sk_i, &pairs_k_i]);
                }
                let slot = self.kv_slot_of_layer[li].unwrap();
                {
                    let loff = slot * self.kv_cap * kv_dim + start_pos * kv_dim;
                    let soff = slot * self.kv_cap * (kv_dim / 32) + start_pos * (kv_dim / 32);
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
                // Attention per token with the decode kernels (bitwise vs
                // token loop; FA2 batched numerics differ by reduction order).
                {
                    let loff = slot * self.kv_cap * kv_dim;
                    let soff = slot * self.kv_cap * (kv_dim / 32);
                    let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let (hd_i, kvd_i, cap_i) = (hd as i32, kv_dim as i32, self.kv_cap as i32);
                    let scale = self.attn_scale;
                    let softcap0 = 0.0f32;
                    let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                    let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                    for t in 0..t_count {
                        let pos_i = (start_pos + t) as i32;
                        let qrow = qbuf.slice(t * q_dim..(t + 1) * q_dim);
                        let mut arow = abuf.slice_mut(t * q_dim..(t + 1) * q_dim);
                        launch!(self, aname, (heads as u32, 1, 1), 128, 0,
                                [&qrow, &kk, &ks, &vv, &vs, &mut arow,
                                 &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                    }
                }
                {
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&mut abuf, &gatebuf, &n]);
                }
                self.gemm_batched_dp4a(f.attn_out, &abuf, &tmpbuf, embd, q_dim, t_count, &act_codes, &act_scales)?;
                self.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
            } else if let Some(gt) = l.gdn {
                let slot = self.gdn_slot_of_layer[li].unwrap();
                let fused = gt.qkvz.is_some();
                if let Some(ti) = gt.qkvz {
                    self.gemm_batched_dp4a(ti, &hbuf, &qkvzbuf, 2 * key_dim + 2 * value_dim, embd, t_count, &act_codes, &act_scales)?;
                } else {
                    self.gemm_batched_dp4a(gt.qkv.unwrap(), &hbuf, &gdnubuf, conv_dim, embd, t_count, &act_codes, &act_scales)?;
                    self.gemm_batched_dp4a(gt.gate_z.unwrap(), &hbuf, &zbuf, value_dim, embd, t_count, &act_codes, &act_scales)?;
                }
                if let Some(ti) = gt.beta_alpha {
                    self.gemm_batched_dp4a(ti, &hbuf, &babuf, 2 * hv, embd, t_count, &act_codes, &act_scales)?;
                } else {
                    let mut braw = alloc(t_count * hv)?;
                    let mut araw = alloc(t_count * hv)?;
                    self.gemm_batched_dp4a(gt.beta.unwrap(), &hbuf, &braw, hv, embd, t_count, &act_codes, &act_scales)?;
                    self.gemm_batched_dp4a(gt.alpha.unwrap(), &hbuf, &araw, hv, embd, t_count, &act_codes, &act_scales)?;
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.ty_of(gt.a) as i32;
                    let dt_ty = self.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    let (bs_i, as_i) = (hv as i32, hv as i32);
                    launch!(self, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&braw, &bs_i, &araw, &as_i, &hv_i,
                             &self.tensors_dev[gt.a], &a_ty, &self.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                if fused {
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.ty_of(gt.a) as i32;
                    let dt_ty = self.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    let (bs_i, as_i) = ((2 * hv) as i32, (2 * hv) as i32);
                    let alpha_src = babuf.slice(hv..);
                    launch!(self, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&babuf, &bs_i, &alpha_src, &as_i, &hv_i,
                             &self.tensors_dev[gt.a], &a_ty, &self.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                // conv + l2norm + scan + gated norm: per-token T=1 launches
                // of the decode kernels on row slices (bitwise vs token loop;
                // the batched-T launches fuse the same math but conv/scan
                // state threading is only replicated exactly at T=1).
                let mixed_stride = (if fused { 2 * key_dim + 2 * value_dim } else { conv_dim }) as i32;
                let hist_lo = slot * (self.d_conv - 1) * conv_dim;
                let hist = self.conv_hist.slice(hist_lo..hist_lo + (self.d_conv - 1) * conv_dim);
                let w_ty = self.ty_of(gt.conv1d) as i32;
                let w_rb = self.row_bytes(gt.conv1d, self.d_conv) as i32;
                let (c1_i, k_i) = (1i32, self.d_conv as i32);
                let c_i = conv_dim as i32;
                let st_lo = slot * hv * self.dv * self.dk;
                let state = self.gdn_state.slice(st_lo..st_lo + hv * self.dv * self.dk);
                let norm_ty = self.ty_of(gt.norm) as i32;
                for t in 0..t_count {
                    {
                        let mixed = if fused {
                            qkvzbuf.slice(t * mixed_stride as usize..(t + 1) * mixed_stride as usize)
                        } else {
                            gdnubuf.slice(t * conv_dim..(t + 1) * conv_dim)
                        };
                        let mut postrow = postbuf.slice_mut(t * conv_dim..(t + 1) * conv_dim);
                        let grid = ((conv_dim as u32) + BLOCK - 1) / BLOCK;
                        launch!(self, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&mixed, &mixed_stride, &hist, &self.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut postrow, &c1_i, &c_i, &k_i]);
                    }
                    {
                        let mut postrow = postbuf.slice_mut(t * conv_dim..(t + 1) * conv_dim);
                        let q_scale = (self.dk as f32).sqrt().recip();
                        let grid = ((hk as u32) + 3) / 4;
                        let (hk_i, dk_i) = (hk as i32, self.dk as i32);
                        let (off0, offk) = (0i32, key_dim as i32);
                        launch!(self, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut postrow, &c1_i, &hk_i, &dk_i, &off0, &c_i, &q_scale, &eps]);
                        let one = 1.0f32;
                        launch!(self, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut postrow, &c1_i, &hk_i, &dk_i, &offk, &c_i, &one, &eps]);
                    }
                    {
                        let postrow = postbuf.slice(t * conv_dim..(t + 1) * conv_dim);
                        let brow = betabuf.slice(t * hv..(t + 1) * hv);
                        let arow2 = alphabuf.slice(t * hv..(t + 1) * hv);
                        let mut orow = obuf.slice_mut(t * value_dim..(t + 1) * value_dim);
                        let (hk_i, hv_i, dk_i, dv_i, kd_i, vd_i) =
                            (hk as i32, hv as i32, self.dk as i32, self.dv as i32,
                             key_dim as i32, value_dim as i32);
                        if self.scan2_enabled() {
                            let col_groups = ((self.dv as u32) + 3) / 4;
                            let grid = (hv as u32 * col_groups + 3) / 4;
                            let sname = if self.dk == 128 { "q35_scan2_dk128_kernel" } else { "q35_scan2_dk16_kernel" };
                            launch!(self, sname, (grid, 1, 1), 128, 0,
                                    [&state, &postrow, &brow, &arow2, &mut orow,
                                     &c1_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                        } else {
                            launch!(self, "q35_scan_kernel", (hv as u32, 1, 1), 128, 0,
                                    [&state, &postrow, &brow, &arow2, &mut orow,
                                     &c1_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                        }
                    }
                    {
                        let (z_stride, z_off) = if fused { ((2 * key_dim + 2 * value_dim) as i32, conv_dim as i32) }
                                                else { (value_dim as i32, 0i32) };
                        let mut orow = obuf.slice_mut(t * value_dim..(t + 1) * value_dim);
                        let zrow = if fused {
                            qkvzbuf.slice(t * (2 * key_dim + 2 * value_dim)..(t + 1) * (2 * key_dim + 2 * value_dim))
                        } else {
                            zbuf.slice(t * value_dim..(t + 1) * value_dim)
                        };
                        let grid = ((hv as u32) + 3) / 4;
                        let (hv_i, dv_i, vd_i) = (hv as i32, self.dv as i32, value_dim as i32);
                        launch!(self, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut orow, &zrow, &z_stride, &z_off,
                                 &self.tensors_dev[gt.norm], &norm_ty, &c1_i, &hv_i, &dv_i, &vd_i, &eps]);
                    }
                }
                self.gemm_batched_dp4a(gt.out, &obuf, &tmpbuf, embd, value_dim, t_count, &act_codes, &act_scales)?;
                self.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
            }
            // ---- ffn ----
            {
                let ty = self.ty_of(l.post_norm) as i32;
                let ni = embd as i32;
                launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.tensors_dev[l.post_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
            }
            self.gemm_batched_dp4a(l.ffn_gate, &hbuf, &gbuf, ff, embd, t_count, &act_codes, &act_scales)?;
            self.gemm_batched_dp4a(l.ffn_up, &hbuf, &ubuf, ff, embd, t_count, &act_codes, &act_scales)?;
            {
                let ni = (t_count * ff) as i32;
                let grid = (((t_count * ff) as u32) + BLOCK - 1) / BLOCK;
                launch!(self, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&gbuf, &ubuf, &mut mbuf, &ni]);
            }
            self.gemm_batched_dp4a(l.ffn_down, &mbuf, &tmpbuf, embd, ff, t_count, &act_codes, &act_scales)?;
            self.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
        }
        // final norm (all rows into h)
        {
            let ty = self.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
        }
        self.state_pos += t_count;
        if self.mtp_active {
            self.mtp_catchup_rows(ids, &hbuf, start_pos)?;
        }
        let all = alloc(t_count * self.vocab)?;
        self.gemm_batched_dp4a(self.output, &hbuf, &all, self.vocab, embd, t_count, &act_codes, &act_scales)?;
        self.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
        let out = self.stream.clone_dtoh(&all).map_err(|e| e.to_string())?;
        self.mtp_refresh_pending_host()?;
        Ok(out)
    }

    /// Logits for every input position. T=2..=4 (MTP verify/replay rounds)
    /// uses forward_prompt_dp4a_batched: dp4a GEMM bodies copied verbatim
    /// from the token-loop GEMV kernels (same quantize math, lane mapping,
    /// reduction order) so outputs are bitwise-identical to the token
    /// loop; the bf16-MMA batched path is NOT used here (its staging flips
    /// near-tie argmaxes vs the GEMV decode path — measured on the 2B-MTP
    /// code prompt). Other T falls back to the token loop. Only caller is
    /// the server's MTP verify/replay (prompt-lookup is disabled for
    /// recurrent archs). SQUEEZE_NO_DP4A_VERIFY=1 forces the token loop.
    pub fn forward_prompt_cuda_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        if start_pos != self.state_pos {
            return Err(format!("qwen35 state_pos mismatch: start_pos {start_pos} != state_pos {} (reset_state first)", self.state_pos));
        }
        if start_pos + ids.len() > self.kv_cap { return Err("kv cap exceeded".into()); }
        if (2..=4).contains(&ids.len()) && std::env::var_os("SQUEEZE_NO_DP4A_VERIFY").is_none() {
            if std::env::var_os("SQUEEZE_DEBUG_SPEC").is_some() {
                eprintln!("mtp verify: batched dp4a T={}", ids.len());
            }
            return self.forward_prompt_dp4a_batched(ids, start_pos);
        }
        let mut out = Vec::with_capacity(ids.len() * self.vocab);
        for (i, &id) in ids.iter().enumerate() {
            let logits = self.forward_token(id, start_pos + i)?;
            out.extend_from_slice(&logits);
        }
        Ok(out)
    }
    fn forward_prompt_cuda_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        let t_count = ids.len();
        if t_count == 0 { return Err("empty prompt".into()); }
        if start_pos != self.state_pos {
            return Err(format!("qwen35 state_pos mismatch: start_pos {start_pos} != state_pos {} (reset_state first)", self.state_pos));
        }
        if start_pos + t_count > self.kv_cap { return Err("kv cap exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let (hk, hv) = (self.hk, self.hv);
        let (key_dim, value_dim, conv_dim) = (self.key_dim, self.value_dim, self.conv_dim);
        let alloc_stream = self.stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut tmpbuf = alloc(t_count * embd)?;
        let mut qgbuf = alloc(t_count * 2 * q_dim)?;
        let mut qbuf = alloc(t_count * q_dim)?;
        let mut gatebuf = alloc(t_count * q_dim)?;
        let mut kbuf = alloc(t_count * kv_dim)?;
        let mut vbuf = alloc(t_count * kv_dim)?;
        let mut abuf = alloc(t_count * q_dim)?;
        let mut gbuf = alloc(t_count * ff)?;
        let mut ubuf = alloc(t_count * ff)?;
        let mut mbuf = alloc(t_count * ff)?;
        let mut qkvzbuf = alloc(t_count * (2 * key_dim + 2 * value_dim))?;
        let mut gdnubuf = alloc(t_count * conv_dim)?;
        let mut babuf = alloc(t_count * 2 * hv)?;
        let mut betabuf = alloc(t_count * hv)?;
        let mut alphabuf = alloc(t_count * hv)?;
        let mut zbuf = alloc(t_count * value_dim)?;
        let mut postbuf = alloc(t_count * conv_dim)?;
        let mut obuf = alloc(t_count * value_dim)?;
        // Producer-fused bf16 activations (transferred from CudaQwen2):
        // norms/silu/gated-attn write bf16 directly. GDN gated-norm output
        // (gt.out input) and the final norm stay f32 (convert-inside GEMM /
        // MTP catch-up reads hbuf rows).
        let bf16act = self.bf16act_enabled();
        let alloc16 = |n: usize| alloc_stream.alloc_zeros::<u16>(n).map_err(|e| e.to_string());
        let mut hbf16 = if bf16act { alloc16(t_count * embd)? } else { alloc16(0)? };
        let mut abf16 = if bf16act { alloc16(t_count * q_dim)? } else { alloc16(0)? };
        let mut mbf16 = if bf16act { alloc16(t_count * ff)? } else { alloc16(0)? };
        // embedding rows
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
        if std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
            let v = self.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
            eprintln!("DBG emb x[0..4]={v:?}");
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            {
                let ty = self.ty_of(l.attn_norm) as i32;
                let ni = embd as i32;
                if bf16act {
                    launch!(self, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.attn_norm], &ty, &mut hbf16, &ni, &eps, &ni]);
                } else {
                    launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
                }
            }
            if let Some(f) = l.full {
                if bf16act {
                    self.gemm_batched_bf16(f.attn_q, &hbf16, &qgbuf, 2 * q_dim, embd, t_count)?;
                    self.gemm_batched_bf16(f.attn_k, &hbf16, &kbuf, kv_dim, embd, t_count)?;
                    self.gemm_batched_bf16(f.attn_v, &hbf16, &vbuf, kv_dim, embd, t_count)?;
                } else {
                    self.gemm_batched(f.attn_q, &hbuf, &qgbuf, 2 * q_dim, embd, t_count)?;
                    self.gemm_batched(f.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count)?;
                    self.gemm_batched(f.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count)?;
                }
                {
                    let (hd_i, qd_i) = (hd as i32, q_dim as i32);
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                            [&qgbuf, &mut qbuf, &mut gatebuf, &n, &hd_i, &qd_i]);
                }
                self.qknorm(f.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
                self.qknorm(f.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
                {
                    let pairs = (t_count * heads * self.n_rot / 2) as u32;
                    let pairs_i = pairs as i32;
                    let (pos_i, nr_i) = (start_pos as i32, self.n_rot as i32);
                    let (h_i, hd_i, sq_i) = (heads as i32, hd as i32, q_dim as i32);
                    launch!(self, "q35_rope_partial_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut qbuf, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn, &sq_i, &pairs_i]);
                    let pairs_k = (t_count * kv_heads * self.n_rot / 2) as u32;
                    let pairs_k_i = pairs_k as i32;
                    let (kh_i, sk_i) = (kv_heads as i32, kv_dim as i32);
                    launch!(self, "q35_rope_partial_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut kbuf, &kh_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn, &sk_i, &pairs_k_i]);
                }
                let slot = self.kv_slot_of_layer[li].unwrap();
                {
                    let loff = slot * self.kv_cap * kv_dim + start_pos * kv_dim;
                    let soff = slot * self.kv_cap * (kv_dim / 32) + start_pos * (kv_dim / 32);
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
                    let loff = slot * self.kv_cap * kv_dim;
                    let soff = slot * self.kv_cap * (kv_dim / 32);
                    let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                    let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                    let (pos_i, hd_i, kvd_i, cap_i, qd_i) =
                        (start_pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32, q_dim as i32);
                    let scale = self.attn_scale;
                    let softcap0 = 0.0f32;
                    let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                    if (hd == 128 || hd == 256) && std::env::var_os("SQUEEZE_NO_FA2").is_none() {
                        let fa2name = if hd == 128 { "attn_fa2_kernel_q8_128" } else { "attn_fa2_kernel_q8_256" };
                        let t_i = t_count as i32;
                        let grid_y = ((t_count as u32) + 15) / 16;
                        launch!(self, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &qd_i]);
                    } else {
                        launch!(self, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qd_i, &swin, &softcap0]);
                    }
                }
                if bf16act {
                    // sigmoid in f32, bf16 store: identical to classic
                    // sigmoid_mul followed by the convert-inside GEMM.
                    let n = (t_count * q_dim) as i32;
                    let grid = ((((t_count * q_dim) / 2) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_sigmoid_mul_bf16_kernel", (grid, 1, 1), BLOCK, 0,
                            [&abuf, &gatebuf, &mut abf16, &n]);
                    self.gemm_batched_bf16(f.attn_out, &abf16, &tmpbuf, embd, q_dim, t_count)?;
                } else {
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&mut abuf, &gatebuf, &n]);
                    self.gemm_batched(f.attn_out, &abuf, &tmpbuf, embd, q_dim, t_count)?;
                }
                self.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
                if li < 6 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    let v = self.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
                    eprintln!("DBG L{li} post-attn x[0..4]={v:?}");
                }
            } else if let Some(gt) = l.gdn {
                let slot = self.gdn_slot_of_layer[li].unwrap();
                let fused = gt.qkvz.is_some();
                if bf16act {
                    if let Some(ti) = gt.qkvz {
                        self.gemm_batched_bf16(ti, &hbf16, &qkvzbuf, 2 * key_dim + 2 * value_dim, embd, t_count)?;
                    } else {
                        self.gemm_batched_bf16(gt.qkv.unwrap(), &hbf16, &gdnubuf, conv_dim, embd, t_count)?;
                        self.gemm_batched_bf16(gt.gate_z.unwrap(), &hbf16, &zbuf, value_dim, embd, t_count)?;
                    }
                    if let Some(ti) = gt.beta_alpha {
                        self.gemm_batched_bf16(ti, &hbf16, &babuf, 2 * hv, embd, t_count)?;
                    }
                } else if let Some(ti) = gt.qkvz {
                    self.gemm_batched(ti, &hbuf, &qkvzbuf, 2 * key_dim + 2 * value_dim, embd, t_count)?;
                } else {
                    self.gemm_batched(gt.qkv.unwrap(), &hbuf, &gdnubuf, conv_dim, embd, t_count)?;
                    self.gemm_batched(gt.gate_z.unwrap(), &hbuf, &zbuf, value_dim, embd, t_count)?;
                }
                if !bf16act {
                    if let Some(ti) = gt.beta_alpha {
                        self.gemm_batched(ti, &hbuf, &babuf, 2 * hv, embd, t_count)?;
                    }
                }
                if gt.beta_alpha.is_none() {
                    // Split raw beta/alpha into temp allocs (kernel outputs
                    // land in betabuf/alphabuf; no strided gemm needed).
                    let mut braw = alloc(t_count * hv)?;
                    let mut araw = alloc(t_count * hv)?;
                    if bf16act {
                        self.gemm_batched_bf16(gt.beta.unwrap(), &hbf16, &braw, hv, embd, t_count)?;
                        self.gemm_batched_bf16(gt.alpha.unwrap(), &hbf16, &araw, hv, embd, t_count)?;
                    } else {
                        self.gemm_batched(gt.beta.unwrap(), &hbuf, &braw, hv, embd, t_count)?;
                        self.gemm_batched(gt.alpha.unwrap(), &hbuf, &araw, hv, embd, t_count)?;
                    }
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.ty_of(gt.a) as i32;
                    let dt_ty = self.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    launch!(self, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&braw, &hv_i, &araw, &hv_i, &hv_i,
                             &self.tensors_dev[gt.a], &a_ty, &self.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                if fused {
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.ty_of(gt.a) as i32;
                    let dt_ty = self.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    let (bs_i, as_i) = ((2 * hv) as i32, (2 * hv) as i32);
                    let alpha_src = babuf.slice(hv..);
                    launch!(self, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&babuf, &bs_i, &alpha_src, &as_i, &hv_i,
                             &self.tensors_dev[gt.a], &a_ty, &self.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                // conv1d over all tokens (hist slice per slot)
                {
                    let mixed_stride = (if fused { 2 * key_dim + 2 * value_dim } else { conv_dim }) as i32;
                    let hist_lo = slot * (self.d_conv - 1) * conv_dim;
                    let hist = self.conv_hist.slice(hist_lo..hist_lo + (self.d_conv - 1) * conv_dim);
                    let w_ty = self.ty_of(gt.conv1d) as i32;
                    let w_rb = self.row_bytes(gt.conv1d, self.d_conv) as i32;
                    let (t_i, c_i, k_i) = (t_count as i32, conv_dim as i32, self.d_conv as i32);
                    let grid = ((conv_dim as u32) + BLOCK - 1) / BLOCK;
                    if fused {
                        launch!(self, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&qkvzbuf, &mixed_stride, &hist, &self.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut postbuf, &t_i, &c_i, &k_i]);
                    } else {
                        launch!(self, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&gdnubuf, &mixed_stride, &hist, &self.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut postbuf, &t_i, &c_i, &k_i]);
                    }
                    if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        let v = self.stream.clone_dtoh(&postbuf.slice(0..4)).map_err(|e| e.to_string())?;
                        let vk = self.stream.clone_dtoh(&postbuf.slice(key_dim..key_dim + 2)).map_err(|e| e.to_string())?;
                        let vv = self.stream.clone_dtoh(&postbuf.slice(2 * key_dim..2 * key_dim + 2)).map_err(|e| e.to_string())?;
                        eprintln!("DBG L0 conv post[0..4]={v:?} post[key..key+2]={vk:?} post[2key..2key+2]={vv:?}");
                    }
                }
                // l2norm q/k rows
                {
                    let q_scale = (self.dk as f32).sqrt().recip();
                    let grid = (((t_count * hk) as u32) + 3) / 4;
                    let (t_i, hk_i, dk_i, c_i) = (t_count as i32, hk as i32, self.dk as i32, conv_dim as i32);
                    let (off0, offk) = (0i32, key_dim as i32);
                    launch!(self, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                            [&mut postbuf, &t_i, &hk_i, &dk_i, &off0, &c_i, &q_scale, &eps]);
                    let one = 1.0f32;
                    launch!(self, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                            [&mut postbuf, &t_i, &hk_i, &dk_i, &offk, &c_i, &one, &eps]);
                }
                // delta-rule scan (serial T inside kernel, parallel over hv)
                {
                    let st_lo = slot * hv * self.dv * self.dk;
                    let state = self.gdn_state.slice(st_lo..st_lo + hv * self.dv * self.dk);
                    let (t_i, c_i, hk_i, hv_i, dk_i, dv_i, kd_i, vd_i) =
                        (t_count as i32, conv_dim as i32, hk as i32, hv as i32, self.dk as i32, self.dv as i32,
                         key_dim as i32, value_dim as i32);
                    if self.scan2_enabled() {
                        let col_groups = ((self.dv as u32) + 3) / 4;
                        let grid = (hv as u32 * col_groups + 3) / 4;
                        let sname = if self.dk == 128 { "q35_scan2_dk128_kernel" } else { "q35_scan2_dk16_kernel" };
                        launch!(self, sname, (grid, 1, 1), 128, 0,
                                [&state, &postbuf, &betabuf, &alphabuf, &mut obuf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    } else {
                        launch!(self, "q35_scan_kernel", (hv as u32, 1, 1), 128, 0,
                                [&state, &postbuf, &betabuf, &alphabuf, &mut obuf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    }
                }
                // gated norm
                {
                    let (z_stride, z_off) = if fused { ((2 * key_dim + 2 * value_dim) as i32, conv_dim as i32) }
                                            else { (value_dim as i32, 0i32) };
                    let norm_ty = self.ty_of(gt.norm) as i32;
                    let grid = (((t_count * hv) as u32) + 3) / 4;
                    let (t_i, hv_i, dv_i, vd_i) = (t_count as i32, hv as i32, self.dv as i32, value_dim as i32);
                    if fused {
                        launch!(self, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut obuf, &qkvzbuf, &z_stride, &z_off,
                                 &self.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    } else {
                        launch!(self, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut obuf, &zbuf, &z_stride, &z_off,
                                 &self.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    }
                    if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        let v = self.stream.clone_dtoh(&obuf.slice(0..4)).map_err(|e| e.to_string())?;
                        eprintln!("DBG L0 gated o[0..4]={v:?}");
                        let ba = self.stream.clone_dtoh(&betabuf.slice(0..4)).map_err(|e| e.to_string())?;
                        let aa = self.stream.clone_dtoh(&alphabuf.slice(0..4)).map_err(|e| e.to_string())?;
                        eprintln!("DBG L0 beta[0..4]={ba:?} alpha[0..4]={aa:?}");
                        for vh in 0..4 {
                            let ov = self.stream.clone_dtoh(&obuf.slice(vh * self.dv..vh * self.dv + 1)).map_err(|e| e.to_string())?;
                            eprintln!("DBG L0 vh{vh} o0={}", ov[0]);
                        }
                    }
                }
                self.gemm_batched(gt.out, &obuf, &tmpbuf, embd, value_dim, t_count)?;
                if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    let v = self.stream.clone_dtoh(&tmpbuf.slice(0..4)).map_err(|e| e.to_string())?;
                    let vo = self.stream.clone_dtoh(&obuf.slice(0..value_dim)).map_err(|e| e.to_string())?;
                    let (mut s1, mut s2) = (0f32, 0f32);
                    for x in &vo { s1 += *x; s2 += x * x; }
                    eprintln!("DBG L0 out tmp[0..4]={v:?} obufsum={s1} obufss={s2}");
                }
                self.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
                if li < 6 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    let v = self.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
                    eprintln!("DBG L{li} post-gdn x[0..4]={v:?}");
                }
            }
            // ---- ffn ----
            {
                let ty = self.ty_of(l.post_norm) as i32;
                let ni = embd as i32;
                if bf16act {
                    launch!(self, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.post_norm], &ty, &mut hbf16, &ni, &eps, &ni]);
                } else {
                    launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.tensors_dev[l.post_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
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
                self.gemm_batched_bf16(l.ffn_down, &mbf16, &tmpbuf, embd, ff, t_count)?;
            } else {
                self.gemm_batched(l.ffn_down, &mbuf, &tmpbuf, embd, ff, t_count)?;
            }
            self.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
            if li < 6 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let v = self.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
                eprintln!("DBG L{li} t0 x[0..4]={v:?}");
            }
        }
        // final norm (all rows into h)
        {
            let ty = self.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            launch!(self, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
        }
        self.state_pos += t_count;
        // MTP catch-up over the final-norm rows (hbuf untouched by the step
        // scratch; logit buffers computed before/after are unaffected).
        if self.mtp_active {
            self.mtp_catchup_rows(ids, &hbuf, start_pos)?;
        }
        if all_logits {
            let all = self.stream.alloc_zeros::<f32>(t_count * self.vocab)
                .map_err(|e| e.to_string())?;
            self.gemm_batched(self.output, &hbuf, &all, self.vocab, embd, t_count)?;
            self.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
            let out = self.stream.clone_dtoh(&all).map_err(|e| e.to_string())?;
            self.mtp_refresh_pending_host()?;
            return Ok(out);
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
        let logits = self.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        self.mtp_refresh_pending_host()?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "needs GPU + model file: run with --ignored"]
    fn gpu_matches_cpu_logits() {
        let path = "/tmp/tiny-q35-fused.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skip: {path} missing (regenerate with /tmp/opencode/mkgdn_tiny.py)");
            return;
        }
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::qwen35::Qwen35::new(&m, cfg, 64).unwrap();
        let mut gpu = CudaQwen35::new(&m, cfg2, 64).unwrap();
        for (pos, tok) in [72u32, 101, 108].iter().enumerate() {
            let lc = cpu.forward_token(*tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(*tok, pos).unwrap();
            let ac = crate::sample::argmax(&lc);
            let ag = crate::sample::argmax(&lg);
            eprintln!("pos{pos} tok{tok} cpu_top={ac} gpu_top={ag} cpu_logit[ac]={} gpu_logit[ac]={} gpu_logit[ag]={}",
                lc[ac as usize], lg[ac as usize], lg[ag as usize]);
            assert_eq!(ac, ag, "pos {pos} cpu {ac} gpu {ag}");
        }
        let cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::qwen35::Qwen35::new(&m, cfg3, 64).unwrap();
        let mut gpu2 = CudaQwen35::new(&m, cfg4, 64).unwrap();
        let ids = [72u32, 101, 108, 108, 111];
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        let ac = crate::sample::argmax(&lc);
        let ag = crate::sample::argmax(&lg);
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
    }
}
