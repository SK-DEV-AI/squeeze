//! CUDA (SM86) qwen35 hybrid forward: same equations as arch::qwen35 CPU
//! path. GDN layers use new `q35_*` kernels (conv1d state update, delta-rule
//! scan, gated norm — eager only in v1; decode graphs are a follow-up: the
//! scan/conv kernels are already capture-shaped (all args constant, state
//! in persistent device buffers), only rope/attn/KV-store/embed need the
//! dev_state variants that already exist for qwen2/gemma plus a partial-rope
//! graph variant). Full-attention layers reuse the existing Q8-KV/FA2
//! machinery after a q/gate de-interleave split.

use crate::arch::cuda_common::{bf16act_enabled, CudaCommon, GraphHandle, Res, BLOCK};
use crate::config::{ArchConfig, HybridLayerTensors, MtpTensors};
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaSlice, PushKernelArg};

pub struct CudaQwen35 {
    cfg: ArchConfig,
    layers: Vec<HybridLayerTensors>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    common: CudaCommon,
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
    // MTP cost-split profile counters (SQUEEZE_MTP_PROFILE=1, debug aid).
    prof_on: bool, prof_draft_us: u64, prof_dtoh_us: u64,
    prof_verify_us: u64, prof_catchup_us: u64, prof_n: u64,
    // CUDA-graph decode state (mirrors CudaQwen2/CudaGemma): dev_state[0]=
    // token_id, dev_state[1]=pos, updated per replay (one 8-byte async htod
    // on the decode stream). Single graph covers [0, kv_cap). GDN kernels
    // are capture-constant as-is (state in persistent device buffers);
    // only embedding/rope/KV-store/attention need *_graph variants.
    dev_state: CudaSlice<i32>,
    // Split-KV decode scratch: [heads][16 splits][hd] partials + m/l
    // (mirrors CudaQwen2; used when pos >= 4096 in full-attention layers).
    part_acc: CudaSlice<f32>, part_m: CudaSlice<f32>, part_l: CudaSlice<f32>,
    graph: GraphHandle,
    graph_stage: u8,
    graphs_enabled: bool,
    // MTP draft-step graph state (separate dev_state so trunk graphs and
    // draft graphs never share baked pointers): [0]=token_id, [1]=pos.
    mtp_dev_state: CudaSlice<i32>,
    mtp_graph: GraphHandle,
    mtp_graph_enabled: bool,
    mtp_graph_stage: u8,
}

impl CudaQwen35 {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "qwen35" {
            return Err(format!("cuda qwen35 module: unsupported arch {}", cfg.arch));
        }
        // Geometry validation is shared with the CPU module in config.rs
        // (gdn_geometry + validate_qwen35_tensors; same checks/messages).
        let geom = crate::config::gdn_geometry(&cfg)?;
        let (hk, hv, dk, dv) = (geom.hk, geom.hv, geom.dk, geom.dv);
        let (key_dim, value_dim) = (geom.key_dim, geom.value_dim);
        let conv_dim = geom.conv_dim;
        let d_conv = geom.d_conv;
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = crate::arch::cuda_common::new_stream(&ctx)?;
        let module = crate::arch::cuda_common::load_kernel_module(&ctx)?;
        let fns = crate::arch::cuda_common::load_fns(&module, &["gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
                     "add_inplace_kernel", "silu_mul_kernel", "mul_scalar_kernel", "copy_f32_kernel",
                     "attn_kernel_q8", "attn_batched_kernel_q8", "attn_fa2_kernel_q8_128", "attn_fa2_kernel_q8_256", "attn_split_kernel_q8_128", "attn_split_kernel_q8_256", "attn_split_combine_kernel", "attn_kernel_q8s128", "quantize_q8_batched_kernel", "quantize_q8_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel",
                     "rmsnorm_batched_kernel", "rmsnorm_batched_bf16_kernel", "silu_mul_bf16_kernel", "q35_sigmoid_mul_bf16_kernel", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128", "gemm_mma_128x128", "add_bias_batched_kernel", "qknorm_kernel", "gemv_q4k_int8_kernel",
                     "copy_rows_dequant_kernel",
                     "q35_conv_kernel", "q35_beta_alpha_kernel", "q35_l2norm_kernel", "q35_scan_kernel", "q35_scan2_dk128_kernel", "q35_scan2_dk16_kernel",
                     "q35_gated_norm_kernel", "q35_gated_norm_bf16_kernel", "q35_qgate_split_kernel", "q35_sigmoid_mul_kernel",
                     "q35_rope_partial_kernel", "q35_rope_partial_batched_kernel",
                     "copy_dequant_token_graph_kernel", "quantize_q8_kv_graph_kernel",
                     "attn_kernel_q8_graph", "attn_kernel_q8s128_graph", "q35_rope_partial_kernel_graph",
                      "gemm_batched_int8_t2", "gemm_batched_int8_t3", "gemm_batched_int8_t4",
                      "gemm_batched_q6k_t2", "gemm_batched_q6k_t3", "gemm_batched_q6k_t4",
                      "gemm_batched_q4k_t2", "gemm_batched_q4k_t3", "gemm_batched_q4k_t4",
                      "gemm_batched_scalar_t2", "gemm_batched_scalar_t3", "gemm_batched_scalar_t4"])?;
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
        let validated = crate::config::validate_qwen35_tensors(m, &cfg, &layers, &mtp, vocab, &geom)?;
        let kv_dim = validated.kv_dim;
        let q_dim = validated.q_dim;
        let n_rot = validated.n_rot;
        let (freqs_host, rope_attn) = cfg.rope_freqs(cfg.rope_freq_base, n_rot);
        let freqs_dev = stream.clone_htod(&freqs_host[..]).map_err(|e| e.to_string())?;
        let kv_slot_of_layer = validated.kv_slot_of_layer;
        let gdn_slot_of_layer = validated.gdn_slot_of_layer;
        let n_full = validated.n_full;
        let n_gdn = validated.n_gdn;
        let mtp_active = mtp.is_some() && std::env::var_os("SQUEEZE_NO_SPEC").is_none();
        // upload all weights once (siblings do wholesale; selective upload
        // for VL-class files is a follow-up, see spec §4.3)
        let nl_all = cfg.block_count as usize;
        let tensors_dev = crate::arch::cuda_common::upload_tensors(&stream, m, &(0..nl_all), nl_all)?;
        let common = CudaCommon::new(stream.clone(), module, fns, tensors_dev,
            m.tensors().iter().map(|t| t.ty).collect(),
            cfg.norm_rms_eps as f32, ("gemm_mma_bf16x_64x128", 64, 128))?;
        let alloc_stream = stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        Ok(CudaQwen35 {
            cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            common, kv_cap,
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
            prof_on: std::env::var_os("SQUEEZE_MTP_PROFILE").is_some(),
            prof_draft_us: 0, prof_dtoh_us: 0, prof_verify_us: 0, prof_catchup_us: 0, prof_n: 0,
            dev_state: alloc_stream.alloc_zeros::<i32>(2).map_err(|e| e.to_string())?,
            part_acc: alloc(q_dim * 16)?,
            part_m: alloc(q_dim * 16 / hd)?,
            part_l: alloc(q_dim * 16 / hd)?,
            graph: GraphHandle(None),
            graph_stage: 0,
            mtp_dev_state: alloc_stream.alloc_zeros::<i32>(2).map_err(|e| e.to_string())?,
            mtp_graph: GraphHandle(None),
            mtp_graph_enabled: std::env::var("SQUEEZE_MTP_GRAPH").map(|v| v == "1").unwrap_or(false),
            mtp_graph_stage: 0,
            // Escape hatch SQUEEZE_NO_GRAPHS=1; debug dtoh paths bypass graphs.
            // MTP catch-up hooks after every forward, so decode graphs stay
            // off in MTP mode (eager v1; draft steps are never captured).
            graphs_enabled: crate::arch::cuda_common::graphs_enabled_from_env() && !mtp_active,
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
            crate::launch!(self.common, "mul_scalar_kernel", (g1, 1, 1), BLOCK, 0, [&mut self.gdn_state, &zero, &n1]);
        }
        let n2 = self.conv_hist.len() as i32;
        if n2 > 0 {
            let g2 = ((n2 as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "mul_scalar_kernel", (g2, 1, 1), BLOCK, 0, [&mut self.conv_hist, &zero, &n2]);
        }
        // MTP KV + pending (codes are i8: bulk-zero via htod; rare path).
        if self.mtp_kv_k_codes.len() > 0 {
            let z = vec![0i8; self.mtp_kv_k_codes.len()];
            self.common.stream.memcpy_htod(&z[..], &mut self.mtp_kv_k_codes).map_err(|e| e.to_string())?;
        }
        if self.mtp_kv_v_codes.len() > 0 {
            let z = vec![0i8; self.mtp_kv_v_codes.len()];
            self.common.stream.memcpy_htod(&z[..], &mut self.mtp_kv_v_codes).map_err(|e| e.to_string())?;
        }
        // scales are f32 buffers; zero via mul_scalar.
        if self.mtp_kv_k_scales.len() > 0 {
            let n = self.mtp_kv_k_scales.len() as i32;
            let g = ((self.mtp_kv_k_scales.len() as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "mul_scalar_kernel", (g, 1, 1), BLOCK, 0, [&mut self.mtp_kv_k_scales, &zero, &n]);
        }
        if self.mtp_kv_v_scales.len() > 0 {
            let n = self.mtp_kv_v_scales.len() as i32;
            let g = ((self.mtp_kv_v_scales.len() as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "mul_scalar_kernel", (g, 1, 1), BLOCK, 0, [&mut self.mtp_kv_v_scales, &zero, &n]);
        }
        self.pending_valid = false;
        self.state_pos = 0;
        Ok(())
    }

    /// Device-side snapshot (d2d on the compute stream, no host round-trip):
    /// GDN state + conv history + MTP pending row. MTP KV rows are NOT
    /// snapshotted: replay rewrites them by position (CPU module trick).
    pub fn snapshot_state(&mut self) -> Res<()> {
        let st = self.common.stream.clone();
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
            let st = self.common.stream.clone();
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
            self.pending_host = self.common.stream.clone_dtoh(&self.mtp_pending_dev).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Batched small-T GEMM mirroring gemv()'s dispatch exactly (same
    /// type conditions, same quantize math, same warp accumulation order):
    /// Y[t][r] is bitwise identical to calling gemv(ti, x_t, y_t, ..) per
    /// token. codes/scales are [T][cols] / [T][cols/32] scratch.
    fn gemm_batched_dp4a(&self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>,
                         rows: usize, cols: usize, t_count: usize,
                         codes: &CudaSlice<i8>, ascales: &CudaSlice<f32>) -> Res<()> {
        let ty = self.common.ty_of(ti) as i32;
        let row_bytes = self.common.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        let grid = (rows as u32, 1, 1);
        let (k_int8, k_q6k, k_q4k, k_scalar): (&'static str, &'static str, &'static str, &'static str) = match t_count {
            2 => ("gemm_batched_int8_t2", "gemm_batched_q6k_t2", "gemm_batched_q4k_t2", "gemm_batched_scalar_t2"),
            3 => ("gemm_batched_int8_t3", "gemm_batched_q6k_t3", "gemm_batched_q4k_t3", "gemm_batched_scalar_t3"),
            4 => ("gemm_batched_int8_t4", "gemm_batched_q6k_t4", "gemm_batched_q4k_t4", "gemm_batched_scalar_t4"),
            _ => return Err(format!("dp4a batched: unsupported T={t_count}")),
        };
        let quantize = |common: &CudaCommon| -> Res<()> {
            let ni = cols_i;
            if cols % 32 != 0 { return Err("dp4a batched: cols%32!=0".into()); }
            crate::launch!(common, "quantize_q8_batched_kernel", ((t_count * (cols / 32)) as u32, 1, 1), 32, 0,
                    [x, codes, ascales, &t_i, &ni]);
            Ok(())
        };
        if ty == 14 && cols % 256 == 0 && cols <= 8192 {
            quantize(&self.common)?;
            crate::launch!(self.common, k_q6k, grid, 32, 0,
                    [&self.common.tensors_dev[ti], codes, ascales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
            quantize(&self.common)?;
            crate::launch!(self.common, k_int8, grid, 32, 0,
                    [&self.common.tensors_dev[ti], codes, ascales, y,
                     &rows_i, &cols_i, &ty, &row_bytes]);
            return Ok(());
        }
        if ty == 12 && cols % 256 == 0 && cols <= 8192 {
            quantize(&self.common)?;
            crate::launch!(self.common, k_q4k, grid, 32, 0,
                    [&self.common.tensors_dev[ti], codes, ascales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        crate::launch!(self.common, k_scalar, grid, BLOCK, 0,
                [&self.common.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes]);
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
    fn mtp_step_launch(&mut self, token_id: u32, pos: usize, graph_mode: bool) -> Res<()> {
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
            let ty = self.common.ty_of(emb_ti) as i32;
            let rb = self.common.row_bytes(emb_ti, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            if graph_mode {
                let tok_view = self.mtp_dev_state.slice(0..1);
                let rb_i = rb as i32;
                crate::launch!(self.common, "copy_dequant_token_graph_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.common.tensors_dev[emb_ti], &tok_view, &mut self.x, &ty, &cols_i, &rb_i]);
            } else {
                let row = self.common.tensors_dev[emb_ti].slice(token_id as usize * rb..(token_id as usize + 1) * rb);
                crate::launch!(self.common, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&row, &mut self.x, &ty, &cols_i]);
            }
        }
        {
            let (ni, ty_e, ty_h) = (embd as i32, self.common.ty_of(mt.enorm) as i32, self.common.ty_of(mt.hnorm) as i32);
            let e_out = self.mtp_concat.slice(0..embd);
            let h_out = self.mtp_concat.slice(embd..2 * embd);
            crate::launch!(self.common, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                    [&self.x, &self.common.tensors_dev[mt.enorm], &ty_e, &e_out, &ni, &eps]);
            crate::launch!(self.common, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                    [&self.mtp_hprev, &self.common.tensors_dev[mt.hnorm], &ty_h, &h_out, &ni, &eps]);
        }
        self.common.gemv(mt.eh_proj, &self.mtp_concat, &self.x, embd, 2 * embd)?;
        let l = mt.layer;
        self.common.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
        self.common.gemv(l.attn_q, &self.h, &self.qgate, 2 * q_dim, embd)?;
        self.common.gemv(l.attn_k, &self.h, &self.k, kv_dim, embd)?;
        self.common.gemv(l.attn_v, &self.h, &self.v, kv_dim, embd)?;
        {
            let (hd_i, qd_i) = (hd as i32, q_dim as i32);
            let n = q_dim as i32;
            let grid = ((n as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.qgate, &mut self.q, &mut self.gate_attn, &n, &hd_i, &qd_i]);
        }
        self.common.qknorm(l.attn_q_norm, &self.q, heads, hd, q_dim, 1)?;
        self.common.qknorm(l.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
        {
            let (pos_i, nr_i) = (pos as i32, self.n_rot as i32);
            let (h_i, kh_i, hd_i) = (heads as i32, kv_heads as i32, hd as i32);
            let pairs = (heads * self.n_rot / 2) as u32;
            let pairs_k = (kv_heads * self.n_rot / 2) as u32;
            if graph_mode {
                let pos_view = self.mtp_dev_state.slice(1..2);
                crate::launch!(self.common, "q35_rope_partial_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut self.q, &h_i, &hd_i, &nr_i, &pos_view, &self.freqs_dev, &self.rope_attn]);
                crate::launch!(self.common, "q35_rope_partial_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut self.k, &kh_i, &hd_i, &nr_i, &pos_view, &self.freqs_dev, &self.rope_attn]);
            } else {
                crate::launch!(self.common, "q35_rope_partial_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut self.q, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
                crate::launch!(self.common, "q35_rope_partial_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut self.k, &kh_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
            }
        }
        // MTP KV store at pos (single layer, offset 0)
        {
            let ni = kv_dim as i32;
            let nps = (kv_dim / 32) as u32;
            if graph_mode {
                let pos_view = self.mtp_dev_state.slice(1..2);
                let (co, so) = (0i64, 0i64);
                crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                        [&self.k, &self.mtp_kv_k_codes, &self.mtp_kv_k_scales, &co, &so, &pos_view, &ni]);
                crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                        [&self.v, &self.mtp_kv_v_codes, &self.mtp_kv_v_scales, &co, &so, &pos_view, &ni]);
            } else {
                let off = pos * kv_dim;
                let soff = pos * (kv_dim / 32);
                let mut kd = self.mtp_kv_k_codes.slice_mut(off..off + kv_dim);
                let mut ks = self.mtp_kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                let mut vd = self.mtp_kv_v_codes.slice_mut(off..off + kv_dim);
                let mut vs = self.mtp_kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
            }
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
            if graph_mode {
                let pos_view = self.mtp_dev_state.slice(1..2);
                let aname = if hd == 128 { "attn_kernel_q8s128_graph" } else { "attn_kernel_q8_graph" };
                crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                        [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                         &pos_view, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
            } else {
                let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                        [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                         &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
            }
        }
        {
            let ni = q_dim as i32;
            let grid = ((q_dim as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut self.attn, &self.gate_attn, &ni]);
        }
        self.common.gemv(l.attn_out, &self.attn, &self.tmp, embd, q_dim)?;
        self.common.add_inplace(&self.x, &self.tmp, embd)?;
        self.common.rmsnorm(&self.x, l.ffn_norm, &self.h, embd)?;
        self.common.gemv(l.ffn_gate, &self.h, &self.gate, ff, embd)?;
        self.common.gemv(l.ffn_up, &self.h, &self.up, ff, embd)?;
        {
            let ni = ff as i32;
            let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.gate, &self.up, &mut self.mid, &ni]);
        }
        self.common.gemv(l.ffn_down, &self.mid, &self.tmp, embd, ff)?;
        self.common.add_inplace(&self.x, &self.tmp, embd)?;
        let norm_ti = mt.shared_head_norm.unwrap_or(self.output_norm);
        self.common.rmsnorm(&self.x, norm_ti, &self.mtp_hout, embd)?;
        Ok(())
    }

    /// Shared-head projection for a draft step (const args: graph-safe).
    fn mtp_head_launch(&mut self) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let mt = self.mtp.expect("mtp_active implies resolved block");
        let head_ti = mt.shared_head_head.unwrap_or(self.output);
        self.common.gemv(head_ti, &self.mtp_hout, &self.logits, self.vocab, embd)?;
        if head_ti == self.output {
            self.common.bias(self.output_bias, &self.logits, self.vocab)?;
        }
        Ok(())
    }

    /// Greedy MTP draft step: stage host `h_prev`, run the block for
    /// `token_id` at `pos`, project through the shared head, return
    /// (argmax token, h_out) for chaining the next draft step.
    /// With SQUEEZE_MTP_GRAPH=1 the step+head sequence is captured after
    /// two warmup steps (mirrors the trunk decode-graph protocol) and
    /// replayed with device-side token/pos; catch-up stays eager.
    pub fn mtp_draft(&mut self, token_id: u32, h_prev: &[f32], pos: usize) -> Res<(u32, Vec<f32>)> {
        if !self.mtp_active { return Err("mtp not available".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        if h_prev.len() != embd { return Err(format!("mtp_draft: h_prev len {} != embd {embd}", h_prev.len())); }
        let prof_t0 = if self.prof_on { Some(std::time::Instant::now()) } else { None };
        self.common.stream.memcpy_htod(h_prev, &mut self.mtp_hprev).map_err(|e| e.to_string())?;
        let mut graphed = false;
        if self.mtp_graph_enabled && self.mtp_graph_stage == 2 && self.mtp_graph.0.is_some() {
            crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.mtp_dev_state, token_id, pos)?;
            let g = self.mtp_graph.0.as_ref().unwrap();
            match g.launch() {
                Ok(()) => graphed = true,
                Err(e) => {
                    eprintln!("squeeze: mtp draft graph launch failed ({e}); falling back to eager");
                    self.mtp_graph = GraphHandle(None);
                    self.mtp_graph_enabled = false;
                }
            }
        }
        if !graphed {
            if self.mtp_graph_enabled && self.mtp_graph_stage == 1 {
                // Warm token 2: graph-kernel variants eagerly (this token's
                // real execution), then capture the same sequence.
                crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.mtp_dev_state, token_id, pos)?;
                self.mtp_step_launch(token_id, pos, true)?;
                self.mtp_head_launch()?;
                self.mtp_graph_stage = 2;
                let stream = self.common.stream.clone();
                let mut graph = std::mem::replace(&mut self.mtp_graph, GraphHandle(None));
                let mut enabled = self.mtp_graph_enabled;
                crate::arch::cuda_common::capture_graph(&stream, &mut graph, &mut enabled, || {
                    self.mtp_step_launch(token_id, pos, true)?;
                    self.mtp_head_launch()
                });
                self.mtp_graph = graph;
                self.mtp_graph_enabled = enabled;
            } else {
                self.mtp_step_launch(token_id, pos, false)?;
                self.mtp_head_launch()?;
                if self.mtp_graph_enabled && self.mtp_graph_stage == 0 {
                    self.mtp_graph_stage = 1;
                }
            }
        }
        if let Some(t0) = prof_t0 {
            self.prof_draft_us += t0.elapsed().as_micros() as u64;
        }
        let prof_t1 = if self.prof_on { Some(std::time::Instant::now()) } else { None };
        let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        let h_out = self.common.stream.clone_dtoh(&self.mtp_hout).map_err(|e| e.to_string())?;
        if let Some(t1) = prof_t1 {
            self.prof_dtoh_us += t1.elapsed().as_micros() as u64;
            self.prof_n += 1;
            if self.prof_n % 64 == 0 {
                let n = self.prof_n as f64;
                eprintln!("mtp profile: draft={:.0}us dtoh={:.0}us verify={:.0}us catchup={:.0}us (n={})",
                    self.prof_draft_us as f64 / n, self.prof_dtoh_us as f64 / n,
                    self.prof_verify_us as f64 / n, self.prof_catchup_us as f64 / n, self.prof_n);
            }
        }
        Ok((crate::sample::argmax(&logits), h_out))
    }

    /// Decode catch-up: trunk launch already done and `self.h` holds the
    /// final-norm row h_t. Stage previous pending as hprev, publish h_t as
    /// the new pending (device-resident), then run the shifted step.
    fn mtp_catchup_token(&mut self, token_id: u32, pos: usize) -> Res<()> {
        if !self.mtp_active { return Ok(()); }
        let prof_t0 = if self.prof_on { Some(std::time::Instant::now()) } else { None };
        let embd = self.cfg.embedding_length as usize;
        let ni = embd as i32;
        let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
        let was_valid = self.pending_valid;
        {
            let src = self.mtp_pending_dev.slice(0..embd);
            crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_hprev, &ni]);
        }
        {
            let src = self.h.slice(0..embd);
            crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_pending_dev, &ni]);
        }
        self.pending_valid = true;
        if was_valid {
            self.mtp_step_launch(token_id, pos, false)?;
        }
        if let Some(t0) = prof_t0 { self.prof_catchup_us += t0.elapsed().as_micros() as u64; }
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
                crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_hprev, &ni]);
            } else {
                let src = hbuf.slice((t - 1) * embd..t * embd);
                crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_hprev, &ni]);
            }
            self.mtp_step_launch(ids[t], start_pos + t, false)?;
        }
        let last = (ids.len() - 1) * embd;
        let src = hbuf.slice(last..last + embd);
        crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.mtp_pending_dev, &ni]);
        self.pending_valid = true;
        Ok(())
    }

    fn mtp_refresh_pending_host(&mut self) -> Res<()> {
        if self.mtp_active {
            self.pending_host = self.common.stream.clone_dtoh(&self.mtp_pending_dev).map_err(|e| e.to_string())?;
        }
        Ok(())
    }


    /// Capture the decode step (graph-kernel launches only, no execution, no
    /// host syncs) into `self.graph`. Any failure disables graphs permanently
    /// for this instance; the caller has already produced correct logits
    /// eagerly for the current token, so failure only costs future speed.
    fn try_capture_graph(&mut self, token_id: u32, pos: usize) {
        // The shared helper needs &mut graph/enabled while the capture
        // closure mutably borrows self for the launch sequence — take the
        // graph handle out, run, put it back (capture runs once per
        // instance). dev_state is NOT swapped: captured kernels bake in
        // its device pointer, so it must stay the real slice.
        // dev_state values must be enqueued BEFORE capture begins: inside
        // the graph they would be recorded as a memcpy from a stack array.
        // (On the real slice — captured kernels bake in its pointer.)
        if crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos).is_err() {
            self.graphs_enabled = false;
            return;
        }
        let stream = self.common.stream.clone();
        let mut graph = std::mem::replace(&mut self.graph, GraphHandle(None));
        let mut enabled = self.graphs_enabled;
        crate::arch::cuda_common::capture_graph(&stream, &mut graph, &mut enabled, || self.forward_token_launch(token_id, pos, true));
        self.graph = graph;
        self.graphs_enabled = enabled;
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
            let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
            self.mtp_refresh_pending_host()?;
            self.state_pos += 1;
            return Ok(logits);
        }
        // Long-context decode uses split-KV eager path (graphs bypassed
        // while active; the captured graph covers all positions via the
        // device pos buffer, so replay resumes when pos drops back below
        // the threshold after a reset).
        let split_active = pos >= 4096 && matches!(self.cfg.head_dim(), 128 | 256)
            && std::env::var_os("SQUEEZE_NO_SPLITKV").is_none();
        if self.graphs_enabled && !split_active {
            if self.graph.0.is_some() {
                crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos)?;
                let g = self.graph.0.as_ref().unwrap();
                if let Err(e) = g.launch() {
                    eprintln!("squeeze: cuda graph launch failed ({e}); falling back to eager");
                    self.graph.0 = None;
                    self.graphs_enabled = false;
                } else {
                    let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                    self.state_pos += 1;
                    return Ok(logits);
                }
            } else if self.graph_stage == 0 {
                // Warm token 1: classic eager kernels (loads every kernel).
                self.forward_token_launch(token_id, pos, false)?;
                let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.state_pos += 1;
                self.graph_stage = 1;
                return Ok(logits);
            } else if self.graph_stage == 1 {
                // Warm token 2: graph-kernel variants eagerly, then capture.
                crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos)?;
                self.forward_token_launch(token_id, pos, true)?;
                let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.state_pos += 1;
                self.try_capture_graph(token_id, pos);
                self.graph_stage = 2;
                return Ok(logits);
            }
        }
        self.forward_token_launch(token_id, pos, false)?;
        let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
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
            let ty = self.common.ty_of(self.tok_embd) as i32;
            let rb = self.common.row_bytes(self.tok_embd, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            if graph_mode {
                let tok_view = self.dev_state.slice(0..1);
                let rb_i = rb as i32;
                crate::launch!(self.common, "copy_dequant_token_graph_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.common.tensors_dev[self.tok_embd], &tok_view, &mut self.x, &ty, &cols_i, &rb_i]);
            } else {
                let row = self.common.tensors_dev[self.tok_embd].slice(
                    token_id as usize * rb..(token_id as usize + 1) * rb);
                crate::launch!(self.common, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&row, &mut self.x, &ty, &cols_i]);
            }
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            self.common.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
            if let Some(f) = l.full {
                self.common.gemv(f.attn_q, &self.h, &self.qgate, 2 * q_dim, embd)?;
                self.common.gemv(f.attn_k, &self.h, &self.k, kv_dim, embd)?;
                self.common.gemv(f.attn_v, &self.h, &self.v, kv_dim, embd)?;
                // split [q|gate] -> compact q + gate buffers (norm/rope/attn
                // kernels then apply unchanged; per-head ops commute with split)
                {
                    let (hd_i, qd_i) = (hd as i32, q_dim as i32);
                    let n = q_dim as i32;
                    let grid = ((n as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                            [&self.qgate, &mut self.q, &mut self.gate_attn, &n, &hd_i, &qd_i]);
                }
                self.common.qknorm(f.attn_q_norm, &self.q, heads, hd, q_dim, 1)?;
                self.common.qknorm(f.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
                {
                    let (pos_i, nr_i) = (pos as i32, self.n_rot as i32);
                    let (h_i, kh_i, hd_i2) = (heads as i32, kv_heads as i32, hd as i32);
                    let pairs = (heads * self.n_rot / 2) as u32;
                    let pairs_k = (kv_heads * self.n_rot / 2) as u32;
                    if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        crate::launch!(self.common, "q35_rope_partial_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i2, &nr_i, &pos_view, &self.freqs_dev, &self.rope_attn]);
                        crate::launch!(self.common, "q35_rope_partial_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.k, &kh_i, &hd_i2, &nr_i, &pos_view, &self.freqs_dev, &self.rope_attn]);
                    } else {
                        crate::launch!(self.common, "q35_rope_partial_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i2, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn]);
                        crate::launch!(self.common, "q35_rope_partial_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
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
                        crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                                [&self.k, &self.kv_k_codes, &self.kv_k_scales, &co, &so, &pos_view, &ni]);
                        crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                                [&self.v, &self.kv_v_codes, &self.kv_v_scales, &co, &so, &pos_view, &ni]);
                    } else {
                        let off = (slot * self.kv_cap + pos) * kv_dim;
                        let soff = (slot * self.kv_cap + pos) * (kv_dim / 32);
                        let mut kd = self.kv_k_codes.slice_mut(off..off + kv_dim);
                        let mut ks = self.kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                        crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                        let mut vd = self.kv_v_codes.slice_mut(off..off + kv_dim);
                        let mut vs = self.kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                        crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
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
                    let use_split = !graph_mode && pos >= 4096 && (hd == 128 || hd == 256)
                        && std::env::var_os("SQUEEZE_NO_SPLITKV").is_none();
                    if use_split {
                        // Split-KV decode attention (mirrors CudaQwen2):
                        // [heads*splits] partials over KV range + combine.
                        let start0 = match self.cfg.layer_window(li) {
                            Some(w) => (pos + 1).saturating_sub(w as usize),
                            None => 0,
                        } as i32;
                        let visible = pos as i32 - start0 + 1;
                        let splits = ((visible + 1023) / 1024).clamp(1, 16);
                        let pname = if hd == 128 { "attn_split_kernel_q8_128" } else { "attn_split_kernel_q8_256" };
                        let (pos_i2, splits_i) = (pos as i32, splits);
                        crate::launch!(self.common, pname, (heads as u32 * splits as u32, 1, 1), 128, 0,
                                [&self.q, &kk, &ks, &vv, &vs, &mut self.part_acc, &mut self.part_m, &mut self.part_l,
                                 &pos_i2, &start0, &splits_i, &hd_i, &group, &kvd_i, &scale, &swin, &softcap0]);
                        crate::launch!(self.common, "attn_split_combine_kernel", (heads as u32, 1, 1), 128, 0,
                                [&self.part_acc, &self.part_m, &self.part_l, &mut self.attn, &hd_i, &splits_i]);
                    } else if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        let aname = if hd == 128 { "attn_kernel_q8s128_graph" } else { "attn_kernel_q8_graph" };
                        crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                                [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                                 &pos_view, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                    } else {
                        let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                        crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                                [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                                 &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                    }
                }
                {
                    let ni = q_dim as i32;
                    let grid = ((q_dim as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&mut self.attn, &self.gate_attn, &ni]);
                }
                self.common.gemv(f.attn_out, &self.attn, &self.tmp, embd, q_dim)?;
                self.common.add_inplace(&self.x, &self.tmp, embd)?;
            } else if let Some(gt) = l.gdn {
                let slot = self.gdn_slot_of_layer[li].unwrap();
                if let Some(ti) = gt.qkvz {
                    self.common.gemv(ti, &self.h, &self.qkvz, 2 * key_dim + 2 * value_dim, embd)?;
                } else {
                    self.common.gemv(gt.qkv.unwrap(), &self.h, &self.u_buf, conv_dim, embd)?;
                    self.common.gemv(gt.gate_z.unwrap(), &self.h, &self.zbuf, value_dim, embd)?;
                }
                if let Some(ti) = gt.beta_alpha {
                    self.common.gemv(ti, &self.h, &self.ba, 2 * hv, embd)?;
                } else {
                    self.common.gemv(gt.beta.unwrap(), &self.h, &self.beta_raw, hv, embd)?;
                    self.common.gemv(gt.alpha.unwrap(), &self.h, &self.alpha_raw, hv, embd)?;
                }
                // conv1d (T=1): hist slice per slot, mixed fused/split unified via stride
                {
                    let fused = gt.qkvz.is_some();
                    let mixed_stride = (if fused { 2 * key_dim + 2 * value_dim } else { conv_dim }) as i32;
                    let hist_lo = slot * (self.d_conv - 1) * conv_dim;
                    let hist = self.conv_hist.slice(hist_lo..hist_lo + (self.d_conv - 1) * conv_dim);
                    let w_ty = self.common.ty_of(gt.conv1d) as i32;
                    let w_rb = self.common.row_bytes(gt.conv1d, self.d_conv) as i32;
                    let (t_i, c_i, k_i) = (1i32, conv_dim as i32, self.d_conv as i32);
                    let grid = ((conv_dim as u32) + BLOCK - 1) / BLOCK;
                    if fused {
                        crate::launch!(self.common, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.qkvz, &mixed_stride, &hist, &self.common.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut self.qkv_post, &t_i, &c_i, &k_i]);
                    } else {
                        crate::launch!(self.common, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.u_buf, &mixed_stride, &hist, &self.common.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut self.qkv_post, &t_i, &c_i, &k_i]);
                    }
                }
                // beta/alpha from ba (fused interleaved or split buffers)
                {
                    let (hv_i, n_i) = (hv as i32, hv as i32);
                    let a_ty = self.common.ty_of(gt.a) as i32;
                    let dt_ty = self.common.ty_of(gt.dt_bias) as i32;
                    let grid = ((hv as u32) + BLOCK - 1) / BLOCK;
                    if gt.beta_alpha.is_some() {
                        let (bs_i, as_i) = ((2 * hv) as i32, (2 * hv) as i32);
                        let alpha_src = self.ba.slice(hv..2 * hv);
                        crate::launch!(self.common, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.ba, &bs_i, &alpha_src, &as_i, &hv_i,
                                 &self.common.tensors_dev[gt.a], &a_ty, &self.common.tensors_dev[gt.dt_bias], &dt_ty,
                                 &mut self.beta_buf, &mut self.alpha_buf, &n_i]);
                    } else {
                        let (bs_i, as_i) = (hv as i32, hv as i32);
                        crate::launch!(self.common, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.beta_raw, &bs_i, &self.alpha_raw, &as_i, &hv_i,
                                 &self.common.tensors_dev[gt.a], &a_ty, &self.common.tensors_dev[gt.dt_bias], &dt_ty,
                                 &mut self.beta_buf, &mut self.alpha_buf, &n_i]);
                    }
                }
                // l2norm q (scaled) and k on post-conv activations
                {
                    let q_scale = (self.dk as f32).sqrt().recip();
                    let grid = ((hk as u32) + 3) / 4;
                    let (t_i, hk_i, dk_i, c_i) = (1i32, hk as i32, self.dk as i32, conv_dim as i32);
                    let (off0, offk) = (0i32, key_dim as i32);
                    crate::launch!(self.common, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                            [&mut self.qkv_post, &t_i, &hk_i, &dk_i, &off0, &c_i, &q_scale, &eps]);
                    let one = 1.0f32;
                    crate::launch!(self.common, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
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
                        crate::launch!(self.common, sname, (grid, 1, 1), 128, 0,
                                [&state, &self.qkv_post, &self.beta_buf, &self.alpha_buf, &mut self.o_buf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    } else {
                        crate::launch!(self.common, "q35_scan_kernel", (hv as u32, 1, 1), 128, 0,
                                [&state, &self.qkv_post, &self.beta_buf, &self.alpha_buf, &mut self.o_buf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    }
                }
                // gated norm
                {
                    let fused = gt.qkvz.is_some();
                    let (z_stride, z_off) = if fused { ((2 * key_dim + 2 * value_dim) as i32, conv_dim as i32) }
                                            else { (value_dim as i32, 0i32) };
                    let norm_ty = self.common.ty_of(gt.norm) as i32;
                    let grid = ((hv as u32) + 3) / 4;
                    let (t_i, hv_i, dv_i, vd_i) = (1i32, hv as i32, self.dv as i32, value_dim as i32);
                    if fused {
                        crate::launch!(self.common, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut self.o_buf, &self.qkvz, &z_stride, &z_off,
                                 &self.common.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    } else {
                        crate::launch!(self.common, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut self.o_buf, &self.zbuf, &z_stride, &z_off,
                                 &self.common.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    }
                }
                self.common.gemv(gt.out, &self.o_buf, &self.tmp, embd, value_dim)?;
                self.common.add_inplace(&self.x, &self.tmp, embd)?;
            }
            // ---- ffn ----
            self.common.rmsnorm(&self.x, l.post_norm, &self.h, embd)?;
            self.common.gemv(l.ffn_gate, &self.h, &self.gate, ff, embd)?;
            self.common.gemv(l.ffn_up, &self.h, &self.up, ff, embd)?;
            {
                let ni = ff as i32;
                let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.gate, &self.up, &mut self.mid, &ni]);
            }
            self.common.gemv(l.ffn_down, &self.mid, &self.tmp, embd, ff)?;
            self.common.add_inplace(&self.x, &self.tmp, embd)?;
        }
        self.common.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.common.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.common.bias(self.output_bias, &self.logits, self.vocab)?;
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
        let alloc_stream = self.common.stream.clone();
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
            let ty = self.common.ty_of(self.tok_embd) as i32;
            let rb = self.common.row_bytes(self.tok_embd, embd) as i32;
            let ids_i32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
            let ids_dev = self.common.stream.clone_htod(&ids_i32[..]).map_err(|e| e.to_string())?;
            let total = (t_count * embd) as u32;
            let grid = (total + BLOCK - 1) / BLOCK;
            let (t_i, cols_i) = (t_count as i32, embd as i32);
            crate::launch!(self.common, "copy_rows_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.common.tensors_dev[self.tok_embd], &ids_dev, &mut xbuf, &ty, &rb, &t_i, &cols_i]);
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            {
                let ty = self.common.ty_of(l.attn_norm) as i32;
                let ni = embd as i32;
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.common.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
            }
            if let Some(f) = l.full {
                self.gemm_batched_dp4a(f.attn_q, &hbuf, &qgbuf, 2 * q_dim, embd, t_count, &act_codes, &act_scales)?;
                self.gemm_batched_dp4a(f.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count, &act_codes, &act_scales)?;
                self.gemm_batched_dp4a(f.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count, &act_codes, &act_scales)?;
                {
                    let (hd_i, qd_i) = (hd as i32, q_dim as i32);
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                            [&qgbuf, &mut qbuf, &mut gatebuf, &n, &hd_i, &qd_i]);
                }
                self.common.qknorm(f.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
                self.common.qknorm(f.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
                {
                    let pairs = (t_count * heads * self.n_rot / 2) as u32;
                    let pairs_i = pairs as i32;
                    let (pos_i, nr_i) = (start_pos as i32, self.n_rot as i32);
                    let (h_i, hd_i, sq_i) = (heads as i32, hd as i32, q_dim as i32);
                    crate::launch!(self.common, "q35_rope_partial_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut qbuf, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn, &sq_i, &pairs_i]);
                    let pairs_k = (t_count * kv_heads * self.n_rot / 2) as u32;
                    let pairs_k_i = pairs_k as i32;
                    let (kh_i, sk_i) = (kv_heads as i32, kv_dim as i32);
                    crate::launch!(self.common, "q35_rope_partial_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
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
                    crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                            [&kbuf, &mut kd, &mut ks, &t_i, &kvd_i]);
                    let mut vd = self.kv_v_codes.slice_mut(loff..loff + t_count * kv_dim);
                    let mut vs = self.kv_v_scales.slice_mut(soff..soff + t_count * (kv_dim / 32));
                    crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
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
                        crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                                [&qrow, &kk, &ks, &vv, &vs, &mut arow,
                                 &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                    }
                }
                {
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&mut abuf, &gatebuf, &n]);
                }
                self.gemm_batched_dp4a(f.attn_out, &abuf, &tmpbuf, embd, q_dim, t_count, &act_codes, &act_scales)?;
                self.common.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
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
                    let a_ty = self.common.ty_of(gt.a) as i32;
                    let dt_ty = self.common.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    let (bs_i, as_i) = (hv as i32, hv as i32);
                    crate::launch!(self.common, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&braw, &bs_i, &araw, &as_i, &hv_i,
                             &self.common.tensors_dev[gt.a], &a_ty, &self.common.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                if fused {
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.common.ty_of(gt.a) as i32;
                    let dt_ty = self.common.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    let (bs_i, as_i) = ((2 * hv) as i32, (2 * hv) as i32);
                    let alpha_src = babuf.slice(hv..);
                    crate::launch!(self.common, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&babuf, &bs_i, &alpha_src, &as_i, &hv_i,
                             &self.common.tensors_dev[gt.a], &a_ty, &self.common.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                // conv + l2norm + scan + gated norm: per-token T=1 launches
                // of the decode kernels on row slices (bitwise vs token loop;
                // the batched-T launches fuse the same math but conv/scan
                // state threading is only replicated exactly at T=1).
                let mixed_stride = (if fused { 2 * key_dim + 2 * value_dim } else { conv_dim }) as i32;
                let hist_lo = slot * (self.d_conv - 1) * conv_dim;
                let hist = self.conv_hist.slice(hist_lo..hist_lo + (self.d_conv - 1) * conv_dim);
                let w_ty = self.common.ty_of(gt.conv1d) as i32;
                let w_rb = self.common.row_bytes(gt.conv1d, self.d_conv) as i32;
                let (c1_i, k_i) = (1i32, self.d_conv as i32);
                let c_i = conv_dim as i32;
                let st_lo = slot * hv * self.dv * self.dk;
                let state = self.gdn_state.slice(st_lo..st_lo + hv * self.dv * self.dk);
                let norm_ty = self.common.ty_of(gt.norm) as i32;
                for t in 0..t_count {
                    {
                        let mixed = if fused {
                            qkvzbuf.slice(t * mixed_stride as usize..(t + 1) * mixed_stride as usize)
                        } else {
                            gdnubuf.slice(t * conv_dim..(t + 1) * conv_dim)
                        };
                        let mut postrow = postbuf.slice_mut(t * conv_dim..(t + 1) * conv_dim);
                        let grid = ((conv_dim as u32) + BLOCK - 1) / BLOCK;
                        crate::launch!(self.common, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&mixed, &mixed_stride, &hist, &self.common.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut postrow, &c1_i, &c_i, &k_i]);
                    }
                    {
                        let mut postrow = postbuf.slice_mut(t * conv_dim..(t + 1) * conv_dim);
                        let q_scale = (self.dk as f32).sqrt().recip();
                        let grid = ((hk as u32) + 3) / 4;
                        let (hk_i, dk_i) = (hk as i32, self.dk as i32);
                        let (off0, offk) = (0i32, key_dim as i32);
                        crate::launch!(self.common, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut postrow, &c1_i, &hk_i, &dk_i, &off0, &c_i, &q_scale, &eps]);
                        let one = 1.0f32;
                        crate::launch!(self.common, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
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
                            crate::launch!(self.common, sname, (grid, 1, 1), 128, 0,
                                    [&state, &postrow, &brow, &arow2, &mut orow,
                                     &c1_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                        } else {
                            crate::launch!(self.common, "q35_scan_kernel", (hv as u32, 1, 1), 128, 0,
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
                        crate::launch!(self.common, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut orow, &zrow, &z_stride, &z_off,
                                 &self.common.tensors_dev[gt.norm], &norm_ty, &c1_i, &hv_i, &dv_i, &vd_i, &eps]);
                    }
                }
                self.gemm_batched_dp4a(gt.out, &obuf, &tmpbuf, embd, value_dim, t_count, &act_codes, &act_scales)?;
                self.common.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
            }
            // ---- ffn ----
            {
                let ty = self.common.ty_of(l.post_norm) as i32;
                let ni = embd as i32;
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.common.tensors_dev[l.post_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
            }
            self.gemm_batched_dp4a(l.ffn_gate, &hbuf, &gbuf, ff, embd, t_count, &act_codes, &act_scales)?;
            self.gemm_batched_dp4a(l.ffn_up, &hbuf, &ubuf, ff, embd, t_count, &act_codes, &act_scales)?;
            {
                let ni = (t_count * ff) as i32;
                let grid = (((t_count * ff) as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&gbuf, &ubuf, &mut mbuf, &ni]);
            }
            self.gemm_batched_dp4a(l.ffn_down, &mbuf, &tmpbuf, embd, ff, t_count, &act_codes, &act_scales)?;
            self.common.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
        }
        // final norm (all rows into h)
        {
            let ty = self.common.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.common.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
        }
        self.state_pos += t_count;
        if self.mtp_active {
            let prof_t0 = if self.prof_on { Some(std::time::Instant::now()) } else { None };
            self.mtp_catchup_rows(ids, &hbuf, start_pos)?;
            if let Some(t0) = prof_t0 { self.prof_catchup_us += t0.elapsed().as_micros() as u64; }
        }
        let all = alloc(t_count * self.vocab)?;
        self.gemm_batched_dp4a(self.output, &hbuf, &all, self.vocab, embd, t_count, &act_codes, &act_scales)?;
        self.common.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
        let out = self.common.stream.clone_dtoh(&all).map_err(|e| e.to_string())?;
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
        let prof_t0 = if self.prof_on { Some(std::time::Instant::now()) } else { None };
        if (2..=4).contains(&ids.len()) && std::env::var_os("SQUEEZE_NO_DP4A_VERIFY").is_none() {
            if std::env::var_os("SQUEEZE_DEBUG_SPEC").is_some() {
                eprintln!("mtp verify: batched dp4a T={}", ids.len());
            }
            let r = self.forward_prompt_dp4a_batched(ids, start_pos);
            if let Some(t0) = prof_t0 { self.prof_verify_us += t0.elapsed().as_micros() as u64; }
            return r;
        }
        let mut out = Vec::with_capacity(ids.len() * self.vocab);
        for (i, &id) in ids.iter().enumerate() {
            let logits = self.forward_token(id, start_pos + i)?;
            out.extend_from_slice(&logits);
        }
        if let Some(t0) = prof_t0 { self.prof_verify_us += t0.elapsed().as_micros() as u64; }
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
        let alloc_stream = self.common.stream.clone();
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
        // (gt.out input) fuses via q35_gated_norm_bf16_kernel when
        // SQUEEZE_Q35_GATED_BF16=1; the final norm stays f32 (MTP
        // catch-up reads hbuf rows).
        let bf16act = bf16act_enabled();
        let alloc16 = |n: usize| alloc_stream.alloc_zeros::<u16>(n).map_err(|e| e.to_string());
        let mut hbf16 = if bf16act { alloc16(t_count * embd)? } else { alloc16(0)? };
        let mut abf16 = if bf16act { alloc16(t_count * q_dim)? } else { alloc16(0)? };
        let mut mbf16 = if bf16act { alloc16(t_count * ff)? } else { alloc16(0)? };
        // GDN gated-norm bf16 producer fusion (ssm_out input): opt-in via
        // SQUEEZE_Q35_GATED_BF16=1 while the >=5% adoption bar is judged.
        let gated_bf16 = bf16act && std::env::var_os("SQUEEZE_Q35_GATED_BF16").map_or(false, |v| v != "0");
        let mut obf16 = if gated_bf16 { alloc16(t_count * value_dim)? } else { alloc16(0)? };
        // embedding rows
        {
            let ty = self.common.ty_of(self.tok_embd) as i32;
            let rb = self.common.row_bytes(self.tok_embd, embd) as i32;
            let ids_i32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
            let ids_dev = self.common.stream.clone_htod(&ids_i32[..]).map_err(|e| e.to_string())?;
            let total = (t_count * embd) as u32;
            let grid = (total + BLOCK - 1) / BLOCK;
            let (t_i, cols_i) = (t_count as i32, embd as i32);
            crate::launch!(self.common, "copy_rows_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.common.tensors_dev[self.tok_embd], &ids_dev, &mut xbuf, &ty, &rb, &t_i, &cols_i]);
        }
        if std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
            let v = self.common.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
            eprintln!("DBG emb x[0..4]={v:?}");
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            {
                let ty = self.common.ty_of(l.attn_norm) as i32;
                let ni = embd as i32;
                if bf16act {
                    crate::launch!(self.common, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.attn_norm], &ty, &mut hbf16, &ni, &eps, &ni]);
                } else {
                    crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
                }
            }
            if let Some(f) = l.full {
                if bf16act {
                    self.common.gemm_batched_bf16(f.attn_q, &hbf16, &qgbuf, 2 * q_dim, embd, t_count)?;
                    self.common.gemm_batched_bf16(f.attn_k, &hbf16, &kbuf, kv_dim, embd, t_count)?;
                    self.common.gemm_batched_bf16(f.attn_v, &hbf16, &vbuf, kv_dim, embd, t_count)?;
                } else {
                    self.common.gemm_batched(f.attn_q, &hbuf, &qgbuf, 2 * q_dim, embd, t_count)?;
                    self.common.gemm_batched(f.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count)?;
                    self.common.gemm_batched(f.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count)?;
                }
                {
                    let (hd_i, qd_i) = (hd as i32, q_dim as i32);
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_qgate_split_kernel", (grid, 1, 1), BLOCK, 0,
                            [&qgbuf, &mut qbuf, &mut gatebuf, &n, &hd_i, &qd_i]);
                }
                self.common.qknorm(f.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
                self.common.qknorm(f.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
                {
                    let pairs = (t_count * heads * self.n_rot / 2) as u32;
                    let pairs_i = pairs as i32;
                    let (pos_i, nr_i) = (start_pos as i32, self.n_rot as i32);
                    let (h_i, hd_i, sq_i) = (heads as i32, hd as i32, q_dim as i32);
                    crate::launch!(self.common, "q35_rope_partial_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut qbuf, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_dev, &self.rope_attn, &sq_i, &pairs_i]);
                    let pairs_k = (t_count * kv_heads * self.n_rot / 2) as u32;
                    let pairs_k_i = pairs_k as i32;
                    let (kh_i, sk_i) = (kv_heads as i32, kv_dim as i32);
                    crate::launch!(self.common, "q35_rope_partial_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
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
                    crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                            [&kbuf, &mut kd, &mut ks, &t_i, &kvd_i]);
                    let mut vd = self.kv_v_codes.slice_mut(loff..loff + t_count * kv_dim);
                    let mut vs = self.kv_v_scales.slice_mut(soff..soff + t_count * (kv_dim / 32));
                    crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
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
                        crate::launch!(self.common, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &qd_i]);
                    } else {
                        crate::launch!(self.common, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qd_i, &swin, &softcap0]);
                    }
                }
                if bf16act {
                    // sigmoid in f32, bf16 store: identical to classic
                    // sigmoid_mul followed by the convert-inside GEMM.
                    let n = (t_count * q_dim) as i32;
                    let grid = ((((t_count * q_dim + 1) / 2) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_sigmoid_mul_bf16_kernel", (grid, 1, 1), BLOCK, 0,
                            [&abuf, &gatebuf, &mut abf16, &n]);
                    self.common.gemm_batched_bf16(f.attn_out, &abf16, &tmpbuf, embd, q_dim, t_count)?;
                } else {
                    let n = (t_count * q_dim) as i32;
                    let grid = (((t_count * q_dim) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_sigmoid_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&mut abuf, &gatebuf, &n]);
                    self.common.gemm_batched(f.attn_out, &abuf, &tmpbuf, embd, q_dim, t_count)?;
                }
                self.common.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
                if li < 6 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    let v = self.common.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
                    eprintln!("DBG L{li} post-attn x[0..4]={v:?}");
                }
            } else if let Some(gt) = l.gdn {
                let slot = self.gdn_slot_of_layer[li].unwrap();
                let fused = gt.qkvz.is_some();
                if bf16act {
                    if let Some(ti) = gt.qkvz {
                        self.common.gemm_batched_bf16(ti, &hbf16, &qkvzbuf, 2 * key_dim + 2 * value_dim, embd, t_count)?;
                    } else {
                        self.common.gemm_batched_bf16(gt.qkv.unwrap(), &hbf16, &gdnubuf, conv_dim, embd, t_count)?;
                        self.common.gemm_batched_bf16(gt.gate_z.unwrap(), &hbf16, &zbuf, value_dim, embd, t_count)?;
                    }
                    if let Some(ti) = gt.beta_alpha {
                        self.common.gemm_batched_bf16(ti, &hbf16, &babuf, 2 * hv, embd, t_count)?;
                    }
                } else if let Some(ti) = gt.qkvz {
                    self.common.gemm_batched(ti, &hbuf, &qkvzbuf, 2 * key_dim + 2 * value_dim, embd, t_count)?;
                } else {
                    self.common.gemm_batched(gt.qkv.unwrap(), &hbuf, &gdnubuf, conv_dim, embd, t_count)?;
                    self.common.gemm_batched(gt.gate_z.unwrap(), &hbuf, &zbuf, value_dim, embd, t_count)?;
                }
                if !bf16act {
                    if let Some(ti) = gt.beta_alpha {
                        self.common.gemm_batched(ti, &hbuf, &babuf, 2 * hv, embd, t_count)?;
                    }
                }
                if gt.beta_alpha.is_none() {
                    // Split raw beta/alpha into temp allocs (kernel outputs
                    // land in betabuf/alphabuf; no strided gemm needed).
                    let mut braw = alloc(t_count * hv)?;
                    let mut araw = alloc(t_count * hv)?;
                    if bf16act {
                        self.common.gemm_batched_bf16(gt.beta.unwrap(), &hbf16, &braw, hv, embd, t_count)?;
                        self.common.gemm_batched_bf16(gt.alpha.unwrap(), &hbf16, &araw, hv, embd, t_count)?;
                    } else {
                        self.common.gemm_batched(gt.beta.unwrap(), &hbuf, &braw, hv, embd, t_count)?;
                        self.common.gemm_batched(gt.alpha.unwrap(), &hbuf, &araw, hv, embd, t_count)?;
                    }
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.common.ty_of(gt.a) as i32;
                    let dt_ty = self.common.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&braw, &hv_i, &araw, &hv_i, &hv_i,
                             &self.common.tensors_dev[gt.a], &a_ty, &self.common.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                if fused {
                    let (hv_i, n_i) = (hv as i32, (t_count * hv) as i32);
                    let a_ty = self.common.ty_of(gt.a) as i32;
                    let dt_ty = self.common.ty_of(gt.dt_bias) as i32;
                    let grid = (((t_count * hv) as u32) + BLOCK - 1) / BLOCK;
                    let (bs_i, as_i) = ((2 * hv) as i32, (2 * hv) as i32);
                    let alpha_src = babuf.slice(hv..);
                    crate::launch!(self.common, "q35_beta_alpha_kernel", (grid, 1, 1), BLOCK, 0,
                            [&babuf, &bs_i, &alpha_src, &as_i, &hv_i,
                             &self.common.tensors_dev[gt.a], &a_ty, &self.common.tensors_dev[gt.dt_bias], &dt_ty,
                             &mut betabuf, &mut alphabuf, &n_i]);
                }
                // conv1d over all tokens (hist slice per slot)
                {
                    let mixed_stride = (if fused { 2 * key_dim + 2 * value_dim } else { conv_dim }) as i32;
                    let hist_lo = slot * (self.d_conv - 1) * conv_dim;
                    let hist = self.conv_hist.slice(hist_lo..hist_lo + (self.d_conv - 1) * conv_dim);
                    let w_ty = self.common.ty_of(gt.conv1d) as i32;
                    let w_rb = self.common.row_bytes(gt.conv1d, self.d_conv) as i32;
                    let (t_i, c_i, k_i) = (t_count as i32, conv_dim as i32, self.d_conv as i32);
                    let grid = ((conv_dim as u32) + BLOCK - 1) / BLOCK;
                    if fused {
                        crate::launch!(self.common, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&qkvzbuf, &mixed_stride, &hist, &self.common.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut postbuf, &t_i, &c_i, &k_i]);
                    } else {
                        crate::launch!(self.common, "q35_conv_kernel", (grid, 1, 1), BLOCK, 0,
                                [&gdnubuf, &mixed_stride, &hist, &self.common.tensors_dev[gt.conv1d], &w_ty, &w_rb,
                                 &mut postbuf, &t_i, &c_i, &k_i]);
                    }
                    if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        let v = self.common.stream.clone_dtoh(&postbuf.slice(0..4)).map_err(|e| e.to_string())?;
                        let vk = self.common.stream.clone_dtoh(&postbuf.slice(key_dim..key_dim + 2)).map_err(|e| e.to_string())?;
                        let vv = self.common.stream.clone_dtoh(&postbuf.slice(2 * key_dim..2 * key_dim + 2)).map_err(|e| e.to_string())?;
                        eprintln!("DBG L0 conv post[0..4]={v:?} post[key..key+2]={vk:?} post[2key..2key+2]={vv:?}");
                    }
                }
                // l2norm q/k rows
                {
                    let q_scale = (self.dk as f32).sqrt().recip();
                    let grid = (((t_count * hk) as u32) + 3) / 4;
                    let (t_i, hk_i, dk_i, c_i) = (t_count as i32, hk as i32, self.dk as i32, conv_dim as i32);
                    let (off0, offk) = (0i32, key_dim as i32);
                    crate::launch!(self.common, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
                            [&mut postbuf, &t_i, &hk_i, &dk_i, &off0, &c_i, &q_scale, &eps]);
                    let one = 1.0f32;
                    crate::launch!(self.common, "q35_l2norm_kernel", (grid, 1, 1), 128, 0,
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
                        crate::launch!(self.common, sname, (grid, 1, 1), 128, 0,
                                [&state, &postbuf, &betabuf, &alphabuf, &mut obuf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    } else {
                        crate::launch!(self.common, "q35_scan_kernel", (hv as u32, 1, 1), 128, 0,
                                [&state, &postbuf, &betabuf, &alphabuf, &mut obuf,
                                 &t_i, &c_i, &hk_i, &hv_i, &dk_i, &dv_i, &kd_i, &vd_i]);
                    }
                }
                // gated norm
                {
                    let (z_stride, z_off) = if fused { ((2 * key_dim + 2 * value_dim) as i32, conv_dim as i32) }
                                            else { (value_dim as i32, 0i32) };
                    let norm_ty = self.common.ty_of(gt.norm) as i32;
                    let grid = (((t_count * hv) as u32) + 3) / 4;
                    let (t_i, hv_i, dv_i, vd_i) = (t_count as i32, hv as i32, self.dv as i32, value_dim as i32);
                    if gated_bf16 {
                        let zsrc = if fused { &qkvzbuf } else { &zbuf };
                        crate::launch!(self.common, "q35_gated_norm_bf16_kernel", (grid, 1, 1), 128, 0,
                                [&mut obf16, &obuf, zsrc, &z_stride, &z_off,
                                 &self.common.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    } else if fused {
                        crate::launch!(self.common, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut obuf, &qkvzbuf, &z_stride, &z_off,
                                 &self.common.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    } else {
                        crate::launch!(self.common, "q35_gated_norm_kernel", (grid, 1, 1), 128, 0,
                                [&mut obuf, &zbuf, &z_stride, &z_off,
                                 &self.common.tensors_dev[gt.norm], &norm_ty, &t_i, &hv_i, &dv_i, &vd_i, &eps]);
                    }
                    if li == 0 && !gated_bf16 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        let v = self.common.stream.clone_dtoh(&obuf.slice(0..4)).map_err(|e| e.to_string())?;
                        eprintln!("DBG L0 gated o[0..4]={v:?}");
                        let ba = self.common.stream.clone_dtoh(&betabuf.slice(0..4)).map_err(|e| e.to_string())?;
                        let aa = self.common.stream.clone_dtoh(&alphabuf.slice(0..4)).map_err(|e| e.to_string())?;
                        eprintln!("DBG L0 beta[0..4]={ba:?} alpha[0..4]={aa:?}");
                        for vh in 0..4 {
                            let ov = self.common.stream.clone_dtoh(&obuf.slice(vh * self.dv..vh * self.dv + 1)).map_err(|e| e.to_string())?;
                            eprintln!("DBG L0 vh{vh} o0={}", ov[0]);
                        }
                    }
                }
                if gated_bf16 {
                    self.common.gemm_batched_bf16(gt.out, &obf16, &tmpbuf, embd, value_dim, t_count)?;
                } else {
                    self.common.gemm_batched(gt.out, &obuf, &tmpbuf, embd, value_dim, t_count)?;
                }
                if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    let v = self.common.stream.clone_dtoh(&tmpbuf.slice(0..4)).map_err(|e| e.to_string())?;
                    let vo = self.common.stream.clone_dtoh(&obuf.slice(0..value_dim)).map_err(|e| e.to_string())?;
                    let (mut s1, mut s2) = (0f32, 0f32);
                    for x in &vo { s1 += *x; s2 += x * x; }
                    eprintln!("DBG L0 out tmp[0..4]={v:?} obufsum={s1} obufss={s2}");
                }
                self.common.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
                if li < 6 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    let v = self.common.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
                    eprintln!("DBG L{li} post-gdn x[0..4]={v:?}");
                }
            }
            // ---- ffn ----
            {
                let ty = self.common.ty_of(l.post_norm) as i32;
                let ni = embd as i32;
                if bf16act {
                    crate::launch!(self.common, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.post_norm], &ty, &mut hbf16, &ni, &eps, &ni]);
                } else {
                    crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.post_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
                }
            }
            if bf16act {
                self.common.gemm_batched_bf16(l.ffn_gate, &hbf16, &gbuf, ff, embd, t_count)?;
                self.common.gemm_batched_bf16(l.ffn_up, &hbf16, &ubuf, ff, embd, t_count)?;
            } else {
                self.common.gemm_batched(l.ffn_gate, &hbuf, &gbuf, ff, embd, t_count)?;
                self.common.gemm_batched(l.ffn_up, &hbuf, &ubuf, ff, embd, t_count)?;
            }
            {
                let ni = (t_count * ff) as i32;
                if bf16act {
                    let grid = ((((t_count * ff + 1) / 2) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "silu_mul_bf16_kernel", (grid, 1, 1), BLOCK, 0,
                            [&gbuf, &ubuf, &mut mbf16, &ni]);
                } else {
                    let grid = (((t_count * ff) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&gbuf, &ubuf, &mut mbuf, &ni]);
                }
            }
            if bf16act {
                self.common.gemm_batched_bf16(l.ffn_down, &mbf16, &tmpbuf, embd, ff, t_count)?;
            } else {
                self.common.gemm_batched(l.ffn_down, &mbuf, &tmpbuf, embd, ff, t_count)?;
            }
            self.common.add_inplace(&xbuf, &tmpbuf, t_count * embd)?;
            if li < 6 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let v = self.common.stream.clone_dtoh(&xbuf.slice(0..4)).map_err(|e| e.to_string())?;
                eprintln!("DBG L{li} t0 x[0..4]={v:?}");
            }
        }
        // final norm (all rows into h)
        {
            let ty = self.common.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.common.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &ni]);
        }
        self.state_pos += t_count;
        // MTP catch-up over the final-norm rows (hbuf untouched by the step
        // scratch; logit buffers computed before/after are unaffected).
        if self.mtp_active {
            self.mtp_catchup_rows(ids, &hbuf, start_pos)?;
        }
        if all_logits {
            let all = self.common.stream.alloc_zeros::<f32>(t_count * self.vocab)
                .map_err(|e| e.to_string())?;
            self.common.gemm_batched(self.output, &hbuf, &all, self.vocab, embd, t_count)?;
            self.common.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
            let out = self.common.stream.clone_dtoh(&all).map_err(|e| e.to_string())?;
            self.mtp_refresh_pending_host()?;
            return Ok(out);
        }
        {
            let last = (t_count - 1) * embd;
            let src = hbuf.slice(last..last + embd);
            let ni = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.h, &ni]);
        }
        self.common.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.common.bias(self.output_bias, &self.logits, self.vocab)?;
        let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        self.mtp_refresh_pending_host()?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scan2 (q35_scan2_impl warp-sharded scan) host-simulation vs the
    /// sequential CPU gdn_step_head: replicates the kernel's exact
    /// summation order (8-lane shards over dk, shuffle-down tree reduce
    /// o=4,2,1) and bounds the reassociation class (EXPERIMENTS.md
    /// reassociation exceptions). Kernel execution itself is covered by
    /// the ignored gpu_matches_cpu_logits below.
    #[test]
    fn scan2_hostsim_matches_sequential() {
        fn pat(seed: u32, i: usize) -> f32 {
            let mut s = seed.wrapping_add(i as u32 * 2654435761);
            s ^= s >> 13; s = s.wrapping_mul(2246822519); s ^= s >> 15;
            (((s >> 8) as f32) / 16777216.0 - 0.5) * 0.6
        }
        fn tree8(mut v: [f32; 8]) -> f32 {
            for o in [4usize, 2, 1] {
                let old = v;
                for l in 0..8 {
                    if l + o < 8 { v[l] = old[l] + old[l + o]; }
                }
            }
            v[0]
        }
        let (dk, dv, tsteps) = (128usize, 4usize, 16usize);
        // reference state via CPU sequential step
        let mut state_ref: Vec<f32> = (0..dv * dk).map(|i| pat(7, i)).collect();
        // scan2-sim state: same layout [dv][dk], stepped with shard order
        let mut state_sim = state_ref.clone();
        for t in 0..tsteps {
            let q: Vec<f32> = (0..dk).map(|i| pat(100 + t as u32, i)).collect();
            let k: Vec<f32> = (0..dk).map(|i| pat(200 + t as u32, i)).collect();
            let v: Vec<f32> = (0..dv).map(|i| pat(300 + t as u32, i)).collect();
            let (alpha, beta) = (0.85f32, 0.6f32);
            let mut out_ref = vec![0.0f32; dv];
            crate::arch::qwen35::gdn_step_head(&mut state_ref, &q, &k, &v, alpha, beta, dk, dv, &mut out_ref);
            let mut out_sim = vec![0.0f32; dv];
            for col in 0..dv {
                let row = &mut state_sim[col * dk..(col + 1) * dk];
                // shard: lane l owns indices l, l+8, ... (r*8+l); per-lane
                // register shards persist across mem->write (kernel s_shard).
                let mut shards = [[0.0f32; 16]; 8]; // dk/8 = 16 (dk=128)
                let mut mem_lanes = [0.0f32; 8];
                for l in 0..8 {
                    let mut acc = 0.0f32;
                    for r in 0..16 {
                        let idx = r * 8 + l;
                        row[idx] *= alpha;
                        shards[l][r] = row[idx];
                        acc += shards[l][r] * k[idx];
                    }
                    mem_lanes[l] = acc;
                }
                let mem = tree8(mem_lanes);
                let delta = beta * (v[col] - mem);
                let mut o_lanes = [0.0f32; 8];
                for l in 0..8 {
                    let mut acc = 0.0f32;
                    for r in 0..16 {
                        let idx = r * 8 + l;
                        shards[l][r] += k[idx] * delta;
                        row[idx] = shards[l][r];
                        acc += shards[l][r] * q[idx];
                    }
                    o_lanes[l] = acc;
                }
                out_sim[col] = tree8(o_lanes);
            }
            let maxdiff = out_ref.iter().zip(&out_sim).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(maxdiff < 2e-5, "t={t} out maxdiff={maxdiff}");
        }
        let maxdiff = state_ref.iter().zip(&state_sim).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(maxdiff < 2e-5, "final state maxdiff={maxdiff}");
    }

    /// Bitwise value test: q35_gated_norm_bf16_kernel output must equal
    /// q35_gated_norm_kernel (f32) followed by f32_to_bf16_kernel,
    /// element for element (the bf16act producer-fusion contract).
    #[test]
    #[ignore = "needs GPU + qwen3.5-0.8B model: run with --ignored"]
    fn gated_norm_bf16_bitwise_vs_convert() {
        let path = "/home/sk/inference-research/models/qwen3.5-0.8b-q4_0.gguf";
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let gpu = CudaQwen35::new(&m, cfg, 64).unwrap();
        let (hv, dv) = (gpu.hv, gpu.dv);
        let value_dim = hv * dv;
        let t_count = 3i32;
        let norm_ti = gpu.layers[0].gdn.expect("layer0 is GDN").norm;
        let norm_ty = gpu.common.ty_of(norm_ti) as i32;
        let eps = gpu.cfg.norm_rms_eps as f32;
        let st = gpu.common.stream.clone();
        let pat = |seed: u32, i: usize| {
            let mut s = seed.wrapping_add(i as u32 * 2654435761);
            s ^= s >> 13; s = s.wrapping_mul(2246822519); s ^= s >> 15;
            (((s >> 8) as f32) / 16777216.0 - 0.5) * 1.7
        };
        let n = (t_count as usize) * value_dim;
        let o_host: Vec<f32> = (0..n).map(|i| pat(11, i)).collect();
        let z_host: Vec<f32> = (0..n).map(|i| pat(77, i)).collect();
        let o_dev = st.clone_htod(&o_host).unwrap();
        let z_dev = st.clone_htod(&z_host).unwrap();
        let mut o_f32 = st.clone_htod(&o_host).unwrap();
        let mut ref16 = st.alloc_zeros::<u16>(n).unwrap();
        let mut got16 = st.alloc_zeros::<u16>(n).unwrap();
        let (z_stride, z_off) = (value_dim as i32, 0i32);
        let (hv_i, dv_i, vd_i) = (hv as i32, dv as i32, value_dim as i32);
        let grid = (((t_count as u32) * (hv as u32)) + 3) / 4;
        let norm_dev = &gpu.common.tensors_dev[norm_ti];
        {
            let f = gpu.common.fns.get("q35_gated_norm_kernel").unwrap();
            let mut b = st.launch_builder(f);
            b.arg(&mut o_f32); b.arg(&z_dev); b.arg(&z_stride); b.arg(&z_off);
            b.arg(norm_dev); b.arg(&norm_ty); b.arg(&t_count); b.arg(&hv_i); b.arg(&dv_i); b.arg(&vd_i); b.arg(&eps);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        }
        {
            let f = gpu.common.fns.get("f32_to_bf16_kernel").unwrap();
            let n_i = n as i32;
            let cgrid = ((((n / 4) as u32) + BLOCK - 1) / BLOCK).clamp(1, 2048);
            let mut b = st.launch_builder(f);
            b.arg(&o_f32); b.arg(&mut ref16); b.arg(&n_i);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (cgrid, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        }
        {
            let f = gpu.common.fns.get("q35_gated_norm_bf16_kernel").unwrap();
            let mut b = st.launch_builder(f);
            b.arg(&mut got16); b.arg(&o_dev); b.arg(&z_dev); b.arg(&z_stride); b.arg(&z_off);
            b.arg(norm_dev); b.arg(&norm_ty); b.arg(&t_count); b.arg(&hv_i); b.arg(&dv_i); b.arg(&vd_i); b.arg(&eps);
            unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        }
        let want: Vec<u16> = st.clone_dtoh(&ref16).unwrap();
        let got: Vec<u16> = st.clone_dtoh(&got16).unwrap();
        assert_eq!(got, want, "gated-norm bf16 output != norm+convert path");
    }
    #[test]
    #[ignore = "needs GPU + model file: run with --ignored"]
    fn gpu_matches_cpu_logits() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-qwen35-fused.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny qwen35 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_qwen35_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        eprintln!("fixture: {path} ({} tensors)", m.tensors().len());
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
            let md = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(md < 0.25, "pos {pos} token-loop maxdiff {md} (tiny-fixture measured class)");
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
        let maxdiff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("prompt cpu_top={ac} gpu_top={ag} maxdiff={maxdiff}");
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
        assert!(maxdiff < 0.25, "prompt maxdiff {maxdiff} (tiny-fixture band; scan2 reassociation class)");
    }
}
