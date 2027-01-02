//! CUDA (SM86) qwen3moe forward: equations mirror `arch::qwen3moe` CPU
//! exactly (dense attention + per-layer MoE FFN). Weights uploaded once;
//! stacked expert tensors stay device-resident and selected experts are
//! addressed by byte-slice views into them (existing dp4a/quantized GEMV
//! kernels reused unchanged).
//!
//! Decode routing: two implementations behind one interface —
//! `moe_block` (host `moe_route` on dtoh'd router logits; prompt path
//! and graph-disabled eager decode) and `moe_block_dev` (device-side
//! `moe_router_kernel`: gating + renorm/top-k stay on-device, expert
//! GEMVs take their slice base from the device selection index — the
//! llama.cpp #12859 mul_mat_id host-sync pattern removed). The device
//! path enables CUDA-graph capture of the decode step (sibling
//! CudaQwen2 pattern: dev_state token/pos, lazy capture after two warm
//! tokens, SQUEEZE_NO_GRAPHS escape). Graphs are DEFAULT ON for
//! Softmax/Sigmoid gatings since the expf lane: `moe_expf_host`
//! (cuda_kernels.cu) is a faithful port of host glibc expf, verified
//! bit-exact over 21.5M inputs, making the device router bitwise vs
//! host `moe_route` (SQUEEZE_MOE_PARITY=1 checker in `moe_block_dev`).
//! SqrtSoftplus uses the bit-exact device logf port (default-on graphs)
//! SQUEEZE_MOE_GRAPHS=1; SQUEEZE_MOE_GRAPHS=0 disables graphs.
//! Prompt path: batched attention (MMA GEMM) + grouped-by-expert FFN
//! with host routing (one dtoh per layer amortised over T tokens;
//! graphs target the decode loop only).
//!
//! VRAM guard: total upload bytes are checked against free device memory
//! at load; an oversized checkpoint (e.g. official Qwen3-30B-A3B Q4
//! ≈17 GB on this 4 GiB card) fails with a loud error — never a silent
//! CPU fallback.

use crate::arch::cuda_common::{CudaCommon, GraphHandle, Res, BLOCK};
use crate::arch::qwen3moe::moe_route;
use crate::config::ArchConfig;
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaSlice, PushKernelArg};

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
    /// Host model bytes for expert streaming (mmap slices staged H2D).
    model: &'static crate::gguf::Model,
    cfg: ArchConfig,
    layers: Vec<MoeLayer>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    common: CudaCommon,
    dense_dims: Vec<[u64; 4]>,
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
    // Device-router scratch (moe_block_dev): gating probs, selected
    // expert indices + renorm weights — all device-resident so the
    // decode step contains no host sync and is graph-capturable.
    router_probs: CudaSlice<f32>,
    route_idx: CudaSlice<i32>,
    route_w: CudaSlice<f32>,
    sh_gate: CudaSlice<f32>,
    // CUDA-graph decode state (sibling CudaQwen2 pattern):
    // dev_state[0]=token_id, dev_state[1]=pos, updated per replay.
    dev_state: CudaSlice<i32>,
    graph: GraphHandle,
    graph_stage: u8, // 0=warm classic eager next, 1=warm graph-kernel eager next, 2=capture attempted
    graphs_enabled: bool,
    capturing: bool,
    dev_router_eager: bool, // SQUEEZE_MOE_DEVROUTER=1: eager decode uses device router
    moe_parity: bool,       // SQUEEZE_MOE_PARITY=1: compare device vs host route per layer
    // Expert streaming (productionized from the serving-speed
    // prototype): expert stacks stay host-side (mmap); per-expert
    // slice-sets stage into per-layer LRU cache slots in VRAM on
    // demand (decode GEMV + grouped prefill share the cache).
    // Auto-engages when stacks exceed the budget (see new()); graphs
    // bypass while streaming (H2D copies cannot be captured).
    exp_stream: bool,
    exp_stage: CudaSlice<u8>,
    exp_stage_bytes: usize,
    // Expert cache (production streaming): per-layer LRU slots in VRAM.
    // `exp_cache` holds one device buffer per layer sized
    // (cache_experts_per_layer x slice-set bytes); slot 0 is the bound
    // scratch (uncached staging target), slots 1.. are LRU-resident.
    exp_cache: Vec<CudaSlice<u8>>,
    exp_cache_experts: Vec<Vec<Option<usize>>>, // [layer][slot] -> expert id
    exp_cache_age: Vec<Vec<u64>>,              // [layer][slot] -> last-use tick
    exp_cache_tick: u64,
    exp_cache_cap_bytes: usize,
    exp_stream_hits: u64,
    exp_stream_misses: u64,
    logits: CudaSlice<f32>,
    kv_k_codes: CudaSlice<i8>, kv_k_scales: CudaSlice<f32>,
    // Split-KV decode scratch (long-context eager path, mirrors
    // CudaQwen2): [heads][16 splits][hd] partials + m/l.
    part_acc: CudaSlice<f32>, part_m: CudaSlice<f32>, part_l: CudaSlice<f32>,
    kv_v_codes: CudaSlice<i8>, kv_v_scales: CudaSlice<f32>,
}

/// Graph rollout gate: SQUEEZE_MOE_GRAPHS=0 forces off, unset/=1 on.
/// DECISION history: graphs first landed opt-in (2026-12-27) because
/// the device router used a correctly-rounded double exp that missed
/// host libm expf by 1 ulp on 1/3072 weights. The expf lane then
/// ported glibc 2.44's __expf_finite faithfully (`moe_expf_host`;
/// verified bit-exact over 21.5M inputs), making Softmax/Sigmoid
/// router paths bitwise vs host `moe_route` — DEFAULT ON. The logf
/// lane (2027-01) ported glibc __logf_finite the same way
/// (`moe_logf_host`; constants from libm .rodata __logf_data,
/// polynomial arrangement decoded from the compiled FMA sequence,
/// bit-exact in simulation over uniform bits + subnormals +
/// specials), so SqrtSoftplus is DEFAULT ON too (no shipped
/// checkpoint uses gating 4 — 284B+ DeepSeek class only — but the
/// path is now proven, not opt-in).
const MOE_GRAPHS_DEFAULT_ON: bool = true;
#[allow(unused_variables)]
fn moe_graphs_wanted(softplus_gating: bool) -> bool {
    let _ = softplus_gating;
    match std::env::var("SQUEEZE_MOE_GRAPHS") {
        Ok(v) if v == "0" => false,
        _ => MOE_GRAPHS_DEFAULT_ON,
    }
}

impl CudaQwen3Moe {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "qwen3moe" {
            return Err(format!("cuda qwen3moe module: unsupported arch {}", cfg.arch));
        }
        // SAFETY (streaming prototype): callers leak/own the Model for the
        // process lifetime (server + CLI both keep it mapped); the ref is
        // only dereferenced while exp_stream is on.
        let model: &'static Model = unsafe { &*(m as *const Model) };
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = crate::arch::cuda_common::new_stream(&ctx)?;
        // Expert-streaming policy (production): stream when the expert
        // stacks exceed the VRAM budget — forced by env, or automatically
        // when a resident upload would not fit. NEVER silent: engagement
        // is logged, and SQUEEZE_MOE_STREAM=0 disables it entirely
        // (back to the loud OOM error below). Budget envs:
        //   SQUEEZE_MOE_STREAM=0|1     force off / force on
        //   SQUEEZE_MOE_STREAM_BUDGET_MB=N  expert-stack budget (MiB);
        //                                   unset = fit-based auto-engage
        //   SQUEEZE_MOE_STREAM_CACHE_MB=N   per-layer expert cache total
        //                                   across layers (default 256)
        let stream_env = std::env::var("SQUEEZE_MOE_STREAM")
            .map(|v| !(v == "0" || v.is_empty())).ok();
        let budget_mb: Option<u64> = std::env::var("SQUEEZE_MOE_STREAM_BUDGET_MB").ok()
            .and_then(|v| v.parse().ok());
        let is_expert_stack = |name: &str| -> bool {
            name.contains("ffn_gate_exps") || name.contains("ffn_up_exps") || name.contains("ffn_down_exps")
        };
        let expert_bytes: u64 = m.tensors().iter()
            .filter(|t| is_expert_stack(&t.name)).map(|t| t.size_bytes).sum();
        let non_expert_bytes: u64 = m.tensors().iter()
            .filter(|t| !is_expert_stack(&t.name)).map(|t| t.size_bytes).sum();
        let (mut free_bytes, mut total_mem) = (0usize, 0usize);
        let rc = unsafe { cudarc::driver::sys::cuMemGetInfo_v2(&mut free_bytes, &mut total_mem) };
        // Reserve headroom for KV + activations + workspace.
        let reserve: u64 = 256 * 1024 * 1024;
        let mut exp_stream = false;
        if stream_env == Some(true) {
            exp_stream = true;
        } else if stream_env != Some(false) {
            let over_budget = match budget_mb {
                Some(mb) => expert_bytes > mb * 1024 * 1024,
                None => rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS
                    && non_expert_bytes + reserve + expert_bytes > free_bytes as u64,
            };
            if over_budget {
                exp_stream = true;
                eprintln!("squeeze: qwen3moe expert streaming engaged (expert stacks {expert_bytes}B, \
                           budget {}): experts stage from host mmap with VRAM LRU cache; \
                           SQUEEZE_MOE_STREAM=0 disables",
                    match budget_mb { Some(mb) => format!("{mb}MiB"), None => "card-fit".into() });
            }
        }
        if !exp_stream && rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            let total_bytes = non_expert_bytes + expert_bytes;
            if total_bytes + reserve > free_bytes as u64 {
                return Err(format!(
                    "qwen3moe: weights need {total_bytes} bytes but only {free_bytes} free on GPU \
                     ({} total) — stacked experts do not fit this card; run on CPU, or allow \
                     expert streaming (default auto-engages on overflow; SQUEEZE_MOE_STREAM=1 forces)",
                    total_mem));
            }
        }
        let module = crate::arch::cuda_common::load_kernel_module(&ctx)?;
        let fns = crate::arch::cuda_common::load_fns(&module, &[
            "gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
            "add_inplace_kernel", "silu_mul_kernel", "copy_f32_kernel", "rope_kernel",
            "attn_kernel_q8", "attn_batched_kernel_q8", "attn_fa2_kernel_q8_128", "attn_fa2_kernel_q8_256",
            "attn_kernel_q8s128", "attn_split_kernel_q8_128", "attn_split_kernel_q8_256", "attn_split_combine_kernel", "quantize_q8_batched_kernel", "quantize_q8_kernel",
            "gemv_int8_kernel", "gemv_q6k_int8_kernel", "gemv_q4k_int8_kernel",
            "rmsnorm_batched_kernel", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64",
            "gemm_mma_64x128", "gemm_mma_128x128", "add_bias_batched_kernel", "qknorm_kernel",
            "rope_batched_kernel", "copy_rows_dequant_kernel", "f32_axpy_kernel",
            "gemm_grouped_int8_t8", "gemm_grouped_q6k_t8", "gemm_grouped_q4k_t8", "gemm_grouped_scalar_t8",
            "moe_scatter_copy_kernel", "moe_combine_kernel",
            "copy_dequant_token_graph_kernel", "rope_kernel_graph",
            "quantize_q8_kv_graph_kernel", "attn_kernel_q8_graph", "attn_kernel_q8s128_graph",
            "moe_router_kernel", "moe_sigmoid_kernel", "moe_logf_test_kernel", "f32_axpy_dev_kernel",
            "gemv_kernel_graph", "gemv_int8_kernel_graph", "gemv_q6k_int8_kernel_graph",
            "gemv_q4k_int8_kernel_graph"])?;
        // Upload all weights once (stacked experts included) — except
        // expert stacks stay host-side when streaming engages.
        let nl_all = cfg.block_count as usize;
        let expert_names: Vec<String> = if exp_stream {
            m.tensors().iter().filter(|t| is_expert_stack(&t.name))
                .map(|t| t.name.clone()).collect()
        } else { Vec::new() };
        let exclude_refs: Vec<&str> = expert_names.iter().map(|s| s.as_str()).collect();
        let tensors_dev = crate::arch::cuda_common::upload_tensors_excluding(
            &stream, m, &(0..nl_all), nl_all, &exclude_refs)?;
        let mut common = CudaCommon::new(stream.clone(), module, fns, tensors_dev,
            m.tensors().iter().map(|t| t.ty).collect(),
            cfg.norm_rms_eps as f32, ("gemm_mma_bf16x_64x128", 64, 128))?;
        // MoE never adopted bf16act (measured 1.002x; expert dispatch is
        // grouped-dp4a bitwise — STATUS debt ledger): keep the classic MMA
        // dispatch exactly as the pre-common copy behaved.
        common.bf16act = false;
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
        // Expert cache allocation (streaming only): per-layer LRU slots.
        // Total budget split evenly across MoE layers; slot 0 = bound
        // scratch (uncached staging), slots 1.. hold cached experts.
        let (exp_cache, exp_cache_experts, exp_cache_age, exp_cache_cap_bytes): (
            Vec<CudaSlice<u8>>, Vec<Vec<Option<usize>>>, Vec<Vec<u64>>, usize) = if exp_stream && ff_exp > 0 {
            let cache_mb: u64 = std::env::var("SQUEEZE_MOE_STREAM_CACHE_MB").ok()
                .and_then(|v| v.parse().ok()).unwrap_or(256);
            let n_moe_layers = layers.iter().filter(|l| l.moe.is_some()).count().max(1);
            // Slice-set bytes per expert = (stack bytes / n_expert) summed
            // over gate+up+down (uniform stacks, exact divisibility).
            let moe0 = layers.iter().find_map(|l| l.moe).unwrap();
            let set_bytes: usize = [moe0.gate_exps, moe0.up_exps, moe0.down_exps].iter()
                .map(|&ti| (m.tensors()[ti].size_bytes as usize) / n_expert.max(1))
                .sum();
            let per_layer_bytes = ((cache_mb * 1024 * 1024) as usize / n_moe_layers)
                .max(set_bytes * 2);
            let slots = (per_layer_bytes / set_bytes.max(1)).max(1);
            let mut bufs = Vec::with_capacity(n_moe_layers);
            let mut exps = Vec::with_capacity(n_moe_layers);
            let mut ages = Vec::with_capacity(n_moe_layers);
            for _ in 0..n_moe_layers {
                bufs.push(stream.alloc_zeros::<u8>(slots * set_bytes)
                    .map_err(|e| e.to_string())?);
                exps.push(vec![None; slots]);
                ages.push(vec![0u64; slots]);
            }
            eprintln!("squeeze: qwen3moe expert cache: {slots} experts/layer x {n_moe_layers} layers \
                       ({:.1} MiB) in VRAM", (slots * set_bytes * n_moe_layers) as f64 / 1048576.0);
            (bufs, exps, ages, slots * set_bytes * n_moe_layers)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), 0)
        };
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
        let graphs_enabled = crate::arch::cuda_common::graphs_enabled_from_env()
            && moe_graphs_wanted(matches!(cfg.expert_gating, crate::config::ExpertGating::SqrtSoftplus));
        Ok(CudaQwen3Moe {
            model,
            cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            common,
            dense_dims: m.tensors().iter().map(|t| t.dims).collect(),
            kv_cap,
            freqs_main_dev, freqs_swa_dev, attn_main, attn_swa,
            n_expert, topk, ff_exp, shared_ff,
            x: alloc(embd)?, h: alloc(embd)?, tmp: alloc(embd)?,
            q: alloc(q_dim)?, k: alloc(kv_dim)?, v: alloc(kv_dim)?, attn: alloc(q_dim)?,
            e_gate: alloc(max_inter)?, e_up: alloc(max_inter)?, e_mid: alloc(max_inter)?,
            acc: alloc(embd)?,
            router_logits: alloc(n_expert.max(1))?,
            router_probs: alloc(n_expert.max(1))?,
            route_idx: alloc_stream.alloc_zeros::<i32>(topk.max(1)).map_err(|e| e.to_string())?,
            route_w: alloc(topk.max(1))?,
            sh_gate: alloc(1)?,
            dev_state: alloc_stream.alloc_zeros::<i32>(2).map_err(|e| e.to_string())?,
            graph: GraphHandle(None),
            graph_stage: 0,
            graphs_enabled,
            capturing: false,
            dev_router_eager: std::env::var("SQUEEZE_MOE_DEVROUTER").map(|v| v != "0" && !v.is_empty()).unwrap_or(false),
            moe_parity: std::env::var("SQUEEZE_MOE_PARITY").map(|v| v != "0" && !v.is_empty()).unwrap_or(false),
            exp_stream,
            exp_stage: alloc_stream.alloc_zeros::<u8>(64 * 1024 * 1024).map_err(|e| e.to_string())?,
            exp_stage_bytes: 0,
            exp_cache,
            exp_cache_experts,
            exp_cache_age,
            exp_cache_tick: 0,
            exp_cache_cap_bytes,
            exp_stream_hits: 0,
            exp_stream_misses: 0,
            logits: alloc(vocab)?,
            part_acc: alloc(q_dim * 16)?,
            part_m: alloc(q_dim / hd_n.max(1) * 16)?,
            part_l: alloc(q_dim / hd_n.max(1) * 16)?,
            kv_k_codes: alloc_stream.alloc_zeros::<i8>(nl * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_k_scales: alloc(nl * kv_cap * (kv_dim / 32))?,
            kv_v_codes: alloc_stream.alloc_zeros::<i8>(nl * kv_cap * kv_dim).map_err(|e| e.to_string())?,
            kv_v_scales: alloc(nl * kv_cap * (kv_dim / 32))?,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn config(&self) -> &ArchConfig { &self.cfg }

    fn expert_bytes(&self, ti: usize, rows: usize, cols: usize) -> Res<usize> {
        let (per, bb, _) = crate::gguf::type_block(self.common.ty_of(ti)).unwrap();
        let elems = rows.checked_mul(cols).ok_or("expert size overflow")?;
        if elems % per as usize != 0 {
            return Err(format!("expert tensor {}: {elems} elems not divisible by block {per}", ti));
        }
        Ok(elems / per as usize * bb as usize)
    }

    /// Map a global block index to its MoE-layer cache rank (None =
    /// dense layer; streaming never touches it).
    fn cache_rank(&self, li: usize) -> Option<usize> {
        self.layers.iter().take(li + 1).filter(|l| l.moe.is_some()).count()
            .checked_sub(1)
    }

    /// Ensure expert `expert` of layer `li` is device-resident in the
    /// layer LRU cache (full gate+up+down slice-set). Returns the cache
    /// slot index. On miss: pick the LRU slot (or an empty one) and H2D
    /// the three slices back-to-back into it. Layout inside a slot:
    /// [gate slice][up slice][down slice] in tensor-row order.
    fn ensure_expert_cached(&mut self, li: usize, expert: usize) -> Res<usize> {
        let rank = self.cache_rank(li)
            .ok_or("expert streaming: layer is not MoE")?;
        let moe = self.layers[li].moe.unwrap();
        let embd = self.cfg.embedding_length as usize;
        let ff = self.ff_exp;
        let (gp, up, dp) = (self.expert_bytes(moe.gate_exps, ff, embd)?,
                            self.expert_bytes(moe.up_exps, ff, embd)?,
                            self.expert_bytes(moe.down_exps, embd, ff)?);
        let set_bytes = gp + up + dp;
        if set_bytes == 0 || rank >= self.exp_cache.len() {
            return Err("expert streaming: cache not allocated for layer".into());
        }
        self.exp_cache_tick += 1;
        let tick = self.exp_cache_tick;
        let slots = &mut self.exp_cache_experts[rank];
        if let Some(s) = slots.iter().position(|x| *x == Some(expert)) {
            self.exp_cache_age[rank][s] = tick;
            self.exp_stream_hits += 1;
            return Ok(s);
        }
        self.exp_stream_misses += 1;
        // LRU victim: empty slot first, else oldest tick.
        let slot = slots.iter().position(|x| x.is_none())
            .unwrap_or_else(|| {
                self.exp_cache_age[rank].iter().enumerate()
                    .min_by_key(|(_, a)| **a).map(|(i, _)| i).unwrap_or(0)
            });
        let base = slot * set_bytes;
        // Stage gate, up, down slices in order (same stream: ordered).
        // Views are cloned handles; the underlying allocation is shared.
        let mut off = 0usize;
        for (ti, per) in [(moe.gate_exps, gp), (moe.up_exps, up), (moe.down_exps, dp)] {
            let t = &self.model.tensors()[ti];
            let host_all = self.model.tensor_bytes(t);
            let host = &host_all[expert * per..(expert + 1) * per];
            let mut dst = self.exp_cache[rank].slice_mut(base + off..base + off + per);
            self.common.stream.memcpy_htod(host, &mut dst).map_err(|e| e.to_string())?;
            off += per;
        }
        self.exp_stage_bytes += set_bytes;
        self.exp_cache_age[rank][slot] = tick;
        self.exp_cache_experts[rank][slot] = Some(expert);
        Ok(slot)
    }

    /// Byte offset of tensor `ti`'s slice within a cached expert set
    /// (gate=0, up=gate_per, down=gate_per+up_per), or None if `ti` is
    /// not one of the layer's expert stacks.
    fn expert_set_offset(&self, li: usize, ti: usize) -> Option<usize> {
        let moe = self.layers[li].moe?;
        let embd = self.cfg.embedding_length as usize;
        if ti == moe.gate_exps {
            Some(0)
        } else if ti == moe.up_exps {
            Some(self.expert_bytes(moe.gate_exps, self.ff_exp, embd).ok()?)
        } else if ti == moe.down_exps {
            Some(self.expert_bytes(moe.gate_exps, self.ff_exp, embd).ok()?
                + self.expert_bytes(moe.up_exps, self.ff_exp, embd).ok()?)
        } else {
            None
        }
    }

    /// Full slice-set bytes (gate+up+down) for one expert of layer `li`.
    fn expert_set_bytes(&self, li: usize) -> usize {
        let Some(moe) = self.layers[li].moe else { return 0 };
        let embd = self.cfg.embedding_length as usize;
        let sum = |ti: usize, rows: usize, cols: usize| self.expert_bytes(ti, rows, cols).unwrap_or(0);
        sum(moe.gate_exps, self.ff_exp, embd)
            + sum(moe.up_exps, self.ff_exp, embd)
            + sum(moe.down_exps, embd, self.ff_exp)
    }

    fn gemv_expert(&mut self, li: usize, ti: usize, expert: usize, rows: usize, cols: usize,
                   x: &CudaSlice<f32>, y: &CudaSlice<f32>) -> Res<()> {
        let per = self.expert_bytes(ti, rows, cols)?;
        if self.exp_stream {
            // LRU-cached slice-set residency (miss = one H2D of the full
            // gate+up+down set; the decode triple then hits).
            let set_bytes = self.expert_set_bytes(li);
            if set_bytes > self.exp_stage.len() && self.exp_cache_cap_bytes == 0 {
                return Err(format!("expert streaming: slice-set {set_bytes}B exceeds stage buffer {}B", self.exp_stage.len()));
            }
            if self.exp_cache_cap_bytes > 0 {
                let slot = self.ensure_expert_cached(li, expert)?;
                let rank = self.cache_rank(li).unwrap();
                let off = self.expert_set_offset(li, ti)
                    .ok_or("expert streaming: tensor not in expert set")?;
                let base = slot * set_bytes + off;
                let buf = &self.exp_cache[rank];
                return self.common.gemv_slice(buf, base..base + per,
                                              self.common.ty_of(ti), x, y, rows, cols);
            }
            // No-cache fallback: per-slice staging into bound scratch.
            if per > self.exp_stage.len() {
                return Err(format!("expert streaming: slice {per}B exceeds stage buffer {}B", self.exp_stage.len()));
            }
            let t = &self.model.tensors()[ti];
            let host_all = self.model.tensor_bytes(t);
            let host = &host_all[expert * per..(expert + 1) * per];
            let mut stage = self.exp_stage.slice_mut(..per);
            self.common.stream.memcpy_htod(host, &mut stage).map_err(|e| e.to_string())?;
            self.exp_stage_bytes += per;
            self.exp_stream_misses += 1;
            return self.common.gemv_slice(&self.exp_stage, 0..per,
                                          self.common.ty_of(ti), x, y, rows, cols);
        }
        let total = self.common.tensors_dev[ti].len();
        if total != per * self.n_expert {
            return Err(format!("expert tensor {ti}: {total} bytes != {} experts x {per}", self.n_expert));
        }
        // Same dispatch as gemv(), over the expert byte-slice view.
        self.common.gemv_slice(&self.common.tensors_dev[ti], expert * per..(expert + 1) * per,
                               self.common.ty_of(ti), x, y, rows, cols)
    }
    fn axpy(&self, src: &CudaSlice<f32>, dst: &CudaSlice<f32>, w: f32, n: usize) -> Res<()> {
        let (ni, wf) = (n as i32, w);
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self.common, "f32_axpy_kernel", (grid, 1, 1), BLOCK, 0, [src, dst, &wf, &ni]);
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
        self.gemm_grouped_w(ti, expert, None, codes, ascales, x, y, idx_all, rows, cols, tn_total)
    }

    /// Grouped GEMM with an explicit weight slice override (expert
    /// streaming: the expert's bytes live in the LRU cache buffer).
    #[allow(clippy::too_many_arguments)]
    fn gemm_grouped_w(&self, ti: usize, expert: Option<usize>,
                    w_override: Option<cudarc::driver::CudaView<u8>>,
                    codes: &CudaSlice<i8>, ascales: &CudaSlice<f32>, x: &CudaSlice<f32>,
                    y: &CudaSlice<f32>, idx_all: &CudaSlice<i32>,
                    rows: usize, cols: usize, tn_total: usize) -> Res<()> {
        let ty = self.common.ty_of(ti);
        let ty_i = ty as i32;
        let (per_b, bb, _) = crate::gguf::type_block(ty).unwrap();
        let row_bytes = (cols / per_b as usize * bb as usize) as i32;
        let wfull = &self.common.tensors_dev[ti];
        let per = if expert.is_some() { self.expert_bytes(ti, rows, cols)? } else { 0 };
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        let mut start = 0usize;
        while start < tn_total {
            let tn = (tn_total - start).min(8);
            let tn_i = tn as i32;
            let idx = idx_all.slice(start..start + tn);
            let yv = y.slice(start * rows..(start + tn) * rows);
            let w_owned;
            let w: &cudarc::driver::CudaView<u8> = match &w_override {
                Some(wo) => wo,
                None => {
                    w_owned = match expert {
                        Some(e) => wfull.slice(e * per..(e + 1) * per),
                        None => wfull.slice(0..wfull.len()),
                    };
                    &w_owned
                }
            };
            if ty == 14 && cols % 256 == 0 && cols <= 8192 {
                crate::launch!(self.common, "gemm_grouped_q6k_t8", (rows as u32, 1, 1), 32, 0,
                        [w, codes, ascales, &yv, &idx, &rows_i, &cols_i, &row_bytes, &tn_i]);
            } else if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
                crate::launch!(self.common, "gemm_grouped_int8_t8", (rows as u32, 1, 1), 32, 0,
                        [w, codes, ascales, &yv, &idx, &rows_i, &cols_i, &ty_i, &row_bytes, &tn_i]);
            } else if ty == 12 && cols % 256 == 0 && cols <= 8192 {
                crate::launch!(self.common, "gemm_grouped_q4k_t8", (rows as u32, 1, 1), 32, 0,
                        [w, codes, ascales, &yv, &idx, &rows_i, &cols_i, &row_bytes, &tn_i]);
            } else {
                crate::launch!(self.common, "gemm_grouped_scalar_t8", (rows as u32, 1, 1), BLOCK, 0,
                        [w, x, &yv, &idx, &rows_i, &cols_i, &ty_i, &row_bytes, &tn_i]);
            }
            start += tn;
        }
        Ok(())
    }

    fn silu_mul(&self, g: &CudaSlice<f32>, u: &CudaSlice<f32>, dst: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self.common, "silu_mul_kernel", (grid, 1, 1), BLOCK, 0, [g, u, dst, &ni]);
        Ok(())
    }

    /// MoE/dense FFN block for the token in self.h; result accumulates into
    /// self.acc (zeroed here). Router runs on host (small dtoh per layer).
    fn moe_block(&mut self, li: usize) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let l = self.layers[li];
        self.common.stream.memset_zeros(&mut self.acc).map_err(|e| e.to_string())?;
        if let Some(moe) = l.moe {
            self.common.gemv(moe.gate_inp, &self.h, &self.router_logits, self.n_expert, embd)?;
            self.common.bias(moe.gate_inp_b, &self.router_logits, self.n_expert)?;
            let logits: Vec<f32> = self.common.stream.clone_dtoh(&self.router_logits).map_err(|e| e.to_string())?;
            let (mut idx, mut w) = (Vec::new(), Vec::new());
            moe_route(&logits, self.topk, self.cfg.expert_gating,
                      self.cfg.expert_weights_norm_eps as f32, self.cfg.expert_weights_scale,
                      &mut idx, &mut w);
            let ff = self.ff_exp;
            for (j, &e) in idx.iter().enumerate() {
                let e = e as usize;
                // Disjoint-field ptr locals so gemv_expert(&mut self)
                // can stage expert slices (streaming prototype).
                let (hp, egp, eup, emp, tmpp, accp) = (
                    &self.h as *const CudaSlice<f32>, &self.e_gate as *const CudaSlice<f32>,
                    &self.e_up as *const CudaSlice<f32>, &self.e_mid as *const CudaSlice<f32>,
                    &self.tmp as *const CudaSlice<f32>, &self.acc as *const CudaSlice<f32>);
                self.gemv_expert(li, moe.gate_exps, e, ff, embd, unsafe { &*hp }, unsafe { &mut *egp.cast_mut() })?;
                self.gemv_expert(li, moe.up_exps, e, ff, embd, unsafe { &*hp }, unsafe { &mut *eup.cast_mut() })?;
                self.silu_mul(unsafe { &*egp }, unsafe { &*eup }, unsafe { &*emp }, ff)?;
                self.gemv_expert(li, moe.down_exps, e, embd, ff, unsafe { &*emp }, unsafe { &mut *tmpp.cast_mut() })?;
                self.axpy(unsafe { &*tmpp }, unsafe { &*accp }, w[j], embd)?;
            }
        } else if let Some((g, u, d)) = l.dense {
            let ff = self.m_dims(g)[1] as usize;
            self.common.gemv(g, &self.h, &self.e_gate, ff, embd)?;
            self.common.gemv(u, &self.h, &self.e_up, ff, embd)?;
            self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, ff)?;
            self.common.gemv(d, &self.e_mid, &self.tmp, embd, ff)?;
            self.axpy(&self.tmp, &self.acc, 1.0, embd)?;
        }
        if let Some(sh) = l.shared {
            let gate_s = match sh.gate_inp_shexp {
                Some(gi) => {
                    self.common.gemv(gi, &self.h, &self.sh_gate, 1, embd)?;
                    let v: Vec<f32> = self.common.stream.clone_dtoh(&self.sh_gate).map_err(|e| e.to_string())?;
                    sigmoid(v[0])
                }
                None => 1.0,
            };
            let sff = self.shared_ff;
            self.common.gemv(sh.gate_shexp, &self.h, &self.e_gate, sff, embd)?;
            self.common.gemv(sh.up_shexp, &self.h, &self.e_up, sff, embd)?;
            self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, sff)?;
            self.common.gemv(sh.down_shexp, &self.e_mid, &self.tmp, embd, sff)?;
            self.axpy(&self.tmp, &self.acc, gate_s, embd)?;
        }
        Ok(())
    }
    /// Expert GEMV with the slice base selected device-side from
    /// `expert_sel` (1-elem view into route_idx): same type dispatch,
    /// kernels and math as `gemv_expert`/`gemv_slice` — only the weight
    /// pointer computation moves in-kernel, making it capture-safe.
    fn gemv_expert_graph(&self, ti: usize, expert_sel: &cudarc::driver::CudaView<i32>, rows: usize, cols: usize,
                         x: &CudaSlice<f32>, y: &CudaSlice<f32>) -> Res<()> {
        let per_i = self.expert_bytes(ti, rows, cols)? as i64;
        let total = self.common.tensors_dev[ti].len();
        if total != per_i as usize * self.n_expert {
            return Err(format!("expert tensor {ti}: {total} bytes != {} experts x {per_i}", self.n_expert));
        }
        let w = &self.common.tensors_dev[ti];
        let ty = self.common.ty_of(ti);
        let ty_i = ty as i32;
        let (per_b, bb, _) = crate::gguf::type_block(ty).unwrap();
        let row_bytes = (cols / per_b as usize * bb as usize) as i32;
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        if ty == 14 && cols % 256 == 0 && cols <= 8192 {
            crate::launch!(self.common, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.common.act_codes, &self.common.act_scales, &cols_i]);
            crate::launch!(self.common, "gemv_q6k_int8_kernel_graph", (rows as u32, 1, 1), 32, 0,
                    [w, &self.common.act_codes, &self.common.act_scales, y,
                     &rows_i, &cols_i, &row_bytes, expert_sel, &per_i]);
            return Ok(());
        }
        if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
            crate::launch!(self.common, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.common.act_codes, &self.common.act_scales, &cols_i]);
            crate::launch!(self.common, "gemv_int8_kernel_graph", (rows as u32, 1, 1), 32, 0,
                    [w, &self.common.act_codes, &self.common.act_scales, y,
                     &rows_i, &cols_i, &ty_i, &row_bytes, expert_sel, &per_i]);
            return Ok(());
        }
        if ty == 12 && cols % 256 == 0 && cols <= 8192 {
            crate::launch!(self.common, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.common.act_codes, &self.common.act_scales, &cols_i]);
            crate::launch!(self.common, "gemv_q4k_int8_kernel_graph", (rows as u32, 1, 1), 32, 0,
                    [w, &self.common.act_codes, &self.common.act_scales, y,
                     &rows_i, &cols_i, &row_bytes, expert_sel, &per_i]);
            return Ok(());
        }
        crate::launch!(self.common, "gemv_kernel_graph", (rows as u32, 1, 1), BLOCK, 0,
                [w, x, y, &rows_i, &cols_i, &ty_i, &row_bytes, expert_sel, &per_i]);
        Ok(())
    }

    fn axpy_dev(&self, src: &CudaSlice<f32>, dst: &CudaSlice<f32>, w: &cudarc::driver::CudaView<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self.common, "f32_axpy_dev_kernel", (grid, 1, 1), BLOCK, 0, [src, dst, w, &ni]);
        Ok(())
    }

    /// Device-router variant of `moe_block`: gating/renorm/top-k run in
    /// `moe_router_kernel`; no host sync anywhere (graph-capturable).
    /// With `SQUEEZE_MOE_PARITY=1` (and not capturing) the device
    /// selections/weights are compared bitwise against host
    /// `moe_route` on the same logits and mismatches are printed.
    fn moe_block_dev(&mut self, li: usize) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let l = self.layers[li];
        self.common.stream.memset_zeros(&mut self.acc).map_err(|e| e.to_string())?;
        if let Some(moe) = l.moe {
            self.common.gemv(moe.gate_inp, &self.h, &self.router_logits, self.n_expert, embd)?;
            self.common.bias(moe.gate_inp_b, &self.router_logits, self.n_expert)?;
            let gating_i: i32 = match self.cfg.expert_gating {
                crate::config::ExpertGating::Softmax => 0,
                crate::config::ExpertGating::Sigmoid => 1,
                crate::config::ExpertGating::SqrtSoftplus => 2,
            };
            let eps = self.cfg.expert_weights_norm_eps as f32;
            let scale = self.cfg.expert_weights_scale;
            let scale_f = if scale == 0.0 || scale == 1.0 { 1.0f32 } else { scale as f32 };
            let (n_i, topk_i) = (self.n_expert as i32, self.topk as i32);
            crate::launch!(self.common, "moe_router_kernel", (1, 1, 1), 1, 0,
                    [&self.router_logits, &mut self.router_probs, &mut self.route_idx, &mut self.route_w,
                     &n_i, &topk_i, &gating_i, &eps, &scale_f]);
            if self.moe_parity && !self.capturing {
                let logits: Vec<f32> = self.common.stream.clone_dtoh(&self.router_logits).map_err(|e| e.to_string())?;
                let didx: Vec<i32> = self.common.stream.clone_dtoh(&self.route_idx).map_err(|e| e.to_string())?;
                let dw: Vec<f32> = self.common.stream.clone_dtoh(&self.route_w).map_err(|e| e.to_string())?;
                let (mut hidx, mut hw) = (Vec::new(), Vec::new());
                moe_route(&logits, self.topk, self.cfg.expert_gating, eps, scale, &mut hidx, &mut hw);
                let bad_idx = didx.iter().zip(&hidx).any(|(&d, &h)| d != h as i32);
                let bad_w = dw.iter().zip(&hw).any(|(&d, &h)| d.to_bits() != h.to_bits());
                if bad_idx || bad_w {
                    eprintln!("MOE_PARITY layer {li} mismatch idx_bad={bad_idx} w_bad={bad_w} dev_idx={didx:?} host_idx={hidx:?} dev_w={dw:?} host_w={hw:?}");
                }
            }
            let ff = self.ff_exp;
            for j in 0..self.topk {
                let sel = self.route_idx.slice(j..j + 1);
                let wsel = self.route_w.slice(j..j + 1);
                self.gemv_expert_graph(moe.gate_exps, &sel, ff, embd, &self.h, &self.e_gate)?;
                self.gemv_expert_graph(moe.up_exps, &sel, ff, embd, &self.h, &self.e_up)?;
                self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, ff)?;
                self.gemv_expert_graph(moe.down_exps, &sel, embd, ff, &self.e_mid, &self.tmp)?;
                self.axpy_dev(&self.tmp, &self.acc, &wsel, embd)?;
            }
        } else if let Some((g, u, d)) = l.dense {
            let ff = self.m_dims(g)[1] as usize;
            self.common.gemv(g, &self.h, &self.e_gate, ff, embd)?;
            self.common.gemv(u, &self.h, &self.e_up, ff, embd)?;
            self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, ff)?;
            self.common.gemv(d, &self.e_mid, &self.tmp, embd, ff)?;
            self.axpy(&self.tmp, &self.acc, 1.0, embd)?;
        }
        if let Some(sh) = l.shared {
            let sff = self.shared_ff;
            let use_dev_gate = sh.gate_inp_shexp.is_some();
            if let Some(gi) = sh.gate_inp_shexp {
                self.common.gemv(gi, &self.h, &self.sh_gate, 1, embd)?;
                crate::launch!(self.common, "moe_sigmoid_kernel", (1, 1, 1), 1, 0, [&mut self.sh_gate]);
            }
            self.common.gemv(sh.gate_shexp, &self.h, &self.e_gate, sff, embd)?;
            self.common.gemv(sh.up_shexp, &self.h, &self.e_up, sff, embd)?;
            self.silu_mul(&self.e_gate, &self.e_up, &self.e_mid, sff)?;
            self.common.gemv(sh.down_shexp, &self.e_mid, &self.tmp, embd, sff)?;
            if use_dev_gate {
                let wsel = self.sh_gate.slice(0..1);
                self.axpy_dev(&self.tmp, &self.acc, &wsel, embd)?;
            } else {
                self.axpy(&self.tmp, &self.acc, 1.0, embd)?;
            }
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
        crate::launch!(self.common, "quantize_q8_batched_kernel", ((t_count * (cols / 32)) as u32, 1, 1), 32, 0,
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
        let alloc_stream = self.common.stream.clone();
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
        let idx_all = self.common.stream.clone_htod(&idx_all_vec[..]).map_err(|e| e.to_string())?;
        if let Some(moe) = l.moe {
            let mut rlogits = alloc(t_count * self.n_expert)?;
            self.gemm_grouped(moe.gate_inp, None, &codes_h, &scales_h, hbuf, &rlogits,
                              &idx_all, self.n_expert, embd, t_count)?;
            self.common.bias_batched(moe.gate_inp_b, &rlogits, self.n_expert, t_count)?;
            let logits = self.common.stream.clone_dtoh(&rlogits).map_err(|e| e.to_string())?;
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
                // Streaming: stage this expert's slice-set into the
                // layer LRU cache first, then run grouped GEMMs over
                // the resident slot slices (offsets via expert_set_offset).
                let staged: Option<(usize, usize)> = if self.exp_stream && self.exp_cache_cap_bytes > 0 {
                    let slot = self.ensure_expert_cached(li, e)?;
                    let rank = self.cache_rank(li).unwrap();
                    Some((rank, slot))
                } else { None };
                let g = list.len();
                let idx_vec: Vec<i32> = list.iter().map(|&(t, _)| t as i32).collect();
                let sidx_vec: Vec<i32> = list.iter().map(|&(t, j)| (t * self.topk as u32 + j) as i32).collect();
                let idx_dev = self.common.stream.clone_htod(&idx_vec[..]).map_err(|e| e.to_string())?;
                let sidx_dev = self.common.stream.clone_htod(&sidx_vec[..]).map_err(|e| e.to_string())?;
                if let Some((rank, slot)) = staged {
                    let set_bytes = self.expert_set_bytes(li);
                    let base = slot * set_bytes;
                    let slice_at = |ti: usize| -> Res<cudarc::driver::CudaView<u8>> {
                        let off = self.expert_set_offset(li, ti)
                            .ok_or("expert streaming: tensor not in expert set")?;
                        let (rows, cols) = if ti == moe.down_exps {
                            (embd, self.ff_exp)
                        } else { (self.ff_exp, embd) };
                        let per = self.expert_bytes(ti, rows, cols)?;
                        Ok(self.exp_cache[rank].slice(base + off..base + off + per))
                    };
                    let wg = slice_at(moe.gate_exps)?;
                    let wu = slice_at(moe.up_exps)?;
                    let wd = slice_at(moe.down_exps)?;
                    self.gemm_grouped_w(moe.gate_exps, Some(e), Some(wg), &codes_h, &scales_h, hbuf, &gout,
                                        &idx_dev, self.ff_exp, embd, g)?;
                    self.gemm_grouped_w(moe.up_exps, Some(e), Some(wu), &codes_h, &scales_h, hbuf, &uout,
                                        &idx_dev, self.ff_exp, embd, g)?;
                    self.silu_mul(&gout, &uout, &mout, g * self.ff_exp)?;
                    self.quantize_batched(&mout, &mut codes_mid, &mut scales_mid, g, self.ff_exp)?;
                    self.gemm_grouped_w(moe.down_exps, Some(e), Some(wd), &codes_mid, &scales_mid, &mout, &dout,
                                        &idx_all, embd, self.ff_exp, g)?;
                } else {
                    self.gemm_grouped(moe.gate_exps, Some(e), &codes_h, &scales_h, hbuf, &gout,
                                      &idx_dev, self.ff_exp, embd, g)?;
                    self.gemm_grouped(moe.up_exps, Some(e), &codes_h, &scales_h, hbuf, &uout,
                                      &idx_dev, self.ff_exp, embd, g)?;
                    self.silu_mul(&gout, &uout, &mout, g * self.ff_exp)?;
                    self.quantize_batched(&mout, &mut codes_mid, &mut scales_mid, g, self.ff_exp)?;
                    // codes_mid is group-major: identity indices over group rows.
                    self.gemm_grouped(moe.down_exps, Some(e), &codes_mid, &scales_mid, &mout, &dout,
                                      &idx_all, embd, self.ff_exp, g)?;
                }
                let (embd_i, g_i) = (embd as i32, g as i32);
                crate::launch!(self.common, "moe_scatter_copy_kernel", (((embd as u32) + 255) / 256, g as u32, 1), BLOCK, 0,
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
                    let sgv = self.common.stream.clone_dtoh(&sg).map_err(|e| e.to_string())?;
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
            let weights_dev = self.common.stream.clone_htod(&weights[..]).map_err(|e| e.to_string())?;
            let sgate_dev = self.common.stream.clone_htod(&sgate[..]).map_err(|e| e.to_string())?;
            let mut accbuf = alloc(t_count * embd)?;
            let (embd_i, topk_i) = (embd as i32, self.topk as i32);
            crate::launch!(self.common, "moe_combine_kernel", (((embd as u32) + 255) / 256, t_count as u32, 1), BLOCK, 0,
                    [&slotbuf, &weights_dev, &shared_out, &sgate_dev, &mut accbuf, &embd_i, &topk_i, &use_shared]);
            self.common.add_inplace(xbuf, &accbuf, t_count * embd)?;
        } else if let Some((g_ti, u_ti, d_ti)) = l.dense {
            let ff = self.m_dims(g_ti)[1] as usize;
            self.gemm_grouped(g_ti, None, &codes_h, &scales_h, hbuf, &gout, &idx_all, ff, embd, t_count)?;
            self.gemm_grouped(u_ti, None, &codes_h, &scales_h, hbuf, &uout, &idx_all, ff, embd, t_count)?;
            self.silu_mul(&gout, &uout, &mout, t_count * ff)?;
            self.quantize_batched(&mout, &mut codes_mid, &mut scales_mid, t_count, ff)?;
            self.gemm_grouped(d_ti, None, &codes_mid, &scales_mid, &mout, &dout, &idx_all, embd, ff, t_count)?;
            self.common.add_inplace(xbuf, &dout, t_count * embd)?;
        }
        Ok(())
    }

    /// Capture the decode step (graph-kernel launches only) into
    /// `self.graph`, sibling CudaQwen2 pattern. Any failure disables
    /// graphs permanently for this instance; the caller already
    /// produced correct logits eagerly for the current token.
    fn try_capture_graph(&mut self, token_id: u32, pos: usize) {
        use cudarc::driver::sys;
        if crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos).is_err() {
            self.graphs_enabled = false;
            return;
        }
        if let Err(e) = self.common.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
            eprintln!("squeeze: cuda graph begin_capture failed ({e}); continuing eager");
            self.graphs_enabled = false;
            return;
        }
        self.capturing = true;
        let launched = self.forward_token_launch(token_id, pos, true);
        self.capturing = false;
        if let Err(e) = launched {
            eprintln!("squeeze: cuda graph capture launch failed ({e}); continuing eager");
            let _ = self.common.stream.end_capture(sys::CUgraphInstantiate_flags(0));
            let _ = self.common.stream.synchronize();
            self.graphs_enabled = false;
            return;
        }
        match self.common.stream.end_capture(sys::CUgraphInstantiate_flags(0)) {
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
        if self.exp_stream {
            // Streaming stages expert slices per token on the host —
            // graph capture/replay cannot contain H2D copies.
            self.forward_token_launch(token_id, pos, false)?;
            return self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string());
        }
        // Long-context decode uses the split-KV eager path (graphs
        // bypassed, CudaQwen2 pattern). Eager launch takes host
        // token/pos directly and never reads dev_state, so crossing
        // into split mid-session cannot desync the device router;
        // the host-router eager path selects identically to the
        // device router (bitwise since the expf port).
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
                    return self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string());
                }
            } else if self.graph_stage == 0 {
                // Warm token 1: classic eager kernels (host router).
                self.forward_token_launch(token_id, pos, false)?;
                let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.graph_stage = 1;
                return Ok(logits);
            } else if self.graph_stage == 1 {
                // Warm token 2: graph-kernel variants eagerly (device
                // router), then capture the same sequence for replay.
                crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos)?;
                self.forward_token_launch(token_id, pos, true)?;
                let logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
                self.try_capture_graph(token_id, pos);
                self.graph_stage = 2;
                return Ok(logits);
            }
        }
        self.forward_token_launch(token_id, pos, false)?;
        self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }

    /// All decode launches, no dtoh. `graph_mode` selects variants whose
    /// token/pos/selection inputs live in device memory (capture-safe);
    /// classic variants bake host values and are used eagerly (host
    /// router unless SQUEEZE_MOE_DEVROUTER=1).
    fn forward_token_launch(&mut self, token_id: u32, pos: usize, graph_mode: bool) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        // embedding row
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
                let row = self.common.tensors_dev[self.tok_embd].slice(token_id as usize * rb..(token_id as usize + 1) * rb);
                crate::launch!(self.common, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&row, &mut self.x, &ty, &cols_i]);
            }
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            self.common.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
            self.common.gemv(l.attn_q, &self.h, &self.q, heads * hd, embd)?;
            self.common.bias(l.attn_q_b, &self.q, heads * hd)?;
            self.common.gemv(l.attn_k, &self.h, &self.k, kv_dim, embd)?;
            self.common.bias(l.attn_k_b, &self.k, kv_dim)?;
            self.common.gemv(l.attn_v, &self.h, &self.v, kv_dim, embd)?;
            self.common.bias(l.attn_v_b, &self.v, kv_dim)?;
            self.common.qknorm(l.attn_q_norm, &self.q, heads, hd, heads * hd, 1)?;
            self.common.qknorm(l.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
            {
                let use_swa = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
                let freqs_dev: &CudaSlice<f32> = if use_swa { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev };
                let attn_f = if use_swa { self.attn_swa } else { self.attn_main };
                let (h_i, hd_i) = (heads as i32, hd as i32);
                let pairs = (heads * hd / 2) as u32;
                let (kh_i, pairs_k) = (kv_heads as i32, (kv_heads * hd / 2) as u32);
                if graph_mode {
                    let pos_view = self.dev_state.slice(1..2);
                    crate::launch!(self.common, "rope_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.q, &h_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                    crate::launch!(self.common, "rope_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.k, &kh_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                } else {
                    let pos_i = pos as i32;
                    crate::launch!(self.common, "rope_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.q, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                    crate::launch!(self.common, "rope_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.k, &kh_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                }
            }
            {
                let ni = kv_dim as i32;
                let nps = (kv_dim / 32) as u32;
                if graph_mode {
                    let pos_view = self.dev_state.slice(1..2);
                    let co = (li * self.kv_cap * kv_dim) as i64;
                    let so = (li * self.kv_cap * (kv_dim / 32)) as i64;
                    crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                            [&self.k, &self.kv_k_codes, &self.kv_k_scales, &co, &so, &pos_view, &ni]);
                    crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                            [&self.v, &self.kv_v_codes, &self.kv_v_scales, &co, &so, &pos_view, &ni]);
                } else {
                    let off = (li * self.kv_cap + pos) * kv_dim;
                    let soff = (li * self.kv_cap + pos) * (kv_dim / 32);
                    let mut kd = self.kv_k_codes.slice_mut(off..off + kv_dim);
                    let mut ks = self.kv_k_scales.slice_mut(soff..soff + kv_dim / 32);
                    crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                    let mut vd = self.kv_v_codes.slice_mut(off..off + kv_dim);
                    let mut vs = self.kv_v_scales.slice_mut(soff..soff + kv_dim / 32);
                    crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
                }
            }
            {
                let (hd_i, kvd_i, cap_i) = (hd as i32, kv_dim as i32, self.kv_cap as i32);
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
                    let pos_i = pos as i32;
                    let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                    crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                             &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                }
            }
            self.common.gemv(l.attn_out, &self.attn, &self.tmp, embd, heads * hd)?;
            self.common.add_inplace(&self.x, &self.tmp, embd)?;
            self.common.rmsnorm(&self.x, l.ffn_norm, &self.h, embd)?;
            if graph_mode || self.dev_router_eager {
                self.moe_block_dev(li)?;
            } else {
                self.moe_block(li)?;
            }
            self.common.add_inplace(&self.x, &self.acc, embd)?;
        }
        self.common.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.common.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.common.bias(self.output_bias, &self.logits, self.vocab)?;
        Ok(())
    }

    pub fn forward_prompt_cuda(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, false)
    }
    pub fn forward_prompt_cuda_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, true)
    }
    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        // Streaming (exp_stream): grouped prefill stages each routed
        // expert's slice-set into the LRU cache on demand (see
        // moe_grouped_ffn); no token-loop fallback needed.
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
        let alloc = |n: usize| self.common.stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut qbuf = alloc(t_count * q_dim)?;
        let mut kbuf = alloc(t_count * kv_dim)?;
        let vbuf = alloc(t_count * kv_dim)?;
        let mut abuf = alloc(t_count * q_dim)?;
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
            let use_swa_rope = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
            let freqs_dev: &CudaSlice<f32> = if use_swa_rope { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev };
            let attn_f = if use_swa_rope { self.attn_swa } else { self.attn_main };
            {
                let ty = self.common.ty_of(l.attn_norm) as i32;
                let (ni, stride) = (embd as i32, embd as i32);
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.common.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
            }
            self.common.gemm_batched(l.attn_q, &hbuf, &qbuf, q_dim, embd, t_count)?;
            self.common.bias_batched(l.attn_q_b, &qbuf, q_dim, t_count)?;
            self.common.gemm_batched(l.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count)?;
            self.common.bias_batched(l.attn_k_b, &kbuf, kv_dim, t_count)?;
            self.common.gemm_batched(l.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count)?;
            self.common.bias_batched(l.attn_v_b, &vbuf, kv_dim, t_count)?;
            self.common.qknorm(l.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
            self.common.qknorm(l.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
            {
                let (h_i, hd_i, pos_i, stride_q) = (heads as i32, hd as i32, start_pos as i32, q_dim as i32);
                let pairs = (t_count * heads * hd / 2) as u32;
                let pairs_i = pairs as i32;
                crate::launch!(self.common, "rope_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut qbuf, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f, &stride_q, &pairs_i]);
                let (kh_i, stride_k) = (kv_heads as i32, kv_dim as i32);
                let pairs_k = (t_count * kv_heads * hd / 2) as u32;
                let pairs_k_i = pairs_k as i32;
                crate::launch!(self.common, "rope_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut kbuf, &kh_i, &hd_i, &pos_i, freqs_dev, &attn_f, &stride_k, &pairs_k_i]);
            }
            {
                let loff = li * self.kv_cap * kv_dim + start_pos * kv_dim;
                let soff = li * self.kv_cap * (kv_dim / 32) + start_pos * (kv_dim / 32);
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
                        crate::launch!(self.common, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &embd_i]);
                    } else {
                        // Kernel's `embd` param is the q/out row stride (= q_dim).
                        let qdim_i = q_dim as i32;
                        crate::launch!(self.common, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qdim_i, &swin, &softcap0]);
                    }
                } else {
                    let qdim_i = q_dim as i32;
                    crate::launch!(self.common, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                            [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qdim_i, &swin, &softcap0]);
                }
            }
            self.common.gemm_batched(l.attn_out, &abuf, &hbuf, embd, q_dim, t_count)?;
            self.common.add_inplace(&xbuf, &hbuf, t_count * embd)?;
            {
                let ty = self.common.ty_of(l.ffn_norm) as i32;
                let (ni, stride) = (embd as i32, embd as i32);
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&xbuf, &self.common.tensors_dev[l.ffn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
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
                crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&src, &mut self.h, &ni]);
                self.moe_block(li)?;
                let mut dst = xbuf.slice_mut(t * embd..(t + 1) * embd);
                crate::launch!(self.common, "add_inplace_kernel", (grid, 1, 1), BLOCK, 0, [&mut dst, &self.acc, &ni]);
            }
        }
        {
            let ty = self.common.ty_of(self.output_norm) as i32;
            let (ni, stride) = (embd as i32, embd as i32);
            crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.common.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
        }
        if all_logits {
            let all = self.common.stream.alloc_zeros::<f32>(t_count * self.vocab).map_err(|e| e.to_string())?;
            self.common.gemm_batched(self.output, &hbuf, &all, self.vocab, embd, t_count)?;
            self.common.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
            return self.common.stream.clone_dtoh(&all).map_err(|e| e.to_string());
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
        self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bitwise harness: moe_logf_host (device) vs host libm logf over
    /// dense/random/subnormal/special inputs. NaN payloads compared by
    /// class only (host returns hardware-default NaN; device returns
    /// the ported 0xffc00000 — both quiet NaNs, values never compared).
    #[test]
    #[ignore = "needs GPU: run with --ignored"]
    fn logf_device_bitwise_vs_host() {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        let module = crate::arch::cuda_common::load_kernel_module(&ctx).unwrap();
        let f = module.load_function("moe_logf_test_kernel").unwrap();
        let pat = |seed: u32, i: usize| {
            let mut s = seed.wrapping_add(i as u32 * 2654435761);
            s ^= s >> 13; s = s.wrapping_mul(2246822519); s ^= s >> 15;
            s
        };
        let mut cases: Vec<f32> = Vec::new();
        // dense positive ranges + dyadic sweep
        for i in 0..200_000u32 {
            let v = (pat(3, i as usize) % 1_000_000) as f32 / 1000.0 + 0.001;
            cases.push(v);
        }
        for i in 0..100_000u32 {
            let e = -149 + (pat(5, i as usize) % 277) as i32;
            cases.push(f32::from_bits((pat(7, i as usize) & 0x7fffff) | (((e + 127) as u32) << 23)));
        }
        // random finite bit patterns (positive; negatives/specials below)
        for i in 0..200_000u32 {
            let u = pat(11, i as usize) & 0x7f7fffff;
            if u == 0 { continue; }
            cases.push(f32::from_bits(u));
        }
        // subnormal band + specials
        for u in [0u32, 1, 2, 3, 0x007fffff, 0x00800000, 0x80000000, 0x3f800000, 0x3f7fffff, 0x3f800001, 0x7f7fffff, 0x7f800000] {
            cases.push(f32::from_bits(u));
            cases.push(f32::from_bits(u | 0x80000000));
        }
        cases.push(f32::NAN); cases.push(-1.0); cases.push(-0.5);
        let n = cases.len();
        let xd = stream.clone_htod(&cases[..]).unwrap();
        let mut yd = stream.alloc_zeros::<f32>(n).unwrap();
        let n_i = n as i32;
        let grid = (((n as u32) + 255) / 256).max(1);
        let mut b = stream.launch_builder(&f);
        b.arg(&xd); b.arg(&mut yd); b.arg(&n_i);
        unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
        let got: Vec<f32> = stream.clone_dtoh(&yd).unwrap();
        let mut bad = 0usize;
        for (x, g) in cases.iter().zip(got.iter()) {
            let h = x.ln();
            if x.is_nan() && g.is_nan() { continue; }
            if g.to_bits() != h.to_bits() {
                bad += 1;
                if bad <= 8 {
                    eprintln!("logf mismatch x={x} dev={g} host={h} devbits={:#x} hostbits={:#x}", g.to_bits(), h.to_bits());
                }
            }
        }
        eprintln!("logf bitwise: {bad} mismatches over {n} cases");
        assert_eq!(bad, 0, "device logf not bit-exact vs host");
    }

    /// Expert-streaming value parity: forced streaming (budget 1MiB)
    /// must match the CPU trunk argmax token-for-token (decode loop +
    /// batched prompt), exercising LRU staging in both paths.
    #[test]
    #[ignore = "needs GPU + Franken-MoE model: run with --ignored"]
    fn gpu_streaming_matches_cpu() {
        let path = "/home/sk/inference-research/models/qwen3moe-4x0.6b-q4_k_m.gguf";
        assert!(std::path::Path::new(path).exists(), "Franken-MoE missing at {path}");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        unsafe { std::env::set_var("SQUEEZE_MOE_STREAM_BUDGET_MB", "1") };
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::qwen3moe::Qwen3Moe::new(&m, cfg, 512).unwrap();
        let mut gpu = CudaQwen3Moe::new(&m, cfg2, 512).unwrap();
        assert!(gpu.exp_stream, "streaming must engage under forced budget");
        let ids = [785u32, 6722, 315, 9625, 374, 279, 1879];
        let mut pos = 0usize;
        for &tok in &ids {
            let lc = cpu.forward_token(tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(tok, pos).unwrap();
            assert_eq!(crate::sample::argmax(&lc), crate::sample::argmax(&lg),
                       "streaming decode argmax diverge at pos {pos}");
            pos += 1;
        }
        let cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::qwen3moe::Qwen3Moe::new(&m, cfg3, 512).unwrap();
        let mut gpu2 = CudaQwen3Moe::new(&m, cfg4, 512).unwrap();
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        assert_eq!(crate::sample::argmax(&lc), crate::sample::argmax(&lg),
                   "streaming prompt argmax diverge");
        eprintln!("streaming hits={} misses={} (cache {}B)", gpu.exp_stream_hits, gpu.exp_stream_misses, gpu.exp_cache_cap_bytes);
    }
    #[test]
    #[ignore = "needs GPU: run with --ignored"]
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
            let md = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(md < 0.25, "pos {pos} token-loop maxdiff {md} (tiny-fixture measured class)");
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
        let maxdiff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("prompt cpu_top={ac} gpu_top={ag} maxdiff={maxdiff}");
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
        assert!(maxdiff < 0.25, "prompt maxdiff {maxdiff} (tiny-fixture band; grouped-prefill class)");
        // Device-router + CUDA-graph path (opt-in env): 8 tokens so
        // lazy capture (token 2) and graph replay (tokens 3+) are
        // exercised; argmax must match CPU at every position.
        unsafe { std::env::set_var("SQUEEZE_MOE_GRAPHS", "1") };
        let cfg5 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg6 = cfg5.clone();
        let mut cpu3 = crate::arch::qwen3moe::Qwen3Moe::new(&m, cfg5, 64).unwrap();
        let mut gpu_g = CudaQwen3Moe::new(&m, cfg6, 64).unwrap();
        for (pos, tok) in [266u32, 265, 277, 277, 266, 265, 277, 277].iter().enumerate() {
            let lc = cpu3.forward_token(*tok, pos).unwrap().to_vec();
            let lg = gpu_g.forward_token(*tok, pos).unwrap();
            let ac = crate::sample::argmax(&lc);
            let ag = crate::sample::argmax(&lg);
            eprintln!("graph pos{pos} tok{tok} cpu_top={ac} gpu_top={ag}");
            assert_eq!(ac, ag, "graph pos {pos} cpu {ac} gpu {ag}");
            let md = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(md < 0.25, "graph pos {pos} maxdiff {md} (tiny-fixture band)");
        }
        unsafe { std::env::remove_var("SQUEEZE_MOE_GRAPHS") };
    }
}
