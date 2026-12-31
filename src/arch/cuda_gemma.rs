//! CUDA (SM86) gemma2/gemma3 forward: same equations as arch::gemma CPU path.
//! Weights uploaded once at construction; activations/KV resident on GPU;
//! one host sync per token (logits dtoh) — same stream discipline as CUDA Qwen2.

use crate::arch::cuda_common::{bf16act_enabled, CudaCommon, GraphHandle, Res, BLOCK};
use crate::config::ArchConfig;
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaSlice, PushKernelArg};

type LayerIdx = crate::config::LayerTensors;

pub struct CudaGemma {
    cfg: ArchConfig,
    layers: Vec<LayerIdx>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    common: CudaCommon,
    kv_cap: usize,
    freqs_main_dev: CudaSlice<f32>,
    freqs_swa_dev: Option<CudaSlice<f32>>,
    attn_main: f32,
    attn_swa: f32,
    attn_scale: f32,
    attn_softcap: f32,
    final_softcap: f32,
    // GPU buffers
    x: CudaSlice<f32>, h: CudaSlice<f32>, tmp: CudaSlice<f32>,
    q: CudaSlice<f32>, k: CudaSlice<f32>, v: CudaSlice<f32>, attn: CudaSlice<f32>,
    gate: CudaSlice<f32>, up: CudaSlice<f32>, mid: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    // GPU Q8_0 KV: [layer][pos][kv_dim] i8 codes + f32 scales [layer][pos][kv_dim/32]
    kv_k_codes: CudaSlice<i8>, kv_k_scales: CudaSlice<f32>,
    kv_v_codes: CudaSlice<i8>, kv_v_scales: CudaSlice<f32>,
    part_acc: CudaSlice<f32>, part_m: CudaSlice<f32>, part_l: CudaSlice<f32>,
    // CUDA-graph decode state (ported from CudaQwen2). dev_state[0]=token_id,
    // dev_state[1]=pos, updated per replay (one 8-byte async htod on the decode
    // stream, before launch). Single graph covers [0, kv_cap): after the
    // device-side token/pos transforms no launch geometry depends on pos.
    // Captured lazily (token1 eager, token2 graph-kernels eager, token3+
    // replay); any failure disables graphs permanently for this instance.
    dev_state: CudaSlice<i32>,
    graph: GraphHandle,
    graph_stage: u8, // 0=warm token 1 (eager) next, 1=warm token 2 (graph kernels eager) next, 2=capture attempted
    graphs_enabled: bool,
}

impl CudaGemma {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "gemma2" && cfg.arch != "gemma3" {
            return Err(format!("cuda gemma module: unsupported arch {}", cfg.arch));
        }
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = crate::arch::cuda_common::new_stream(&ctx)?;
        let module = crate::arch::cuda_common::load_kernel_module(&ctx)?;
        let fns = crate::arch::cuda_common::load_fns(&module, &[
            "gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
            "add_inplace_kernel", "silu_mul_kernel", "gelu_mul_kernel", "mul_scalar_kernel", "copy_f32_kernel", "rope_kernel",
            "attn_kernel_q8", "attn_batched_kernel_q8", "attn_fa2_kernel_q8_128", "attn_fa2_kernel_q8_256", "attn_split_kernel_q8_128", "attn_split_kernel_q8_256", "attn_split_combine_kernel", "attn_kernel_q8s128", "quantize_q8_batched_kernel", "quantize_q8_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel",
            "rmsnorm_batched_kernel", "rmsnorm_batched_bf16_kernel", "gelu_mul_bf16_kernel", "attn_fa2_bf16_kernel_q8_128", "attn_fa2_bf16_kernel_q8_256", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128", "gemm_mma_128x128", "add_bias_batched_kernel", "qknorm_kernel", "gemv_q4k_int8_kernel",
            "rope_batched_kernel", "copy_rows_dequant_kernel",
            "copy_dequant_token_graph_kernel", "rope_kernel_graph",
            "quantize_q8_kv_graph_kernel", "attn_kernel_q8_graph", "attn_kernel_q8s128_graph"])?;
        // upload all weights once
        let nl0 = cfg.block_count as usize;
        let tensors_dev = crate::arch::cuda_common::upload_tensors(&stream, m, &(0..nl0), nl0)?;
        let common = CudaCommon::new(stream.clone(), module, fns, tensors_dev,
            m.tensors().iter().map(|t| t.ty).collect(),
            cfg.norm_rms_eps as f32, ("gemm_mma_bf16x_64x128", 64, 128))?;
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name)
                .ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let layers = crate::config::resolve_layers(m, cfg.block_count)?;
        for (i, l) in layers.iter().enumerate() {
            if l.attn_post_norm.is_none() || l.ffn_post_norm.is_none() {
                return Err(format!("cuda gemma layer {i}: missing post-norm tensors"));
            }
        }
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let kv_dim = (cfg.head_count_kv * cfg.head_dim()) as usize;
        let q_dim = cfg.head_count as usize * cfg.head_dim() as usize;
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
        let is_27b = (cfg.arch == "gemma3" && cfg.block_count == 62)
            || (cfg.arch == "gemma2" && cfg.block_count == 46);
        let attn_scale = if is_27b {
            1.0 / (cfg.embedding_length as f32 / cfg.head_count.max(1) as f32).sqrt()
        } else {
            1.0 / (cfg.head_dim() as f32).sqrt()
        };
        let attn_softcap = cfg.attn_logit_softcap.map(|v| v as f32).unwrap_or(0.0);
        let final_softcap = cfg.final_logit_softcap.map(|v| v as f32).unwrap_or(0.0);
        let alloc_stream = stream.clone();
        let alloc = |n: usize| alloc_stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let n_heads = cfg.head_count as usize;
        let hd_n = cfg.head_dim() as usize;
        Ok(CudaGemma {
            cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            common, kv_cap, freqs_main_dev, freqs_swa_dev, attn_main, attn_swa, attn_scale, attn_softcap, final_softcap,
            x: alloc(embd)?, h: alloc(embd)?, tmp: alloc(embd)?,
            q: alloc(q_dim)?, k: alloc(kv_dim)?, v: alloc(kv_dim)?, attn: alloc(q_dim)?,
            gate: alloc(ff)?, up: alloc(ff)?, mid: alloc(ff)?,
            logits: alloc(vocab)?,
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
            graphs_enabled: crate::arch::cuda_common::graphs_enabled_from_env(),
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn config(&self) -> &ArchConfig { &self.cfg }


    #[cfg(test)]
    pub fn test_rmsnorm(&self, x: &[f32], w: &[f32]) -> Result<Vec<f32>, String> {
        let xs = self.common.stream.clone_htod(x).map_err(|e| e.to_string())?;
        let ws = self.common.stream.clone_htod(w).map_err(|e| e.to_string())?;
        let out = self.common.stream.alloc_zeros::<f32>(x.len()).map_err(|e| e.to_string())?;
        let ty: i32 = 0;
        let ni = x.len() as i32;
        let eps: f32 = 1e-6;
        let f = self.common.fns.get("rmsnorm_kernel").unwrap();
        let mut b = self.common.stream.launch_builder(f);
        b.arg(&xs); b.arg(&ws); b.arg(&ty); b.arg(&out); b.arg(&ni); b.arg(&eps);
        unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (1, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }
            .map_err(|e| e.to_string())?;
        self.common.stream.clone_dtoh(&out).map_err(|e| e.to_string())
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


    /// Logits dtoh + host-side final softcap (stays outside any graph, in
    /// every path: replay, warmup, and eager fallback alike).
    fn finish_logits(&mut self) -> Res<Vec<f32>> {
        let mut logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        if self.final_softcap > 0.0 {
            let sc = self.final_softcap;
            for l in logits.iter_mut() { *l = sc * (*l / sc).tanh(); }
        }
        Ok(logits)
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<Vec<f32>> {
        if pos >= self.kv_cap { return Err("kv cap exceeded".into()); }
        let split_active = pos >= 4096 && matches!(self.cfg.head_dim(), 128 | 256)
            && std::env::var_os("SQUEEZE_NO_SPLITKV").is_none();
        if self.graphs_enabled && !split_active {
            if self.graph.0.is_some() {
                // Replay: update device token/pos, launch; logits dtoh +
                // final softcap stay outside the graph (one sync per token).
                crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos)?;
                let g = self.graph.0.as_ref().unwrap();
                if let Err(e) = g.launch() {
                    eprintln!("squeeze: cuda graph launch failed ({e}); falling back to eager");
                    self.graph.0 = None;
                    self.graphs_enabled = false;
                } else {
                    return self.finish_logits();
                }
            } else if self.graph_stage == 0 {
                // Warm token 1: execute the classic eager kernels once so every
                // kernel in the module is loaded before any capture attempt.
                self.forward_token_launch(token_id, pos, false)?;
                let logits = self.finish_logits()?;
                self.graph_stage = 1;
                return Ok(logits);
            } else if self.graph_stage == 1 {
                // Warm token 2: execute the graph-kernel variants eagerly (this
                // is the token's real execution, not extra work), then capture
                // the same launch sequence record-only for replay from token 3.
                crate::arch::cuda_common::update_dev_state(&self.common.stream, &mut self.dev_state, token_id, pos)?;
                self.forward_token_launch(token_id, pos, true)?;
                let logits = self.finish_logits()?;
                self.try_capture_graph(token_id, pos);
                self.graph_stage = 2;
                return Ok(logits);
            }
        }
        self.forward_token_launch(token_id, pos, false)?;
        self.finish_logits()
    }

    /// All decode launches, no dtoh. `graph_mode` selects the variants whose
    /// token/pos inputs live in device memory (capture-safe); the classic
    /// variants bake host values into launches and are used eagerly.
    /// Gemma launches with no token/pos dependence (embedding mul_scalar,
    /// post-norm rmsnorms, gelu_mul, attn_scale/attn_softcap by-value model
    /// constants) run identically in both modes.
    fn forward_token_launch(&mut self, token_id: u32, pos: usize, graph_mode: bool) -> Res<()> {
        if pos >= self.kv_cap { return Err("kv cap exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let q_dim = heads * hd;
        let group = (heads / kv_heads.max(1)) as i32;
        let eps = self.cfg.norm_rms_eps as f32;
        let _ = eps;
        // embedding (scaled by sqrt(embd), Gemma-style)
        {
            let ty = self.common.ty_of(self.tok_embd) as i32;
            let rb = self.common.row_bytes(self.tok_embd, embd);
            let cols_i = embd as i32;
            let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
            if graph_mode {
                // Row offset computed in-kernel from the device token buffer:
                // the launch pointer (whole embedding table) is capture-constant.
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
            // Embedding scale: pointer/scalar-constant in both modes.
            let emb_scale = (embd as f32).sqrt();
            let ni = embd as i32;
            crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut self.x, &emb_scale, &ni]);
            if !graph_mode && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let xh: Vec<f32> = self.common.stream.clone_dtoh(&self.x).map_err(|e| e.to_string())?;
                let ms: f32 = xh.iter().map(|v| v * v).sum::<f32>() / xh.len() as f32;
                eprintln!("emb tok={token_id} x[0..4]={:?} x[32..36]={:?} x[100..104]={:?} ms={ms}", &xh[..4], &xh[32..36], &xh[100..104]);
            }
        }
        for li in 0..self.layers.len() {
            // need owned layer copy (Copy)
            let (l_attn_norm, l_q, l_qb, l_k, l_kb, l_v, l_vb, l_out, l_fn, l_gate, l_up, l_down, l_qn, l_kn, l_apn, l_fpn) = {
                let l = self.layers[li];
                (l.attn_norm, l.attn_q, l.attn_q_b, l.attn_k, l.attn_k_b, l.attn_v, l.attn_v_b,
                 l.attn_out, l.ffn_norm, l.ffn_gate, l.ffn_up, l.ffn_down, l.attn_q_norm, l.attn_k_norm,
                 l.attn_post_norm.unwrap(), l.ffn_post_norm.unwrap())
            };
            self.common.rmsnorm(&self.x, l_attn_norm, &self.h, embd)?;
            self.common.gemv(l_q, &self.h, &self.q, q_dim, embd)?;
            if !graph_mode && li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let hh: Vec<f32> = self.common.stream.clone_dtoh(&self.h).map_err(|e| e.to_string())?;
                let qq: Vec<f32> = self.common.stream.clone_dtoh(&self.q).map_err(|e| e.to_string())?;
                eprintln!("L0 h[0..4]={:?} q[0..4]={:?}", &hh[..4], &qq[..4]);
            }
            self.common.bias(l_qb, &self.q, q_dim)?;
            self.common.gemv(l_k, &self.h, &self.k, kv_dim, embd)?;
            self.common.bias(l_kb, &self.k, kv_dim)?;
            self.common.gemv(l_v, &self.h, &self.v, kv_dim, embd)?;
            self.common.bias(l_vb, &self.v, kv_dim)?;
            self.common.qknorm(l_qn, &self.q, heads, hd, q_dim, 1)?;
            self.common.qknorm(l_kn, &self.k, kv_heads, hd, kv_dim, 1)?;
            // rope q,k
            {
                let use_swa = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
                let freqs_dev: &CudaSlice<f32> = if use_swa { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev };
                let attn_f = if use_swa { self.attn_swa } else { self.attn_main };
                let (h_i, pos_i, hd_i) = (heads as i32, pos as i32, hd as i32);
                let pairs = (heads * hd / 2) as u32;
                if graph_mode {
                    let pos_view = self.dev_state.slice(1..2);
                    crate::launch!(self.common, "rope_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.q, &h_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                    let (kh_i, pairs_k) = (kv_heads as i32, (kv_heads * hd / 2) as u32);
                    crate::launch!(self.common, "rope_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.k, &kh_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                } else {
                    crate::launch!(self.common, "rope_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut self.q, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                    let (kh_i, pairs_k) = (kv_heads as i32, (kv_heads * hd / 2) as u32);
                    crate::launch!(self.common, "rope_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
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
            // attention: grid (heads), KV pointers sliced to this layer
            {
                let (pos_i, hd_i, kvd_i, cap_i) = (pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32);
                let scale = self.attn_scale;
                let softcap = self.attn_softcap;
                let loff = li * self.kv_cap * kv_dim;
                let soff = li * self.kv_cap * (kv_dim / 32);
                let kk = self.kv_k_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let ks = self.kv_k_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let vv = self.kv_v_codes.slice(loff..loff + self.kv_cap * kv_dim);
                let vs = self.kv_v_scales.slice(soff..soff + self.kv_cap * (kv_dim / 32));
                let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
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
                             &pos_i2, &start0, &splits_i, &hd_i, &group, &kvd_i, &scale, &swin, &softcap]);
                    crate::launch!(self.common, "attn_split_combine_kernel", (heads as u32, 1, 1), 128, 0,
                            [&self.part_acc, &self.part_m, &self.part_l, &mut self.attn, &hd_i, &splits_i]);
                } else if graph_mode {
                    // scale/softcap are per-model constants (capture-safe by-value).
                    let pos_view = self.dev_state.slice(1..2);
                    let aname = if hd == 128 { "attn_kernel_q8s128_graph" } else { "attn_kernel_q8_graph" };
                    crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                             &pos_view, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap]);
                } else {
                    let aname = if hd == 128 { "attn_kernel_q8s128" } else { "attn_kernel_q8" };
                    crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &kk, &ks, &vv, &vs, &mut self.attn,
                             &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap]);
                }
            }
            self.common.gemv(l_out, &self.attn, &self.tmp, embd, q_dim)?;
            self.common.rmsnorm(&self.tmp, l_apn, &self.h, embd)?;
            self.common.add_inplace(&self.x, &self.h, embd)?;
            self.common.rmsnorm(&self.x, l_fn, &self.h, embd)?;
            self.common.gemv(l_gate, &self.h, &self.gate, ff, embd)?;
            self.common.gemv(l_up, &self.h, &self.up, ff, embd)?;
            {
                let ni = ff as i32;
                let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "gelu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.gate, &self.up, &mut self.mid, &ni]);
            }
            self.common.gemv(l_down, &self.mid, &self.tmp, embd, ff)?;
            self.common.rmsnorm(&self.tmp, l_fpn, &self.h, embd)?;
            self.common.add_inplace(&self.x, &self.h, embd)?;
            if !graph_mode && li < 3 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                let xx: Vec<f32> = self.common.stream.clone_dtoh(&self.x).map_err(|e| e.to_string())?;
                eprintln!("GPU L{li} x[0..4]={:?}", &xx[..4]);
            }
        }
        self.common.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.common.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.common.bias(self.output_bias, &self.logits, self.vocab)?;
        Ok(())
    }

    /// Batched prefill over all prompt tokens; returns last-token logits.
    pub fn forward_prompt_cuda(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_cuda_inner(ids, start_pos, false, &[])
    }
    pub fn forward_prompt_cuda_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_cuda_inner(ids, start_pos, true, &[])
    }
    /// Multimodal prefill (vision hardening): override rows replace token
    /// embeddings verbatim (no sqrt(embd) scale), mirroring the CPU Gemma
    /// path and llama.cpp's build_inp_embd bypass. Implemented as extra
    /// copy_rows_dequant launches over the scaled embedding buffer — no
    /// new kernel needed (ty=0 f32 rows from an uploaded override table).
    pub fn forward_prompt_cuda_embd(&mut self, ids: &[u32], start_pos: usize,
                                    overrides: &[(usize, &[f32])]) -> Res<Vec<f32>> {
        self.forward_prompt_cuda_inner(ids, start_pos, false, overrides)
    }
    fn forward_prompt_cuda_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool,
                                 embd_overrides: &[(usize, &[f32])]) -> Res<Vec<f32>> {
        let t_count = ids.len();
        if t_count == 0 { return Err("empty prompt".into()); }
        if start_pos + t_count > self.kv_cap { return Err("kv cap exceeded".into()); }
        for w in embd_overrides.windows(2) {
            if w[0].0 >= w[1].0 { return Err("image embedding overrides not strictly increasing".into()); }
        }
        if let Some(&(last, _)) = embd_overrides.last() {
            if last >= t_count { return Err("image embedding override index out of prompt".into()); }
        }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        let q_dim = heads * hd;
        let eps = self.cfg.norm_rms_eps as f32;
        let alloc = |n: usize| self.common.stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut qbuf = alloc(t_count * q_dim)?;
        let mut kbuf = alloc(t_count * kv_dim)?;
        let vbuf = alloc(t_count * kv_dim)?;
        let mut abuf = alloc(t_count * q_dim)?;
        let mut pbuf = alloc(t_count * embd)?;
        let gbuf = alloc(t_count * ff)?;
        let ubuf = alloc(t_count * ff)?;
        let mut mbuf = alloc(t_count * ff)?;
        // Producer-fused bf16 activations (transferred from CudaQwen2):
        // norms/gelu/FA2 write bf16 directly; post-norms stay f32 (they
        // feed residual adds, not GEMMs).
        let bf16act = bf16act_enabled();
        let alloc16 = |n: usize| self.common.stream.alloc_zeros::<u16>(n).map_err(|e| e.to_string());
        let mut hbf16 = if bf16act { alloc16(t_count * embd)? } else { alloc16(0)? };
        let mut abf16 = if bf16act { alloc16(t_count * q_dim)? } else { alloc16(0)? };
        let mut mbf16 = if bf16act { alloc16(t_count * ff)? } else { alloc16(0)? };
        let fa2_ok = (hd == 128 || hd == 256) && std::env::var_os("SQUEEZE_NO_FA2").is_none();
        let fa2_bf16 = bf16act && fa2_ok;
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
            let emb_scale = (embd as f32).sqrt();
            let total_i = total as i32;
            crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut xbuf, &emb_scale, &total_i]);
        }
        // Multimodal overrides: overwrite span rows with projector rows
        // (unscaled). Runs of consecutive positions upload as one table.
        if !embd_overrides.is_empty() {
            let mut runs: Vec<(usize, usize)> = Vec::new(); // (start, end_exclusive)
            for &(pos, row) in embd_overrides {
                if row.len() != embd {
                    return Err(format!("image embedding row {pos}: {} dims, want {embd}", row.len()));
                }
                match runs.last_mut() {
                    Some(last) if last.1 == pos => last.1 = pos + 1,
                    _ => runs.push((pos, pos + 1)),
                }
            }
            for (a, b) in runs {
                let mut rows: Vec<f32> = Vec::with_capacity((b - a) * embd);
                for &(pos, row) in embd_overrides.iter().filter(|&&(p, _)| p >= a && p < b) {
                    rows.extend_from_slice(row);
                }
                let rows_dev = self.common.stream.clone_htod(&rows[..]).map_err(|e| e.to_string())?;
                let idx: Vec<i32> = (0..(b - a) as i32).collect();
                let idx_dev = self.common.stream.clone_htod(&idx[..]).map_err(|e| e.to_string())?;
                let ty0 = 0i32;
                let rb = (embd * 4) as i32;
                let (t_i, cols_i) = ((b - a) as i32, embd as i32);
                let grid = ((((b - a) * embd) as u32) + BLOCK - 1) / BLOCK;
                let mut dst = xbuf.slice_mut(a * embd..b * embd);
                crate::launch!(self.common, "copy_rows_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&rows_dev, &idx_dev, &mut dst, &ty0, &rb, &t_i, &cols_i]);
            }
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            let use_swa_rope = self.cfg.rope_freq_base_swa.is_some() && self.cfg.is_swa(li);
            let attn_f = if use_swa_rope { self.attn_swa } else { self.attn_main };
            // rmsnorm batched x -> h (bf16 directly when fused path is on)
            {
                let ty = self.common.ty_of(l.attn_norm) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                if bf16act {
                    crate::launch!(self.common, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.attn_norm], &ty, &mut hbf16, &ni, &eps, &stride]);
                } else {
                    crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.attn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
                }
            }
            if bf16act {
                self.common.gemm_batched_bf16(l.attn_q, &hbf16, &qbuf, q_dim, embd, t_count)?;
                self.common.gemm_batched_bf16(l.attn_k, &hbf16, &kbuf, kv_dim, embd, t_count)?;
                self.common.gemm_batched_bf16(l.attn_v, &hbf16, &vbuf, kv_dim, embd, t_count)?;
            } else {
                self.common.gemm_batched(l.attn_q, &hbuf, &qbuf, q_dim, embd, t_count)?;
                self.common.gemm_batched(l.attn_k, &hbuf, &kbuf, kv_dim, embd, t_count)?;
                self.common.gemm_batched(l.attn_v, &hbuf, &vbuf, kv_dim, embd, t_count)?;
            }
            self.common.bias_batched(l.attn_q_b, &qbuf, q_dim, t_count)?;
            self.common.bias_batched(l.attn_k_b, &kbuf, kv_dim, t_count)?;
            self.common.bias_batched(l.attn_v_b, &vbuf, kv_dim, t_count)?;
            self.common.qknorm(l.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
            self.common.qknorm(l.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
            // rope batched q,k
            {
                let (h_i, hd_i, pos_i, stride_q) = (heads as i32, hd as i32, start_pos as i32, q_dim as i32);
                let pairs = (t_count * heads * hd / 2) as u32;
                let pairs_i = pairs as i32;
                crate::launch!(self.common, "rope_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                        [&mut qbuf, &h_i, &hd_i, &pos_i, if use_swa_rope { self.freqs_swa_dev.as_ref().unwrap() } else { &self.freqs_main_dev }, &attn_f, &stride_q, &pairs_i]);
                let (kh_i, stride_k) = (kv_heads as i32, kv_dim as i32);
                let pairs_k = (t_count * kv_heads * hd / 2) as u32;
                let pairs_k_i = pairs_k as i32;
                crate::launch!(self.common, "rope_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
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
                crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                        [&kbuf, &mut kd, &mut ks, &t_i, &kvd_i]);
                let mut vd = self.kv_v_codes.slice_mut(loff..loff + t_count * kv_dim);
                let mut vs = self.kv_v_scales.slice_mut(soff..soff + t_count * (kv_dim / 32));
                crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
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
                    (start_pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32, q_dim as i32);
                let scale = self.attn_scale;
                let softcap = self.attn_softcap;
                // Batched (prefill) attention: FA2 query-blocked kernel for
                // hd 128/256; direct kernel fallback for other head dims.
                let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                if fa2_ok {
                    let t_i = t_count as i32;
                    let grid_y = ((t_count as u32) + 15) / 16;
                    if fa2_bf16 {
                        let fa2name = if hd == 128 { "attn_fa2_bf16_kernel_q8_128" } else { "attn_fa2_bf16_kernel_q8_256" };
                        crate::launch!(self.common, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abf16, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap, &swin, &embd_i]);
                    } else {
                        let fa2name = if hd == 128 { "attn_fa2_kernel_q8_128" } else { "attn_fa2_kernel_q8_256" };
                        crate::launch!(self.common, fa2name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap, &swin, &embd_i]);
                    }
                } else {
                    crate::launch!(self.common, "attn_batched_kernel_q8", (heads as u32, t_count as u32, 1), 128, 0,
                            [&qbuf, &kk, &ks, &vv, &vs, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &embd_i, &swin, &softcap]);
                }
            }
            if fa2_bf16 {
                self.common.gemm_batched_bf16(l.attn_out, &abf16, &hbuf, embd, q_dim, t_count)?;
            } else {
                self.common.gemm_batched(l.attn_out, &abuf, &hbuf, embd, q_dim, t_count)?;
            }
            {
                let ty = self.common.ty_of(l.attn_post_norm.unwrap()) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&hbuf, &self.common.tensors_dev[l.attn_post_norm.unwrap()], &ty, &mut pbuf, &ni, &eps, &stride]);
            }
            self.common.add_inplace(&xbuf, &pbuf, t_count * embd)?;
            // ffn
            {
                let ty = self.common.ty_of(l.ffn_norm) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                if bf16act {
                    crate::launch!(self.common, "rmsnorm_batched_bf16_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.ffn_norm], &ty, &mut hbf16, &ni, &eps, &stride]);
                } else {
                    crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                            [&xbuf, &self.common.tensors_dev[l.ffn_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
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
                    crate::launch!(self.common, "gelu_mul_bf16_kernel", (grid, 1, 1), BLOCK, 0,
                            [&gbuf, &ubuf, &mut mbf16, &ni]);
                } else {
                    let grid = (((t_count * ff) as u32) + BLOCK - 1) / BLOCK;
                    crate::launch!(self.common, "gelu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                            [&gbuf, &ubuf, &mut mbuf, &ni]);
                }
            }
            if bf16act {
                self.common.gemm_batched_bf16(l.ffn_down, &mbf16, &hbuf, embd, ff, t_count)?;
            } else {
                self.common.gemm_batched(l.ffn_down, &mbuf, &hbuf, embd, ff, t_count)?;
            }
            {
                let ty = self.common.ty_of(l.ffn_post_norm.unwrap()) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&hbuf, &self.common.tensors_dev[l.ffn_post_norm.unwrap()], &ty, &mut pbuf, &ni, &eps, &stride]);
            }
            self.common.add_inplace(&xbuf, &pbuf, t_count * embd)?;
        }
        // final norm (all rows into h)
        {
            let ty = self.common.ty_of(self.output_norm) as i32;
            let ni = embd as i32;
            let stride = embd as i32;
            crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                    [&xbuf, &self.common.tensors_dev[self.output_norm], &ty, &mut hbuf, &ni, &eps, &stride]);
        }
        if all_logits {
            let all = self.common.stream.alloc_zeros::<f32>(t_count * self.vocab)
                .map_err(|e| e.to_string())?;
            self.common.gemm_batched(self.output, &hbuf, &all, self.vocab, embd, t_count)?;
            self.common.bias_batched(self.output_bias, &all, self.vocab, t_count)?;
            let mut all_cpu: Vec<f32> = self.common.stream.clone_dtoh(&all).map_err(|e| e.to_string())?;
            if self.final_softcap > 0.0 {
                let sc = self.final_softcap;
                for row in all_cpu.chunks_mut(self.vocab) {
                    for l in row.iter_mut() { *l = sc * (*l / sc).tanh(); }
                }
            }
            return Ok(all_cpu);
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
        let mut logits = self.common.stream.clone_dtoh(&self.logits).map_err(|e| e.to_string())?;
        if self.final_softcap > 0.0 {
            let sc = self.final_softcap;
            for l in logits.iter_mut() { *l = sc * (*l / sc).tanh(); }
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::LaunchConfig;
    #[test]
    #[ignore = "needs GPU + model file: run with --ignored"]
    fn gpu_matches_cpu_logits() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma3.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma3 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma3_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        eprintln!("fixture: {path} ({} tensors)", m.tensors().len());
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::gemma::Gemma::new(&m, cfg, 64).unwrap();
        let mut gpu = CudaGemma::new(&m, cfg2, 64).unwrap();
        for (pos, tok) in [1u32, 266, 315].iter().enumerate() {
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
        // batched prefill comparison on a fresh pair of models
        let cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::gemma::Gemma::new(&m, cfg3, 64).unwrap();
        let mut gpu2 = CudaGemma::new(&m, cfg4, 64).unwrap();
        let ids = [1u32, 266, 315, 268, 277];
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        let ac = crate::sample::argmax(&lc);
        let ag = crate::sample::argmax(&lg);
        let maxdiff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("prompt cpu_top={ac} gpu_top={ag} maxdiff={maxdiff} cpu_logit[ac]={} gpu_logit[ac]={}",
            lc[ac as usize], lg[ac as usize]);
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
        assert!(maxdiff < 0.25, "prompt maxdiff {maxdiff} (measured 0.052)");
    }
    #[test]
    #[ignore = "needs GPU: run with --ignored"]
    fn rmsnorm_gpu() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let module = crate::arch::cuda_common::load_kernel_module(&ctx).unwrap();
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
        unsafe { b.launch(cudarc::driver::LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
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
