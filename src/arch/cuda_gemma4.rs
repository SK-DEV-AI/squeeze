//! CUDA (SM86) gemma4 forward: same equations as arch::gemma4 CPU path.
//! Weights uploaded once at construction; activations/KV resident on GPU;
//! one host sync per token (logits dtoh) — same stream discipline as CUDA
//! gemma3. Per-layer-type head dims (SWA 256 / full 512) and shared-KV
//! layers (slots only for KV-owning layers) follow config.rs resolution.
//! hd=512 full layers: FA2 prefill (attn_fa2_*_q8_512, 64-row tiles) and
//! split-KV decode (attn_split_kernel_q8_512) since the 2026-12-28
//! follow-ups; direct generic kernels remain the fallback/non-graph path.
//! hd<=256 SWA layers use the existing FA2/split templates.

use crate::arch::cuda_common::{bf16act_enabled, CudaCommon, GraphHandle, Res, BLOCK};
use crate::config::{ArchConfig, Gemma4Globals, Gemma4LayerTensors};
use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaSlice, PushKernelArg};

struct CudaKvSlot {
    codes_k: CudaSlice<i8>, scales_k: CudaSlice<f32>,
    codes_v: CudaSlice<i8>, scales_v: CudaSlice<f32>,
    kv_dim: usize,
}

pub struct CudaGemma4 {
    cfg: ArchConfig,
    layers: Vec<Gemma4LayerTensors>,
    globals: Gemma4Globals,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    common: CudaCommon,
    kv_cap: usize,
    freqs_swa_dev: Option<CudaSlice<f32>>,
    attn_swa: f32,
    freqs_full_dev: CudaSlice<f32>,
    rope_dim_full: usize,
    final_softcap: f32,
    slots: Vec<CudaKvSlot>,
    slot_of_layer: Vec<Option<usize>>,
    out_scale: Vec<f32>,
    ple_proj_norm_dev: CudaSlice<f32>,
    // GPU buffers (sized by max layer dims; sliced per layer)
    x: CudaSlice<f32>, h: CudaSlice<f32>, tmp: CudaSlice<f32>,
    q: CudaSlice<f32>, k: CudaSlice<f32>, v: CudaSlice<f32>, attn: CudaSlice<f32>,
    gate: CudaSlice<f32>, up: CudaSlice<f32>, mid: CudaSlice<f32>,
    ple_all: CudaSlice<f32>, ple_raw: CudaSlice<f32>, ple_gate: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    part_acc: CudaSlice<f32>, part_m: CudaSlice<f32>, part_l: CudaSlice<f32>,
    dev_state: CudaSlice<i32>,
    graph: GraphHandle,
    graph_stage: u8,
    graphs_enabled: bool,
    has_hd512: bool,
}

impl CudaGemma4 {
    pub fn new(m: &Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "gemma4" {
            return Err(format!("cuda gemma4 module: unsupported arch {}", cfg.arch));
        }
        if cfg.shared_kv_layers > 0 && cfg.kv_from_start() < 2 {
            return Err("gemma4: shared_kv_layers leaves < 2 KV-owning layers".into());
        }
        let (layers, globals) = crate::config::resolve_gemma4_layers(m, &cfg)?;
        let rope_dim_full = crate::config::gemma4_rope_dim_full(m, &cfg, &globals)?;
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let stream = crate::arch::cuda_common::new_stream(&ctx)?;
        let module = crate::arch::cuda_common::load_kernel_module(&ctx)?;
        let fns = crate::arch::cuda_common::load_fns(&module, &[
            "gemv_kernel", "copy_dequant_kernel", "rmsnorm_kernel", "add_bias_kernel",
            "add_inplace_kernel", "gelu_mul_kernel", "gelu_kernel", "mul_kernel", "mul_gather_kernel", "vnorm_kernel", "mul_scalar_kernel", "copy_f32_kernel", "rope_kernel",
            "attn_kernel_q8", "attn_kernel_q8g", "attn_kernel_q8g_graph", "attn_batched_kernel_q8", "attn_batched_kernel_q8g", "attn_fa2_kernel_q8_256", "attn_split_kernel_q8_256", "attn_split_combine_kernel", "quantize_q8_batched_kernel", "quantize_q8_kernel", "gemv_int8_kernel", "gemv_q6k_int8_kernel", "attn_split_kernel_q8_512", "attn_split_combine512_kernel",
            "rmsnorm_batched_kernel", "rmsnorm_batched_bf16_kernel", "gelu_mul_bf16_kernel", "attn_fa2_bf16_kernel_q8_256", "f32_to_bf16_kernel", "gemm_mma_bf16x_64x128", "gemm_tiled_kernel", "gemm_mma_kernel", "gemm_mma_128x64", "gemm_mma_64x128", "gemm_mma_128x128", "add_bias_batched_kernel", "qknorm_kernel", "gemv_q4k_int8_kernel", "attn_fa2_kernel_q8_512", "attn_fa2_bf16_kernel_q8_512",
            "rope_batched_kernel", "copy_rows_dequant_kernel",
            "q35_rope_partial_kernel", "q35_rope_partial_batched_kernel", "q35_rope_partial_kernel_graph",
            "copy_dequant_token_graph_kernel", "rope_kernel_graph",
            "quantize_q8_kv_graph_kernel", "attn_kernel_q8_graph"])?;
        // (final-pass A2: removed never-launched loads — silu_mul_kernel,
        // attn_fa2{,_bf16}_kernel_q8_128, attn_split_kernel_q8_128,
        // attn_kernel_q8s128{,_graph}; grep-verified zero launch sites
        // in this module. Kernels remain in the cubin for other modules.)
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
        let embd = cfg.embedding_length as usize;
        let nl = cfg.block_count as usize;
        let heads = cfg.head_count as usize;
        let kv_heads = cfg.head_count_kv as usize;
        let max_hd = (0..nl).map(|li| cfg.head_dim_for(li) as usize).max().unwrap_or(0);
        let has_hd512 = (0..nl).any(|li| cfg.head_dim_for(li) == 512);
        let ff_max = (0..nl).map(|li| cfg.ff_for(li) as usize).max().unwrap_or(0);
        let hd_swa = (0..nl).find(|&li| cfg.is_swa(li)).map(|li| cfg.head_dim_for(li) as usize).unwrap_or(0);
        // Effective SWA base mirrors CPU gemma4 (`swa_rope_base`) and the
        // llama.cpp hparams default (`rope_freq_base_train_swa = 10000.0f`,
        // llama-hparams.h:173): metadata rope.freq_base_swa overrides when
        // present. Building freqs whenever SWA layers exist keeps the
        // invariant behind the SWA unwrap() launch sites below (audit F3:
        // previously a missing key left None and the first SWA layer
        // aborted the process under panic=abort).
        let (freqs_swa_dev, attn_swa) = if hd_swa > 0 {
            let base_swa = cfg.rope_freq_base_swa.unwrap_or(10_000.0);
            let (fs, a) = cfg.rope_freqs(base_swa, hd_swa);
            (Some(stream.clone_htod(&fs[..]).map_err(|e| e.to_string())?), a)
        } else {
            (None, 1.0)
        };
        let full_inv: Vec<f32> = (0..rope_dim_full / 2)
            .map(|i| cfg.rope_freq_base.powf(-((2 * i) as f64) / rope_dim_full as f64) as f32)
            .collect();
        let freqs_full_dev = stream.clone_htod(&full_inv[..]).map_err(|e| e.to_string())?;
        let final_softcap = cfg.final_logit_softcap.map(|v| v as f32).unwrap_or(0.0);
        // KV slots (own-KV layers only)
        let mut slots = Vec::new();
        let mut slot_of_layer: Vec<Option<usize>> = Vec::with_capacity(nl);
        for li in 0..nl {
            if cfg.has_kv(li) {
                let kv_dim = kv_heads * cfg.head_dim_for(li) as usize;
                slot_of_layer.push(Some(slots.len()));
                slots.push(CudaKvSlot {
                    codes_k: stream.alloc_zeros::<i8>(kv_cap * kv_dim).map_err(|e| e.to_string())?,
                    scales_k: stream.alloc_zeros::<f32>(kv_cap * (kv_dim / 32)).map_err(|e| e.to_string())?,
                    codes_v: stream.alloc_zeros::<i8>(kv_cap * kv_dim).map_err(|e| e.to_string())?,
                    scales_v: stream.alloc_zeros::<f32>(kv_cap * (kv_dim / 32)).map_err(|e| e.to_string())?,
                    kv_dim,
                });
            } else {
                slot_of_layer.push(None);
            }
        }
        let mut out_scale = vec![1.0f32; nl];
        for (li, l) in layers.iter().enumerate() {
            if let Some(ti) = l.out_scale {
                let t = &m.tensors()[ti];
                let mut v = [0f32; 1];
                crate::quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v).map_err(|e| format!("layer_output_scale blk.{li}: {e}"))?;
                out_scale[li] = v[0];
            }
        }
        // PLE proj-norm weights pre-scaled by 1/sqrt(2), device-resident.
        let ple_dim = cfg.embd_per_layer as usize;
        let ple_proj_norm_dev = match globals.per_layer_proj_norm {
            Some(ti) => {
                let t = &m.tensors()[ti];
                let mut w = vec![0f32; ple_dim];
                crate::quant::dequant_row(t.ty, m.tensor_bytes(t), &mut w).map_err(|e| format!("per_layer_proj_norm: {e}"))?;
                let s = 1.0 / std::f32::consts::SQRT_2;
                for v in w.iter_mut() { *v *= s; }
                stream.clone_htod(&w[..]).map_err(|e| e.to_string())?
            }
            None => stream.alloc_zeros::<f32>(0).map_err(|e| e.to_string())?,
        };
        let alloc = |n: usize| stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        Ok(CudaGemma4 {
            cfg, layers, globals, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            common, kv_cap, freqs_swa_dev, attn_swa, freqs_full_dev, rope_dim_full, final_softcap,
            slots, slot_of_layer, out_scale, ple_proj_norm_dev,
            x: alloc(embd)?, h: alloc(embd)?, tmp: alloc(embd)?,
            q: alloc(heads * max_hd)?, k: alloc(kv_heads * max_hd)?, v: alloc(kv_heads * max_hd)?,
            attn: alloc(heads * max_hd)?,
            gate: alloc(ff_max)?, up: alloc(ff_max)?, mid: alloc(ff_max)?,
            ple_all: alloc(nl * ple_dim)?, ple_raw: alloc(nl * ple_dim)?, ple_gate: alloc(ple_dim)?,
            logits: alloc(vocab)?,
            part_acc: alloc(heads * 16 * max_hd)?,
            part_m: alloc(heads * 16)?,
            part_l: alloc(heads * 16)?,
            dev_state: stream.alloc_zeros::<i32>(2).map_err(|e| e.to_string())?,
            graph: GraphHandle(None),
            graph_stage: 0,
            graphs_enabled: crate::arch::cuda_common::graphs_enabled_from_env(),
            has_hd512,
        })
    }

    pub fn vocab(&self) -> usize { self.vocab }
    pub fn config(&self) -> &ArchConfig { &self.cfg }

    fn try_capture_graph(&mut self, token_id: u32, pos: usize) {
        // Shared helper + take-out wrapper (see cuda_common::capture_graph:
        // dev_state stays the real slice — captured kernels bake its pointer).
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
        // Split-KV bypasses graphs above the threshold (mirrors CudaQwen2):
        // the captured graph bakes the direct kernels, so replay would
        // never reach the split path.
        let split_active = pos >= 4096 && self.has_hd512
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
                self.forward_token_launch(token_id, pos, false)?;
                let logits = self.finish_logits()?;
                self.graph_stage = 1;
                return Ok(logits);
            } else if self.graph_stage == 1 {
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

    /// PLE assembly for one token (decode): fills ple_all[il*ple_dim..].
    /// x must hold the scaled token embedding on device.
    fn ple_assemble_decode(&mut self, token_id: u32, graph_mode: bool) -> Res<()> {
        let cfg = &self.cfg;
        let embd = cfg.embedding_length as usize;
        let nl = cfg.block_count as usize;
        let ple_dim = cfg.embd_per_layer as usize;
        if ple_dim == 0 { return Ok(()); }
        let proj_ti = self.globals.per_layer_model_proj.unwrap();
        self.common.gemv(proj_ti, &self.x, &self.ple_all, nl * ple_dim, embd)?;
        // raw token-identity rows
        {
            let ti = self.globals.per_layer_tok_embd.unwrap();
            let ty = self.common.ty_of(ti) as i32;
            let rb = self.common.row_bytes(ti, nl * ple_dim);
            let cols_i = (nl * ple_dim) as i32;
            let grid = (((nl * ple_dim) as u32) + BLOCK - 1) / BLOCK;
            if graph_mode {
                let tok_view = self.dev_state.slice(0..1);
                let rb_i = rb as i32;
                crate::launch!(self.common, "copy_dequant_token_graph_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.common.tensors_dev[ti], &tok_view, &mut self.ple_raw, &ty, &cols_i, &rb_i]);
            } else {
                let row = self.common.tensors_dev[ti].slice(token_id as usize * rb..(token_id as usize + 1) * rb);
                crate::launch!(self.common, "copy_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                        [&row, &mut self.ple_raw, &ty, &cols_i]);
            }
            let raw_scale = (ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            let ni = (nl * ple_dim) as i32;
            crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut self.ple_raw, &raw_scale, &ni]);
        }
        // per-layer segment RMSNorm (eps' = eps * embd) in place, then add raw
        let proj_eps = self.cfg.norm_rms_eps as f32 * embd as f32;
        let ni = ple_dim as i32;
        let ty0: i32 = 0;
        for il in 0..nl {
            let seg = self.ple_all.slice(il * ple_dim..(il + 1) * ple_dim);
            let mut tmpv = self.tmp.slice_mut(..ple_dim);
            crate::launch!(self.common, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                    [&seg, &self.ple_proj_norm_dev, &ty0, &mut tmpv, &ni, &proj_eps]);
            let tmpv_ro = self.tmp.slice(..ple_dim);
            let mut dst = self.ple_all.slice_mut(il * ple_dim..(il + 1) * ple_dim);
            let grid = ((ple_dim as u32) + BLOCK - 1) / BLOCK;
            crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&tmpv_ro, &mut dst, &ni]);
        }
        self.common.add_inplace(&self.ple_all, &self.ple_raw, nl * ple_dim)?;
        Ok(())
    }

    fn forward_token_launch(&mut self, token_id: u32, pos: usize, graph_mode: bool) -> Res<()> {
        if pos >= self.kv_cap { return Err("kv cap exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let nl = self.cfg.block_count as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        let ple_dim = self.cfg.embd_per_layer as usize;
        // embedding (scaled by sqrt(embd))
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
            let emb_scale = (embd as f32).sqrt();
            let ni = embd as i32;
            crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut self.x, &emb_scale, &ni]);
        }
        self.ple_assemble_decode(token_id, graph_mode)?;
        for li in 0..nl {
            let l = self.layers[li];
            let hd = self.cfg.head_dim_for(li) as usize;
            let q_dim = heads * hd;
            let kv_dim = kv_heads * hd;
            let ff = self.cfg.ff_for(li) as usize;
            let is_swa = self.cfg.is_swa(li);
            self.common.rmsnorm(&self.x, l.attn_norm, &self.h, embd)?;
            self.common.gemv(l.attn_q, &self.h, &self.q, q_dim, embd)?;
            self.common.qknorm(l.attn_q_norm, &self.q, heads, hd, q_dim, 1)?;
            // rope Q
            {
                let (h_i, hd_i) = (heads as i32, hd as i32);
                if is_swa {
                    let freqs_dev = self.freqs_swa_dev.as_ref().unwrap();
                    let attn_f = self.attn_swa;
                    let pairs = (heads * hd / 2) as u32;
                    if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        crate::launch!(self.common, "rope_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                    } else {
                        let pos_i = pos as i32;
                        crate::launch!(self.common, "rope_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                    }
                } else {
                    let nr_i = self.rope_dim_full as i32;
                    let pairs = (heads * self.rope_dim_full / 2) as u32;
                    if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        crate::launch!(self.common, "q35_rope_partial_kernel_graph", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i, &nr_i, &pos_view, &self.freqs_full_dev, &1.0f32]);
                    } else {
                        let pos_i = pos as i32;
                        crate::launch!(self.common, "q35_rope_partial_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut self.q, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_full_dev, &1.0f32]);
                    }
                }
            }
            let slot_idx = self.slot_of_layer[self.cfg.kv_source(li)].unwrap();
            if self.cfg.has_kv(li) {
                self.common.gemv(l.attn_k.unwrap(), &self.h, &self.k, kv_dim, embd)?;
                self.common.qknorm(l.attn_k_norm, &self.k, kv_heads, hd, kv_dim, 1)?;
                {
                    let (kh_i, hd_i) = (kv_heads as i32, hd as i32);
                    if is_swa {
                        let freqs_dev = self.freqs_swa_dev.as_ref().unwrap();
                        let attn_f = self.attn_swa;
                        let pairs_k = (kv_heads * hd / 2) as u32;
                        if graph_mode {
                            let pos_view = self.dev_state.slice(1..2);
                            crate::launch!(self.common, "rope_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                    [&mut self.k, &kh_i, &hd_i, &pos_view, freqs_dev, &attn_f]);
                        } else {
                            let pos_i = pos as i32;
                            crate::launch!(self.common, "rope_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                    [&mut self.k, &kh_i, &hd_i, &pos_i, freqs_dev, &attn_f]);
                        }
                    } else {
                        let nr_i = self.rope_dim_full as i32;
                        let pairs_k = (kv_heads * self.rope_dim_full / 2) as u32;
                        if graph_mode {
                            let pos_view = self.dev_state.slice(1..2);
                            crate::launch!(self.common, "q35_rope_partial_kernel_graph", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                    [&mut self.k, &kh_i, &hd_i, &nr_i, &pos_view, &self.freqs_full_dev, &1.0f32]);
                        } else {
                            let pos_i = pos as i32;
                            crate::launch!(self.common, "q35_rope_partial_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                    [&mut self.k, &kh_i, &hd_i, &nr_i, &pos_i, &self.freqs_full_dev, &1.0f32]);
                        }
                    }
                }
                self.common.gemv(l.attn_v.unwrap(), &self.h, &self.v, kv_dim, embd)?;
                {
                    let eps = self.cfg.norm_rms_eps as f32;
                    let (hd_i, kvd_i) = (hd as i32, kv_dim as i32);
                    crate::launch!(self.common, "vnorm_kernel", (kv_heads as u32, 1, 1), 128, 0,
                            [&mut self.v, &hd_i, &kvd_i, &eps]);
                }
                // KV store (own slot)
                {
                    let ni = kv_dim as i32;
                    let nps = (kv_dim / 32) as u32;
                    let slot = &mut self.slots[slot_idx];
                    if graph_mode {
                        let pos_view = self.dev_state.slice(1..2);
                        let co = 0i64;
                        let so = 0i64;
                        crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                                [&self.k, &slot.codes_k, &slot.scales_k, &co, &so, &pos_view, &ni]);
                        crate::launch!(self.common, "quantize_q8_kv_graph_kernel", (nps, 1, 1), 32, 0,
                                [&self.v, &slot.codes_v, &slot.scales_v, &co, &so, &pos_view, &ni]);
                    } else {
                        let off = pos * kv_dim;
                        let soff = pos * (kv_dim / 32);
                        let mut kd = slot.codes_k.slice_mut(off..off + kv_dim);
                        let mut ks = slot.scales_k.slice_mut(soff..soff + kv_dim / 32);
                        crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.k, &mut kd, &mut ks, &ni]);
                        let mut vd = slot.codes_v.slice_mut(off..off + kv_dim);
                        let mut vs = slot.scales_v.slice_mut(soff..soff + kv_dim / 32);
                        crate::launch!(self.common, "quantize_q8_kernel", (nps, 1, 1), 32, 0, [&self.v, &mut vd, &mut vs, &ni]);
                    }
                }
            }
            // attention over source slot (own or shared)
            {
                let (pos_i, hd_i, kvd_i, cap_i) = (pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32);
                let scale = 1.0f32;
                let softcap0 = 0.0f32;
                let slot = &self.slots[slot_idx];
                let swin = self.cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                let use_split = !graph_mode && pos >= 4096 && (hd == 256 || hd == 512)
                    && std::env::var_os("SQUEEZE_NO_SPLITKV").is_none();
                if use_split {
                    let start0 = match self.cfg.layer_window(li) {
                        Some(w) => (pos + 1).saturating_sub(w as usize),
                        None => 0,
                    } as i32;
                    let visible = pos as i32 - start0 + 1;
                    let splits = ((visible + 1023) / 1024).clamp(1, 16);
                    let pn = if hd == 512 { "attn_split_kernel_q8_512" } else { "attn_split_kernel_q8_256" };
                    let cn = if hd == 512 { "attn_split_combine512_kernel" } else { "attn_split_combine_kernel" };
                    let (pos_i2, splits_i) = (pos as i32, splits);
                    crate::launch!(self.common, pn, (heads as u32 * splits as u32, 1, 1), 128, 0,
                            [&self.q, &slot.codes_k, &slot.scales_k, &slot.codes_v, &slot.scales_v, &mut self.part_acc, &mut self.part_m, &mut self.part_l,
                             &pos_i2, &start0, &splits_i, &hd_i, &group, &kvd_i, &scale, &swin, &softcap0]);
                    crate::launch!(self.common, cn, (heads as u32, 1, 1), 128, 0,
                            [&self.part_acc, &self.part_m, &self.part_l, &mut self.attn, &hd_i, &splits_i]);
                } else if graph_mode {
                    let pos_view = self.dev_state.slice(1..2);
                    // staged s128 kernels are hd=128-only; gemma4 uses the
                    // direct graph kernel (g-variant for hd>256: the plain
                    // kernel's 2-accumulator V loop caps at hd<=256).
                    let aname = if hd > 256 { "attn_kernel_q8g_graph" } else { "attn_kernel_q8_graph" };
                    crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &slot.codes_k, &slot.scales_k, &slot.codes_v, &slot.scales_v, &mut self.attn,
                             &pos_view, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                } else {
                    let aname = if hd > 256 { "attn_kernel_q8g" } else { "attn_kernel_q8" };
                    crate::launch!(self.common, aname, (heads as u32, 1, 1), 128, 0,
                            [&self.q, &slot.codes_k, &slot.scales_k, &slot.codes_v, &slot.scales_v, &mut self.attn,
                             &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &swin, &softcap0]);
                }
            }
            self.common.gemv(l.attn_out, &self.attn, &self.tmp, embd, q_dim)?;
            self.common.rmsnorm(&self.tmp, l.attn_post_norm, &self.h, embd)?;
            self.common.add_inplace(&self.x, &self.h, embd)?;
            self.common.rmsnorm(&self.x, l.ffn_norm, &self.h, embd)?;
            self.common.gemv(l.ffn_gate, &self.h, &self.gate, ff, embd)?;
            self.common.gemv(l.ffn_up, &self.h, &self.up, ff, embd)?;
            {
                let ni = ff as i32;
                let grid = ((ff as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "gelu_mul_kernel", (grid, 1, 1), BLOCK, 0,
                        [&self.gate, &self.up, &mut self.mid, &ni]);
            }
            self.common.gemv(l.ffn_down, &self.mid, &self.tmp, embd, ff)?;
            self.common.rmsnorm(&self.tmp, l.ffn_post_norm, &self.h, embd)?;
            self.common.add_inplace(&self.x, &self.h, embd)?;
            // per-layer embedding residual
            if ple_dim > 0 {
                if let (Some(gti), Some(pti), Some(nti)) = (l.per_layer_inp_gate, l.per_layer_proj, l.per_layer_post_norm) {
                    self.common.gemv(gti, &self.x, &self.ple_gate, ple_dim, embd)?;
                    {
                        let ni = ple_dim as i32;
                        let grid = ((ple_dim as u32) + BLOCK - 1) / BLOCK;
                        crate::launch!(self.common, "gelu_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.ple_gate, &mut self.tmp, &ni]);
                        let seg = self.ple_all.slice(li * ple_dim..(li + 1) * ple_dim);
                        crate::launch!(self.common, "mul_kernel", (grid, 1, 1), BLOCK, 0,
                                [&self.tmp, &seg, &mut self.ple_gate, &ni]);
                    }
                    self.common.gemv(pti, &self.ple_gate, &self.tmp, embd, ple_dim)?;
                    self.common.rmsnorm(&self.tmp, nti, &self.h, embd)?;
                    self.common.add_inplace(&self.x, &self.h, embd)?;
                }
            }
            let sc = self.out_scale[li];
            if sc != 1.0 {
                let ni = embd as i32;
                let grid = ((embd as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                        [&mut self.x, &sc, &ni]);
            }
        }
        self.common.rmsnorm(&self.x, self.output_norm, &self.h, embd)?;
        self.common.gemv(self.output, &self.h, &self.logits, self.vocab, embd)?;
        self.common.bias(self.output_bias, &self.logits, self.vocab)?;
        Ok(())
    }

    pub fn forward_prompt_cuda(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_cuda_inner(ids, start_pos, false, &[])
    }
    pub fn forward_prompt_cuda_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_cuda_inner(ids, start_pos, true, &[])
    }
    /// Multimodal prefill (gemma4 vision lane): override rows replace token
    /// embeddings verbatim (no sqrt(embd) scale), mirroring the CPU Gemma4
    /// path and llama.cpp's build_inp_embd bypass. Implemented as extra
    /// copy_rows_dequant launches over the scaled embedding buffer — no
    /// new kernel (same pattern as CudaGemma's forward_prompt_cuda_embd).
    /// PLE raw rows at override positions use token 0 (llama.cpp
    /// build_inp_per_layer multimodal path); the PLE proj GEMM reads the
    /// overwritten xbuf, so it uses the projector rows automatically.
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
        let mut is_override = vec![false; t_count];
        for &(idx, row) in embd_overrides {
            if row.len() != self.cfg.embedding_length as usize {
                return Err(format!("image embedding row {idx}: {} dims, want {}", row.len(), self.cfg.embedding_length));
            }
            is_override[idx] = true;
        }
        let cfg = &self.cfg;
        let embd = cfg.embedding_length as usize;
        let nl = cfg.block_count as usize;
        let heads = cfg.head_count as usize;
        let kv_heads = cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as i32;
        let max_hd = self.q.len() / heads.max(1);
        let ff_max = self.gate.len();
        let max_qdim = heads * max_hd;
        let max_kvdim = kv_heads * max_hd;
        let ple_dim = cfg.embd_per_layer as usize;
        let eps = cfg.norm_rms_eps as f32;
        let alloc = |n: usize| self.common.stream.alloc_zeros::<f32>(n).map_err(|e| e.to_string());
        let mut xbuf = alloc(t_count * embd)?;
        let mut hbuf = alloc(t_count * embd)?;
        let mut qbuf = alloc(t_count * max_qdim)?;
        let mut kbuf = alloc(t_count * max_kvdim)?;
        let mut vbuf = alloc(t_count * max_kvdim)?;
        let mut abuf = alloc(t_count * max_qdim)?;
        let mut pbuf = alloc(t_count * embd)?;
        let gbuf = alloc(t_count * ff_max)?;
        let ubuf = alloc(t_count * ff_max)?;
        let mut mbuf = alloc(t_count * ff_max)?;
        let bf16act = bf16act_enabled();
        let alloc16 = |n: usize| self.common.stream.alloc_zeros::<u16>(n).map_err(|e| e.to_string());
        let mut hbf16 = if bf16act { alloc16(t_count * embd)? } else { alloc16(0)? };
        let mut abf16 = if bf16act { alloc16(t_count * max_qdim)? } else { alloc16(0)? };
        let mut mbf16 = if bf16act { alloc16(t_count * ff_max)? } else { alloc16(0)? };
        // PLE buffers (token-major [T][nl*ple_dim])
        let mut ple_proj_buf = if ple_dim > 0 { alloc(t_count * nl * ple_dim)? } else { alloc(0)? };
        let mut ple_raw_buf = if ple_dim > 0 { alloc(t_count * nl * ple_dim)? } else { alloc(0)? };
        let mut ple_gate_buf = if ple_dim > 0 { alloc(t_count * ple_dim)? } else { alloc(0)? };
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
        // Must run before PLE assembly: the proj GEMM reads xbuf.
        if !embd_overrides.is_empty() {
            let mut runs: Vec<(usize, usize)> = Vec::new(); // (start, end_exclusive)
            for &(pos, _row) in embd_overrides {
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
        // PLE assembly (prefill): proj over scaled embeddings, segment
        // RMSNorm, raw rows, then proj += raw*scale.
        if ple_dim > 0 {
            let proj_ti = self.globals.per_layer_model_proj.unwrap();
            self.common.gemm_batched(proj_ti, &xbuf, &mut ple_proj_buf, nl * ple_dim, embd, t_count)?;
            let proj_eps = eps * embd as f32;
            let ty0: i32 = 0;
            let ni = ple_dim as i32;
            let stride_i = (nl * ple_dim) as i32;
            for il in 0..nl {
                let seg = ple_proj_buf.slice(il * ple_dim..);
                let mut dst = ple_raw_buf.slice_mut(il * ple_dim..);
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&seg, &self.ple_proj_norm_dev, &ty0, &mut dst, &ni, &proj_eps, &stride_i]);
            }
            {
                let ni_all = (t_count * nl * ple_dim) as i32;
                let grid = (((t_count * nl * ple_dim) as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "copy_f32_kernel", (grid, 1, 1), BLOCK, 0, [&ple_raw_buf, &mut ple_proj_buf, &ni_all]);
            }
            let ti = self.globals.per_layer_tok_embd.unwrap();
            let ty = self.common.ty_of(ti) as i32;
            let rb = self.common.row_bytes(ti, nl * ple_dim) as i32;
            // Image positions use token 0 raw rows (llama.cpp multimodal
            // PLE path); placeholder ids there are overridden anyway.
            let ids_i32: Vec<i32> = ids.iter().enumerate()
                .map(|(idx, &i)| if is_override[idx] { 0 } else { i as i32 }).collect();
            let ids_dev = self.common.stream.clone_htod(&ids_i32[..]).map_err(|e| e.to_string())?;
            let total = (t_count * nl * ple_dim) as u32;
            let grid = (total + BLOCK - 1) / BLOCK;
            let (t_i, cols_i) = (t_count as i32, (nl * ple_dim) as i32);
            crate::launch!(self.common, "copy_rows_dequant_kernel", (grid, 1, 1), BLOCK, 0,
                    [&self.common.tensors_dev[ti], &ids_dev, &mut ple_raw_buf, &ty, &rb, &t_i, &cols_i]);
            let raw_scale = (ple_dim as f32).sqrt() / std::f32::consts::SQRT_2;
            let total_i = total as i32;
            crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                    [&mut ple_raw_buf, &raw_scale, &total_i]);
            self.common.add_inplace(&ple_proj_buf, &ple_raw_buf, t_count * nl * ple_dim)?;
        }
        for li in 0..nl {
            let l = self.layers[li];
            let hd = cfg.head_dim_for(li) as usize;
            let q_dim = heads * hd;
            let kv_dim = kv_heads * hd;
            let ff = cfg.ff_for(li) as usize;
            let is_swa = cfg.is_swa(li);
            let use_swa_rope = is_swa;
            let attn_f = if use_swa_rope { self.attn_swa } else { 1.0f32 };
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
                if cfg.has_kv(li) {
                    self.common.gemm_batched_bf16(l.attn_k.unwrap(), &hbf16, &kbuf, kv_dim, embd, t_count)?;
                    self.common.gemm_batched_bf16(l.attn_v.unwrap(), &hbf16, &vbuf, kv_dim, embd, t_count)?;
                }
            } else {
                self.common.gemm_batched(l.attn_q, &hbuf, &qbuf, q_dim, embd, t_count)?;
                if cfg.has_kv(li) {
                    self.common.gemm_batched(l.attn_k.unwrap(), &hbuf, &kbuf, kv_dim, embd, t_count)?;
                    self.common.gemm_batched(l.attn_v.unwrap(), &hbuf, &vbuf, kv_dim, embd, t_count)?;
                }
            }
            self.common.qknorm(l.attn_q_norm, &qbuf, heads, hd, q_dim, t_count)?;
            if cfg.has_kv(li) {
                self.common.qknorm(l.attn_k_norm, &kbuf, kv_heads, hd, kv_dim, t_count)?;
            }
            // rope batched q,(k)
            {
                let (pos_i, stride_q) = (start_pos as i32, q_dim as i32);
                if use_swa_rope {
                    let (h_i, hd_i) = (heads as i32, hd as i32);
                    let pairs = (t_count * heads * hd / 2) as u32;
                    let pairs_i = pairs as i32;
                    crate::launch!(self.common, "rope_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut qbuf, &h_i, &hd_i, &pos_i, self.freqs_swa_dev.as_ref().unwrap(), &attn_f, &stride_q, &pairs_i]);
                    if cfg.has_kv(li) {
                        let (kh_i, stride_k) = (kv_heads as i32, kv_dim as i32);
                        let pairs_k = (t_count * kv_heads * hd / 2) as u32;
                        let pairs_k_i = pairs_k as i32;
                        crate::launch!(self.common, "rope_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut kbuf, &kh_i, &hd_i, &pos_i, self.freqs_swa_dev.as_ref().unwrap(), &attn_f, &stride_k, &pairs_k_i]);
                    }
                } else {
                    let (h_i, hd_i, nr_i) = (heads as i32, hd as i32, self.rope_dim_full as i32);
                    let pairs = (t_count * heads * self.rope_dim_full / 2) as u32;
                    let pairs_i = pairs as i32;
                    crate::launch!(self.common, "q35_rope_partial_batched_kernel", ((pairs + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                            [&mut qbuf, &h_i, &hd_i, &nr_i, &pos_i, &self.freqs_full_dev, &1.0f32, &stride_q, &pairs_i]);
                    if cfg.has_kv(li) {
                        let (kh_i, stride_k) = (kv_heads as i32, kv_dim as i32);
                        let pairs_k = (t_count * kv_heads * self.rope_dim_full / 2) as u32;
                        let pairs_k_i = pairs_k as i32;
                        crate::launch!(self.common, "q35_rope_partial_batched_kernel", ((pairs_k + BLOCK - 1) / BLOCK, 1, 1), BLOCK, 0,
                                [&mut kbuf, &kh_i, &hd_i, &nr_i, &pos_i, &self.freqs_full_dev, &1.0f32, &stride_k, &pairs_k_i]);
                    }
                }
            }
            let slot_idx = self.slot_of_layer[cfg.kv_source(li)].unwrap();
            if cfg.has_kv(li) {
                // V norm (weightless, per head)
                {
                    let eps2 = eps;
                    let (hd_i, kvd_i) = (hd as i32, kv_dim as i32);
                    crate::launch!(self.common, "vnorm_kernel", (kv_heads as u32, t_count as u32, 1), 128, 0,
                            [&mut vbuf, &hd_i, &kvd_i, &eps2]);
                }
                // kv store batched into slot
                let loff = start_pos * kv_dim;
                let soff = start_pos * (kv_dim / 32);
                let (t_i, kvd_i) = (t_count as i32, kv_dim as i32);
                let grid = (t_count * (kv_dim / 32)) as u32;
                let slot = &mut self.slots[slot_idx];
                let mut kd = slot.codes_k.slice_mut(loff..loff + t_count * kv_dim);
                let mut ks = slot.scales_k.slice_mut(soff..soff + t_count * (kv_dim / 32));
                crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                        [&kbuf, &mut kd, &mut ks, &t_i, &kvd_i]);
                let mut vd = slot.codes_v.slice_mut(loff..loff + t_count * kv_dim);
                let mut vs = slot.scales_v.slice_mut(soff..soff + t_count * (kv_dim / 32));
                crate::launch!(self.common, "quantize_q8_batched_kernel", (grid, 1, 1), 32, 0,
                        [&vbuf, &mut vd, &mut vs, &t_i, &kvd_i]);
            }
            // attention batched over source slot
            {
                let slot = &self.slots[slot_idx];
                let (pos_i, hd_i, kvd_i, cap_i) =
                    (start_pos as i32, hd as i32, kv_dim as i32, self.kv_cap as i32);
                let scale = 1.0f32;
                let softcap0 = 0.0f32;
                let swin = cfg.layer_window(li).map(|w| w as i32).unwrap_or(0);
                let fa2_ok = (hd == 256 || hd == 512) && std::env::var_os("SQUEEZE_NO_FA2").is_none();
                let fa2_bf16 = bf16act && fa2_ok;
                if fa2_ok {
                    let t_i = t_count as i32;
                    let grid_y = ((t_count as u32) + 15) / 16;
                    let qd_i = q_dim as i32;
                    let (fa2_name, fa2b_name) = if hd == 512 {
                        ("attn_fa2_kernel_q8_512", "attn_fa2_bf16_kernel_q8_512")
                    } else {
                        ("attn_fa2_kernel_q8_256", "attn_fa2_bf16_kernel_q8_256")
                    };
                    if fa2_bf16 {
                        crate::launch!(self.common, fa2b_name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &slot.codes_k, &slot.scales_k, &slot.codes_v, &slot.scales_v, &mut abf16, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &qd_i]);
                    } else {
                        crate::launch!(self.common, fa2_name, (heads as u32, grid_y, 1), 128, 0,
                                [&qbuf, &slot.codes_k, &slot.scales_k, &slot.codes_v, &slot.scales_v, &mut abuf, &pos_i, &t_i, &group, &kvd_i, &scale, &softcap0, &swin, &qd_i]);
                    }
                } else {
                    let qd_i = q_dim as i32;
                    let bname = if hd > 256 { "attn_batched_kernel_q8g" } else { "attn_batched_kernel_q8" };
                    crate::launch!(self.common, bname, (heads as u32, t_count as u32, 1), 128, 0,
                            [&qbuf, &slot.codes_k, &slot.scales_k, &slot.codes_v, &slot.scales_v, &mut abuf, &pos_i, &hd_i, &group, &kvd_i, &cap_i, &scale, &qd_i, &swin, &softcap0]);
                }
            }
            if bf16act && (hd == 256 || hd == 512) && std::env::var_os("SQUEEZE_NO_FA2").is_none() {
                self.common.gemm_batched_bf16(l.attn_out, &abf16, &hbuf, embd, q_dim, t_count)?;
            } else {
                self.common.gemm_batched(l.attn_out, &abuf, &hbuf, embd, q_dim, t_count)?;
            }
            {
                let ty = self.common.ty_of(l.attn_post_norm) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&hbuf, &self.common.tensors_dev[l.attn_post_norm], &ty, &mut pbuf, &ni, &eps, &stride]);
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
                    // Audit F5: pair-kernel grid covers (n+1)/2 pairs so the
                    // odd tail element (if any) has a thread; production
                    // ff is even so n is even and this matches the old grid.
                    let grid = ((((t_count * ff) + 1) / 2) as u32 + BLOCK - 1) / BLOCK;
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
                let ty = self.common.ty_of(l.ffn_post_norm) as i32;
                let ni = embd as i32;
                let stride = embd as i32;
                crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                        [&hbuf, &self.common.tensors_dev[l.ffn_post_norm], &ty, &mut pbuf, &ni, &eps, &stride]);
            }
            self.common.add_inplace(&xbuf, &pbuf, t_count * embd)?;
            // per-layer embedding residual (prefill)
            if ple_dim > 0 {
                if let (Some(gti), Some(pti), Some(nti)) = (l.per_layer_inp_gate, l.per_layer_proj, l.per_layer_post_norm) {
                    self.common.gemm_batched(gti, &xbuf, &mut ple_gate_buf, ple_dim, embd, t_count)?;
                    {
                        let ni = (t_count * ple_dim) as i32;
                        let grid = (((t_count * ple_dim) as u32) + BLOCK - 1) / BLOCK;
                        let mut gstaging = pbuf.slice_mut(..t_count * ple_dim);
                        crate::launch!(self.common, "gelu_kernel", (grid, 1, 1), BLOCK, 0,
                                [&ple_gate_buf, &mut gstaging, &ni]);
                        let gstaging_ro = pbuf.slice(..t_count * ple_dim);
                        let (n_i, stride_b, off_b, rows_i) = (ple_dim as i32, (nl * ple_dim) as i32, (li * ple_dim) as i32, t_count as i32);
                        crate::launch!(self.common, "mul_gather_kernel", (grid, 1, 1), BLOCK, 0,
                                [&gstaging_ro, &ple_proj_buf, &mut ple_gate_buf, &n_i, &stride_b, &off_b, &rows_i]);
                    }
                    self.common.gemm_batched(pti, &ple_gate_buf, &mut hbuf, embd, ple_dim, t_count)?;
                    {
                        let ty = self.common.ty_of(nti) as i32;
                        let ni = embd as i32;
                        let stride = embd as i32;
                        crate::launch!(self.common, "rmsnorm_batched_kernel", (t_count as u32, 1, 1), BLOCK, 0,
                                [&hbuf, &self.common.tensors_dev[nti], &ty, &mut pbuf, &ni, &eps, &stride]);
                    }
                    self.common.add_inplace(&xbuf, &pbuf, t_count * embd)?;
                }
            }
            let sc = self.out_scale[li];
            if sc != 1.0 {
                let ni = (t_count * embd) as i32;
                let grid = (((t_count * embd) as u32) + BLOCK - 1) / BLOCK;
                crate::launch!(self.common, "mul_scalar_kernel", (grid, 1, 1), BLOCK, 0,
                        [&mut xbuf, &sc, &ni]);
            }
        }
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
    #[test]
    #[ignore = "needs GPU + tiny fixture: run with --ignored"]
    fn gpu_matches_cpu_logits() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma4.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma4 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma4_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        eprintln!("fixture: {path} ({} tensors)", m.tensors().len());
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::gemma4::Gemma4::new(&m, cfg, 64).unwrap();
        let mut gpu = CudaGemma4::new(&m, cfg2, 64).unwrap();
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
        let cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::gemma4::Gemma4::new(&m, cfg3, 64).unwrap();
        let mut gpu2 = CudaGemma4::new(&m, cfg4, 64).unwrap();
        let ids = [1u32, 266, 315, 268, 277];
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        let ac = crate::sample::argmax(&lc);
        let ag = crate::sample::argmax(&lg);
        let maxdiff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("prompt cpu_top={ac} gpu_top={ag} maxdiff={maxdiff} cpu_logit[ac]={} gpu_logit[ac]={}",
            lc[ac as usize], lg[ac as usize]);
        assert_eq!(ac, ag, "prompt argmax cpu {ac} gpu {ag}");
        assert!(maxdiff < 0.25, "prompt maxdiff {maxdiff} (measured 0.072)");
    }

    /// Audit F3: with `{arch}.rope.freq_base_swa` absent, CPU gemma4 falls
    /// back to base 10000 (llama hparams default) while CUDA previously
    /// left freqs_swa_dev=None and panicked at the first SWA layer.
    /// Force None on both configs (the fixture carries the key) and
    /// require CPU≡CUDA on token loop (decode unwraps) and prompt
    /// (batched unwraps).
    #[test]
    #[ignore = "needs GPU: run with --ignored"]
    fn gpu_matches_cpu_no_swa_base_key() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-gemma4.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny gemma4 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_gemma4_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let mut cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        cfg.rope_freq_base_swa = None;
        let cfg2 = cfg.clone();
        let mut cpu = crate::arch::gemma4::Gemma4::new(&m, cfg, 64).unwrap();
        let mut gpu = CudaGemma4::new(&m, cfg2, 64).unwrap();
        for (pos, tok) in [1u32, 266, 315].iter().enumerate() {
            let lc = cpu.forward_token(*tok, pos).unwrap().to_vec();
            let lg = gpu.forward_token(*tok, pos).unwrap();
            let ac = crate::sample::argmax(&lc);
            let ag = crate::sample::argmax(&lg);
            let md = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("F3 pos{pos} tok{tok} cpu_top={ac} gpu_top={ag} maxdiff={md}");
            assert_eq!(ac, ag, "F3 pos {pos} cpu {ac} gpu {ag}");
            assert!(md < 0.25, "F3 pos {pos} maxdiff {md} (tiny-fixture measured class)");
        }
        let mut cfg3 = crate::config::ArchConfig::from_model(&m).unwrap();
        cfg3.rope_freq_base_swa = None;
        let cfg4 = cfg3.clone();
        let mut cpu2 = crate::arch::gemma4::Gemma4::new(&m, cfg3, 64).unwrap();
        let mut gpu2 = CudaGemma4::new(&m, cfg4, 64).unwrap();
        let ids = [1u32, 266, 315, 268, 277];
        let lc = cpu2.forward_prompt(&ids, 0).unwrap().to_vec();
        let lg = gpu2.forward_prompt_cuda(&ids, 0).unwrap();
        let ac = crate::sample::argmax(&lc);
        let ag = crate::sample::argmax(&lg);
        let maxdiff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("F3 prompt cpu_top={ac} gpu_top={ag} maxdiff={maxdiff}");
        assert_eq!(ac, ag, "F3 prompt argmax cpu {ac} gpu {ag}");
        assert!(maxdiff < 0.25, "F3 prompt maxdiff {maxdiff}");
    }

}
