//! Qwen3-MoE CPU forward (dense attention + sparse MoE FFN per layer).
//! Equations cross-checked from two primary sources: HF transformers
//! `modeling_qwen3_moe.py` (Qwen3MoeTopKRouter: softmax → top-k → renorm
//! if norm_topk_prob; experts are SwiGLU MLPs summed with routing
//! weights) and llama.cpp `src/models/qwen3moe.cpp` +
//! `llm_graph_context::build_moe_ffn` (SOFTMAX gating, renorm with
//! f16-min clamp unless expert_weights_norm_eps > 0, optional
//! expert_weights_scale). GGUF expert tensors are stacked 3-D:
//! `ffn_gate_exps` dims [embd, ff_exp, n_expert], `ffn_down_exps`
//! [ff_exp, embd, n_expert] (llama-arch tensor table), so expert e is a
//! contiguous byte slice. Experts stay mmap-resident; only the selected
//! experts' slices are read per token (on-demand matvec, nothing is
//! unpacked or loaded wholesale).
//!
//! Shared experts (Qwen2-MoE style, absent in Qwen3-MoE GGUFs) are
//! supported when the `*_shexp` tensors are present: sigmoid gate
//! scalar (llama.cpp computes sigmoid as silu(x)/x in qwen2moe.cpp)
//! times a SwiGLU MLP, added to the routed sum. A layer may also fall
//! back to a dense FFN triple if present (HF `mlp_only_layers`):
//! presence-driven per layer.
//!
//! Prompt path is per-token expert dispatch over batched attention
//! (v1; honest measurement in commit notes).

use crate::arch::qwen2::{attn_par_on, do_add_bias, do_matmat, do_matvec, do_rmsnorm, kv_accum, kv_dot,
                         qk_norm_inplace, run_attn_parallel, softmax, ATTN_PAR_MIN_POS, ATTN_PAR_MIN_WORK};
use crate::config::{ArchConfig, ExpertGating};
use crate::gguf::{Model, TensorInfo};
use crate::quant;

type Res<T> = Result<T, String>;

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
    dense: Option<(usize, usize, usize)>, // gate, up, down
}

pub struct Qwen3Moe<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    layers: Vec<MoeLayer>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    kv_cap: usize,
    n_expert: usize,
    topk: usize,
    ff_exp: usize,      // 0 when no MoE layers
    shared_ff: usize,   // 0 when no shared experts
    kv_k_codes: Vec<i8>,
    kv_k_scales: Vec<u16>,
    kv_v_codes: Vec<i8>,
    kv_v_scales: Vec<u16>,
    x: Vec<f32>, h: Vec<f32>, tmp: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
    attn: Vec<f32>,
    e_gate: Vec<f32>, e_up: Vec<f32>, e_mid: Vec<f32>,
    router_logits: Vec<f32>, topk_idx: Vec<u32>, topk_w: Vec<f32>, acc: Vec<f32>,
    norm_w: Vec<f32>, scores: Vec<f32>, rope_cos: Vec<f32>, rope_sin: Vec<f32>,
    rope_cos_swa: Vec<f32>, rope_sin_swa: Vec<f32>,
    ws: quant::Workspace, logits: Vec<f32>,
}

/// Byte slice of one expert inside a stacked 3-D expert tensor
/// (dims [cols, rows, n_expert] in GGUF order). The per-expert byte
/// count follows the ggml block layout, so this works for quantized
/// types as well as F32/F16/BF16.
pub fn expert_slice<'a>(bytes: &'a [u8], ty: u32, rows: usize, cols: usize,
                        expert: usize, n_expert: usize) -> Result<&'a [u8], String> {
    let (per_block, block_bytes, _) = crate::gguf::type_block(ty)
        .ok_or_else(|| format!("expert slice: unknown tensor type {ty}"))?;
    let elems = rows.checked_mul(cols).ok_or("expert slice: size overflow")?;
    if elems % per_block as usize != 0 {
        return Err(format!("expert slice: {elems} elements not divisible by block size {per_block}"));
    }
    let per_expert = elems / per_block as usize * block_bytes as usize;
    if expert >= n_expert {
        return Err(format!("expert slice: expert {expert} >= n_expert {n_expert}"));
    }
    if bytes.len() != per_expert * n_expert {
        return Err(format!(
            "expert tensor: {} bytes != {n_expert} experts x {per_expert} bytes ({rows}x{cols} each)",
            bytes.len()));
    }
    Ok(&bytes[expert * per_expert..(expert + 1) * per_expert])
}

/// Router: gating → top-k (prob desc, ties by lower index) → renorm →
/// optional scale. Mirrors llama.cpp build_moe_ffn (norm_w=true for
/// qwen3moe) cross-checked against HF Qwen3MoeTopKRouter.
pub fn moe_route(logits: &[f32], topk: usize, gating: ExpertGating,
                 norm_eps: f32, scale: f64, idx: &mut Vec<u32>, w: &mut Vec<f32>) {
    let n = logits.len();
    let mut probs: Vec<f32> = Vec::with_capacity(n);
    probs_into(logits, gating, &mut probs);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let k = topk.min(n);
    idx.clear();
    let mut pw: Vec<f32> = Vec::with_capacity(k);
    for &i in &order[..k] {
        idx.push(i as u32);
        pw.push(probs[i]);
    }
    let sum: f32 = pw.iter().sum();
    let denom = if norm_eps > 0.0 { sum + norm_eps } else { sum.max(6.103515625e-5) };
    let scale = if scale == 0.0 || scale == 1.0 { 1.0f32 } else { scale as f32 };
    w.clear();
    for v in pw { w.push(v / denom * scale); }
}

fn probs_into(logits: &[f32], gating: ExpertGating, out: &mut Vec<f32>) {
    out.clear();
    out.resize(logits.len(), 0.0);
    match gating {
        ExpertGating::Softmax => {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (i, &x) in logits.iter().enumerate() {
                let e = (x - max).exp();
                out[i] = e;
                sum += e;
            }
            if sum > 0.0 { for v in out.iter_mut() { *v /= sum; } }
        }
        ExpertGating::Sigmoid => {
            for (i, &x) in logits.iter().enumerate() {
                out[i] = if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let e = x.exp();
                    e / (1.0 + e)
                };
            }
        }
        ExpertGating::SqrtSoftplus => {
            for (i, &x) in logits.iter().enumerate() {
                let sp = if x > 20.0 { x } else if x < -30.0 { x.exp() } else { (1.0 + x.exp()).ln() };
                out[i] = sp.sqrt();
            }
        }
    }
}

fn do_matvec_expert(m: &Model, ti: usize, expert: usize, n_expert: usize,
                    rows: usize, cols: usize, x: &[f32], dst: &mut [f32],
                    ws: &mut quant::Workspace) -> Res<()> {
    let t: &TensorInfo = &m.tensors()[ti];
    let slice = expert_slice(m.tensor_bytes(t), t.ty, rows, cols, expert, n_expert)
        .map_err(|e| format!("{}: {e}", t.name))?;
    quant::matvec(t.ty, slice, rows, cols, x, dst, ws)
        .map_err(|e| format!("matvec {} expert {expert}: {e}", t.name))
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

impl<'m> Qwen3Moe<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "qwen3moe" {
            return Err(format!("qwen3moe module: unsupported arch {} (CPU only)", cfg.arch));
        }
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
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
            // Shared expert (optional; Qwen2-MoE style).
            if let Some(gate_shexp) = idx_opt(&p("ffn_gate_shexp.weight")) {
                let up_shexp = idx(&p("ffn_up_shexp.weight"))?;
                let down_shexp = idx(&p("ffn_down_shexp.weight"))?;
                let gt = &m.tensors()[gate_shexp];
                if gt.n_dims != 2 || gt.dims[0] as usize != embd {
                    return Err(format!("{}: expected dims [embd, shared_ff], got {:?} (ndims {})", p("ffn_gate_shexp.weight"), &gt.dims[..gt.n_dims as usize], gt.n_dims));
                }
                let sff = gt.dims[1] as usize;
                if shared_ff == 0 { shared_ff = sff; }
                if sff != shared_ff {
                    return Err(format!("layer {i}: shared_ff {sff} != {shared_ff} (uniform shared size required in v1)"));
                }
                if let Some(gi) = idx_opt(&p("ffn_gate_inp_shexp.weight")) {
                    let t = &m.tensors()[gi];
                    if t.dims[0] as usize != embd || t.n_dims > 2 {
                        return Err(format!("{}: expected 1-D [embd] gate-inp, got {:?}", p("ffn_gate_inp_shexp.weight"), &t.dims[..t.n_dims as usize]));
                    }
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
                    return Err(format!("{}: expected dims [embd, n_expert]=[{embd}, {n_expert}], got {:?}", p("ffn_gate_inp.weight"), &gi.dims[..gi.n_dims as usize]));
                }
                let gt = &m.tensors()[gate_exps];
                if gt.n_dims != 3 || gt.dims[0] as usize != embd || gt.dims[2] as usize != n_expert {
                    return Err(format!("{}: expected dims [embd, ff_exp, n_expert], got {:?}", p("ffn_gate_exps.weight"), &gt.dims[..gt.n_dims as usize]));
                }
                let fe = gt.dims[1] as usize;
                if ff_exp == 0 { ff_exp = fe; }
                if fe != ff_exp {
                    return Err(format!("layer {i}: ff_exp {fe} != {ff_exp} (uniform expert size required in v1)"));
                }
                let dt = &m.tensors()[down_exps];
                if dt.n_dims != 3 || dt.dims[0] as usize != fe || dt.dims[1] as usize != embd || dt.dims[2] as usize != n_expert {
                    return Err(format!("{}: expected dims [ff_exp, embd, n_expert], got {:?}", p("ffn_down_exps.weight"), &dt.dims[..dt.n_dims as usize]));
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
                    return Err(format!("{}: expected dims [embd, ff], got {:?}", p("ffn_gate.weight"), &gt.dims[..gt.n_dims as usize]));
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
        let hd = cfg.head_dim() as usize;
        let q_dim = cfg.head_count as usize * hd;
        let kv_dim = (cfg.head_count_kv * cfg.head_dim()) as usize;
        if kv_dim % 32 != 0 {
            return Err(format!("qwen3moe: kv_dim {kv_dim} not a multiple of 32 (Q8 KV scales are per-32-block; audit F3)"));
        }
        let nl = layers.len();
        let max_inter = ff_exp.max(shared_ff).max(dense_ff_max);
        Ok(Qwen3Moe {
            m, cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            kv_cap, n_expert, topk, ff_exp, shared_ff,
            kv_k_codes: vec![0; nl * kv_cap * kv_dim],
            kv_k_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            kv_v_codes: vec![0; nl * kv_cap * kv_dim],
            kv_v_scales: vec![0; nl * kv_cap * (kv_dim / 32)],
            x: vec![0.0; embd], h: vec![0.0; embd], tmp: vec![0.0; embd],
            q: vec![0.0; q_dim], k: vec![0.0; kv_dim], v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            e_gate: vec![0.0; max_inter], e_up: vec![0.0; max_inter], e_mid: vec![0.0; max_inter],
            router_logits: vec![0.0; n_expert.max(1)], topk_idx: Vec::new(), topk_w: Vec::new(),
            acc: vec![0.0; embd],
            norm_w: vec![0.0; embd], scores: vec![0.0; kv_cap],
            rope_cos: vec![0.0; hd / 2], rope_sin: vec![0.0; hd / 2],
            rope_cos_swa: vec![0.0; hd / 2], rope_sin_swa: vec![0.0; hd / 2],
            ws: quant::Workspace::new(), logits: vec![0.0; vocab],
        })
    }

    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn vocab(&self) -> usize { self.vocab }

    fn rope_rotate(v: &mut [f32], heads: usize, hd: usize, cos: &[f32], sin: &[f32]) {
        let half = hd / 2;
        for h in 0..heads {
            let base = h * hd;
            for i in 0..half {
                let (a, b) = (v[base + i], v[base + i + half]);
                let (c, s) = (cos[i], sin[i]);
                v[base + i] = a * c - b * s;
                v[base + i + half] = b * c + a * s;
            }
        }
    }

    /// FFN/MoE block for the token currently in self.h; result in self.acc.
    fn moe_block(&mut self, li: usize) -> Res<()> {
        let embd = self.cfg.embedding_length as usize;
        let l = self.layers[li];
        self.acc.fill(0.0);
        if let Some(moe) = l.moe {
            do_matvec(self.m, moe.gate_inp, &self.h, &mut self.router_logits, &mut self.ws)?;
            do_add_bias(self.m, moe.gate_inp_b, &mut self.router_logits, &mut self.ws.scratch)?;
            // Disjoint-field borrows: router_logits read while topk vecs
            // are written (no per-token clones — final-pass A2). The
            // expert loop copies (idx, weight) scalars out before calls.
            moe_route(&self.router_logits, self.topk, self.cfg.expert_gating,
                      self.cfg.expert_weights_norm_eps as f32, self.cfg.expert_weights_scale,
                      &mut self.topk_idx, &mut self.topk_w);
            let ff = self.ff_exp;
            let n_top = self.topk_idx.len();
            for j in 0..n_top {
                let e = self.topk_idx[j] as usize;
                let wgt = self.topk_w[j];
                do_matvec_expert(self.m, moe.gate_exps, e, self.n_expert, ff, embd,
                                 &self.h, &mut self.e_gate[..ff], &mut self.ws)?;
                do_matvec_expert(self.m, moe.up_exps, e, self.n_expert, ff, embd,
                                 &self.h, &mut self.e_up[..ff], &mut self.ws)?;
                for i in 0..ff {
                    let g = self.e_gate[i];
                    self.e_mid[i] = (g / (1.0 + (-g).exp())) * self.e_up[i];
                }
                do_matvec_expert(self.m, moe.down_exps, e, self.n_expert, embd, ff,
                                 &self.e_mid[..ff], &mut self.tmp, &mut self.ws)?;
                for i in 0..embd { self.acc[i] += wgt * self.tmp[i]; }
            }
        } else if let Some((g, u, d)) = l.dense {
            let ff = self.m.tensors()[g].dims[1] as usize;
            do_matvec(self.m, g, &self.h, &mut self.e_gate[..ff], &mut self.ws)?;
            do_matvec(self.m, u, &self.h, &mut self.e_up[..ff], &mut self.ws)?;
            for i in 0..ff {
                let gv = self.e_gate[i];
                self.e_mid[i] = (gv / (1.0 + (-gv).exp())) * self.e_up[i];
            }
            do_matvec(self.m, d, &self.e_mid[..ff], &mut self.tmp, &mut self.ws)?;
            self.acc.copy_from_slice(&self.tmp[..embd]);
        }
        if let Some(sh) = l.shared {
            let sff = self.shared_ff;
            let gate_s = match sh.gate_inp_shexp {
                Some(gi) => {
                    do_matvec(self.m, gi, &self.h, &mut self.router_logits[..1], &mut self.ws)?;
                    sigmoid(self.router_logits[0])
                }
                None => 1.0,
            };
            do_matvec(self.m, sh.gate_shexp, &self.h, &mut self.e_gate[..sff], &mut self.ws)?;
            do_matvec(self.m, sh.up_shexp, &self.h, &mut self.e_up[..sff], &mut self.ws)?;
            for i in 0..sff {
                let g = self.e_gate[i];
                self.e_mid[i] = (g / (1.0 + (-g).exp())) * self.e_up[i];
            }
            do_matvec(self.m, sh.down_shexp, &self.e_mid[..sff], &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.acc[i] += gate_s * self.tmp[i]; }
        }
        Ok(())
    }

    /// Grouped-by-expert FFN for prompt prefill (final-pass A2): tokens
    /// are processed in blocks; each expert's weights are read once per
    /// block instead of once per token. Per-token arithmetic is identical
    /// to moe_block (same matvecs; combine in topk order into the same
    /// accumulator sequence) so results are bitwise vs per-token dispatch.
    /// `hh` holds the ff-normed rows for all tokens; x is updated in place.
    fn moe_grouped_ffn(&mut self, li: usize, moe: MoeTensors, x: &mut [f32], hh: &[f32],
                       t_count: usize, embd: usize) -> Res<()> {
        let l = self.layers[li];
        let ff = self.ff_exp;
        let topk = self.topk;
        const BLOCK: usize = 256;
        let mut outbuf = vec![0.0f32; BLOCK * topk * embd];
        let mut ridx = vec![0u32; BLOCK * topk];
        let mut rw = vec![0.0f32; BLOCK * topk];
        let mut slots: Vec<(usize, usize)> = Vec::new();
        let mut boff = 0usize;
        while boff < t_count {
            let bt = BLOCK.min(t_count - boff);
            // Route the block's tokens (same router math as moe_block).
            for lt in 0..bt {
                let t = boff + lt;
                do_matvec(self.m, moe.gate_inp, &hh[t * embd..(t + 1) * embd],
                          &mut self.router_logits, &mut self.ws)?;
                do_add_bias(self.m, moe.gate_inp_b, &mut self.router_logits, &mut self.ws.scratch)?;
                moe_route(&self.router_logits, topk, self.cfg.expert_gating,
                          self.cfg.expert_weights_norm_eps as f32, self.cfg.expert_weights_scale,
                          &mut self.topk_idx, &mut self.topk_w);
                ridx[lt * topk..lt * topk + topk].copy_from_slice(&self.topk_idx[..topk]);
                rw[lt * topk..lt * topk + topk].copy_from_slice(&self.topk_w[..topk]);
            }
            // Expert-outer compute: each expert's slices read once per block.
            for e in 0..self.n_expert {
                slots.clear();
                for lt in 0..bt {
                    for j in 0..topk {
                        if ridx[lt * topk + j] as usize == e {
                            slots.push((lt, j));
                        }
                    }
                }
                for &(lt, j) in &slots {
                    let t = boff + lt;
                    let hrow = &hh[t * embd..(t + 1) * embd];
                    do_matvec_expert(self.m, moe.gate_exps, e, self.n_expert, ff, embd,
                                     hrow, &mut self.e_gate[..ff], &mut self.ws)?;
                    do_matvec_expert(self.m, moe.up_exps, e, self.n_expert, ff, embd,
                                     hrow, &mut self.e_up[..ff], &mut self.ws)?;
                    for i in 0..ff {
                        let g = self.e_gate[i];
                        self.e_mid[i] = (g / (1.0 + (-g).exp())) * self.e_up[i];
                    }
                    do_matvec_expert(self.m, moe.down_exps, e, self.n_expert, embd, ff,
                                     &self.e_mid[..ff], &mut self.tmp, &mut self.ws)?;
                    outbuf[(lt * topk + j) * embd..(lt * topk + j + 1) * embd]
                        .copy_from_slice(&self.tmp[..embd]);
                }
            }
            // Combine in topk order (identical accumulation sequence to
            // moe_block's per-token loop), then shared expert if present.
            for lt in 0..bt {
                let t = boff + lt;
                self.acc.fill(0.0);
                for j in 0..topk {
                    let w = rw[lt * topk + j];
                    let o = &outbuf[(lt * topk + j) * embd..(lt * topk + j + 1) * embd];
                    for i in 0..embd { self.acc[i] += w * o[i]; }
                }
                if let Some(sh) = l.shared {
                    let sff = self.shared_ff;
                    let hrow = &hh[t * embd..(t + 1) * embd];
                    let gate_s = match sh.gate_inp_shexp {
                        Some(gi) => {
                            do_matvec(self.m, gi, hrow, &mut self.router_logits[..1], &mut self.ws)?;
                            sigmoid(self.router_logits[0])
                        }
                        None => 1.0,
                    };
                    do_matvec(self.m, sh.gate_shexp, hrow, &mut self.e_gate[..sff], &mut self.ws)?;
                    do_matvec(self.m, sh.up_shexp, hrow, &mut self.e_up[..sff], &mut self.ws)?;
                    for i in 0..sff {
                        let g = self.e_gate[i];
                        self.e_mid[i] = (g / (1.0 + (-g).exp())) * self.e_up[i];
                    }
                    do_matvec(self.m, sh.down_shexp, &self.e_mid[..sff], &mut self.tmp, &mut self.ws)?;
                    for i in 0..embd { self.acc[i] += gate_s * self.tmp[i]; }
                }
                for i in 0..embd { x[t * embd + i] += self.acc[i]; }
            }
            boff += bt;
        }
        Ok(())
    }

    fn embed_token(&mut self, token_id: u32, pos: usize) -> Res<()> {
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
        }
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, hd);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), hd)
        } else { (Vec::new(), 1.0) };
        for i in 0..hd / 2 {
            let ang = pos as f32 * freqs_main[i];
            self.rope_cos[i] = ang.cos() * attn_main;
            self.rope_sin[i] = ang.sin() * attn_main;
            if need_swa_rope {
                let ang_s = pos as f32 * freqs_swa[i];
                self.rope_cos_swa[i] = ang_s.cos() * attn_swa;
                self.rope_sin_swa[i] = ang_s.sin() * attn_swa;
            }
        }
        Ok(())
    }

    fn finish_logits(&mut self) -> Res<&[f32]> {
        let eps = self.cfg.norm_rms_eps as f32;
        do_rmsnorm(self.m, self.output_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, self.output, &self.h, &mut self.logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut self.logits, &mut self.ws.scratch)?;
        Ok(&self.logits)
    }

    /// One decode step. Returns borrowed logits (valid until next call).
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<&[f32]> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        self.embed_token(token_id, pos)?;
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.attn_q, &self.h, &mut self.q, &mut self.ws)?;
            do_add_bias(self.m, l.attn_q_b, &mut self.q, &mut self.ws.scratch)?;
            do_matvec(self.m, l.attn_k, &self.h, &mut self.k, &mut self.ws)?;
            do_add_bias(self.m, l.attn_k_b, &mut self.k, &mut self.ws.scratch)?;
            do_matvec(self.m, l.attn_v, &self.h, &mut self.v, &mut self.ws)?;
            do_add_bias(self.m, l.attn_v_b, &mut self.v, &mut self.ws.scratch)?;
            if let Some(ti) = l.attn_q_norm {
                let t = &self.m.tensors()[ti];
                quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                let w: Vec<f32> = self.norm_w[..hd].to_vec();
                for h in 0..heads { qk_norm_inplace(&mut self.q[h * hd..(h + 1) * hd], &w, eps); }
            }
            if let Some(ti) = l.attn_k_norm {
                let t = &self.m.tensors()[ti];
                quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                let w: Vec<f32> = self.norm_w[..hd].to_vec();
                for h in 0..kv_heads { qk_norm_inplace(&mut self.k[h * hd..(h + 1) * hd], &w, eps); }
            }
            if need_swa_rope && self.cfg.is_swa(li) {
                Self::rope_rotate(&mut self.q, heads, hd, &self.rope_cos_swa, &self.rope_sin_swa);
                Self::rope_rotate(&mut self.k, kv_heads, hd, &self.rope_cos_swa, &self.rope_sin_swa);
            } else {
                Self::rope_rotate(&mut self.q, heads, hd, &self.rope_cos, &self.rope_sin);
                Self::rope_rotate(&mut self.k, kv_heads, hd, &self.rope_cos, &self.rope_sin);
            }
            let kv_off = (li * self.kv_cap + pos) * kv_dim;
            let kv_soff = (li * self.kv_cap + pos) * (kv_dim / 32);
            for c in 0..kv_dim / 32 {
                self.kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.k[c * 32..(c + 1) * 32], &mut self.kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                self.kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                    &self.v[c * 32..(c + 1) * 32], &mut self.kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
            }
            let scale = (hd as f32).sqrt().recip();
            let start = match self.cfg.layer_window(li) {
                Some(w) => (pos + 1).saturating_sub(w as usize),
                None => 0,
            };
            // Parallel-heads decode attention (pool; bitwise vs serial).
            if attn_par_on() && pos >= ATTN_PAR_MIN_POS && heads >= 2
                && crate::pool::decode_threads() > 1 {
                let lo = li * self.kv_cap * kv_dim;
                let so = li * self.kv_cap * (kv_dim / 32);
                run_attn_parallel(
                    self.q.as_ptr() as usize, heads * hd, hd, heads * hd,
                    unsafe { self.kv_k_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_k_scales.as_ptr().add(so) } as usize,
                    unsafe { self.kv_v_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_v_scales.as_ptr().add(so) } as usize,
                    self.attn.as_mut_ptr() as usize, 0, 0,
                    self.kv_cap, kv_dim, hd, group,
                    pos, 0, 1, heads,
                    self.cfg.layer_window(li).unwrap_or(0) as usize,
                    scale, 0.0, true)?;
            } else {
            for head in 0..heads {
                let kvh = head / group;
                let qb = head * hd;
                for t in start..=pos {
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    let s = kv_dot(&self.q[qb..qb + hd], &self.kv_k_codes[row..row + kv_dim],
                                   &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                    self.scores[t] = s * scale;
                }
                softmax(&mut self.scores[start..=pos]);
                self.attn[qb..qb + hd].fill(0.0);
                for t in start..=pos {
                    let p = self.scores[t];
                    if p == 0.0 { continue; }
                    let row = (li * self.kv_cap + t) * kv_dim;
                    let srow = (li * self.kv_cap + t) * (kv_dim / 32);
                    let (dst, vc, vs) = (&mut self.attn[qb..qb + hd],
                                         &self.kv_v_codes[row..row + kv_dim],
                                         &self.kv_v_scales[srow..srow + kv_dim / 32]);
                    kv_accum(dst, p, vc, vs, kvh * hd, hd);
                }
            }
            }
            do_matvec(self.m, l.attn_out, &self.attn, &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.x[i] += self.tmp[i]; }
            do_rmsnorm(self.m, l.ffn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            self.moe_block(li)?;
            for i in 0..embd { self.x[i] += self.acc[i]; }
        }
        self.finish_logits()
    }

    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        let t_count = ids.len();
        if start_pos + t_count > self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let embd = self.cfg.embedding_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let half = hd / 2;
        let kv_dim = (self.cfg.head_count_kv * self.cfg.head_dim()) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = heads / kv_heads.max(1);
        let eps = self.cfg.norm_rms_eps as f32;
        let mut x = vec![0.0f32; t_count * embd];
        let mut hh = vec![0.0f32; t_count * embd];
        let q_dim = heads * hd;
        let mut q = vec![0.0f32; t_count * q_dim];
        let mut k = vec![0.0f32; t_count * kv_dim];
        let mut v = vec![0.0f32; t_count * kv_dim];
        let mut a = vec![0.0f32; t_count * q_dim];
        let mut cos = vec![0.0f32; t_count * half];
        let mut sin = vec![0.0f32; t_count * half];
        let need_swa_rope = self.cfg.rope_freq_base_swa.is_some()
            && (0..self.layers.len()).any(|li| self.cfg.is_swa(li));
        let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, hd);
        let (freqs_swa, attn_swa) = if need_swa_rope {
            self.cfg.rope_freqs(self.cfg.rope_freq_base_swa.unwrap(), hd)
        } else { (Vec::new(), 1.0) };
        let mut cos_swa = vec![0.0f32; t_count * half];
        let mut sin_swa = vec![0.0f32; t_count * half];
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            for (idx, &id) in ids.iter().enumerate() {
                if id as usize >= self.vocab { return Err("token id out of vocab".into()); }
                let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                quant::dequant_row(t.ty, row, &mut x[idx * embd..(idx + 1) * embd])
                    .map_err(|e| e.to_string())?;
                let pos = start_pos + idx;
                for i in 0..half {
                    let ang = pos as f32 * freqs_main[i];
                    cos[idx * half + i] = ang.cos() * attn_main;
                    sin[idx * half + i] = ang.sin() * attn_main;
                    if need_swa_rope {
                        let ang_s = pos as f32 * freqs_swa[i];
                        cos_swa[idx * half + i] = ang_s.cos() * attn_swa;
                        sin_swa[idx * half + i] = ang_s.sin() * attn_swa;
                    }
                }
            }
        }
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            for t in 0..t_count {
                do_rmsnorm(self.m, l.attn_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut hh[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            do_matmat(self.m, l.attn_q, &hh, t_count, &mut q, &mut self.ws)?;
            do_matmat(self.m, l.attn_k, &hh, t_count, &mut k, &mut self.ws)?;
            do_matmat(self.m, l.attn_v, &hh, t_count, &mut v, &mut self.ws)?;
            let qnw: Option<Vec<f32>> = match l.attn_q_norm {
                Some(ti) => {
                    let tref = &self.m.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(tref.ty, self.m.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                    Some(w)
                }
                None => None,
            };
            let knw: Option<Vec<f32>> = match l.attn_k_norm {
                Some(ti) => {
                    let tref = &self.m.tensors()[ti];
                    let mut w = vec![0.0f32; hd];
                    quant::dequant_row(tref.ty, self.m.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                    Some(w)
                }
                None => None,
            };
            for t in 0..t_count {
                do_add_bias(self.m, l.attn_q_b, &mut q[t * q_dim..(t + 1) * q_dim], &mut self.ws.scratch)?;
                do_add_bias(self.m, l.attn_k_b, &mut k[t * kv_dim..(t + 1) * kv_dim], &mut self.ws.scratch)?;
                do_add_bias(self.m, l.attn_v_b, &mut v[t * kv_dim..(t + 1) * kv_dim], &mut self.ws.scratch)?;
                if let Some(w) = &qnw {
                    for hh_ in 0..heads {
                        qk_norm_inplace(&mut q[t * q_dim + hh_ * hd..t * q_dim + (hh_ + 1) * hd], w, eps);
                    }
                }
                if let Some(w) = &knw {
                    for hh_ in 0..kv_heads {
                        qk_norm_inplace(&mut k[t * kv_dim + hh_ * hd..t * kv_dim + (hh_ + 1) * hd], w, eps);
                    }
                }
                if need_swa_rope && self.cfg.is_swa(li) {
                    Self::rope_rotate(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd,
                                      &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half]);
                    Self::rope_rotate(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd,
                                      &cos_swa[t * half..(t + 1) * half], &sin_swa[t * half..(t + 1) * half]);
                } else {
                    Self::rope_rotate(&mut q[t * q_dim..(t + 1) * q_dim], heads, hd,
                                      &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half]);
                    Self::rope_rotate(&mut k[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd,
                                      &cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half]);
                }
                let off = (li * self.kv_cap + start_pos + t) * kv_dim;
                let soff = (li * self.kv_cap + start_pos + t) * (kv_dim / 32);
                for c in 0..kv_dim / 32 {
                    self.kv_k_scales[soff + c] = quant::quantize_q8_0_block(
                        &k[t * kv_dim + c * 32..t * kv_dim + (c + 1) * 32],
                        &mut self.kv_k_codes[off + c * 32..off + (c + 1) * 32]);
                    self.kv_v_scales[soff + c] = quant::quantize_q8_0_block(
                        &v[t * kv_dim + c * 32..t * kv_dim + (c + 1) * 32],
                        &mut self.kv_v_codes[off + c * 32..off + (c + 1) * 32]);
                }
            }
            let scale = (hd as f32).sqrt().recip();
            // Parallel prefill attention (pool; bitwise vs serial).
            let attn_work = t_count.saturating_mul(start_pos + t_count / 2);
            if attn_par_on() && attn_work >= ATTN_PAR_MIN_WORK
                && crate::pool::prefill_threads() > 1 {
                let lo = li * self.kv_cap * kv_dim;
                let so = li * self.kv_cap * (kv_dim / 32);
                run_attn_parallel(
                    q.as_ptr() as usize, q_dim, hd, q_dim,
                    unsafe { self.kv_k_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_k_scales.as_ptr().add(so) } as usize,
                    unsafe { self.kv_v_codes.as_ptr().add(lo) } as usize,
                    unsafe { self.kv_v_scales.as_ptr().add(so) } as usize,
                    a.as_mut_ptr() as usize, 0, 0,
                    self.kv_cap, kv_dim, hd, group,
                    start_pos, 0, t_count, heads,
                    self.cfg.layer_window(li).unwrap_or(0) as usize,
                    scale, 0.0, false)?;
            } else {
            for t in 0..t_count {
                let pos = start_pos + t;
                let start = match self.cfg.layer_window(li) {
                    Some(w) => (pos + 1).saturating_sub(w as usize),
                    None => 0,
                };
                for head in 0..heads {
                    let kvh = head / group;
                    let qb = head * hd;
                    for tt in start..=pos {
                        let row = (li * self.kv_cap + tt) * kv_dim;
                        let srow = (li * self.kv_cap + tt) * (kv_dim / 32);
                        let s = kv_dot(&q[t * q_dim + qb..t * q_dim + qb + hd],
                                       &self.kv_k_codes[row..row + kv_dim],
                                       &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                        self.scores[tt] = s * scale;
                    }
                    softmax(&mut self.scores[start..=pos]);
                    a[t * q_dim + qb..t * q_dim + qb + hd].fill(0.0);
                    for tt in start..=pos {
                        let p = self.scores[tt];
                        if p == 0.0 { continue; }
                        let row = (li * self.kv_cap + tt) * kv_dim;
                        let srow = (li * self.kv_cap + tt) * (kv_dim / 32);
                        let vc = &self.kv_v_codes[row..row + kv_dim];
                        let vs = &self.kv_v_scales[srow..srow + kv_dim / 32];
                        kv_accum(&mut a[t * q_dim + qb..t * q_dim + qb + hd], p, vc, vs, kvh * hd, hd);
                    }
                }
            }
            }
            do_matmat(self.m, l.attn_out, &a, t_count, &mut hh, &mut self.ws)?;
            for i in 0..t_count * embd { x[i] += hh[i]; }
            // FFN: grouped-by-expert dispatch for MoE layers (final-pass
            // A2; was per-token v1 at 5.1 tok/s prefill on Franken-MoE).
            // Expert weights are read once per (block, expert) instead of
            // once per token; per-token arithmetic is identical to
            // moe_block (same matvecs, same topk-order combine) so the
            // grouped path is bitwise vs per-token dispatch.
            if l.moe.is_some() {
                let moe = l.moe.unwrap();
                // ff-norm rows into hh (free after the attn residual add)
                for t in 0..t_count {
                    do_rmsnorm(self.m, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                               &mut hh[t * embd..(t + 1) * embd], &mut self.norm_w)?;
                }
                self.moe_grouped_ffn(li, moe, &mut x, &hh, t_count, embd)?;
            } else {
                for t in 0..t_count {
                    do_rmsnorm(self.m, l.ffn_norm, eps, &x[t * embd..(t + 1) * embd],
                               &mut self.h, &mut self.norm_w)?;
                    self.moe_block(li)?;
                    for i in 0..embd { x[t * embd + i] += self.acc[i]; }
                }
            }
        }
        if all_logits {
            for t in 0..t_count {
                do_rmsnorm(self.m, self.output_norm, eps, &x[t * embd..(t + 1) * embd],
                           &mut hh[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            let mut all = vec![0.0f32; t_count * self.vocab];
            do_matmat(self.m, self.output, &hh, t_count, &mut all, &mut self.ws)?;
            for t in 0..t_count {
                do_add_bias(self.m, self.output_bias,
                            &mut all[t * self.vocab..(t + 1) * self.vocab], &mut self.ws.scratch)?;
            }
            return Ok(all);
        }
        let last = (t_count - 1) * embd;
        do_rmsnorm(self.m, self.output_norm, eps, &x[last..last + embd], &mut self.h, &mut self.norm_w)?;
        let mut logits = vec![0.0f32; self.vocab];
        do_matvec(self.m, self.output, &self.h, &mut logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut logits, &mut self.ws.scratch)?;
        Ok(logits)
    }

    /// Batched prefill, last-token logits (owned copy in self.logits slot
    /// pattern mirrors Qwen2: returns borrowed slice).
    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        self.logits = self.forward_prompt_inner(ids, start_pos, false)?;
        Ok(&self.logits)
    }

    /// Logits for every input position ([T][vocab]) — speculative verify.
    pub fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        self.forward_prompt_inner(ids, start_pos, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Batched prompt vs token loop on the tiny fixture (final-quality
    /// lane Q): prompt attention uses matmat, FFN dispatch is per-token
    /// in both paths; argmax must agree, maxdiff in measured class.
    #[test]
    fn prompt_matches_token_loop_tiny() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-qwen3moe.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny qwen3moe fixture missing at {path} — regenerate: python3 ../test-fixtures/mkmoe.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let ids = [1u32, 266, 265, 277, 277];
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Qwen3Moe::new(&m, cfg, 64).unwrap();
        let lb = batched.forward_prompt(&ids, 0).unwrap().to_vec();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Qwen3Moe::new(&m, cfg, 64).unwrap();
        let mut lt = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            lt = tok.forward_token(id, i).unwrap().to_vec();
        }
        let maxdiff = lb.iter().zip(&lt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("moe tiny prompt-vs-tokenloop argmax batched={} token={} maxdiff={maxdiff}",
            crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert!(maxdiff < 5e-5, "prompt-vs-tokenloop maxdiff {maxdiff} outside measured class (measured 4.3e-6)");
    }

    #[test]
    fn router_softmax_renorm() {
        let (mut idx, mut w) = (Vec::new(), Vec::new());
        moe_route(&[0.0, 1.0, 2.0, 3.0], 2, ExpertGating::Softmax, 0.0, 0.0, &mut idx, &mut w);
        assert_eq!(idx, vec![3, 2]);
        assert!((w[0] - 0.7310586).abs() < 1e-6 && (w[1] - 0.2689414).abs() < 1e-6, "{w:?}");
    }
    #[test]
    fn router_tie_break_and_eps_and_scale() {
        let (mut idx, mut w) = (Vec::new(), Vec::new());
        moe_route(&[1.0, 1.0, 0.0], 2, ExpertGating::Softmax, 0.0, 0.0, &mut idx, &mut w);
        assert_eq!(idx, vec![0, 1]);
        assert!((w[0] - 0.5).abs() < 1e-6 && (w[1] - 0.5).abs() < 1e-6);
        moe_route(&[0.0, 0.0], 2, ExpertGating::Softmax, 0.1, 0.0, &mut idx, &mut w);
        assert!((w[0] - 0.4545455).abs() < 1e-6, "{w:?}");
        moe_route(&[0.0, 1.0, 2.0], 2, ExpertGating::Softmax, 0.0, 2.5, &mut idx, &mut w);
        assert_eq!(idx, vec![2, 1]);
        assert!((w[0] - 1.8276464).abs() < 1e-6 && (w[1] - 0.6723536).abs() < 1e-6, "{w:?}");
    }
    #[test]
    fn router_sigmoid_and_sqrt_softplus() {
        let (mut idx, mut w) = (Vec::new(), Vec::new());
        moe_route(&[0.0, 2.0, -1.0], 2, ExpertGating::Sigmoid, 0.0, 0.0, &mut idx, &mut w);
        assert_eq!(idx, vec![1, 0]);
        assert!((w[0] - 0.6378903).abs() < 1e-6 && (w[1] - 0.3621097).abs() < 1e-6, "{w:?}");
        moe_route(&[0.0, 1.0], 2, ExpertGating::SqrtSoftplus, 0.0, 0.0, &mut idx, &mut w);
        assert_eq!(idx, vec![1, 0]);
        assert!((w[0] - 0.5792057).abs() < 1e-6 && (w[1] - 0.4207943).abs() < 1e-6, "{w:?}");
    }
    #[test]
    fn expert_slice_patterned() {
        // F32, rows=2 cols=3 (per expert 6 elems), 3 experts: values 0..18.
        let bytes: Vec<u8> = (0..18).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let s1 = expert_slice(&bytes, 0, 2, 3, 1, 3).unwrap();
        let got: Vec<f32> = s1.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        assert!(expert_slice(&bytes, 0, 2, 3, 3, 3).is_err());
        assert!(expert_slice(&bytes[..20], 0, 2, 3, 0, 3).is_err());
        // Q8_0: rows=1 cols=32 -> 34 B per expert.
        let q8 = vec![0u8; 34 * 2];
        assert_eq!(expert_slice(&q8, 8, 1, 32, 1, 2).unwrap().len(), 34);
    }

    /// Parallel-heads attention must be BITWISE identical to serial
    /// (mirrors gemma.rs test; env toggling is race-safe by construction).
    #[test]
    fn attn_parallel_bitwise_matches_serial_tiny() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-qwen3moe.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny qwen3moe fixture missing at {path} — regenerate: python3 ../test-fixtures/mkmoe.py");
        let ids: Vec<u32> = (0..600u32).map(|i| 1 + (i * 37) % 300).collect();
        let run_decode = |par: bool| -> Vec<f32> {
            unsafe { std::env::set_var("SQUEEZE_CPU_ATTN_PAR", if par { "1" } else { "0" }) };
            let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
            let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
            let mut g = Qwen3Moe::new(&m, cfg, 700).unwrap();
            let mut lg = Vec::new();
            for (pos, &id) in ids.iter().enumerate() {
                lg = g.forward_token(id, pos).unwrap().to_vec();
            }
            lg
        };
        let run_prompt = |par: bool| -> Vec<f32> {
            unsafe { std::env::set_var("SQUEEZE_CPU_ATTN_PAR", if par { "1" } else { "0" }) };
            let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
            let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
            let mut g = Qwen3Moe::new(&m, cfg, 700).unwrap();
            g.forward_prompt(&ids, 0).unwrap().to_vec()
        };
        assert_eq!(run_decode(false), run_decode(true),
            "parallel decode logits must be bitwise-identical to serial");
        assert_eq!(run_prompt(false), run_prompt(true),
            "parallel prefill logits must be bitwise-identical to serial");
        unsafe { std::env::remove_var("SQUEEZE_CPU_ATTN_PAR") };
    }
}
