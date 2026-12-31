//! Architecture config extracted from GGUF metadata (`{arch}.*` keys).
//! One generic struct serves the llama-family archs (qwen2/qwen3/llama…);
//! per-arch deviations (bias, sliding window, hybrid recurrent layers) are
//! recorded as Option fields and interpreted by each arch module in
//! `src/arch/`. Quantisation is orthogonal: kernels dispatch on tensor
//! ggml_type, never on arch.

use crate::gguf::{MetaValue, Model};

/// Per-layer attention kind. `Gdn` is reserved for hybrid GatedDeltaNet
/// layers (Qwen3.5-class) — parsed here so arch modules can branch on kind
/// instead of booleans; no module consumes it yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Full,
    Sliding,
    Gdn,
}

/// GatedDeltaNet (linear-attention) geometry from `{arch}.ssm.*` metadata
/// (Qwen3.5-class hybrid archs). `dt_rank` is Hv (value-head count) despite
/// the GGUF key name; `d_inner = Hv·dv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnCfg {
    pub d_conv: u64,
    pub d_state: u64,
    pub n_group: u64,
    pub dt_rank: u64,
    pub d_inner: u64,
}

/// Resolved tensor indices for one dense decoder layer (shared by CPU and
/// CUDA arch modules — resolution lives here exactly once, see R3).
#[derive(Debug, Clone, Copy)]
pub struct LayerTensors {
    pub attn_norm: usize, pub attn_q: usize, pub attn_q_b: Option<usize>,
    pub attn_q_norm: Option<usize>, pub attn_k_norm: Option<usize>,
    pub attn_k: usize, pub attn_k_b: Option<usize>, pub attn_v: usize, pub attn_v_b: Option<usize>,
    pub attn_out: usize, pub ffn_norm: usize, pub ffn_gate: usize, pub ffn_up: usize, pub ffn_down: usize,
    /// Gemma-style post-attention / post-FFN norm weights (None on qwen/llama).
    pub attn_post_norm: Option<usize>, pub ffn_post_norm: Option<usize>,
}

/// Resolve dense-layer tensor indices for blocks 0..block_count from a Model.
pub fn resolve_layers(m: &Model, block_count: u64) -> Result<Vec<LayerTensors>, String> {
    let idx = |name: &str| -> Result<usize, String> {
        m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
    };
    let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
    let mut layers = Vec::with_capacity(block_count as usize);
    for i in 0..block_count {
        let p = |s: &str| format!("blk.{i}.{s}");
        layers.push(LayerTensors {
            attn_norm: idx(&p("attn_norm.weight"))?,
            attn_q: idx(&p("attn_q.weight"))?, attn_q_b: idx_opt(&p("attn_q.bias")),
            attn_q_norm: idx_opt(&p("attn_q_norm.weight")), attn_k_norm: idx_opt(&p("attn_k_norm.weight")),
            attn_k: idx(&p("attn_k.weight"))?, attn_k_b: idx_opt(&p("attn_k.bias")),
            attn_v: idx(&p("attn_v.weight"))?, attn_v_b: idx_opt(&p("attn_v.bias")),
            attn_out: idx(&p("attn_output.weight"))?,
            ffn_norm: idx(&p("ffn_norm.weight"))?,
            ffn_gate: idx(&p("ffn_gate.weight"))?,
            ffn_up: idx(&p("ffn_up.weight"))?,
            ffn_down: idx(&p("ffn_down.weight"))?,
            // Gemma converters differ: llama.cpp tn() names vs ggml-org files
            // (post_attention_norm / post_ffw_norm) — accept both.
            attn_post_norm: idx_opt(&p("attn_post_norm.weight")).or_else(|| idx_opt(&p("post_attention_norm.weight"))),
            ffn_post_norm: idx_opt(&p("ffn_post_norm.weight")).or_else(|| idx_opt(&p("post_ffw_norm.weight"))),
        });
    }
    Ok(layers)
}

/// RoPE frequency scaling (`{arch}.rope.scaling.*` GGUF keys). Formulas
/// follow HF transformers modeling_rope_utils (linear/yarn/llama3).
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    None,
    Linear { factor: f64 },
    Yarn { factor: f64, orig_ctx: u64, attn_factor: f64, beta_fast: f64, beta_slow: f64 },
    Llama3 { factor: f64, low: f64, high: f64, orig_ctx: u64 },
    /// Longrope (Phi-3/Phi-4-mini): per-pair frequency divisors stored as
    /// GGUF tensors rope_factors_short/long.weight; short set applies at
    /// seq_len ≤ orig_ctx, long set above (HF _compute_longrope_parameters;
    /// llama.cpp selects by allocated ctx instead — consumers that need
    /// llama.cpp parity pass the allocated ctx as seq_len).
    Longrope { short_factors: Vec<f32>, long_factors: Vec<f32>, orig_ctx: u64, attn_factor: f32 },
}

/// Router gating function (`{arch}.expert_gating_func` GGUF U32 enum,
/// verified in llama-arch.cpp / gguf constants ExpertGatingFuncType).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGating {
    Softmax,
    Sigmoid,
    SqrtSoftplus,
}

/// Read a U32 metadata entry that writers may emit as a scalar or a
/// uniform per-layer array (llama.cpp `get_key_or_arr`); a non-uniform
/// array is a loud error (v1 assumes one value for all layers).
fn moe_u32(m: &Model, key: &str) -> Result<Option<u64>, String> {
    match m.meta(key) {
        None => Ok(None),
        Some(v) => {
            if let Some(x) = v.as_u64() { return Ok(Some(x)); }
            if let MetaValue::Array { elem_type, len, range } = v {
                let (et, ln, rg) = (*elem_type, *len as usize, range.clone());
                let bytes = m.bytes();
                let mut first: Option<u64> = None;
                for i in 0..ln {
                    let x = match et {
                        4 => u32::from_le_bytes(bytes[rg.start + i * 4..rg.start + i * 4 + 4].try_into().map_err(|_| format!("{key}: truncated"))?) as u64,
                        5 => i32::from_le_bytes(bytes[rg.start + i * 4..rg.start + i * 4 + 4].try_into().map_err(|_| format!("{key}: truncated"))?) as u64,
                        0 => bytes[rg.start + i] as u64,
                        10 => u64::from_le_bytes(bytes[rg.start + i * 8..rg.start + i * 8 + 8].try_into().map_err(|_| format!("{key}: truncated"))?),
                        other => return Err(format!("{key}: unsupported array elem type {other}")),
                    };
                    match first {
                        None => first = Some(x),
                        Some(f) if f != x => return Err(format!("{key}: non-uniform per-layer values unsupported in v1")),
                        _ => {}
                    }
                }
                Ok(first)
            } else {
                Ok(None)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ArchConfig {
    pub arch: String,
    pub context_length: u64,
    pub embedding_length: u64,
    pub block_count: u64,
    pub feed_forward_length: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub rope_freq_base: f64,
    pub norm_rms_eps: f64,
    /// Qwen2/Gemma-style attention biases present (attn_q/k/v.bias tensors).
    pub attn_bias: bool,
    pub sliding_window: Option<u64>,
    /// Per-layer attention kinds (len == block_count). Resolved from the
    /// GGUF pattern array when present, else HF defaults (see resolve_layer_kinds).
    pub layer_kinds: Vec<LayerKind>,
    /// Explicit head dim from `{arch}.attention.key_length` when written
    /// (Gemma-family); otherwise derived as embedding_length / head_count.
    pub head_dim_override: Option<u64>,
    /// Explicit value length (`{arch}.attention.value_length`) when written.
    /// Stored for arch modules that split K/V dims; dense modules assume
    /// value_length == key_length (true for qwen2/qwen3/llama/gemma3).
    pub value_length: Option<u64>,
    /// Separate RoPE freq base for SWA layers (`{arch}.rope.freq_base_swa`), if written.
    pub rope_freq_base_swa: Option<f64>,
    pub rope_scaling: RopeScaling,
    /// Attention-logit softcapping (`{arch}.attn_logit_softcapping`, Gemma2: 50).
    pub attn_logit_softcap: Option<f64>,
    /// Final-logit softcapping (`{arch}.final_logit_softcapping`, Gemma2: 30).
    pub final_logit_softcap: Option<f64>,
    pub expert_count: u64,
    /// Experts routed per token (`{arch}.expert_used_count`); 0 = unset.
    pub num_experts_per_tok: u64,
    /// Shared experts per layer (`{arch}.expert_shared_count`); 0 = none.
    pub expert_shared_count: u64,
    /// Per-expert FFN intermediate size (`{arch}.expert_feed_forward_length`).
    pub expert_ff_length: Option<u64>,
    /// Shared-expert FFN intermediate size, when written.
    pub expert_shared_ff_length: Option<u64>,
    /// Router weight scale (`{arch}.expert_weights_scale`); 0.0 or 1.0 = no-op
    /// (llama.cpp hparams default 0.0, graph applies only when != 0 and != 1).
    pub expert_weights_scale: f64,
    /// Router renorm epsilon (`{arch}.expert_weights_norm`); >0 selects
    /// weights/(sum+eps), else llama.cpp clamps the sum to f16 min-normal.
    pub expert_weights_norm_eps: f64,
    /// Router gating function (`{arch}.expert_gating_func`, U32 enum).
    pub expert_gating: ExpertGating,
    /// Trunk (executed) layer count: `block_count - nextn_predict_layers`.
    /// Equals `block_count` for archs without MTP blocks.
    pub trunk_layers: u64,
    /// MTP/NextN blocks appended past the trunk (`{arch}.nextn_predict_layers`).
    pub nextn_predict_layers: u64,
    /// Partial-rotary width (`{arch}.rope.dimension_count`); None = full hd.
    pub rope_dim_count: Option<u64>,
    /// MRoPE section lengths (`{arch}.rope.dimension_sections`), as written.
    pub rope_sections: Option<Vec<i32>>,
    /// Full-attention interval for hybrid archs (`{arch}.full_attention_interval`).
    pub full_attention_interval: Option<u64>,
    /// GDN geometry for hybrid archs (None on dense archs).
    pub gdn: Option<GdnCfg>,
    /// SWA-layer head dim (`{arch}.attention.key_length_swa`, Gemma4);
    /// None = use head_dim() for every layer.
    pub head_dim_swa: Option<u64>,
    /// SWA-layer rope width (`{arch}.rope.dimension_count_swa`, Gemma4).
    pub rope_dim_count_swa: Option<u64>,
    /// Trailing layers that share KV with an earlier layer
    /// (`{arch}.attention.shared_kv_layers`, Gemma4); 0 = every layer
    /// owns KV. Shared layers carry no K/V tensors (see kv_source).
    pub shared_kv_layers: u64,
    /// Per-layer embedding width (`{arch}.embedding_length_per_layer_input`,
    /// Gemma4 E2B/E4B); 0 = no per-layer embeddings.
    pub embd_per_layer: u64,
    /// Per-layer FFN intermediate sizes (len == block_count). GGUF writers
    /// emit `{arch}.feed_forward_length` as a scalar normally, but Gemma4
    /// shared-KV tail layers are double-wide (per-layer array).
    pub ff_lengths: Vec<u64>,
    /// Per-pair rope frequency divisors from a `rope_freqs.weight` tensor
    /// (llama3-style scaled GGUFs carry scaling in the tensor, not in
    /// metadata keys — llama.cpp consumes it via get_rope_factors).
    /// Applied in rope_freqs() when scaling is None. None = no tensor.
    pub rope_freq_divisors: Option<Vec<f32>>,
    /// NoPE layer step (SmolLM3: every Nth layer skips RoPE entirely);
    /// 0 = RoPE on every layer. From `{arch}.rope.no_rope_layer_step`
    /// metadata, else arch default (smollm3 = 4, mirroring llama.cpp).
    pub no_rope_layer_step: u64,
    /// RoPE pairing layout: llama/smollm3 GGUFs store Q/K interleaved
    /// (adjacent pairs, ggml LLAMA_ROPE_TYPE_NORM); qwen2/qwen3/phi3 store
    /// NeoX halves (LLAMA_ROPE_TYPE_NEOX). Arch-derived (llama.cpp switch
    /// in llama-model.cpp get_rope_type equivalent).
    pub rope_interleaved: bool,
}

/// Resolve per-layer SWA flags. Sources, in priority order:
/// 1. GGUF `{arch}.attention.sliding_window_pattern` (i32 0/1 per layer) —
///    written by conversion from HF `layer_types`.
/// 2. HF default for qwen2/qwen3: layers with index >= max_window_layers (28,
///    the HF Qwen2/Qwen3Config default) are sliding when a window is set.
///    (GGUFs converted from configs relying on HF defaults may carry an empty
///    pattern; llama.cpp treats that as all-dense — we follow HF instead.)
/// Window semantics (HF masking_utils): query p attends keys k with
/// `k > p - window` (and k <= p), i.e. start = max(0, p + 1 - window).
pub fn resolve_layer_kinds(
    arch: &str,
    block_count: u64,
    window: Option<u64>,
    gguf_pattern: Option<Vec<i32>>,
) -> Vec<LayerKind> {
    let n = block_count as usize;
    if window.is_none() {
        return vec![LayerKind::Full; n];
    }
    if let Some(p) = gguf_pattern {
        if p.len() == n {
            return p.iter().map(|&v| if v != 0 { LayerKind::Sliding } else { LayerKind::Full }).collect();
        }
    }
    match arch {
        "qwen2" | "qwen3" | "qwen3moe" => (0..n).map(|i| if i >= 28 { LayerKind::Sliding } else { LayerKind::Full }).collect(),
        // HF Gemma3Config default: sliding iff (i+1) % 6 != 0 (5 local : 1 global);
        // llama.cpp load_swa_pattern(ml, 6) agrees. Gemma4TextConfig has the
        // same 5:1 default (audit3 L3 / F3 leftover) — arm it identically
        // instead of falling through to all-Full on absent/malformed patterns.
        "gemma3" | "gemma4" => (0..n).map(|i| if (i + 1) % 6 != 0 { LayerKind::Sliding } else { LayerKind::Full }).collect(),
        // HF Gemma2Config default: sliding iff (i+1) % 2 == 1 (even layers local);
        // llama.cpp load_swa_pattern(ml, 2) agrees.
        "gemma2" => (0..n).map(|i| if i % 2 == 0 { LayerKind::Sliding } else { LayerKind::Full }).collect(),
        _ => vec![LayerKind::Full; n],
    }
}

/// Decode a bool-array metadata entry tolerantly (GGUF writers have emitted
/// BOOL, U8, I32 and U32 element types for layer-pattern arrays; llama.cpp
/// conversion writes Python bools). None when absent or undecodable.
fn bool_array(m: &Model, key: &str) -> Option<Vec<bool>> {
    let (elem, len, range) = match m.meta(key)? {
        MetaValue::Array { elem_type, len, range } => (*elem_type, *len as usize, range.clone()),
        _ => return None,
    };
    let bytes = m.bytes();
    let mut out = Vec::with_capacity(len);
    match elem {
        7 | 0 => { // BOOL / U8: one byte per element
            for i in 0..len { out.push(bytes[range.start + i] != 0); }
        }
        5 | 4 => { // I32 / U32
            for i in 0..len {
                let s = range.start + i * 4;
                out.push(u32::from_le_bytes(bytes[s..s + 4].try_into().ok()?) != 0);
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Qwen3.5 hybrid layer kinds. Priority (mirrors llama qwen35 loader):
/// `attention.recurrent_layers[]` (already normalised to trunk length by
/// the caller) → else `(i+1) % full_attention_interval != 0` is GDN.
/// Neither source present is a hard error: silently assuming all-Full
/// (the dense-arch fallback) would run recurrent weights as attention.
pub fn resolve_qwen35_kinds(
    trunk: usize,
    recurrent: Option<Vec<bool>>,
    interval: Option<u64>,
) -> Result<Vec<LayerKind>, String> {
    if let Some(p) = recurrent {
        if p.len() != trunk {
            return Err(format!("qwen35 recurrent_layers len {} != trunk layers {trunk}", p.len()));
        }
        return Ok(p.iter().map(|&r| if r { LayerKind::Gdn } else { LayerKind::Full }).collect());
    }
    match interval {
        Some(iv) if iv > 0 => Ok((0..trunk)
            .map(|i| if (i as u64 + 1) % iv == 0 { LayerKind::Full } else { LayerKind::Gdn })
            .collect()),
        _ => Err("qwen35: missing attention.recurrent_layers and full_attention_interval metadata".into()),
    }
}

/// Full-attention tensors of one hybrid trunk layer.
#[derive(Debug, Clone, Copy)]
pub struct FullTensors {
    pub attn_q: usize, pub attn_k: usize, pub attn_v: usize, pub attn_out: usize,
    pub attn_q_norm: Option<usize>, pub attn_k_norm: Option<usize>,
}

/// GDN tensors of one hybrid trunk layer. Fused-vs-split projection forms
/// are both resolved to named options (exactly one form per pair):
/// qkvz (fused qkv+gate) XOR (qkv + gate_z); beta_alpha XOR (beta + alpha).
#[derive(Debug, Clone, Copy)]
pub struct GdnTensors {
    /// Fused `attn_qkv_gate` (rows [q|k|v|z]); z is its trailing rows.
    pub qkvz: Option<usize>,
    pub qkv: Option<usize>, pub gate_z: Option<usize>,
    pub beta_alpha: Option<usize>, pub beta: Option<usize>, pub alpha: Option<usize>,
    pub conv1d: usize, pub dt_bias: usize, pub a: usize, pub norm: usize, pub out: usize,
}

/// Resolved tensors for one hybrid (qwen35 trunk) layer. Common fields on
/// every layer; exactly one of `full`/`gdn` is Some, per layer kind.
#[derive(Debug, Clone, Copy)]
pub struct HybridLayerTensors {
    pub attn_norm: usize, pub post_norm: usize,
    pub ffn_gate: usize, pub ffn_up: usize, pub ffn_down: usize,
    pub full: Option<FullTensors>,
    pub gdn: Option<GdnTensors>,
}

/// Resolve hybrid trunk-layer tensors (mirrors `resolve_layers`).
pub fn resolve_hybrid_layers(m: &Model, cfg: &ArchConfig) -> Result<Vec<HybridLayerTensors>, String> {
    let idx = |name: &str| -> Result<usize, String> {
        m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
    };
    let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
    let mut layers = Vec::with_capacity(cfg.trunk_layers as usize);
    for i in 0..cfg.trunk_layers as usize {
        let p = |s: &str| format!("blk.{i}.{s}");
        let mut layer = HybridLayerTensors {
            attn_norm: idx(&p("attn_norm.weight"))?,
            post_norm: idx_opt(&p("post_attention_norm.weight"))
                .or_else(|| idx_opt(&p("attn_post_norm.weight")))
                .ok_or_else(|| format!("missing tensor {}", p("post_attention_norm.weight")))?,
            ffn_gate: idx(&p("ffn_gate.weight"))?,
            ffn_up: idx(&p("ffn_up.weight"))?,
            ffn_down: idx(&p("ffn_down.weight"))?,
            full: None,
            gdn: None,
        };
        match cfg.layer_kind(i) {
            LayerKind::Gdn => {
                let qkvz = idx_opt(&p("attn_qkv_gate.weight"));
                let (qkv, gate_z) = if qkvz.is_some() {
                    (None, None)
                } else {
                    (Some(idx(&p("attn_qkv.weight"))?), Some(idx(&p("attn_gate.weight"))?))
                };
                let beta_alpha = idx_opt(&p("ssm_beta_alpha.weight"));
                let (beta, alpha) = if beta_alpha.is_some() {
                    (None, None)
                } else {
                    (Some(idx(&p("ssm_beta.weight"))?), Some(idx(&p("ssm_alpha.weight"))?))
                };
                layer.gdn = Some(GdnTensors {
                    qkvz, qkv, gate_z,
                    beta_alpha, beta, alpha,
                    conv1d: idx(&p("ssm_conv1d.weight"))?,
                    dt_bias: idx(&p("ssm_dt.bias"))?,
                    a: idx(&p("ssm_a"))?,
                    norm: idx(&p("ssm_norm.weight"))?,
                    out: idx(&p("ssm_out.weight"))?,
                });
            }
            _ => {
                if idx_opt(&p("attn_q.weight")).is_none() && idx_opt(&p("attn_qkv.weight")).is_some() {
                    return Err(format!("{}: fused attn_qkv without separate attn_q is not supported (v1)", p("attn_qkv.weight")));
                }
                layer.full = Some(FullTensors {
                    attn_q: idx(&p("attn_q.weight"))?,
                    attn_k: idx(&p("attn_k.weight"))?,
                    attn_v: idx(&p("attn_v.weight"))?,
                    attn_out: idx(&p("attn_output.weight"))?,
                    attn_q_norm: idx_opt(&p("attn_q_norm.weight")),
                    attn_k_norm: idx_opt(&p("attn_k_norm.weight")),
                });
            }
        }
        layers.push(layer);
    }
    Ok(layers)
}

/// Resolved MTP (NextN) draft block at `blk.{trunk}`: one standard
/// full-attention layer (LayerTensors-shaped; its pre-FFN norm tensor is
/// `post_attention_norm`, stored in both `ffn_norm` and `attn_post_norm`)
/// plus the nextn projection tensors. `shared_head_norm` /
/// `embed_tokens` / `shared_head_head` are optional with tied fallbacks
/// to trunk `output_norm` / `token_embd` / `output` (resolved in-module).
#[derive(Debug, Clone, Copy)]
pub struct MtpTensors {
    pub layer: LayerTensors,
    pub eh_proj: usize,
    pub enorm: usize,
    pub hnorm: usize,
    pub shared_head_norm: Option<usize>,
    pub embed_tokens: Option<usize>,
    pub shared_head_head: Option<usize>,
}

/// Resolve the single-block MTP head. Gate: `nextn_predict_layers == 1`
/// (0 = trunk-only file; >1 multi-head chains are loud-ignored — they need
/// per-head KV state, deferred). Required tensors missing with nextn == 1
/// is a hard error (broken/partial conversion).
pub fn resolve_mtp_block(m: &Model, cfg: &ArchConfig) -> Result<Option<MtpTensors>, String> {
    if cfg.nextn_predict_layers != 1 {
        if cfg.nextn_predict_layers > 1 {
            eprintln!("squeeze: nextn_predict_layers={} > 1 not supported (chained MTP heads deferred); ignoring MTP block", cfg.nextn_predict_layers);
        }
        return Ok(None);
    }
    let i = cfg.trunk_layers as usize;
    let idx = |name: &str| -> Result<usize, String> {
        m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
    };
    let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
    let idx_any = |names: &[&str]| names.iter().find_map(|n| idx_opt(n));
    let p = |s: &str| format!("blk.{i}.{s}");
    let post_norm = idx_opt(&p("post_attention_norm.weight"))
        .or_else(|| idx_opt(&p("attn_post_norm.weight")))
        .ok_or_else(|| format!("missing tensor {}", p("post_attention_norm.weight")))?;
    Ok(Some(MtpTensors {
        layer: LayerTensors {
            attn_norm: idx(&p("attn_norm.weight"))?,
            attn_q: idx(&p("attn_q.weight"))?, attn_q_b: idx_opt(&p("attn_q.bias")),
            attn_q_norm: idx_opt(&p("attn_q_norm.weight")), attn_k_norm: idx_opt(&p("attn_k_norm.weight")),
            attn_k: idx(&p("attn_k.weight"))?, attn_k_b: idx_opt(&p("attn_k.bias")),
            attn_v: idx(&p("attn_v.weight"))?, attn_v_b: idx_opt(&p("attn_v.bias")),
            attn_out: idx(&p("attn_output.weight"))?,
            ffn_norm: post_norm,
            ffn_gate: idx(&p("ffn_gate.weight"))?,
            ffn_up: idx(&p("ffn_up.weight"))?,
            ffn_down: idx(&p("ffn_down.weight"))?,
            attn_post_norm: Some(post_norm),
            ffn_post_norm: None,
        },
        eh_proj: idx(&p("nextn.eh_proj.weight"))?,
        enorm: idx(&p("nextn.enorm.weight"))?,
        hnorm: idx(&p("nextn.hnorm.weight"))?,
        shared_head_norm: idx_opt(&p("nextn.shared_head_norm.weight")),
        embed_tokens: idx_any(&[&p("nextn.embed_tokens.weight"), &p("nextn.embed_tokens")]),
        shared_head_head: idx_any(&[&p("nextn.shared_head_head.weight"), &p("nextn.shared_head_head")]),
    }))
}

/// Derived GDN geometry for qwen35-class hybrid archs (shared by the CPU
/// and CUDA modules — computed exactly once here, see R3/R4 dedup).
/// `dk == dv` is asserted (v1; llama.cpp asserts the same).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnGeom {
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_dim: usize,
    pub d_conv: usize,
}

/// Derive + validate GDN geometry from `cfg.gdn` (presence, non-degenerate
/// values, `inner_size` divisibility, `dk == dv`). Both qwen35 backends call
/// this at construction (before any backend-specific pool/GPU setup, so
/// error precedence matches the pre-dedup modules).
pub fn gdn_geometry(cfg: &ArchConfig) -> Result<GdnGeom, String> {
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
    // Kernel geometry bounds (audit3 M2): q35_conv_kernel stages taps/history
    // in fixed stack arrays (taps[8]/hs[7] in cuda_kernels.cu) and
    // q35_scan_kernel covers one dv row per thread at block=128 (scan2
    // templates exist only for dk 16/128). Beyond these the kernels would
    // silently overflow/drop work, so reject loudly at config time.
    if g.d_conv > 8 {
        return Err(format!("qwen35: conv kernel size {} exceeds bound 8 (q35_conv_kernel tap/history arrays)", g.d_conv));
    }
    if dv > 128 {
        return Err(format!("qwen35: head_v_dim {dv} exceeds bound 128 (q35_scan_kernel block=128 dv-row coverage)"));
    }
    let (key_dim, value_dim) = (hk * dk, hv * dv);
    Ok(GdnGeom {
        hk, hv, dk, dv, key_dim, value_dim,
        conv_dim: 2 * key_dim + value_dim,
        d_conv: g.d_conv as usize,
    })
}

/// Result of qwen35 tensor-geometry validation: the dimensions both
/// backends need plus per-layer KV/GDN slot assignments.
#[derive(Debug, Clone)]
pub struct Qwen35Validated {
    pub kv_dim: usize,
    pub q_dim: usize,
    pub n_rot: usize,
    pub kv_slot_of_layer: Vec<Option<usize>>,
    pub gdn_slot_of_layer: Vec<Option<usize>>,
    pub n_full: usize,
    pub n_gdn: usize,
}

fn tensor_dims(m: &Model, ti: usize) -> (usize, usize) {
    let t = &m.tensors()[ti];
    (t.dims[0] as usize, if t.n_dims > 1 { t.dims[1] as usize } else { 1 })
}

fn expect_tensor_rows(m: &Model, ti: usize, what: &str, rows: usize) -> Result<(), String> {
    let (_, r) = tensor_dims(m, ti);
    if r != rows {
        return Err(format!("{what}: expected {rows} rows, tensor {} has {r}", m.tensors()[ti].name));
    }
    Ok(())
}

/// Validate qwen35 tensor geometry (per-layer projection row counts, conv /
/// out dims, small-weight types, MTP block dims) and collect KV/GDN slots.
/// Shared by CPU and CUDA modules — the tensor-shape contract lives here
/// exactly once. Weight *loading* stays in each backend module.
pub fn validate_qwen35_tensors(
    m: &Model,
    cfg: &ArchConfig,
    layers: &[HybridLayerTensors],
    mtp: &Option<MtpTensors>,
    vocab: usize,
    geom: &GdnGeom,
) -> Result<Qwen35Validated, String> {
    let (hv, conv_dim, value_dim, d_conv) =
        (geom.hv, geom.conv_dim, geom.value_dim, geom.d_conv);
    let key_dim = geom.key_dim;
    let embd = cfg.embedding_length as usize;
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
    let mut kv_slot_of_layer = Vec::with_capacity(layers.len());
    let mut gdn_slot_of_layer = Vec::with_capacity(layers.len());
    let mut n_full = 0usize;
    let mut n_gdn = 0usize;
    for (li, l) in layers.iter().enumerate() {
        match cfg.layer_kind(li) {
            LayerKind::Gdn => {
                let gt = l.gdn.expect("resolver sets gdn for Gdn layers");
                if let Some(ti) = gt.qkvz {
                    expect_tensor_rows(m, ti, "attn_qkv_gate", 2 * key_dim + 2 * value_dim)?;
                } else {
                    expect_tensor_rows(m, gt.qkv.unwrap(), "attn_qkv", conv_dim)?;
                    expect_tensor_rows(m, gt.gate_z.unwrap(), "attn_gate", value_dim)?;
                }
                if let Some(ti) = gt.beta_alpha {
                    expect_tensor_rows(m, ti, "ssm_beta_alpha", 2 * hv)?;
                } else {
                    expect_tensor_rows(m, gt.beta.unwrap(), "ssm_beta", hv)?;
                    expect_tensor_rows(m, gt.alpha.unwrap(), "ssm_alpha", hv)?;
                }
                let (cc, cr) = tensor_dims(m, gt.conv1d);
                if cc != d_conv || cr != conv_dim {
                    return Err(format!("ssm_conv1d blk.{li}: expected dims [{d_conv}, {conv_dim}], got [{cc}, {cr}]"));
                }
                let (oc, orr) = tensor_dims(m, gt.out);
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
                expect_tensor_rows(m, f.attn_q, "attn_q", 2 * q_dim)?;
                expect_tensor_rows(m, f.attn_k, "attn_k", kv_dim)?;
                expect_tensor_rows(m, f.attn_v, "attn_v", kv_dim)?;
                let (oc, _) = tensor_dims(m, f.attn_out);
                if oc != q_dim {
                    return Err(format!("attn_output blk.{li}: expected cols {q_dim}, got {oc}"));
                }
                kv_slot_of_layer.push(Some(n_full));
                gdn_slot_of_layer.push(None);
                n_full += 1;
            }
        }
    }
    if let Some(mt) = mtp {
        let l = &mt.layer;
        expect_tensor_rows(m, l.attn_q, "mtp attn_q", 2 * q_dim)?;
        expect_tensor_rows(m, l.attn_k, "mtp attn_k", kv_dim)?;
        expect_tensor_rows(m, l.attn_v, "mtp attn_v", kv_dim)?;
        let (oc, _) = tensor_dims(m, l.attn_out);
        if oc != q_dim {
            return Err(format!("mtp attn_output: expected cols {q_dim}, got {oc}"));
        }
        let (ec, er) = tensor_dims(m, mt.eh_proj);
        if ec != 2 * embd || er != embd {
            return Err(format!("nextn.eh_proj: expected dims [{}, {embd}], got [{ec}, {er}]", 2 * embd));
        }
        for (ti, what) in [(mt.enorm, "nextn.enorm"), (mt.hnorm, "nextn.hnorm")] {
            let (c1, _) = tensor_dims(m, ti);
            if c1 != embd {
                return Err(format!("{what}: expected len {embd}, got {c1}"));
            }
        }
        if let Some(ti) = mt.shared_head_norm {
            let (c1, _) = tensor_dims(m, ti);
            if c1 != embd {
                return Err(format!("nextn.shared_head_norm: expected len {embd}, got {c1}"));
            }
        }
        for (oti, what) in [(mt.embed_tokens, "nextn.embed_tokens"), (mt.shared_head_head, "nextn.shared_head_head")] {
            if let Some(ti) = oti {
                let (c1, r1) = tensor_dims(m, ti);
                if c1 != embd || r1 != vocab {
                    return Err(format!("{what}: expected dims [{embd}, {vocab}], got [{c1}, {r1}]"));
                }
            }
        }
    }
    Ok(Qwen35Validated { kv_dim, q_dim, n_rot, kv_slot_of_layer, gdn_slot_of_layer, n_full, n_gdn })
}

/// Per-layer FFN lengths from `{arch}.feed_forward_length`: scalar →
/// broadcast; per-layer array (Gemma4 shared-KV tail is double-wide) →
/// as written, loud error on length mismatch.
fn ff_lengths_for(m: &Model, arch: &str, block_count: u64) -> Result<Vec<u64>, String> {
    let key = format!("{arch}.feed_forward_length");
    let n = block_count as usize;
    match m.meta(&key) {
        None => Ok(vec![0; n]),
        Some(v) => {
            if let Some(x) = v.as_u64() { return Ok(vec![x; n]); }
            if let MetaValue::Array { elem_type, len, range } = v {
                let (et, ln, rg) = (*elem_type, *len as usize, range.clone());
                if ln != n {
                    return Err(format!("{key}: per-layer length {ln} != block_count {n}"));
                }
                let bytes = m.bytes();
                let mut out = Vec::with_capacity(ln);
                for i in 0..ln {
                    let x = match et {
                        4 => u32::from_le_bytes(bytes[rg.start + i * 4..rg.start + i * 4 + 4].try_into().map_err(|_| format!("{key}: truncated"))?) as u64,
                        5 => i32::from_le_bytes(bytes[rg.start + i * 4..rg.start + i * 4 + 4].try_into().map_err(|_| format!("{key}: truncated"))?) as u64,
                        10 => u64::from_le_bytes(bytes[rg.start + i * 8..rg.start + i * 8 + 8].try_into().map_err(|_| format!("{key}: truncated"))?),
                        other => return Err(format!("{key}: unsupported array elem type {other}")),
                    };
                    out.push(x);
                }
                Ok(out)
            } else {
                Ok(vec![0; n])
            }
        }
    }
}

/// Resolved tensors for one Gemma4 layer. K/V (and K-norm) exist only on
/// KV-owning layers; shared-KV layers read the source layer's KV
/// (see ArchConfig::kv_source).
#[derive(Debug, Clone, Copy)]
pub struct Gemma4LayerTensors {
    pub attn_norm: usize, pub attn_q: usize,
    pub attn_q_norm: Option<usize>,
    pub attn_k: Option<usize>, pub attn_k_norm: Option<usize>, pub attn_v: Option<usize>,
    pub attn_out: usize,
    pub attn_post_norm: usize,
    pub ffn_norm: usize, pub ffn_gate: usize, pub ffn_up: usize, pub ffn_down: usize,
    pub ffn_post_norm: usize,
    pub out_scale: Option<usize>,
    pub per_layer_inp_gate: Option<usize>, pub per_layer_proj: Option<usize>,
    pub per_layer_post_norm: Option<usize>,
}

/// Resolved Gemma4 globals (per-layer embeddings + shared rope_freqs).
#[derive(Debug, Clone, Copy)]
pub struct Gemma4Globals {
    pub per_layer_tok_embd: Option<usize>,
    pub per_layer_model_proj: Option<usize>,
    pub per_layer_proj_norm: Option<usize>,
    /// Precomputed proportional-rope inv frequencies for full layers
    /// (len head_dim_full/2); None when the file has no such tensor.
    pub rope_freqs: Option<usize>,
}

/// Resolve Gemma4 layer/global tensors (mirrors resolve_layers /
/// resolve_hybrid_layers). Shared-KV layers must lack K/V tensors;
/// KV-owning layers must have them — mismatches are loud errors.
pub fn resolve_gemma4_layers(m: &Model, cfg: &ArchConfig) -> Result<(Vec<Gemma4LayerTensors>, Gemma4Globals), String> {
    let idx = |name: &str| -> Result<usize, String> {
        m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
    };
    let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
    let mut layers = Vec::with_capacity(cfg.block_count as usize);
    for i in 0..cfg.block_count as usize {
        let p = |s: &str| format!("blk.{i}.{s}");
        let own_kv = cfg.has_kv(i);
        let (attn_k, attn_k_norm, attn_v) = if own_kv {
            (Some(idx(&p("attn_k.weight"))?), idx_opt(&p("attn_k_norm.weight")), Some(idx(&p("attn_v.weight"))?))
        } else {
            if idx_opt(&p("attn_k.weight")).is_some() || idx_opt(&p("attn_v.weight")).is_some() {
                return Err(format!("gemma4 layer {i}: shared-KV layer carries K/V tensors (unexpected layout)"));
            }
            (None, None, None)
        };
        layers.push(Gemma4LayerTensors {
            attn_norm: idx(&p("attn_norm.weight"))?,
            attn_q: idx(&p("attn_q.weight"))?,
            attn_q_norm: idx_opt(&p("attn_q_norm.weight")),
            attn_k, attn_k_norm, attn_v,
            attn_out: idx(&p("attn_output.weight"))?,
            attn_post_norm: idx_opt(&p("attn_post_norm.weight"))
                .or_else(|| idx_opt(&p("post_attention_norm.weight")))
                .ok_or_else(|| format!("missing tensor {}", p("post_attention_norm.weight")))?,
            ffn_norm: idx(&p("ffn_norm.weight"))?,
            ffn_gate: idx(&p("ffn_gate.weight"))?,
            ffn_up: idx(&p("ffn_up.weight"))?,
            ffn_down: idx(&p("ffn_down.weight"))?,
            ffn_post_norm: idx_opt(&p("ffn_post_norm.weight"))
                .or_else(|| idx_opt(&p("post_ffw_norm.weight")))
                .ok_or_else(|| format!("missing tensor {}", p("post_ffw_norm.weight")))?,
            out_scale: idx_opt(&p("layer_output_scale.weight")),
            per_layer_inp_gate: idx_opt(&p("inp_gate.weight")),
            per_layer_proj: idx_opt(&p("proj.weight")),
            per_layer_post_norm: idx_opt(&p("post_norm.weight")),
        });
    }
    let globals = Gemma4Globals {
        per_layer_tok_embd: idx_opt("per_layer_token_embd.weight"),
        per_layer_model_proj: idx_opt("per_layer_model_proj.weight"),
        per_layer_proj_norm: idx_opt("per_layer_proj_norm.weight"),
        rope_freqs: idx_opt("rope_freqs.weight"),
    };
    if cfg.embd_per_layer > 0
        && (globals.per_layer_tok_embd.is_none() || globals.per_layer_model_proj.is_none() || globals.per_layer_proj_norm.is_none()) {
        return Err("gemma4: embedding_length_per_layer_input > 0 but per-layer embedding tensors missing".into());
    }
    Ok((layers, globals))
}

/// Gemma4 proportional-rope rotated width for full layers, derived from
/// the GGUF `rope_freqs.weight` divisor tensor (1.0 = rotated pair,
/// huge = identity): rotated pairs = leading entries equal to 1.0.
/// Falls back to the full-layer head dim when the tensor is absent.
pub fn gemma4_rope_dim_full(m: &Model, cfg: &ArchConfig, globals: &Gemma4Globals) -> Result<usize, String> {
    match globals.rope_freqs {
        Some(ti) => {
            let t = &m.tensors()[ti];
            let n = t.dims[0] as usize;
            let mut ff = vec![0f32; n];
            crate::quant::dequant_row(t.ty, m.tensor_bytes(t), &mut ff).map_err(|e| format!("rope_freqs: {e}"))?;
            let rotated_pairs = ff.iter().take_while(|&&v| v == 1.0).count();
            if rotated_pairs == 0 { return Err("gemma4: rope_freqs has no rotated pairs".into()); }
            Ok(2 * rotated_pairs)
        }
        None => Ok(cfg.head_dim() as usize),
    }
}

impl ArchConfig {
    pub fn from_model(m: &Model) -> Result<Self, String> {
        let arch = m.get_str("general.architecture")
            .ok_or("missing general.architecture")?.to_string();
        let get = |suffix: &str| m.get_u64(&format!("{arch}.{suffix}"));
        let req = |suffix: &str| get(suffix).ok_or_else(|| format!("missing {arch}.{suffix}"));
        let eps = m.get_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .or_else(|| m.get_f64(&format!("{arch}.attention.norm_rms_epsilon")))
            .or_else(|| m.get_f64(&format!("{arch}.norm_rms_epsilon")))
            .unwrap_or(1e-5);
        let rope = m.get_f64(&format!("{arch}.rope.freq_base"))
            .or_else(|| m.get_f64(&format!("{arch}.rope_theta")))
            .or_else(|| m.get_f64(&format!("{arch}.rope.theta")))
            .unwrap_or(10_000.0);
        // GGUF writers only emit sliding_window when SWA is enabled for the
        // file (llama.cpp conversion qwen.py; llama loader reads it bare), so
        // presence of the key means "window set" — no bool gate.
        let sliding = m.get_u64(&format!("{arch}.attention.sliding_window"))
            .or_else(|| m.get_u64(&format!("{arch}.sliding_window_size")));
        let block_count = req("block_count")?;
        let context_length = req("context_length")?;
        // Rope scaling (GGUF keys per llama-arch.cpp). Dynamic/longrope are
        // loud errors (not silently mis-computed); llama3-scaled GGUFs from
        // llama.cpp conversion encode as yarn, "llama3" accepted for others.
        let scaling_type = m.get_str(&format!("{arch}.rope.scaling.type")).unwrap_or("none");
        let scaling_factor = m.get_f64(&format!("{arch}.rope.scaling.factor")).unwrap_or(1.0);
        let scaling_orig = m.get_u64(&format!("{arch}.rope.scaling.original_context_length")).unwrap_or(context_length);
        let mscale = |factor: f64, ms: f64| if factor <= 1.0 { 1.0 } else { 0.1 * ms * factor.ln() + 1.0 };
        let rope_scaling = match scaling_type {
            "none" | "" => RopeScaling::None,
            "linear" => RopeScaling::Linear { factor: scaling_factor },
            "yarn" => {
                let ext = m.get_f64(&format!("{arch}.rope.scaling.yarn_ext_factor")).unwrap_or(0.0);
                let yarn_attn = m.get_f64(&format!("{arch}.rope.scaling.yarn_attn_factor"));
                let log_mul = m.get_f64(&format!("{arch}.rope.scaling.yarn_log_multiplier")).unwrap_or(0.0);
                let attn_factor = if ext == 0.0 {
                    yarn_attn.unwrap_or_else(|| mscale(scaling_factor, 1.0))
                } else if log_mul > 0.0 {
                    mscale(scaling_factor, 1.0) / mscale(scaling_factor, log_mul)
                } else {
                    mscale(scaling_factor, 1.0)
                };
                RopeScaling::Yarn {
                    factor: scaling_factor,
                    orig_ctx: scaling_orig,
                    attn_factor,
                    beta_fast: m.get_f64(&format!("{arch}.rope.scaling.yarn_beta_fast")).unwrap_or(32.0),
                    beta_slow: m.get_f64(&format!("{arch}.rope.scaling.yarn_beta_slow")).unwrap_or(1.0),
                }
            }
            "llama3" => RopeScaling::Llama3 {
                factor: scaling_factor,
                low: m.get_f64(&format!("{arch}.rope.scaling.low_freq_factor")).unwrap_or(1.0),
                high: m.get_f64(&format!("{arch}.rope.scaling.high_freq_factor")).unwrap_or(4.0),
                orig_ctx: scaling_orig,
            },
            other => return Err(format!("unsupported rope scaling type: {other}")),
        };
        // Longrope (Phi-3/Phi-4-mini): GGUFs carry rope_factors_short/long
        // tensors (per rotary-pair divisors) instead of a scaling.type key.
        // Presence of both tensors selects Longrope (mirrors llama.cpp
        // phi3 loader + HF _compute_longrope_parameters).
        let read_f32_tensor = |name: &str| -> Result<Option<Vec<f32>>, String> {
            match m.tensor(name) {
                None => Ok(None),
                Some(t) => {
                    let n = t.dims[0] as usize;
                    let mut v = vec![0.0f32; n];
                    crate::quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v)
                        .map_err(|e| format!("{name}: {e}"))?;
                    Ok(Some(v))
                }
            }
        };
        let rope_scaling = match (read_f32_tensor("rope_factors_short.weight")?,
                                  read_f32_tensor("rope_factors_long.weight")?) {
            (Some(short_factors), Some(long_factors)) => {
                let orig_ctx = scaling_orig.max(1);
                let attn_factor = m.get_f64(&format!("{arch}.rope.scaling.attn_factor"))
                    .map(|a| a as f32)
                    .unwrap_or_else(|| {
                        let f = context_length as f64 / orig_ctx as f64;
                        if f <= 1.0 { 1.0 } else { (1.0 + f.ln() / (orig_ctx as f64).ln()).sqrt() as f32 }
                    });
                if short_factors.len() != long_factors.len() || short_factors.is_empty() {
                    return Err("rope_factors_short/long length mismatch".into());
                }
                if short_factors.iter().chain(long_factors.iter())
                    .any(|x| !x.is_finite() || *x <= 0.0) {
                    return Err("rope_factors must be finite and positive".into());
                }
                RopeScaling::Longrope { short_factors, long_factors, orig_ctx, attn_factor }
            }
            (s, l) if s.is_some() || l.is_some() => {
                return Err("rope_factors_short/long must both be present for longrope".into());
            }
            _ => rope_scaling,
        };
        // rope_freqs.weight divisors (llama3-style tensor scaling; only for
        // dense llama-family archs — gemma4 consumes its tensor separately
        // via gemma4_rope_dim_full and must not be double-applied).
        let rope_freq_divisors: Option<Vec<f32>> =
            if matches!(rope_scaling, RopeScaling::None)
                && matches!(arch.as_str(), "llama" | "qwen2" | "qwen3" | "smollm3" | "phi3") {
                match read_f32_tensor("rope_freqs.weight")? {
                    Some(v) => {
                        if v.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                            return Err("rope_freqs.weight must be finite and positive".into());
                        }
                        Some(v)
                    }
                    None => None,
                }
            } else { None };
        let no_rope_layer_step: u64 = get("rope.no_rope_layer_step")
            .or_else(|| get("attention.no_rope_layer_step"))
            .unwrap_or(if arch == "smollm3" { 4 } else { 0 });
        let nextn_predict_layers = get("nextn_predict_layers").unwrap_or(0);
        let trunk_layers = block_count.saturating_sub(nextn_predict_layers);
        let (layer_kinds, rope_dim_count, rope_sections, full_attention_interval, gdn) = if arch == "qwen35" {
            if trunk_layers == 0 {
                return Err("qwen35: trunk_layers == 0 (nextn_predict_layers >= block_count)".into());
            }
            let interval = get("full_attention_interval");
            // Conversion pads recurrent_layers to block_count (MTP entries
            // false); llama reads n_layer_all entries. Accept both lengths.
            let recurrent = bool_array(m, &format!("{arch}.attention.recurrent_layers")).map(|mut v| {
                if v.len() as u64 == block_count && block_count != trunk_layers {
                    v.truncate(trunk_layers as usize);
                }
                v
            });
            let kinds = resolve_qwen35_kinds(trunk_layers as usize, recurrent, interval)?;
            let dim_count = get("rope.dimension_count");
            let sections = m.i32_array(&format!("{arch}.rope.dimension_sections"));
            if let (Some(dc), Some(sec)) = (dim_count, &sections) {
                let sum: i32 = sec.iter().sum();
                if sum as u64 * 2 != dc {
                    return Err(format!("qwen35: rope.dimension_sections sum {sum} != dimension_count/2 ({})", dc / 2));
                }
            }
            let gdn_cfg = GdnCfg {
                d_conv: get("ssm.conv_kernel").ok_or("qwen35: missing ssm.conv_kernel")?,
                d_state: get("ssm.state_size").ok_or("qwen35: missing ssm.state_size")?,
                n_group: get("ssm.group_count").ok_or("qwen35: missing ssm.group_count")?,
                dt_rank: get("ssm.time_step_rank").ok_or("qwen35: missing ssm.time_step_rank")?,
                d_inner: get("ssm.inner_size").ok_or("qwen35: missing ssm.inner_size")?,
            };
            (kinds, dim_count, sections, interval, Some(gdn_cfg))
        } else {
            // Writers vary the element type (gemma4 files emit BOOL/1-byte
            // here; gemma3/qwen emit I32) — accept both via bool_array.
            let gguf_pattern = m.i32_array(&format!("{arch}.attention.sliding_window_pattern"))
                .or_else(|| bool_array(m, &format!("{arch}.attention.sliding_window_pattern"))
                    .map(|v| v.iter().map(|&b| if b { 1 } else { 0 }).collect()));
            let kinds = resolve_layer_kinds(&arch, block_count, sliding, gguf_pattern);
            (kinds, get("rope.dimension_count"),
             m.i32_array(&format!("{arch}.rope.dimension_sections")),
             get("full_attention_interval"), None)
        };
        let head_count = req("attention.head_count")?;
        let cfg = ArchConfig {
            arch: arch.clone(),
            context_length,
            embedding_length: req("embedding_length")?,
            block_count,
            feed_forward_length: get("feed_forward_length").unwrap_or(0),
            head_count,
            // Missing key defaults to MHA (llama.cpp loader behavior)
            // instead of 0, which zero-sized every KV buffer (audit F3).
            head_count_kv: get("attention.head_count_kv").unwrap_or(head_count),
            rope_freq_base: rope,
            norm_rms_eps: eps,
            attn_bias: m.tensor("blk.0.attn_q.bias").is_some(),
            sliding_window: sliding,
            layer_kinds,
            head_dim_override: get("attention.key_length"),
            value_length: get("attention.value_length"),
            // Gemma3 converters omit freq_base_swa; HF default local theta is
            // 10000 (llama.cpp hparams default likewise) — supply it so local
            // layers don't inherit the global 1e6 base.
            rope_scaling,
            rope_freq_base_swa: m.get_f64(&format!("{arch}.rope.freq_base_swa"))
                .or(if arch == "gemma3" && sliding.is_some() { Some(10_000.0) } else { None }),
            attn_logit_softcap: m.get_f64(&format!("{arch}.attn_logit_softcapping")),
            final_logit_softcap: m.get_f64(&format!("{arch}.final_logit_softcapping")),
            expert_count: get("expert_count").unwrap_or(1),
            num_experts_per_tok: moe_u32(m, &format!("{arch}.expert_used_count"))?.unwrap_or(0),
            expert_shared_count: moe_u32(m, &format!("{arch}.expert_shared_count"))?.unwrap_or(0),
            expert_ff_length: moe_u32(m, &format!("{arch}.expert_feed_forward_length"))?,
            expert_shared_ff_length: moe_u32(m, &format!("{arch}.expert_shared_feed_forward_length"))?,
            expert_weights_scale: m.get_f64(&format!("{arch}.expert_weights_scale")).unwrap_or(0.0),
            expert_weights_norm_eps: m.get_f64(&format!("{arch}.expert_weights_norm")).unwrap_or(0.0),
            expert_gating: match get("expert_gating_func").unwrap_or(1) {
                1 => ExpertGating::Softmax,
                2 => ExpertGating::Sigmoid,
                4 => ExpertGating::SqrtSoftplus,
                other => return Err(format!("unsupported expert_gating_func {other} (1=softmax, 2=sigmoid, 4=sqrt_softplus)")),
            },
            trunk_layers,
            nextn_predict_layers,
            rope_dim_count,
            rope_sections,
            full_attention_interval,
            gdn,
            head_dim_swa: get("attention.key_length_swa"),
            rope_dim_count_swa: get("rope.dimension_count_swa"),
            shared_kv_layers: get("attention.shared_kv_layers").unwrap_or(0),
            embd_per_layer: get("embedding_length_per_layer_input").unwrap_or(0),
            ff_lengths: ff_lengths_for(m, &arch, block_count)?,
            rope_freq_divisors,
            no_rope_layer_step,
            rope_interleaved: matches!(arch.as_str(), "llama" | "smollm3"),
        };
        // F2 partial-rotary coverage: qwen2/qwen3/llama/smollm3 (CPU trunk),
        // phi3 and qwen35 consume rope_dim_count; every other arch applies
        // full rotary today — reject partial files loudly instead of
        // silently rotating the wrong width. (CUDA qwen2 trunk guards at
        // its constructor; gemma4 SWA width likewise unhandled.)
        if let Some(dc) = cfg.rope_dim_count {
            let hd = cfg.head_dim();
            if dc < hd && !matches!(arch.as_str(), "qwen2" | "qwen3" | "llama" | "smollm3" | "phi3" | "qwen35") {
                return Err(format!("{arch}: rope dimension_count {dc} < head_dim {hd}: partial rotary not supported by this arch module (F2 guard)"));
            }
        }
        if arch == "gemma4" {
            if let Some(sdc) = cfg.rope_dim_count_swa {
                let hd_swa = cfg.head_dim_swa.unwrap_or(cfg.head_dim());
                if sdc < hd_swa {
                    return Err(format!("gemma4: rope dimension_count_swa {sdc} < head_dim_swa {hd_swa}: partial SWA rotary not supported (F2 guard)"));
                }
            }
        }
        Ok(cfg)
    }
    /// Is layer `li` a NoPE layer (RoPE skipped entirely)?
    pub fn is_no_rope_layer(&self, li: usize) -> bool {
        self.no_rope_layer_step > 0 && (li as u64 + 1) % self.no_rope_layer_step == 0
    }
    pub fn head_dim(&self) -> u64 {
        self.head_dim_override.unwrap_or(self.embedding_length / self.head_count.max(1))
    }
    /// Head dim for one layer (Gemma4: SWA layers use key_length_swa).
    pub fn head_dim_for(&self, layer: usize) -> u64 {
        if self.is_swa(layer) {
            if let Some(hd) = self.head_dim_swa { return hd; }
        }
        self.head_dim()
    }
    /// Rope width for one layer (Gemma4: SWA layers use dimension_count_swa).
    /// FFN intermediate size for one layer (Gemma4 per-layer array).
    pub fn ff_for(&self, layer: usize) -> u64 {
        self.ff_lengths.get(layer).copied().filter(|&v| v > 0).unwrap_or(self.feed_forward_length)
    }
    /// First layer index that does NOT own KV (shared-KV tail start).
    pub fn kv_from_start(&self) -> usize {
        (self.block_count as usize).saturating_sub(self.shared_kv_layers as usize)
    }
    /// Does this layer own (write) KV? False for Gemma4 shared-KV tail.
    pub fn has_kv(&self, layer: usize) -> bool {
        layer < self.kv_from_start()
    }
    /// KV source layer for a shared-KV layer (llama.cpp gemma4 rule:
    /// last own-KV layer of the same SWA type). Identity for own-KV layers.
    pub fn kv_source(&self, layer: usize) -> usize {
        if self.has_kv(layer) { return layer; }
        let from = self.kv_from_start();
        from.saturating_sub(if self.is_swa(layer) { 2 } else { 1 })
    }
    pub fn layer_kind(&self, layer: usize) -> LayerKind {
        self.layer_kinds.get(layer).copied().unwrap_or(LayerKind::Full)
    }
    pub fn is_swa(&self, layer: usize) -> bool {
        self.sliding_window.is_some() && self.layer_kind(layer) == LayerKind::Sliding
    }
    /// Attention window for a layer: Some(w) means keys > pos-w are visible.
    pub fn layer_window(&self, layer: usize) -> Option<u64> {
        if self.is_swa(layer) { self.sliding_window } else { None }
    }
    /// Inverse rope frequencies (len rotary_dim/2) + cos/sin attention
    /// factor for a given freq base, per self.rope_scaling. Formulas follow
    /// HF modeling_rope_utils (linear/yarn/llama3), cross-checked numerically.
    pub fn rope_freqs(&self, base: f64, rotary_dim: usize) -> (Vec<f32>, f32) {
        self.rope_freqs_for_seq(base, rotary_dim, 0)
    }
    /// rope_freqs with sequence-length selection (Longrope short/long
    /// factors; llama.cpp selects by allocated ctx — callers pass the
    /// allocated context length for llama.cpp parity, or the true
    /// sequence length for HF parity).
    pub fn rope_freqs_for_seq(&self, base: f64, rotary_dim: usize, seq_len: usize) -> (Vec<f32>, f32) {
        let dim = rotary_dim as f64;
        let half = rotary_dim / 2;
        let inv: Vec<f64> = (0..half).map(|i| base.powf(-((2 * i) as f64) / dim)).collect();
        match &self.rope_scaling {
            RopeScaling::None => {
                let out: Vec<f32> = inv.iter().enumerate().map(|(i, &v)| {
                    let d = self.rope_freq_divisors.as_ref()
                        .and_then(|ds| ds.get(i)).copied().unwrap_or(1.0);
                    (v / d as f64) as f32
                }).collect();
                (out, 1.0)
            }
            RopeScaling::Longrope { short_factors, long_factors, orig_ctx, attn_factor } => {
                let factors = if (seq_len as u64) > *orig_ctx { long_factors } else { short_factors };
                let out: Vec<f32> = inv.iter().enumerate().map(|(i, &v)| {
                    let f = factors.get(i).copied().unwrap_or(1.0);
                    (v / f as f64) as f32
                }).collect();
                (out, *attn_factor)
            }
            RopeScaling::Linear { factor } => {
                (inv.iter().map(|&v| (v / *factor) as f32).collect(), 1.0)
            }
            RopeScaling::Yarn { factor, orig_ctx, attn_factor, beta_fast, beta_slow } => {
                let corr_dim = |rot: f64| -> f64 {
                    (dim * (*orig_ctx as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
                };
                let mut low = corr_dim(*beta_fast).floor().max(0.0);
                let mut high = corr_dim(*beta_slow).ceil().min(dim - 1.0);
                if high == low { high += 0.001; }
                let mut out = Vec::with_capacity(half);
                for i in 0..half {
                    let pos_freq = base.powf((2 * i) as f64 / dim);
                    let inv_extra = 1.0 / pos_freq;
                    let inv_interp = 1.0 / (*factor * pos_freq);
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    out.push((inv_interp * ramp + inv_extra * (1.0 - ramp)) as f32);
                }
                (out, *attn_factor as f32)
            }
            RopeScaling::Llama3 { factor, low, high, orig_ctx } => {
                let low_wl = *orig_ctx as f64 / *low;
                let high_wl = *orig_ctx as f64 / *high;
                let mut out = Vec::with_capacity(half);
                for &f in &inv {
                    let wavelen = 2.0 * std::f64::consts::PI / f;
                    let v = if wavelen > low_wl {
                        f / *factor
                    } else if wavelen < high_wl {
                        f
                    } else {
                        let sm = (*orig_ctx as f64 / wavelen - *low) / (*high - *low);
                        (1.0 - sm) * (f / *factor) + sm * f
                    };
                    out.push(v as f32);
                }
                (out, 1.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    fn cfg_with(scaling: RopeScaling) -> ArchConfig {
        ArchConfig {
            arch: "test".into(), context_length: 131072, embedding_length: 512,
            block_count: 4, feed_forward_length: 1024, head_count: 8, head_count_kv: 8,
            rope_freq_base: 10000.0, norm_rms_eps: 1e-6, attn_bias: false,
            sliding_window: None, layer_kinds: vec![], head_dim_override: None,
            value_length: None, rope_freq_base_swa: None, rope_scaling: scaling,
            attn_logit_softcap: None, final_logit_softcap: None, expert_count: 1,
            num_experts_per_tok: 0, expert_shared_count: 0, expert_ff_length: None,
            expert_shared_ff_length: None, expert_weights_scale: 0.0,
            expert_weights_norm_eps: 0.0, expert_gating: ExpertGating::Softmax,
            trunk_layers: 4, nextn_predict_layers: 0, rope_dim_count: None,
            rope_sections: None, full_attention_interval: None, gdn: None,
            head_dim_swa: None, rope_dim_count_swa: None, shared_kv_layers: 0,
            embd_per_layer: 0, ff_lengths: vec![1024; 4],
            rope_freq_divisors: None, no_rope_layer_step: 0, rope_interleaved: false,
        }
    }
    #[test]
    fn rope_scaling_formulas() {
        // Expected values computed independently in Python from HF
        // modeling_rope_utils formulas (dim=128).
        let (f, a) = cfg_with(RopeScaling::Linear { factor: 4.0 }).rope_freqs(10000.0, 128);
        assert_eq!(a, 1.0);
        assert!((f[0] - 0.25).abs() < 1e-6 && (f[1] - 0.21649108).abs() < 1e-6, "{f:?}");
        let (f, a) = cfg_with(RopeScaling::Yarn {
            factor: 8.0, orig_ctx: 8192, attn_factor: 1.207944, beta_fast: 32.0, beta_slow: 1.0,
        }).rope_freqs(10000.0, 128);
        assert!((a - 1.207944).abs() < 1e-5, "{a}");
        assert!((f[0] - 1.0).abs() < 1e-6 && (f[1] - 0.86596432).abs() < 1e-6, "{f:?}");
        assert!((f[16] - 0.1).abs() < 1e-6 && (f[63] - 0.00001443).abs() < 1e-7, "{f:?}");
        let (f, a) = cfg_with(RopeScaling::Llama3 {
            factor: 8.0, low: 1.0, high: 4.0, orig_ctx: 8192,
        }).rope_freqs(500000.0, 128);
        assert_eq!(a, 1.0);
        assert!((f[1] - 0.81461723).abs() < 1e-6 && (f[32] - 0.00052485).abs() < 1e-7, "{f:?}");
        let (f, a) = cfg_with(RopeScaling::None).rope_freqs(10000.0, 128);
        assert_eq!(a, 1.0);
        assert!((f[0] - 1.0).abs() < 1e-6 && (f[1] - 0.86596432).abs() < 1e-6, "{f:?}");
        // Longrope (HF _compute_longrope_parameters): dim=96 (partial rotary),
        // short factors all 1, long factors 1+i*0.5; expected values computed
        // independently in Python: inv = 1/(factor_i * base^(2i/dim)).
        let short = vec![1.0f32; 48];
        let long: Vec<f32> = (0..48).map(|i| 1.0 + 0.5 * i as f32).collect();
        let cfg = cfg_with(RopeScaling::Longrope {
            short_factors: short, long_factors: long, orig_ctx: 4096, attn_factor: 1.1902381,
        });
        let (fs, a) = cfg.rope_freqs_for_seq(10000.0, 96, 4096);
        assert!((a - 1.1902381).abs() < 1e-6, "{a}");
        assert!((fs[0] - 1.0).abs() < 1e-6 && (fs[1] - 0.8254042).abs() < 1e-6, "{fs:?}");
        let (fl, _) = cfg.rope_freqs_for_seq(10000.0, 96, 8192);
        assert!((fl[0] - 1.0).abs() < 1e-6 && (fl[10] - 0.02446332).abs() < 1e-7, "{fl:?}");
        assert!((fl[47] - 4.9450108e-6).abs() < 1e-9, "{fl:?}");
        // rope_freqs.weight divisors: plain scaling divided per-pair.
        let mut cfg2 = cfg_with(RopeScaling::None);
        let mut divs = vec![1.0f32; 32];
        for d in divs.iter_mut().skip(20) { *d = 32.0; }
        cfg2.rope_freq_divisors = Some(divs);
        let (fd, _) = cfg2.rope_freqs(500000.0, 64);
        assert!((fd[0] - 1.0).abs() < 1e-6, "{fd:?}");
        assert!((fd[20] - 8.5702555e-6).abs() < 1e-10, "{fd:?}");
        assert!((fd[31] - 9.4183067e-8).abs() < 1e-11, "{fd:?}");
        // NoPE step predicate (SmolLM3: layers 3,7,11... 0-indexed skip).
        let mut cfg3 = cfg_with(RopeScaling::None);
        cfg3.no_rope_layer_step = 4;
        assert!(!cfg3.is_no_rope_layer(0) && !cfg3.is_no_rope_layer(2)
            && cfg3.is_no_rope_layer(3) && cfg3.is_no_rope_layer(7)
            && !cfg3.is_no_rope_layer(8));
    }
    use super::*;
    #[test]
    fn gdn_geometry_kernel_bounds() {
        // In-bounds geometry passes (qwen3.5-class: d_conv=4, dk=dv=128).
        let mut cfg = cfg_with(RopeScaling::None);
        cfg.gdn = Some(GdnCfg { d_conv: 4, d_state: 128, n_group: 4, dt_rank: 16, d_inner: 16 * 128 });
        assert!(gdn_geometry(&cfg).is_ok());
        // d_conv > 8 exceeds the q35_conv_kernel tap/history arrays.
        cfg.gdn.as_mut().unwrap().d_conv = 16;
        let e = gdn_geometry(&cfg).unwrap_err();
        assert!(e.contains("bound 8") && e.contains("16"), "{e}");
        // dv (= dk) > 128 exceeds q35_scan_kernel's block=128 row coverage.
        cfg.gdn = Some(GdnCfg { d_conv: 4, d_state: 256, n_group: 4, dt_rank: 16, d_inner: 16 * 256 });
        let e = gdn_geometry(&cfg).unwrap_err();
        assert!(e.contains("bound 128") && e.contains("256"), "{e}");
    }
    #[test]
    fn swa_pattern_resolution() {
        use LayerKind::{Full, Sliding};
        // No window -> all dense, pattern ignored.
        assert_eq!(resolve_layer_kinds("qwen3", 4, None, Some(vec![1, 1, 1, 1])), vec![Full; 4]);
        // GGUF pattern wins when well-formed.
        assert_eq!(
            resolve_layer_kinds("qwen3", 4, Some(64), Some(vec![0, 1, 1, 0])),
            vec![Full, Sliding, Sliding, Full]);
        // Malformed (wrong length) pattern -> HF default rule.
        let p = resolve_layer_kinds("qwen3", 32, Some(4096), Some(vec![]));
        assert!(p[..28].iter().all(|&v| v == Full) && p[28..].iter().all(|&v| v == Sliding), "{p:?}");
        // 28-layer model with HF defaults: no sliding layers (i >= 28 is empty).
        assert_eq!(resolve_layer_kinds("qwen2", 28, Some(4096), None), vec![Full; 28]);
        // Unknown arch with window but no pattern -> dense (no invented rule).
        assert_eq!(resolve_layer_kinds("llama", 8, Some(4096), None), vec![Full; 8]);
        // Gemma HF defaults: gemma3 = 5 sliding : 1 full (period 6, last full);
        // gemma2 = alternating starting with sliding.
        assert_eq!(resolve_layer_kinds("gemma3", 8, Some(4096), None),
                   vec![Sliding, Sliding, Sliding, Sliding, Sliding, Full, Sliding, Sliding]);
        assert_eq!(resolve_layer_kinds("gemma2", 4, Some(4096), None),
                   vec![Sliding, Full, Sliding, Full]);
    }
    #[test]
    fn qwen35_kind_resolution() {
        use LayerKind::{Full, Gdn};
        // Pattern array wins over interval.
        assert_eq!(
            resolve_qwen35_kinds(4, Some(vec![true, true, false, true]), Some(2)).unwrap(),
            vec![Gdn, Gdn, Full, Gdn]);
        // Interval fallback: (i+1)%4==0 full.
        assert_eq!(
            resolve_qwen35_kinds(8, None, Some(4)).unwrap(),
            vec![Gdn, Gdn, Gdn, Full, Gdn, Gdn, Gdn, Full]);
        assert_eq!(
            resolve_qwen35_kinds(4, None, Some(2)).unwrap(),
            vec![Gdn, Full, Gdn, Full]);
        // Neither source: hard error (never silently all-Full).
        assert!(resolve_qwen35_kinds(4, None, None).is_err());
        assert!(resolve_qwen35_kinds(4, None, Some(0)).is_err());
        // Malformed pattern length.
        assert!(resolve_qwen35_kinds(4, Some(vec![true, false]), Some(4)).is_err());
    }
}
