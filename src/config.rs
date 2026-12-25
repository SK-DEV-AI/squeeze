//! Architecture config extracted from GGUF metadata (`{arch}.*` keys).
//! One generic struct serves the llama-family archs (qwen2/qwen3/llama…);
//! per-arch deviations (bias, sliding window, hybrid recurrent layers) are
//! recorded as Option fields and interpreted by each arch module in
//! `src/arch/`. Quantisation is orthogonal: kernels dispatch on tensor
//! ggml_type, never on arch.

use crate::gguf::Model;

/// Per-layer attention kind. `Gdn` is reserved for hybrid GatedDeltaNet
/// layers (Qwen3.5-class) — parsed here so arch modules can branch on kind
/// instead of booleans; no module consumes it yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Full,
    Sliding,
    Gdn,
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
    /// Attention-logit softcapping (`{arch}.attn_logit_softcapping`, Gemma2: 50).
    pub attn_logit_softcap: Option<f64>,
    /// Final-logit softcapping (`{arch}.final_logit_softcapping`, Gemma2: 30).
    pub final_logit_softcap: Option<f64>,
    pub expert_count: u64,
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
        "qwen2" | "qwen3" => (0..n).map(|i| if i >= 28 { LayerKind::Sliding } else { LayerKind::Full }).collect(),
        // HF Gemma3Config default: sliding iff (i+1) % 6 != 0 (5 local : 1 global);
        // llama.cpp load_swa_pattern(ml, 6) agrees.
        "gemma3" => (0..n).map(|i| if (i + 1) % 6 != 0 { LayerKind::Sliding } else { LayerKind::Full }).collect(),
        // HF Gemma2Config default: sliding iff (i+1) % 2 == 1 (even layers local);
        // llama.cpp load_swa_pattern(ml, 2) agrees.
        "gemma2" => (0..n).map(|i| if i % 2 == 0 { LayerKind::Sliding } else { LayerKind::Full }).collect(),
        _ => vec![LayerKind::Full; n],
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
        let gguf_pattern = m.i32_array(&format!("{arch}.attention.sliding_window_pattern"));
        let layer_kinds = resolve_layer_kinds(&arch, block_count, sliding, gguf_pattern);
        Ok(ArchConfig {
            arch: arch.clone(),
            context_length: req("context_length")?,
            embedding_length: req("embedding_length")?,
            block_count,
            feed_forward_length: get("feed_forward_length").unwrap_or(0),
            head_count: req("attention.head_count")?,
            head_count_kv: get("attention.head_count_kv").unwrap_or(0),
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
            rope_freq_base_swa: m.get_f64(&format!("{arch}.rope.freq_base_swa"))
                .or(if arch == "gemma3" && sliding.is_some() { Some(10_000.0) } else { None }),
            attn_logit_softcap: m.get_f64(&format!("{arch}.attn_logit_softcapping")),
            final_logit_softcap: m.get_f64(&format!("{arch}.final_logit_softcapping")),
            expert_count: get("expert_count").unwrap_or(1),
        })
    }
    pub fn head_dim(&self) -> u64 {
        self.head_dim_override.unwrap_or(self.embedding_length / self.head_count.max(1))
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
    pub fn rope_base_for(&self, layer: usize) -> f64 {
        if self.is_swa(layer) {
            if let Some(b) = self.rope_freq_base_swa { return b; }
        }
        self.rope_freq_base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
