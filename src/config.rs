//! Architecture config extracted from GGUF metadata (`{arch}.*` keys).
//! One generic struct serves the llama-family archs (qwen2/qwen3/llama…);
//! per-arch deviations (bias, sliding window, hybrid recurrent layers) are
//! recorded as Option fields and interpreted by each arch module in
//! `src/arch/`. Quantisation is orthogonal: kernels dispatch on tensor
//! ggml_type, never on arch.

use crate::gguf::Model;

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
    /// Per-layer sliding-window flags (len == block_count). Resolved from the
    /// GGUF pattern array when present, else HF defaults (see resolve_swa_pattern).
    pub swa_pattern: Vec<bool>,
    /// Separate RoPE freq base for SWA layers (`{arch}.rope.freq_base_swa`), if written.
    pub rope_freq_base_swa: Option<f64>,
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
pub fn resolve_swa_pattern(
    arch: &str,
    block_count: u64,
    window: Option<u64>,
    gguf_pattern: Option<Vec<i32>>,
) -> Vec<bool> {
    let n = block_count as usize;
    if window.is_none() {
        return vec![false; n];
    }
    if let Some(p) = gguf_pattern {
        if p.len() == n {
            return p.iter().map(|&v| v != 0).collect();
        }
    }
    match arch {
        "qwen2" | "qwen3" => (0..n).map(|i| i >= 28).collect(),
        _ => vec![false; n],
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
        let swa_pattern = resolve_swa_pattern(&arch, block_count, sliding, gguf_pattern);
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
            swa_pattern,
            rope_freq_base_swa: m.get_f64(&format!("{arch}.rope.freq_base_swa")),
            expert_count: get("expert_count").unwrap_or(1),
        })
    }
    pub fn head_dim(&self) -> u64 { self.embedding_length / self.head_count.max(1) }
    pub fn is_swa(&self, layer: usize) -> bool {
        self.sliding_window.is_some() && self.swa_pattern.get(layer).copied().unwrap_or(false)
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
        // No window -> all dense, pattern ignored.
        assert_eq!(resolve_swa_pattern("qwen3", 4, None, Some(vec![1, 1, 1, 1])), vec![false; 4]);
        // GGUF pattern wins when well-formed.
        assert_eq!(
            resolve_swa_pattern("qwen3", 4, Some(64), Some(vec![0, 1, 1, 0])),
            vec![false, true, true, false]);
        // Malformed (wrong length) pattern -> HF default rule.
        let p = resolve_swa_pattern("qwen3", 32, Some(4096), Some(vec![]));
        assert!(p[..28].iter().all(|&v| !v) && p[28..].iter().all(|&v| v), "{p:?}");
        // 28-layer model with HF defaults: no sliding layers (i >= 28 is empty).
        assert_eq!(resolve_swa_pattern("qwen2", 28, Some(4096), None), vec![false; 28]);
        // Unknown arch with window but no pattern -> dense (no invented rule).
        assert_eq!(resolve_swa_pattern("llama", 8, Some(4096), None), vec![false; 8]);
    }
}
