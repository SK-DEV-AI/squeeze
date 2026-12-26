//! Draft-free prompt-lookup speculation (greedy-only; exact verification in
//! the caller). Finds a recent n-gram repeat in the logical sequence and
//! drafts the tokens that followed it previously.

/// Draft up to `max_draft` tokens predicted to follow `pending`, by finding
/// the last occurrence of a suffix n-gram of `seq + [pending]` earlier in
/// the sequence. Tries n=4, then 3, then 2; requires >= 2 drafted tokens.
pub fn prompt_lookup_draft(seq: &[u32], pending: u32, max_draft: usize) -> Vec<u32> {
    let total = seq.len() + 1;
    let at = |i: usize| -> u32 { if i < seq.len() { seq[i] } else { pending } };
    for n in [4usize, 3, 2] {
        if total <= n { continue; }
        let suffix_start = total - n;
        // search backwards for the latest earlier occurrence
        let mut p = suffix_start;
        while p > 0 {
            p -= 1;
            if (0..n).all(|k| at(p + k) == at(suffix_start + k)) {
                let take = max_draft.min(total - (p + n));
                if take >= 2 {
                    return (0..take).map(|k| at(p + n + k)).collect();
                }
            }
        }
    }
    Vec::new()
}

/// Heuristic guard: n-gram acceptance collapses inside JSON tool-call spans
/// (measured 79% -> 10.9% acceptance in JSON-escaped regions), so callers
/// disable drafting while the recent text is inside such a span.
pub fn in_json_span(recent_text: &str) -> bool {
    let after_last_close = match recent_text.rfind("</tool_call>") {
        Some(i) => &recent_text[i + "</tool_call>".len()..],
        None => recent_text,
    };
    if after_last_close.contains("<tool_call>") { return true; }
    if recent_text.contains("\\\"") { return true; }
    if recent_text.contains("{\"name\"") { return true; }
    false
}

/// MTP draft depth cap from `SQUEEZE_MTP_N` (clamped 0..=4).
/// Default **0 (off)**: measured on Qwen3.5-2B-MTP CPU this box, MTP-on is
/// slower despite healthy acceptance (0.66–0.70) — verify rounds pay the
/// CPU small-T matmat path (quant.rs debt) at ~2.6 token-equivalents per
/// 3-token verify. Re-enable by default once small-T matmat lands or the
/// CUDA parity measurement (spec §5) shows a win; opt in meanwhile with
/// `SQUEEZE_MTP_N=2` (or 1..4). 0 = trunk-only via the recurrent path.
pub fn mtp_n() -> usize {
    match std::env::var("SQUEEZE_MTP_N") {
        Ok(v) => v.parse::<usize>().map(|n| n.min(4)).unwrap_or(0),
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drafts_repeated_ngram() {
        // seq: "the cat sat on the cat" + pending "sat" -> draft "on the cat ..." pattern
        let seq: Vec<u32> = vec![1, 2, 3, 4, 1, 2];
        let d = prompt_lookup_draft(&seq, 3, 8);
        assert_eq!(d, vec![4, 1, 2, 3]);
    }
    #[test]
    fn no_repeat_no_draft() {
        assert!(prompt_lookup_draft(&[1, 2, 3, 4, 5], 6, 8).is_empty());
    }
    #[test]
    fn json_span_detect() {
        assert!(in_json_span("<tool_call>\n{\"name\": \"f\""));
        assert!(in_json_span("text \\\"escaped\\\" more"));
        assert!(!in_json_span("<tool_call>x</tool_call> normal text"));
        assert!(!in_json_span("just some prose"));
    }
}
