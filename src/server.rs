//! Minimal OpenAI-compatible HTTP server (std TcpListener, thread per
//! connection; generations serialise on the model mutex — one GPU, one KV
//! cache — while /health and /v1/models answer lock-free): GET /health,
//! /v1/models; POST /v1/chat/completions (GGUF chat template),
//! /v1/completions. SSE streaming supported; client disconnect aborts.
//! Prefix-KV reuse: the last conversation's token ids are retained; each new
//! request resumes from the longest common token prefix (KV already cached),
//! which is the single-user agent-turn optimisation (histories resend whole).
//!
//! Continuous batching (contbatch lane, env-gated): with
//! `SQUEEZE_BATCHING=1` the registry lock is released during generation
//! and requests run on a bounded slot pool (per-slot decoder instances,
//! round-robin quanta of whole generations) — true concurrent decode
//! across instances; `SQUEEZE_NO_BATCHING=1` restores the serial path
//! (also the default when the env is unset; single-request behavior is
//! byte-identical either way — see finish_request_scheduled).

use crate::arch::gemma::Gemma;
use crate::arch::qwen2::Qwen2;
use crate::chat::{self, Message};
use crate::config::ArchConfig;
use crate::gguf::Model;
use crate::json::{self, Json};
use crate::sample::Sampler;
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

struct GenOut {
    ids: Vec<u32>,
    finish: &'static str,
    cached_tokens: usize,
    /// Client disconnected mid-generation; generation stopped early.
    aborted: bool,
}

// The Decoder trait itself lives in crate::arch (arch/mod.rs) next to the
// make_decoder factory; the impls below stay here.
use crate::arch::Decoder;

impl<'m> Decoder for Qwen2<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(Qwen2::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Qwen2::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(Qwen2::forward_token(self, id, pos)?.to_vec())
    }
}

impl<'m> Decoder for Gemma<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(Gemma::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Gemma::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(Gemma::forward_token(self, id, pos)?.to_vec())
    }
    fn supports_image_embd(&self) -> bool { true }
    fn forward_prompt_embd(&mut self, ids: &[u32], start_pos: usize,
                           overrides: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        Gemma::forward_prompt_embd(self, ids, start_pos, overrides)
    }
}

impl<'m> Decoder for crate::arch::qwen35::Qwen35<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(crate::arch::qwen35::Qwen35::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        crate::arch::qwen35::Qwen35::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(crate::arch::qwen35::Qwen35::forward_token(self, id, pos)?.to_vec())
    }
    fn has_recurrent_state(&self) -> bool { true }
    fn reset_state(&mut self) -> Result<(), String> {
        crate::arch::qwen35::Qwen35::reset_state(self);
        Ok(())
    }
    fn state_pos(&self) -> usize { crate::arch::qwen35::Qwen35::state_pos(self) }
    fn snapshot_state(&mut self) -> Result<(), String> {
        crate::arch::qwen35::Qwen35::snapshot_state(self);
        Ok(())
    }
    fn restore_state(&mut self) -> Result<(), String> {
        crate::arch::qwen35::Qwen35::restore_state(self);
        Ok(())
    }
    fn mtp_available(&self) -> bool { crate::arch::qwen35::Qwen35::mtp_available(self) }
    fn mtp_pending_h(&self) -> Option<&[f32]> { crate::arch::qwen35::Qwen35::mtp_pending_h(self) }
    fn mtp_draft(&mut self, token: u32, h_prev: &[f32], pos: usize) -> Result<(u32, Vec<f32>), String> {
        crate::arch::qwen35::Qwen35::mtp_draft(self, token, h_prev, pos)
    }
}

impl<'m> Decoder for crate::arch::qwen3moe::Qwen3Moe<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(crate::arch::qwen3moe::Qwen3Moe::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        crate::arch::qwen3moe::Qwen3Moe::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(crate::arch::qwen3moe::Qwen3Moe::forward_token(self, id, pos)?.to_vec())
    }
}

impl Decoder for crate::arch::cuda_qwen3moe::CudaQwen3Moe {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
}

impl<'m> Decoder for crate::arch::gemma4::Gemma4<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(crate::arch::gemma4::Gemma4::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        crate::arch::gemma4::Gemma4::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(crate::arch::gemma4::Gemma4::forward_token(self, id, pos)?.to_vec())
    }
    fn supports_image_embd(&self) -> bool { true }
    fn forward_prompt_embd(&mut self, ids: &[u32], start_pos: usize,
                           overrides: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        crate::arch::gemma4::Gemma4::forward_prompt_embd(self, ids, start_pos, overrides)
    }
}

impl Decoder for crate::arch::cuda_gemma4::CudaGemma4 {
    fn vocab(&self) -> usize { self.vocab() }
    fn supports_image_embd(&self) -> bool { true }
    fn forward_prompt_embd(&mut self, ids: &[u32], start_pos: usize,
                           overrides: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_embd(ids, start_pos, overrides)
    }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
}

impl Decoder for crate::arch::cuda_gemma::CudaGemma {
    fn vocab(&self) -> usize { self.vocab() }
    fn supports_image_embd(&self) -> bool { true }
    fn forward_prompt_embd(&mut self, ids: &[u32], start_pos: usize,
                           overrides: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_embd(ids, start_pos, overrides)
    }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
}

impl Decoder for crate::arch::cuda_qwen35::CudaQwen35 {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
    fn has_recurrent_state(&self) -> bool { true }
    fn reset_state(&mut self) -> Result<(), String> {
        crate::arch::cuda_qwen35::CudaQwen35::reset_state(self)
    }
    fn state_pos(&self) -> usize { crate::arch::cuda_qwen35::CudaQwen35::state_pos(self) }
    fn snapshot_state(&mut self) -> Result<(), String> {
        crate::arch::cuda_qwen35::CudaQwen35::snapshot_state(self)
    }
    fn restore_state(&mut self) -> Result<(), String> {
        crate::arch::cuda_qwen35::CudaQwen35::restore_state(self)
    }
    fn mtp_available(&self) -> bool { crate::arch::cuda_qwen35::CudaQwen35::mtp_available(self) }
    fn mtp_pending_h(&self) -> Option<&[f32]> { crate::arch::cuda_qwen35::CudaQwen35::mtp_pending_h(self) }
    fn mtp_draft(&mut self, token: u32, h_prev: &[f32], pos: usize) -> Result<(u32, Vec<f32>), String> {
        crate::arch::cuda_qwen35::CudaQwen35::mtp_draft(self, token, h_prev, pos)
    }
    fn mtp_replay_batched(&self) -> bool { true }
}

impl<'m> Decoder for crate::arch::cuda_qwen2::HybridQwen2<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_h(ids, start_pos, false)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_h(ids, start_pos, true)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token_h(id, pos)
    }
}

impl Decoder for crate::arch::cuda_qwen2::CudaQwen2 {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &mut dyn Decoder,
    tok: &Tokenizer,
    history: &mut Vec<u32>,
    kv_len: &mut usize,
    prompt_ids: &[u32],
    max_tokens: usize,
    sampler: &mut Sampler,
    allow_spec: bool,
    embd_overrides: &[(usize, &[f32])],
    mut sink: impl FnMut(u32) -> bool,
) -> Result<GenOut, String> {
    if prompt_ids.is_empty() { return Err("empty prompt".into()); }
    // Longest common prefix with the KV-resident part of last conversation.
    let hist_kv = (*kv_len).min(history.len());
    let mut lcp = 0usize;
    while lcp < prompt_ids.len() && lcp < hist_kv && history[lcp] == prompt_ids[lcp] { lcp += 1; }
    // Hybrid (recurrent-state) archs cannot truncate state like KV rows:
    // resume only on exact append (lcp == state_pos < prompt len), else
    // reset and replay the whole prompt. Speculation is disabled below.
    let recurrent = model.has_recurrent_state();
    let (start_pos, prefill, cached_tokens) = if recurrent
        && !(lcp == hist_kv && lcp < prompt_ids.len() && model.state_pos() == hist_kv) {
        model.reset_state()?;
        (0, prompt_ids, 0)
    } else if lcp == prompt_ids.len() && lcp > 0 {
        (lcp - 1, &prompt_ids[lcp - 1..], lcp)
    } else {
        (lcp, &prompt_ids[lcp..], lcp)
    };
    // MTP replaces the recurrent speculation ban when the arch provides a
    // NextN head: snapshot/restore makes partial accepts exact (see below).
    let mtp_on = allow_spec && recurrent && model.mtp_available() && crate::spec::mtp_n() > 0;
    // Multimodal prefill (embedding overrides) is always a full prefill from
    // pos 0 with no speculation: overrides index the whole prompt, and
    // prompt-lookup would compare placeholder ids across different images.
    let allow_spec = allow_spec && !recurrent && embd_overrides.is_empty();
    let (mut mtp_rounds, mut mtp_drafted, mut mtp_accepted) = (0u64, 0u64, 0u64);
    // Env-gated per-phase MTP round timing (SQUEEZE_MTP_PROFILE=1): draft /
    // snapshot / verify-forward / restore+replay cumulative seconds.
    let mtp_profile = std::env::var_os("SQUEEZE_MTP_PROFILE").is_some();
    let (mut prof_draft, mut prof_snap, mut prof_verify, mut prof_restore) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut pending: u32;
    {
        let logits = if embd_overrides.is_empty() {
            model.forward_prompt(prefill, start_pos)?
        } else {
            if start_pos != 0 {
                return Err("multimodal request requires full prefill (no prefix reuse)".into());
            }
            model.forward_prompt_embd(prefill, start_pos, embd_overrides)?
        };
        pending = sampler.sample_penalized(&logits, prompt_ids, &[]);
    }
    // Invariants: seq = logical tokens (prompt + generated so far);
    // pos = KV-filled count (tokens seq[..pos] are in KV); pending is the
    // sampled prediction for seq[pos] (not yet emitted or in KV).
    let mut pos = start_pos + prefill.len();
    *kv_len = pos;
    let mut seq: Vec<u32> = prompt_ids.to_vec();
    let mut generated: Vec<u32> = Vec::new();
    let finish: &'static str;
    let mut aborted = false;
    // Gemma-family turn-end specials are EOG in llama.cpp but absent from
    // the GGUF eos field (gemma4 `<turn|>`, gemma2/3 `<end_of_turn>`):
    // stop on them like eos (server twin of the final-pass A2 CLI fix).
    // They never reach the sink (loop-top check precedes emission) and
    // finish_request strips a trailing stop token from decoded text.
    let turn_stop: Vec<u32> = turn_stop_ids(tok);
    let is_stop = |id: u32| Some(id) == tok.eos_id || turn_stop.contains(&id);
    'outer: loop {
        if is_stop(pending) {
            generated.push(pending);
            seq.push(pending);
            finish = "stop";
            break;
        }
        // --- MTP draft/verify (hybrid archs with a NextN head) ---
        if mtp_on {
            if let Some(h0) = model.mtp_pending_h().map(|h| h.to_vec()) {
                let prof_t0 = if mtp_profile { Some(std::time::Instant::now()) } else { None };
                let mut drafts: Vec<u32> = Vec::new();
                let mut h_chain = h0;
                let mut cur_tok = pending;
                let mut cur_pos = pos;
                let mut draft_ok = true;
                for _ in 0..crate::spec::mtp_n() {
                    match model.mtp_draft(cur_tok, &h_chain, cur_pos) {
                        Ok((d, h_out)) => { drafts.push(d); h_chain = h_out; cur_tok = d; cur_pos += 1; }
                        Err(_) => { draft_ok = false; break; }
                    }
                }
                if draft_ok && !drafts.is_empty() {
                    if let Some(t) = prof_t0 { prof_draft += t.elapsed().as_secs_f64(); }
                    let prof_t1 = if mtp_profile { Some(std::time::Instant::now()) } else { None };
                    let vocab = model.vocab();
                    model.snapshot_state()?;
                    if let Some(t) = prof_t1 { prof_snap += t.elapsed().as_secs_f64(); }
                    let prof_t2 = if mtp_profile { Some(std::time::Instant::now()) } else { None };
                    let mut inputs: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
                    inputs.push(pending);
                    inputs.extend_from_slice(&drafts);
                    let logits_all = model.forward_prompt_all(&inputs, pos)?;
                    if let Some(t) = prof_t2 { prof_verify += t.elapsed().as_secs_f64(); }
                    let prof_t3 = if mtp_profile { Some(std::time::Instant::now()) } else { None };
                    mtp_rounds += 1;
                    mtp_drafted += drafts.len() as u64;
                    // Walk acceptance without emitting (eos stops the walk too).
                    let mut k = 0usize;
                    let mut mismatch: Option<u32> = None;
                    let mut hit_eos = false;
                    for i in 0..drafts.len() {
                        let pred = crate::sample::argmax(&logits_all[i * vocab..(i + 1) * vocab]);
                        if pred == drafts[i] {
                            k += 1;
                            if Some(drafts[i]) == tok.eos_id { hit_eos = true; break; }
                        } else { mismatch = Some(pred); break; }
                    }
                    let full = mismatch.is_none() && !hit_eos;
                    mtp_accepted += k as u64;
                    if std::env::var_os("SQUEEZE_DEBUG_SPEC").is_some() {
                        eprintln!("mtp round: draft={drafts:?} accepted={k} mismatch={mismatch:?}");
                    }
                    // Emit pending + accepted drafts in order.
                    let mut stop: Option<(&'static str, bool)> = None;
                    let mut emitted = 0usize;
                    {
                        let cont = sink(pending);
                        generated.push(pending);
                        seq.push(pending);
                        if !cont { stop = Some(("length", true)); }
                        else if generated.len() >= max_tokens { stop = Some(("length", false)); }
                    }
                    if stop.is_none() {
                        for j in 0..k {
                            let d = drafts[j];
                            if stop.is_some() { break; }
                            let cont = sink(d);
                            generated.push(d);
                            seq.push(d);
                            emitted += 1;
                            if Some(d) == tok.eos_id { stop = Some(("stop", false)); break; }
                            if !cont { stop = Some(("length", true)); break; }
                            if generated.len() >= max_tokens { stop = Some(("length", false)); break; }
                        }
                    }
                    if !full {
                        // Partial/eos-terminal: restore snapshot, replay the
                        // emitted inputs so trunk+MTP state matches seq.
                        // NOTE: batched replay via forward_prompt was tried and
                        // reverted — its numerics diverge from the token loop
                        // enough to flip later argmaxes (acceptance changed),
                        // violating greedy byte-identical MTP-on vs nospec.
                        model.restore_state()?;
                        let replay_len = 1 + emitted;
                        if model.mtp_replay_batched() {
                            // One batched forward (logits discarded).
                            model.forward_prompt_all(&inputs[..replay_len], pos)?;
                            pos += replay_len;
                        } else {
                            for i in 0..replay_len {
                                model.forward_token(inputs[i], pos)?;
                                pos += 1;
                            }
                        }
                        if let Some(t) = prof_t3 { prof_restore += t.elapsed().as_secs_f64(); }
                        if stop.is_none() {
                            pending = mismatch.expect("partial accept without stop implies mismatch");
                        }
                    } else {
                        pos = seq.len();
                    }
                    *kv_len = pos;
                    if let Some((f, ab)) = stop {
                        finish = f;
                        aborted = ab;
                        break;
                    }
                    if full {
                        pending = crate::sample::argmax(&logits_all[drafts.len() * vocab..(drafts.len() + 1) * vocab]);
                        pos = seq.len();
                        *kv_len = pos;
                    }
                    continue;
                }
            }
        }
        // --- draft (prompt-lookup, greedy-only, JSON-span guarded) ---
        let draft: Vec<u32> = if allow_spec {
            let tail_start = seq.len().saturating_sub(64);
            let mut tail: Vec<u32> = seq[tail_start..].to_vec();
            tail.push(pending);
            if crate::spec::in_json_span(&tok.decode(&tail)) {
                Vec::new()
            } else {
                crate::spec::prompt_lookup_draft(&seq, pending, 8)
            }
        } else { Vec::new() };

        if draft.is_empty() {
            let cont = sink(pending);
            generated.push(pending);
            seq.push(pending);
            if !cont { aborted = true; finish = "length"; break; }
            if generated.len() >= max_tokens { finish = "length"; break; }
            let logits = model.forward_token(pending, pos)?;
            pos += 1;
            *kv_len = pos;
            pending = sampler.sample_penalized(&logits, &seq, &generated);
            continue;
        }
        // --- verify [pending] + draft as one batched forward ---
        let vocab = model.vocab();
        let mut inputs: Vec<u32> = Vec::with_capacity(draft.len() + 1);
        inputs.push(pending);
        inputs.extend_from_slice(&draft);
        let logits_all = model.forward_prompt_all(&inputs, pos)?;
        // emit pending (always accepted: it was the model's own prediction)
        let cont = sink(pending);
        generated.push(pending);
        seq.push(pending);
        if !cont || generated.len() >= max_tokens {
            *kv_len = pos + inputs.len();
            finish = "length";
            aborted = !cont;
            break;
        }
        let mut mismatch: Option<u32> = None;
        for i in 0..draft.len() {
            let row = &logits_all[i * vocab..(i + 1) * vocab];
            let pred = crate::sample::argmax(row);
            if pred == draft[i] {
                if is_stop(draft[i]) {
                    generated.push(draft[i]);
                    seq.push(draft[i]);
                    finish = "stop";
                    break 'outer;
                }
                let cont = sink(draft[i]);
                generated.push(draft[i]);
                seq.push(draft[i]);
                if !cont {
                    *kv_len = pos + inputs.len();
                    finish = "length";
                    aborted = true;
                    break 'outer;
                }
                if generated.len() >= max_tokens {
                    *kv_len = pos + inputs.len();
                    finish = "length";
                    break 'outer;
                }
            } else {
                mismatch = Some(pred);
                break;
            }
        }
        if std::env::var_os("SQUEEZE_DEBUG_SPEC").is_some() {
            eprintln!("spec round: draft={:?} mismatch={:?}", draft.len(), mismatch);
        }
        pending = match mismatch {
            Some(p) => p,
            None => crate::sample::argmax(&logits_all[draft.len() * vocab..(draft.len() + 1) * vocab]),
        };
        pos = seq.len(); // KV beyond the accepted logical seq is garbage; overwritten next forward
        *kv_len = pos;
    }
    if mtp_rounds > 0 && std::env::var_os("SQUEEZE_DEBUG_SPEC").is_some() {
        let rate = if mtp_drafted > 0 { mtp_accepted as f64 / mtp_drafted as f64 } else { 0.0 };
        eprintln!("mtp summary: rounds={mtp_rounds} drafted={mtp_drafted} accepted={mtp_accepted} rate={rate:.3}");
    }
    if mtp_profile && mtp_rounds > 0 {
        eprintln!("mtp profile: rounds={mtp_rounds} draft={prof_draft:.3}s snapshot={prof_snap:.3}s verify={prof_verify:.3}s restore_replay={prof_restore:.3}s");
    }
    *history = seq;
    *kv_len = (*kv_len).min(history.len());
    Ok(GenOut { ids: generated, finish, cached_tokens, aborted })
}

/// Token ids of Gemma-family turn-end specials (`<turn|>`, `<end_of_turn>`)
/// present in this tokenizer; empty for other families.
fn turn_stop_ids(tok: &Tokenizer) -> Vec<u32> {
    ["<turn|>", "<end_of_turn>"].iter()
        .filter_map(|name| tok.tokens.iter().position(|t| *t == name.as_bytes()).map(|i| i as u32))
        .collect()
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn json_escape(s: &str) -> String { json::escape(s) }

/// Loaded vision tower: Gemma3 SigLIP (`gemma3` projector, fixed soft-token
/// count) or Gemma4v (dynamic-size preprocessing, per-image soft-token
/// count derived from the encoded rows).
#[derive(Clone)]
enum VisionKind {
    Gemma3(Arc<crate::arch::multimodal::VisionTower<'static>>),
    Gemma4(Arc<crate::arch::gemma4vision::Gemma4VisionTower<'static>>),
}

impl VisionKind {
    fn proj_dim(&self) -> usize {
        match self {
            VisionKind::Gemma3(t) => t.proj_dim(),
            VisionKind::Gemma4(t) => t.proj_dim(),
        }
    }
    fn encode_image(&self, bytes: &[u8]) -> Result<Vec<f32>, String> {
        match self {
            VisionKind::Gemma3(t) => t.encode_image(bytes),
            VisionKind::Gemma4(t) => t.encode_image(bytes),
        }
    }
    fn is_gemma4(&self) -> bool { matches!(self, VisionKind::Gemma4(_)) }
}

struct LoadedModel<'a> {
    model: Box<dyn Decoder + 'a>,
    /// Extra slot decoders for the batching scheduler (contbatch lane):
    /// lazily built via `slot_factory` (same backend/cfg as slot 0),
    /// each behind its own mutex so concurrent generations on distinct
    /// slots never alias. Slot 0's decoder lives in `model` for the
    /// serial path (byte-identical); extra slots are Arc-owned here
    /// and generation runs on them without the registry lock.
    slots: Vec<Arc<Mutex<Box<dyn Decoder + 'a>>>>,
    slot_factory: Option<SlotFactory>,
    /// Per-slot conversation history (parallel to `slots`; slot 0's
    /// history lives in `history`/`history_kv_len` for the serial path).
    slot_histories: Vec<(Vec<u32>, usize)>,
    /// Batching scheduler pool (contbatch lane): tracks busy slots;
    /// present only when batching is enabled for this process.
    slot_pool: Option<Arc<SlotPool>>,
    slot_build_failed: bool,
    /// CPU embedding/reranker path, present only for GGUFs declaring a
    /// pooling_type (qwen-family decoder embedding/reranker files).
    /// Separate Qwen2 instance from `model` (own KV), so embedding calls
    /// never disturb generation history/KV state.
    embedder: Option<crate::arch::embed::Embedder<'a>>,
    /// Vision tower from SQUEEZE_MMPROJ (mmproj GGUF), if configured.
    vision: Option<VisionKind>,
    tok: Tokenizer<'a>,
    template: Option<String>,
    history: Vec<u32>,
    history_kv_len: usize,
    model_name: String,
    kv_cap: usize,
}

impl<'a> LoadedModel<'a> {
    fn usage(&self, prompt_tokens: usize, completion_tokens: usize, cached: usize) -> Json {
        Json::Obj(vec![
            ("prompt_tokens".into(), Json::Num(prompt_tokens as f64)),
            ("completion_tokens".into(), Json::Num(completion_tokens as f64)),
            ("total_tokens".into(), Json::Num((prompt_tokens + completion_tokens) as f64)),
            ("prompt_tokens_details".into(), Json::Obj(vec![
                ("cached_tokens".into(), Json::Num(cached as f64)),
            ])),
        ])
    }
}

/// Per-model slot scheduler (contbatch lane): bounded pool of decoder
/// instances; waiters block on the condvar until a slot frees (fair
/// FIFO-ish by mutex fairness). Slot 0 is the primary decoder.
struct SlotPool {
    inner: std::sync::Mutex<Vec<bool>>, // busy flags, index = slot
    cvar: std::sync::Condvar,
}

impl SlotPool {
    fn new() -> Self {
        // All slots start free; acquire() prefers extras but slot 0 is
        // acquirable (and released after use) like any other — in
        // batched mode EVERY generation entry acquires first, so slot 0
        // exclusivity holds. (Starting busy deadlocked the latched-
        // build-failure fallback: only slot 0 existed and nobody
        // released it.)
        SlotPool { inner: std::sync::Mutex::new(Vec::new()), cvar: std::sync::Condvar::new() }
    }
    /// Block until a slot < n_slots is free; mark busy, return index.
    /// Slot 0 is included (it starts busy; release(0) frees it, and the
    /// position search prefers the lowest free index — in batched mode
    /// every generation entry acquires first, so slot 0 is exclusive
    /// too and the swap-out below is race-free).
    fn acquire(&self, n_slots: usize) -> usize {
        let mut busy = self.inner.lock().unwrap();
        loop {
            while busy.len() < n_slots { busy.push(false); }
            // Prefer extra slots (1..); slot 0 only when everything else
            // is busy AND slot 0 was released by a previous batched user.
            let i = busy.iter().enumerate().skip(1).find(|(_, b)| !**b).map(|(ix, _)| ix)
                .or_else(|| if !busy[0] { Some(0) } else { None });
            if let Some(i) = i {
                busy[i] = true;
                return i;
            }
            busy = self.cvar.wait(busy).unwrap();
        }
    }
    fn release(&self, i: usize) {
        let mut busy = self.inner.lock().unwrap();
        if i < busy.len() { busy[i] = false; }
        self.cvar.notify_one();
    }
}

/// Scheduled finish (contbatch lane): acquire a slot, swap the slot's
/// decoder+history into the primary fields, run the *unmodified*
/// finish_request body with the registry lock released by the caller
/// pattern below, then swap back. Implemented inside handle_conn via
/// `finish_request_batched` — see there.
fn ensure_slots(ctx: &mut LoadedModel) -> Result<(), String> {
    // Latch: one failed build attempt disables further tries (a
    // contended card would otherwise retry-upload per request).
    if ctx.slot_build_failed { return Err("batching slots unavailable (latched build failure)".into()); }
    let max = max_slots();
    let factory = ctx.slot_factory.as_ref()
        .ok_or("batching: no slot factory for this model")?;
    while ctx.slots.len() + 1 < max {
        let f = factory;
        match crate::arch::make_decoder(f.backend, f.file, f.cfg.clone(), f.decoder_kv, f.gpu_layers_env) {
            Ok(dec) => {
                ctx.slots.push(Arc::new(Mutex::new(dec)));
                ctx.slot_histories.push((Vec::new(), 0));
            }
            Err(e) => {
                ctx.slot_build_failed = true;
                return Err(format!("batching slot build failed: {e}"));
            }
        }
    }
    Ok(())
}

fn write_response(w: &mut impl Write, status: u16, content_type: &str, body: &str) -> Result<(), String> {
    let reason = match status {
        200 => "OK", 400 => "Bad Request", 404 => "Not Found",
        413 => "Payload Too Large", 431 => "Request Header Fields Too Large",
        503 => "Service Unavailable", _ => "Internal Server Error",
    };
    write!(w, "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body).map_err(|e| e.to_string())
}

fn err_response(w: &mut impl Write, status: u16, msg: &str) -> Result<(), String> {
    let code = if status == 404 && msg.starts_with("model not found") {
        "model_not_found"
    } else {
        match status {
            413 => "payload_too_large",
            431 => "headers_too_large",
            503 => "too_many_connections",
            _ => "invalid_request",
        }
    };
    err_response_code(w, status, msg, code)
}

/// OpenAI-shaped error body: {"error":{"message","type","code"}}.
fn err_response_code(w: &mut impl Write, status: u16, msg: &str, code: &str) -> Result<(), String> {
    let ty = if status >= 500 { "server_error" } else { "invalid_request_error" };
    let body = format!("{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
        json_escape(msg), json_escape(ty), json_escape(code));
    write_response(w, status, "application/json", &body)
}

fn is_image_part(p: &Json) -> bool {
    matches!(p.get("type").and_then(|t| t.as_str()), Some("image_url") | Some("image"))
        || p.get("image_url").is_some()
}

/// Collect decoded image bytes from OpenAI `image_url` parts (data URIs only)
/// and Anthropic-style `{"type":"image","source":{"type":"base64","data":…}}`.
fn extract_images(v: &Json, out: &mut Vec<Vec<u8>>) -> Result<(), String> {
    if let Json::Arr(parts) = v {
        for p in parts {
            if !is_image_part(p) { continue; }
            if let Some(url) = p.get("image_url").and_then(|u| u.get("url")).and_then(|u| u.as_str()) {
                out.push(crate::arch::multimodal::decode_data_uri(url)?);
            } else if let Some(data) = p.get("source").and_then(|s| s.get("data")).and_then(|d| d.as_str()) {
                out.push(crate::arch::multimodal::decode_base64(data)?);
            } else if let Some(url) = p.get("url").and_then(|u| u.as_str()) {
                out.push(crate::arch::multimodal::decode_data_uri(url)?);
            } else {
                return Err("image part without url/data".into());
            }
        }
    }
    Ok(())
}

fn content_to_string(v: &Json, image_marker: &str) -> Result<String, String> {
    match v {
        Json::Str(s) => Ok(s.clone()),
        Json::Arr(parts) => {
            let mut out = String::new();
            for p in parts {
                if is_image_part(p) {
                    // Marker(s); handle_chat expands with soft-token
                    // placeholders and overrides their embeddings. Gemma3:
                    // <start_of_image><end_of_image> pair. Gemma4: the
                    // template's <|image|> token (expanded to
                    // boi + soft tokens + eoi by handle_chat).
                    out.push_str(image_marker);
                }
                else if let Some(t) = p.get("text").and_then(|x| x.as_str()) { out.push_str(t); }
                else if let Some(t) = p.as_str() { out.push_str(t); }
            }
            Ok(out)
        }
        _ => Err("unsupported content type".into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat(
    ctx: &mut LoadedModel, w: &mut impl Write, body: &Json, stream: bool,
) -> Result<(), String> {
    handle_chat_slot(ctx, w, body, stream, 0)
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_slot(
    ctx: &mut LoadedModel, w: &mut impl Write, body: &Json, stream: bool, slot: usize,
) -> Result<(), String> {
    let template = ctx.template.as_deref().ok_or("model has no chat template")?;
    let msgs_json = body.get("messages").and_then(|m| m.as_arr()).ok_or("missing messages array")?;
    let mut messages: Vec<Message> = Vec::new();
    let mut images: Vec<Vec<u8>> = Vec::new();
    let image_marker = if ctx.vision.as_ref().is_some_and(|v| v.is_gemma4()) {
        "<|image|>"
    } else {
        "<start_of_image><end_of_image>"
    };
    for m in msgs_json {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        if let Some(c) = m.get("content") { extract_images(c, &mut images)?; }
        let content = m.get("content").map(|c| content_to_string(c, image_marker)).transpose()?.unwrap_or_default();
        let tool_calls = m.get("tool_calls").cloned();
        let name = m.get("name").and_then(|v| v.as_str()).map(|s| s.to_string());
        let tool_call_id = m.get("tool_call_id").and_then(|v| v.as_str()).map(|s| s.to_string());
        messages.push(Message { role, content, tool_calls, name, tool_call_id });
    }
    let tools = body.get("tools");
    let cctx = chat::build_context(&messages, tools, true);
    let prompt_text = chat::render(template, cctx)?;
    if std::env::var_os("SQUEEZE_DEBUG_PROMPT").is_some() {
        eprintln!("--- rendered prompt ---\n{prompt_text}\n---");
    }
    let prompt_ids = ctx.tok.encode(&prompt_text, true);
    if images.is_empty() {
        return finish_request_slot(ctx, w, body, stream, prompt_ids, true, &[], slot);
    }
    // (multimodal path below always uses the primary slot — image
    // encodes are host-CPU work and rare; batching applies to text.)
    // Multimodal request: expand marker pairs with soft-token placeholders,
    // encode images, and override those positions' embeddings. Full prefill
    // only (placeholder ids would poison prefix-KV reuse across images).
    let vision = ctx.vision.clone()
        .ok_or("image input but no vision tower configured (set SQUEEZE_MMPROJ to an mmproj GGUF)")?;
    if !ctx.model.supports_image_embd() {
        return Err("image input not supported by this model/backend (requires a Gemma-family model with image-embedding support)".into());
    }
    let tok_id = |name: &str| ctx.tok.tokens.iter().position(|t| *t == name.as_bytes()).map(|i| i as u32);
    let t_enc = std::time::Instant::now();
    let mut encoded: Vec<Vec<f32>> = Vec::with_capacity(images.len());
    for img in &images { encoded.push(vision.encode_image(img)?); }
    eprintln!("vision encode: {} image(s) in {:.2}s", images.len(), t_enc.elapsed().as_secs_f64());
    let dim = vision.proj_dim();
    let counts: Vec<usize> = encoded.iter().map(|e| {
        if e.len() % dim != 0 { return usize::MAX; }
        e.len() / dim
    }).collect();
    if counts.iter().any(|&c| c == usize::MAX) {
        return Err("vision tower returned misaligned embedding rows".into());
    }
    let (expanded, spans) = if vision.is_gemma4() {
        // Template emits <|image|> (258880); expand to
        // <|image> + <|image|> x N + <image|> (HF replace_image_token).
        let (Some(boi), Some(img_tok), Some(eoi)) =
            (tok_id("<|image>"), tok_id("<|image|>"), tok_id("<image|>")) else {
            return Err("tokenizer lacks <|image>/<|image|>/<image|> tokens".into());
        };
        crate::arch::gemma4vision::expand_gemma4_spans(&prompt_ids, boi, img_tok, eoi, &counts)?
    } else {
        let (Some(start_id), Some(end_id)) = (tok_id("<start_of_image>"), tok_id("<end_of_image>")) else {
            return Err("tokenizer lacks <start_of_image>/<end_of_image>".into());
        };
        let n_soft = counts.first().copied().unwrap_or(0);
        let placeholder = ctx.tok.bos_id.unwrap_or(0);
        crate::arch::multimodal::expand_image_spans(
            &prompt_ids, start_id, end_id, placeholder, n_soft)?
    };
    if spans.len() != images.len() {
        return Err(format!("prompt has {} image marker(s) but {} image(s) were sent", spans.len(), images.len()));
    }
    let mut overrides: Vec<(usize, &[f32])> = Vec::new();
    for (i, &span) in spans.iter().enumerate() {
        for r in 0..counts[i] {
            overrides.push((span + r, &encoded[i][r * dim..(r + 1) * dim]));
        }
    }
    ctx.history.clear();
    ctx.history_kv_len = 0;
    finish_request(ctx, w, body, stream, expanded, true, &overrides)
}

#[allow(clippy::too_many_arguments)]
fn finish_request(
    ctx: &mut LoadedModel, w: &mut impl Write, body: &Json, stream: bool,
    prompt_ids: Vec<u32>, is_chat: bool, embd_overrides: &[(usize, &[f32])],
) -> Result<(), String> {
    finish_request_slot(ctx, w, body, stream, prompt_ids, is_chat, embd_overrides, 0)
}

/// Batched-scheduler entry (contbatch lane): identical semantics to
/// `finish_request` but generation runs on slot `slot`'s decoder +
/// history (slot 0 = primary fields, used by the serial path).
#[allow(clippy::too_many_arguments)]
fn finish_request_slot(
    ctx: &mut LoadedModel, w: &mut impl Write, body: &Json, stream: bool,
    prompt_ids: Vec<u32>, is_chat: bool, embd_overrides: &[(usize, &[f32])], slot: usize,
) -> Result<(), String> {
    let max_tokens = body.get("max_tokens").or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64()).unwrap_or(256) as usize;
    // Slot KV cap (contbatch): extra slots carry a smaller arena.
    let cap_here = if slot == 0 { ctx.kv_cap } else { 512usize };
    if prompt_ids.len() + max_tokens > cap_here {
        return err_response(w, 400, &format!(
            "prompt+max_tokens ({}+{}) exceeds --ctx {}", prompt_ids.len(), max_tokens, cap_here));
    }
    // --- Client-visible knobs: honored correctly or rejected loudly
    // (400) — never silently ignored (final-pass audit). `repeat_penalty`
    // and `top_k` are squeeze extensions kept for llama.cpp-style clients.
    for name in ["temperature", "top_p", "presence_penalty", "frequency_penalty", "repeat_penalty"] {
        if let Some(v) = body.get(name) {
            if v.as_f64().is_none() {
                return err_response_code(w, 400, &format!("{name} must be a number"), "invalid_request");
            }
        }
    }
    let temp_f = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(1.0);
    if !temp_f.is_finite() || !(0.0..=2.0).contains(&temp_f) {
        return err_response_code(w, 400, "temperature must be in [0, 2]", "invalid_request");
    }
    let top_p_f = body.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0);
    if !top_p_f.is_finite() || !(top_p_f > 0.0 && top_p_f <= 1.0) {
        return err_response_code(w, 400, "top_p must be in (0, 1]", "invalid_request");
    }
    let presence_penalty_f = body.get("presence_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let frequency_penalty_f = body.get("frequency_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0);
    for (name, v) in [("presence_penalty", presence_penalty_f), ("frequency_penalty", frequency_penalty_f)] {
        if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
            return err_response_code(w, 400, &format!("{name} must be in [-2, 2]"), "invalid_request");
        }
    }
    let repeat_penalty_f = body.get("repeat_penalty").and_then(|v| v.as_f64()).unwrap_or(1.0);
    if !repeat_penalty_f.is_finite() || repeat_penalty_f <= 0.0 {
        return err_response_code(w, 400, "repeat_penalty must be > 0", "invalid_request");
    }
    let temp = temp_f as f32;
    let top_p = top_p_f as f32;
    let repeat_penalty = repeat_penalty_f as f32;
    let top_k = match body.get("top_k") {
        None => 0,
        Some(v) => match v.as_u64() {
            Some(n) => n as usize,
            None => return err_response_code(w, 400, "top_k must be a non-negative integer", "invalid_request"),
        },
    };
    let seed: u64 = match body.get("seed") {
        None => 0,
        Some(Json::Num(n)) if n.fract() == 0.0 && n.is_finite() => *n as i64 as u64,
        Some(_) => return err_response_code(w, 400, "seed must be an integer", "invalid_request"),
    };
    // logprobs / n: not implemented — loud rejection, never silent drop.
    let logprobs_on = matches!(body.get("logprobs"), Some(Json::Bool(true)))
        || body.get("logprobs").and_then(|v| v.as_f64()).map(|n| n > 0.0).unwrap_or(false);
    if logprobs_on {
        return err_response_code(w, 400, "logprobs is not supported by this server", "unsupported_parameter");
    }
    if let Some(v) = body.get("n") {
        if v.as_u64() != Some(1) {
            return err_response_code(w, 400, "n>1 is not supported (single choice only)", "unsupported_parameter");
        }
    }
    // stop sequences (audit M1): string or ≤4 non-empty strings.
    let mut stop_seqs: Vec<String> = Vec::new();
    match body.get("stop") {
        None => {}
        Some(Json::Str(s)) => {
            if s.is_empty() {
                return err_response_code(w, 400, "stop sequences must be non-empty", "invalid_request");
            }
            stop_seqs.push(s.clone());
        }
        Some(Json::Arr(a)) => {
            if a.len() > 4 {
                return err_response_code(w, 400, "at most 4 stop sequences allowed", "invalid_request");
            }
            for item in a {
                match item.as_str() {
                    Some(s) if !s.is_empty() => stop_seqs.push(s.to_string()),
                    _ => return err_response_code(w, 400, "stop sequences must be non-empty strings", "invalid_request"),
                }
            }
        }
        Some(_) => return err_response_code(w, 400, "stop must be a string or array of strings", "invalid_request"),
    }
    let include_usage = match body.get("stream_options") {
        None => false,
        Some(Json::Obj(_)) => body.get("stream_options")
            .and_then(|o| o.get("include_usage")).and_then(|v| v.as_bool()).unwrap_or(false),
        Some(_) => return err_response_code(w, 400, "stream_options must be an object", "invalid_request"),
    };
    let mut sampler = Sampler::new(temp, top_k, top_p, seed, repeat_penalty);
    sampler.set_penalties(presence_penalty_f as f32, frequency_penalty_f as f32);
    let id = format!("chatcmpl-{}", unix_now());
    let created = unix_now();
    let model_name = ctx.model_name.clone();
    let prompt_len = prompt_ids.len();

    // Unified generation sink state: accumulated decoded text, bytes
    // already streamed, stop-match offset (see sink below).
    let mut gen_text = String::new();
    let mut emitted = 0usize;
    let mut stop_hit: Option<usize> = None;
    if stream {
        if write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n").is_err() {
            return Ok(()); // client already gone; don't burn a generation
        }
    }
    // Generation sink is std::io::Write via closure capture; use a scope block
    // with manual streaming writes inside a helper closure is awkward for
    // borrow rules, so generation is inlined here via generate() + sink.
    let out = {
        let w_ref = &mut *w;
        let tok_ref = &ctx.tok;
        // Speculation verifies with raw argmax: disable it whenever a
        // client knob (stop / presence / frequency / repeat penalties)
        // could make accepted tokens diverge from penalized sampling.
        let allow_spec = temp == 0.0 && repeat_penalty == 1.0 && presence_penalty_f == 0.0
            && frequency_penalty_f == 0.0 && stop_seqs.is_empty()
            && std::env::var_os("SQUEEZE_NO_SPEC").is_none();
        // Slot decoder/history selection (contbatch lane): slot 0 is the
        // primary pair (serial path, byte-identical); extra slots carry
        // their own decoder + conversation history.
        let (hist_slot, kvlen_ptr): (&mut Vec<u32>, *mut usize) = if slot == 0 {
            (&mut ctx.history, &mut ctx.history_kv_len as *mut usize)
        } else {
            let h = &mut ctx.slot_histories[slot - 1];
            (&mut h.0, &mut h.1 as *mut usize)
        };
        // Slot decoders are Arc<Mutex<..>>: the scheduler holds the
        // slot's mutex for the whole generation (pool busy flag makes
        // contention impossible in practice; lock guards the borrow).
        let mut slot_guard = None;
        let dec_slot: &mut dyn Decoder = if slot == 0 {
            &mut *ctx.model
        } else {
            slot_guard = Some(ctx.slots[slot - 1].lock().unwrap());
            &mut ***slot_guard.as_mut().unwrap()
        };
        // SAFETY: kvlen_ptr aliases the same slot's history length field;
        // generate() is the only user and the slot is exclusively ours.
        let kvlen_slot: &mut usize = unsafe { &mut *kvlen_ptr };
        generate(dec_slot, tok_ref, hist_slot, kvlen_slot, &prompt_ids,
                 max_tokens, &mut sampler, allow_spec, embd_overrides, |tid| {
            let piece = tok_ref.decode(&[tid]);
            gen_text.push_str(&piece);
            // Stop match (earliest occurrence wins); streaming holds back
            // any suffix that is a proper prefix of a stop sequence.
            let hit = stop_seqs.iter().filter_map(|s| gen_text.find(s.as_str())).min();
            let safe_end = match hit {
                Some(i) => { stop_hit = Some(i); i }
                None => {
                    let mut hold = 0usize;
                    for s in &stop_seqs {
                        let maxk = s.len().min(gen_text.len());
                        for k in (1..maxk).rev() {
                            if gen_text.ends_with(&s[..k]) { hold = hold.max(k); break; }
                        }
                    }
                    gen_text.len() - hold
                }
            };
            if stream && safe_end > emitted {
                let s = &gen_text[emitted..safe_end];
                let delta = if is_chat {
                    format!("{{\"role\":\"assistant\",\"content\":{}}}", json_escape(s))
                } else { format!("{{\"text\":{}}}", json_escape(s)) };
                let chunk = format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
                    created, json_escape(&model_name), delta);
                if write!(w_ref, "{chunk}").is_err() || w_ref.flush().is_err() {
                    return false; // disconnected: abort generation
                }
                emitted = safe_end;
            }
            stop_hit.is_none()
        })?
    };
    let finish_reason: &str = if stop_hit.is_some() { "stop" } else { out.finish };
    if out.aborted && stop_hit.is_none() { return Ok(()); } // client disconnected; nothing to send
    if stream {
        let end = stop_hit.unwrap_or(gen_text.len());
        if end > emitted {
            let s = &gen_text[emitted..end];
            let delta = if is_chat {
                format!("{{\"content\":{}}}", json_escape(s))
            } else { format!("{{\"text\":{}}}", json_escape(s)) };
            let chunk = format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null}}]}}\n\n",
                json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
                created, json_escape(&model_name), delta);
            let _ = write!(w, "{chunk}");
        }
        let delta = if is_chat { "{}".to_string() } else { format!("{{\"text\":\"\"}}") };
        let mut tail = format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":{}}}]}}\n\n",
            json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
            created, json_escape(&model_name), delta, json_escape(finish_reason));
        if include_usage {
            let usage = ctx.usage(prompt_len, out.ids.len(), out.cached_tokens);
            tail.push_str(&format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[],\"usage\":{}}}\n\n",
                json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
                created, json_escape(&model_name), json::stringify(&usage)));
        }
        tail.push_str("data: [DONE]\n\n");
        write!(w, "{tail}").map_err(|e| e.to_string())?;
        return Ok(());
    }
    // Stop hit: output is the sink-accumulated text before the stop
    // sequence (ids may contain tokens past the stop point). Otherwise
    // decode the ids, stripping a trailing literal eos.
    let text_accum = if let Some(i) = stop_hit {
        gen_text[..i].to_string()
    } else {
        let mut t = ctx.tok.decode_seq(&out.ids);
        // Strip a trailing stop token (eos or Gemma turn-end special).
        let turn_stop = turn_stop_ids(&ctx.tok);
        if let Some(&last) = out.ids.last() {
            if Some(last) == ctx.tok.eos_id || turn_stop.contains(&last) {
                t = ctx.tok.decode_seq(&out.ids[..out.ids.len() - 1]);
            }
        }
        t
    };
    let usage = ctx.usage(prompt_len, out.ids.len(), out.cached_tokens);
    let body_json = if is_chat {
        format!("{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":{}}}],\"usage\":{}}}",
            json_escape(&id), created, json_escape(&model_name), json_escape(&text_accum),
            json_escape(finish_reason), json::stringify(&usage))
    } else {
        format!("{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{}}}",
            json_escape(&id), created, json_escape(&model_name), json_escape(&text_accum),
            json_escape(finish_reason), json::stringify(&usage))
    };
    write_response(w, 200, "application/json", &body_json)
}

/// POST /v1/embeddings (OpenAI-compatible): {"model"?, "input": str|[str]
/// |[int]|[int], "dimensions"?} -> {"object":"list","data":[{"object":
/// "embedding","index":i,"embedding":[...]}],"model":...,"usage":{...}}.
/// `dimensions` truncates + renormalises (MRL; Qwen3-Embedding supports it).
/// Standard base64 (with padding) — OpenAI `encoding_format:"base64"`
/// embeddings are little-endian f32 bytes in this encoding.
fn b64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

fn handle_embeddings(
    lm: &mut LoadedModel, canonical: &str, w: &mut impl Write, body: &Json,
) -> Result<(), String> {
    use crate::arch::embed::Pooling;
    let emb = lm.embedder.as_mut()
        .ok_or_else(|| format!("model {canonical} is not an embedding model (no qwen-family pooling_type GGUF)"))?;
    if emb.pooling() == Pooling::Rank || emb.is_reranker() {
        return Err(format!("model {canonical} is a reranker; use POST /v1/rerank"));
    }
    let encoding_format = body.get("encoding_format").and_then(|v| v.as_str()).unwrap_or("float");
    if encoding_format != "float" && encoding_format != "base64" {
        return Err(format!("unsupported encoding_format {encoding_format:?} (float|base64)"));
    }
    let input = body.get("input").ok_or("missing input")?;
    // Token-id inputs bypass prepare_ids (already tokenised by the client).
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    let mut prompt_tokens = 0usize;
    match input {
        Json::Str(s) => {
            if s.is_empty() { return Err("input string must not be empty".into()); }
            let ids = emb.prepare_ids(&mut lm.tok, s)?;
            prompt_tokens += ids.len();
            seqs.push(ids);
        }
        Json::Arr(a) if !a.is_empty() && a.iter().all(|v| v.as_str().is_some()) => {
            for v in a {
                if v.as_str().unwrap().is_empty() { return Err("input string must not be empty".into()); }
                let ids = emb.prepare_ids(&mut lm.tok, v.as_str().unwrap())?;
                prompt_tokens += ids.len();
                seqs.push(ids);
            }
        }
        Json::Arr(a) if !a.is_empty() && a[0].as_u64().is_some() => {
            let ids: Vec<u32> = a.iter().map(|v| v.as_u64().map(|n| n as u32).ok_or("bad token id in input")).collect::<Result<_, _>>()?;
            prompt_tokens += ids.len();
            seqs.push(ids);
        }
        Json::Arr(a) => {
            for v in a {
                let inner = v.as_arr().ok_or("input must be string, [string], [int] or [[int]]")?;
                let ids: Vec<u32> = inner.iter().map(|x| x.as_u64().map(|n| n as u32).ok_or("bad token id in input")).collect::<Result<_, _>>()?;
                prompt_tokens += ids.len();
                seqs.push(ids);
            }
        }
        _ => return Err("input must be string or array".into()),
    }
    if seqs.is_empty() { return Err("empty input".into()); }
    let dimensions = body.get("dimensions").and_then(|v| v.as_u64()).map(|d| d as usize);
    if let Some(d) = dimensions {
        if d == 0 || d > emb.dim() {
            return Err(format!("dimensions {d} out of range 1..={}", emb.dim()));
        }
    }
    let t0 = std::time::Instant::now();
    let mut embs = emb.embed_seqs(&seqs)?;
    if let Some(d) = dimensions {
        for e in &mut embs {
            e.truncate(d);
            crate::arch::embed::l2_normalize(e);
        }
    }
    eprintln!("embeddings: {} input(s), {prompt_tokens} tokens in {:.3}s ({:.1} tok/s)",
        embs.len(), t0.elapsed().as_secs_f64(), prompt_tokens as f64 / t0.elapsed().as_secs_f64().max(1e-9));
    let data = embs.iter().enumerate().map(|(i, e)| {
        if encoding_format == "base64" {
            let mut bytes = Vec::with_capacity(e.len() * 4);
            for v in e.iter() { bytes.extend_from_slice(&v.to_le_bytes()); }
            format!("{{\"object\":\"embedding\",\"index\":{i},\"embedding\":{}}}", json_escape(&b64_encode(&bytes)))
        } else {
            let vals = e.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(",");
            format!("{{\"object\":\"embedding\",\"index\":{i},\"embedding\":[{vals}]}}")
        }
    }).collect::<Vec<_>>().join(",");
    let resp = format!("{{\"object\":\"list\",\"data\":[{data}],\"model\":{},\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        json_escape(canonical));
    write_response(w, 200, "application/json", &resp)
}

/// POST /v1/rerank (+ /v1/reranking alias, llama.cpp-compatible):
/// {"model"?, "query": str, "documents"|"texts": [str]} ->
/// {"model":..., "object":"list", "results":[{"index":i,
/// "relevance_score":p, "document":{"text":...}} sorted by score desc],
/// "usage":{...}}. Score = P("yes") from the cls head (softmax).
fn handle_rerank(
    lm: &mut LoadedModel, canonical: &str, w: &mut impl Write, body: &Json,
) -> Result<(), String> {
    let emb = lm.embedder.as_mut()
        .ok_or_else(|| format!("model {canonical} is not a reranker (no pooling_type GGUF)"))?;
    if !emb.is_reranker() {
        return Err(format!("model {canonical} is an embedding model (no cls.output head); use POST /v1/embeddings"));
    }
    let query = body.get("query").and_then(|v| v.as_str())
        .ok_or("missing query")?.to_string();
    let docs_json = body.get("documents").or_else(|| body.get("texts")).or_else(|| body.get("input"))
        .ok_or("missing documents array")?;
    let mut docs: Vec<String> = Vec::new();
    match docs_json {
        Json::Str(s) => docs.push(s.clone()),
        Json::Arr(a) => {
            for v in a {
                if let Some(s) = v.as_str() { docs.push(s.to_string()); }
                else if let Some(t) = v.get("text").and_then(|x| x.as_str()) { docs.push(t.to_string()); }
                else { return Err("documents must be strings or {\"text\":...} objects".into()); }
            }
        }
        _ => return Err("documents must be a string or array of strings".into()),
    }
    if docs.is_empty() { return Err("empty documents".into()); }
    let top_n: Option<usize> = match body.get("top_n") {
        None => None,
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Some(n as usize),
            _ => return Err("top_n must be a positive integer".into()),
        },
    };
    let return_docs = match body.get("return_documents") {
        None => true,
        Some(v) => v.as_bool().ok_or("return_documents must be a boolean")?,
    };
    let prompts: Vec<String> = docs.iter().map(|d| emb.rerank_prompt(&query, d)).collect();
    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    let mut prompt_tokens = 0usize;
    for p in &prompts {
        let ids = lm.tok.encode(p, true);
        prompt_tokens += ids.len();
        seqs.push(ids);
    }
    let t0 = std::time::Instant::now();
    let mut scores: Vec<f32> = Vec::with_capacity(seqs.len());
    for s in &seqs { scores.push(emb.rerank_score_ids(s)?); }
    eprintln!("rerank: {} doc(s), {prompt_tokens} tokens in {:.3}s ({:.1} tok/s)",
        docs.len(), t0.elapsed().as_secs_f64(), prompt_tokens as f64 / t0.elapsed().as_secs_f64().max(1e-9));
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal)
        .then(a.cmp(&b)));
    let results = order.iter().take(top_n.unwrap_or(usize::MAX)).map(|&i| {
        if return_docs {
            format!("{{\"index\":{i},\"relevance_score\":{},\"document\":{{\"text\":{}}}}}", 
                scores[i], json_escape(&docs[i]))
        } else {
            format!("{{\"index\":{i},\"relevance_score\":{}}}", scores[i])
        }
    }).collect::<Vec<_>>().join(",");
    let resp = format!("{{\"model\":{},\"object\":\"list\",\"results\":[{results}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        json_escape(canonical));
    write_response(w, 200, "application/json", &resp)
}

struct MultipartPart {
    name: String,
    data: Vec<u8>,
}

fn find_bytes(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() || from > hay.len() - needle.len() {
        return None;
    }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
}

/// Bounded multipart/form-data parser for /v1/audio/transcriptions:
/// the body is already intake-capped (MAX_BODY_BYTES); every scan is
/// driven by delimiter positions in the received bytes.
fn parse_multipart(body: &[u8], content_type: &str) -> Result<Vec<MultipartPart>, String> {
    let lower = content_type.to_ascii_lowercase();
    let bpos = lower.find("boundary=")
        .ok_or("missing multipart boundary in Content-Type")?;
    let rest = &content_type[bpos + "boundary=".len()..];
    let bval = rest.split(';').next().unwrap_or("").trim().trim_matches('"');
    if bval.is_empty() || bval.len() > 200 {
        return Err("invalid multipart boundary".into());
    }
    let mut delim = b"--".to_vec();
    delim.extend_from_slice(bval.as_bytes());
    let mut parts = Vec::new();
    let mut pos = find_bytes(body, &delim, 0)
        .ok_or("multipart boundary not found in body")?;
    loop {
        let after = pos + delim.len();
        if body.get(after..after + 2) == Some(b"--") { break; }
        let hstart = if body.get(after..after + 2) == Some(b"\r\n") { after + 2 }
            else if body.get(after..after + 1) == Some(b"\n") { after + 1 }
            else { return Err("malformed multipart (expected CRLF after boundary)".into()); };
        let hend = find_bytes(body, b"\r\n\r\n", hstart)
            .ok_or("malformed multipart (unterminated part headers)")?;
        let headers = String::from_utf8_lossy(&body[hstart..hend]).into_owned();
        let mut name: Option<String> = None;
        for line in headers.lines() {
            if line.to_ascii_lowercase().starts_with("content-disposition:") {
                if let Some(eq) = line.find("name=") {
                    let v = line[eq + 5..].trim_start_matches('"');
                    let v = v.split('"').next().unwrap_or("");
                    if !v.is_empty() { name = Some(v.to_string()); }
                }
            }
        }
        let dstart = hend + 4;
        let mut tail = b"\r\n".to_vec();
        tail.extend_from_slice(&delim);
        let dend = find_bytes(body, &tail, dstart)
            .ok_or("malformed multipart (unterminated part body)")?;
        if let Some(name) = name {
            parts.push(MultipartPart { name, data: body[dstart..dend].to_vec() });
        }
        pos = dend + 2;
    }
    Ok(parts)
}

/// POST /v1/audio/transcriptions (OpenAI shape, whisper models only).
/// response_format: json (default) | text | verbose_json (window
/// segments). srt/vtt, word timestamps, and prompt conditioning are
/// loud 400s in v1 rather than silent approximations.
fn handle_audio_transcriptions(
    lm: &mut LoadedModel, canonical: &str, w: &mut impl Write,
    content_type: &str, body: &[u8],
) -> Result<(), String> {
    if !content_type.to_ascii_lowercase().contains("multipart/form-data") {
        return Err("expected multipart/form-data with a `file` audio part".into());
    }
    let parts = parse_multipart(body, content_type)?;
    let field = |name: &str| -> Option<String> {
        parts.iter().find(|p| p.name == name)
            .map(|p| String::from_utf8_lossy(&p.data).trim().to_string())
    };
    if let Some(p) = field("prompt") {
        if !p.is_empty() {
            return Err("`prompt` conditioning is not supported in v1".into());
        }
    }
    let granularities: Vec<String> = parts.iter()
        .filter(|p| p.name == "timestamp_granularities[]" || p.name == "timestamp_granularities")
        .map(|p| String::from_utf8_lossy(&p.data).trim().to_string())
        .collect();
    if granularities.iter().any(|g| g == "word") {
        return Err("word-level timestamps are not supported in v1 (segment granularity only)".into());
    }
    let format = field("response_format").unwrap_or_else(|| "json".into());
    match format.as_str() {
        "json" | "text" | "verbose_json" => {}
        other => return Err(format!(
            "unsupported response_format {other:?} (json|text|verbose_json; srt/vtt not supported in v1)")),
    }
    let file = parts.iter().find(|p| p.name == "file")
        .ok_or("missing `file` audio part")?;
    if file.data.is_empty() { return Err("empty `file` audio part".into()); }
    if file.data.len() > 32 * 1024 * 1024 {
        return Err("audio file too large (32 MiB cap)".into());
    }
    let samples = crate::arch::mel::parse_wav(&file.data)?;
    let language = field("language").filter(|s| !s.is_empty());
    let r = lm.model.transcribe_audio(&samples, language.as_deref())
        .map_err(|e| format!("model {canonical}: {e}"))?;
    match format.as_str() {
        "text" => write_response(w, 200, "text/plain; charset=utf-8", &r.text),
        "verbose_json" => {
            let segs = r.segments.iter().enumerate()
                .map(|(i, s)| format!(
                    "{{\"id\":{i},\"object\":\"segment\",\"start\":{},\"end\":{},\"text\":{}}}",
                    s.start, s.end, json_escape(&s.text)))
                .collect::<Vec<_>>().join(",");
            let body = format!(
                "{{\"text\":{},\"language\":{},\"duration\":{},\"segments\":[{segs}]}}",
                json_escape(&r.text), json_escape(&r.language), r.duration);
            write_response(w, 200, "application/json", &body)
        }
        _ => {
            let body = format!("{{\"text\":{}}}", json_escape(&r.text));
            write_response(w, 200, "application/json", &body)
        }
    }
}

/// Lock-free server info: answered without touching generation state, so
/// /health and /v1/models stay instant while a generation runs.
struct ServerInfo {
    model_names: Vec<String>,
}

/// Multi-model registry (U1): models load lazily on first use and stay
/// resident subject to SQUEEZE_MAX_MODELS LRU eviction (0 = keep all).
/// All generation serialises on the one registry mutex (single GPU).
struct Registry {
    files: std::collections::HashMap<String, &'static Model>,
    aliases: std::collections::HashMap<String, String>,
    loaded: std::collections::HashMap<String, LoadedModel<'static>>,
    lru: Vec<String>,
    default_name: String,
    kv_cap_req: usize,
    cuda: bool,
    max_loaded: usize,
}

impl Registry {
    fn resolve(&self, requested: Option<&str>) -> Result<String, String> {
        match requested {
            None => Ok(self.default_name.clone()),
            Some(r) => self.aliases.get(r).cloned().ok_or_else(|| format!("model not found: {r}")),
        }
    }
    fn get_or_load(&mut self, requested: Option<&str>) -> Result<(&mut LoadedModel<'static>, String), String> {
        let canonical = self.resolve(requested)?;
        if !self.loaded.contains_key(&canonical) {
            let lm = load_model(self.files[&canonical], self.kv_cap_req, self.cuda)?;
            self.loaded.insert(canonical.clone(), lm);
            self.lru.push(canonical.clone());
            if self.max_loaded > 0 {
                while self.loaded.len() > self.max_loaded {
                    let Some(victim) = self.lru.iter().find(|n| **n != canonical).cloned() else { break };
                    self.lru.retain(|n| n != &victim);
                    self.loaded.remove(&victim);
                    eprintln!("evicted model {victim} (SQUEEZE_MAX_MODELS={})", self.max_loaded);
                }
            }
        } else {
            self.lru.retain(|n| n != &canonical);
            self.lru.push(canonical.clone());
        }
        Ok((self.loaded.get_mut(&canonical).unwrap(), canonical))
    }
}

/// Rebuilds a decoder identical to slot 0 (batching slot pool).
struct SlotFactory {
    file: &'static Model,
    cfg: ArchConfig,
    decoder_kv: usize,
    backend: crate::arch::Backend,
    gpu_layers_env: Option<usize>,
}

fn load_model(model_file: &'static Model, kv_cap_req: usize, cuda: bool) -> Result<LoadedModel<'static>, String> {
    let cfg = ArchConfig::from_model(model_file)?;
    let kv_cap = kv_cap_req.min(cfg.context_length as usize).max(1);
    let model_name = model_file.get_str("general.name").unwrap_or(&cfg.arch).to_string();
    let template = model_file.get_str("tokenizer.chat_template").map(|s| s.to_string());
    let is_whisper = cfg.arch == "whisper";
    // Whisper legacy files carry no GGUF tokenizer metadata; the empty
    // tokenizer keeps loading working (text encode paths on a whisper
    // model fail loudly in the arch entry points).
    let tok = if is_whisper { Tokenizer::empty() } else { Tokenizer::from_model(model_file).map_err(|e| e.to_string())? };
    let is_gemma = matches!(cfg.arch.as_str(), "gemma2" | "gemma3");
    let is_qwen35 = cfg.arch == "qwen35";
    let is_qwen3moe = cfg.arch == "qwen3moe";
    // U4 partial offload: SQUEEZE_GPU_LAYERS=k runs first k layers on CPU,
    // rest on GPU (qwen-family only; 0 = CPU only, >=nl = GPU only).
    // Backend resolution preserves the pre-factory server semantics exactly
    // (incl. SQUEEZE_GPU_LAYERS=0 -> CPU for qwen2/moe but full CUDA for
    // gemma/qwen35, which the old branch order produced); the arch ->
    // concrete-type mapping itself lives in arch::make_decoder.
    let gpu_layers_env = crate::arch::gpu_layers_env();
    let nl = cfg.block_count as usize;
    // Whisper: CUDA backend available (cuda_whisper); --cuda/SQUEEZE_CUDA
    // selects it via make_decoder's arm, CPU otherwise.
    let use_cpu_only = !cuda || (gpu_layers_env == Some(0) && !is_gemma && !is_qwen35);
    let backend = if use_cpu_only { crate::arch::Backend::Cpu } else { crate::arch::Backend::Cuda };
    if backend == crate::arch::Backend::Cuda && !is_gemma && !is_qwen35 && !is_qwen3moe
        && matches!(gpu_layers_env, Some(k) if k > 0 && k < nl) {
        eprintln!("squeeze: hybrid split at layer {}/{nl} (CPU prefix + GPU suffix)", gpu_layers_env.unwrap());
    }
    // Embedding/reranker GGUFs declare {arch}.pooling_type. Only the CPU
    // qwen-family trunk has an embedding path (v1); a pooling model of any
    // other arch still loads for generation and 400s on embed endpoints.
    let pooling = crate::arch::embed::pooling_of(model_file, &cfg)?;
    let embedder = if pooling != crate::arch::embed::Pooling::None
        && matches!(cfg.arch.as_str(), "qwen2" | "qwen3" | "llama" | "nomic-bert" | "bert") {
        let emb = crate::arch::embed::Embedder::new(model_file, cfg.clone(), kv_cap)?;
        eprintln!("loaded {} model {model_name} (pooling {}, dim {}, embed ctx {kv_cap})",
            if emb.is_reranker() { "reranker" } else { "embedding" },
            emb.pooling().name(), emb.dim());
        Some(emb)
    } else {
        None
    };
    // An embedding/reranker file served for generation anyway gets a small
    // decoder KV (its realistic use is /v1/embeddings|/v1/rerank; this caps
    // the duplicate KV allocation of the separate Embedder instance).
    let decoder_kv = if embedder.is_some() { kv_cap.min(256) } else { kv_cap };
    let slot_decoder_kv = decoder_kv;
    // Extra slots get a capped KV arena (1024): full-context replicas
    // rarely fit alongside slot 0 on 4GiB (weights ~1.1GB/instance
    // dominate). finish_request_slot checks prompt+max against the
    // slot cap for slot>0 and loud-errors instead of overflowing.
    let slot_decoder_kv = slot_decoder_kv.min(512).max(128);
    let decoder: Box<dyn Decoder + 'static> =
        crate::arch::make_decoder(backend, model_file, cfg.clone(), decoder_kv, gpu_layers_env)?;
    // Optional vision tower (multimodal base lane): SQUEEZE_MMPROJ points at
    // an mmproj GGUF; leaked like the text models (process-lifetime server).
    let vision = match std::env::var("SQUEEZE_MMPROJ") {
        Ok(p) if !p.is_empty() => {
            let vm: &'static Model = Box::leak(Box::new(
                Model::open(std::path::Path::new(&p)).map_err(|e| format!("mmproj {p}: {e}"))?));
            match vm.get_str("clip.vision.projector_type")
                .or_else(|| vm.get_str("clip.projector_type")).unwrap_or("") {
                "gemma4v" => {
                    let vt = crate::arch::gemma4vision::Gemma4VisionTower::new(vm)?;
                    eprintln!("loaded gemma4v vision tower {} ({}-dim rows, dynamic token count)", p, vt.proj_dim());
                    Some(VisionKind::Gemma4(Arc::new(vt)))
                }
                "gemma3" => {
                    let vt = crate::arch::multimodal::VisionTower::new(vm)?;
                    eprintln!("loaded vision tower {} ({} soft tokens/image)", p, vt.n_soft_tokens());
                    Some(VisionKind::Gemma3(Arc::new(vt)))
                }
                other => {
                    return Err(format!("mmproj {p}: unsupported projector_type {other:?} (want gemma3 or gemma4v)"));
                }
            }
        }
        _ => None,
    };
    if vision.is_some() && !decoder.supports_image_embd() {
        eprintln!("warning: SQUEEZE_MMPROJ vision tower loaded but model {model_name} does not support image embeddings; image requests to it will fail loudly");
    }
    eprintln!("loaded model {model_name} (ctx {kv_cap})");
    Ok(LoadedModel {
        model: decoder, slots: Vec::new(),
        slot_factory: Some(SlotFactory {
            file: model_file, cfg: cfg.clone(), decoder_kv: slot_decoder_kv, backend, gpu_layers_env,
        }),
        slot_histories: Vec::new(),
        slot_pool: if batching_enabled() { Some(Arc::new(SlotPool::new())) } else { None },
        slot_build_failed: false,
        embedder, vision, tok, template, history: Vec::new(), history_kv_len: 0, model_name, kv_cap,
    })
}

/// Batching gate: enabled only when explicitly requested and not
/// escaped; default (unset) keeps the proven serial path.
fn batching_enabled() -> bool {
    std::env::var_os("SQUEEZE_NO_BATCHING").is_none()
        && std::env::var("SQUEEZE_BATCHING").map(|v| v != "0" && !v.is_empty()).unwrap_or(false)
}

fn max_slots() -> usize {
    std::env::var("SQUEEZE_MAX_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(1, 16)
}

/// Intake bounds (audit H1): legit single-user payloads are far below
/// these (chat/embed JSON is text; even base64 image data-URIs fit), and
/// exceeding them is a loud rejection, never an allocation attempt.
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_HEADER_LINE: usize = 8192;
const MAX_HEADERS: usize = 100;
const MAX_CONNS: usize = 64;
const READ_TIMEOUT_SECS: u64 = 30;
const WRITE_TIMEOUT_SECS: u64 = 60;

/// Bounded connection slots: excess connections get a loud 503 at accept
/// time instead of spawning unbounded threads.
struct ConnSlots { n: Mutex<usize> }
impl ConnSlots {
    fn try_acquire(&self) -> bool {
        let mut g = self.n.lock().unwrap();
        if *g >= MAX_CONNS { return false; }
        *g += 1;
        true
    }
    fn release(&self) {
        let mut g = self.n.lock().unwrap();
        *g = g.saturating_sub(1);
    }
}

/// Read one LF-terminated line with a hard length cap (BufRead::read_line
/// is unbounded). Returns the line incl. terminator; Err past the cap.
fn read_line_limited(r: &mut impl BufRead, max: usize) -> Result<String, String> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let avail = r.fill_buf().map_err(|e| e.to_string())?;
        if avail.is_empty() { break; }
        match avail.iter().position(|&b| b == b'\n') {
            Some(pos) => {
                buf.extend_from_slice(&avail[..=pos]);
                r.consume(pos + 1);
                break;
            }
            None => {
                buf.extend_from_slice(avail);
                let n = avail.len();
                r.consume(n);
            }
        }
        if buf.len() > max { return Err("header line too long".into()); }
    }
    if buf.len() > max { return Err("header line too long".into()); }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

pub fn run(model_paths: &[std::path::PathBuf], port: u16, kv_cap: usize, cuda: bool) -> Result<(), String> {
    if model_paths.is_empty() { return Err("no model paths given".into()); }
    // Intentional process-lifetime leaks: connection threads borrow the
    // model mappings for the whole server lifetime (never exits cleanly).
    let mut files = std::collections::HashMap::new();
    let mut aliases = std::collections::HashMap::new();
    let mut model_names: Vec<String> = Vec::new();
    for path in model_paths {
        let model_file: &'static Model = Box::leak(Box::new(
            Model::open_any(path).map_err(|e| format!("{}: {e}", path.display()))?));
        let cfg = ArchConfig::from_model(model_file).map_err(|e| format!("{}: {e}", path.display()))?;
        let canonical = model_file.get_str("general.name").map(|s| s.to_string())
            .unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| cfg.arch.clone()));
        if files.contains_key(&canonical) {
            return Err(format!("duplicate model name {canonical} ({})", path.display()));
        }
        if let Some(stem) = path.file_stem().map(|s| s.to_string_lossy().into_owned()) {
            aliases.entry(stem).or_insert_with(|| canonical.clone());
        }
        if let Some(fname) = path.file_name().map(|s| s.to_string_lossy().into_owned()) {
            aliases.entry(fname).or_insert_with(|| canonical.clone());
        }
        aliases.insert(canonical.clone(), canonical.clone());
        files.insert(canonical.clone(), model_file);
        model_names.push(canonical);
    }
    let default_name = model_names[0].clone();
    let max_loaded: usize = std::env::var("SQUEEZE_MAX_MODELS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let registry = Registry {
        files, aliases, loaded: std::collections::HashMap::new(), lru: Vec::new(),
        default_name, kv_cap_req: kv_cap, cuda, max_loaded,
    };
    // One generation at a time (single GPU): the registry mutex serialises
    // compute, but connections run on their own threads so health/models
    // and queued clients never block the accept loop.
    let shared = Arc::new(Mutex::new(registry));
    let info = Arc::new(ServerInfo { model_names });
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    eprintln!("squeeze serving [{}] on http://127.0.0.1:{port} (ctx {kv_cap})", info.model_names.join(", "));
    let slots = Arc::new(ConnSlots { n: Mutex::new(0) });
    for stream in listener.incoming() {
        let mut stream = match stream { Ok(s) => s, Err(_) => continue };
        if !slots.try_acquire() {
            let _ = err_response(&mut stream, 503, "too many concurrent connections");
            continue;
        }
        let shared = shared.clone();
        let info = info.clone();
        let slots = slots.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_conn(&shared, &info, &mut stream) {
                eprintln!("connection error: {e}");
            }
            slots.release();
        });
    }
    Ok(())
}

fn handle_conn(shared: &Mutex<Registry>, info: &ServerInfo, stream: &mut std::net::TcpStream) -> Result<(), String> {
    // Slow-loris guard: a stalled client times out instead of holding a
    // connection thread (and the generation mutex once queued) forever.
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(WRITE_TIMEOUT_SECS)));
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let first = match read_line_limited(&mut reader, MAX_HEADER_LINE) {
        Ok(l) => l,
        Err(e) => { let _ = err_response(stream, 431, &e); return Ok(()); }
    };
    if first.is_empty() { return Ok(()); }
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len: Option<usize> = None;
    let mut content_type = String::new();
    for hi in 0..MAX_HEADERS {
        let line = match read_line_limited(&mut reader, MAX_HEADER_LINE) {
            Ok(l) => l,
            Err(e) => { let _ = err_response(stream, 431, &e); return Ok(()); }
        };
        if line.is_empty() || line == "\r\n" || line == "\n" { break; }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            }
            if k.trim().eq_ignore_ascii_case("content-length") {
                let parsed: usize = match v.trim().parse() {
                    Ok(n) => n,
                    Err(_) => {
                        let _ = err_response(stream, 400, "invalid Content-Length");
                        return Ok(());
                    }
                };
                if content_len.map(|prev| prev != parsed).unwrap_or(false) {
                    let _ = err_response(stream, 400, "conflicting Content-Length headers");
                    return Ok(());
                }
                content_len = Some(parsed);
            }
        }
        if hi == MAX_HEADERS - 1 {
            // Header block never terminated within the cap.
            let _ = err_response(stream, 431, "too many headers");
            return Ok(());
        }
    }
    let content_len = content_len.unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        // Reject WITHOUT allocating or reading the claimed body: the
        // size is client-supplied (audit H1).
        let _ = err_response(stream, 413, "request body too large");
        return Ok(());
    }
    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 { reader.read_exact(&mut body_bytes).map_err(|e| e.to_string())?; }
    let body_text = String::from_utf8_lossy(&body_bytes).into_owned();

    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => write_response(stream, 200, "application/json", "{\"status\":\"ok\"}"),
        ("GET", "/v1/models") => {
            let data = info.model_names.iter()
                .map(|n| format!("{{\"id\":{},\"object\":\"model\"}}", json_escape(n)))
                .collect::<Vec<_>>().join(",");
            let body = format!("{{\"object\":\"list\",\"data\":[{data}]}}");
            write_response(stream, 200, "application/json", &body)
        }
        ("POST", "/v1/chat/completions") => {
            let body = match json::parse(&body_text) {
                Ok(b) => b,
                Err(e) => return err_response(stream, 400, &e),
            };
            let stream_flag = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let requested = body.get("model").and_then(|v| v.as_str()).map(|s| s.to_string());
            // Contbatch dispatch: acquire a slot (building extras lazily
            // under the lock), swap it into the primary fields, drop the
            // lock for generation, swap back. Slot 0 = serial path when
            // batching is off (finish_request == finish_request_slot(..,0)
            // on the primary decoder, registry lock held throughout —
            // byte-identical to pre-batch behavior).
            let mut reg = shared.lock().unwrap();
            match reg.get_or_load(requested.as_deref()) {
                Ok((lm, _)) => {
                    let pool = lm.slot_pool.clone();
                    if let Some(pool) = pool {
                        if let Err(e) = ensure_slots(lm) {
                            eprintln!("batching: slot build failed ({e}); falling back to serial slot 0");
                        }
                        let n_slots = lm.slots.len() + 1;
                        drop(reg);
                        let slot = pool.acquire(n_slots);
                        // No-swap generation: lock held only for the
                        // get_or_load; handle_chat_slot selects the
                        // slot's own decoder+history (finish_request_slot)
                        // and lock is dropped before generating. Slot
                        // exclusivity = pool busy flag (all batched
                        // entries acquire first).
                        let r = {
                            let mut reg = shared.lock().unwrap();
                            match reg.get_or_load(requested.as_deref()) {
                                Ok((lm, _)) => {
                                    let lm_ptr = lm as *mut LoadedModel<'static>;
                                    drop(reg);
                                    // SAFETY: stable 'static model owned by
                                    // registry; slot-exclusive by pool flag;
                                    // generation touches only slot-selected
                                    // decoder/history + read-only ctx fields.
                                    unsafe { handle_chat_slot(&mut *lm_ptr, stream, &body, stream_flag, slot) }
                                }
                                Err(e) => Err(e),
                            }
                        };
                        pool.release(slot);
                        return match r {
                            Ok(()) => Ok(()),
                            Err(e) => err_response(stream, 400, &e),
                        };
                    }
                    match handle_chat(lm, stream, &body, stream_flag) {
                        Ok(()) => Ok(()),
                        Err(e) => err_response(stream, 400, &e),
                    }
                }
                Err(e) => err_response(stream, if e.starts_with("model not found") { 404 } else { 400 }, &e),
            }
        }
        ("POST", "/v1/completions") => {
            let body = match json::parse(&body_text) {
                Ok(b) => b,
                Err(e) => return err_response(stream, 400, &e),
            };
            let stream_flag = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let prompt = match body.get("prompt") {
                Some(Json::Str(s)) => s.clone(),
                Some(Json::Arr(a)) if a.len() == 1 => a[0].as_str().unwrap_or("").to_string(),
                _ => return err_response(stream, 400, "missing prompt"),
            };
            let requested = body.get("model").and_then(|v| v.as_str()).map(|s| s.to_string());
            let mut reg = shared.lock().unwrap();
            match reg.get_or_load(requested.as_deref()) {
                Ok((lm, _)) => {
                    let prompt_ids = lm.tok.encode(&prompt, true);
                    match finish_request(lm, stream, &body, stream_flag, prompt_ids, false, &[]) {
                        Ok(()) => Ok(()),
                        Err(e) => err_response(stream, 400, &e),
                    }
                }
                Err(e) => err_response(stream, if e.starts_with("model not found") { 404 } else { 400 }, &e),
            }
        }
        ("POST", "/v1/embeddings") => {
            let body = match json::parse(&body_text) {
                Ok(b) => b,
                Err(e) => return err_response(stream, 400, &e),
            };
            let requested = body.get("model").and_then(|v| v.as_str()).map(|s| s.to_string());
            let mut reg = shared.lock().unwrap();
            match reg.get_or_load(requested.as_deref()) {
                Ok((lm, canonical)) => match handle_embeddings(lm, &canonical, stream, &body) {
                    Ok(()) => Ok(()),
                    Err(e) => err_response(stream, 400, &e),
                },
                Err(e) => err_response(stream, if e.starts_with("model not found") { 404 } else { 400 }, &e),
            }
        }
        ("POST", "/v1/rerank") | ("POST", "/v1/reranking") => {
            let body = match json::parse(&body_text) {
                Ok(b) => b,
                Err(e) => return err_response(stream, 400, &e),
            };
            let requested = body.get("model").and_then(|v| v.as_str()).map(|s| s.to_string());
            let mut reg = shared.lock().unwrap();
            match reg.get_or_load(requested.as_deref()) {
                Ok((lm, canonical)) => match handle_rerank(lm, &canonical, stream, &body) {
                    Ok(()) => Ok(()),
                    Err(e) => err_response(stream, 400, &e),
                },
                Err(e) => err_response(stream, if e.starts_with("model not found") { 404 } else { 400 }, &e),
            }
        }
        ("POST", "/v1/audio/transcriptions") => {
            // Parse first (outside the registry lock) only to resolve
            // the requested model name; the handler re-parses under the
            // lock so one code path owns all validation.
            let requested = parse_multipart(&body_bytes, &content_type).ok()
                .and_then(|parts| parts.iter().find(|p| p.name == "model")
                    .map(|p| String::from_utf8_lossy(&p.data).trim().to_string()))
                .filter(|s| !s.is_empty());
            let mut reg = shared.lock().unwrap();
            match reg.get_or_load(requested.as_deref()) {
                Ok((lm, canonical)) => match handle_audio_transcriptions(lm, &canonical, stream, &content_type, &body_bytes) {
                    Ok(()) => Ok(()),
                    Err(e) => err_response(stream, 400, &e),
                },
                Err(e) => err_response(stream, if e.starts_with("model not found") { 404 } else { 400 }, &e),
            }
        }
        _ => err_response(stream, 404, "not found"),
    }
}
