//! Per-architecture forward implementations. Each arch module owns its
//! equations; shared machinery (GGUF loading, tokenizing, quant kernels)
//! lives outside.
//!
//! Construction is centralised here (adapted from llama.cpp's
//! `llama_model_create` → `llama_model_mapping` factory in
//! src/llama-model.cpp and mistral.rs's loader registry): callers (CLI
//! `run`, server `load_model`) resolve only the *backend* (CPU vs CUDA,
//! hybrid split) and call [`make_decoder`]; the arch-string → concrete
//! type mapping lives exactly once, below.
//!
//! Adding a new arch (checklist — the whole list):
//! 1. `src/arch/<name>.rs` CPU forward (+ `src/arch/cuda_<name>.rs` CUDA
//!    forward embedding `cuda_common::CudaCommon` when SM86 support lands;
//!    reuse `load_kernel_module`/`load_fns`/`upload_tensors` and the
//!    `crate::launch!` macro — do not copy host helpers).
//! 2. One `Decoder` impl in `src/server.rs` (trait below; forward_prompt /
//!    forward_prompt_all / forward_token + recurrent/MTP hooks if needed).
//! 3. One match arm in [`make_decoder`] (CPU arm, CUDA arm) — this is the
//!    only dispatch edit; no CLI/server arch-string checks anywhere else.
//! 4. Config: reuse `ArchConfig` fields, or resolve tensors in
//!    `src/config.rs` (`resolve_layers` / `resolve_hybrid_layers` pattern)
//!    so CPU and CUDA share resolution/validation exactly once.
//! 5. Tokenizer: dispatch on `tokenizer.ggml.*` metadata in
//!    `src/tokenizer.rs` if the family needs a new pre-type/model kind.
//! 6. Verify: `cargo test --release`, ignored GPU parity test
//!    (`gpu_matches_cpu_logits` pattern per arch module), greedy spot
//!    checks CPU+CUDA vs a known-good baseline on a real file.
pub mod bert;
pub mod embed;
pub mod cuda_common;
pub mod cuda_gemma;
pub mod cuda_gemma4;
pub mod cuda_qwen35;
pub mod cuda_phi3;
pub mod cuda_qwen3moe;
pub mod cuda_whisper;
pub mod cuda_qwen2;
pub mod gemma;
pub mod gemma4;
pub mod gemma4vision;
pub mod mel;
pub mod multimodal;
pub mod phi3;
pub mod whisper;
pub mod qwen2;
pub mod qwen35;
pub mod qwen3moe;

use crate::config::ArchConfig;
use crate::gguf::Model;

/// Never-called placeholder installed in a slot's Arc<Mutex> while its
/// real decoder is swapped into the primary field (contbatch scheduler).
/// Every method errors loudly so an accidental call cannot pass silently.
pub struct PlaceholderDecoder;
impl Decoder for PlaceholderDecoder {
    fn vocab(&self) -> usize { 0 }
    fn forward_prompt(&mut self, _ids: &[u32], _p: usize) -> Result<Vec<f32>, String> {
        Err("placeholder decoder: slot swap invariant violated".into())
    }
    fn forward_prompt_all(&mut self, _ids: &[u32], _p: usize) -> Result<Vec<f32>, String> {
        Err("placeholder decoder: slot swap invariant violated".into())
    }
    fn forward_token(&mut self, _id: u32, _p: usize) -> Result<Vec<f32>, String> {
        Err("placeholder decoder: slot swap invariant violated".into())
    }
}

/// Backend interface: CPU (arch::qwen2) or CUDA (arch::cuda_qwen2).
/// forward_* return owned logits (CPU copies its internal buffer; CUDA dtoh).
/// Implementations live in `src/server.rs`; construction lives in
/// [`make_decoder`] below.
pub trait Decoder: Send {
    fn vocab(&self) -> usize;
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String>;
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String>;
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String>;
    /// Multimodal prefill: like forward_prompt, but positions listed in
    /// `overrides` (index into `ids`, row = one text-embeddingdim vector)
    /// use the given embedding verbatim instead of the token embedding
    /// lookup (no sqrt(embd) scaling — llama.cpp `build_inp_embd` bypass).
    /// Backends without an embedding-override hook keep the default error.
    /// Seq2seq encoder-output seam (whisper): store encoder rows
    /// ([T][d] flattened, passed as (0, rows)) for cross-attention.
    /// Backends without an encoder keep the default loud error.
    fn set_encoder_output(&mut self, _rows: &[(usize, &[f32])]) -> Result<(), String> {
        Err("encoder output not supported by this backend".into())
    }
    /// Audio transcription (whisper): full-clip samples -> text.
    /// Non-ASR backends keep the default loud error.
    fn transcribe_audio(&mut self, _samples: &[f32], _language: Option<&str>)
        -> Result<whisper::Transcription, String> {
        Err("audio transcription not supported by this model".into())
    }
    fn supports_image_embd(&self) -> bool { false }
    fn forward_prompt_embd(&mut self, _ids: &[u32], _start_pos: usize,
                           _overrides: &[(usize, &[f32])]) -> Result<Vec<f32>, String> {
        Err("image embeddings not supported by this backend".into())
    }
    /// Hybrid archs with recurrent (non-KV) state (GDN): state cannot be
    /// truncated like KV rows, so prefix reuse is resume-or-reset and
    /// speculation is disabled (see server generate()).
    fn has_recurrent_state(&self) -> bool { false }
    fn reset_state(&mut self) -> Result<(), String> { Ok(()) }
    /// Tokens folded into recurrent state (== KV length for hybrids).
    fn state_pos(&self) -> usize { usize::MAX }
    fn snapshot_state(&mut self) -> Result<(), String> { Ok(()) }
    fn restore_state(&mut self) -> Result<(), String> { Ok(()) }
    /// MTP (NextN) draft head: greedy draft step for `token` at `pos` given
    /// the previous trunk hidden row; returns (drafted token, h_out) to chain.
    fn mtp_available(&self) -> bool { false }
    fn mtp_pending_h(&self) -> Option<&[f32]> { None }
    fn mtp_draft(&mut self, _token: u32, _h_prev: &[f32], _pos: usize)
        -> Result<(u32, Vec<f32>), String> { Err("mtp not available".into()) }
    /// Replay accepted tokens with one batched forward instead of the
    /// per-token loop (only where the backend's batched forward is
    /// bitwise-identical to its token loop, e.g. CudaQwen35 dp4a path).
    fn mtp_replay_batched(&self) -> bool { false }
}

/// Resolved backend for [`make_decoder`]. Callers own env/flag resolution
/// (CLI `SQUEEZE_CUDA`, server `--cuda`, `SQUEEZE_GPU_LAYERS=0` semantics);
/// this enum is the only input the factory needs besides the split request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Cuda,
}

/// Parse `SQUEEZE_GPU_LAYERS=k` (U4 partial offload split request) once;
/// shared by the CLI and server paths.
pub fn gpu_layers_env() -> Option<usize> {
    std::env::var("SQUEEZE_GPU_LAYERS").ok().and_then(|v| v.parse().ok())
}

/// The single arch-construction entry point (both CLI `run` paths and the
/// server's `load_model`): maps `cfg.arch` + backend to the concrete
/// decoder. `hybrid_split` is the raw `SQUEEZE_GPU_LAYERS` request; it is
/// honoured only for CUDA qwen-family dense models (first k layers CPU,
/// rest GPU), ignored for gemma/qwen35 (no hybrid wiring), and a loud
/// error for qwen3moe — exactly the pre-factory CLI/server semantics.
pub fn make_decoder<'m>(
    backend: Backend,
    m: &'m Model,
    cfg: ArchConfig,
    kv_cap: usize,
    hybrid_split: Option<usize>,
) -> Result<Box<dyn Decoder + 'm>, String> {
    let nl = cfg.block_count as usize;
    let hybrid = matches!(hybrid_split, Some(k) if k > 0 && k < nl);
    // Unknown archs are a loud error in both arms — no silent dense
    // fallback (a new family must add its arm here deliberately).
    let unsupported = |arch: &str| -> String {
        format!("unsupported arch '{arch}' (supported: qwen2, qwen3, llama, smollm3, phi3, gemma2, gemma3, gemma4, qwen35, qwen3moe, whisper)")
    };
    Ok(match backend {
        Backend::Cpu => match cfg.arch.as_str() {
            // Embed-only encoder: Decoder stub (generation methods Err);
            // real work goes through arch::embed::Embedder dispatch.
            "nomic-bert" | "bert" => Box::new(bert::BertEncoder::new(m, &cfg)?),
            // Seq2seq ASR (legacy GGML files): generation methods fail
            // loudly; real work via transcribe_audio/set_encoder_output.
            "whisper" => Box::new(whisper::WhisperDecoder::new(m)?),
            "gemma4" => Box::new(gemma4::Gemma4::new(m, cfg, kv_cap)?),
            "gemma2" | "gemma3" => Box::new(gemma::Gemma::new(m, cfg, kv_cap)?),
            "qwen35" => Box::new(qwen35::Qwen35::new(m, cfg, kv_cap)?),
            "qwen3moe" => Box::new(qwen3moe::Qwen3Moe::new(m, cfg, kv_cap)?),
            "qwen2" | "qwen3" | "llama" | "smollm3" => Box::new(qwen2::Qwen2::new(m, cfg, kv_cap)?),
            "phi3" => Box::new(phi3::Phi3::new(m, cfg, kv_cap)?),
            other => return Err(unsupported(other)),
        },
        Backend::Cuda => {
            if hybrid && cfg.arch == "qwen3moe" {
                return Err("qwen3moe: hybrid GPU-layer split not implemented; use full CUDA or SQUEEZE_GPU_LAYERS=0 (CPU)".into());
            }
            match cfg.arch.as_str() {
                // CPU encoder stub (embed-only serving; see CPU arm note).
                "nomic-bert" | "bert" => Box::new(bert::BertEncoder::new(m, &cfg)?),
                "phi3" => Box::new(cuda_phi3::CudaPhi3::new(m, cfg, kv_cap)?),
                "whisper" => Box::new(cuda_whisper::CudaWhisper::new(m, cfg)?),
                "gemma4" => Box::new(cuda_gemma4::CudaGemma4::new(m, cfg, kv_cap)?),
                "qwen35" => Box::new(cuda_qwen35::CudaQwen35::new(m, cfg, kv_cap)?),
                "gemma2" | "gemma3" => Box::new(cuda_gemma::CudaGemma::new(m, cfg, kv_cap)?),
                "qwen3moe" => Box::new(cuda_qwen3moe::CudaQwen3Moe::new(m, cfg, kv_cap)?),
                "qwen2" | "qwen3" | "llama" if hybrid => {
                    let k = hybrid_split.unwrap();
                    Box::new(cuda_qwen2::HybridQwen2::new(m, cfg, kv_cap, k)?)
                }
                "qwen2" | "qwen3" | "llama" | "smollm3" => Box::new(cuda_qwen2::CudaQwen2::new(m, cfg, kv_cap)?),
                other => return Err(unsupported(other)),
            }
        }
    })
}
