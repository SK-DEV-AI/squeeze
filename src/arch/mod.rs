//! Per-architecture forward implementations. Each arch module owns its
//! equations; shared machinery (GGUF loading, tokenizing, quant kernels)
//! lives outside. Add a module per arch family:
//!   qwen2  — dense GQA transformer (also the base for qwen3-dense config)
//!   (later) qwen3_5/gdn hybrid, gemma, deepseek (MLA+MoE)
pub mod cuda_gemma;
pub mod cuda_qwen2;
pub mod gemma;
pub mod qwen2;
