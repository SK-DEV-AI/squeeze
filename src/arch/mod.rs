//! Per-architecture forward implementations. Each arch module owns its
//! equations; shared machinery (GGUF loading, tokenizing, quant kernels)
//! lives outside. Add a module per arch family:
//!   qwen2  — dense GQA transformer (also the base for qwen3-dense config)
//!   qwen35 — hybrid GatedDeltaNet CPU (CUDA follow-up lane)
//!   gemma  — gemma2/gemma3 dense
//!   (later) deepseek (MLA+MoE)
pub mod cuda_gemma;
pub mod cuda_qwen35;
pub mod cuda_qwen3moe;
pub mod cuda_qwen2;
pub mod gemma;
pub mod qwen2;
pub mod qwen35;
pub mod qwen3moe;
