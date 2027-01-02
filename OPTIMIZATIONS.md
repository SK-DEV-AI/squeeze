# squeeze — optimization transfer matrix

Single checklist answering: **"optimization X — does it apply to family Y,
and has anyone measured it there?"** Exists so no optimization is forgotten
when a new model family is added (user concern, 2026-12-28).

**Rule (standing):** when a new family/modality lane lands, the maintainer
fills that family's column for EVERY row below before merge — ✅ applied +
measured / ✗ measured null here / — not applicable (reason) / ⬜ untested
(owning lane + trigger). A new-family lane's brief must point at this file.
Detail per row lives in STATUS.md (audit/debt) and EXPERIMENTS.md (nulls).

Legend: ✅ applied+measured · 🟡 partial/env-only · ✗ measured null/rejected here · ⬜ untested · — n/a

## Global (engine-wide, automatic for any family once its arch module exists)

| Optimization | qwen2/3 | gemma2/3 | qwen3.5 GDN | qwen3moe | gemma4 | llama | vision | embed |
|---|---|---|---|---|---|---|---|---|
| GGUF mmap loader + config resolution | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Tokenizer dispatch (BPE/SPM/UGM/WordPiece per file) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| CPU quant kernels (per type, incl. Q5_K/IQ4) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 Q8_0 measured, other quants ⬜ |
| Phase-aware thread pool (12/12, measured) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| CPU parallel-heads attention (pool job, default-on ≥512) | ✅ | ✅ | ✅ attn layers | ✅ (1.77–1.79×, bitwise) | ✅ | ✅ | ✗ already parallel in-tower (spawn share ≤0.14%, pool-ize below bar) | ✅ via trunk |
| Sampling + repeat penalty | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| Prefix-KV reuse (server) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| Prompt-lookup speculation (greedy, JSON-guarded) | ✅ | ✅ | 🟡 hybrids excluded by design | ✅ | ⬜ | ✅ | — | — |
| Safetensors→GGUF converter | ✅ | ✅ | ⬜ | ✅ | ⬜ | ✅ | 🟡 text-only (gemma3) | ⬜ |
| Q8_0 KV (CPU f16-scales / CUDA f32-scales) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 CPU f32-KV batched default (0.999-class); CUDA embedder f32-KV default-on when CUDA requested (0.999621 mean / 0.999363 min vs CPU on FiQA 192; FA2-f32 query-blocked path at T≥512 measured 5–12.5x long-doc speedups at cosine ≥0.99999 vs direct; `SQUEEZE_EMBED_CUDA=0` / `SQUEEZE_NO_FA2F32=1` escape) |

## Per-family CUDA (port + measure each time — never assume transfer)

| Optimization | qwen2/3 | gemma2/3 | qwen3.5 GDN | qwen3moe | gemma4 | llama | vision | embed |
|---|---|---|---|---|---|---|---|---|
| dp4a GEMV decode | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ via CudaQwen2 + interleaved-rope kernels | ✅ via text-tower CUDA (embd hook landed) | ⬜ |
| BF16 MMA prefill | ✅ | ✅ | ✅ | ✅ grouped experts | ✅ | ✅ via CudaQwen2 + interleaved-rope kernels | ✅ via text tower | ⬜ |
| bf16act staging (default-on) | ✅ +34% | ✅ +24% | ✅ +20% | ✗ 1.002× excluded | ✅ +16% | ✅ (via qwen2 module) | ✅ via text tower | ⬜ |
| FA2 prefill attention | ✅ | ✅ | ✅ (was stale ⬜; 2039 vs 1219 tok/s) | 🟡 implemented, ~1.00× expert-bound | ✅ hd256+512 (FA2-512 built) | ✅ via CudaQwen2 + interleaved-rope kernels | ✅ via text tower | ⬜ |
| CUDA graphs decode | ✅ | ✅ | ✅ | ✅ Softmax/Sigmoid default-on | ✅ +1.5% | ✅ via CudaQwen2 + interleaved-rope kernels | ✅ via text tower | ⬜ |
| Split-KV decode (≥4096 pos) | ✅ | ✅ measured 52.9 vs 33.0 tok/s @5587 (1.60×), byte-identical | ✅ | ✅ | ✅ +hd512 built | ✅ via CudaQwen2 + interleaved-rope kernels | ✅ via text tower (gemma cell) | — |
| Windowed low-bit KV (K6/K7 cold) | ✅ DEFAULT ON (2048/K7; =0 escapes): decode 1.05×, prefill 0.89× @8701 unlocked, VRAM −26.1% @32K realized; graphs cover the pre-window segment only (pos < window) | ⬜ (+V-outlier caution) | ⬜ | ⬜ | ⬜ | ⬜ | — | — |
| SWA clamp (config-driven) | ✅ | ✅ | — | ✅ | ✅ per-layer-type | ✅ | ✅ via text tower | 🟡 code-present, unexercised (use_sliding_window=false) |

**llama CUDA rope:** fixed 2026-12-30 — `_il` interleaved kernel variants are dispatched from config `rope_interleaved`; Llama-3.2-1B CUDA greedy is byte-identical to CPU.

## Arch-specific (exist only where the architecture has the structure)

| Optimization | Where | Transfer rule |
|---|---|---|
| GDN scan2 warp-shard + bit-exact AVX scan | qwen3.5 only | re-measure if another GDN/hybrid family lands |
| MTP draft/verify (default-OFF, DRAM-bound) | qwen3.5 MTP head only | only families shipping MTP heads; measured slower everywhere tried |
| Grouped-by-expert prefill | qwen3moe only | any future MoE family: port + measure |
| Device router + faithful glibc expf/logf ports | qwen3moe only | All gatings default-on (`SQUEEZE_MOE_GRAPHS=0` escapes); device logf proven 0 mismatches over 500,027 cases vs host glibc 2.44 |
| Gemma softcap / sandwich-norm / shared-KV / PLE paths | gemma2/3/4 modules | per-Gemma-generation; verify per checkpoint |
| Vision SigLIP+projector (CPU encode ~42s post-hardening; CUDA embd hook landed — override rows via copy_rows_dequant launches, server CUDA answer byte-identical to CPU) | gemma3-4b only | new VLM = new tower research; remaining: token-prefix parity is inherent class (STATUS multimodal bullet) |
| Gemma4 vision tower (dyn-res bicubic, ClippableLinear projector; encode 2.6s; CPU+CUDA hooks) | gemma4 E2B (E4B untested — no mmproj on disk) | audio tower = separate streaming-conformer lane (design in finalready) |
| Embedding pooling (last-token ✅ measured / mean+CLS 🟡 unit-tested, ⬜ real-file) | embed.rs; RANK decoder head ✅ (Qwen3-Reranker) | BERT-family encoders (mean/CLS) = v2 candidate (nomic/minilm/bge) |
| Bidirectional attention encoder | ✅ nomic-bert/bert CPU (src/arch/bert.rs, WordPiece, mean pooling; cosine ≥0.99935 vs llama.cpp on 8 texts) | CUDA BERT encoder not implemented; CUDA embedder remains Qwen-trunk only (default-on f32-KV) |
| NoPE layers (rope-free every Nth) | SmolLM3-3B CPU+CUDA (qwen2 trunk fork + NoPE dispatch in interleaved kernels) | CUDA graphs/split-KV remain measured follow-ups if profiles justify them |
| Longrope (short/long factor switch by ctx) | Phi-4-mini CPU+CUDA (phi3.rs + cuda_phi3.rs; exact 64/64 @ctx4096+8192; CUDA token-identical at both caps; attn-par ported 1.67–1.84× bitwise) | CUDA graphs/split-KV/FA2 not yet for phi3 |
| Interleaved rope pairing (llama) | ✅ CPU+CUDA (config-driven `rope_interleaved`, `_il` kernels) | SmolLM3 CUDA arm enabled; Phi-3 uses its own partial-rotary kernels |
| Recall@k harness (embeddings yardstick) | ✅ bench/recall.py (FiQA subset; default ≡ HF recall) | standing eval for any future embedder change |
| Skip-logits trunk forward (embed waste) | ✅ −156 MB RSS, bitwise-identical outputs | generation path untouched (flag defaults off there) |
| Cross-text batching (embed throughput) | ✗ measured null here (batch24≡single24 interleaved) | revisit trigger: many-short-doc indexing demand |
| Sparse-attention variants | per checkpoint only (row 25, STATUS) | never generic — dispatch lives in the arch module |

## Globally measured nulls / decided-against (do not re-try without new evidence)

- Hugepages decode: noise-null (opt-in only).
- Release-profile variants (thin-LTO/opt2/z/ICF/static/PGO): current profile optimal.
- BN256/BK64 tiles, CUTLASS swizzle, persistent-static scheduling, expanded-byte repack: env-only or rejected (EXPERIMENTS.md).
- Stream-K/split-K: decided against 2026-12-27 (bitwise exactness default).
- Cross-layer KV sharing (MiniCache / trained codec): ✗ measured dead on qwen3-1.7b + gemma3 (cosine ≈0.00).
- Double-buffered MMA staging: measured worse (occupancy), reverted. B-ldmatrix.trans: failed empirical tests.
- TurboQuant KV: measured no-go vs shipped windowed-K7 at equal bytes; revisit only on ≥32K-primary evidence.
- SSD cold-tier spill: lossless file-backed K7/V5 rows when cold rows exceed `SQUEEZE_KV_SPILL_GPU_ROWS` (default 16384); async reader-thread prefetch default-on when spill engages (`SQUEEZE_KV_SPILL_PREFETCH=0` escapes); copy-stream H2D overlap and multi-reader parallelism remain measured follow-ups.
- Continuous batching: opt-in slot scheduler for chat (`SQUEEZE_BATCHING=1`); shared-GEMM seq-masked kernels remain follow-up.
