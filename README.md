# squeeze — from-scratch LLM inference for Acer A715-76G

> ## ⚠️ EXPERIMENTAL — MY LAPTOP ONLY
>
> **squeeze is my from-scratch, experimental inference engine, built
> exclusively for my own laptop.** It is **not** a general-purpose or
> portable engine, and I don't intend it for anyone else's hardware:
>
> - **My hardware (only target):** Acer A715-76G — Intel i5-12450H
>   (AVX2/FMA/AVX-VNNI, no AVX-512/AMX), NVIDIA RTX 2050 Laptop
>   (GA107, SM86, 4 GiB VRAM, 55 W), DDR4 (8 GiB single-channel at time of
>   writing; 16 GiB dual-channel after upgrade).
> - I tuned and measured every kernel, tile shape, thread count and memory
>   strategy **only** for this CPU/GPU. On your hardware it may be slower
>   than alternatives, or not work at all.
> - APIs, supported formats, model coverage and CLI behaviour may change
>   or break at any time without notice. No stability guarantees, no support
>   from me.
> - Use at your own risk. If you want a portable, production inference
>   engine, use [llama.cpp](https://github.com/ggml-org/llama.cpp) instead.
>
> What it is: my research engine for squeezing every bit out of this one laptop —
> CPU (AVX2/VNNI quantized kernels, phase-aware thread pools) and CUDA SM86
> (dp4a GEMV, BF16 tensor-core MMA prefill, fused bf16 activation staging,
> FlashAttention-style prefill, split-KV long-context decode, windowed
> low-bit KV (default-on), CUDA graphs),
> GGUF-first with a HuggingFace safetensors converter, multi-model OpenAI
> server. Supported today: Qwen2/Qwen3, Llama + SmolLM3 + Phi-4-mini (CPU
> for the latter two; CUDA llama rope caveat — see `STATUS.md`),
> Gemma2/Gemma3, Gemma4 (text + vision tower), Qwen3.5 hybrid GDN,
> Qwen3-MoE (CPU+CUDA); Gemma3-4B vision
> (CPU encode + CUDA embedding hook); Qwen3 embedding/reranker (CPU
> `/v1/embeddings` + `/v1/rerank`). See `STATUS.md` for the technique audit,
> measured numbers, and the debt ledger; `CODEMAP.md` for the architecture.

**Re-entry after compaction: read `CODEMAP.md` first** (file map, invariants,
gotcha ledger, exact commands), then `CONTINUATION.md`, `STATUS.md`, then this milestone log.

Target: i5-12450H (AVX2/FMA/AVX-VNNI, no AVX-512/AMX) + RTX 2050 Laptop
(GA107 SM86, 4 GiB, 55 W) + DDR4 (8 GiB single-channel now, 16 GiB dual-channel
after upgrade). Rust only, CUDA via cudarc (AOT cubin, NVRTC fallback). Research log and standing
constraints: `../REPORT.md` (speed + lowest memory everywhere; assume
knowledge stale — research before using any API/format/kernel).

## Status: milestone 1 — GGUF loader (verified 2026-12-24)

- Zero-copy GGUF v2/v3 parser over mmap (`src/gguf.rs`): header, typed
  metadata KV (strings/arrays as ranges into the mapping, decoded on demand),
  tensor directory with absolute offsets, per-type block-size table from
  ggml.h/ggml-common.h, bounds/alignment validation.
- `squeeze inspect <model.gguf>` prints arch/dims/tensor histogram/tokenizer.
  On Qwen2.5-0.5B-Instruct Q4_K_M (491,400,032 B, 291 tensors): parse ≈2 ms,
  RSS ≈10.7 MB (inspect touches only the ~6 MB header/meta pages).
- Only dependency: memmap2 0.9. Release profile: fat LTO, codegen-units=1,
  panic=abort, strip; `.cargo/config.toml` pins `target-cpu=native`.
- Tests: `cargo test` — synthetic GGUF builder (metadata, string-array
  tokenizer, f32 + q8_0 tensors, alignment) + truncation rejection.

## Milestone 2 — tokenizer + arch config (2026-12-24)

Modular layout (maintainability): `gguf.rs` loader · `tokenizer.rs` ·
`config.rs` · (next) `quant.rs` shared dequant kernels · `arch/<name>.rs`
per-arch forward. Quant kernels dispatch on ggml_type, arch modules on
`general.architecture` — ternary/BitNet/IQ quants slot into `quant.rs`
without touching arch code; qwen2/qwen3/llama share one dense forward
(config differs), hybrid GDN (qwen3.5/3.8), Gemma, and DeepSeek-MLA/MoE
get their own arch modules when their weights fit this hardware.

- Byte-level BPE from GGUF tokens/merges/token_type: hand-rolled GPT-2/Qwen2
  pre-tokeniser (single-digit numbers), special-token splitting, word cache.
  Real-file check: exact decode round-trip, encode ~3 µs (Qwen2.5-0.5B vocab).
  Known optimisation debt: tokenizer currently owns copies (~42 MB RSS);
  borrowed-slice vocab is a later squeeze task.
- `ArchConfig::from_model` extracts `{arch}.*` metadata (context, dims,
  heads, rope freq base, RMS eps, bias presence, sliding window, experts).
- NVIDIA unlock evaluation: `UNLOCKS-EVAL.md` (gpu-unlock-2050 port is real
  but prefill-only juice; nvdriver = VM-only experiment, hang risk).

## Milestone 3 — quant kernels, scalar (2026-12-24, researched from ggml-quants.c)

`src/quant.rs`: f16/bf16 conversion, dequant_row + allocation-free matvec
(caller-owned scratch) for f32/f16/bf16/q8_0/q4_0/q4_1/q5_0/q5_1/q4_K/q6_K.
Verified three ways: hand-built block unit tests, and exact value match
against gguf-py's independent dequantiser on real Qwen2.5-0.5B rows
(Q5_0/Q6_K/Q8_0). `squeeze dequant <file> <tensor> [row]` dumps rows for
parity debugging. AVX2 kernels replace bodies later, same signatures.

Audit finds applied en route (fresh research vs first draft): Qwen2
pre-tokeniser is not GPT-2's (prefix-char letters, punct+trailing CRLF,
spaces-to-last-newline; `clean_spaces=false`) — tokenizer now dispatches on
`tokenizer.ggml.pre` and matches HF `tokenizers` ids exactly on 8 test
strings incl. code/newlines/numbers. Tokenizer RSS (~42 MB owned copies)
is recorded optimisation debt: borrowed-slice vocab later.

## Milestone 4 — qwen2 CPU forward + parallel matvec (2026-12-24)

`src/arch/qwen2.rs`: token-by-token forward (embedding → 24 layers of
RMSNorm/QKV+bias/NeoX-RoPE/GQA-attention+KV/SwiGLU → final norm → lm_head),
all buffers preallocated, KV f32 sized to actual prompt+gen length.
`src/quant.rs` matvec fans large GEMVs over 4 threads (P-cores; E-cores add
little bandwidth) via scoped threads with stack scratch.
Real-file verification: greedy completion of "The capital of France is"
matches llama.cpp reference tokens ("Paris. It is the largest city in
Europe and the second largest in the world"). Speed today: **4.94 tok/s**
decode (scalar dequant, 4 threads) vs llama.cpp CPU 47.8 tok/s (6 threads,
AVX2 fused kernels) — the gap is the next milestone, not a mystery.
Bug caught by parity testing: matvec chunk byte-offset must scale by
256 elements/chunk (regression test `matvec_multichunk_offsets`).

## Debt ledger (explicit, none forgotten — each has a trigger milestone)

| Debt | Trigger / next milestone |
|---|---|
| AVX2/VNNI kernels for q6_k/q4_k | DONE (milestone 6): dequant-FMA AVX2 paths, verified vs scalar reference on patterned blocks; 23 tok/s decode |
| Tokenizer borrowed-slice vocab | DONE (milestone 5): RSS 42.3 MB → 23.5 MB; perfect-hash vocab is a future micro-squeeze |
| Scoped-thread spawns per matvec; persistent pool + P-core affinity (cpu0,2,4,6) | DONE (milestone 8): condvar pool, workers verified pinned to 0/2/4/6 live; decode 23→~40 tok/s. Default 4 workers beats 6/8/12 on this box (measured) |
| Prefill is token-by-token matvec; batched GEMM prefill | DONE (milestones 7+10): batched tiled GEMM prefill |
| KV cache f32; int8 KV (TurboQuant/q8_0 KV) | DONE: Q8_0 KV CPU (M13) + GPU (M20). TurboQuant KV remains (fork-only upstream) |
| Chat template (jinja subset), sampling (temp/top-p), streaming server | DONE (M11 + repeat penalty M21) |
| q5_K + IQ-family dequant (unsupported types error loudly) | PARTIAL: IQ4_NL/IQ4_XS (M13), Q5_K (M21), Q2_K/Q3_K (CPU+CUDA dequant cases, audit3-verified). Still missing IQ1/IQ2/IQ3 families |
| CUDA decode (cudarc, SM86 GEMV, CUDA graphs) | DONE decode+prefill+graphs+AOT cubin (M14–27, M36) |

## Milestone 5 — AVX2/AVX-VNNI integer-dot kernels (2026-12-24)

Researched via web: ggml x86-quants.c (sign-trick mul_sum_i8_pairs,
bytes_from_nibbles/bits incl. the ANDNOT signed-offset encoding), lxe
inference-optimization VNNI entry (runtime ISA dispatch pattern,
i7-12700K-class CPU data), Rust stdarch `_mm256_dpbusd_avx_epi32`.
Implementation (`src/quant.rs`): activations quantised to Q8_0 once per
matvec into a stack Workspace; q8_0/q5_0/q4_0 rows dotted with
maddubs (AVX2) or vpdpbusd (AVX-VNNI, runtime-detected, scalar fallback).
Verified: hand-built q5_0/q8_0 block tests + full-model greedy output
unchanged. Speed: **14.9 tok/s** decode (from 4.94 scalar-parallel);
llama.cpp CPU reference 47.8 tok/s (6 threads) — remaining gap is
q6_k/q4_k scalar paths, scoped-thread spawn overhead, and prefill batching.

## Milestone 6 — Q6_K/Q4_K AVX2 dequant-FMA kernels (2026-12-24)

Researched via web: ggml x86-quants.c q6_K/q4_K dots (Q8_K activations +
bsums correction there; we use f32 activations + dequant-FMA instead —
same unpack constructions, simpler contract, verified vs scalar).
Bug caught by patterned-block tests: 8-element chunk lane mapping
(groups 1/2 swapped). Thread scaling measured on this box (32 gen tokens):
1t 14.4, 2t 16.2, 4t 23.0, 6t 24.9, 8t 24.1 tok/s — saturation is a mix of
single-channel bandwidth, scoped-spawn overhead (169 matvecs/token), and
redundant per-thread activation quantisation.

## Milestone 7 — batched prefill GEMM, parallel (2026-12-24)

`quant::matmat` (token-major GEMM, weights dequantised/read once per row)
+ `Qwen2::forward_prompt` (layer-by-layer over all prompt tokens, causal
KV, logits only for the last token). Parallelised over rows with scoped
threads writing disjoint Y elements. Output continuation identical to
token-by-token prefill. Measured: 721-token prompt prefill 34.2 tok/s
(16.5 sequential-batched, ~15 token-by-token); 5-token prefill ~44 tok/s;
decode unchanged ~23–25 tok/s.

## Milestone 8 — persistent pool + affinity (2026-12-24)

`src/pool.rs`: condvar job queue + completion latch (std-only), workers
spawned once and pinned via sched_setaffinity to physical-core
representatives derived from sched_getaffinity mask + sysfs topology
(freq-sorted; verified live: workers on cpu 0/2/4/6, main unpinned).
Thread-local Workspace reused across jobs (deq/aq_all capacities retained).
Decode: **~34–40 tok/s** (4 workers; 6t 29.6, 8t 31.9, 12t 34.0 measured —
4 P-cores is the right default on this hybrid chip). Long prefill
unchanged at 34 tok/s/721 tokens.

## Milestone 9 — bench harness vs llama.cpp (2026-12-24)

`bench/bench.py <model.gguf> [threads]` — runs squeeze (short + ~540-token
prefill) and llama-bench (pp512/tg128) on the same GGUF/thread count.
`run` also reports peak RSS (VmHWM). Reference llama.cpp built persistently
at `../vendor-ref/llama.cpp/build/bin/` (CPU-only).
Measured (4 threads, Qwen2.5-0.5B Q4_K_M): squeeze prefill 31.7 tok/s,
decode 39.0 tok/s, peak RSS 400 MiB (541-token prefill, incl. mmap pages);
llama.cpp pp512 257.5, tg128 36.9 tok/s. **Decode parity achieved;
prefill gap (0.12x) is the next target** — needs tiled GEMM (dequantise a
weight tile once, reuse across token tile) instead of per-token unpack.

## Milestone 10 — tiled integer GEMM prefill (2026-12-24)

Profiled first (perf): matmat_inner 89% of prefill. Two tile paths now
(T≥8): i8-unpack tile + VNNI dot for q8_0/q5_0/q4_0, Q6_K i8 tile with
per-16 scales folded in; f32 dequant tile as generic fallback. Const-generic
specialisation removes per-block type branches. Measured: 721-token prefill
34.2 → **56.6 tok/s**; bench harness: prefill 69.9 tok/s (541 tok) =
0.27× llama.cpp pp512, decode 40.6 vs 45.9 tg128 (0.88×, run variance high).
Remaining prefill costs: main-thread attention/norm/silu (~18%),
Q4_K generic path, per-token activation quantisation redundancy per thread.

## Milestone 11 — server surface: sampling, chat template, OpenAI API (2026-12-24)

`src/sample.rs` (greedy/temp/top-k/top-p, deterministic xorshift RNG,
reused prob buffer), `src/json.rs` (minimal parser), `src/chat.rs`
(mini-Jinja subset renderer: if/for/set, loop vars, is-defined, tojson,
whitespace trim — string-aware tag lexer), `src/server.rs` (std TCP HTTP,
/health, /v1/models, /v1/completions, /v1/chat/completions, SSE streaming,
incremental UTF-8-safe token streaming).
**Prefix-KV reuse:** server retains last conversation token ids; each
request resumes from the longest common token prefix (verified live:
turn 2 reported cached_tokens=38/62 and answered correctly).
Verified end-to-end on Qwen2.5-0.5B: correct chat answers, streaming
chunks, rendered prompt ids byte-identical vs HF tokenizer+Jinja2.
Bug caught en route: tiled-GEMM per-block scales (multi-block regression
test added; real-model garbage output was the symptom).

## Milestone 12 — prompt-lookup speculation (2026-12-24)

`src/spec.rs` draft lookup (n=4/3/2 suffix match, max 8 tokens) +
JSON-span guard (drafting disabled inside tool-call/escaped-JSON text,
per deep-research correction) + batched verification via
`forward_prompt_all`. Greedy-only (temp=0), env `SQUEEZE_NO_SPEC=1`
disables, `SQUEEZE_DEBUG_SPEC=1` logs rounds. Server tracks KV-filled
length separately from logical history (prefix-reuse correctness after
rejected drafts). Verified: greedy output byte-identical spec-on vs
spec-off on repetitive prompts; debug log shows 5/6 rounds accepting
full 8/8 drafts (1.73 s vs 2.25 s wall in the comparison run).

## Milestone 13 — Q8_0 KV cache + IQ4 dequant (2026-12-24)

KV storage f32 → Q8_0 (i8 codes + per-32 f16 scales; ~7× smaller: 4096-ctx
server KV ≈14 MB vs ~100 MB f32). New round-to-nearest-even f32→f16
conversion (bug caught by round-trip tests: unbiased-exp-0 boundary).
IQ4_NL + IQ4_XS dequant added (formulas + NL codebook from ggml-quants.c/
ggml-common.h; gguf.rs block table corrected: iq4_xs is 136 B/256).
Verified: 37 unit tests + live server turns correct (cached_tokens reuse
still exact), decode ~42 tok/s unchanged.

## Milestone 14 — CUDA SM86 path v1 (2026-12-24)

`src/arch/cuda_qwen2.rs` + `cuda_kernels.cu` (NVRTC-compiled at startup,
sm_86; cudarc 0.19 pinned to cuda-13040 bindings — toolkit is 13.5):
weights uploaded once, activations/KV resident on GPU, scalar-dequant
GEMV + elementwise kernels, one dtoh sync/token. `SQUEEZE_CUDA=1 squeeze run`
selects it (token-by-token prefill for now). Verified: GPU≡CPU argmax on
identical token sequences (ignored GPU test), decode **57 tok/s** vs CPU
42 on Qwen2.5-0.5B. Bugs found en route: cudarc `CudaSlice::clone()` is a
deep copy (outputs were written to temporaries — all zero logits), and the
Q5_0 high-bit mapping (bit *i* → element *i*, per quantize/gguf-py; the
scalar dequantize j+12 form in ggml disagrees with its own quantize —
fixed in CPU scalar, tile unpack, and CUDA, full-row verified vs gguf-py).
AOT (nvcc build.rs) replaces NVRTC later; CUDA graphs + batched prefill next.

## Milestone 15 — dp4a int8 GEMV kernels (2026-12-24)

GPU activations quantised to Q8_0 once per matvec (warp-per-32 kernel);
warp-per-row `__dp4a` GEMV for q8_0/q5_0/q4_0 (on-the-fly unpack to packed
i8 regs) and Q6_K (per-16 scales via split dp4a halves). Scalar dequant
GEMV remains fallback for q4_K/f32/etc. Decode **57 → 110 tok/s**
(0.5B Q4_K_M), GPU logits now within 0.1 of CPU (both int8-act paths).
Biggest remaining CUDA items: batched prefill GEMM (llama.cpp pp512 is
4721 tok/s on the 1.7B at 98.9% roofline), CUDA graphs, FA2-style attn,
GPU int8 KV, AOT build replacing NVRTC.

## Milestone 16 — CUDA batched prefill GEMM (2026-12-24)

Tiled GEMM kernel (32 rows × 32 tokens per block, weight+activation tiles
staged in shared memory, weights dequantised once per tile) + batched
RMSNorm/RoPE/bias/KV-store/attention kernels. `forward_prompt_cuda` runs
the whole prompt layer-by-layer in those kernels (logits for last token).
Measured: 721-token prefill **277 tok/s** (CPU batched: 57; token-by-token
GPU: ~110). Bug caught by CPU-prompt-logits comparison: rope_batched
derived total pairs from gridDim.y (=1) instead of token count — only
token 0 was rotated. GPU vs CPU prompt argmax now identical.

## Milestone 17 — CUDA in the server (2026-12-24)

`Decoder` trait in server.rs: CPU Qwen2 and CUDA CudaQwen2 behind one
interface (prompt / prompt-all / token forwards returning owned logits).
`squeeze serve --cuda` (or SQUEEZE_CUDA=1) selects GPU; spec-verify uses
`forward_prompt_cuda_all` (batched lm_head over all verify rows).
Verified live: chat turns correct on CUDA incl. prefix-KV reuse
(cached_tokens=38 turn 2), speculative completions correct.

## Milestone 18 — CUDA Q4_K dp4a GEMV + word-trick unpack (2026-12-24)

Q4_K was the last scalar-dequant GEMV type (61% of 1.7B file bytes). New
`gemv_q4k_int8_kernel`; Q4_K/Q6_K unpack rewritten to register word tricks
((w>>4i)&0x0F0F0F0F + dp4a sum corrections — same constructions as
llama.cpp vecdot, independently derived from the layouts and verified by
parity). GPU decode: 0.5B 110→186 tok/s, 1.7B 15→81 tok/s.

## Milestone 19 — BF16 tensor-core prefill GEMM (2026-12-24)

Scalar tiled GEMM shared-tile bank conflicts fixed (stride 33, 2.3×), then
`gemm_mma_kernel`: block tile 64×128 (A/B-tested vs 64×64/128×64/128×128),
`mma.sync.aligned.m16n8k16` bf16 fragments loaded manually from shared
(mapping verified empirically vs CPU matmul), packed-word dequant staging
for Q4_K/Q6_K. Prefill: 0.5B 287→2218 tok/s, 1.7B 71→749 tok/s (541 tok).
Measured peaks on this GPU: FMA 6.13, MMA fp16=bf16 12.86 TFLOPS.

## Milestone 20 — GPU Q8_0 KV + online-softmax attention (2026-12-24)

CUDA KV f32 → Q8_0 (i8 codes + f32 scales, mirroring CPU). Attention
rewritten single-pass online-softmax (128-pos tiles; removes the old
shared-memory length ceiling), plus a shared-staged variant for decode
(coalesced KV tile loads; decode @2161-token ctx 27.7→35.7 tok/s on 1.7B;
staged batched measured slower at large T, direct kernel kept for prefill).
Old f32-KV kernels deleted. Prefill 565→749 tok/s (1.7B, 541 tok).

## Milestone 21 — Q5_K dequant + repeat penalty (2026-12-24)

`dequant_q5_k` (CPU) + CUDA `dequant_elem` case 13; exact vs gguf-py on a
synthetic block (0/256 mismatches; caught the qh bit-plane layout — 32 B
total, masks rotate per chunk). Sampler gains llama-style repeat penalty
(epoch-mark O(n)); server reads `repeat_penalty`, disables speculation
when ≠1.0.

## Milestone 22 — sliding-window attention (2026-12-24)

Researched across HF (Qwen2/Qwen3Config `layer_types` defaults +
masking_utils `kv > q−window`), llama.cpp GGUF conversion keys, vLLM
#39514 / SGLang #22528 lag. Implemented: window by GGUF key presence,
pattern = GGUF array > HF default (layers ≥28 for qwen2/qwen3),
`{arch}.rope.freq_base_swa` per-layer RoPE, attention start clamp in
CPU+CUDA token+batched paths (full KV retained). Verified on synthetic
tiny GGUFs (SWA vs full twin diverge past window). 41 tests green.

## Milestone 23 — SPM tokenizer + Llama3 pre-type + hd<32 KV fix (2026-12-24)

SentencePiece BPE for `tokenizer.ggml.model == "llama"`: score-priority
heap merges over UTF-8 chars, space->U+2581 escape, add_space_prefix +
metaspace prepend schemes (never/first/always), `<0xXX>` byte fallback,
`decode_seq` whole-sequence semantics. Cross-validated EXACT vs the real
sentencepiece library (13/13 strings incl. emoji byte-fallback, unicode,
whitespace edges). Llama3 pre-tokenizer = qwen2 pattern with digit
groups {1,3} + whole-word shortcut. Tiny-llama GGUF forward matches an
independent NumPy reference — which exposed and fixed a head_dim<32
Q8-KV scale-indexing bug (real hd=64/128 unaffected). Audit-2
(`../audit2-research/REPORT.md`) ranked next levers: FA2 query-blocked
prefill attention > CUDA graphs (+3-8%) > ldmatrix MMA staging > MTP
speculation; extensibility refactors R1-R4 before the next arch module.

## Milestone 24 — threaded server + disconnect cancellation (2026-12-24)

User requirement U2 phase 1 (lift "one user at a time"): thread per
connection, generation state behind one mutex (compute still serialises
on the single GPU/KV), `/health` + `/v1/models` answered lock-free from
`ServerInfo`. Verified live: health 0.3 ms *during* a 512-token
generation (was 12.6 s queued), models instant, and killing a streaming
client aborts its generation (next chat answered in 0.36 s). Sink now
returns `bool`; `GenOut.aborted` propagates; model file leaked for
process lifetime so connection threads can borrow it (`'static`).

## Milestone 26 — multi-model server (U1) + Qwen3-grade chat renderer (2026-12-25)

Server now serves several models in one process: `serve <path> [<path>...]`,
routed by the OpenAI `model` field (canonical `general.name` + filename
aliases; absent = first model; unknown = 404), lazy load-on-first-use,
LRU eviction via `SQUEEZE_MAX_MODELS`, per-model history/KV-cap clamping.
Mini-Jinja gained conditional expressions, `is none/string/number/false/true`
tests, `in` operator, string slicing, split/lstrip/rstrip/strip/join
methods, first/last filters, namespace() + set-attr — Qwen3 chat templates
now render HF-identical token ids (verified vs jinja2+tokenizers, 18/18).
Also merged: safetensors/SPM converter lanes + AOT cubin build (separate
commits). Full limitation list: STATUS.md "Debt ledger" (consolidated).

## Milestone 27 — FA2 prefill attention + CUDA graphs (2026-12-25)

FA2-style query-blocked prefill attention (16 queries/block, KV tiles
staged once, online softmax): prefill 749→1058 tok/s @541 tok and
307→630 @2161 tok on Qwen3-1.7B. Decode-step CUDA graphs (device
token/pos buffers, capture on token 2, replay from token 3,
SQUEEZE_NO_GRAPHS=1 escape): +3.9% (1.7B) / +5.8% (0.5B) decode,
byte-identical greedy output. Real Gemma-3-1B file verified CPU≡GPU.
Project charter now pinned at top of CODEMAP.md (most-optimised-for-
this-box, research-first, test matrix, no untracked debt).

## Milestones 28-30 — rope scaling, GDN hybrid (CPU+CUDA), scan2 (2026-12-25)

RoPE linear/YaRN/Llama3 formulas (CPU+CUDA inv_freqs buffers, oracle-tested).
Qwen3.5 hybrid GDN module CPU+CUDA: real 0.8B file CPU≡CUDA byte-identical;
warp-sharded scan default-on (prefill 469→1700 tok/s on the real file).
GPU decode ~113-141 tok/s on the 0.8B.

## Milestone 31 — split-KV decode attention (2026-12-25)

At ≥4096 positions, decode attention splits the KV range across blocks
(partials + combine): Qwen3-1.7B @8641 tokens decode 27.4 vs 9.8 tok/s
(2.8×); neutral at 2161 (weights dominate).
`SQUEEZE_NO_SPLITKV=1` escape; graphs bypassed past the threshold.
(Correction 2026-12-27: the original combine kernel double-counted the
per-slice softmax denominator in the numerator — outputs at ≥4096 ctx were
distorted despite the "text-identical" claim above, which was only ever
checked on highly repetitive prompts. Fixed and re-verified; see CODEMAP
gotcha 15. Split-KV later ported to Qwen3.5 and MoE GPU modules too.)

## Milestone 32 — U4 partial offload v1 (2026-12-25)

Layer-split CPU/GPU hybrid for qwen-family: `SQUEEZE_GPU_LAYERS=k` runs
the first k layers on CPU, the rest (eager) on GPU with one hidden-state
handoff per token/prompt. Server + CLI. Verified byte-identical to
full-GPU at split 12/24 on Qwen2.5-0.5B.

## Milestone 33 — converter Gemma support + GDN CUDA graphs (2026-12-25)

`squeeze convert` now handles gemma2/gemma3 text-only (sandwich-norm
mapping, +1 norm fold, explicit head_dim, softcaps, nested text_config,
language_model stripping, gemma3_text alias, SPM-derived byte_fallback
tokenizer.json) — tensor-exact on synthetic fixtures and on the real
hf-tiny-v2 Gemma3 dir (29/29), llama.cpp loads the output. CudaQwen35
decode CUDA graphs: +4.7%, byte-identical.

## Milestone 34 — CPU MoE module (qwen3moe v1) (2026-12-26)

Qwen3-MoE-class arch on CPU: router (softmax/sigmoid/sqrt-softplus +
renorm), mmap-resident stacked experts dispatched per token, optional
shared expert and dense-only layers. NumPy-oracle exact on tiny fixture;
real community Franken-MoE (4×0.6B Q4_K_M) generates coherently at
~28 tok/s CPU. CUDA MoE in flight. Real Gemma-2-2B GGUF verified
CPU≡CUDA with active logit softcapping (50/30).

## Milestone 35 — bf16act transfers + grouped MoE prefill (2026-12-26/27)

bf16-activation producer fusion transferred to CudaGemma (+24% prefill
@541) and CudaQwen35 (+20%); grouped-by-expert MoE prefill landed
(CPU+CUDA: 2.13× @541 / 1.63× @2161 on Franken, bitwise vs per-token).

## Milestone 36 — cubin compression, startup + thread measured nulls (2026-12-27)

Embedded cubin fatbin `--compress-mode=size`: device code −66%, binary
4.03 MB → 2.94 MB, zero behavior change. Startup-profile sweep (every
knob vs guards): current opt3/fat-LTO/cgu1/abort/strip/native already
optimal; cubin llvm-strip breaks module load. Thread-defaults sweep
(0.5B/1.7B/2B × t4–16): flat 12/12 stands (0.5B penalty did not
reproduce; RAPL check confirms t12 also wins J/token).

## Milestone 37 — GDN scan bit-exact vectorization (2026-12-26)

AVX2 mode-3 (per-element ops vectorized, dots sequential) default:
+5.5% prefill on 0.8B, bit-identical output. Fast FMA-dot/poly-exp
variants measured +39–45% prefill but flip greedy tokens — env-only.

## Milestone 38 — MoE device router + graphs, expf port, default-on (2026-12-27)

Device-side gating/renorm/top-k (`moe_router_kernel`) + graph-capturable
expert GEMVs removed the per-layer host sync (llama.cpp #12859 pattern).
First landed opt-in (+9.1% decode; weights 3071/3072 bitwise — CR-exp
last-ulp diff). Then a faithful port of glibc 2.44 `expf` (double
exp2f core, constants from libm .rodata, `__fmul_rn` double trap
documented) verified bit-exact over 21.5M inputs → router parity
9216/9216 clean → graphs DEFAULT ON (Softmax/Sigmoid; SqrtSoftplus
opt-in, logf unported). Decode 119.4 vs 109.1 tok/s host-eager.

## Milestone 39 — split-KV ports + combine-kernel bug fix (2026-12-27)

Split-KV decode attention ported to CudaQwen35 and CudaQwen3Moe.
Porting exposed a latent bug since M31: `attn_split_combine_kernel`
folded `l_s` into numerator weights (split outputs wrong on both
archs; M31's text-identical check used robust prompts). Fixed;
Franken-MoE @8701 decode 9.7 → 29.4 tok/s (3.0×), byte-identical incl.
the pos=4096 graph→eager crossing; CudaQwen2 repaired in passing.

## Milestone 40 — measured nulls + refactors (2026-12-27)

MTP graph-captured drafts +0.1% (DRAM-bound; MTP stays off); Q4_K
expanded-byte weight repack 0.968× (env-only); persistent-tile
scheduler negative; BN256 tiles below bar (env-only). Refactors:
CudaCommon adopted by cuda_qwen3moe, `try_capture_graph` deduped into
cuda_common, inspect gained a tensor-type support column.

## Milestone 41 — base polish sweep (2026-12-27)

Full verification over all 7 on-disk GGUFs (CPU≡CUDA greedy32 identical
on 1.7B/gemma-2/qwen35-0.8b/MoE; coherent mid-generation divergences on
0.5B/gemma-3/2B-MTP — numerics class, documented), server smokes ×4
families, cold-cache TTFT measured (0.80 s cold vs 0.33–0.44 s warm),
E-core/RAPL micro-prototypes, env-knob inventory (all keep-with-reason,
zero removals), docs factual refresh. Evidence:
`../test-fixtures/polish-sweep/`. Base checklist since closed (user-side
suspend/resume item moot since the 2026-12-29 unlock-off verdict; see
STATUS.md).

## Milestones 42-44 — windowed-KV default-on, Gemma4 vision, cheap families (2026-12-28→30)

Windowed low-bit KV (K7 cold + 2048 Q8 ring) flipped DEFAULT ON for qwen2
CUDA (decode 1.05×, prefill 0.89× @8701 unlocked, VRAM −26.1% @32K;
`SQUEEZE_KV_WINDOW=0` escapes; graphs cover the pre-window segment).
Gemma4 vision tower landed (dyn-res bicubic, ClippableLinear projector,
CPU encode + CUDA embd hook; audio tower deferred). Cheap families:
llama CPU interleaved-rope fix (real Llama-3.2-1B exact 64/64 vs
llama.cpp), SmolLM3 CPU (qwen2 fork + NoPE), Phi-4-mini CPU+CUDA (new
phi3 modules, longrope; exact at both factor sets; CUDA arms for
llama/smollm3 landed with interleaved rope, Phi-3 CUDA followed). Final-pass server
(stop sequences, presence/frequency penalties, loud-400 validation) and
audit3 fix waves F1/F2/F3 also landed in this window.

## Next milestones (audit2 sequencing + user requirements U1-U4)

1. DeepSeek MLA post-16 GiB (first candidate family once base is signed off).
2. MTP stays default-off (DRAM-bound on both backends; revisit only on
   a falling bytes/token floor).
3. GPU-unlock: LEFT OFF permanently (2026-12-29 ceiling A/B verdict);
   suspend/resume re-unlock test moot unless re-enabled.
4. Multimodal after Decoder v2; q4_0 KV flag ≥32K contexts;
   U4 experts-in-RAM after the 16 GiB dual-channel upgrade.
