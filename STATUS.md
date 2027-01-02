# squeeze — status & optimisation audit (2026-12-24)

> **CURRENT STATE SNAPSHOT (2026-12-28, updated 2027-01-02; read CONTINUATION.md after CODEMAP.md for the current built/opt-in/unbuilt/blocked/impossible ledger):**
> Base engine functionally complete per the Base Completion Checklist below
> (only user-side items + trigger-deferred items remain open). HEAD speeds:
> 1.7B CUDA prefill ~1450 tok/s @541 (bf16act), decode ~81 short-ctx;
> split-KV at long ctx on qwen2/qwen35/moe; MoE grouped prefill 405 tok/s;
> Gemma4-E2B (text+vision) + Gemma3-4B-vision (CPU encode; CUDA embd hook landed), SmolLM3 + Phi-4-mini
> (CPU) supported. KV-window MERGED 2026-12-28, flipped DEFAULT ON 2026-12-30 (2048/K7,
> `SQUEEZE_KV_WINDOW=0` escapes; graphs cover the pre-window segment); unpack lane MERGED (speed bar met: beats
> Q8-split); ring-VRAM lane MERGED (realized −26.1% @32K); embeddings+
> reranker LANDED 2026-12-28, hardened 2026-12-29 (batched f32-KV default). Audit3 + fix waves F1/F2/F3 + final-pass
> lanes (perf/quality/server/maintainability) merged. Public repo = full history
> (2026-12-30 decision; procedure in CODEMAP). GPU unlock LEFT OFF permanently (2026-12-29
> ceiling A/B verdict — see Hardware-gated; suspend/resume test moot
> unless re-enabled).

Answer to "is a custom engine just supporting many architectures, and have
we built every optimisation?" **No on both.** Architecture support is one
axis; performance comes from ~12 independent technique layers. This file
maps each layer to our status. Sources: measured on this box (i5-12450H +
RTX 2050 4 GiB) unless noted; technique landscape from `../REPORT.md` +
lxe/inference-optimization corpus + ggml/HF primary sources.

## Where we are, in one paragraph

Single-user engine for this laptop: qwen2/qwen3-dense arch module (CPU +
CUDA SM86), GGUF BPE tokenizer, AVX2/AVX-VNNI CPU kernels + persistent
P-core pool, dp4a GPU decode GEMV (word-trick unpack), BF16 tensor-core
(MMA) GPU prefill, Q8_0 KV on both backends, OpenAI-compatible server
(sampling incl. repeat penalty, chat template, SSE, prefix-KV reuse,
prompt-lookup speculation), sliding-window attention (GGUF pattern +
HF-default resolution, CPU+CUDA). Arch support today: qwen2/qwen3/llama
dense (+SmolLM3 fork of the qwen2 trunk), Gemma2/Gemma3/Gemma4 (text;
Gemma3-4B + Gemma4 vision towers), Qwen3.5 GDN hybrid, Qwen3-MoE, Phi-4-mini
(phi3 module, CPU) — SPM tokenizer ships (row 2); DeepSeek-family modules
remain ⬜. HEAD speeds: snapshot above; dated 2026-12-24 build history in
the session-2 addendum at the end of this file.

## Technique audit

Legend: ✅ built+verified · 🟡 partial · ⬜ not built · 🚫 n/a this hardware

| # | Layer | Status | Notes / evidence |
|---|---|---|---|
| 1 | GGUF loader (mmap, zero-copy) | ✅ | v2/v3, 2 ms parse, all tensor types sized |
| 2 | Tokenizer BPE+SPM+UGM | 🟡 | BPE gpt2/qwen2/llama3/gpt4o pre-types exact vs HF; SPM (llama GGUF) implemented + cross-validated EXACT vs python-sentencepiece 0.2.3 (13/13 incl. byte-fallback/unicode/whitespace); UGM Viterbi implemented 2026-12-31 (persisted oracle fixture 15/15 + real flan-t5-small 5/5 vs llama.cpp; XCDA charsmap still approximated by NFKC). qwen35 aliased to qwen2 pattern (known \p{M} approximation, audit2 §2.1) |
| 3 | CPU quant kernels | 🟡 | above + IQ4_NL/IQ4_XS + Q5_K dequant (CPU scalar + CUDA dequant_elem; Q5_K verified exact vs gguf-py). Q2_K/Q3_K dequant existed (row was stale) — verified full-block vs gguf-py 2026-12-29 (final-ready); TQ2_0 + Q8_1 added CPU+CUDA (oracle-verified). AVX2/VNNI fast paths LANDED 2026-12-31 for IQ4_NL/IQ4_XS/Q5_K dequant + matvec/matmat (bitwise vs scalar dequant; Q5_K real-file greedy unchanged; synthetic matvec ratios 9–39x vs scalar-ref under load). Remaining quant gaps (all loud-reject, never silent): grid-ternary IQ1_S (ty19), IQ2_XXS (ty16), IQ2_XS (ty17), IQ3_XXS (ty18), IQ3_S (ty21), IQ2_S (ty22), IQ1_M (ty29); TQ1_0 (ty34; scalar TQ2_0 exists, no fast path); MXFP4 (ty39) and NVFP4 (ty40) (separate kernel lane; CPU scalar absent too); Q8_K (ty15), Q1_0 (ty41), Q2_0 (ty42), F8_E4M3 (ty43) (no exercised file on disk). Each reopens only with a fitting checkpoint or concrete workload + full-block oracle tests |
| 4 | SIMD dispatch | ✅ | runtime AVX-VNNI→AVX2→scalar (OnceLock); target-cpu=native |
| 5 | CPU GEMV decode | ✅ | VNNI int-dot (q8/q5/q4) + AVX2 dequant-FMA (q6/q4_K); 39 tok/s ≈ llama.cpp |
| 6 | CPU GEMM prefill | 🟡 | tiled integer GEMM exists incl. Q4_K i8-tile path (quant.rs dot_tile_q4k AVX2/VNNI — audit2 #5 landed; row corrected 2026-12-29 final-perf): CPU prefill ~30 tok/s @541 measured final-perf; remaining gap vs llama pp512 needs a perf split before any >5%-bar proposal |
| 7 | Attention CPU | ✅ | parallel-heads pool job (default-on ≥512 pos; `SQUEEZE_CPU_ATTN_PAR=0` escapes): attention was 69-81% of CPU time — solo-verified prefill 2.4× / decode 1.8× @2.3K ctx, bitwise-identical outputs; qwen2/gemma2/3/gemma4/qwen35-attention ported, qwen3moe/phi3/vision loops recorded follow-ups |
| 8 | KV cache | 🟡 | Q8_0 KV on CPU (f16 scales) AND GPU (f32 scales, session 2); prefix reuse across server turns ✅. Windowed low-bit KV DEFAULT ON 2026-12-30 (qwen2 CUDA hd128/64, 2048/K7; `SQUEEZE_KV_WINDOW=0` escapes; position rewind under ring KV errors loudly — see debt bullet below). TurboQuant KV ⬜ (fork-only upstream), paged KV ⬜, SSD tier ⬜ |
| 9 | Threading | ✅ | persistent pool, P-first pinning from affinity+sysfs; phase-aware limits (defaults 12 decode / 12 prefill, measured 2026-12-24 on 1.7B; size-adaptive defaults measured NULL 2026-12-27 — flat 12/12 stands; RAPL polish check: t12 also wins J/token 2.96 vs 3.18-3.44) |
| 10 | Speculation | 🟡 | prompt-lookup built (greedy-only, JSON-span guarded, exact-output verified, drafts accept 8/8 on repetitive text). **MTP CPU+CUDA slices done, both default-off**: acceptance 0.66–0.70 healthy + CUDA parity clean, but slower (CPU 0.62–0.66×, CUDA 0.51–0.54× — verify is inherent weight-streaming + replay, allocations disproven as cause). Greedy-identical on tested prompts; occasional near-tie flips vs nospec possible (batched-verify vs token-decode numerics — inherent to speculative verify, prompt-dependent). EAGLE/DFlash ⬜ |
| 11 | Sampling | ✅ | greedy/temp/top-k/top-p/repeat-penalty + presence/frequency penalties (OpenAI fields, generated-only; deterministic RNG; epoch-mark O(n)) |
| 12 | Chat template | 🟡 | mini-Jinja subset widened 2026-12-29 (final-pass S): macros (+defaults/kwargs/recursion guard), comments, block-set, tuple-unpack loops, loop.revindex/length/prev/next, filter args (default/map/dictsort/items/upper...), list literals, slice steps, `~`, range(), raise_exception, dict.get, startswith/endswith, `not in`, adjacent-string concat, Jinja-exact tojson, tool-arg objects. 6/6 byte-identical renders vs jinja2 (gemma4-E2B + qwen3.5 × plain/tools/tool-history). Remaining: macro caller/includes — loud errors |
| 13 | Server | 🟡 | OpenAI-compat HTTP, SSE streaming, prefix-KV reuse; thread-per-connection + lock-free /health+/v1/models + disconnect cancellation (M24); **multi-model serving (U1 done)**: `model`-field routing (canonical name + stem/filename aliases), lazy load, LRU eviction via SQUEEZE_MAX_MODELS, per-model history/KV. Generations serialise on one mutex by default; continuous batching is implemented as an env-gated slot scheduler (chat only, `SQUEEZE_BATCHING=1`; `SQUEEZE_NO_BATCHING=1` escapes), with true token-level shared GEMM still a kernel follow-up. Intake hardened (audit3 F1, 2026-12-29): 64 MiB body cap→413, header caps→431, 30 s read timeout, 64-conn semaphore→503, JSON depth cap 128, checked GGUF size math — adversarial inputs error loudly, never abort. Final-pass S (2026-12-29): `stop` sequences honored, presence/frequency penalties implemented, temperature/top_p validated, logprobs+n≠1 loud-400 (never silent), stream usage chunk, base64 embeddings, OpenAI-shaped errors throughout. ASR endpoint LANDED 2026-12-31: POST /v1/audio/transcriptions (bounded multipart, json/text/verbose_json) over Whisper CPU seq2seq; CUDA backend added same day (token-identical, loud CPU fallback in CLI) |
| 14 | CUDA GPU path | 🟡 | decode dp4a GEMV incl. Q4_K (word-trick unpack) 186/81 tok/s + CUDA graphs (+3.9% 1.7B / +5.8% 0.5B decode, measured); BF16 MMA prefill + **FA2 query-blocked attention** 2218/1058 tok/s (541 tok), 630 tok/s @2161; GPU Q8_0 KV + online/staged attn; AOT cubin (SQUEEZE_NVRTC=1 fallback). Split-KV decode attention done (≥4096 pos: partials+combine, 27.4 vs 9.8 tok/s @8641 tok = 2.8× speed real, but outputs were WRONG until the 2026-12-27 combine-numerator fix — see gotcha 15; SQUEEZE_NO_SPLITKV escape; graphs bypassed above threshold). Split-KV also ported to CudaQwen35 (31.9 vs 19.3 @8629) and CudaQwen3Moe (29.4 vs 9.7 @8701, 3.04×); CudaGemma split-KV measured 52.9 vs 33.0 tok/s @5587 (1.60×, byte-identical — final-ready), and measured in CudaGemma4 hd512 (row 17). (ldmatrix A-loads integrated — neutral measured; double-buffering measured WORSE (occupancy), reverted; B-operand ldmatrix.trans address modes failed empirical tests, manual B loads kept) |
| 15 | GPU unlock juice | 🟡 trial DONE, unlock OFF permanently | gpu-unlock trial done 2026-12-26 (user present): unlock verified LIVE on GA107 0x25ad (bench-tensor BF16 12.9→25.8 TFLOPS); squeeze prefill +1-2% only (staging-bound), decode ≈0; runtime toggle built+embedded. **Verdict 2026-12-29: unlock left OFF permanently** (ceiling A/B — aggravates EC power clamp; see Hardware-gated); suspend/resume re-unlock test moot unless re-enabled. Full record: debt ledger "Hardware-gated" + ../unlock-prep/REPORT.md. nvdriver = VM-only, not planned |
| 16 | MoE / tiering | 🟡 | **U4 partial offload v1 done**: layer-split CPU/GPU hybrid for qwen-family (SQUEEZE_GPU_LAYERS=k, eager, verified ≡GPU at split 12/24). **MoE CPU+CUDA done** (qwen3moe: router softmax/sigmoid/sqrt-softplus+renorm host-side shared `moe_route`, on-demand experts via byte-slice GEMV views, shared-expert + dense-layer fallbacks; tiny oracle-exact + CPU≡CUDA byte-identical; Franken-MoE CUDA 119-123 tok/s vs CPU 28, coherent both, ONE late greedy flip (token ~21) = numeric divergence class, not byte-identical on real file). VRAM-fit loud error at load (no partial upload). Experts-in-RAM GPU streaming ⬜ after 16 GiB upgrade |
| 17 | Arch modules | 🟡 | qwen2 dense ✅; qwen3-dense ✅ verified on Qwen3-1.7B (QK-norm; SWA pattern+clamp+swa-rope ✅); llama arch ✅ via SPM tokenizer (validated vs sentencepiece lib; tiny-llama forward vs NumPy reference); gemma2/gemma3 ✅ CPU+CUDA (synthetic NumPy oracle + GPU parity; real Gemma-3-1B and Gemma-2-2B files verified CPU≡CUDA, softcaps active on gemma2); Qwen3.5 hybrid GDN ✅ CPU+CUDA (real 0.8B byte-identical, scan2 + graphs); qwen3moe ✅ CPU+CUDA (oracle-exact tiny; CUDA grouped prefill + device router/graphs default-on + split-KV decode); **gemma4 ✅ CPU+CUDA (text + vision)** (E2B real file: 48/48 greedy vs llama-server, shared-KV −57% KV, per-layer-type hd 256/512 via generic attn variants, PLE, softcap30; hd512 follow-ups LANDED 2026-12-29: CPU batched prefill (bitwise-identical to token-loop, maxdiff 0.0), split-512 decode + FA2-512 prefill built (decode @8192 18.9 vs 7.6, prefill 336 vs 168 tok/s), graphs +1.5% / bf16act +16% measured default, E4B CPU-verified config-driven (12/12 tokens vs llama.cpp prompt 1, vision untested — no E4B mmproj on disk); Gemma4 VISION LANDED 2026-12-30 (src/arch/gemma4vision.rs: dyn-res bicubic 70–280 tokens, ClippableLinear projector, CPU+CUDA embd hooks, encode 2.6s vs Gemma3 42s; parity final-rows cos 0.9988 vs mtmd NOFA = inherent accumulation class); audio tower not implemented (design: streaming-conformer lane, deferred)). **cheap families LANDED 2026-12-30**: llama CPU interleaved-rope fix (real Llama-3.2-1B exact 64/64 vs llama.cpp; config `rope_interleaved`), SmolLM3 CPU (qwen2 trunk fork + NoPE skip), Phi-4-mini CPU+CUDA (new `phi3.rs` + `cuda_phi3.rs`; longrope short/long factors; exact 64/64 CPU vs llama.cpp and token-identical CUDA-vs-CPU at caps 4096+8192, maintainer-verified) — llama/SmolLM3 CUDA landed earlier; Phi-3 CUDA bf16act DEFAULT-ON (2027-01-02): bitwise-identical vs classic MMA path (logit maxdiff 0.0, greedy sequences equal at ctx4096/8192), +8.3% prefill interleaved medians; `SQUEEZE_PHI3_BF16ACT=0` escapes. Report: ../phi3bf16-lane/REPORT.md. DeepSeek MLA+MoE ⬜, RWKV/Mamba ⬜, Dory looped — research only |
| 18 | Agent memory layer | 🚫 DROPPED 2026-12-30 (decision) | MemKernel-style retrieval-in-front-of-server was considered and explicitly dropped: squeeze is an inference engine, not a harness; retrieval is lossy-by-design (can silently drop relevant context). Embeddings+reranker remain as pure inference endpoints. Revisit only on explicit request |
| 19 | SSD KV tier | 🟡 | Windowed-KV cold tier can spill lossless packed rows to per-instance files (`SQUEEZE_KV_SPILL_GPU_ROWS`, default engage >16384 cold rows; 16GiB/disk guards). Forced-spill output is byte-identical; async reader-thread prefetch is default-on when spill engages (`SQUEEZE_KV_SPILL_PREFETCH=0` escapes) and measured 1.5x warm / 7.2x cold-round decode at 0.5B@16K, +16% at loaded 1.7B@32K. It remains an OOM-avoidance path; copy-stream H2D overlap and multi-reader parallelism are measured follow-ups. |
| 20 | Weight repacking | ⬜ | llama.cpp-style interleaved repack at load for GEMM; subsumed by tiled GEMM (#6) decision |

## Priority order for THIS hardware (single-user, 4 GiB, future 16 GiB)

1. **CUDA path** (#14) — biggest lever: model quality ceiling rises from
   0.5–3B CPU to 3–8B GPU at similar tok/s; prefill via HMMA makes the
   CPU tiled-GEMM gap (#6) mostly moot (CPU prefill stays as fallback).
   gpu-unlock trial slots in here, measured against BF16 prefill.
2. **Server surface** (#11–13 + prefix KV reuse from #8) — agent/coding
   use resends whole histories every turn; prefix reuse + prompt-lookup
   speculation (#10) are the largest *experienced-latency* wins after raw speed.
3. **Quant breadth** (#3/#8) — IQ4/tERNARY dequant dispatch (cheap, smaller
   files fit 4 GiB) + int8 KV (longer contexts in same RAM).
4. **Arch breadth in fit order** (#17): verify qwen3-dense (+sliding
   window), Gemma-small, Qwen3-MoE-A3B experts-in-RAM (#16), GDN hybrid.
5. **Exotic/later**: SSD KV tier (#19), agent-memory layer (#18),
   CPU tiled GEMM (#6) if CPU-only mode matters after CUDA.

## model-lab archive merge (2026-12-24, from ../model-lab-digest.md)

Measured on this same laptop via llama.cpp (archive `docs/RESULTS.md` R13/R17,
`research/ENGINES-2026-12-09.md` §6 — same hardware, not squeeze numbers):

- **CUDA decode roofline target:** Qwen3-1.7B Q4_K_M all-GPU 88.63 tok/s =
  98.9% of bandwidth roofline; FlashAttention +30.4% prefill / +4.1% decode;
  Q8_0 weights −36.6% decode vs Q4_K_M (byte movement, not quality).
  Implication: CUDA decode wins come from fewer bytes/token, not flags.
- **Thread asymmetry:** CPU decode peaks at 4 threads, prefill at 12 —
  our pool is fixed at 4 for both; a larger prefill pool is a cheap future squeeze.
- **Hybrid KV geometry:** Qwen3.5-class = 6 full-attention of 24 layers,
  12,288 B/token f16 (6,144 q8_0); prefill collapses with depth
  (pp512 7,252→1,551 @128K) — KV read traffic, not weights, is the
  long-context prefill wall. int8 KV + hybrid arch is the fit path for 256K in 4 GiB.
- **Speculation ranking for this box** (MODEL-SWEEP §5): draft/MTP #1,
  IQ quants #2, KV quant #3 (128K), n-gram lookup #4. Named unverified
  candidates to test first: AngelSlim Qwen3-1.7B EAGLE3 draft,
  Gemma4-E2B + 157 MB assistant draft (fits 4 GiB).
- **Server traps:** Qwen3.5 chat template has no `{% generation %}` tag;
  thinking-mode models need `enable_thinking=false` or output burns in
  reasoning; raw-completion echo must be guarded in server tests.
  Batching: `-np 4` was the latency sweet spot (+44% msg/s 1→8 slots).
- **Build-flag trap verified for squeeze:** check ISA in the binary, not
  config — `objdump` confirms vpdpbusd + vfmadd present in our release.
- Archive's "gpu-unlock unsupported 25ad" predates the Nixon-H port our
  prep lane verified on the same PCI ID — prep lane (primary repo) wins;
  still trial-only, nothing installed.

## Deep-research merge (2026-12-24, from ../deep-opt-research/REPORT.md)

Blank-slate discovery + primary-source drills (655-line report). Corrections
to rows above, verified by maintainer spot-reads:

- **TurboQuant:** upstream llama.cpp PR closed unmerged — living path is the
  TheTom fork (KV turbo2–6 + TQ weight types). Row 8 sequencing (q8_0 KV
  first, Turbo later) stands.
- **Prompt-lookup trap:** n-gram acceptance collapses inside JSON-escaped
  tool calls (79%→10.9% measured) — server speculation must be span-aware.
  Drafter acceptance also decays with distance from draft context.
- **ZINC lesson (CUDA design rule):** per-op syncs collapse GPU clocks
  (525 MHz median sync-bound vs 2520 sustained) — single async stream,
  one sync/token, CUDA graphs from day 1 of the CUDA path.
- **Hugepages measured elsewhere:** THP madvise +2.4–2.6% decode, TTFT flat.
- **Leaf CPU prefill recipe** (concrete kernel shape for row 6): LUT-free
  unpack, reduce-once, 4×64 blocking; its negative results included.
- **New named techniques:** RidgeFill (lossy long-prompt fill, gate it),
  SR-HPM (CPU-verified speculation for oversized models), Reflex cold-start
  rules, KV surgery, SparseEngine eviction catalogue, mbolt expert
  co-activation repack, SJ-KVaRN, XOR-Trellis, CAT-Q ternary.
- **Sequencing update:** server surface + prefix reuse + prompt-lookup
  BEFORE CUDA (makes later gains measurable in experienced latency);
  CUDA prefill → gpu-unlock trial → hybrid arch → MoE (post-16 GiB) →
  PGO/BOLT last. Full ranking in the report §1/§5.

## Blank-slate sweep additions (2026-12-24, second pass — not anchored on user links)

| # | Technique | Status | Relevance here |
|---|---|---|---|
| 21 | OS memory: hugepages/THP `madvise` on mmap weights, MAP_POPULATE warm start, TLB pressure | ✗ measured null 2026-12-26 (opt-in only — debt ledger THP bullet) | Weights stream from page cache every token; 2 MiB pages may cut TLB misses. NUMA n/a (1 node) |
| 22 | Compiler: rustc PGO profile, BOLT post-link layout; mbolt-style MoE expert co-activation file rewriting | 🟡 profile MEASURED NULL 2026-12-27 (all knobs rejected on guards; PGO guards identical, workflow cost 3.3× rebuild + profdata churn — revisit at kernel freeze; BOLT untested, tool absent). Cubin size lever DONE 2026-12-27 (fatbin --compress-mode=size: embedded device code −66%, binary 4.03MB→2.94MB, zero behavior change verified; zero dead kernels existed — size was template breadth). Details: Cargo.toml comment block |
| 23 | Operator fusion: RMSNorm→Q8_0-quantise producer, fused residual+rmsnorm, fused gate/up | 🟡 silu fused in-place only | Small on CPU decode (activations ≪ weights); bigger in CUDA prefill |
| 24 | CPU attention scaling: parallelise heads/KV-splits over pool, flash-style blocking | ⬜ | Scalar single-thread today; matters ≥16K context |
| 25 | Sparse attention variants (per-company, each needs its own arch implementation) | 🚫 for dense qwen2/3 checkpoints | DeepSeek: NSA (V3.2) → V4 CSA/HCA compressed KV + SWA + FP4 KV; MiniMax: MSA per-group block selection over GQA; Moonshot: Kimi Linear 3:1 KDA+MLA hybrid (+FlashKDA); SubQ: SSA. Only relevant when running those checkpoints — dispatch lives in each arch module, never one generic sparse path |
| 26 | Prompt compression (LLMLingua family) | ⬜ optional server layer | Needs compressor model/heuristic; prefix KV reuse is cheaper first |
| 27 | Early-exit / layer-skip / lookahead-Jacobi decoding | ⬜ low priority | Quality-trading or needs verify machinery; prompt-lookup first |
| 28 | Heterogeneous CPU+GPU asymmetric pipelining (NEO, APEX, DualPace) | ⬜ CUDA-milestone design input | Split prefill/decode or sub-batches across RTX 2050 + CPU on one box — unique to our machine |
| 29 | Activation sparsity (SharQ FP4) | 🚫 now | FP4/Blackwell-oriented training-free method; recheck if FP4 models targeted |
| 30 | Warm start / cold page-cache first-token latency | ✅ measured 2026-12-27 (polish lane) | 1.7B CPU 1-token wall: warm 0.33-0.44 s vs cold-cache (drop_caches) 0.79-0.80 s — cold penalty ~0.4 s / ~2×, dominated by model-file page-in; OS-level, not engine |

model-lab archive sweep: DONE 2026-12-24 — digest at ../model-lab-digest.md,
merged above (archive numbers are llama.cpp on this laptop, not squeeze).

## Refs for the two links asked about

- flufy3d/MemKernel: agent long-term memory kernel (fixed 128 KB store,
  retrieval into prompt), works *with* llama.cpp/vLLM/OpenAI APIs. Layer
  #18 — app-level token reduction, not engine tok/s. Useful later as an
  optional server feature; CPU embedding-model cost must be measured.
- MiniMax-AI/MFlashKV: SSD-backed KV cache tier for datacenter long-context
  serving (MiniMax M4; ~99% cheaper KV $/GB claims vs HBM). Layer #19 —
  adopt the *idea* (hot KV fast tier + cold bulk on NVMe) only if our own
  long-context RAM pressure measures as a bottleneck.

## Session-2 addendum (2026-12-24, broad-research-then-build)

Method note (request): every subsystem below was surveyed across the
field first (llama.cpp primary source + HF Transformers definitions +
vLLM/SGLang issues + independent kernel studies + vendor PTX docs),
then implemented in the form that fits SM86/4 GiB/55 W — not copied
from the nearest neighbour. Format layouts (GGUF quant types) remain
verified against ggml + gguf-py as ground truth.

- **CUDA decode GEMV v2:** Q4_K dp4a kernel added; word-trick unpack
  (`(w>>4i)&0x0F0F0F0F`, `0x01010101` sum dp4a, `0xE0E0E0E0` −32 correction)
  for Q4_K/Q6_K. GPU decode 110→186 tok/s (0.5B), 15→81 tok/s (1.7B).
- **Prefill:** shared-tile bank conflicts fixed (stride 32→33: 2.3×);
  packed-word staging for Q4_K/Q6_K (+13%); BF16 `mma.sync` m16n8k16
  tiled GEMM (64×128 default after A/B of 64×64/128×64/64×128/128×128):
  prefill 749 tok/s (1.7B, 541 tok) ≈ 18% of measured 12.86 TFLOPS
  tensor peak (FMA peak measured 6.13). Fragment mapping verified
  empirically vs CPU matmul. Remaining gap: ldmatrix loads, double
  buffering, FA2 query-blocked attention (prefill attn dominates ≥2k tok).
- **GPU int8 KV + online-softmax attention** (both decode and batched),
  shared-staged decode attention for long positions (decode @2161 tok:
  27.7→35.7 tok/s on 1.7B; staged batched measured slower → direct kept
  for prefill). Old f32-KV kernels deleted. Prompt parity maxdiff improved
  2.08→0.52 (now same Q8 KV kind as CPU).
- **Q5_K dequant** (CPU + CUDA `dequant_elem`), exact vs gguf-py (0/256).
- **Repeat penalty** sampling + server field (spec disabled when ≠1.0).
- **Sliding-window attention:** pattern resolution = GGUF pattern array >
  HF qwen2/qwen3 default (layers ≥28; HF `layer_types` logic verified in
  transformers Qwen2/Qwen3Config), window by GGUF key presence, mask
  `kv > q−window` (HF masking_utils), `{arch}.rope.freq_base_swa` threaded
  per-layer. CPU+CUDA, token+batched. Verified on synthetic tiny GGUF
  (SWA vs full twin outputs diverge past the window; parity tests green).
  Note: vLLM (#39514) and SGLang (#22528) lagged on Qwen3 SWA; released
  Qwen3 dense models ship `use_sliding_window=false` (no SWA metadata).
- Tensor-peak microbench on this GPU: FMA 6.13 TFLOPS; MMA FP16 = BF16 =
  12.86 TFLOPS locked. gpu-unlock trial remains gated on user-present
  isolated boot entry — BF16 prefill now exists to measure it.
- **SPM tokenizer + Llama3 pre-type + head_dim<32 KV fix:** SPM validated
  exact vs sentencepiece lib (13/13); tiny llama GGUF forward argmax
  matches independent NumPy reference after fixing Q8-KV scale indexing
  for head_dim%32!=0 (found via tiny-model test; real hd=64/128 unaffected).
  llama-cli end-to-end comparison blocked by its default chat-template
  wrapping (no raw mode found) — triangulated via sentencepiece + numpy.
- **Archive pp512 4721 tok/s retired as a target** (audit2 §1): implies
  ≥13.9 TFLOPS > measured 12.86 ceiling; clock-suspect. Honest prefill
  target = approach 12.86 × achievable MMA efficiency.

## User requirements update (2026-12-24): lift the 4 conditions

User direction: squeeze is the local engine for *everything* on this box
(llama.cpp-class breadth, tailored/optimised). The four conditions
"one text model, one user at a time, GGUF only, must fit in memory" are
requirements to REMOVE, phased:

- **U1 Multi-model serving** ✅ DONE: one server process serves
  several models routed by the OpenAI `model` field (canonical
  `general.name` + filename-stem aliases; absent field = first CLI
  model; unknown name = 404). Lazy load-on-first-use behind the existing
  generation mutex (single GPU serialises anyway), per-model KV cap =
  min(--ctx, model context), LRU eviction via `SQUEEZE_MAX_MODELS`
  (0 = keep all loaded). (Multi-process already works; this removes
  the process-per-model dance. Note llama.cpp server is also
  one-model-per-process — we deliberately diverge per user req.)
- **U2 Multi-user serving** 🟡 phase 1 DONE (M24): thread-per-connection,
  lock-free health/models, disconnect cancellation; generations
  serialise on the model mutex. Phase 2 (continuous batching, parallel
  KV sequences) only when multi-client use is real — it is a large
  rewrite with zero single-user gain (audit2 §6 concurred).
- **U3 Beyond GGUF** 🟡 phase 1 DONE: `squeeze convert` HF-dir →
  GGUF for llama/qwen2/qwen3/gemma2/gemma3 (text-only; gemma3 multimodal
  text_config + language_model tensors, +1 norm fold, explicit head_dim,
  softcaps; verified tensor-exact vs HF source + llama-cli greedy-identical
  on tiny fixtures). Remaining: quantized safetensors (rejected by decision);
  gemma4/smollm3/phi3 converter ⬜ (no arch arm in safetensors.rs).
- **U4 Bigger-than-memory models** 🟡 v1 DONE (M32): layer-split CPU/GPU
  hybrid via `SQUEEZE_GPU_LAYERS=k` (qwen-family, eager). MoE
  experts-in-RAM after the 16 GiB upgrade. CPU mmap already tolerates
  oversubscription slowly via page cache.

Explicit non-goal: **training/fine-tuning** — never in scope (inference
engine; llama.cpp same). Everything else from the "cannot do" list is
planned: Gemma/GDN/DeepSeek/MoE modules, Q2_K/Q3_K/IQ-family quants,
FA2 long-context fixes, multimodal after Decoder v2 hooks (audit2 §3).
(Since landed: Gemma/GDN/MoE/FA2/multimodal/Q2_K/Q3_K; DeepSeek remains ⬜.)

## Debt ledger (consolidated 2026-12-25 — every known limitation, nothing untracked)

Open items, each with trigger/next step. Closed items are struck by the
row updates above; this list is the single place to check "did we forget".

**Engine gaps**
- ~~FA2 query-blocked prefill attention~~ DONE (749→1058 tok/s @541, 307→630 @2161 on 1.7B; scores-index race found via real Gemma file and fixed).
- ~~CUDA graphs decode~~ DONE for CudaQwen2 (+3.9%/+5.8%), CudaGemma (+2.8%), CudaQwen35 (+4.7% measured, byte-identical; device token/pos buffers, SQUEEZE_NO_GRAPHS escape).
- ldmatrix/cp.async double-buffered MMA staging (audit2 #3): prefill GEMM headroom 2-3×. MEASURED 2026-12-26 (post-unlock): prefill is staging-bound — MMA 1089 vs tiled-FMA 220 tok/s, but 2× MMA peak (gpu-unlock) bought only +1-2% (effective 3.7 TFLOPS = 28% of locked peak; weight tiles re-staged per token-block). Next prefill lane candidates: larger BN tiles, cp.async activation staging, or load-time BF16 weight repack (Marlin-style; VRAM cost ~2× weights) — prototype + measure, sequential after MTP-CUDA lane (kernel-file contention). **Landed default-ON 2026-12-26** (bf16 activation producer-fusion + cp.async staging, `SQUEEZE_MMA_BF16ACT=0` disables): 1.7B prefill 1086→1450 tok/s @541 (1.34×, verified interleaved; lane bar 1.35× missed by 0.7% — flipped by maintainer judgment, bitwise-identical inputs by construction), 638→734 @2161 (1.15×), 0.5B 1.11×. Conversion passes fully fused into rmsnorm/silu/FA2 producers (ablation ceiling beaten). Remaining prefill cost = weight staging + MMA issue; BN=256/BK64 tiles MEASURED 2026-12-26 (best 64x256w2: 1.043× @541 / 1.067× @2161, occupancy-capped, 0 spills — below adoption bar, kept env-selectable only); CUTLASS-style grouped tile swizzling MEASURED 2026-12-27 (0.997× @541 / 1.016× @2161 — path is staging-instruction/latency-bound, not DRAM/L2-bound; kept env-only `SQUEEZE_MMA_SWIZZLE=8|16`); packed staging for Q5_0/Q8_0-class files LANDED 2026-12-26 (bitwise tiles vs dequant_elem, full-row gguf-py verified; +16% 0.5B, +30% gemma-3-1b prefill @541; Q5_1 skipped — no exercising file). Remaining redesign levers: persistent-static scheduling MEASURED SLOWER 2026-12-27 (0.89–0.97× at 32/64/128 blocks — strided assignment destroys HW-scheduler L2 locality; pre-build ceiling estimate was only 1.03–1.05×; kept env-only `SQUEEZE_MMA_PERSIST=1`); offline swizzled weight repack at load (upload-path work); Stream-K only if a numerics-changing variant is ever sanctioned. Breakdown consensus across lanes: staging-instruction/latency + FA2 attention share (grows with T) bound prefill, not DRAM/scheduling. Remaining lever per measurements: persistent-kernel/swizzled-layout redesign (deferred by decision). **bf16act transferred 2026-12-26**: CudaGemma +24% @541 (verified 2000-2155 vs 1744 tok/s), CudaQwen35 +20% (0.8B and 2B), adopted default-on per arch with byte-identical output; CudaQwen3Moe measured 1.002× and left out (per-token expert dispatch dominates; needs grouped expert GEMM first). qwen35 gated-norm bf16 fusion deferred (convert-inside-GEMM remains for ssm_out).
- MTP: CPU+CUDA slices done, BOTH default-OFF. CPU: acceptance 0.66–0.70 but verify rounds ~2.6 tok-equiv → 0.60–0.69×. CUDA: parity MEASURED CLEAN (acceptance identical counts to CPU 76/108 code, no #26750 collapse; 1 near-tie flip in 110 prose drafts absorbed by verify; byte-identical output) but 0.51–0.54× — batched BF16-MMA verify flipped a near-tie argmax, so verify is token-loop (byte-identical guarantee) + replay loop + 459MB/draft-step head bytes ≈1.9 tok-equiv/token. Re-enable triggers: CUDA — batched small-T dp4a verify+replay LANDED (bitwise-equal to token loop by construction; 0.51×→0.83–0.88×) but still <1.0× nospec (draft-head 834MB/round + verify DRAM floor + sequential catch-up dominate); next triggers: graph-captured draft steps + batched catch-up. CPU MTP-on vs nospec text CAN diverge on near-ties (batched int-tile verify vs decode numerics; stash-verified pre-existing since small-T merge) — MTP-on is not guaranteed output-transparent on either backend anymore; CUDA batched verify is bitwise-equal to CUDA token-loop verify. CPU — small-T matmat landed (above) + persistent prompt buffers + profile timers (SQUEEZE_MTP_PROFILE=1): allocations measured noise (0.04s/14.5s); verify is inherent streaming (~1.7 tok-equiv) + draft steps (~0.4) + restore/replay (~0.5) ≈2.9 vs needed ≤1.9 for 1.05× at a≈0.65. Remaining levers: GDN scan scalar vectorization PARTIAL (bit-exact AVX2 mode landed default 2026-12-26: +5.5% prefill 0.8B, +1.5% decode; fast FMA-dot/poly-exp variants measured +39-45% prefill but FLIP greedy tokens within 128 tok — env-selectable research modes only, revisit if argmax divergence ever accepted or exact-order vector dots solved), batched replay (numerics-divergent vs token replay — maintainer decision needed on whether MTP-on output may diverge from nospec at all; it already can via verify numerics), draft-head 417MB/stream inherent. CPU MTP stays default-off. Sampling (temp>0 rejection sampling) not implemented — hard-gated temp==0/repeat==1. CLI run path trunk-only (catch-up runs, no drafting). See ../mtp-research/REPORT.md.
- ~~CPU split decode/prefill thread pools (audit2 #8)~~ DONE as measured null 2026-12-27: phase limits on the single pool (defaults 12 decode / 12 prefill — pool.rs) confirmed flat on 1.7B; no separate pools (EXPERIMENTS.md).
- ~~THP hugepages~~ MEASURED NULL 2026-12-26: perf dTLB misses exist (6-15% of loads) but SQUEEZE_HUGEPAGE=1 interleaved A/B on 1.7B CPU decode = 12.86 vs 12.77-12.99 tok/s (noise). Keep opt-in only; do not default on.
- CPU small-T matmat DONE 2026-12-26 for Q4_K/Q6_K/Q8_0 (tiled path extended to T=2..7; −25…−40% @T3; Q5_0/Q4_0 extension measured slower, rejected). Remaining: CPU MTP still ≤ nospec even at acceptance 1.0 — verify overhead now lives in qwen35 prompt-inner allocations/snapshot/draft steps (lane allowed to touch qwen35+server verify path is the trigger to revisit CPU MTP default).
- Unigram-SPM models: merge-based SPM cannot reproduce Viterbi tokenisation (squeeze + llama.cpp alike); real llama vocabs are BPE-trained — accept.
- SPM/UGM precompiled_charsmap: NFKC approximation shipped in SPM and UGM encode (validated vs default-normalizer sentencepiece and real flan-t5 llama.cpp strings; `SQUEEZE_NO_NFKC=1` escape). Residual: XCDA charsmap extras beyond NFKC. Trigger: a real string where squeeze differs from llama.cpp on a charsmap-bearing file → implement XCDA lookup.
- Rope scaling: DONE for linear/yarn/llama3 formulas (CPU+CUDA inv_freqs buffers, attn factors; unit-tested vs Python HF-formula oracle; yarn tiny-model CPU≡GPU verified) + longrope via rope_factors_short/long tensors (Phi-4-mini, config.rs). Remaining: dynamic scaling no longer exists upstream (llama.cpp types now none/linear/yarn/longrope — vendored verified); squeeze loud-Err on `dynamic` kept for safety. rope_freqs.weight divisors are CONSUMED for dense llama-family archs (config.rs `rope_freq_divisors`) — llama.cpp-conversion GGUFs covered both ways.
- qwen35 pre-type aliased to qwen2 pattern (\p{M} combining-mark approximation, audit2 §2.1/R7).
- Gemma softcap paths DONE-verified: Gemma3-1B real file CPU≡GPU; Gemma2 (bartowski 2B Q4_K_M, attn50/final30 active in metadata) verified CPU≡CUDA byte-identical greedy 2026-12-26.
- ~~0.5B decode thread penalty~~ MEASURED NULL 2026-12-27: warm interleaved sweeps (0.5B/1.7B/2B × t4..16) — the ~5% at-12t penalty did not reproduce (t4 paired 0.98 vs t12 on 0.5B); trial size-adaptive policy (emb<1536→10t) read +1.7%/+4%/−7% across three experiments = noise floor on this loaded desktop. Flat 12/12 stands. Side finding: consistent t6 dip (workers 4–5 pin to E-cores → stragglers) — pin-order, not count, is the candidate lever if mid-counts ever matter.
- MMA staging experiments concluded: A-ldmatrix neutral (kept, mapping verified), double-buffering worse (occupancy, reverted), B-ldmatrix.trans modes failed empirical tests (manual loads kept). Remaining prefill headroom needs a different shape (persistent-kernel or Marlin-style repack — both deferred by decision).
- Converter: MoE DONE 2026-12-26 (qwen3moe: both stacked gate_up_proj (bare-Parameter spelling too) and per-expert ModuleList forms; router/shared-expert/dense-fallback; tensor-exact 30/30 both forms + oracle-greedy-identical; llama-cli loads all-MoE variant). Limitations: norm_topk_prob absent/false = loud error by design (runtime always renormalizes; trigger: checkpoint omitting it); uniform expert size/topk assumed; expert biases unsupported (HF experts are bias-free); qwen2moe arch string not accepted (trigger: a Qwen2-MoE dir worth converting); mixed dense-layer/shared variants are squeeze-only GGUFs (llama.cpp loader rejects). quantised safetensors (AWQ/GPTQ — rejected by decision), tokenizer-less dirs — loud errors today. Gemma2/Gemma3 DONE (incl. explicit head_dim, softcaps, +1 norm fold, gemma3_text alias, SPM-derived byte_fallback tokenizer.json → GGUF SPM) — synthetic fixtures + real hf-tiny-v2 Gemma3 dir tensor-exact 29/29 + CPU≡CUDA + llama-cli loads; real Gemma2 GGUF (bartowski 2b Q4_K_M) verified CPU≡CUDA greedy-identical with softcaps active.
- MoE v1 limitations (swept from lane reports): prompt path grouped-by-expert DONE 2026-12-27 (2.13× @541 / 1.63× @2161 on Franken, bitwise vs per-token; host-side routing + per-expert idx htod per layer — trigger for device-side top-k at very large T; bf16act MMA not used for experts, bitwise constraint); CUDA MoE device-side routing + decode graphs DEFAULT-ON 2026-12-27 for Softmax/Sigmoid gatings (faithful glibc-2.44 expf port: 0 mismatches over ~18M host-vs-device inputs, parity checker 9216 checks clean, +9.5% decode interleaved; SqrtSoftplus graphs DEFAULT-ON since 2026-12-31 via bit-exact device logf port (glibc 2.44, 0 mismatches/500,027 vs host; synthetic fixture parity clean); `SQUEEZE_MOE_GRAPHS=0` disables; ports pinned to this box's libm, parity checkers are the tripwires), no expert offload/streaming (whole stacked tensors must fit VRAM, loud error otherwise — trigger: 16 GiB upgrade); split-KV decode attention DONE 2026-12-27 (29.4 vs 9.7 tok/s @8701 interleaved, byte-identical incl. 4096 threshold crossing mid-generation; same lane fixed the latent `attn_split_combine_kernel` numerator bug — CODEMAP gotcha 15 — which had corrupted split decode on CudaQwen2 since M31); uniform expert size/topk across layers assumed (non-uniform = loud error; trigger: a checkpoint that actually varies them); real-file evidence is a community Franken-MoE, not official Qwen3-MoE (30B-A3B Q4 ≈17 GB doesn't fit 8 GiB — official-parity unproven, oracle-proven on tiny); shared-expert path is Qwen2-MoE-style, fixture-proven only (Qwen3-MoE GGUFs carry none); CPU≠CUDA byte-identical on the real Franken file (one late greedy flip ~token 21, both coherent, both CUDA GEMM paths agree — activation-quantization rounding class; tiny fixture IS byte-identical).
- Free-running greedy CPU≠CUDA divergences (polish sweep 2026-12-27, 32 tok, short prompt; both sides coherent — backend numerics class: CUDA bf16-MMA prefill + dp4a decode vs CPU int kernels flip a near-tie then cascade): qwen2.5-0.5b ~tok15, gemma-3-1b ~tok20 (known), qwen3.5-2b-mtp ~tok30. Identical on the same protocol: qwen3-1.7b, gemma-2-2b, qwen3.5-0.8b, Franken-MoE. Forced-token argmax parity (ignored tests) is unaffected. Evidence: `../test-fixtures/polish-sweep/sweep.json`.
- ~~Silent-skip GPU parity tests~~ FIXED 2026-12-27: fixtures regenerated+persisted under ../test-fixtures/ (mk_gemma3_tiny.py, mk_qwen35_tiny.py), tests assert-exist loudly and print fixture lines; factory unknown-arch now loud Err (no silent Qwen2 fallback)
- ~~Latent dense-module bug~~ FIXED: Qwen2/CudaQwen2 Q/attn buffers + prompt strides now use `heads*head_dim` (was `embd`). Identity on all current dense files (q_dim==embd); no in-repo fixture exercises the divergent geometry yet — add one if a dense checkpoint with explicit key_length appears.
- ~~CUDA Q5_K dequant wrong~~ FIXED (2026-12-26): case-13 qh bit-plane indexing read qs bytes for e≥64; caught by Qwen3.5-2B CUDA degeneration (ssm_out=Q5_K), localized via DBG prints, other cases audited clean. CODEMAP gotcha 14. Note the earlier "exact vs gguf-py" claim for CUDA Q5_K was wrong — dequant verifications must cover all 256 block elements.
- Embeddings v1 LANDED 2026-12-28 (Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B Q8_0, CPU: src/arch/embed.rs, server POST /v1/embeddings + /v1/rerank, CLI `embed`/`rerank`; pooling from GGUF pooling_type, final-norm + L2, EOS iff add_eos_token; report ../embeddings-lane/REPORT.md). Parity: exact-f32 mode cosine 0.9996+ vs HF+llama (equations proven); DEFAULT mode 0.9967–0.9985 — below the 0.999 bar, gap isolated to Q8-KV + int8-act decorrelation (llama-vs-HF floor 0.9990+). Rerank rank-order identical to llama.cpp. Limitations: CPU-only (CUDA needs hidden-state seam); ~~wasted lm_head matvec per embed~~ eliminated by skip-logits in hardening (below); BERT-family encoder LANDED 2026-12-31 (src/arch/bert.rs + WordPiece tokenizer): nomic-embed-text-v1.5 CPU end-to-end, cosine ≥0.99935 vs llama.cpp on 8 texts, stage oracle ≤6e-7, Qwen path golden-identical; sequential per-seq forwards (cross-text batching measured null in hardening — no throughput win claimed); exact mode 1.6 tok/s diagnostic-only; raw-input only (no instruction field). Warm embed ~100 tok/s CPU. HARDENED 2026-12-29 (../embeddings-lane/REPORT2.md): default mode switched to batched f32-KV (int8 matmats + exact f32 KV) — cosine vs HF 0.999291 mean / 0.998855 min over 192 corpus texts (≥0.999-class; Q8-KV isolated as dominant error term), recall@1/@10/MRR identical to HF on FiQA subset (0.875/1.000/0.932, overlap@10 0.975, Spearman 0.9986) via new bench/recall.py harness; skip-logits flag kills wasted lm_head matvec (−156 MB RSS, bitwise-identical); cross-text batching measured null (kept, no win claimed). Debt: f32-KV transient 939 MB @ctx4096 single-seq (trigger: long-doc embedding use → chunked/streaming KV); exact-mode recall only micro-subset (full = ~5 h scalar, not run — default-vs-exact cosine gap 0.0004, recall impact nil); CUDA embedder LANDED 2026-12-31: Q8-KV version env-opt-in at 0.9971 mean cosine; f32-KV CUDA variant then met ≥0.999 mean/min vs CPU on FiQA 192 and flipped default-on when CUDA is requested (`SQUEEZE_EMBED_CUDA=0` escapes). FA2-f32 query-blocked attention then landed for long docs (T≥512, hd128/256; `SQUEEZE_NO_FA2F32=1` escapes to direct): lane measured 5.0x/7.9x/12.5x at 2.8K/5.8K/11K tokens with cosine ≥0.99999 vs direct and identical FiQA recall; maintainer long-doc spot-check reproduced cosine 0.99998895 (324 vs 51 tok/s).
- ~~**CUDA llama-family interleaved rope**~~ FIXED 2026-12-30 (R1 lane): `_il` kernel variants (NORM kernels untouched), NoPE dispatch, embedder pairing fixed in both paths (audit F4); Llama-3.2-1B CUDA greedy byte-identical to CPU; SmolLM3 CUDA arm flipped on (trunk proven). Phi-3 CUDA LANDED 2026-12-31 (fused QKV/gate-up slicing, partial-rotary kernels, Longrope by allocated ctx; token-identical at caps 4096+8192).~~
- Server: `model` routing done; per-model ctx clamped to model context ✓; load failure mid-request returns 400 (no retry/backoff needed single-user).
- A2 leftovers deferred (2026-12-30, with triggers): ~~server-side Gemma4 EOS twin~~ DONE (72f3ecb server EOS stop-set; merged 5d41667) · CLI `--image` CUDA smoke rerun still owed (wiring merged 1aee7f0, smoke OOM'd on contended VRAM — rerun command in report) · ~~vision encode packed-layout GEMM~~ MEASURED NULL, reverted (EXPERIMENTS.md) · ~~qwen35 MTP clone cleanup~~ DONE (2d36e62, bitwise-verified) · embed f32-KV chunking assessed-not-needed (buffers persistent/ctx-bounded; Q8KV env exists).
- Arch-refactor follow-ups (from ARCH-REFACTOR-REPORT.md): cuda_qwen3moe CudaCommon adoption DONE 2026-12-27 (gemv_slice + per-arch bf16act flag added to common; grouped path byte-identical, ~390 tok/s grouped prefill) and CPU qwen35 validation dedup DONE same lane. Remaining: per-arch try_capture_graph wrappers (~20 lines ×5) over the shared cuda_common `capture_graph` helper — borrow-necessitated wrappers, helper dedup DONE (checklist below). Decoder impls remain in server.rs by design (trait+factory in arch/mod.rs are the seam).
- ~~inspect advertises tensor types kernels may reject (audit2 §2.1)~~ DONE 2026-12-27: `inspect` prints the shared `gguf::type_support` table + UNSUPPORTED warning (checklist below).

**Decided-against (documented, revisit only on trigger)**
- Continuous batching/PagedAttention: slot-scheduler implementation LANDED env-gated 2026-12-31 (`SQUEEZE_BATCHING=1`, chat-only; completions/embeddings serial in v1). True shared-GEMM token batching remains a kernel follow-up; default-on criteria = solo-box larger-model soak or seq-masked kernel.
- Training/fine-tuning: never (inference engine).
- TurboQuant KV: host-sim rejected symmetric forms and asymmetric did not beat shipped windowed-K7 at ≥16K; mainline weight types already supported where applicable. Revisit only on ≥32K-primary evidence or a ≥2x equal-bytes score-error advantage. Cross-layer KV sharing (MiniCache 2405.14366 / 2KB-Token 2612.40502) researched + measured 2026-12-28: SKIP — adjacent-layer KV cosine ≈0.00 on Qwen3-1.7B/Gemma3 (SLERP replay KL 1.3–1.7 nats), trained shared-codec needs training infeasible in 4GiB + batch-1 payoff ≤1.2×. Report: ../kv-crosslayer-research/REPORT.md. Windowed low-bit KV (kv-window lane) is the pursue path.
- Windowed KV (K6/V5 cold + 2048 Q8 ring) prototype MEASURED 2026-12-28: quality ✓ (KL ~1e-7 class @8K/16K teacher-forced, 100% argmax, repetitive-text caveat), VRAM projected −31% @32K, speed ✗ 0.35× (sequential demote packer + unpack ALU + 56 launches/token). Env-gated default-off (`SQUEEZE_KV_WINDOW`). Adoption path: (1) rebase+merge DONE 2026-12-28 (0242f28, verified: @8701 window-on ≡ Q8-off byte-identical, default path unchanged); (2) speed lane DONE+merged 2026-12-28: parallel demote pack (bulk ~0.1 s), vectorized lo unpack, K7 cold tier (`SQUEEZE_KV_KBITS=7`) — @8.7K parity 0.98×, @16K steady-state 0.77× Q8-split (**don't adopt yet**); real-text KL K7 @16K 0.0034 / 96.5% agree (fox ~1e-7 was window-dominated). (3) unpack lane DONE+merged 2026-12-28: root cause was host split parallelism, not unpack latency (cold slices 3072→1024 pos; kernels unchanged) — @8.7K 1.12× / @16K steady 1.07× vs Q8-split, verified @8701 (28.96 vs 25.95 tok/s, byte-identical); warp-specialized unpack NOT needed (harness: occupancy-bound). (4) ring-capped Q8 buffers DONE+merged 2026-12-29: realized = analytic by construction (ring R=W slots + cold sized cap−W; @32K 1.7B whole-card peak 3769 MiB fits 4 GiB; KV tier 1491 vs 2016 MiB Q8 = −26.1%); prefill demotes fused with ring store (two value-level defects found+fixed incl. audit3 HIGH stale-tier across sessions, regression-tested KL 0.0). Prefill caveat CLOSED 2026-12-30 (A1): FA2-window prefill attention (three staged sources: packed cold, ring, chunk-quantized src rows) → prefill 0.90× @8K / 0.92× @16K vs Q8-split (bar ≥0.8×), KL held/improved (16K 0.00714/96.1%), decode parity unchanged, VRAM peak unchanged class (3697 MiB chain). Default-flip gate DONE 2026-12-30: unlocked interleaved re-measure @8701 (maintainer): prefill on/off 213.0/212.3 vs 239.9/238.4 tok/s = 0.89×, decode 26.94/26.88 vs 25.57/25.52 = 1.05×, ceiling 55W throughout → **FLIPPED DEFAULT ON** (window 2048, K7; `SQUEEZE_KV_WINDOW=0` escapes, `=6` bits via KBITS). Graphs tradeoff RESOLVED 2026-12-30 (segment lane): graphs restored for pre-window positions (pos < window; eager past boundary) — short-ctx parity restored, long-ctx + boundary-crossing byte-identical. (Single-shot 16K CLI OOM since FIXED by A3 chunked CLI prefill.)
- AWQ/GPTQ format pivot; EAGLE tree speculation; early-exit/Jacobi for dense models; prompt compression; iGPU tier; PGO/BOLT until kernels freeze; SSD KV tiering until RAM pressure measures.

**Hardware-gated**
- gpu-unlock trial DONE 2026-12-26 (user present): **unlock verified LIVE (trial)** on GA107 0x25ad + driver 620.85.02 + kernel 7.4.0-3 (Zagitta gpu-unlock + Nixon 0x25ad patch + PR#404 PM-hold; bench-tensor BF16 12.9→25.8 TFLOPS @2048, FP32 control unchanged; squeeze prefill +1-2% only — prefill is staging/memory-bound at ~28% of locked MMA peak, so unlock headroom pays only after prefill-staging optimization). Idle cost with PM-hold ≈5 W (runtime_suspended=0 device+parent). Runtime toggle shipped 2026-12-26 (patch 0003: writable keep_awake + /usr/local/lib/gpu-unlock-toggle.sh on|off|auto|status + udev AC rule; activates on next reboot — off releases hold for battery/idle saving, unlock then lost until resume/reboot). Keep-vs-rollback CLOSED 2026-12-29: unlock left OFF permanently (ceiling A/B verdict — next bullet; boot entry removed); suspend/resume re-unlock test moot unless re-enabled. Rollback: `sudo SQUEEZE_UNLOCK_I_UNDERSTAND=1 ./uninstall-2050.sh` in ../unlock-prep/. Full record: ../unlock-prep/baseline-2026-12-26.txt + REPORT.md.
- **GPU power-ceiling clamping under sustained parallel load (found 2026-12-28, verified):** with 4 lanes soaking CPU+GPU, the firmware GPU Ceiling Power Limit steps down live (55→25→20 W observed, `nvidia-smi -q -d POWER`); at ≤25 W the card caps at P5 with mem clock pinned 810 MHz (SM clock resets do not clear the mem cap; solo-after-60 s-idle still capped while CPU stayed saturated). Not a driver break: unlock registers applied at boot (ss0/ss1 verified in journal), toggle module fine, `nvidia-smi -pl` unsupported as expected under patch. It's adapter/power-budget physics (EC clamps GPU when total platform draw exceeds budget). **Measurement protocol (standing): check ceiling==55 W before trusting absolute GPU numbers and record the ceiling with results; relative interleaved A/B under a stable ceiling still ranks correctly; serialize heavy GPU timing runs across lanes.** Ceiling recovers toward 55 W as box load drops (verify after lanes park). Update 2026-12-29: reboot restores 55 W, but ceiling re-steps down within minutes when CPU load saturates even with GPU idle (35 W at load1≈10, CPU pkg ~35 W, battery charging ~18 W) — total platform draw, CPU-dominated, is the trigger. Discriminator pending: quiet-box recovery without reboot (EC budget physics) vs latched-until-reboot (patch PLM side effect); clean A/B = reboot without `gpu_unlock.targets` under same CPU load (needs user-present reboot + Limine edit). A/B UPDATE 2026-12-29: no-unlock boot (`gpu_unlock.targets` removed; backups ../unlock-prep/limine.default.*) — ceiling held 55.00 W through synthetic soaks AND 88 min of real multi-lane load at load1≈16 (vs stepping within similar windows under unlock, twice). VERDICT: unlock aggravates stock EC power staging (Zagitta #68 same-recipe D-state drop; higher dynamic draw trips it earlier) — **unlock left OFF permanently** (cost +1-2% prefill only; staging-bound). Patch 0004 FEAT_PLM-relock built+compile-verified in ../unlock-prep/ (exclusion test available if ever revisited; likely null per CEILING-RESEARCH.md). Operational mitigations if ever re-enabled: AC replug (EC notify resend) or ~25 min idle recovery instead of reboot. Also: nvidia-powerd dies every boot on this Acer (NVPCF SBIOS unsupported — common on budget models, verified vs web reports), so Dynamic Boost never existed here regardless.
- MoE expert streaming trigger RESTATED (trigger-audit 2026-12-31): gate is checkpoint-fit, not 16 GiB — first MoE checkpoint worth running whose expert tensors exceed free VRAM (~3 GiB) while base+KV fit. H2D prep measured 5.2 GB/s pageable / 5.6 GB/s pinned (streaming pays only vs doesn't-fit). Experts-in-RAM (16 GiB) remains the separate hardware-gated full-residency option.
- Multimodal base LANDED 2026-12-27 + HARDENED 2026-12-29 (../multimodal-research/VISION-OPT-REPORT.md): parity localized by value-level dumps — NO equation bug; residual 0.66% rms = inherent f32 accumulation-order compounding (llama-internal FA↔NOFA alone is 0.33% rms); encode 113-150s → 42s (2.4× median interleaved; patch-as-GEMM, blocked attention, AVX2 poly-exp/GELU/FMA-GEMM; rows cosine 1.0000000 vs baseline); CUDA embd hook LANDED (CudaGemma override via copy_rows_dequant launches, server CUDA answer byte-identical to CPU; CLI --image still CPU-forced by main.rs scoping). Remaining: token-prefix agreement stays ~6 tok (inherent class, semantic agreement high), encode packed-layout GEMM MEASURED NULL 2026-12-30 (cap ~+11% < 20% bar, reverted), full-ViT oracle incomplete, remote image URLs (data-URI only by design). Looped transformers (Dory-class): research only (../next-models-research/REPORT.md) — upstream unmerged, revisit if it lands upstream. ASR LANDED 2026-12-31 (../asr-research/IMPLEMENTATION-REPORT.md): Whisper standalone seq2seq CPU (tiny/base/small token-identical to whisper.cpp greedy, RTF 0.115/0.244/1.48; legacy GGML loader, Rust mel FFT-400 maxdiff 6.5e-6 vs fixture, erf-GELU, cached cross-attention, set_encoder_output seam, /v1/audio/transcriptions + `squeeze transcribe`); **CUDA phase LANDED 2026-12-31** (src/arch/cuda_whisper.rs + kernels/whisper.cu: token-identical CUDA-vs-CPU tiny/base/small/large-v3-turbo, RTF 0.028/0.040/0.049/0.095-0.212, turbo fits ~1.64GiB; CPU path byte-identical when CUDA off); limitations: PCM16-16kHz only, naive 30s windows (boundary garbling known), greedy only, no CUDA graphs v1, bf16act opt-in only for whisper parity. Moonshine/Parakeet re-surveyed — Whisper kept (Parakeet queued trigger behind GGUF+quality need).

## Base completion checklist (request 2026-12-27: NO new model families until base finished + polished)

Definition of done for the base engine. Gemma4 (next family candidate) starts only when every item here is ✅ or explicitly deferred-by-decision with user sign-off.

- [x] Prefill: weight-repack prototype measured (expanded-byte null 0.968×, permute-only expected ~+4% per MMQ precedent — not pursued); **Stream-K/split-K DECIDED 2026-12-27 (delegated): keep bitwise exactness, do not pursue** unless a future profile shows wave-tail waste >10%
- [x] Prefill FA2 maxed (measured 2026-12-27): QB32/QB48 variants 0.83–0.90× (occupancy halves, L2 absorbs restaging) — QB16 stands; FA2-vs-direct gap recorded (@2161: 720 vs 318 tok/s; @8192: 248 vs 91)
- [x] Qwen35 CUDA long-context decode: cliff measured (58→20.3 tok/s @8641), split-KV ported (31.9 tok/s @8629 = 1.66× recovered vs nosplit, byte-identical). **Also fixed latent combine-kernel numerator bug (CODEMAP gotcha 15) that had corrupted CudaQwen2 ≥4096 decode since M31** — maintainer-confirmed live degeneration pre-fix, identical post-fix
- [x] MoE CUDA split-KV: cliff measured (108→10.2 @8641), ported 2026-12-27 (29.4 vs 9.7 tok/s @8701 interleaved, byte-identical incl. threshold crossing at 4096 mid-generation)
- [x] MTP graph-captured draft steps MEASURED 2026-12-27: +0.1% (null — round cost is DRAM floor: 834MB draft-head reads + verify weights; graphs only remove enqueue sliver). MTP stays default-off both backends (0.85–0.90× nospec CUDA). Transparency pre-accepted in principle for any future enable (moot today).
- [x] GDN scan fast variants DECIDED 2026-12-27 (delegated): keep bit-exact mode 3 as only default; fast modes stay env-selectable research options (`SQUEEZE_GDN_VEC=1/2/4`) — exactness is the engine's core promise
- [x] SqrtSoftplus logf port DROPPED 2026-12-27 by research (next-models-research/REPORT.md): only DeepSeek-V4-class giants (284B+) use gating=4 — no small checkpoint exists, nothing fits this box. CPU implementation remains (already correct).
- [x] try_capture_graph dedup DONE 2026-12-27 (one shared helper in cuda_common; ~20-line take-out/put-back wrappers remain ×3 by borrow necessity; greedy byte-identical incl. capture+replay)
- [x] inspect support column DONE 2026-12-27 (shared TypeSupport table from dispatch arms; additive section + UNSUPPORTED warning; all 7 on-disk files fully supported)
- [x] Polish pass DONE 2026-12-27: full sweep over all 7 on-disk GGUFs (CPU≡CUDA greedy32: identical on 1.7B/gemma-2/qwen35-0.8b/moe-Franken; coherent mid-generation divergences on 0.5B/gemma-3/2B-MTP — numerics class, see debt bullet), server smokes ×4 families (health+completions ✓ all; chat ✓ qwen2 only — gemma3/qwen35/Franken templates hit documented mini-Jinja gaps, loud errors), ignored GPU parity run (2 of 4 silently skip on missing /tmp fixtures — debt bullet below), env-prototype inventory dispositioned keep-with-reason (zero removals), README/CODEMAP/STATUS factual refresh. Evidence: `../test-fixtures/polish-sweep/` (sweep.py/.json/.log, micro-prototypes.md). All lines below are closed (user-side suspend/resume item MOOT since the 2026-12-29 unlock-off verdict)
- [x] User-side suspend/resume unlock test: MOOT since 2026-12-29 — unlock left OFF permanently (ceiling A/B verdict, Hardware-gated bullet); owed again only if re-enabled

Explicitly NOT base blockers (trigger-gated by decision/hardware): shared-GEMM token batching, TurboQuant implementation, expert-streaming throughput on very large MoE files (16 GiB host), multimodal expansion beyond landed towers, PGO/BOLT (kernel-freeze), async SSD-KV prefetch.

## Audit-2 merge (2026-12-24, from ../audit2-research/REPORT.md)

Broad field audit (571 lines) of implemented + planned systems.
Ranked top findings for THIS hardware:
1. **FA2-style query-blocked prefill attention** — biggest remaining
   lever; long-prompt TTFT 1.3-2× at ≥2K tokens (prefill attn dominates
   there; squeeze 749→307 tok/s from 541→2161 tokens today).
2. **CUDA graphs feasible** (+3-8% decode): device token/pos buffers +
   bucketed capture; cudarc API verified. Do after AOT.
3. **ldmatrix/cp.async MMA staging** — prefill at ~18% of tensor peak;
   2-3× GEMM headroom.
4. **MTP-head speculation** — only lever beating bytes/token roofline;
   vendored llama.cpp now has MTP in-tree. Fit-in-4GiB gates it.
5. CPU Q4_K tiled path (row 6 above). 6. Q4_0 KV flag ≥32K. 7. AOT cubin
   vs NVRTC. 8. Split decode/prefill CPU pools (4 vs 12 threads).
9. THP madvise (~2%, measure dTLB first). 10. Extensibility refactors
   R1-R4 BEFORE next arch (below).

Multimodal (not planned, now sketched): nothing exists today. Field
pattern (llama.cpp mtmd): separate mmproj GGUF; recommended squeeze
shape = vision encoder on CPU + projector/LLM on GPU, Gemma-3 before
Qwen-VL (no M-RoPE), needs Decoder v2 embedding hooks + image codec.
Looped/recurrent-depth transformers (not planned): no GGUF checkpoints
exist; KV-per-loop + depth-conditional prefix reuse + device-side exit
break current contracts; only small cores (≤~500M Q4) fit L2-looping
economics here. Design hooks only (R5), build nothing yet.

Extensibility verdict (audit2 §5, maintainer-concurred): quant-by-type
dispatch + generic config + Decoder trait are genuinely arch-agnostic,
BUT arch/qwen2.rs ≈ arch/cuda_qwen2.rs duplicate forwards are the main
tax (every arch = 2 implementations + parity pair), ArchConfig assumes
llama-dense geometry (head_dim derived, swa bool vs per-layer kind),
Decoder is token-only. Refactors before next arch: R1 layer_kinds enum
+ per-layer rope bases, R2 explicit head_dim/key_length overrides,
R3 single LayerTensors::resolve shared by both backends, R4 arch
factory in arch/mod.rs + collapse duplicated CLI generate loops.
R5 Decoder v2 (embeddings/state hooks) before vision/GDN; R6 quant
registry incremental; R7 tokenizer split + qwen35 \\p{M} fix.

Rejected for this hardware (audit2 §6, rationale there): continuous
batching/PagedAttention, disaggregated prefill/decode, FA3/WGMMA/TMA,
native FP8/FP4 tensor paths, persistent megakernels, activation
sparsity, SSD KV tiering now, TurboQuant now (measured no-go vs windowed-K7),
AWQ/GPTQ format pivot, EAGLE tree speculation, early-exit/Jacobi for
dense checkpoints, prompt compression, iGPU tier, PGO/BOLT now.
