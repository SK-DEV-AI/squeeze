# squeeze CODEMAP — read this first after compaction

## PROJECT CHARTER (persistent — read before any work, survives compaction)

**squeeze = the most optimised LLM inference engine for THIS specific box**
(Acer A715-76G: i5-12450H AVX2/VNNI no AVX-512/AMX, RTX 2050 GA107 SM86
4 GiB/55W, DDR4 8 GiB single-channel now → 16 GiB dual-channel later).
Use EVERY bit of the hardware the user paid for: every core (incl. E-cores
when they help), every bandwidth byte, every tensor-core flop, lowest
memory everywhere, fastest startup, fewest allocations, smallest binary,
least power draw, least waste — optimise EVERYTHING, not only speed/memory.
This is NOT a generic
portable engine and must never drift into one — hardware-specific wins
beat portability every time. Research the field broadly (web first)
before implementing, verify against primary sources + measurements on
this box, take the best-fitting approach (not the first found, not
llama.cpp-by-default). Test matrix: 0.5B = correctness only; perf claims
need 1.7B / long-context runs. No half-finished work: every limitation
goes in STATUS.md's debt ledger with a trigger. Agents: reuse for
related follow-ups (context is an asset), fresh only for unrelated
work; always brief them with this charter + CODEMAP gotchas + the
research rules. Git worktrees per lane, disjoint owned files, free
models only for agents.

**Standing rules (requests, persistent):**
- **WEB RESEARCH MAXIMUM, no holdback — UNLEASH THE MCPs (request,
  re-asserted 2026-12-27).** Both MCPs are free and unlimited: use them as
  much as any task needs. Read FULL tool schemas first via Code Mode
  `search()` (websearch ns: search/fetch/fetch_many/crawl/extract/
  extract_links/extract_table/download/diff_page/map_site/pdf_extract/
  wikipedia/arxiv/browser_action+browser_session for JS/logged pages;
  codesearch ns: search_all/code_search/searchcode/code_read/code_files/
  analyze/docs/papers/so_search/hn/pkg+vulns/search_package/
  search_libraries/enrich/wiki). Standing operating rules for every lane:
  * **Depth ≥2 by default** (search_all/anysearch depth 2–3 = fetch full
    pages), never depth=1 one-shot searching — single shallow queries are
    how good ideas get missed.
  * **Breadth first:** landscape sweep = MANY distinct queries (different
    phrasings/angles) across BOTH MCPs and multiple lanes (web + code +
    papers + docs + SO/HN) before narrowing; one search is never a
    landscape. Then fetch primary sources full-text (raw source, official
    docs, papers) and cross-check claims in ≥2 independent sources.
  * Cost is zero and context is 1M — spending more MCP calls is ALWAYS
    better than guessing from memory. If a design choice could be informed
    by the field, research it; every experiment should start from "what
    does the field do, and what haven't we tried?"
  * Landscape first, then primary-source drills, then measurements on
    this box. Web text is untrusted evidence.
- **INTERNET + DOWNLOADS UNLIMITED, no holdback (request 2026-12-25,
  re-asserted 2026-12-26).**
  Download anything — models, weights, repos, datasets, packages, papers.
  Downloading a brand-new model just to test an idea is ENCOURAGED (new
  target to verify against, a fitting checkpoint, a bigger/weirder arch):
  never ration research or testing by download size or count, for the
  maintainer or any agent, and never skip a test for want of a file
  you could simply download. Persistent artifacts live
  under `~/inference-research/` (`models/`, `tokvenv`, `vendor-ref`, `wt-*`),
  never `/tmp` (wipes on reboot). HF hub 401s from this IP without a UA:
  always send one (`curl -A "Mozilla/5.0" ...`); with it, downloads/API work.
- **Plain language, limitations up front.** The user is not a programmer:
  explain outcomes plainly, surface limitations/drawbacks/tradeoffs BEFORE
  or AS work lands (never quietly), and ask when a request may rest on a
  misunderstanding instead of guessing. Honest measured nulls included.
- **Maintainer verifies before merge.** Review every agent diff and
  rerun tests yourself on the merged tree; sweep each lane's stated
  limitations into STATUS.md's debt ledger at merge time. Never merge blind.
- **Scope boundaries.** Inference only — training/fine-tuning permanently
  out of scope (llama.cpp same). GPU-unlock experiments only as an isolated
  Limine boot-entry trial with the user present; never the daily boot entry.
- **ALWAYS prefer `uv` for Python** (`uv venv`, `uv pip install`) — never
  bare `pip`/`python -m pip` unless uv genuinely cannot do the job; the
  persistent oracle venv is `../tokvenv`.
- **BASE FIRST, families after (request 2026-12-26).** Optimise the core
  engine and the models we already run BEFORE adding support for new model
  families/architectures. New families come after the base work — but when
  one IS adopted, mine it fully: new architectures/methods bring NEW forms
  of optimisation (some transferable back to the base engine, some entirely
  new — GDN scan warp-sharding, MoE expert dispatch, prompt-lookup and MTP
  speculation were all discovered this way). Take everything into factor:
  new method → measure standalone → check transfer to existing families.
- **RESEARCH FIRST, EXPERIMENT FREELY, NO COPY-PORTING AS DEFAULT (user
  order 2026-12-26).** Every lane — maintainer included — web-researches
  the field BEFORE choosing an approach (landscape sweep via websearch +
  codesearch MCPs, full schemas via `search()` first), then tries multiple
  approaches where the design is open and MEASURES on this box. Porting is
  only for correctness-matching math (HF/llama equations), and even there:
  derive from primary sources and cross-check at least two, never transcribe
  one blindly. **Research briefs state goal + constraints only — never
  enumerate types/methods/shortlists** (request 2026-12-27; a shortlist
  in a brief becomes the answer). If examples are unavoidable, add: "a
  starting point, not the limit — find what else exists and say what the
  list missed." Applies to every lane brief, maintainer included.
  Optimization design (kernels, staging, tiling, algorithms)
  is ours to invent/prototype — a measured null from a real experiment is a
  successful lane outcome; a copied "win" nobody measured here is not.
  Every agent brief must state this mandate explicitly; briefs give
  goal+constraints+owned files, not a prescribed method (bounded freedom).
- **Everything is experimental.** No restrictive box-thinking: try new
  combinations, novel algorithms, wild ideas — then measure. Prefer the
  best-fitting approach for THIS hardware over generic ports or copying
  any single upstream (llama.cpp included) by default. A measured null
  result honestly reported beats a forced feature.
- **Test matrix awareness:** small models (0.5B, tiny synthetics) prove
  CORRECTNESS only; performance conclusions require the 1.7B and/or
  long-context runs. Never drop an optimisation because it doesn't shine
  on a small model — check relevance at the right scale first.
- **No half-finished work:** every limitation goes to STATUS.md debt
  ledger with a trigger; agent limitation sections get swept in by
  the maintainer at merge time.
- **Agent reuse:** related follow-ups go to the session that did the
  original work (context is an asset — tell it what changed, let it
  re-read); fresh sessions only for unrelated work, briefed with this
  charter + gotcha ledger pointer (efficiently, not exhaustively).
- **READ ALL DOCS FIRST — mandatory, every launch and every resume
  (request 2026-12-26).** EVERY agent brief AND every follow-up /
  resume message MUST instruct the agent to read the full project docs
  before doing any work: this CODEMAP file whole, STATUS.md whole,
  README.md whole, plus every spec/report/doc the task touches (whole
  files, not excerpts — grep+skim is not reading). The maintainer checks
  the lane actually read them (its report should cite doc sections); a
  lane that starts coding before reading gets stopped and sent back.

Re-entry order: **this file → CONTINUATION.md (continuation ledger: what is built, opt-in, unbuilt, measured-rejected, blocked, or impossible; in-flight lanes and execution order) → STATUS.md (audit) → README.md (milestone log) →
EXPERIMENTS.md (measured nulls + default-off inventory) → OPTIMIZATIONS.md
(per-optimization × per-family transfer matrix; new-family lanes must
disposition their column before merge)** →
the specific source file(s) whole. Landscape/research: `../REPORT.md`,
`../deep-opt-research/REPORT.md`, `../model-lab-digest.md`, `UNLOCKS-EVAL.md`.

## Publishing (public snapshot repo)

GitHub `SK-DEV-AI/squeeze` carries **full history** (decision
2026-12-30, superseding the single-commit-snapshot era): root = the last
snapshot commit (`ab6eb34`), a merge commit joined the full local history
on top, tree identical to local `main`. To publish new work: clone/fetch
in a temp dir, fast-forward merge/fetch local `main`, `git push origin
main` (normal ff push; the local repo's `origin` remote points at the same
URL but local `main` upstream tracking stays unset by design — publish via
the temp clone to keep the two histories' merge explicit). Secret scan
before first full-history push was clean (251 commits, 0 hits). README
banner is first-person experimental/single-machine — keep it.

## Commands (exact)

```sh
cd /home/sk/inference-research/engine
cargo test --release                                  # 139 pass + 2 integration; 28 ignored (GPU parity incl. kv-window KL tests + benches). Fixtures persisted under ../test-fixtures/ with loud asserts (silent-skip era fixed 2026-12-27; see STATUS debt ledger)
cargo test --release gpu_matches_cpu_logits -- --ignored --nocapture   # GPU parity (needs GPU+models)
cargo build --release                                 # target-cpu=native via .cargo/config.toml
./target/release/squeeze inspect <model.gguf>         # arch/tensors/tokenizer, parse ms
./target/release/squeeze run <model.gguf> 32 "prompt" # CPU greedy (stderr: loaded/prefill/decode/peak_rss)
SQUEEZE_CUDA=1 ./target/release/squeeze run <model.gguf> 32 "prompt"   # GPU path
./target/release/squeeze serve <model.gguf> --port 18099 --ctx 4096 [--cuda]
python3 bench/bench.py <model.gguf> 4                 # squeeze vs llama-bench table
SQUEEZE_THREADS=1..16 | SQUEEZE_DECODE_THREADS | SQUEEZE_PREFILL_THREADS | SQUEEZE_NO_SPEC=1 | SQUEEZE_DEBUG_LOGITS=1 | SQUEEZE_DEBUG_SPEC=1 | SQUEEZE_DEBUG_PROMPT=1
SQUEEZE_MMA_CFG=64x128(default)|128x64|128x128|64x64 | SQUEEZE_NO_MMA=1 (scalar tiled GEMM fallback)
SQUEEZE_NO_GRAPHS=1 | SQUEEZE_NO_SPLITKV=1 | SQUEEZE_CUDA=1 | SQUEEZE_GPU_LAYERS=k | SQUEEZE_NVRTC=1
SQUEEZE_MMA_BF16ACT=0 | SQUEEZE_MMA_SWIZZLE=8|16 | SQUEEZE_MMA_PERSIST | SQUEEZE_FA2_QB=32|48 | SQUEEZE_NO_FA2=1
SQUEEZE_GDN_VEC=0..4 (default 3 bit-exact) | SQUEEZE_MOE_GRAPHS=0(off)|1(force) | SQUEEZE_MOE_DEVROUTER=1 | SQUEEZE_MOE_PARITY=1
SQUEEZE_MTP_PROFILE=1 | SQUEEZE_MTP_GRAPH=1 | SQUEEZE_MTP_N=k | SQUEEZE_NO_DP4A_VERIFY=1 | SQUEEZE_Q35_SCAN2 / SQUEEZE_NO_Q35_SCAN2
SQUEEZE_REPACK=expanded | SQUEEZE_HUGEPAGE=1 (opt-in, measured null) | SQUEEZE_NO_GROUPED_MOE=1 | SQUEEZE_MAX_MODELS=k
SQUEEZE_KV_WINDOW=N (1=2048, min 512; windowed low-bit KV, qwen2 CUDA hd128/64, DEFAULT ON 2048/K7 since 2026-12-30, =0 escapes; graphs cover pre-window segment only) | SQUEEZE_KV_KBITS=7 (K7 cold tier default; 6 via =6) | SQUEEZE_KV_SPILL_GPU_ROWS=N (SSD cold-tier threshold; default 16384, 0=always spill) | SQUEEZE_KV_SPILL_PREFETCH=0 (escape async spill prefetch)
SQUEEZE_EMBED_F32=1 (exact f32 embed token loop) | SQUEEZE_EMBED_F32KV=1 (f32 KV with F32) | SQUEEZE_EMBED_Q8KV=1 (v1 Q8-KV embed) | SQUEEZE_EMBED_INT8ACT=1 | SQUEEZE_EMBED_TOKENLOOP=1 | SQUEEZE_EMBED_NO_EOS=1
SQUEEZE_MMPROJ=<path> (--image fallback) | SQUEEZE_NO_HUGEPAGE=1 (escape) | SQUEEZE_NO_NFKC=1 (SPM identity normalize) | SQUEEZE_PERSIST_BLOCKS=k
SQUEEZE_CPU_ATTN_PAR=0 (escape parallel CPU attention; default ON ≥512 pos) | SQUEEZE_CLI_PREFILL_CHUNK=<tokens> (CLI chunked-prefill override) | SQUEEZE_KV_DIRECT_ATTN=1 (window-prefill direct-kernel A/B escape) | SQUEEZE_Q35_GATED_BF16=1 (opt-in qwen35 gated-norm fusion) | SQUEEZE_CLOCK_LOCK_SM=<MHz> + SQUEEZE_CLOCK_LOCK_HELPER=<path> (opt-in NVML clock lock; helper also reads SQUEEZE_CLOCK_LOCK_ALLOW=1 internally)
debug/test-only: SQUEEZE_REPACK_DEBUG=1 | SQUEEZE_VISION_PROFILE=1 | SQUEEZE_VISION_DEBUG=1 | SQUEEZE_VISION_DUMP[_STAGES|_LAYERS]=<dir> | SQUEEZE_VISION_GELU_TABLE=1 (table GELU; default exact formula) | SQUEEZE_KVWIN_SKIP_CPU=1 (kv-window KL test)
```

Models on disk (`../models/`, 22 GGUF/legacy files): qwen2.5-0.5b-instruct-q4_k_m (469 MB) + q8_0,
qwen3-1.7b-q4_k_m (1.1 GB), gemma-3-1b-it-q4_k_m (769 MB, ggml-org),
gemma-3-4b-it-Q4_K_M + mmproj-f16, gemma-2-2b-it-q4_k_m (bartowski),
gemma-4-E2B-it-Q4_0 (2.84 GB) + mmproj-gemma-4-E2B-it-Q8_0, gemma-4-E4B-it-Q4_0 (4.59 GB),
qwen3.5-0.8b-q4_0 (537 MB, ggml-org), qwen3.5-2b-mtp-q4_k_m (1.3 GB),
qwen3moe-4x0.6b-q4_k_m (877 MB, Franken-MoE),
Llama-3.2-1B-Instruct-Q4_K_M (+ unsloth duplicate), Llama-3.2-3B-Instruct-Q4_K_M,
SmolLM3-Q4_K_M, Phi-4-mini-instruct-Q4_K_M,
Qwen3-Embedding-0.6B-Q8_0, Qwen3-Reranker-0.6B-Q8_0, nomic-embed-text-v1.5.Q8_0.
llama.cpp reference: `../vendor-ref/llama.cpp/build/bin/{llama-cli,llama-server,llama-bench}`
(CPU-only build). Python oracle venv (persistent): `../tokvenv/bin/python`
(tokenizers + gguf + jinja2 + sentencepiece + protobuf, via uv);
HF tokenizer json: `../qwen-tokenizer.json`.

## File map (src/)

| File | Owns | Key entry points |
|---|---|---|
| `lib.rs` | module list | — |
| `main.rs` | CLI dispatch (arch via `arch::make_decoder`); CPU `run` + CUDA `run_generate_cuda` | `real_main`, `run_generate`, `inspect`, `dequant` (dumps full row), `config`, `tokenize` |
| `gguf.rs` | mmap GGUF v2/v3 parser | `Model::open`, `type_block(ty)->(elems,bytes,name)`, `get_str/get_u64/get_bool`, `string_array`, `i32_array`, `tensor_bytes` |
| `quant.rs` | CPU dequant + matvec/matmat + Workspace | `dequant_row`, `matvec` (parallel via pool), `matvec_scalar`, `matmat`, `matmat_inner`, `Workspace{scratch,aq,ascales,deq,aq_all,ascales_all,tile_i8,tile_scales}`, `f16_to_f32`, `f32_to_f16_bits`, `quantize_q8_0_block`, `unpack_row_i8`, `unpack_q6k_row` |
| `arch/qwen2.rs` | CPU dense forward (qwen2/qwen3/llama + smollm3 fork: interleaved rope + NoPE skip) | `Qwen2::new`, `forward_token`, `forward_prompt` (last logits), `forward_prompt_inner(all)`, `forward_prompt_all`, `rmsnorm_into`, `qk_norm_inplace`, `softmax` |
| `arch/qwen3moe.rs` | CPU MoE forward (qwen3moe: router + on-demand mmap experts, shared expert, dense-layer fallback) | `Qwen3Moe::new`, `forward_token`, `forward_prompt[_all]`, shared `moe_route` |
| `arch/cuda_qwen2.rs` | CUDA dense forward (embeds `CudaCommon`) | `CudaQwen2::new`, `forward_token` (graphs + split-KV), `forward_prompt_cuda[_all]`, `HybridQwen2` (U4 split) |
| `arch/cuda_gemma.rs` | CUDA gemma2/gemma3 forward (embeds `CudaCommon`) | `CudaGemma::new`, `forward_token` (graphs), `forward_prompt_cuda[_all]`, softcap paths |
| `arch/cuda_qwen35.rs` | CUDA Qwen3.5 hybrid GDN forward (embeds `CudaCommon`) | `CudaQwen35::new`, `forward_token` (graphs + split-KV), `forward_prompt_cuda[_all]`, MTP draft/verify hooks |
| `arch/cuda_qwen3moe.rs` | CUDA qwen3moe forward (embeds `CudaCommon`) | `CudaQwen3Moe::new`, `forward_token` (device router + graphs default-on + split-KV), grouped-by-expert prefill (`moe_grouped_ffn`) |
| `arch/gemma4.rs` | CPU gemma4 forward (text-only; per-layer-type hd, shared-KV, PLE, batched prefill bitwise vs token loop) | `Gemma4::new`, `forward_token`, `forward_prompt[_all]` |
| `arch/cuda_gemma4.rs` | CUDA gemma4 forward (embeds `CudaCommon`; hd512 FA2-512/split-512 + graph bypass) | `CudaGemma4::new`, `forward_token`, `forward_prompt_cuda[_all]` |
| `arch/phi3.rs` + `arch/cuda_phi3.rs` | Phi-3/Phi-4-mini forward CPU+CUDA (fused qkv/gate-up, partial rope, longrope short/long factors) | `Phi3::new`, `CudaPhi3::new`, `forward_token`, `forward_prompt[_all]` |
| `arch/gemma4vision.rs` | Gemma4 vision tower CPU (dyn-res bicubic preprocessing, ClippableLinear projector; text tower may be CUDA via embd-override hook) | `Gemma4VisionTower::new`, `encode_image`, `expand_gemma4_spans` |
| `arch/embed.rs` | CPU embeddings/reranker trunk (pooling from GGUF; f32-KV batched default) | `Embedder`, `embed`, `rerank` paths in server/CLI |
| `arch/multimodal.rs` | Gemma3-4B vision tower CPU (+ CUDA embd override hook in cuda_gemma) | `VisionTower::encode_image`, `Decoder::forward_prompt_embd` seam |
| `arch/kernels/*.cu` (+ generated `arch/cuda_kernels.cu`) | SM86 kernels, split sections amalgamated by `build.rs` into the generated (gitignored) `arch/cuda_kernels.cu` — edit sections, never the amalgamation. Sections: `common.cuh` (dequant_elem), `dequant-gemv.cu`, `gemm.cu`, `attn.cu`, `window.cu`, `gdn.cu`, `moe.cu`, `gemma4.cu`, `graph.cu`, `gemv-smallt.cu` | `gemv_kernel` (scalar dequant), `gemv_int8_kernel` (dp4a q8/q5/q4), `gemv_q6k_int8_kernel` + `gemv_q4k_int8_kernel` (word-trick unpack), `quantize_q8[_batched]_kernel`, `rmsnorm[_batched]_kernel`, `rope[_batched]_kernel`, `attn[_batched]_kernel_q8` (online softmax, direct) + `attn_kernel_q8s128` (shared-staged, decode only), `attn_fa2_*` + `attn_split_*` (+combine), `silu_mul_kernel`, `copy_dequant_kernel`, `copy_rows_dequant_kernel`, `qknorm_kernel`, `gemm_tiled_kernel` (scalar FMA fallback), `gemm_mma_impl<BM,BN,WM,WN>` + wrappers (bf16 `mma.sync` m16n8k16), `q35_*` GDN, `moe_*` router/grouped, `kv_demote_*`/`attn_split_lo*` windowed-KV |
| `arch/mod.rs` | arch registry + `Decoder` trait + `Backend`/`make_decoder` factory (single dispatch point for CLI+server) | adding an arch = CPU module + CUDA module + Decoder impl in server.rs + ONE match arm here (see ARCH-REFACTOR-REPORT.md checklist) |
| `arch/cuda_common.rs` | shared CUDA host layer: stream/module/fns/tensors upload, GraphHandle + `capture_graph` helper (per-arch `try_capture_graph` wrappers remain), gemv/gemm_batched(+bf16)/bias/rmsnorm/qknorm launchers, ONE bf16act gate | `CudaCommon::new(...)`, `launch!` macro; adopted by all five CUDA arch modules |
| `config.rs` | ArchConfig from `{arch}.*` metadata | `ArchConfig::from_model`, `head_dim()`, `is_swa/layer_window/rope_base_for`, `resolve_swa_pattern` (GGUF pattern > HF qwen2/3 default i>=28), `RopeScaling` (linear/yarn/llama3/longrope-tensors), `rope_freq_divisors`, `rope_interleaved`, `is_no_rope_layer` |
| `tokenizer.rs` | BPE (gpt2/qwen2/llama3/gpt4o pre-types; `smaug-bpe`→llama3; qwen35 aliased to qwen2) + SPM (`llama` GGUF) | `Tokenizer::from_model` (borrowed slices into mmap), `encode`/`encode_spm`/`spm_bpe`, `decode`/`decode_spm`/`decode_seq`, `pretokenize`, `qwen2_pretokenize`, `llama3_pretokenize`, `gpt4o_pretokenize` |
| `sample.rs` | Sampler (greedy/temp/top-k/top-p/repeat-penalty + presence/frequency, xorshift RNG) | `Sampler::new(temp,top_k,top_p,seed,repeat_penalty)`, `set_penalties(presence,frequency)`, `sample`, `sample_penalized`, `argmax` |
| `json.rs` | minimal JSON parse/stringify/escape | `parse`, `stringify`, `escape` |
| `chat.rs` | mini-Jinja chat-template renderer | `render`, `build_context`, `Message`, `Val`, `Env::set_attr_path` (namespace semantics) |
| `safetensors.rs` | HF safetensors dir → GGUF converter (`squeeze convert`) | `convert_dir`, SPM `.model` protobuf extraction (pieces/scores/types) |
| `spec.rs` | prompt-lookup drafting + JSON-span guard | `prompt_lookup_draft(seq,pending,max)`, `in_json_span` |
| `pool.rs` | persistent worker pool + affinity | `pool()`, `Pool::submit`, `thread_count()`, `preferred_cpus()`, `Job::{MatVec,MatMat}` |
| `server.rs` | HTTP OpenAI server (multi-model) | `Decoder` trait, `generate` (prefix reuse + spec, sink->bool for disconnect abort), `Registry::get_or_load` (lazy + LRU), `run(paths,port,ctx,cuda)`, `load_model` |
| `bench/bench.py` | squeeze vs llama-bench harness | — |

## Data-layout invariants (get these wrong = garbage output)

- **GGUF dims are ggml order**: `dims[0]` = contiguous cols (input dim),
  `dims[1]` = rows. Matvec: `rows=dims[1], cols=dims[0]`, row-major bytes.
- **CPU KV**: Q8_0 codes `[layer][pos][kv_dim]` i8 + per-32 f16 scales
  `[layer][pos][kv_dim/32]`. **CUDA KV**: same layout, f32 scales (separate
  backend state; never mix). Server keeps `history` (logical ids) and
  `history_kv_len` (ids actually in KV) — capped prefix reuse depends on it.
- **SWA**: per-layer pattern resolved in `config.rs` (GGUF pattern array >
  HF qwen2/3 default layers>=28; window by key presence). Attention clamps
  start to `pos+1-window` (HF mask `kv > q-window`); KV storage stays full-cap
  (no ring buffer). SWA layers may use `{arch}.rope.freq_base_swa`.
- **Quant scales are per-32-block** for q8_0/q5_0/q4_0 (d per block, not per
  row); Q6_K scales per-16 + block d; Q4_K scales/mins per-32-group of 256.
- **Q5_0/Q5_1 high bit**: element *i* ↔ qh bit *i* (quantize/gguf-py layout).
  ggml's scalar `dequantize_row_q5_0` reads bit *j+12* for element *j+16* —
  inconsistent with its own quantize; do not copy it (we fixed ours).
- **Qwen3+**: per-head QK-norm (`attn_q_norm`/`attn_k_norm`, f32 [head_dim])
  after QKV bias, before RoPE. SWA handled per invariant above.

## Gotcha ledger (paid for already — don't re-learn)

1. `CudaSlice::clone()` = **deep device copy**; kernel outputs written to
   clones are discarded. Pass `&slice` references only.
2. cudarc 0.19.10 build script rejects CUDA 13.5 → pin `cuda-13040` feature
   (dynamic loading makes it work on the 13.5 toolkit).
3. NVRTC include path: kernels.cu must be self-contained (typedefs, no
   `<cstdint>` — host headers aren't on NVRTC's search path here).
4. Matvec chunk byte-offset scales by **256 elements/chunk** (not chunk index).
5. CPU pools are phase-aware: ONE pool sized max(decode,prefill), per-batch
   parked-worker limits (defaults measured 12 decode / 12 prefill on this
   box, 1.7B). (Historical note: "0.5B ~5% slower at 12t than 4t" did NOT
   reproduce in the 2026-12-27 thread-defaults sweep — warm t4 paired
   0.98 vs t12 on 0.5B; flat 12/12 stands. `SQUEEZE_THREADS`,
   `_DECODE_THREADS`, `_PREFILL_THREADS` envs still override.)
6. Verify ISA in the binary (`objdump | grep vpdpbusd`), not in config files.
7. `/tmp` wipes on reboot — persistent artifacts live under
   `~/inference-research/` (tokvenv, vendor-ref, models). `perf` needs the
   unstripped+debug build: `CARGO_TARGET_DIR=/tmp/opencode/tgt-dbg CARGO_PROFILE_RELEASE_STRIP=false CARGO_PROFILE_RELEASE_DEBUG=true`.
8. **Q6_K blocks are 210 B — not 4-byte aligned** for odd block256: never cast
   weight pointers to `uint32_t*` there (misaligned-address fault). Assemble
   words from bytes. Q4_K (144 B) and Q5_K staging word loads are aligned.
9. Shared-memory tiles with stride 32 silently serialise (all banks == cc):
   pad strides (33 floats in scalar tiled GEMM; 17 bf16-pairs in MMA tiles).
10. Block-reduce helpers that reuse one shared slot must `__syncthreads()` at
    entry — back-to-back max→sum reduces race on the shared slot otherwise.
11. Measured tensor ceilings on this RTX 2050 (register-bound microbench):
    FMA 6.13, MMA FP16 = MMA BF16 = 12.86 TFLOPS (half-rate locked). The
    gpu-unlock trial (when authorised) is judged against doubling BF16/FP16.
    `mma.sync` m16n8k16 fragment mapping in `cuda_kernels.cu` was verified
    empirically (standalone test vs CPU matmul, 0/128 mismatches).
12. Q8 KV scales are per-32 over the FLATTENED kv row. For head_dim%32!=0 a
    head spans partial scale blocks — attention must index scales by
    absolute element idx/32 (CPU `kv_dot`/`kv_accum` fast-path only when
    hd%32==0; CUDA staged kernel is hd=128-template only). Found via tiny
    llama (hd=16) test; hd=64/128 models unaffected.
13. llama-cli wraps prompts in a default chat template even for raw `-p`
    prompts (62 tokens for "Hello world" on tiny-llama) — for engine
    comparisons use our server, a python reference, or the raw completion
    path, never bare llama-cli output; a GGUF with NO chat template makes
    llama-cli die with `unordered_map::at` in conversation mode. HF hub
    401s from this IP WITHOUT a UA header; with `-A "Mozilla/5.0"` downloads
    and the API work (ggml-org/bartowski mirrors used for gemma-2).
14. CUDA `dequant_elem` case 13 (Q5_K) indexed the qh bit-plane as
    `group*32 + (local&31)` — qh is ONE 32-byte array; element e takes bit
    e/32 of byte e%32 (CPU `dequant_q5_k` rotating masks are the truth).
    Survived M21's "exact vs gguf-py" check (likely only sampled early
    elements) and every parity test (no Q5_K tensors in the 1.7B file);
    caught 2026-12-26 when Qwen3.5-2B CUDA degenerated (ssm_out is Q5_K)
    while CPU was coherent. Lesson: verify dequant cases over ALL 256
    elements of a block, and know which types your parity files exercise.
15. **Split-KV combine kernel weighted numerators by `part_l` twice**
    (latent since M31, lived in `attn_split_combine_kernel`): outputs were
    distorted at ≥4096 ctx on the CudaQwen2 path — yet M31's "text-identical"
    checks PASSED because its prompts were highly repetitive (argmax robust
    to per-head scaling). Found 2026-12-27 only when the Qwen35 port's
    kernel-vs-staged unit test compared values, and confirmed live with a
    demanding prompt (split output degenerated, no-split correct).
    **Lesson: text-identical on easy prompts ≠ correct.** New kernels that
    merge/reweight partials need a value-level reference test (vs the
    single-block kernel) across split counts, not just greedy spot checks.
16. **ggml `GELU` ≠ `GELU_ERF`** (audit3 H1, 2026-12-29): ggml's
    `GGML_UNARY_OP_GELU` is the *tanh approximation* (vec.h `ggml_gelu_f32`);
    exact-erf is the separate `GGML_UNARY_OP_GELU_ERF`. Gemma2/3/4 in
    llama.cpp + HF (`gelu_pytorch_tanh`) all use tanh. We shipped erf for
    Gemma FFN/PLE for weeks — greedy parity passed (both backends shared
    the wrong formula), values off ~1e-3 rel. Fixed to tanh everywhere
    (CPU+CUDA); gemma3-1b CUDA greedy then matched llama.cpp 24/24 where
    erf diverged ~tok10. Lesson: API names that *look* like the math
    ("gelu" = exact in most libraries) lie here — read the kernel body.
17. **Per-session watermarks in CUDA modules must reset on new sequences**
    (audit3 H1, 2026-12-29): the server reuses one decoder instance per
    model across prompts (`server.rs` Registry + LCP prefix reuse), and
    `CudaQwen2` has no `reset_state`. The windowed-KV demote watermark
    (`kv_demoted`, env-gated) therefore goes stale across sessions: a new
    shorter prompt reads the previous session's packed cold KV for
    positions ≥ LCP. Rule for any new watermark/state in a CUDA module:
    reset it when `forward_prompt` starts at `start_pos < watermark`
    (demote is idempotent, so re-demotion from fresh Q8 rows is safe).
    Resolution (2026-12-30): the ring-KV guard in `CudaQwen2` errors loudly
    on position rewind under ring KV (cuda_qwen2.rs ring guard) instead of
    silently reading stale cold KV — `SQUEEZE_KV_WINDOW=0` escapes. Keep
    the reset rule for any new per-session watermark state.
18. **New tensor types land in three places together** (audit3 M1):
    `gguf::type_support` + `quant::dequant_row` (CPU) + `dequant_elem`
    cases (CUDA), in the same change. `validate_cuda_tensor_types`
    (cuda_common, F2) refuses CUDA uploads of unsupported types loudly;
    `dequant_elem`'s default→0.0f is unreachable defense-in-depth only —
    never rely on it.
19. **Kernel geometry bounds belong in config validation** (audit3 M2):
    fixed-size kernel assumptions (q35 conv taps ≤8, scan dv ≤128 at
    block=128, FA2/split hd templates) are enforced in `gdn_geometry` /
    dispatch guards, not inside kernels. A kernel that silently drops
    rows/dims beyond its template is a bug farm — bound it at load.

## Backend selection

- CLI `run`: CPU default; `SQUEEZE_CUDA=1` → CUDA (token-by-token prompt via
  batched prefill, decode via forward_token).
- Server: `--cuda` flag or `SQUEEZE_CUDA=1`; env `SQUEEZE_NO_SPEC=1` disables
  prompt-lookup; speculation only at temperature 0.
- CPU threads: phase-aware pool — `SQUEEZE_THREADS` sets both phases;
  `_DECODE_THREADS`/`_PREFILL_THREADS` override per phase (defaults 12/12
  measured; P-first pinning derived from sched_getaffinity + sysfs, never
  hardcoded). Hybrid split: `SQUEEZE_GPU_LAYERS=k` = first k layers CPU,
  rest GPU (qwen-family, eager).

## Performance snapshot (2026-12-27 polish sweep, this box; `../test-fixtures/polish-sweep/`)

Headline numbers measured 2026-12-27 (32-tok greedy decode, 541-tok prefill;
full per-model table + logs in `../test-fixtures/polish-sweep/sweep.json`):

| Model | CPU decode | CPU prefill@541 | CUDA decode | CUDA prefill@541 | CPU≡CUDA greedy32 |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 42.7 | 91.0 | 183.6 | 2344.7 | ✗ diverges ~tok15 (coherent) |
| Qwen3-1.7B | 9.8 | 29.0 | 82.3 | 1453.5 | ✓ identical |
| Gemma-3-1B | 15.8 | 61.6 | 95.4 | 2756.2 | ✗ diverges ~tok20 (known) |
| Gemma-2-2B | 8.8 | 14.3 | 25.8 | 1096.2 | ✓ identical |
| Qwen3.5-0.8B | 24.6 | 69.0 | 140.5 | 2809.3 | ✓ identical |
| Qwen3.5-2B-MTP | 9.3 | 34.0 | 57.2 | 830.6 | ✗ diverges ~tok30 (coherent) |
| Qwen3MoE-4×0.6B | 20.5 | 22.5 | 124.0 | 405.2 | ✓ identical (this prompt/len) |

Long-context decode (split-KV, post combine-fix): Qwen3-1.7B @8701 tok
26.2 tok/s (vs 9.3 unsplit); Franken-MoE @8701 29.4 (vs 9.7). Historical
2026-12-24 rows retained in git history; llama.cpp refs: CPU tg128
~37-46 (0.5B, archive), GPU 1.7B tg 88.6 roofline (archive R13).
