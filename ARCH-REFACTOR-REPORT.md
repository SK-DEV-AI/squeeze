# Architecture-hardening refactor — lane report (feat/arch-refactor, base a82c97a)

Behavior-identical refactor: shared CUDA host helpers, single arch factory,
qwen35 geometry-validation dedup. No numerics/behavior change on any tested
path (evidence below). `cuda_kernels.cu` and `cuda_qwen3moe.rs` untouched;
forbidden CPU arch files untouched.

## Research basis (web, before coding)

- llama.cpp (primary source, vendored at `../vendor-ref/llama.cpp/src/`):
  one factory `llama_model_create(llm_arch, params)` → `llama_model_mapping`
  switch returning the per-arch subclass (llama-model.cpp:428); arch enum +
  name registry in llama-arch.h/.cpp (`LLM_ARCH_NAMES`,
  `llm_arch_from_string`); per-arch `load_arch_hparams`/`load_arch_tensors`
  virtuals in src/models/models.h. Web corroboration: ollama#15898 +
  ggml-org discussion of model registration centralisation.
- mistral.rs: loader registry auto-detects arch/weights/template
  (github.com/EricLBuehler/mistral.rs README/CLAUDE.md via web search).
- Adaptation to squeeze constraints (not a copy): no enum/binary registry —
  `general.architecture` string stays the key; one `arch::make_decoder`
  factory + `Backend::{Cpu,Cuda}` resolved by callers (env quirks differ
  between CLI and server, see below); shared CUDA substrate is a
  `CudaCommon` struct embedded per arch module rather than inheritance.

## What changed

### (a) `src/arch/cuda_common.rs` (new, 362 lines)
`CudaCommon{stream, module, fns, tensors_dev, ty_cache, act_codes/scales,
act_bf16(+cap), eps, bf16x_tile}` + `load_kernel_module`, `new_stream`,
`load_fns`, `upload_tensors` (range-aware), `GraphHandle`,
`graphs_enabled_from_env`, `update_dev_state`, the single
`crate::launch!` macro, and methods `gemv`, `gemm_batched`,
`gemm_batched_bf16`, `bias`, `bias_batched`, `rmsnorm`, `qknorm`,
`add_inplace`, `ty_of`, `row_bytes`. Adopted by cuda_qwen2, cuda_gemma,
cuda_qwen35 (embed `common: CudaCommon`; arch-specific launches now read
`self.common.*`). `bf16act_enabled()` exists exactly once (free fn in
cuda_common). Per-arch bf16x tile preserved via the stored `bf16x_tile`:
qwen2 = env-selected (`bf16x_tile_from_env`), gemma/qwen35 = fixed shipped
64x128 (only kernel they load) — identical dispatch to before.
`gemm_batched_dp4a` stays in cuda_qwen35 (qwen35-only, bitwise-vs-token-loop
contract) but now launches through the shared macro/common.
Latent bug fixed by unification: cuda_qwen35's `bias_batched` omitted the
`ty` argument (kernel `add_bias_batched_kernel(dst,b,b_ty,n,total)`);
the shared form passes it. No current qwen35 file reaches it with a bias
tensor (hybrid layers carry no attn biases; output.bias absent), and all
spot checks below are byte-identical — flagged here because on a
hypothetical biased qwen35 file the old call was malformed.

### (b) Arch factory (`src/arch/mod.rs`)
`Decoder` trait moved server.rs → arch/mod.rs (impls stay in server.rs —
see judgment below). New `Backend` enum + `make_decoder(backend, model,
cfg, kv_cap, hybrid_split) -> Box<dyn Decoder>` + shared `gpu_layers_env()`.
main.rs: 9 `run_generate_*` functions (7 arch-specific loops + 2 inline)
→ 1 `run_generate` + 1 shared `generate_loop` over `dyn Decoder`, with the
historical CPU-vs-CUDA eos/max ordering preserved via `cpu_style`
(CPU prints the eos token then breaks; CUDA breaks before printing and
before the forward at max_tokens). Stderr labels and qwen2-only extras
(DEBUG_LOGITS dump, peak_rss) preserved via label/extras params.
server.rs `load_model`: 9-way if-chain → backend resolution + one
`make_decoder` call. Pre-existing resolution quirks preserved exactly and
documented at the call site: server `SQUEEZE_GPU_LAYERS=0` → CPU for
qwen2/moe but full CUDA for gemma/qwen35 (old branch order); CLI
`SQUEEZE_GPU_LAYERS=0`+CUDA → full CUDA; moe+hybrid-split → same loud
error string in both paths (now raised by the factory).

### (c) qwen35 geometry validation (`src/config.rs`, +189 lines)
`gdn_geometry(cfg)` (presence/degenerate/divisibility/dk==dv, called
pre-context exactly where the CUDA module checked before) and
`validate_qwen35_tensors(m,cfg,layers,mtp,vocab,geom)` (kv_dim%32, n_rot,
per-layer row/dim/type checks, MTP checks, slot assignment) — messages and
check order copied from the CUDA module verbatim; cuda_qwen35 now calls
both (−336 lines there). CPU `src/arch/qwen35.rs` still carries its own
copy: that file was FORBIDDEN this lane (parallel-lane ownership), so CPU
adoption is the follow-up (its messages differ slightly where it wraps
dequant loads; reconcile on adoption). The shared contract now exists
exactly once in config.rs.

### (d) Decoder impls — judgment: stay in server.rs
Moving impls into arch modules would require editing forbidden files
(qwen2.rs/gemma.rs/qwen35.rs/qwen3moe.rs own the CPU types) and gains
nothing: the trait + factory are the valuable seam, impls are thin
forwarders. Left in server.rs by design.

## Metrics

Lines (before → after): cuda_qwen2 1047→787, cuda_gemma 1014→790,
cuda_qwen35 1986→1650, cuda_common 0→362, arch/mod.rs 15→125,
config.rs 722→911, server.rs 873→835, main.rs 601→301.
Tracked diff: +1001/−1860 plus the new cuda_common.rs.
Dispatch sites: construction `::new` sites in main.rs+server.rs 18 → 2
(one `make_decoder` call each); arch-string→type mapping now 8 arms in
one function (4 CPU + 4 CUDA incl. hybrid) vs if-chains in 2 files.
No new warnings (27 pre-existing lib warnings unchanged in kind).

## Verification (behavior-identical bar)

- `cargo test --release`: 87 unit + 2 integration pass (7 ignored).
- Ignored GPU parity (`gpu_matches_cpu_logits`, 4 tests): pass
  (gemma/qwen35 tiny fixtures absent → their pre-existing skip path;
  qwen2 + moe real-file parity argmax-identical).
- Greedy byte-identical vs baseline binary built from base commit a82c97a
  in a separate worktree (48 tokens, "The capital of France is"):
  qwen3-1.7b CPU+CUDA, gemma-3-1b CPU+CUDA, qwen3.5-0.8b CPU+CUDA,
  qwen2.5-0.5b CPU+CUDA, qwen3moe CPU+CUDA (24 tok), hybrid
  SQUEEZE_GPU_LAYERS=12 — all BYTE-IDENTICAL (cmp). Outputs kept at
  `../refactor-check/{baseline,after}/`.
  (Note: baseline-vs-itself across backends still differs where it did
  before, e.g. gemma/qwen2.5 CPU≠CUDA greedy continuation — unchanged.)
- Prefill spot (qwen3-1.7b CUDA, ~600 tok prompt): 1473.8 → 1474.9 tok/s
  (noise). Server smoke: CPU qwen3-1.7b and CUDA qwen3.5-0.8b
  /v1/completions correct; moe hybrid-split error string preserved.

## Remaining duplication / follow-ups

1. `cuda_qwen3moe.rs` still hand-copies the helpers (parallel lane owns
   it). Adoption = embed `CudaCommon`, delete its gemv/gemm/bias/etc.
   copies — mind its differing gemv signature noted in the brief.
2. `try_capture_graph` remains per-arch in the 3 CUDA modules (~35 lines
   each): the launch closure mutably borrows the arch struct, conflicting
   with disjoint `&mut dev_state` borrows — needs a small trait or
   free-function-over-fields redesign, not worth forcing here.
3. CPU `qwen35.rs` geometry copy (owned by parallel lane this round) —
   adopt `config::gdn_geometry`/`validate_qwen35_tensors` next touch.
4. `test_rmsnorm` helpers remain per CUDA file (test-only, direct kernel
   launches) — harmless.

## "Adding a new arch" now vs before

Before: add arch-string if-chain arms in main.rs run_generate AND
run_generate_cuda (+ new run_generate_* loop copies), server.rs
load_model chain, Decoder impl, CPU module, CUDA module with copied host
helpers, duplicate geometry validation per backend.
Now (checklist also codified in arch/mod.rs module doc):
1. CPU module `src/arch/<name>.rs`; CUDA module `cuda_<name>.rs`
   embedding `CudaCommon` (reuse loaders/macro/helpers — no copying).
2. One `Decoder` impl in server.rs.
3. One match arm in `make_decoder` (CPU) + one (CUDA) — the only dispatch
   edit anywhere.
4. Tensor resolution/validation in config.rs shared by both backends.
5. Tokenizer pre-type in tokenizer.rs if the family needs one.
6. Verify: cargo test + ignored GPU parity + greedy spot checks vs
   baseline, CPU and CUDA.
