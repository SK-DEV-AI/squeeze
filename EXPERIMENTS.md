# squeeze — experiments & decisions log

Single index of measured experiments (including nulls), default-off features,
and numerics decisions, so nothing gets re-tried or misremembered. Per-family
transfer status of every optimization: `OPTIMIZATIONS.md`. Detail
lives in STATUS.md (debt ledger), CODEMAP.md (gotchas), Cargo.toml comments,
and per-lane reports under `../` (private). Numbers are from this box
(i5-12450H + RTX 2050 SM86 4GiB) unless noted.

## Measured nulls / rejections (tried, measured, not adopted)

| Experiment | Result | Disposition |
|---|---|---|
| MMA double-buffered staging (prefill) | WORSE (occupancy), 964 vs 1058 tok/s | reverted |
| B-operand ldmatrix.trans staging | address modes failed empirical tests | manual B loads kept |
| A-operand ldmatrix staging | perf-neutral | kept |
| BN=256/BK64 GEMM tiles | 0.83–1.07× (occupancy-capped); best 64x256w2 1.043×@541 | env-only (`SQUEEZE_MMA_CFG`) |
| CUTLASS grouped tile swizzling | 0.997×@541 / 1.016×@2161 | env-only (`SQUEEZE_MMA_SWIZZLE`) |
| Persistent-static tile scheduling | 0.89–0.97× (destroys HW-scheduler L2 locality) | env-only (`SQUEEZE_MMA_PERSIST`) |
| Expanded-byte weight repack (Q4_K→u8 codes) | 0.968×@541, +1435MiB VRAM | env-only (`SQUEEZE_REPACK`) |
| Marlin-style permuted Q4_K block repack | interleaved vs stock: +≈4% @541, +≈2% @2161 (below ≥5% adoption bar); +645MiB VRAM duplicate upload, ~0.3s load; greedy/bitwise proven | env-gated opt-in (`SQUEEZE_REPACK_MARLIN=1`), default OFF |
| Remaining quant-type gaps (2027-01-02 census) | grid ternaries IQ1_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S/IQ1_M have no vecdot precedent worth porting without a target file; TQ1_0 has no implementation (TQ2_0 scalar exists, no fast path); MXFP4/NVFP4 need the separate kernel lane (CPU scalar absent too); Q8_K/Q1_0/Q2_0/F8_E4M3 have no exercised file on disk | loud-reject retained; reopen per type only with a fitting checkpoint/workload + full-block oracle tests |
| Hugepages (MADV_HUGEPAGE) decode | 12.86 vs 12.77–12.99 tok/s (noise) | opt-in (`SQUEEZE_HUGEPAGE=1`) |
| Release-profile variants (thin-LTO, opt2/z/s, ICF, static-reloc, PGO) | all failed guards; current profile optimal | recorded in Cargo.toml |
| Size-adaptive thread defaults | ±noise (≤3% unprovable under desktop load) | flat 12/12 stands |
| FA2 query-block 32/48 | 0.83–0.90× (occupancy halves) | env-only (`SQUEEZE_FA2_QB`) |
| CPU MTP speculation | correct, acceptance 0.66–0.70, but 0.60–0.69× (verify streaming-bound) | default-off (`SQUEEZE_MTP_N=2`) |
| CUDA MTP (token-loop verify) | 0.51–0.54× nospec | default-off |
| CUDA MTP (batched dp4a verify) | 0.83–0.88× nospec, bitwise vs token-loop | default-off |
| CUDA MTP (graph-captured drafts) | +0.1% over batched (DRAM-floor bound) | env-only (`SQUEEZE_MTP_GRAPH=1`) |
| GPU-unlock effect on squeeze prefill | tensor bench 2×, squeeze +1–2% (staging-bound) | unlock left OFF permanently (2026-12-29 ceiling A/B verdict; boot entry removed, toggle module retained) |
| E-core-only decode | 68% of P-core speed (no free lunch) | not used |
| Q5_0/Q4_0 small-T CPU matmat extension | measured slower than direct path (re-confirmed 2026-12-30 R2: tile slower-or-equal every T=2..7 cell interleaved) | rejected |
| Partial rotary (rope_dim < hd) | CPU trunk implements ggml n_dims semantics (formula-tested); CUDA loud-rejects (kernel signature across 38 sites, not contained); converter writes true dimension_count | CPU-closed, CUDA-guarded (audit F2) |
| TurboQuant KV | host-sim vs windowed-K7 on real KV (2026-12-30): symmetric TQ KL 0.17-0.64 (reject); asymmetric beats Q8_0 −28% bytes but loses to our windowed scheme ≥16K + adds ALU | no-go now; triggers: ≥32K-primary use. (Field update: discriminator audit found llama.cpp KV PRs #21089/#24050 closed unmerged; TQ1_0/TQ2_0 weight types are mainline and already supported where applicable) |
| EAGLE-3 draft (AngelSlim Qwen3-1.7B) | llama.cpp acceptance prose .273/code .197/math .360 (≈0.19-0.36 vs lit. α≈0.7); ≤1.1× ceiling at measured α, break-even α≳0.55 | NO-GO; trigger: α≥0.55 demonstrated on this box |
| Pool SeqRows job for seq-rows GEMM | quiet-box ABBA pairs: rates tracked host load, no ≥3% pool win; caller reverted to scoped threads (plumbing kept inert) | measured null |
| Expert streaming (host→device per-token) | Franken force-overflow: resident 127 → streaming 13.1 tok/s, identical text; matches 5.2–5.6 GB/s H2D bound | PRODUCTIONIZED 2026-12-31: auto-engages on VRAM overflow (loud log, `SQUEEZE_MOE_STREAM=0` restores loud OOM), per-layer LRU cache (default 256 MiB), grouped-prefill staging; greedy byte-identical every cache size; decode cache-bound by physics |
| Continuous batching (slot scheduler) | env-gated chat slots: n=8 wall 2.61s vs 7.3s serial sum in lane measurement; maintainer rerun 194.2 tok/s aggregate with every output matching serial baselines. Independent slot instances, not shared-GEMM token batching | implemented opt-in (`SQUEEZE_BATCHING=1`); default-on gate = larger-model solo soak or seq-masked kernel |
| Q4_K tile-shape variants (T16/T32/T64) | medians within noise @541 (shipped T32 fastest cleanest round, nothing >5%) | null, shipped default kept |
| Split decode/prefill thread pools | D12/P12 flat confirmed (decode D12 wins; prefill P12≡P4 means) — phase limits already exist on single pool | null, no change |
| Vision packed-layout GEMM | profile: GEMM 55.8%/attn 41.7% of encode; same-arithmetic cap ~+11% < 20% bar; 8-token blocking −2%, 64-row tiles regressed | measured null, reverted (nothing shipped) |
| Vision attention QK/PV optimizations (QB128, K-block-outer reorder) | both bitwise, interleaved nulls (+2.1%/+1.3% medians); four independent bottleneck interventions moved nothing — kernels at AVX2 instruction-mix ceiling | irreducible under unchanged arithmetic; trigger = sanctioned numerics lane (Q8-tile VNNI / f16 flash) |
| ASPM `performance` policy | −0.3% decode / +0.1% prefill on GA107 graphs path | null (RDNA4 +10.8% is Vulkan-doorbell-specific) |

## Default-off / opt-in features (implemented, measured, off by decision)

| Feature | Enable | Why off |
|---|---|---|
| MTP draft speculation (CPU+CUDA) | `SQUEEZE_MTP_N=2` | slower than plain decode on this box (see above) |
| Fast GDN scan modes 1/2/4 | `SQUEEZE_GDN_VEC=1\|2\|4` | +36–45% CPU prefill but flips greedy tokens (numerics decision 2026-12-27: keep bit-exact mode 3 default) |
| MoE SqrtSoftplus graphs | default-on for all gatings (`SQUEEZE_MOE_GRAPHS=0` escapes) | **Closed 2026-12-31:** faithful glibc 2.44 `logf_finite` device port proven 0 mismatches over 500,027 cases vs host; no shipped small checkpoint uses gating 4 (284B+ DeepSeek class), so behavior is unchanged on current files |
| BN256 / swizzle / persistent GEMM tiles | `SQUEEZE_MMA_CFG=64x256\|64x256w2`, `SQUEEZE_MMA_SWIZZLE`, `SQUEEZE_MMA_PERSIST` | measured ≤1.07× / slower |
| Expanded-byte weight repack | `SQUEEZE_REPACK=1` | 0.968× |
| Hugepages | `SQUEEZE_HUGEPAGE=1` | measured null |
| NVML clock-lock helper (tools/clocklock.c + CudaCommon hook) | `SQUEEZE_CLOCK_LOCK_SM=<MHz>` + `SQUEEZE_CLOCK_LOCK_HELPER=/usr/local/bin/clocklock` | ADOPTED 2026-12-30 (decision): helper installed at /usr/local/bin/clocklock (root needed for NVML lock — run engine privileged or wrap helper in sudo); Lock1400 −25% J/tok at −15% speed (measured); mem-lock latch-prevention unproven on no-unlock boot; default off until env set. LIVE TRIAL 2026-12-31: unprivileged spawn fails open (NVML Insufficient Permissions, engine unaffected); sudo-wrapped helper locks at target (1402 MHz observed) and resets on SIGTERM — verified end-to-end |

## Numerics decisions (2026-12-27, delegated/maintainer)

- **Bitwise exactness is the default everywhere.** Numerics-changing
  optimizations (Stream-K/split-K, fast scan modes) require explicit
  sanction per case; none are adopted.
- **MTP transparency:** accepted in principle *when/if* MTP is ever
  enabled (near-tie divergence vs non-speculative is industry-normal).
  Moot while MTP is off.
- **Bit-exactness exceptions that ARE default:** bf16-activation MMA
  prefill (bitwise-identical inputs by construction), packed staging
  (bitwise tiles), grouped MoE prefill (bitwise vs per-token), split-KV
  (partials reassociate — greedy-identical on all tests; see gotcha 15
  for the combine-kernel bug this discipline eventually caught).
- **Reassociation exceptions that ARE default (added 2026-12-29, audit3
  M3 — measured, greedy-identical, no kernel-vs-kernel value test yet):**
  FA2 query-blocked prefill attention (tile-order online-softmax rescale +
  warp-shard score dots vs direct batched; default since the FA2 lane —
  STATUS row 14 speeds; gemma4 FA2-512 extends the same class) and GDN
  scan2 warp-sharded scan (strided per-lane partials + segmented shuffle
  reduction vs scan1's serial order; default-on via `scan2_enabled`,
  greedy-identical on the qwen3.5-0.8B real file — STATUS row 17).
  Value-level tests for both are owed (audit3 T3); neither may be cited
  as bitwise.
- **Windowed low-bit KV (K7 cold tier, default ON 2026-12-30, qwen2 CUDA
  hd128/64):** cold KV stored 7-bit — values differ from the plain Q8 path
  by design; adoption measured KL/argmax-held with byte-identical decode
  parity on tested prompts (STATUS debt bullet; `SQUEEZE_KV_WINDOW=0`
  escapes). Not bitwise vs plain Q8.

## Alternative languages evaluated (2026-12-28, full report: ../lang-research/REPORT.md)

User question: Rust bloats the SSD (registry 1.3GB machine-wide; engine
itself: target 295MB, binary 2.94MB, clean build ~40s) and compiles slow —
would Rattle/River/Blood/Goose/Elixir (or a mix) be better? Rewrite time
explicitly irrelevant; judged on fitness only.

| Language | Verdict |
|---|---|
| Rattle | REJECT — Anthropic declared unmaintained on release day; verification guarantee void across CUDA FFI |
| River | REJECT — no maintained language by this name (2022-dead editor toy) |
| Blood | WATCH — most active new language (daily releases) but pre-alpha, no compat, no outside PRs, no CUDA/GGUF |
| Goose | COEXIST-NICHE — instant warm builds, no-heap determinism, clean C interop; no shared-mem threads/VNNI/CUDA → edges only. Top mix candidate: spike for safetensors converter edge (GGUF format pinned by tests) |
| Elixir/BEAM | COEXIST-NICHE trigger-gated — best fit for connection/registry layer only at STATUS U2 multi-client trigger; no GGUF/kernels |

Rust stays the core (kernels/CUDA/KV/tokenizer/server). No language
replaces it for this workload; Goose-for-converter spike is the only
concrete mix proposal (optional, user-gated).

## Bugs found by the verification discipline (why exactness matters)

- CUDA Q5_K dequant qh bit-plane indexing (case 13) — wrong for elements
  ≥64 of each block; survived an early "exact vs gguf-py" check that only
  sampled part of the block. CODEMAP gotcha 14.
- Split-KV combine kernel weighted numerators by the per-slice softmax
  denominator `l_s` — distorted all ≥4096-token GPU decode since M31;
  passed text checks for days because test prompts were repetitive.
  CODEMAP gotcha 15. Lesson: value-level reference tests for any
  partial-merge kernel; text-identical on easy prompts proves nothing.
- Dense Q/attn buffers sized by `embd` instead of `heads*head_dim`
  (latent until an explicit-head_dim dense geometry appears).
- Gemma FFN/PLE used erf-GELU; ggml `GELU` and HF `gelu_pytorch_tanh` are
  both the tanh approximation (exact erf is ggml's separate `GELU_ERF`
  op) — found by audit3, fixed to tanh CPU+CUDA 2026-12-29. CODEMAP
  gotcha 16. Pre-fix "erf kept for llama.cpp parity" decision records
  were based on the same misreading and are superseded.
- `bias_batched` missing type argument in cuda_qwen35 (unreachable on
  current files; fixed by CudaCommon unification).
- `f32_to_f16_bits` subnormal shift wrong (`14-exp` vs `-exp-1`): every
  subnormal Q8 scale flushed to 0, silently zeroing near-zero KV blocks
  (found by final-quality randomized roundtrip test, 2026-12-29).
- `quantize_q8_0_block` used `round()` (half-away) vs ggml `rintf`
  (ties-to-even, as in our CUDA kernels): CPU KV bytes could differ from
  CUDA path on exact-half codes. Fixed to `round_ties_even`.
- Owner's `libm` `expf` vs CUDA `expf` last-ulp divergence in MoE router
  (1/3072) — solved by faithful port of this box's glibc expf (0
  mismatches over ~18M inputs vs host).
