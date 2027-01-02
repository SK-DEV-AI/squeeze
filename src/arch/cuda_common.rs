//! Shared CUDA host-side machinery for the SM86 arch modules
//! (cuda_qwen2 / cuda_gemma / cuda_qwen35): kernel-module loading, weight
//! upload, stream/graph state, and the per-op launch helpers (gemv,
//! gemm_batched{,_bf16}, bias, rmsnorm, qknorm, add_inplace) that were
//! previously hand-copied per arch and already diverging.
//!
//! Pattern adapted from mature engines: llama.cpp centralises per-arch
//! construction in one factory (`llama_model_create` →
//! `llama_model_mapping` in src/llama-model.cpp, arch enum/name registry in
//! src/llama-arch.*, per-arch load/build virtuals in src/models/models.h)
//! and mistral.rs detects archs through a loader registry — the shared
//! substrate lives in one place, arch modules keep only their equations.
//! Here: `CudaCommon` is that substrate for host launches; each arch module
//! embeds one, keeps its own kernel-name set, buffers, and forward.

use crate::gguf::Model;
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, PushKernelArg};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

pub type Res<T> = Result<T, String>;
const SRC: &str = include_str!("cuda_kernels.cu");
/// sm_86 cubin produced by build.rs (nvcc at build time); empty when nvcc was
/// unavailable at build time — then the runtime NVRTC path below is used.
const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cuda_kernels.cubin"));
pub const BLOCK: u32 = 256;

/// Single launch macro for every arch module: `crate::launch!(self.common,
/// "kernel", grid, block, shared, [args])`. Reads `fns`/`stream` off the
/// `CudaCommon` value passed in (a place expression, e.g. `self.common`).
#[macro_export]
macro_rules! launch {
    ($common:expr, $name:expr, $grid:expr, $block:expr, $shared:expr, [$($arg:expr),* $(,)?]) => {{
        let f = $common.fns.get($name).expect("kernel");
        let mut b = $common.stream.launch_builder(f);
        $(b.arg($arg);)*
        unsafe { b.launch(cudarc::driver::LaunchConfig {
            grid_dim: $grid, block_dim: ($block, 1, 1), shared_mem_bytes: $shared,
        }) }.map_err(|e| e.to_string())?;
    }};
}

/// Load the kernel module: AOT cubin by default (build.rs), runtime NVRTC when
/// SQUEEZE_NVRTC is set (dev path), the cubin is empty, or cubin load fails
/// (e.g. driver/toolkit mismatch — PTX JIT via NVRTC is more portable).
pub fn load_kernel_module(ctx: &Arc<CudaContext>) -> Res<Arc<CudaModule>> {
    let force_nvrtc = std::env::var("SQUEEZE_NVRTC").map(|v| v != "0" && !v.is_empty()).unwrap_or(false);
    if !force_nvrtc && !CUBIN.is_empty() {
        match ctx.load_module(cudarc::nvrtc::Ptx::from_binary(CUBIN.to_vec())) {
            Ok(m) => return Ok(m),
            Err(e) => eprintln!("squeeze: cubin load failed ({e}), falling back to runtime NVRTC"),
        }
    }
    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/opt/cuda".into());
    let opts = cudarc::nvrtc::CompileOptions {
        arch: Some("sm_86"),
        include_paths: vec![format!("{cuda_home}/include")],
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(SRC, opts).map_err(|e| e.to_string())?;
    ctx.load_module(ptx).map_err(|e| e.to_string())
}

/// Owned real stream + event tracking disabled before any allocation.
/// Not `ctx.default_stream()`: the legacy null stream cannot be captured
/// (cuStreamBeginCapture -> CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED). These
/// modules are single-stream by design; with tracking on, every launch would
/// emit stream-wait/event-record calls that are not capture-safe.
pub fn new_stream(ctx: &Arc<CudaContext>) -> Res<Arc<CudaStream>> {
    let stream = ctx.new_stream().map_err(|e| e.to_string())?;
    unsafe { ctx.disable_event_tracking() };
    Ok(stream)
}

pub fn load_fns(module: &Arc<CudaModule>, names: &[&'static str]) -> Res<HashMap<&'static str, CudaFunction>> {
    let mut fns = HashMap::new();
    for name in names {
        let f = module.load_function(name).map_err(|e| e.to_string())?;
        fns.insert(*name, f);
    }
    Ok(fns)
}

/// Whether `upload_tensors` uploads tensor `name` for this layer range
/// (globals: embedding iff the range starts at 0, head tensors iff it ends
/// at `nl`). Shared by the upload loop and the type validation below so
/// the two can never disagree about which tensors reach the GPU.
fn tensor_needed(name: &str, layer_range: &Range<usize>, nl: usize) -> bool {
    match name.strip_prefix("blk.") {
        Some(rest) => {
            let li: usize = rest.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
            layer_range.contains(&li)
        }
        None => {
            if name == "token_embd.weight" { layer_range.start == 0 } else { layer_range.end == nl }
        }
    }
}

/// Fail loudly if any tensor this CUDA instance would upload has a ggml
/// type with no CUDA dequant path (`gguf::type_support(ty).cuda == false`).
/// Without this gate, such tensors upload fine and then silently
/// dequantise to 0.0: `dequant_elem`'s default arm in cuda_kernels.cu
/// returns 0.0f (kept there purely as unreachable defense-in-depth — with
/// this validation in front of every upload, no unsupported type can reach
/// a kernel). The CPU path already errors loudly on the same types
/// (`quant::dequant_row` → ERR); this makes CUDA construction symmetric
/// instead of silently wrong. The error lists every offending type with a
/// count and an example tensor name.
pub fn validate_cuda_tensor_types(m: &Model, layer_range: &Range<usize>, nl: usize) -> Res<()> {
    use std::collections::BTreeMap;
    let mut bad: BTreeMap<u32, (usize, String)> = BTreeMap::new();
    for t in m.tensors() {
        if crate::gguf::type_support(t.ty).cuda { continue; }
        if !tensor_needed(&t.name, layer_range, nl) { continue; }
        let e = bad.entry(t.ty).or_insert_with(|| (0, t.name.clone()));
        e.0 += 1;
    }
    if bad.is_empty() { return Ok(()); }
    let list: Vec<String> = bad.iter().map(|(ty, (n, ex))| {
        let name = crate::gguf::type_name(*ty).unwrap_or("?");
        format!("{name} (ty {ty}) ×{n} (e.g. {ex})")
    }).collect();
    Err(format!(
        "CUDA upload refused: {} tensor type(s) have no CUDA dequant path \
         (dequant_elem would silently yield 0.0): {}. Supported types are \
         the gguf::type_support set (inspect shows the per-type table); \
         run on CPU or reconvert with a supported quant.",
        bad.len(), list.join(", ")))
}

/// Upload weights for layers in `layer_range` (+ globals as needed by the
/// range: embedding when it starts at 0, head tensors when it ends at `nl`).
/// `0..nl` uploads everything. Non-uploaded slots are zero-length slices so
/// tensor indices stay aligned with `Model::tensors()`.
pub fn upload_tensors(stream: &Arc<CudaStream>, m: &Model, layer_range: &Range<usize>, nl: usize)
    -> Res<Vec<CudaSlice<u8>>>
{
    upload_tensors_excluding(stream, m, layer_range, nl, &[])
}

/// Like `upload_tensors`, but tensors whose name satisfies `exclude` get
/// zero-length device slices instead of an upload (expert streaming in
/// cuda_qwen3moe keeps expert stacks host-side). Type validation still
/// covers excluded tensors: they are consumed on-device via staging, so
/// an unsupported type must stay loud.
pub fn upload_tensors_excluding(stream: &Arc<CudaStream>, m: &Model, layer_range: &Range<usize>, nl: usize,
                                exclude: &[&str])
    -> Res<Vec<CudaSlice<u8>>>
{
    validate_cuda_tensor_types(m, layer_range, nl)?;
    let mut tensors_dev = Vec::with_capacity(m.tensors().len());
    for t in m.tensors() {
        let needed = tensor_needed(&t.name, layer_range, nl)
            && !exclude.iter().any(|x| x == &t.name);
        if needed {
            tensors_dev.push(stream.clone_htod(m.tensor_bytes(t)).map_err(|e| e.to_string())?);
        } else {
            tensors_dev.push(stream.alloc_zeros::<u8>(0).map_err(|e| e.to_string())?);
        }
    }
    Ok(tensors_dev)
}

/// `CudaGraph` holds raw CUgraph pointers and is not `Send`, but the arch
/// structs must be (server `Decoder: Send`). Sending is safe here: the graph
/// is only ever touched under `&mut` of the owning arch struct
/// (capture/launch/drop are exclusive), which is the external serialization
/// cudarc's graph docs require.
pub struct GraphHandle(pub Option<CudaGraph>);
unsafe impl Send for GraphHandle {}

/// CUDA-graph decode escape hatch: SQUEEZE_NO_GRAPHS=0/empty or unset enables;
/// debug dtoh paths (SQUEEZE_DEBUG_LOGITS) are host syncs and must never run
/// inside capture, so they disable graphs too. Arch modules AND in their own
/// conditions (e.g. MTP mode) on top of this.
pub fn graphs_enabled_from_env() -> bool {
    std::env::var("SQUEEZE_NO_GRAPHS").map(|v| v == "0" || v.is_empty()).unwrap_or(true)
        && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_none()
}

/// Enqueue the device-side [token_id, pos] pair graph kernels read.
/// cudarc's memcpy_htod consumes the host source within the call; callers
/// must invoke this BEFORE stream capture begins (inside a capture it would
/// be recorded as a memcpy from a stack array).
pub fn update_dev_state(stream: &Arc<CudaStream>, dev_state: &mut CudaSlice<i32>, token_id: u32, pos: usize)
    -> Res<()>
{
    let vals = [token_id as i32, pos as i32];
    stream.memcpy_htod(&vals[..], dev_state).map_err(|e| e.to_string())
}

/// Capture one decode step (graph-kernel launches only, no execution, no
/// host syncs) into `graph`. Shared by cuda_qwen2/cuda_gemma/cuda_qwen35 —
/// their capture bodies were textually identical except the launch call,
/// now passed as `launch`. Any failure disables graphs permanently for
/// this instance (`*graphs_enabled = false`); the caller has already
/// produced correct logits eagerly for the current token, so failure only
/// costs future speed. Log lines are the historical per-module strings,
/// preserved verbatim.
///
/// The caller enqueues `update_dev_state` on its REAL dev_state slice
/// before calling this: graph kernels capture that slice's device pointer
/// at record time, so the slice must never be swapped out during capture
/// (a taken-out dummy would be baked into the graph and replay would read
/// stale zeros — verified by byte-identical spot checks).
pub fn capture_graph(
    stream: &Arc<CudaStream>,
    graph: &mut GraphHandle,
    graphs_enabled: &mut bool,
    launch: impl FnOnce() -> Res<()>,
) {
    use cudarc::driver::sys;
    if let Err(e) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) {
        eprintln!("squeeze: cuda graph begin_capture failed ({e}); continuing eager");
        *graphs_enabled = false;
        return;
    }
    if let Err(e) = launch() {
        eprintln!("squeeze: cuda graph capture launch failed ({e}); continuing eager");
        // Terminate the (invalidated) capture so the stream is usable again.
        let _ = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        let _ = stream.synchronize();
        *graphs_enabled = false;
        return;
    }
    match stream.end_capture(sys::CUgraphInstantiate_flags(0)) {
        Ok(Some(g)) => {
            if let Err(e) = g.upload() {
                eprintln!("squeeze: cuda graph upload failed ({e}); continuing eager");
                *graphs_enabled = false;
                return;
            }
            graph.0 = Some(g);
        }
        Ok(None) => {
            eprintln!("squeeze: cuda graph capture produced no graph; continuing eager");
            *graphs_enabled = false;
        }
        Err(e) => {
            eprintln!("squeeze: cuda graph end_capture failed ({e}); continuing eager");
            *graphs_enabled = false;
        }
    }
}

/// bf16-activation cp.async GEMM path gate (single source of truth for
/// producer fusion + GEMM dispatch): DEFAULT ON (measured 1.34x @541 /
/// 1.15x @2161 prefill on qwen2, bitwise-identical MMA inputs);
/// SQUEEZE_MMA_BF16ACT=0 disables; SQUEEZE_NO_MMA always wins (scalar path
/// is f32).
pub fn bf16act_enabled() -> bool {
    std::env::var_os("SQUEEZE_NO_MMA").is_none()
        && std::env::var("SQUEEZE_MMA_BF16ACT")
            .map(|v| v != "0").unwrap_or(true)
}

/// bf16x tile selection (BN256/BK64 exploration): SQUEEZE_MMA_CFG=
/// 64x256 | 64x256w2 | 64x128k64 pick prototype tiles; anything else
/// (incl. unset) is the shipped 64x128 default. Only archs whose kernel set
/// loads the prototype tiles (currently cuda_qwen2) consult this; the
/// classic MMA dispatch in `gemm_batched` ignores the new values.
pub fn bf16x_tile_from_env() -> (&'static str, u32, u32) {
    match std::env::var("SQUEEZE_MMA_CFG").ok().as_deref() {
        Some("64x256") => ("gemm_mma_bf16x_64x256", 64, 256),
        Some("64x256w2") => ("gemm_mma_bf16x_64x256w2", 64, 256),
        Some("64x128k64") => ("gemm_mma_bf16x_64x128k64", 64, 128),
        _ => ("gemm_mma_bf16x_64x128", 64, 128),
    }
}

/// Marlin-style permuted-Q4_K prefill repack gate: env-gated prototype,
/// default off. SQUEEZE_REPACK_MARLIN unset/0/empty disables.
pub fn marlin_repack_enabled() -> bool {
    std::env::var("SQUEEZE_REPACK_MARLIN").map(|v| v != "0" && !v.is_empty()).unwrap_or(false)
}

pub const MARLIN_TILE_ROWS: usize = 64;
pub const Q4K_BLOCK_BYTES: usize = 144;
pub const Q4K_BLOCK_ELEMS: usize = 256;

/// Eligibility for the permuted upload: Q4_K whose rows tile exactly at
/// BM=64 and whose cols are whole 256-elem blocks. Everything else keeps
/// the stock upload + stock staging (counted loudly by the caller).
pub fn marlin_q4k_eligible(ty: u32, rows: usize, cols: usize) -> bool {
    ty == 12 && rows > 0 && cols > 0 && rows % MARLIN_TILE_ROWS == 0 && cols % Q4K_BLOCK_ELEMS == 0
}

/// Pure host-side block permutation: stock row-major Q4_K blocks
/// [row][blk256] -> tile-major [tile_m][blk256][row_in_tile]. Block bytes
/// are copied verbatim (dequantised values bit-identical by construction);
/// `src` must hold rows*(cols/256) 144B blocks.
pub fn permute_q4k_blocks(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    debug_assert!(marlin_q4k_eligible(12, rows, cols));
    debug_assert_eq!(src.len(), rows * (cols / Q4K_BLOCK_ELEMS) * Q4K_BLOCK_BYTES);
    let nblk = cols / Q4K_BLOCK_ELEMS;
    let mut dst = vec![0u8; src.len()];
    for tm in 0..rows / MARLIN_TILE_ROWS {
        for blk in 0..nblk {
            for rr in 0..MARLIN_TILE_ROWS {
                let s = ((tm * MARLIN_TILE_ROWS + rr) * nblk + blk) * Q4K_BLOCK_BYTES;
                let d = ((tm * nblk + blk) * MARLIN_TILE_ROWS + rr) * Q4K_BLOCK_BYTES;
                dst[d..d + Q4K_BLOCK_BYTES].copy_from_slice(&src[s..s + Q4K_BLOCK_BYTES]);
            }
        }
    }
    dst
}

/// Upload permuted duplicates for candidate tensors (stock uploads stay
/// resident for the decode GEMV path, untouched). Returns per-index
/// slices (None where ineligible/not uploaded), total extra bytes, and
/// the count of candidates that fell back to stock staging.
pub fn upload_marlin_repacks(stream: &Arc<CudaStream>, m: &Model, stock: &[CudaSlice<u8>], cand: &[bool])
    -> Res<(Vec<Option<CudaSlice<u8>>>, usize, usize)>
{
    let mut out: Vec<Option<CudaSlice<u8>>> = (0..m.tensors().len()).map(|_| None).collect();
    let (mut bytes, mut skipped) = (0usize, 0usize);
    for ti in 0..m.tensors().len() {
        if !cand[ti] { continue; }
        let t = &m.tensors()[ti];
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        if stock[ti].len() == 0 || !marlin_q4k_eligible(t.ty, rows, cols) {
            skipped += 1;
            continue;
        }
        let perm = permute_q4k_blocks(m.tensor_bytes(t), rows, cols);
        bytes += perm.len();
        out[ti] = Some(stream.clone_htod(&perm[..]).map_err(|e| e.to_string())?);
    }
    Ok((out, bytes, skipped))
}

/// Shared CUDA host state owned by every arch module: stream, loaded kernel
/// module, function table, uploaded weights (+ type cache), activation
/// quantisation scratch, bf16 conversion scratch, RMS eps, and the arch's
/// bf16x GEMM tile. Arch modules embed this and keep their own buffers,
/// KV/state, and forward equations.
pub struct CudaCommon {
    pub stream: Arc<CudaStream>,
    pub _module: Arc<CudaModule>,
    pub fns: HashMap<&'static str, CudaFunction>,
    pub tensors_dev: Vec<CudaSlice<u8>>,
    pub ty_cache: Vec<u32>,
    pub act_codes: CudaSlice<i8>,
    pub act_scales: CudaSlice<f32>,
    // Pre-converted bf16 activations for the cp.async GEMM path
    // (producer-fused path; see bf16act_enabled): persistent scratch, grown
    // on demand, so a queued GEMM never reads freed memory.
    pub act_bf16: CudaSlice<u16>,
    pub act_bf16_cap: usize,
    pub eps: f32,
    /// bf16x tile used by `gemm_batched{,_bf16}`'s bf16act branches:
    /// env-selected for cuda_qwen2 (`bf16x_tile_from_env`), the fixed
    /// shipped 64x128 tile for archs that only load that kernel.
    pub bf16x_tile: (&'static str, u32, u32),
    /// Per-arch bf16act opt-out (default true): set false at construction
    /// for archs that deliberately never adopted the bf16-activation path
    /// (cuda_qwen3moe measured 1.002x and kept the classic MMA dispatch —
    /// STATUS debt ledger). `gemm_batched` then behaves exactly as the
    /// pre-common per-arch copy did.
    pub bf16act: bool,
    /// Optional clock-lock helper child (final-perf prototype, env-gated):
    /// Some only when SQUEEZE_CLOCK_LOCK_SM was set at construction.
    /// Default path (env unset) never spawns and is unchanged.
    pub clocklock_child: Option<std::process::Child>,
}

/// Spawn the clocklock helper iff SQUEEZE_CLOCK_LOCK_SM=<MHz> is set.
/// Fail-open: any spawn/parse problem warns and returns None (stock clocks).
/// The helper itself requires root for the NVML call, so in practice this
/// needs the engine run privileged or a privileged helper wrapper; the
/// measurement A/Bs in the final-perf report ran the helper under sudo.
fn spawn_clocklock() -> Option<std::process::Child> {
    let mhz = std::env::var("SQUEEZE_CLOCK_LOCK_SM").ok()?;
    let mhz: u32 = mhz.trim().parse().ok()?;
    let helper = std::env::var("SQUEEZE_CLOCK_LOCK_HELPER")
        .unwrap_or_else(|_| "clocklock".to_string());
    let mut cmd = std::process::Command::new(&helper);
    cmd.arg("hold-sm").arg(mhz.to_string())
        .env("SQUEEZE_CLOCK_LOCK_ALLOW", "1")
        .env("CLOCKLOCK_WATCH_PID", std::process::id().to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit());
    match cmd.spawn() {
        Ok(c) => {
            eprintln!("squeeze: clocklock helper spawned (SM {} MHz, pid {})",
                      mhz, c.id());
            Some(c)
        }
        Err(e) => {
            eprintln!("squeeze: clocklock helper spawn failed ({}): {} — continuing unlocked",
                      helper, e);
            None
        }
    }
}

impl Drop for CudaCommon {
    fn drop(&mut self) {
        if let Some(child) = &mut self.clocklock_child {
            // SIGTERM (not SIGKILL) so the helper resets clocks on exit;
            // its parent-watch covers process::exit / SIGKILL of the engine.
            let _ = std::process::Command::new("kill")
                .arg("-TERM").arg(child.id().to_string())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            let _ = child.wait();
        }
    }
}

impl CudaCommon {
    pub fn new(
        stream: Arc<CudaStream>,
        module: Arc<CudaModule>,
        fns: HashMap<&'static str, CudaFunction>,
        tensors_dev: Vec<CudaSlice<u8>>,
        ty_cache: Vec<u32>,
        eps: f32,
        bf16x_tile: (&'static str, u32, u32),
    ) -> Res<Self> {
        let act_codes = stream.alloc_zeros::<i8>(8192).map_err(|e| e.to_string())?;
        let act_scales = stream.alloc_zeros::<f32>(256).map_err(|e| e.to_string())?;
        let act_bf16 = stream.alloc_zeros::<u16>(0).map_err(|e| e.to_string())?;
        Ok(CudaCommon {
            stream, _module: module, fns, tensors_dev, ty_cache,
            act_codes, act_scales, act_bf16, act_bf16_cap: 0, eps, bf16x_tile,
            bf16act: true,
            clocklock_child: spawn_clocklock(),
        })
    }

    pub fn ty_of(&self, ti: usize) -> u32 {
        self.ty_cache[ti]
    }
    pub fn row_bytes(&self, ti: usize, cols: usize) -> usize {
        let (per, bb, _) = crate::gguf::type_block(self.ty_of(ti)).unwrap();
        cols / per as usize * bb as usize
    }

    pub fn gemv(&self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>, rows: usize, cols: usize)
        -> Res<()>
    {
        let w = &self.tensors_dev[ti];
        self.gemv_slice(w, 0..w.len(), self.ty_of(ti), x, y, rows, cols)
    }

    /// GEMV over a byte-range view into an uploaded tensor (e.g. one
    /// expert's slice of a stacked expert tensor — qwen3moe) instead of a
    /// whole tensor. Same type dispatch, same kernels, same launch order
    /// as `gemv` — only the weight pointer differs (a view, never a copy).
    pub fn gemv_slice(&self, w_full: &CudaSlice<u8>, byte_range: std::ops::Range<usize>, ty: u32,
                      x: &CudaSlice<f32>, y: &CudaSlice<f32>,
                      rows: usize, cols: usize) -> Res<()>
    {
        let w = w_full.slice(byte_range);
        let ty = ty as i32;
        let (per, bb, _) = crate::gguf::type_block(ty as u32).unwrap();
        let row_bytes = (cols / per as usize * bb as usize) as i32;
        let (rows_i, cols_i) = (rows as i32, cols as i32);
        if ty == 14 && cols % 256 == 0 && cols <= 8192 {
            crate::launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            crate::launch!(self, "gemv_q6k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&w, &self.act_codes, &self.act_scales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 {
            crate::launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            crate::launch!(self, "gemv_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&w, &self.act_codes, &self.act_scales, y,
                     &rows_i, &cols_i, &ty, &row_bytes]);
            return Ok(());
        }
        if ty == 12 && cols % 256 == 0 && cols <= 8192 {
            crate::launch!(self, "quantize_q8_kernel", ((cols / 32) as u32, 1, 1), 32, 0,
                    [x, &self.act_codes, &self.act_scales, &cols_i]);
            crate::launch!(self, "gemv_q4k_int8_kernel", (rows as u32, 1, 1), 32, 0,
                    [&w, &self.act_codes, &self.act_scales, y,
                     &rows_i, &cols_i, &row_bytes]);
            return Ok(());
        }
        crate::launch!(self, "gemv_kernel", (rows as u32, 1, 1), BLOCK, 0,
                [&w, x, y, &rows_i, &cols_i, &ty, &row_bytes]);
        Ok(())
    }

    pub fn bias(&self, ti: Option<usize>, dst: &CudaSlice<f32>, n: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let ty = self.ty_of(ti) as i32;
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self, "add_bias_kernel", (grid, 1, 1), BLOCK, 0,
                [dst, &self.tensors_dev[ti], &ty, &ni]);
        Ok(())
    }

    pub fn qknorm(&self, ti: Option<usize>, v: &CudaSlice<f32>, heads: usize, hd: usize,
                  stride: usize, t_count: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let ty = self.ty_of(ti) as i32;
        let (hd_i, stride_i, eps) = (hd as i32, stride as i32, self.eps);
        crate::launch!(self, "qknorm_kernel", (heads as u32, t_count as u32, 1), 128, 0,
                [v, &self.tensors_dev[ti], &ty, &hd_i, &stride_i, &eps]);
        Ok(())
    }

    pub fn rmsnorm(&self, src: &CudaSlice<f32>, ti: usize, dst: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ty = self.ty_of(ti) as i32;
        let ni = n as i32;
        let eps = self.eps;
        crate::launch!(self, "rmsnorm_kernel", (1, 1, 1), BLOCK, 0,
                [src, &self.tensors_dev[ti], &ty, dst, &ni, &eps]);
        Ok(())
    }

    /// GEMM with pre-converted bf16 activations (producer-fused path).
    pub fn gemm_batched_bf16(&self, ti: usize, xb: &CudaSlice<u16>, y: &CudaSlice<f32>,
                             rows: usize, cols: usize, t_count: usize) -> Res<()> {
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        let (name, bm, bn) = self.bf16x_tile;
        let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
        crate::launch!(self, name, grid, BLOCK, 0,
                [&self.tensors_dev[ti], xb, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
        Ok(())
    }

    pub fn gemm_batched(&mut self, ti: usize, x: &CudaSlice<f32>, y: &CudaSlice<f32>,
                        rows: usize, cols: usize, t_count: usize) -> Res<()> {
        if cols % 32 != 0 { return Err("gemm_batched: cols%32!=0".into()); }
        let ty = self.ty_of(ti) as i32;
        let row_bytes = self.row_bytes(ti, cols) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        if cols % 32 == 0 && std::env::var_os("SQUEEZE_NO_MMA").is_none() {
            // Prefill staging (bf16act path, default on): producers write
            // bf16 activations, staged via cp.async in an MMA tile.
            // Bit-identical numerics to the classic path by construction
            // (same bf16 rounding, same weight staging). Remaining f32
            // inputs reaching here are ones no producer fusion covers
            // (lm head on the all-logits path, GDN gated-norm out, ...).
            if self.bf16act && bf16act_enabled() {
                let n = t_count * cols;
                if n > self.act_bf16_cap {
                    // Grow-on-demand (whole-tensor path is &mut self;
                    // the &self slice helper below keeps the
                    // pre-grow-by-construction contract instead).
                    self.stream.synchronize().map_err(|e| e.to_string())?;
                    self.act_bf16 = unsafe { self.stream.alloc::<u16>(n) }.map_err(|e| e.to_string())?;
                    self.act_bf16_cap = n;
                }
                let n_i = n as i32;
                let n4 = (n / 4) as u32;
                // Audit F5: f32_to_bf16_kernel handles the n%4 tail in
                // block 0, so the grid must be >= 1 even when n < 4.
                let cgrid = (((n4 + BLOCK - 1) / BLOCK).clamp(1, 2048), 1, 1);
                crate::launch!(self, "f32_to_bf16_kernel", cgrid, BLOCK, 0,
                        [x, &self.act_bf16, &n_i]);
                let (name, bm, bn) = self.bf16x_tile;
                let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
                crate::launch!(self, name, grid, BLOCK, 0,
                        [&self.tensors_dev[ti], &self.act_bf16, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
                return Ok(());
            }
            let (name, bm, bn): (&str, u32, u32) = match std::env::var("SQUEEZE_MMA_CFG").ok().as_deref() {
                Some("128x64") => ("gemm_mma_128x64", 128, 64),
                Some("64x128") => ("gemm_mma_64x128", 64, 128),
                Some("128x128") => ("gemm_mma_128x128", 128, 128),
                Some("64x64") => ("gemm_mma_kernel", 64, 64),
                _ => ("gemm_mma_64x128", 64, 128),
            };
            let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
            crate::launch!(self, name, grid, BLOCK, 0,
                    [&self.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
            return Ok(());
        }
        let grid = (((rows as u32) + 31) / 32, ((t_count as u32) + 31) / 32, 1);
        crate::launch!(self, "gemm_tiled_kernel", grid, BLOCK, 0,
                [&self.tensors_dev[ti], x, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
        Ok(())
    }

    /// GEMM over a byte-range view of an uploaded tensor (fused
    /// attn_qkv / gate_up row slices — phi3), the batched analogue of
    /// `gemv_slice`. Dispatch (bf16act/MMA/tiled) is identical to
    /// `gemm_batched`; only the weight pointer differs (a view, never
    /// a copy). `w` must hold `rows` rows of `cols` elements of type
    /// `ty` starting at its first byte.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched_slice(&self, w_full: &CudaSlice<u8>, range: std::ops::Range<usize>, ty: u32, x: &CudaSlice<f32>,
                              y: &CudaSlice<f32>, rows: usize, cols: usize, t_count: usize) -> Res<()> {
        if cols % 32 != 0 { return Err("gemm_batched_slice: cols%32!=0".into()); }
        let w = w_full.slice(range);
        let ty = ty as i32;
        let (per, bb, _) = crate::gguf::type_block(ty as u32).unwrap();
        let row_bytes = (cols / per as usize * bb as usize) as i32;
        let (rows_i, cols_i, t_i) = (rows as i32, cols as i32, t_count as i32);
        if cols % 32 == 0 && std::env::var_os("SQUEEZE_NO_MMA").is_none() {
            if self.bf16act && bf16act_enabled() {
                let n = t_count * cols;
                if n > self.act_bf16_cap {
                    return Err(format!("gemm_batched_slice: bf16 act scratch {n} > cap {} (pre-grow at construction)", self.act_bf16_cap));
                }
                let n_i = n as i32;
                let n4 = (n / 4) as u32;
                let cgrid = (((n4 + BLOCK - 1) / BLOCK).clamp(1, 2048), 1, 1);
                crate::launch!(self, "f32_to_bf16_kernel", cgrid, BLOCK, 0,
                        [x, &self.act_bf16, &n_i]);
                let (name, bm, bn) = self.bf16x_tile;
                let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
                crate::launch!(self, name, grid, BLOCK, 0,
                        [&w, &self.act_bf16, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
                return Ok(());
            }
            let (name, bm, bn): (&str, u32, u32) = match std::env::var("SQUEEZE_MMA_CFG").ok().as_deref() {
                Some("128x64") => ("gemm_mma_128x64", 128, 64),
                Some("64x128") => ("gemm_mma_64x128", 64, 128),
                Some("128x128") => ("gemm_mma_128x128", 128, 128),
                Some("64x64") => ("gemm_mma_kernel", 64, 64),
                _ => ("gemm_mma_64x128", 64, 128),
            };
            let grid = (((rows as u32) + bm - 1) / bm, ((t_count as u32) + bn - 1) / bn, 1);
            crate::launch!(self, name, grid, BLOCK, 0,
                    [&w, x, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
            return Ok(());
        }
        let grid = (((rows as u32) + 31) / 32, ((t_count as u32) + 31) / 32, 1);
        crate::launch!(self, "gemm_tiled_kernel", grid, BLOCK, 0,
                [&w, x, y, &rows_i, &cols_i, &ty, &row_bytes, &t_i]);
        Ok(())
    }

    pub fn bias_batched(&self, ti: Option<usize>, dst: &CudaSlice<f32>, n_per_row: usize, t_count: usize) -> Res<()> {
        let Some(ti) = ti else { return Ok(()) };
        let ty = self.ty_of(ti) as i32;
        let ni = n_per_row as i32;
        let total_i = (n_per_row * t_count) as i32;
        let grid = (((n_per_row * t_count) as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self, "add_bias_batched_kernel", (grid, 1, 1), BLOCK, 0,
                [dst, &self.tensors_dev[ti], &ty, &ni, &total_i]);
        Ok(())
    }

    pub fn add_inplace(&self, x: &CudaSlice<f32>, y: &CudaSlice<f32>, n: usize) -> Res<()> {
        let ni = n as i32;
        let grid = ((n as u32) + BLOCK - 1) / BLOCK;
        crate::launch!(self, "add_inplace_kernel", (grid, 1, 1), BLOCK, 0, [x, y, &ni]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal GGUF v3 with one supported (f32) tensor and one MXFP4
    /// (ty 39, unsupported everywhere) tensor in layer 5 — enough for
    /// Model::open + inspect's type table, no GPU involved.
    fn synthetic_mxfp4_model() -> Model {
        fn w_str(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes()); // version 3
        b.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        // token_embd.weight: f32 [4], rel offset 32.
        w_str(&mut b, "token_embd.weight");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // ty f32
        b.extend_from_slice(&32u64.to_le_bytes());
        // blk.5.ffn_gate.weight: mxfp4 (39) [32,1] = 1 block * 17 B, rel 0.
        w_str(&mut b, "blk.5.ffn_gate.weight");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&32u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&39u32.to_le_bytes()); // ty mxfp4
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 { b.push(0); } // data_start (alignment 32)
        b.extend_from_slice(&[0u8; 17]); // mxfp4 block payload (contents irrelevant)
        while b.len() % 32 != 0 { b.push(0); }
        b.extend_from_slice(&[0u8; 16]); // f32 payload at rel 32
        let path = std::env::temp_dir().join(format!("squeeze-mxfp4-test-{}.gguf", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let m = Model::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        m
    }

    #[test]
    fn cuda_upload_rejects_unsupported_tensor_types() {
        let m = synthetic_mxfp4_model();
        // Parser + inspect table still report the file/type correctly.
        assert_eq!(crate::gguf::type_support(39).label(), "UNSUPPORTED");
        assert!(m.tensors().iter().any(|t| t.name == "blk.5.ffn_gate.weight" && t.ty == 39));
        // Full-range CUDA upload must fail loudly, naming the type.
        let e = validate_cuda_tensor_types(&m, &(0..6), 6).unwrap_err();
        assert!(e.contains("mxfp4") && e.contains("39") && e.contains("blk.5.ffn_gate.weight"), "{e}");
        // A range that does not upload the MXFP4 tensor passes (hybrid
        // suffix instances only validate what they would upload).
        assert!(validate_cuda_tensor_types(&m, &(0..1), 6).is_ok());
        // Supported real fixture passes validation (no GPU needed).
        let ok = Model::open(std::path::Path::new(
            "/home/sk/inference-research/test-fixtures/tiny-gemma3.gguf")).unwrap();
        let nl = ok.tensors().iter().filter_map(|t| t.name.strip_prefix("blk."))
            .filter_map(|r| r.split('.').next()?.parse::<usize>().ok()).max().unwrap_or(0) + 1;
        assert!(validate_cuda_tensor_types(&ok, &(0..nl), nl).is_ok());
    }

    /// Marlin permute: pure block permutation — unpermute is identity and
    /// dequantised values are bit-identical to the stock layout, full rows.
    #[test]
    fn marlin_q4k_permute_roundtrip_and_dequant() {
        let (rows, cols) = (128usize, 512usize);
        let nblk = cols / 256;
        let row_bytes = nblk * 144;
        // Deterministic pseudo-random Q4_K payload (LCG).
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let src: Vec<u8> = (0..rows * row_bytes).map(|_| next()).collect();
        let perm = super::permute_q4k_blocks(&src, rows, cols);
        assert_eq!(perm.len(), src.len());
        // Eligibility gate.
        assert!(super::marlin_q4k_eligible(12, rows, cols));
        assert!(!super::marlin_q4k_eligible(14, rows, cols));
        assert!(!super::marlin_q4k_eligible(12, rows + 1, cols));
        assert!(!super::marlin_q4k_eligible(12, rows, cols - 32));
        // Unpermute (inverse index math) == identity, byte for byte.
        let mut back = vec![0u8; src.len()];
        for tm in 0..rows / 64 {
            for blk in 0..nblk {
                for rr in 0..64 {
                    let d = ((tm * nblk + blk) * 64 + rr) * 144;
                    let s = ((tm * 64 + rr) * nblk + blk) * 144;
                    back[s..s + 144].copy_from_slice(&perm[d..d + 144]);
                }
            }
        }
        assert_eq!(back, src, "permute/unpermute must round-trip");
        // Dequant equality: gather each stock row from the permuted buffer
        // (kernel addressing) and compare full-row values bit-exactly.
        let mut a = vec![0f32; cols];
        let mut b = vec![0f32; cols];
        for row in [0usize, 1, 63, 64, 65, 127] {
            crate::quant::dequant_row(12, &src[row * row_bytes..(row + 1) * row_bytes], &mut a).unwrap();
            let mut gathered = vec![0u8; row_bytes];
            let (tm, rr) = (row / 64, row % 64);
            for blk in 0..nblk {
                let d = ((tm * nblk + blk) * 64 + rr) * 144;
                gathered[blk * 144..blk * 144 + 144].copy_from_slice(&perm[d..d + 144]);
            }
            crate::quant::dequant_row(12, &gathered, &mut b).unwrap();
            for (x, y) in a.iter().zip(&b) {
                assert_eq!(x.to_bits(), y.to_bits(), "row {row} dequant mismatch");
            }
        }
    }

    /// Audit F5: bf16-pair producer kernels must write odd tail elements
    /// (pair kernels at odd n, f32_to_bf16 at n%4 != 0). Output buffers
    /// are sentinel-prefilled (0xFFFF) so a dropped element is loud.
    /// Reference values computed in f32 on host; tolerance covers bf16
    /// rounding plus last-ulp transcendental differences.
    #[test]
    #[ignore = "needs GPU: run with --ignored"]
    fn bf16_pair_kernels_odd_tail() {
        use cudarc::driver::LaunchConfig;
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let module = load_kernel_module(&ctx).unwrap();
        let dec = |bits: u16| f32::from_bits((bits as u32) << 16);
        let check = |name: &str, got: &[u16], expect: &[f32]| {
            assert_eq!(got.len(), expect.len(), "{name} len");
            for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
                assert_ne!(*g, 0xFFFF, "{name}[{i}] still sentinel (dropped element)");
                let v = dec(*g);
                let tol = 0.02 * (1.0 + e.abs());
                assert!((v - e).abs() <= tol, "{name}[{i}] got {v} expect {e}");
            }
        };
        let grid_pairs = |n: usize| ((((n + 1) / 2) as u32) + BLOCK - 1) / BLOCK;
        // gelu_mul_bf16 (odd n, incl. multi-block boundary n=513)
        for n in [7usize, 513] {
            let g: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.37).collect();
            let u: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.53).collect();
            let expect: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| {
                0.5 * gv * (1.0 + (0.79788456 * gv * (1.0 + 0.044715 * gv * gv)).tanh()) * uv
            }).collect();
            let gs = stream.clone_htod(&g[..]).unwrap();
            let us = stream.clone_htod(&u[..]).unwrap();
            let out = stream.clone_htod(&vec![0xFFFFu16; n][..]).unwrap();
            let ni = n as i32;
            let f = module.load_function("gelu_mul_bf16_kernel").unwrap();
            let mut b = stream.launch_builder(&f);
            b.arg(&gs); b.arg(&us); b.arg(&out); b.arg(&ni);
            unsafe { b.launch(LaunchConfig { grid_dim: (grid_pairs(n).max(1), 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let got: Vec<u16> = stream.clone_dtoh(&out).unwrap();
            eprintln!("gelu_mul_bf16 n={n} tail={:#06x}", got[n - 1]);
            check("gelu_mul_bf16", &got, &expect);
        }
        // silu_mul_bf16 (odd n)
        {
            let n = 7usize;
            let g: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.61).collect();
            let u: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.83).collect();
            let expect: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
            let gs = stream.clone_htod(&g[..]).unwrap();
            let us = stream.clone_htod(&u[..]).unwrap();
            let out = stream.clone_htod(&vec![0xFFFFu16; n][..]).unwrap();
            let ni = n as i32;
            let f = module.load_function("silu_mul_bf16_kernel").unwrap();
            let mut b = stream.launch_builder(&f);
            b.arg(&gs); b.arg(&us); b.arg(&out); b.arg(&ni);
            unsafe { b.launch(LaunchConfig { grid_dim: (grid_pairs(n).max(1), 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let got: Vec<u16> = stream.clone_dtoh(&out).unwrap();
            check("silu_mul_bf16", &got, &expect);
        }
        // q35_sigmoid_mul_bf16 (odd n)
        {
            let n = 9usize;
            let x: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.29).collect();
            let gate: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.71).collect();
            let expect: Vec<f32> = x.iter().zip(&gate).map(|(&xv, &gv)| xv / (1.0 + (-gv).exp())).collect();
            let xs = stream.clone_htod(&x[..]).unwrap();
            let gs = stream.clone_htod(&gate[..]).unwrap();
            let out = stream.clone_htod(&vec![0xFFFFu16; n][..]).unwrap();
            let ni = n as i32;
            let f = module.load_function("q35_sigmoid_mul_bf16_kernel").unwrap();
            let mut b = stream.launch_builder(&f);
            b.arg(&xs); b.arg(&gs); b.arg(&out); b.arg(&ni);
            unsafe { b.launch(LaunchConfig { grid_dim: (grid_pairs(n).max(1), 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let got: Vec<u16> = stream.clone_dtoh(&out).unwrap();
            check("q35_sigmoid_mul_bf16", &got, &expect);
        }
        // f32_to_bf16 (n%4 tails incl. n<4)
        for n in [13usize, 3] {
            let x: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.19).collect();
            let xs = stream.clone_htod(&x[..]).unwrap();
            let out = stream.clone_htod(&vec![0xFFFFu16; n][..]).unwrap();
            let ni = n as i32;
            let n4 = (n / 4) as u32;
            let grid = ((n4 + BLOCK - 1) / BLOCK).clamp(1, 2048);
            let f = module.load_function("f32_to_bf16_kernel").unwrap();
            let mut b = stream.launch_builder(&f);
            b.arg(&xs); b.arg(&out); b.arg(&ni);
            unsafe { b.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let got: Vec<u16> = stream.clone_dtoh(&out).unwrap();
            eprintln!("f32_to_bf16 n={n} grid={grid} tail={:#06x}", got[n - 1]);
            check("f32_to_bf16", &got, &x);
        }
        // rmsnorm_batched_bf16 (F5-adjacent sweep extension): odd row
        // width n=7, one block (production grid is per-row), f32 weights.
        {
            let n = 7usize;
            let x: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.43).collect();
            let w = vec![1.0f32; n];
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
            let inv = (ms + 1e-6).sqrt().recip();
            let expect: Vec<f32> = x.iter().map(|v| v * inv).collect();
            let xs = stream.clone_htod(&x[..]).unwrap();
            let ws = stream.clone_htod(&w[..]).unwrap();
            let out = stream.clone_htod(&vec![0xFFFFu16; n][..]).unwrap();
            let (w_ty, ni, stride): (i32, i32, i32) = (0, n as i32, n as i32);
            let eps: f32 = 1e-6;
            let f = module.load_function("rmsnorm_batched_bf16_kernel").unwrap();
            let mut b = stream.launch_builder(&f);
            b.arg(&xs); b.arg(&ws); b.arg(&w_ty); b.arg(&out); b.arg(&ni); b.arg(&eps); b.arg(&stride);
            unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }) }.unwrap();
            let got: Vec<u16> = stream.clone_dtoh(&out).unwrap();
            eprintln!("rmsnorm_batched_bf16 n={n} tail={:#06x}", got[n - 1]);
            check("rmsnorm_batched_bf16", &got, &expect);
        }
    }
}
