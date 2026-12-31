//! Persistent worker pool for parallel matvec/matmat row chunks.
//! Design (std-only): condvar job queue + completion latch; workers are
//! spawned once, pinned to the fastest physical cores derived from
//! sched_getaffinity + sysfs topology (never hardcoded ids), and reuse a
//! thread-local quant::Workspace across jobs.
//! Safety contract for Job raw pointers: the submitter blocks until the
//! batch latch reaches zero, so referenced buffers outlive execution;
//! row chunks handed to workers are disjoint.
//!
//! Phase-aware sizing (audit2 #8): decode (MatVec batches) and prefill
//! (MatMat batches) peak at different thread counts on this hybrid
//! laptop CPU, so the pool is sized to the larger limit and workers at
//! index >= the active phase limit park on the condvar (never spin)
//! until the next batch raises the limit. llama.cpp uses two pools
//! (threadpool + threadpool_batch, `llama_context::set_n_threads`);
//! one pool with a per-batch limit gives the same phase behaviour with
//! a single pinning/workspace population. Batches are homogeneous
//! (matvec submits only MatVec jobs, matmat only MatMat) and submit()
//! blocks, so one limit per batch is race-free; a hypothetical mixed
//! batch takes the larger limit.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[derive(Clone, Copy)]
pub enum Job {
    MatVec { ty: u32, weight: usize, wlen: usize, rows: usize, cols: usize, x: usize, y: usize },
    MatMat { ty: u32, weight: usize, rows: usize, cols: usize, x: usize, t: usize,
             y: usize, row_start: usize, row_count: usize },
    /// Sequential-accumulation GEMM row range (gemma4 generic-path tensors):
    /// same per-element accumulation order as the scoped-thread code it
    /// replaces, so results are bitwise identical; counted as prefill
    /// work for the phase limit.
    SeqRows { ty: u32, weight: usize, cols: usize, row_bytes: usize, x: usize,
              t: usize, rows: usize, y: usize, row_start: usize, row_count: usize },
    /// Parallel-heads attention range for one layer (CPU attn production):
    /// queries t in [t_start, t_start+t_count) at absolute positions
    /// pos0+t, heads [head_start, head_end). Per-(t,head) score/softmax/
    /// accumulation order is IDENTICAL to the serial loops in arch modules
    /// (worker-local scores in Workspace) -> bitwise output. Longitudinal
    /// addressing: q rows [t][q_stride]; KV codes [pos][kv_dim] within the
    /// layer/slot slice (cap = kv_cap stride). t_count==1 = decode (decode
    /// phase limit), >1 = prefill (prefill phase limit).
    /// gate==0: no sigmoid gate; else gate rows at
    /// attn_gate[t*gate_t_stride + head*2*hd + hd .. +hd] (qwen35 qgate).
    AttnHeads { q: usize, q_stride: usize, q_hstride: usize, dst_stride: usize,
                kc: usize, ks: usize, vc: usize, vs: usize,
                attn: usize, gate: usize, gate_t_stride: usize,
                cap: usize, kv_dim: usize, hd: usize, group: usize,
                pos0: usize, t_start: usize, t_count: usize,
                head_start: usize, head_end: usize, window: usize,
                scale_bits: u32, softcap_bits: u32 },
}

thread_local! {
    static WS: RefCell<crate::quant::Workspace> = RefCell::new(crate::quant::Workspace::new());
}

fn execute(job: Job) -> Result<(), &'static str> {
    WS.with(|ws| {
        let mut ws = ws.borrow_mut();
        match job {
            Job::MatVec { ty, weight, wlen, rows, cols, x, y } => {
                let w = unsafe { std::slice::from_raw_parts(weight as *const u8, wlen) };
                let xs = unsafe { std::slice::from_raw_parts(x as *const f32, cols) };
                let ys = unsafe { std::slice::from_raw_parts_mut(y as *mut f32, rows) };
                crate::quant::matvec_scalar(ty, w, rows, cols, xs, ys, &mut ws)
            }
            Job::MatMat { ty, weight, rows, cols, x, t, y, row_start, row_count } =>
                crate::quant::matmat_inner(ty, weight as *const u8, rows, cols,
                                           x as *const f32, t, y as *mut f32, &mut ws,
                                           row_start, row_count),
            Job::SeqRows { ty, weight, cols, row_bytes, x, t, rows, y, row_start, row_count } =>
                crate::quant::matmat_seq_range(ty, weight as *const u8, cols, row_bytes,
                                               x as *const f32, t, rows, y as *mut f32,
                                               &mut ws, row_start, row_count),
            Job::AttnHeads { q, q_stride, q_hstride, dst_stride, kc, ks, vc, vs, attn, gate,
                             gate_t_stride, cap, kv_dim, hd, group, pos0, t_start, t_count,
                             head_start, head_end, window, scale_bits, softcap_bits } =>
                crate::arch::qwen2::attn_heads_range(q, q_stride, q_hstride, dst_stride,
                                                     kc, ks, vc, vs, attn, gate,
                                                     gate_t_stride, cap, kv_dim, hd, group,
                                                     pos0, t_start, t_count, head_start, head_end,
                                                     window,
                                                     f32::from_bits(scale_bits),
                                                     f32::from_bits(softcap_bits), &mut ws),
        }
    })
}

struct State {
    queue: VecDeque<Job>,
    pending: usize,
    err: Option<&'static str>,
    /// Workers with idx < limit may take jobs; others park.
    limit: usize,
}
struct Inner {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
}

pub struct Pool {
    inner: Arc<Inner>,
}

impl Pool {
    pub fn new(nworkers: usize) -> Self {
        let inner = Arc::new(Inner {
            state: Mutex::new(State { queue: VecDeque::new(), pending: 0, err: None, limit: nworkers }),
            work: Condvar::new(), done: Condvar::new(),
        });
        let cpus = pin_order();
        for i in 0..nworkers {
            let inner = inner.clone();
            let pin_cpu = cpus.get(i).copied();
            std::thread::Builder::new().name(format!("squeeze-worker-{i}"))
                .spawn(move || worker_loop(inner, i, pin_cpu))
                .expect("spawn worker");
        }
        Pool { inner }
    }

    /// Submit a batch, block until every job completes. Single-submitter only.
    pub fn submit(&self, jobs: &[Job]) -> Result<(), &'static str> {
        if jobs.is_empty() { return Ok(()); }
        // Phase limit from job kinds (batches are homogeneous in practice;
        // mixed batches take the larger limit so no job can starve).
        let (mut has_mv, mut has_mm) = (false, false);
        for j in jobs {
            match j {
                Job::MatVec { .. } => has_mv = true,
                Job::MatMat { .. } | Job::SeqRows { .. } => has_mm = true,
                // Attention: single-query (decode) counts as decode work,
                // multi-query (prefill) as prefill work.
                Job::AttnHeads { t_count, .. } => if *t_count > 1 { has_mm = true } else { has_mv = true },
            }
        }
        let limit = match (has_mv, has_mm) {
            (true, true) => decode_threads().max(prefill_threads()),
            (false, true) => prefill_threads(),
            _ => decode_threads(),
        }.max(1);
        {
            let mut st = self.inner.state.lock().unwrap();
            st.limit = limit;
            for j in jobs { st.queue.push_back(*j); }
            st.pending += jobs.len();
            self.inner.work.notify_all();
        }
        let mut st = self.inner.state.lock().unwrap();
        while st.pending > 0 {
            st = self.inner.done.wait(st).unwrap();
        }
        st.err.take().map_or(Ok(()), Err)
    }
}

fn worker_loop(inner: Arc<Inner>, idx: usize, pin_cpu: Option<usize>) {
    if let Some(cpu) = pin_cpu { pin_to(cpu); }
    loop {
        let job = {
            let mut st = inner.state.lock().unwrap();
            loop {
                // Park (no spin) while this worker is beyond the active
                // phase limit, even if the queue is non-empty; eligible
                // workers drain the whole queue regardless of job count.
                if idx < st.limit {
                    if let Some(j) = st.queue.pop_front() { break j; }
                }
                st = inner.work.wait(st).unwrap();
            }
        };
        let res = execute(job);
        let mut st = inner.state.lock().unwrap();
        if let Err(e) = res { if st.err.is_none() { st.err = Some(e); } }
        st.pending -= 1;
        if st.pending == 0 { inner.done.notify_all(); }
    }
}

pub fn pool() -> &'static Pool {
    static P: OnceLock<Pool> = OnceLock::new();
    P.get_or_init(|| Pool::new(decode_threads().max(prefill_threads())))
}

/// Legacy fixed thread count (= decode limit), kept for callers that
/// want the pre-phase-split behaviour of `SQUEEZE_THREADS`.
fn env_threads(key: &str) -> Option<usize> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}

/// Decode (MatVec) worker limit. Precedence: SQUEEZE_DECODE_THREADS >
/// SQUEEZE_THREADS (legacy, sets both phases) > built-in default.
/// Default measured on this box (i5-12450H, 8 GiB single-channel DDR4,
/// Qwen3-1.7B Q4_K_M, 541-token prompt + 32 decode, interleaved A/B):
/// decode tok/s 4→8.1, 8→8.9, 12→9.8 — the archive's "decode peaks
/// at 4" was llama.cpp on dual-channel; squeeze's latency-bound
/// matvec keeps scaling to all 12 logical threads here.
///
/// Size-adaptive decode MEASURED NULL 2026-12-27 (thread-defaults
/// lane): sweep {4,6,8,10,12,16} x {0.5B,1.7B,2B} decode+prefill,
/// interleaved >=3 rounds + 16 adjacent pairs. 1.7B/2B peak at 12
/// (t4 paired ratios 0.86/0.85); 0.5B is flat t8-t12 within noise
/// (t10 vs t12 read +1.7% sweep / +3-5% pairs / -7% under heavy
/// desktop load — effect <= noise floor, and the old "~5% slower
/// at 12t than 4t" debt did not reproduce warm: t4 paired 0.98).
/// No >=3% 0.5B decode win exists to key a policy on, so the flat
/// default 12 stays. Field context: llama.cpp defaults are
/// hardware-derived (physical cores; separate -t/-tb), no engine
/// keys thread count on model size. Revisit only with a load-quiet
/// re-measurement showing a robust >=3%.
pub fn decode_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        env_threads("SQUEEZE_DECODE_THREADS")
            .or_else(|| env_threads("SQUEEZE_THREADS"))
            .unwrap_or(12).clamp(1, 16)
    })
}

/// Prefill (MatMat) worker limit. Precedence: SQUEEZE_PREFILL_THREADS >
/// SQUEEZE_THREADS > built-in default. Measured on this box (same
/// bench): prefill tok/s 4→27.9, 8→29.2, 12→31.6 — peaks at all 12
/// logical threads with the freq-ordered pinning (P SMT siblings
/// before E-cores for workers beyond the reps).
pub fn prefill_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        env_threads("SQUEEZE_PREFILL_THREADS")
            .or_else(|| env_threads("SQUEEZE_THREADS"))
            .unwrap_or(12).clamp(1, 16)
    })
}

/// Pin order: fastest physical-core representatives first (decode
/// workers 0..4 land on P-cores as before), then remaining allowed
/// logical CPUs by descending max freq (P SMT siblings before E-cores
/// on this hybrid part), so prefill workers beyond the reps still get
/// distinct CPUs instead of floating.
fn pin_order() -> Vec<usize> {
    let reps = preferred_cpus();
    let mut rest: Vec<usize> = allowed_cpus().into_iter()
        .filter(|c| !reps.contains(c)).collect();
    let freq = |cpu: usize| -> u32 {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq"))
            .ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
    };
    rest.sort_by(|a, b| freq(*b).cmp(&freq(*a)).then(a.cmp(b)));
    let mut out = reps;
    out.extend(rest);
    out
}

// ---- affinity: derive fastest physical cores from the live mask ----

/// Pure selection: one representative (lowest cpu) per SMT sibling group,
/// sorted by max frequency descending, then cpu id.
pub fn select_representatives<F: Fn(usize) -> u32, S: Fn(usize) -> Vec<usize>>(
    allowed: &[usize], freq: F, siblings: S,
) -> Vec<usize> {
    let mut reps: Vec<usize> = Vec::new();
    for &cpu in allowed {
        let group = siblings(cpu);
        let rep = group.iter().copied().filter(|c| allowed.contains(c)).min().unwrap_or(cpu);
        if !reps.contains(&rep) { reps.push(rep); }
    }
    reps.sort_by(|a, b| freq(*b).cmp(&freq(*a)).then(a.cmp(b)));
    reps
}

fn allowed_cpus() -> Vec<usize> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    if rc != 0 { return (0..12).collect(); }
    (0..1024).filter(|&i| unsafe { libc::CPU_ISSET(i, &set) }).collect()
}

fn pin_to(cpu: usize) {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    unsafe {
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Fastest physical-core representatives among allowed CPUs (sysfs topology).
pub fn preferred_cpus() -> Vec<usize> {
    let allowed = allowed_cpus();
    let freq = |cpu: usize| -> u32 {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq"))
            .ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
    };
    let siblings = |cpu: usize| -> Vec<usize> {
        let parse_list = |s: &str| -> Vec<usize> {
            let mut out = Vec::new();
            for part in s.trim().split(',') {
                if let Some((a, b)) = part.split_once('-') {
                    if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                        out.extend(a..=b);
                    }
                } else if let Ok(v) = part.parse::<usize>() { out.push(v); }
            }
            out
        };
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            .map(|s| parse_list(&s)).unwrap_or_else(|_| vec![cpu])
    };
    select_representatives(&allowed, freq, siblings)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selects_p_core_representatives() {
        // Synthetic Alder Lake: P cores (0,1)(2,3)(4,5)(6,7) @4400, E @3300.
        let allowed: Vec<usize> = (0..12).collect();
        let freq = |c: usize| if c < 8 { 4400 } else { 3300 };
        let siblings = |c: usize| {
            if c < 8 { let b = c & !1; vec![b, b + 1] } else { vec![c] }
        };
        let reps = select_representatives(&allowed, freq, siblings);
        assert_eq!(&reps[..4], &[0, 2, 4, 6]);
        assert_eq!(reps.len(), 8);
    }
    #[test]
    fn preferred_cpus_nonempty_on_this_host() {
        let cpus = preferred_cpus();
        assert!(!cpus.is_empty());
        assert!(cpus.contains(&0)); // cpu0 is a P-core representative here
    }
    #[test]
    fn pin_order_starts_with_reps_no_duplicates() {
        let reps = preferred_cpus();
        let order = pin_order();
        assert!(order.len() >= reps.len());
        assert_eq!(&order[..reps.len()], &reps[..]);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), order.len(), "pin_order has duplicates");
    }
    #[test]
    fn parked_workers_do_not_deadlock_batch() {
        // Pool larger than the decode limit: workers beyond the limit
        // park, eligible workers drain the batch, submit returns.
        let pool = Pool::new(8);
        let w: Vec<f32> = (0..16).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
        let x: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let mut y = vec![0.0f32; 4];
        let jobs = [Job::MatVec {
            ty: 0, weight: w.as_ptr() as usize, wlen: w.len() * 4, rows: 4, cols: 4,
            x: x.as_ptr() as usize, y: y.as_mut_ptr() as usize,
        }];
        pool.submit(&jobs).unwrap();
        assert_eq!(y, x);
    }
}
