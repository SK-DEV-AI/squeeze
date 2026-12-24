//! Persistent worker pool for parallel matvec/matmat row chunks.
//! Design (std-only): condvar job queue + completion latch; workers are
//! spawned once, pinned to the fastest physical cores derived from
//! sched_getaffinity + sysfs topology (never hardcoded ids), and reuse a
//! thread-local quant::Workspace across jobs.
//! Safety contract for Job raw pointers: the submitter blocks until the
//! batch latch reaches zero, so referenced buffers outlive execution;
//! row chunks handed to workers are disjoint.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[derive(Clone, Copy)]
pub enum Job {
    MatVec { ty: u32, weight: usize, wlen: usize, rows: usize, cols: usize, x: usize, y: usize },
    MatMat { ty: u32, weight: usize, rows: usize, cols: usize, x: usize, t: usize,
             y: usize, row_start: usize, row_count: usize },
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
        }
    })
}

struct State {
    queue: VecDeque<Job>,
    pending: usize,
    err: Option<&'static str>,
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
            state: Mutex::new(State { queue: VecDeque::new(), pending: 0, err: None }),
            work: Condvar::new(), done: Condvar::new(),
        });
        let cpus = preferred_cpus();
        for i in 0..nworkers {
            let inner = inner.clone();
            let pin_cpu = cpus.get(i).copied();
            std::thread::Builder::new().name(format!("squeeze-worker-{i}"))
                .spawn(move || worker_loop(inner, pin_cpu))
                .expect("spawn worker");
        }
        Pool { inner }
    }

    /// Submit a batch, block until every job completes. Single-submitter only.
    pub fn submit(&self, jobs: &[Job]) -> Result<(), &'static str> {
        if jobs.is_empty() { return Ok(()); }
        {
            let mut st = self.inner.state.lock().unwrap();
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

fn worker_loop(inner: Arc<Inner>, pin_cpu: Option<usize>) {
    if let Some(cpu) = pin_cpu { pin_to(cpu); }
    loop {
        let job = {
            let mut st = inner.state.lock().unwrap();
            loop {
                if let Some(j) = st.queue.pop_front() { break j; }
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
    P.get_or_init(|| Pool::new(thread_count()))
}

pub fn thread_count() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        // i5-12450H: 4 P-core physical cores; E-cores add little decode
        // bandwidth and their workers are selected only if asked via env.
        std::env::var("SQUEEZE_THREADS").ok().and_then(|v| v.parse().ok())
            .unwrap_or(4).clamp(1, 16)
    })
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
}
