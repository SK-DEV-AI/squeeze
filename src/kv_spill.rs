//! SSD cold tier for windowed-KV (cuda_qwen2): packed cold rows (K7/V5
//! bytes, identical to the GPU-resident cold layout) spilled to local
//! files when the GPU-resident cold tier would exceed the VRAM budget.
//!
//! Design (host-side only; kernels unchanged):
//! - Two files (K and V), one row-major region per layer:
//!   offset(layer,row) = (layer * cold_rows + row) * row_bytes.
//!   Files are pre-sized sparse (`set_len`) at open; rows are written with
//!   `pwrite` at demote time and read back with `pread` at fetch time.
//!   The move is LOSSLESS: packed bytes on disk are exact copies of what
//!   the GPU cold buffers would hold, so outputs are byte-identical to
//!   the no-spill path at the same context (verified by greedy compares).
//! - Guardrails: projected size checked against an env cap
//!   (`SQUEEZE_KV_SPILL_MAX_BYTES`, default 16 GiB) AND free disk space
//!   (statvfs) at open — both fail loudly before any computation.
//! - Lifecycle: one directory per CudaQwen2 instance under
//!   `SQUEEZE_KV_SPILL_DIR` (default `$XDG_CACHE_HOME/squeeze/kv-spill`
//!   or `~/.cache/squeeze/kv-spill`) named by pid + counter; removed
//!   best-effort on Drop. A crashed server leaves the directory behind
//!   (harmless orphan; next start uses a fresh one).

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender};

pub type Res<T> = Result<T, String>;

/// Default max spill size (both files combined), env-overridable.
pub const DEFAULT_MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024;

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Free bytes on the filesystem containing `path` (statvfs; 0 on error).
fn free_bytes(path: &std::path::Path) -> u64 {
    let cpath = std::ffi::CString::new(path.to_str().unwrap_or(".")).unwrap_or_default();
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut st) };
    if rc != 0 { return 0; }
    (st.f_bavail as u64).saturating_mul(st.f_frsize as u64)
}

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(0);

struct PrefetchReq { seq: u64, layer: usize, row0: usize, n: usize }

/// Background reader thread for the spill tier (async prefetch).
/// Requests flow main→reader over an unbounded channel (tiny structs,
/// never blocks the submitter); results flow back over a bounded
/// channel (16 in flight ≈ ≤64MB host buffers) so memory stays capped
/// and backpressure propagates to the reader. Single reader = strict
/// FIFO order; `wait(seq)` discards stale results (seq < wanted) so an
/// abandoned token's leftovers can never contaminate later waits.
/// Cancellation: `stop` flag checked on timeouts (≤20ms) — Drop joins
/// promptly even with a full queue.
pub struct Prefetcher {
    tx: Option<std::sync::mpsc::Sender<PrefetchReq>>,
    rx: Option<Receiver<(u64, Res<(Vec<u8>, Vec<u8>)>)>>,
    stop: std::sync::Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    next_seq: AtomicU64,
}

/// Max prefetched results buffered host-side.
const PREFETCH_INFLIGHT: usize = 16;

impl Prefetcher {
    fn spawn(k_file: File, v_file: File, cold_rows: usize, k_row_bytes: usize, v_row_bytes: usize) -> Self {
        let (req_tx, req_rx) = std::sync::mpsc::channel::<PrefetchReq>();
        let (res_tx, res_rx) = std::sync::mpsc::sync_channel::<(u64, Res<(Vec<u8>, Vec<u8>)>)>(PREFETCH_INFLIGHT);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let handle = std::thread::Builder::new().name("squeeze-kv-prefetch".into())
            .spawn(move || {
                let off = |layer: usize, row: usize, rb: usize| ((layer * cold_rows + row) * rb) as u64;
                loop {
                    if stop_t.load(Ordering::Relaxed) { break; }
                    let req = match req_rx.recv_timeout(std::time::Duration::from_millis(20)) {
                        Ok(r) => r,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    };
                    let read_one = |f: &File, rowb: usize| -> Res<Vec<u8>> {
                        let mut buf = vec![0u8; req.n * rowb];
                        f.read_exact_at(&mut buf, off(req.layer, req.row0, rowb))
                            .map_err(|e| format!("kv-spill prefetch read layer{} row{}: {e}", req.layer, req.row0))?;
                        Ok(buf)
                    };
                    let item = (req.seq, read_one(&k_file, k_row_bytes).and_then(|k| {
                        read_one(&v_file, v_row_bytes).map(|v| (k, v))
                    }));
                    // Bounded result channel: try_send retry loop so the
                    // stop flag stays responsive (Drop must join fast).
                    let mut item = Some(item);
                    let mut dead = false;
                    while let Some(it) = item.take() {
                        match res_tx.try_send(it) {
                            Ok(()) => {}
                            Err(std::sync::mpsc::TrySendError::Full(it2)) => {
                                if stop_t.load(Ordering::Relaxed) { dead = true; break; }
                                std::thread::sleep(std::time::Duration::from_millis(2));
                                item = Some(it2);
                            }
                            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => { dead = true; break; }
                        }
                    }
                    if dead { break; }
                }
            })
            .expect("spawn kv-prefetch thread");
        Prefetcher {
            tx: Some(req_tx),
            rx: Some(res_rx),
            stop,
            handle: Some(handle),
            next_seq: AtomicU64::new(0),
        }
    }

    /// Enqueue a read; returns its ticket. Never blocks (unbounded reqs).
    pub fn submit(&self, layer: usize, row0: usize, n: usize) -> Res<u64> {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let tx = self.tx.as_ref().ok_or("kv-spill prefetch: shutdown")?;
        tx.send(PrefetchReq { seq, layer, row0, n })
            .map_err(|_| "kv-spill prefetch: reader thread exited".to_string())?;
        Ok(seq)
    }

    /// Wait for ticket `seq`, discarding any stale earlier results
    /// (abandoned tokens). FIFO single producer ⇒ seqs arrive in order.
    pub fn wait(&self, seq: u64) -> Res<(Vec<u8>, Vec<u8>)> {
        let rx = self.rx.as_ref().ok_or("kv-spill prefetch: shutdown")?;
        loop {
            let (s, res) = rx.recv().map_err(|_| "kv-spill prefetch: reader thread exited".to_string())?;
            if s == seq { return res; }
            if s > seq {
                return Err(format!("kv-spill prefetch: out-of-order result {s} waiting {seq}"));
            }
            // s < seq: stale (abandoned submit) — discard.
        }
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.request_stop();
        self.tx.take();
        self.rx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct SpillTier {
    /// Async reader (None when SQUEEZE_KV_SPILL_PREFETCH=0 or spawn
    /// failed — sync read_rows path then applies, unchanged semantics).
    prefetcher: Option<Prefetcher>,
    dir: PathBuf,
    k_file: File,
    v_file: File,
    /// Rows per layer (file stride in rows).
    pub cold_rows: usize,
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    /// Total projected bytes (both files at full size).
    pub projected_bytes: u64,
}

impl SpillTier {
    /// Create the tier for `nl` layers × `cold_rows` rows per layer.
    /// Fails loudly on cap/disk-space violations (never silently truncates).
    pub fn create(nl: usize, cold_rows: usize, k_row_bytes: usize, v_row_bytes: usize) -> Res<Self> {
        let max_bytes = env_u64("SQUEEZE_KV_SPILL_MAX_BYTES", DEFAULT_MAX_BYTES);
        let projected: u128 = (nl as u128) * (cold_rows as u128)
            * ((k_row_bytes + v_row_bytes) as u128);
        if projected > u128::from(u64::MAX) {
            return Err("kv-spill: projected size overflows u64".into());
        }
        let projected = projected as u64;
        if projected > max_bytes {
            return Err(format!(
                "kv-spill: projected cold tier {projected} bytes exceeds \
                 SQUEEZE_KV_SPILL_MAX_BYTES={max_bytes} (raise the cap or the device budget)"));
        }
        let base: PathBuf = match std::env::var_os("SQUEEZE_KV_SPILL_DIR") {
            Some(d) if !d.is_empty() => PathBuf::from(d),
            _ => {
                let cache = std::env::var_os("XDG_CACHE_HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| {
                        let home = std::env::var_os("HOME").unwrap_or_default();
                        PathBuf::from(home).join(".cache")
                    });
                cache.join("squeeze").join("kv-spill")
            }
        };
        std::fs::create_dir_all(&base)
            .map_err(|e| format!("kv-spill: cannot create {}: {e}", base.display()))?;
        let free = free_bytes(&base);
        if free > 0 && projected > free {
            return Err(format!(
                "kv-spill: projected {projected} bytes > free disk {free} bytes at {} \
                 (free space or shrink --ctx)", base.display()));
        }
        let uniq = SPILL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("pid{}-{}", std::process::id(), uniq));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("kv-spill: cannot create {}: {e}", dir.display()))?;
        let rw = |name: &str| -> Res<File> {
            std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true)
                .open(dir.join(name))
                .map_err(|e| format!("kv-spill: create {name}: {e}"))
        };
        let k_file = rw("k.lo.bin")?;
        let v_file = rw("v.lo.bin")?;
        let k_size = (nl * cold_rows * k_row_bytes) as u64;
        let v_size = (nl * cold_rows * v_row_bytes) as u64;
        k_file.set_len(k_size).map_err(|e| format!("kv-spill: set_len k: {e}"))?;
        v_file.set_len(v_size).map_err(|e| format!("kv-spill: set_len v: {e}"))?;
        eprintln!("squeeze: kv-spill tier at {} ({} layers x {} cold rows, {:.2} GiB projected)",
            dir.display(), nl, cold_rows, projected as f64 / (1024.0 * 1024.0 * 1024.0));
        // Async prefetcher (reader thread). Fail-open: cloning handles
        // or spawning is best-effort — the sync path below stays correct.
        let prefetch_off = std::env::var_os("SQUEEZE_KV_SPILL_PREFETCH")
            .map(|v| v == "0").unwrap_or(false);
        let prefetcher = if prefetch_off {
            None
        } else {
            match (k_file.try_clone(), v_file.try_clone()) {
                (Ok(kc), Ok(vc)) => Some(Prefetcher::spawn(kc, vc, cold_rows, k_row_bytes, v_row_bytes)),
                (kres, vres) => {
                    eprintln!("squeeze: kv-spill prefetch unavailable ({:?} / {:?}); synchronous fetch",
                        kres.err(), vres.err());
                    None
                }
            }
        };
        Ok(SpillTier { prefetcher, dir, k_file, v_file, cold_rows, k_row_bytes, v_row_bytes, projected_bytes: projected })
    }

    fn off(&self, layer: usize, row: usize, row_bytes: usize) -> u64 {
        ((layer * self.cold_rows + row) * row_bytes) as u64
    }

    /// Write packed rows [row0, row0+n) for `layer` from host buffers.
    /// `k`/`v` must be exactly n*k_row_bytes / n*v_row_bytes bytes.
    pub fn write_rows(&self, layer: usize, row0: usize, k: &[u8], v: &[u8]) -> Res<()> {
        if k.len() % self.k_row_bytes.max(1) != 0 || v.len() % self.v_row_bytes.max(1) != 0 {
            return Err("kv-spill: write_rows chunk not row-aligned".into());
        }
        let n = k.len() / self.k_row_bytes.max(1);
        if n == 0 { return Ok(()); }
        if v.len() / self.v_row_bytes.max(1) != n {
            return Err("kv-spill: k/v row count mismatch".into());
        }
        self.k_file.write_all_at(k, self.off(layer, row0, self.k_row_bytes))
            .map_err(|e| format!("kv-spill: write k layer{layer} row{row0}: {e}"))?;
        self.v_file.write_all_at(v, self.off(layer, row0, self.v_row_bytes))
            .map_err(|e| format!("kv-spill: write v layer{layer} row{row0}: {e}"))?;
        Ok(())
    }

    /// Read packed rows [row0, row0+n) for `layer` into fresh buffers.
    pub fn read_rows(&self, layer: usize, row0: usize, n: usize) -> Res<(Vec<u8>, Vec<u8>)> {
        let mut k = vec![0u8; n * self.k_row_bytes];
        let mut v = vec![0u8; n * self.v_row_bytes];
        self.k_file.read_exact_at(&mut k, self.off(layer, row0, self.k_row_bytes))
            .map_err(|e| format!("kv-spill: read k layer{layer} row{row0}: {e}"))?;
        self.v_file.read_exact_at(&mut v, self.off(layer, row0, self.v_row_bytes))
            .map_err(|e| format!("kv-spill: read v layer{layer} row{row0}: {e}"))?;
        Ok((k, v))
    }

    pub fn dir(&self) -> &std::path::Path { &self.dir }

    /// Is the async prefetcher running?
    pub fn prefetch_enabled(&self) -> bool { self.prefetcher.is_some() }

    /// Submit an async read of rows [row0, row0+n) for `layer`.
    /// Returns the ticket to pass to `prefetch_wait`, or None when
    /// prefetch is disabled (caller falls back to sync `read_rows`).
    pub fn prefetch_submit(&self, layer: usize, row0: usize, n: usize) -> Res<Option<u64>> {
        match &self.prefetcher {
            None => Ok(None),
            Some(p) => Ok(Some(p.submit(layer, row0, n)?)),
        }
    }

    /// Wait for a submitted ticket's rows (discards stale earlier
    /// results from abandoned submits — see Prefetcher::wait).
    pub fn prefetch_wait(&self, seq: u64) -> Res<(Vec<u8>, Vec<u8>)> {
        match &self.prefetcher {
            None => Err("kv-spill prefetch: not enabled".into()),
            Some(p) => p.wait(seq),
        }
    }
}

impl Drop for SpillTier {
    fn drop(&mut self) {
        // Stop the reader first so no reads race the unlink; the
        // Prefetcher's own Drop joins it promptly (≤~40ms worst case).
        if let Some(p) = &self.prefetcher { p.request_stop(); }
        // Best-effort cleanup; files close with the handles. An orphaned
        // directory after a crash is harmless (fresh name next start).
        let _ = io::Error::last_os_error();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_roundtrip_and_layout() {
        let dir = std::env::temp_dir().join(format!("squeeze-kvspill-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        unsafe { std::env::set_var("SQUEEZE_KV_SPILL_DIR", &dir) };
        let t = SpillTier::create(2, 16, 30, 22).unwrap();
        let k: Vec<u8> = (0..5 * 30).map(|i| (i % 251) as u8).collect();
        let v: Vec<u8> = (0..5 * 22).map(|i| (255 - (i % 251)) as u8).collect();
        t.write_rows(1, 3, &k, &v).unwrap();
        let (k2, v2) = t.read_rows(1, 3, 5).unwrap();
        assert_eq!(k2, k);
        assert_eq!(v2, v);
        // Untouched rows read back as zeros (sparse pre-size).
        let (kz, _) = t.read_rows(0, 0, 4).unwrap();
        assert!(kz.iter().all(|&b| b == 0));
        let spill_dir = t.dir().to_path_buf();
        drop(t);
        assert!(!spill_dir.exists(), "drop must clean the spill dir");
        unsafe { std::env::remove_var("SQUEEZE_KV_SPILL_DIR") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefetch_order_stale_skip_and_cancel() {
        let dir = std::env::temp_dir().join(format!("squeeze-kvspill-pf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        unsafe { std::env::set_var("SQUEEZE_KV_SPILL_DIR", &dir) };
        unsafe { std::env::remove_var("SQUEEZE_KV_SPILL_PREFETCH") };
        let t = SpillTier::create(2, 64, 30, 22).unwrap();
        assert!(t.prefetch_enabled(), "prefetcher should default on");
        // Seed known rows in both layers.
        for layer in 0..2usize {
            let k: Vec<u8> = (0..64 * 30).map(|i| (i % 251) as u8).collect();
            let v: Vec<u8> = (0..64 * 22).map(|i| (255 - (i % 251)) as u8).collect();
            t.write_rows(layer, 0, &k, &v).unwrap();
        }
        // In-order submits/waits match direct reads.
        let mut tickets = Vec::new();
        for i in 0..20usize {
            let layer = i % 2;
            let row0 = (i * 3) % 48;
            tickets.push((layer, row0, t.prefetch_submit(layer, row0, 8).unwrap().unwrap()));
        }
        for (layer, row0, seq) in &tickets {
            let (k, v) = t.prefetch_wait(*seq).unwrap();
            let (ek, ev) = t.read_rows(*layer, *row0, 8).unwrap();
            assert_eq!(k, ek, "prefetch k mismatch layer{layer} row{row0}");
            assert_eq!(v, ev, "prefetch v mismatch layer{layer} row{row0}");
        }
        // Stale-skip: submit 3, wait only the last.
        let s0 = t.prefetch_submit(0, 0, 4).unwrap().unwrap();
        let s1 = t.prefetch_submit(1, 4, 4).unwrap().unwrap();
        let s2 = t.prefetch_submit(0, 8, 4).unwrap().unwrap();
        assert!(s0 < s1 && s1 < s2);
        let (k, _) = t.prefetch_wait(s2).unwrap();
        let (ek, _) = t.read_rows(0, 8, 4).unwrap();
        assert_eq!(k, ek, "wait-to-seq must skip stale results and land on the right ticket");
        // Cancellation: flood submits, never wait, drop must join promptly
        // (test completion is the assertion — a hang fails the suite).
        for _ in 0..200 {
            let _ = t.prefetch_submit(0, 0, 16).unwrap();
        }
        let tdir = t.dir().to_path_buf();
        drop(t);
        assert!(!tdir.exists());
        unsafe { std::env::remove_var("SQUEEZE_KV_SPILL_DIR") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spill_cap_is_loud() {
        let dir = std::env::temp_dir().join(format!("squeeze-kvspill-cap-{}", std::process::id()));
        unsafe { std::env::set_var("SQUEEZE_KV_SPILL_DIR", &dir) };
        unsafe { std::env::set_var("SQUEEZE_KV_SPILL_MAX_BYTES", "1024") };
        let r = SpillTier::create(28, 100000, 960, 704);
        assert!(r.is_err(), "over-cap projection must error loudly");
        unsafe { std::env::remove_var("SQUEEZE_KV_SPILL_MAX_BYTES") };
        unsafe { std::env::remove_var("SQUEEZE_KV_SPILL_DIR") };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
