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
use std::sync::atomic::{AtomicU64, Ordering};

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

pub struct SpillTier {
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
        Ok(SpillTier { dir, k_file, v_file, cold_rows, k_row_bytes, v_row_bytes, projected_bytes: projected })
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
}

impl Drop for SpillTier {
    fn drop(&mut self) {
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
