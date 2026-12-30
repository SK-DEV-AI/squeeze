//! Ahead-of-time device-code build: compile src/arch/cuda_kernels.cu to a
//! compressed sm_86 fatbin embedded via include_bytes! under the historical
//! cuda_kernels.cubin filename (loaders pass the bytes straight to
//! cuModuleLoadData via cudarc Ptx::from_binary, which accepts fatbins;
//! the driver decompresses on load). NVRTC remains the fallback when this
//! file is empty (nvcc unavailable at build time) or SQUEEZE_NVRTC=1.
//! A missing nvcc must NOT fail the build — warn and emit an empty cubin.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest_dir.join("src/arch/cuda_kernels.cu");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cubin = out_dir.join("cuda_kernels.cubin");

    println!("cargo:rerun-if-changed=src/arch/cuda_kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    // nvcc candidates: $CUDA_HOME/bin/nvcc, /opt/cuda/bin/nvcc, PATH.
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(home) = std::env::var("CUDA_HOME") {
        if !home.is_empty() {
            candidates.push(PathBuf::from(home).join("bin/nvcc"));
        }
    }
    candidates.push(PathBuf::from("/opt/cuda/bin/nvcc"));
    candidates.push(PathBuf::from("nvcc"));

    let mut spawned = false;
    let mut last_status: Option<std::process::ExitStatus> = None;
    let mut last_stderr = String::new();
    for nvcc in &candidates {
        let out = Command::new(nvcc)
            // Compressed fatbin (sm_86 only) instead of raw cubin: the
            // driver decompresses on cuModuleLoadData (same bytes path in
            // the loaders, which detect fatbin vs cubin by magic). Measured
            // 539KB vs 1566KB raw cubin (-66%) on this tree. Keep the
            // output FILENAME cuda_kernels.cubin so no loader changes.
            .args(["-arch=sm_86", "-fatbin", "--compress-mode=size", "-O3", "-std=c++17", "-o"])
            .arg(&cubin)
            .arg(&src)
            .output();
        match out {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                println!("cargo:warning=nvcc spawn failed ({nvcc:?}): {e}; falling back to runtime NVRTC");
                break;
            }
            Ok(out) => {
                spawned = true;
                last_status = Some(out.status);
                last_stderr = String::from_utf8_lossy(&out.stderr).into_owned();
                if out.status.success() {
                    // Best-effort: surface nvcc warnings without failing.
                    for line in last_stderr.lines() {
                        if line.contains("warning") {
                            println!("cargo:warning=nvcc: {line}");
                        }
                    }
                    return;
                }
                break;
            }
        }
    }

    if spawned {
        // nvcc exists but compilation failed: surface the real error rather
        // than silently masking a broken kernel behind an empty cubin.
        panic!(
            "nvcc failed to compile {} for sm_86 (status {:?}):\n{}",
            src.display(),
            last_status,
            last_stderr
        );
    }

    println!(
        "cargo:warning=nvcc not found (looked in CUDA_HOME, /opt/cuda, PATH); \
         emitting empty cubin — kernels will compile at runtime via NVRTC (slower startup)"
    );
    std::fs::write(&cubin, []).expect("write empty cubin");
}
