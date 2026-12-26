use squeeze::config::ArchConfig;
use squeeze::gguf;
use squeeze::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::time::Instant;

fn main() {
    std::process::exit(real_main());
}

fn usage() -> ! {
    eprintln!("squeeze — from-scratch inference for i5-12450H + RTX 2050 (SM86)\n");
    eprintln!("usage:");
    eprintln!("  squeeze inspect <model.gguf> [--max-tensors N]");
    eprintln!("  squeeze config <model.gguf>");
    eprintln!("  squeeze tokenize <model.gguf> <text...>");
    eprintln!("  squeeze run <model.gguf> <max_tokens> <prompt...>");
    eprintln!("  squeeze serve <model.gguf> [--port N] [--ctx N]");
    eprintln!("  squeeze convert <hf-dir> <out.gguf>");
    eprintln!("  squeeze version");
    std::process::exit(2);
}

fn real_main() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("version") | Some("--version") => {
            println!("squeeze {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("config") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            match run_config(std::path::Path::new(path)) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("dequant") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let name = args.get(3).unwrap_or_else(|| usage());
            let row: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            match run_dequant(std::path::Path::new(path), name, row) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("convert") => {
            let dir = args.get(2).unwrap_or_else(|| usage());
            let out = args.get(3).unwrap_or_else(|| usage());
            match squeeze::safetensors::convert(std::path::Path::new(dir), std::path::Path::new(out)) {
                Ok(r) => {
                    println!("converted {dir} ({}) -> {out}: {} tensors, {} tensor bytes, {} tokenizer tokens",
                        r.arch, r.tensors, r.bytes, r.tokenizer_tokens);
                    0
                }
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("serve") => {
            let opt = |name: &str, default: usize| -> usize {
                args.iter().position(|a| a == name)
                    .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(default)
            };
            let port = opt("--port", 8080) as u16;
            let ctx = opt("--ctx", 4096);
            let cuda = args.iter().any(|a| a == "--cuda")
                || std::env::var_os("SQUEEZE_CUDA").is_some_and(|v| v != "0");
            // Positional args (skipping flag values) are model paths; several
            // may be given for multi-model serving (routed by `model` field).
            let mut paths: Vec<std::path::PathBuf> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--port" | "--ctx" => { i += 2; }
                    "--cuda" => { i += 1; }
                    other => { paths.push(std::path::PathBuf::from(other)); i += 1; }
                }
            }
            if paths.is_empty() { usage(); }
            match squeeze::server::run(&paths, port, ctx, cuda) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("run") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let max_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
            let prompt = args[4..].join(" ");
            match run_generate(std::path::Path::new(path), &prompt, max_tokens) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("tokenize") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let text = args[3..].join(" ");
            match run_tokenize(std::path::Path::new(path), &text) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("inspect") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let max_t: usize = args.iter().position(|a| a == "--max-tensors")
                .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(16);
            match inspect(std::path::Path::new(path), max_t) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        _ => usage(),
    }
}

fn run_dequant(path: &std::path::Path, name: &str, row: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    let m = gguf::Model::open(path)?;
    let t = m.tensor(name).ok_or_else(|| format!("no tensor {name}"))?;
    let cols = t.dims[0] as usize;
    let rows = if t.n_dims > 1 { t.dims[1] as usize } else { 1 };
    if row >= rows { return Err(format!("row {row} >= {rows}").into()); }
    let (per, bb, _) = gguf::type_block(t.ty).unwrap();
    let row_bytes = cols / per as usize * bb as usize;
    let bytes = m.tensor_bytes(t);
    let mut out = vec![0f32; cols];
    squeeze::quant::dequant_row(t.ty, &bytes[row * row_bytes..(row + 1) * row_bytes], &mut out)?;
    println!("{name} type={} dims={:?} row={row} first:", t.type_name(), &t.dims[..t.n_dims as usize]);
    for (i, v) in out.iter().enumerate() { println!("  [{i}] {v:.6}"); }
    Ok(())
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32).unwrap_or(0)
}

fn run_generate_cuda_gemma(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::cuda_gemma::CudaGemma;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = CudaGemma::new(m, cfg, total_ctx)?;
    eprintln!("loaded prompt_tokens={} (greedy, CUDA gemma SM86)", prompt_ids.len());
    let t_pre = Instant::now();
    let mut next_id: u32;
    {
        let logits = model.forward_prompt_cuda(&prompt_ids, 0)?;
        next_id = argmax(&logits);
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    let mut pos = prompt_ids.len();
    for _ in 0..max_tokens {
        if Some(next_id) == tok.eos_id { generated += 1; break; }
        print!("{}", tok.decode(&[next_id]));
        stdout.lock().flush().ok();
        generated += 1;
        if generated >= max_tokens { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(&logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate_cuda_moe(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::cuda_qwen3moe::CudaQwen3Moe;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = CudaQwen3Moe::new(m, cfg, total_ctx)?;
    eprintln!("loaded prompt_tokens={} (greedy, CUDA qwen3moe SM86)", prompt_ids.len());
    let t_pre = Instant::now();
    let mut next_id: u32;
    {
        let logits = model.forward_prompt_cuda(&prompt_ids, 0)?;
        next_id = argmax(&logits);
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    let mut pos = prompt_ids.len();
    for _ in 0..max_tokens {
        if Some(next_id) == tok.eos_id { generated += 1; break; }
        print!("{}", tok.decode(&[next_id]));
        stdout.lock().flush().ok();
        generated += 1;
        if generated >= max_tokens { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(&logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate_cuda_qwen35(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::cuda_qwen35::CudaQwen35;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = CudaQwen35::new(m, cfg, total_ctx)?;
    eprintln!("loaded prompt_tokens={} (greedy, CUDA qwen35/GDN SM86)", prompt_ids.len());
    let t_pre = Instant::now();
    let mut next_id: u32;
    {
        let logits = model.forward_prompt_cuda(&prompt_ids, 0)?;
        next_id = argmax(&logits);
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    let mut pos = prompt_ids.len();
    for _ in 0..max_tokens {
        if Some(next_id) == tok.eos_id { generated += 1; break; }
        print!("{}", tok.decode(&[next_id]));
        stdout.lock().flush().ok();
        generated += 1;
        if generated >= max_tokens { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(&logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate_hybrid(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize, split: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::cuda_qwen2::HybridQwen2;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = HybridQwen2::new(m, cfg, total_ctx, split)?;
    eprintln!("loaded prompt_tokens={} (greedy, hybrid CPU+GPU split={split})", prompt_ids.len());
    let t_pre = Instant::now();
    let mut pos = prompt_ids.len();
    let mut next_id: u32 = {
        let logits = model.forward_prompt_h(&prompt_ids, 0, false)?;
        argmax(&logits)
    };
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    for _ in 0..max_tokens {
        if Some(next_id) == tok.eos_id { generated += 1; break; }
        print!("{}", tok.decode(&[next_id]));
        stdout.lock().flush().ok();
        generated += 1;
        if generated >= max_tokens { break; }
        let logits = model.forward_token_h(next_id, pos)?;
        pos += 1;
        next_id = argmax(&logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate_cuda(path: &std::path::Path, prompt: &str, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::cuda_qwen2::CudaQwen2;
    use std::io::Write;
    let t0 = Instant::now();
    let m = gguf::Model::open(path)?;
    let cfg = ArchConfig::from_model(&m).map_err(|e| e.to_string())?;
    let mut tok = Tokenizer::from_model(&m)?;
    let prompt_ids = tok.encode(prompt, true);
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    if total_ctx > cfg.context_length as usize { return Err("prompt+gen exceeds context".into()); }
    if cfg.arch == "qwen3moe" {
        if let Ok(k) = std::env::var("SQUEEZE_GPU_LAYERS") {
            if let Ok(k) = k.parse::<usize>() {
                let nl = cfg.block_count as usize;
                if k > 0 && k < nl {
                    return Err("qwen3moe: hybrid GPU-layer split not implemented; use full CUDA or SQUEEZE_GPU_LAYERS=0 (CPU)".into());
                }
            }
        }
        return run_generate_cuda_moe(&m, cfg, tok, prompt_ids, max_tokens);
    }
    if matches!(cfg.arch.as_str(), "gemma2" | "gemma3") {
        return run_generate_cuda_gemma(&m, cfg, tok, prompt_ids, max_tokens);
    }
    if let Ok(k) = std::env::var("SQUEEZE_GPU_LAYERS") {
        if let Ok(k) = k.parse::<usize>() {
            let nl = cfg.block_count as usize;
            if k > 0 && k < nl {
                return run_generate_hybrid(&m, cfg, tok, prompt_ids, max_tokens, k);
            }
        }
    }
    if cfg.arch == "qwen35" {
        return run_generate_cuda_qwen35(&m, cfg, tok, prompt_ids, max_tokens);
    }
    let mut model = CudaQwen2::new(&m, cfg, total_ctx)?;
    eprintln!("loaded {:?} prompt_tokens={} (greedy, CUDA SM86)", t0.elapsed(), prompt_ids.len());
    let t_pre = Instant::now();
    let mut next_id: u32;
    {
        let logits = model.forward_prompt_cuda(&prompt_ids, 0)?;
        if std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
            eprintln!("prompt logits[0..3]={:?} argmax={}", &logits[..3], argmax(&logits));
        }
        next_id = argmax(&logits);
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    let mut pos = prompt_ids.len();
    for _ in 0..max_tokens {
        if Some(next_id) == tok.eos_id { generated += 1; break; }
        print!("{}", tok.decode(&[next_id]));
        stdout.lock().flush().ok();
        generated += 1;
        if generated >= max_tokens { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(&logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(line) = status.lines().find(|l| l.starts_with("VmHWM:")) {
            eprintln!("peak_rss: {}", line);
        }
    }
    Ok(())
}

fn run_generate_qwen35(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::qwen35::Qwen35;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = Qwen35::new(m, cfg, total_ctx)?;
    eprintln!("loaded prompt_tokens={} (greedy, CPU qwen35/GDN)", prompt_ids.len());
    let t_pre = Instant::now();
    let mut pos = prompt_ids.len();
    let mut next_id: u32 = {
        let logits = model.forward_prompt(&prompt_ids, 0)?;
        argmax(logits)
    };
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    for _ in 0..max_tokens {
        let text = tok.decode(&[next_id]);
        print!("{text}");
        stdout.lock().flush().ok();
        generated += 1;
        if Some(next_id) == tok.eos_id { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate_gemma(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::gemma::Gemma;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = Gemma::new(m, cfg, total_ctx)?;
    eprintln!("loaded prompt_tokens={} (greedy, CPU gemma)", prompt_ids.len());
    let t_pre = Instant::now();
    let mut pos = prompt_ids.len();
    let mut next_id: u32 = {
        let logits = model.forward_prompt(&prompt_ids, 0)?;
        argmax(logits)
    };
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    for _ in 0..max_tokens {
        let text = tok.decode(&[next_id]);
        print!("{text}");
        stdout.lock().flush().ok();
        generated += 1;
        if Some(next_id) == tok.eos_id { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate_moe(m: &gguf::Model, cfg: ArchConfig, mut tok: Tokenizer<'_>, prompt_ids: Vec<u32>, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    use squeeze::arch::qwen3moe::Qwen3Moe;
    use std::io::Write;
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    let mut model = Qwen3Moe::new(m, cfg, total_ctx)?;
    eprintln!("loaded prompt_tokens={} (greedy, CPU qwen3moe)", prompt_ids.len());
    let t_pre = Instant::now();
    let mut pos = prompt_ids.len();
    let mut next_id: u32 = {
        let logits = model.forward_prompt(&prompt_ids, 0)?;
        argmax(logits)
    };
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    for _ in 0..max_tokens {
        let text = tok.decode(&[next_id]);
        print!("{text}");
        stdout.lock().flush().ok();
        generated += 1;
        if Some(next_id) == tok.eos_id { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    Ok(())
}

fn run_generate(path: &std::path::Path, prompt: &str, max_tokens: usize)
    -> Result<(), Box<dyn std::error::Error>>
{
    if std::env::var_os("SQUEEZE_CUDA").is_some_and(|v| v != "0") {
        return run_generate_cuda(path, prompt, max_tokens);
    }
    use squeeze::arch::qwen2::Qwen2;
    use std::io::Write;
    let t0 = Instant::now();
    let m = gguf::Model::open(path)?;
    let cfg = ArchConfig::from_model(&m).map_err(|e| e.to_string())?;
    let mut tok = Tokenizer::from_model(&m)?;
    let prompt_ids = tok.encode(prompt, true);
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    if total_ctx > cfg.context_length as usize { return Err("prompt+gen exceeds context".into()); }
    if matches!(cfg.arch.as_str(), "gemma2" | "gemma3") {
        return run_generate_gemma(&m, cfg, tok, prompt_ids, max_tokens);
    }
    if cfg.arch == "qwen35" {
        return run_generate_qwen35(&m, cfg, tok, prompt_ids, max_tokens);
    }
    if cfg.arch == "qwen3moe" {
        return run_generate_moe(&m, cfg, tok, prompt_ids, max_tokens);
    }
    let mut model = Qwen2::new(&m, cfg, total_ctx)?;
    eprintln!("loaded {:?} prompt_tokens={} (greedy, CPU scalar)", t0.elapsed(), prompt_ids.len());
    let t_pre = Instant::now();
    let mut pos = prompt_ids.len();
    let mut next_id: u32 = {
        let logits = model.forward_prompt(&prompt_ids, 0)?;
        argmax(logits)
    };
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(&prompt_ids));
    let stdout = std::io::stdout();
    for _ in 0..max_tokens {
        let text = tok.decode(&[next_id]);
        print!("{text}");
        stdout.lock().flush().ok();
        generated += 1;
        if Some(next_id) == tok.eos_id { break; }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(line) = status.lines().find(|l| l.starts_with("VmHWM:")) {
            eprintln!("peak_rss: {}", line);
        }
    }
    Ok(())
}

fn run_config(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let m = gguf::Model::open(path)?;
    let c = ArchConfig::from_model(&m).map_err(|e| e.to_string())?;
    println!("{c:#?}");
    println!("head_dim={}  (config parse {:?})", c.head_dim(), t0.elapsed());
    Ok(())
}

fn run_tokenize(path: &std::path::Path, text: &str) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let m = gguf::Model::open(path)?;
    let mut tok = Tokenizer::from_model(&m)?;
    let load = t0.elapsed();
    let ids = tok.encode(text, true);
    let back = tok.decode(&ids);
    let t1 = Instant::now();
    let ids2 = tok.encode(text, true);
    println!("load: {:?}  encode: {:?}  encode(cached words): {:?}",
        load, t1.elapsed(), { let s = Instant::now(); let _ = tok.encode(text, true); s.elapsed() });
    println!("ids ({}): {:?}", ids.len(), ids);
    println!("decoded: {:?}", back);
    assert_eq!(ids, ids2);
    Ok(())
}

fn inspect(path: &std::path::Path, max_t: usize) -> gguf::Result<()> {
    let t0 = Instant::now();
    let m = gguf::Model::open(path)?;
    let parse = t0.elapsed();
    let arch = m.get_str("general.architecture").unwrap_or("?");
    let name = m.get_str("general.name").unwrap_or("");
    println!("file:        {}", path.display());
    println!("size:        {} bytes (mmap, resident on demand)", m.bytes().len());
    println!("gguf v{}  alignment={}  data_start={}", m.version, m.alignment, m.data_start);
    println!("arch:        {arch}  name: {name}");
    if let Some(n) = m.get_u64(&format!("{arch}.context_length")) { println!("context:     {n}"); }
    if let Some(n) = m.get_u64(&format!("{arch}.embedding_length")) { println!("embedding:   {n}"); }
    if let Some(n) = m.get_u64(&format!("{arch}.block_count")) { println!("blocks:      {n}"); }
    if let Some(n) = m.get_u64(&format!("{arch}.attention.head_count")) { println!("heads:       {n}"); }
    if let Some(n) = m.get_u64(&format!("{arch}.attention.head_count_kv")) { println!("kv heads:    {n}"); }
    println!("tensors:     {}  ({} tensor bytes)", m.tensors().len(), m.total_tensor_bytes());
    let mut hist: HashMap<&str, (usize, u64)> = HashMap::new();
    for t in m.tensors() {
        let e = hist.entry(t.type_name()).or_default();
        e.0 += 1; e.1 += t.size_bytes;
    }
    let mut v: Vec<_> = hist.into_iter().collect();
    v.sort_by_key(|(_, c)| std::cmp::Reverse(c.1));
    for (tn, (cnt, bytes)) in &v {
        println!("  {tn:<10} x{cnt:<4} {bytes} bytes");
    }
    for t in m.tensors().iter().take(max_t) {
        let dims: Vec<String> = t.dims[..t.n_dims as usize].iter().map(|d| d.to_string()).collect();
        println!("  tensor {:<40} {:<8} [{}] @{} ({} B)", t.name, t.type_name(), dims.join(","), t.offset, t.size_bytes);
    }
    if let Some(toks) = m.string_array("tokenizer.ggml.tokens") {
        println!("tokenizer:   {} tokens{}", toks.len(), {
            m.get_str("tokenizer.ggml.model").map(|x| format!(" ({x})")).unwrap_or_default()
        });
    }
    println!("parse:       {:?} (mmap + header/meta/tensor scan)", parse);
    Ok(())
}
