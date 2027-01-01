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
    eprintln!("  squeeze run <model.gguf> <max_tokens> <prompt...> [--image <img> --mmproj <mmproj.gguf>]");
    eprintln!("  squeeze serve <model.gguf> [--port N] [--ctx N]");
    eprintln!("  squeeze embed <model.gguf> [--ctx N] <text...>");
    eprintln!("  squeeze rerank <model.gguf> [--ctx N] <query> <document...>");
    eprintln!("  squeeze transcribe <whisper-legacy.bin> <audio.wav> [--language CODE] [--json]");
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
            // Pull --image/--mmproj pairs out of the prompt tail.
            let mut image: Option<std::path::PathBuf> = None;
            let mut mmproj: Option<std::path::PathBuf> = None;
            let mut prompt_words: Vec<String> = Vec::new();
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--image" => { image = args.get(i + 1).map(std::path::PathBuf::from); i += 2; }
                    "--mmproj" => { mmproj = args.get(i + 1).map(std::path::PathBuf::from); i += 2; }
                    other => { prompt_words.push(other.to_string()); i += 1; }
                }
            }
            let prompt = prompt_words.join(" ");
            match run_generate(std::path::Path::new(path), &prompt, max_tokens, image.as_deref(), mmproj.as_deref()) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("embed") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let (positional, ctx) = scan_ctx(&args[3..]);
            if positional.is_empty() { usage(); }
            match run_embed(std::path::Path::new(path), &positional, ctx) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("rerank") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let (positional, ctx) = scan_ctx(&args[3..]);
            if positional.len() < 2 { usage(); }
            match run_rerank(std::path::Path::new(path), &positional[0], &positional[1..], ctx) {
                Ok(()) => 0,
                Err(e) => { eprintln!("error: {e}"); 1 }
            }
        }
        Some("transcribe") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let wav = args.get(3).unwrap_or_else(|| usage());
            let language = args.iter().position(|a| a == "--language")
                .and_then(|i| args.get(i + 1)).cloned();
            let json_out = args.iter().any(|a| a == "--json");
            match run_transcribe(std::path::Path::new(path), std::path::Path::new(wav), language.as_deref(), json_out) {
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

fn run_transcribe(path: &std::path::Path, wav: &std::path::Path,
                  language: Option<&str>, json_out: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let m = gguf::Model::open_any(path).map_err(|e| format!("{e}"))?;
    let cfg = ArchConfig::from_model(&m)?;
    if cfg.arch != "whisper" {
        return Err(format!("transcribe: arch {:?} is not whisper (legacy GGML whisper files only)", cfg.arch));
    }
    // Backend: SQUEEZE_CUDA=1 (or --cuda) selects the CUDA whisper
    // backend; loud fallback to CPU when CUDA construction fails.
    let want_cuda = std::env::var_os("SQUEEZE_CUDA").is_some_and(|v| v != "0");
    let mut dec = match squeeze::arch::make_decoder(
        if want_cuda { squeeze::arch::Backend::Cuda } else { squeeze::arch::Backend::Cpu },
        &m, cfg.clone(), 448, None) {
        Ok(d) => d,
        Err(e) if want_cuda => {
            eprintln!("warning: CUDA whisper unavailable ({e}); falling back to CPU");
            squeeze::arch::make_decoder(squeeze::arch::Backend::Cpu, &m, cfg.clone(), 448, None)
                .map_err(|e| format!("{e}"))?
        }
        Err(e) => return Err(e),
    };
    let load_s = t0.elapsed().as_secs_f32();
    let samples = squeeze::arch::mel::read_wav_file(wav)?;
    let t1 = Instant::now();
    let r = dec.transcribe_audio(&samples, language)?;
    let fwd_s = t1.elapsed().as_secs_f32();
    let audio_s = samples.len() as f32 / squeeze::arch::mel::SAMPLE_RATE as f32;
    eprintln!("load: {load_s:.3}s  transcribe: {fwd_s:.3}s for {audio_s:.2}s audio \
               (RTF {:.3}, language {})", fwd_s / audio_s.max(1e-6), r.language);
    if json_out {
        let segs = r.segments.iter().enumerate()
            .map(|(i, s)| format!("{{\"id\":{i},\"start\":{},\"end\":{},\"text\":{}}}",
                s.start, s.end, squeeze::json::escape(&s.text)))
            .collect::<Vec<_>>().join(",");
        println!("{{\"text\":{},\"language\":{},\"duration\":{},\"segments\":[{segs}]}}",
            squeeze::json::escape(&r.text), squeeze::json::escape(&r.language), r.duration);
    } else {
        println!("{}", r.text);
    }
    Ok(())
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

/// Shared greedy CLI generate loop over any `Decoder` (the trait-object
/// form of every per-arch loop this used to duplicate). Two eos/max
/// orderings exist historically and are preserved exactly:
/// - CPU style: print token, count it, break on eos (eos text IS printed).
/// - CUDA style: break on eos before printing; also break before the
///   forward when max_tokens is reached.
/// `extras` preserves the qwen2-inline stderr extras (SQUEEZE_DEBUG_LOGITS
/// dump after prefill + peak_rss line at the end).
fn generate_loop(
    model: &mut dyn squeeze::arch::Decoder,
    tok: &mut Tokenizer<'_>,
    prompt_ids: &[u32],
    max_tokens: usize,
    cpu_style: bool,
    extras: bool,
    embd_overrides: &[(usize, &[f32])],
) -> Result<(), Box<dyn std::error::Error>>
{
    use std::io::Write;
    let t_pre = Instant::now();
    let mut next_id: u32;
    {
        // Chunked prefill (A3): a single-shot 16K prompt OOMs on 4 GiB
        // because CUDA activation buffers scale with the whole prompt.
        // Feed the prompt in <=chunk-token slices via the same
        // start_pos-incremental API the server uses for prefix reuse;
        // only the last slice's logits are kept. Prompts within one
        // chunk take the exact pre-existing single-call path.
        // SQUEEZE_CLI_PREFILL_CHUNK overrides the chunk size (A/B checks).
        let chunk_max = if embd_overrides.is_empty() {
            std::env::var("SQUEEZE_CLI_PREFILL_CHUNK").ok()
                .and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0)
                .unwrap_or(2048)
        } else { usize::MAX };
        let logits = if prompt_ids.len() <= chunk_max {
            if embd_overrides.is_empty() {
                model.forward_prompt(prompt_ids, 0)?
            } else {
                model.forward_prompt_embd(prompt_ids, 0, embd_overrides)?
            }
        } else {
            let mut last = Vec::new();
            let mut pos = 0usize;
            while pos < prompt_ids.len() {
                let end = (pos + chunk_max).min(prompt_ids.len());
                last = model.forward_prompt(&prompt_ids[pos..end], pos)?;
                pos = end;
            }
            last
        };
        if extras && !cpu_style && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
            eprintln!("prompt logits[0..3]={:?} argmax={}", &logits[..3], argmax(&logits));
        }
        next_id = argmax(&logits);
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();
    eprintln!("prefill: {:.3}s ({:.1} tok/s)", prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-9));
    let t_gen = Instant::now();
    let mut generated = 0usize;
    print!("{}", tok.decode(prompt_ids));
    let stdout = std::io::stdout();
    let mut pos = prompt_ids.len();
    // Stop set: the GGUF eos_token_id PLUS Gemma-family turn-end specials
    // (`<end_of_turn>` gemma2/3, `<turn|>` gemma4) that llama.cpp treats
    // as EOG but the GGUF eos field does not list (final-pass A2: CLI
    // previously printed repeated turn tokens past the true stop).
    // Turn tokens stop WITHOUT printing (llama behavior); the true
    // eos_id keeps each style's historical print-then-break (cpu) /
    // break-before-print (cuda) behavior.
    let is_eos = |id: u32, text: &str| -> (bool, bool) {
        let e = Some(id) == tok.eos_id;
        (e, !e && matches!(text, "<end_of_turn>" | "<turn|>"))
    };
    for _ in 0..max_tokens {
        if cpu_style {
            let text = tok.decode(&[next_id]);
            let (eos, turn) = is_eos(next_id, &text);
            generated += 1;
            if turn { break; }
            print!("{text}");
            stdout.lock().flush().ok();
            if eos { break; }
        } else {
            let text = tok.decode(&[next_id]);
            let (eos, turn) = is_eos(next_id, &text);
            if eos || turn { generated += 1; break; }
            print!("{text}");
            stdout.lock().flush().ok();
            generated += 1;
            if generated >= max_tokens { break; }
        }
        let logits = model.forward_token(next_id, pos)?;
        pos += 1;
        next_id = argmax(&logits);
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    println!();
    eprintln!("decode: {} tokens in {:.3}s ({:.2} tok/s, incl. first sampled token)",
        generated, gen_s, generated as f64 / gen_s.max(1e-9));
    if extras {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            if let Some(line) = status.lines().find(|l| l.starts_with("VmHWM:")) {
                eprintln!("peak_rss: {}", line);
            }
        }
    }
    Ok(())
}

fn run_generate(path: &std::path::Path, prompt: &str, max_tokens: usize,
                image_path: Option<&std::path::Path>, mmproj_path: Option<&std::path::Path>)
    -> Result<(), Box<dyn std::error::Error>>
{
    let cuda = std::env::var_os("SQUEEZE_CUDA").is_some_and(|v| v != "0");
    let t0 = Instant::now();
    let m = gguf::Model::open(path)?;
    let cfg = ArchConfig::from_model(&m).map_err(|e| e.to_string())?;
    let mut tok = Tokenizer::from_model(&m)?;
    // Multimodal: one image span in the family chat shape, expanded to soft
    // tokens and overridden with projector embeddings. Both backends
    // support the override (CPU Gemma/Gemma4 + CudaGemma/CudaGemma4
    // forward_prompt_embd); other archs fail loudly via the trait default.
    // Gemma3: <start_of_image><end_of_image> pair, fixed soft-token count.
    // Gemma4v: <|turn>user shape, <|image|> expanded to
    // <|image> + soft tokens + <image|> (HF replace_image_token), dynamic
    // per-image soft-token count from the encoded rows.
    let mmproj_model;
    let encoded_img: Vec<f32>;
    let mut embd_overrides: Vec<(usize, Vec<f32>)> = Vec::new();
    let prompt_ids: Vec<u32>;
    if let Some(img_path) = image_path {
        let mp = mmproj_path.map(|p| p.to_path_buf())
            .or_else(|| std::env::var("SQUEEZE_MMPROJ").ok().map(std::path::PathBuf::from))
            .ok_or("--image requires --mmproj <mmproj.gguf> (or SQUEEZE_MMPROJ)")?;
        mmproj_model = gguf::Model::open(&mp)?;
        let bytes = std::fs::read(img_path)?;
        let is_gemma4v = mmproj_model.get_str("clip.vision.projector_type")
            .or_else(|| mmproj_model.get_str("clip.projector_type"))
            .unwrap_or("") == "gemma4v";
        if is_gemma4v {
            let tower = squeeze::arch::gemma4vision::Gemma4VisionTower::new(&mmproj_model)
                .map_err(|e| e.to_string())?;
            let text = format!("<|turn>user\n<|image|>{}<turn|>\n<|turn>model\n", prompt.trim());
            let base_ids = tok.encode(&text, true);
            let tok_id = |name: &str| tok.tokens.iter().position(|t| *t == name.as_bytes()).map(|i| i as u32);
            let (Some(boi), Some(img_tok), Some(eoi)) =
                (tok_id("<|image>"), tok_id("<|image|>"), tok_id("<image|>")) else {
                return Err("tokenizer lacks <|image>/<|image|>/<image|> tokens".into());
            };
            let t_enc = Instant::now();
            encoded_img = tower.encode_image(&bytes).map_err(|e| e.to_string())?;
            let dim = tower.proj_dim();
            if encoded_img.len() % dim != 0 {
                return Err("gemma4v tower returned misaligned embedding rows".into());
            }
            let n_soft = encoded_img.len() / dim;
            eprintln!("vision encode: {:.2}s ({} soft tokens)", t_enc.elapsed().as_secs_f64(), n_soft);
            let (expanded, spans) = squeeze::arch::gemma4vision::expand_gemma4_spans(
                &base_ids, boi, img_tok, eoi, &[n_soft]).map_err(|e| e.to_string())?;
            if spans.len() != 1 { return Err(format!("expected 1 image span, got {}", spans.len()).into()); }
            for r in 0..n_soft {
                embd_overrides.push((spans[0] + r, encoded_img[r * dim..(r + 1) * dim].to_vec()));
            }
            prompt_ids = expanded;
        } else {
            // Gemma3 path (VisionTower rejects other projector types loudly).
            // CUDA image path wired (final-pass A2): CudaGemma implements
            // forward_prompt_embd (vision-opt); no CPU forcing anymore.
            let vision = squeeze::arch::multimodal::VisionTower::new(&mmproj_model)
                .map_err(|e| e.to_string())?;
            let text = format!("<start_of_turn>user\n<start_of_image><end_of_image>{prompt}<end_of_turn>\n<start_of_turn>model\n");
            let base_ids = tok.encode(&text, true);
            let tok_id = |name: &str| tok.tokens.iter().position(|t| *t == name.as_bytes()).map(|i| i as u32);
            let (Some(start_id), Some(end_id)) = (tok_id("<start_of_image>"), tok_id("<end_of_image>")) else {
                return Err("tokenizer lacks <start_of_image>/<end_of_image>".into());
            };
            let n_soft = vision.n_soft_tokens();
            let (expanded, spans) = squeeze::arch::multimodal::expand_image_spans(
                &base_ids, start_id, end_id, tok.bos_id.unwrap_or(0), n_soft).map_err(|e| e.to_string())?;
            if spans.len() != 1 { return Err(format!("expected 1 image span, got {}", spans.len()).into()); }
            let t_enc = Instant::now();
            encoded_img = vision.encode_image(&bytes).map_err(|e| e.to_string())?;
            eprintln!("vision encode: {:.2}s ({} soft tokens)", t_enc.elapsed().as_secs_f64(), n_soft);
            let dim = vision.proj_dim();
            for r in 0..n_soft {
                embd_overrides.push((spans[0] + r, encoded_img[r * dim..(r + 1) * dim].to_vec()));
            }
            prompt_ids = expanded;
        }
    } else {
        prompt_ids = tok.encode(prompt, true);
        encoded_img = Vec::new();
        let _ = &encoded_img;
    }
    let override_refs: Vec<(usize, &[f32])> = embd_overrides.iter().map(|(i, r)| (*i, r.as_slice())).collect();
    let total_ctx = prompt_ids.len() + max_tokens + 1;
    if total_ctx > cfg.context_length as usize { return Err("prompt+gen exceeds context".into()); }
    let backend = if cuda { squeeze::arch::Backend::Cuda } else { squeeze::arch::Backend::Cpu };
    let split = squeeze::arch::gpu_layers_env();
    // Stderr label per (backend, arch) — text preserved from the pre-factory
    // per-arch entry points; construction itself is make_decoder's job.
    let (label, extras) = match (cuda, cfg.arch.as_str()) {
        (true, "gemma2" | "gemma3") => (format!("loaded prompt_tokens={} (greedy, CUDA gemma SM86)", prompt_ids.len()), false),
        (true, "qwen3moe") => (format!("loaded prompt_tokens={} (greedy, CUDA qwen3moe SM86)", prompt_ids.len()), false),
        (true, "qwen35") => (format!("loaded prompt_tokens={} (greedy, CUDA qwen35/GDN SM86)", prompt_ids.len()), false),
        (true, _) if matches!(split, Some(k) if k > 0 && (k as u64) < cfg.block_count) => {
            (format!("loaded prompt_tokens={} (greedy, hybrid CPU+GPU split={})", prompt_ids.len(), split.unwrap()), false)
        }
        (true, _) => (format!("loaded {:?} prompt_tokens={} (greedy, CUDA SM86)", t0.elapsed(), prompt_ids.len()), true),
        (false, "gemma2" | "gemma3") => (format!("loaded prompt_tokens={} (greedy, CPU gemma)", prompt_ids.len()), false),
        (false, "qwen35") => (format!("loaded prompt_tokens={} (greedy, CPU qwen35/GDN)", prompt_ids.len()), false),
        (false, "qwen3moe") => (format!("loaded prompt_tokens={} (greedy, CPU qwen3moe)", prompt_ids.len()), false),
        (false, _) => (format!("loaded {:?} prompt_tokens={} (greedy, CPU scalar)", t0.elapsed(), prompt_ids.len()), true),
    };
    let mut model = squeeze::arch::make_decoder(backend, &m, cfg, total_ctx, split)?;
    eprintln!("{label}");
    generate_loop(&mut *model, &mut tok, &prompt_ids, max_tokens, !cuda, extras, &override_refs)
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

/// Split `--ctx N` out of embed/rerank tail args; the rest are positional
/// (each positional embed arg is one input text; rerank: query then docs).
fn scan_ctx(args: &[String]) -> (Vec<String>, Option<usize>) {
    let mut positional = Vec::new();
    let mut ctx = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ctx" => { ctx = args.get(i + 1).and_then(|s| s.parse().ok()); i += 2; }
            other => { positional.push(other.to_string()); i += 1; }
        }
    }
    (positional, ctx)
}

fn peak_rss_line() -> String {
    std::fs::read_to_string("/proc/self/status").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(|l| l.to_string()))
        .unwrap_or_default()
}

fn open_embedder(path: &std::path::Path, ctx: Option<usize>)
    -> Result<(Tokenizer<'static>, squeeze::arch::embed::Embedder<'static>, String, usize), Box<dyn std::error::Error>>
{
    // Leak the Model so Embedder/Tokenizer can borrow it 'static (CLI is
    // process-lifetime anyway, same pattern as the server's model files).
    let m: &'static gguf::Model = Box::leak(Box::new(gguf::Model::open(path)?));
    let cfg = ArchConfig::from_model(m).map_err(|e| e.to_string())?;
    let name = m.get_str("general.name").unwrap_or(&cfg.arch).to_string();
    let kv_cap = ctx.unwrap_or(4096).min(cfg.context_length as usize).max(1);
    let tok = Tokenizer::from_model(m)?;
    let emb = squeeze::arch::embed::Embedder::new(m, cfg.clone(), kv_cap)
        .map_err(|e| format!("{}: {e} (embed/rerank needs a pooling_type GGUF, e.g. Qwen3-Embedding-0.6B-Q8_0.gguf)", path.display()))?;
    Ok((tok, emb, name, kv_cap))
}

fn run_embed(path: &std::path::Path, texts: &[String], ctx: Option<usize>)
    -> Result<(), Box<dyn std::error::Error>>
{
    let t_load = Instant::now();
    let (mut tok, mut emb, name, _kv) = open_embedder(path, ctx)?;
    let load_s = t_load.elapsed().as_secs_f64();
    if emb.is_reranker() {
        return Err(format!("model {name} is a reranker; use `squeeze rerank`").into());
    }
    let t0 = Instant::now();
    let mut seqs = Vec::with_capacity(texts.len());
    for t in texts { seqs.push(emb.prepare_ids(&mut tok, t)?); }
    let n_tok: usize = seqs.iter().map(|s| s.len()).sum();
    let t_enc = Instant::now();
    let embs = emb.embed_seqs(&seqs)?;
    let fwd_s = t_enc.elapsed().as_secs_f64();
    let total_s = t0.elapsed().as_secs_f64();
    let vals = embs.iter().map(|e| {
        format!("[{}]", e.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(","))
    }).collect::<Vec<_>>().join(",");
    println!("{{\"model\":{},\"pooling\":\"{}\",\"dim\":{},\"data\":[{vals}]}}",
        squeeze::json::escape(&name), emb.pooling().name(), emb.dim());
    eprintln!("load: {load_s:.3}s  encode+forward: {total_s:.3}s (forward {fwd_s:.3}s)  {n_tok} tokens  {:.1} tok/s  {:.1} seq/s  {}",
        n_tok as f64 / total_s.max(1e-9), embs.len() as f64 / total_s.max(1e-9), peak_rss_line());
    Ok(())
}

fn run_rerank(path: &std::path::Path, query: &str, docs: &[String], ctx: Option<usize>)
    -> Result<(), Box<dyn std::error::Error>>
{
    let t_load = Instant::now();
    let (mut tok, mut emb, name, _kv) = open_embedder(path, ctx)?;
    let load_s = t_load.elapsed().as_secs_f64();
    if !emb.is_reranker() {
        return Err(format!("model {name} is not a reranker (no cls.output.weight); use `squeeze embed`").into());
    }
    let t0 = Instant::now();
    let prompts: Vec<String> = docs.iter().map(|d| emb.rerank_prompt(query, d)).collect();
    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    for p in &prompts { seqs.push(tok.encode(p, true)); }
    let n_tok: usize = seqs.iter().map(|s| s.len()).sum();
    let mut scores: Vec<f32> = Vec::with_capacity(seqs.len());
    for s in &seqs { scores.push(emb.rerank_score_ids(s)?); }
    let total_s = t0.elapsed().as_secs_f64();
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let results = order.iter().map(|&i| {
        format!("{{\"index\":{i},\"score\":{},\"document\":{}}}",
            scores[i], squeeze::json::escape(&docs[i]))
    }).collect::<Vec<_>>().join(",");
    let scores_json = scores.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(",");
    println!("{{\"model\":{},\"query\":{},\"scores\":[{scores_json}],\"results\":[{results}]}}",
        squeeze::json::escape(&name), squeeze::json::escape(query));
    eprintln!("load: {load_s:.3}s  rerank: {total_s:.3}s  {n_tok} tokens  {:.1} tok/s  {:.1} pairs/s  {}",
        n_tok as f64 / total_s.max(1e-9), docs.len() as f64 / total_s.max(1e-9), peak_rss_line());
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
    let mut hist: HashMap<u32, (usize, u64)> = HashMap::new();
    for t in m.tensors() {
        let e = hist.entry(t.ty).or_default();
        e.0 += 1; e.1 += t.size_bytes;
    }
    let mut v: Vec<_> = hist.into_iter().collect();
    v.sort_by_key(|(_, c)| std::cmp::Reverse(c.1));
    for (ty, (cnt, bytes)) in &v {
        let tn = gguf::type_name(*ty).unwrap_or("?");
        println!("  {tn:<10} x{cnt:<4} {bytes} bytes");
    }
    // Kernel support per type present (gguf::type_support — derived from
    // the quant::dequant_row / CUDA dequant_elem dispatch arms). Types in
    // neither set would fail loudly on CPU but silently dequantise to
    // zero on CUDA, so they get a warning line as well.
    println!("type support:");
    let mut unsupported: Vec<String> = Vec::new();
    for (ty, (cnt, _)) in &v {
        let s = gguf::type_support(*ty);
        let tn = gguf::type_name(*ty).unwrap_or("?");
        println!("  {tn:<10} {}", s.label());
        if !s.cpu && !s.cuda { unsupported.push(format!("{tn} x{cnt}")); }
    }
    if !unsupported.is_empty() {
        println!("warning: unsupported tensor types present (no kernel can run them): {}", unsupported.join(", "));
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
