//! Minimal OpenAI-compatible HTTP server (std TcpListener, thread per
//! connection; generations serialise on the model mutex — one GPU, one KV
//! cache — while /health and /v1/models answer lock-free): GET /health,
//! /v1/models; POST /v1/chat/completions (GGUF chat template),
//! /v1/completions. SSE streaming supported; client disconnect aborts.
//! Prefix-KV reuse: the last conversation's token ids are retained; each new
//! request resumes from the longest common token prefix (KV already cached),
//! which is the single-user agent-turn optimisation (histories resend whole).

use crate::arch::gemma::Gemma;
use crate::arch::qwen2::Qwen2;
use crate::chat::{self, Message};
use crate::config::ArchConfig;
use crate::gguf::Model;
use crate::json::{self, Json};
use crate::sample::Sampler;
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

struct GenOut {
    ids: Vec<u32>,
    finish: &'static str,
    cached_tokens: usize,
    /// Client disconnected mid-generation; generation stopped early.
    aborted: bool,
}

/// Backend interface: CPU (arch::qwen2) or CUDA (arch::cuda_qwen2).
/// forward_* return owned logits (CPU copies its internal buffer; CUDA dtoh).
trait Decoder: Send {
    fn vocab(&self) -> usize;
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String>;
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String>;
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String>;
}

impl<'m> Decoder for Qwen2<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(Qwen2::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Qwen2::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(Qwen2::forward_token(self, id, pos)?.to_vec())
    }
}

impl<'m> Decoder for Gemma<'m> {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Ok(Gemma::forward_prompt(self, ids, start_pos)?.to_vec())
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        Gemma::forward_prompt_all(self, ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        Ok(Gemma::forward_token(self, id, pos)?.to_vec())
    }
}

impl Decoder for crate::arch::cuda_gemma::CudaGemma {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
}

impl Decoder for crate::arch::cuda_qwen2::CudaQwen2 {
    fn vocab(&self) -> usize { self.vocab() }
    fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda(ids, start_pos)
    }
    fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        self.forward_prompt_cuda_all(ids, start_pos)
    }
    fn forward_token(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_token(id, pos)
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model: &mut dyn Decoder,
    tok: &Tokenizer,
    history: &mut Vec<u32>,
    kv_len: &mut usize,
    prompt_ids: &[u32],
    max_tokens: usize,
    sampler: &mut Sampler,
    allow_spec: bool,
    mut sink: impl FnMut(u32) -> bool,
) -> Result<GenOut, String> {
    if prompt_ids.is_empty() { return Err("empty prompt".into()); }
    // Longest common prefix with the KV-resident part of last conversation.
    let hist_kv = (*kv_len).min(history.len());
    let mut lcp = 0usize;
    while lcp < prompt_ids.len() && lcp < hist_kv && history[lcp] == prompt_ids[lcp] { lcp += 1; }
    let cached_tokens = lcp;
    let (start_pos, prefill) = if lcp == prompt_ids.len() && lcp > 0 {
        (lcp - 1, &prompt_ids[lcp - 1..])
    } else {
        (lcp, &prompt_ids[lcp..])
    };
    let mut pending: u32;
    {
        let logits = model.forward_prompt(prefill, start_pos)?;
        pending = sampler.sample_penalized(&logits, prompt_ids);
    }
    // Invariants: seq = logical tokens (prompt + generated so far);
    // pos = KV-filled count (tokens seq[..pos] are in KV); pending is the
    // sampled prediction for seq[pos] (not yet emitted or in KV).
    let mut pos = start_pos + prefill.len();
    *kv_len = pos;
    let mut seq: Vec<u32> = prompt_ids.to_vec();
    let mut generated: Vec<u32> = Vec::new();
    let finish: &'static str;
    let mut aborted = false;
    'outer: loop {
        if Some(pending) == tok.eos_id {
            generated.push(pending);
            seq.push(pending);
            finish = "stop";
            break;
        }
        // --- draft (prompt-lookup, greedy-only, JSON-span guarded) ---
        let draft: Vec<u32> = if allow_spec {
            let tail_start = seq.len().saturating_sub(64);
            let mut tail: Vec<u32> = seq[tail_start..].to_vec();
            tail.push(pending);
            if crate::spec::in_json_span(&tok.decode(&tail)) {
                Vec::new()
            } else {
                crate::spec::prompt_lookup_draft(&seq, pending, 8)
            }
        } else { Vec::new() };

        if draft.is_empty() {
            let cont = sink(pending);
            generated.push(pending);
            seq.push(pending);
            if !cont { aborted = true; finish = "length"; break; }
            if generated.len() >= max_tokens { finish = "length"; break; }
            let logits = model.forward_token(pending, pos)?;
            pos += 1;
            *kv_len = pos;
            pending = sampler.sample_penalized(&logits, &seq);
            continue;
        }
        // --- verify [pending] + draft as one batched forward ---
        let vocab = model.vocab();
        let mut inputs: Vec<u32> = Vec::with_capacity(draft.len() + 1);
        inputs.push(pending);
        inputs.extend_from_slice(&draft);
        let logits_all = model.forward_prompt_all(&inputs, pos)?;
        // emit pending (always accepted: it was the model's own prediction)
        let cont = sink(pending);
        generated.push(pending);
        seq.push(pending);
        if !cont || generated.len() >= max_tokens {
            *kv_len = pos + inputs.len();
            finish = "length";
            aborted = !cont;
            break;
        }
        let mut mismatch: Option<u32> = None;
        for i in 0..draft.len() {
            let row = &logits_all[i * vocab..(i + 1) * vocab];
            let pred = crate::sample::argmax(row);
            if pred == draft[i] {
                if Some(draft[i]) == tok.eos_id {
                    generated.push(draft[i]);
                    seq.push(draft[i]);
                    finish = "stop";
                    break 'outer;
                }
                let cont = sink(draft[i]);
                generated.push(draft[i]);
                seq.push(draft[i]);
                if !cont {
                    *kv_len = pos + inputs.len();
                    finish = "length";
                    aborted = true;
                    break 'outer;
                }
                if generated.len() >= max_tokens {
                    *kv_len = pos + inputs.len();
                    finish = "length";
                    break 'outer;
                }
            } else {
                mismatch = Some(pred);
                break;
            }
        }
        if std::env::var_os("SQUEEZE_DEBUG_SPEC").is_some() {
            eprintln!("spec round: draft={:?} mismatch={:?}", draft.len(), mismatch);
        }
        pending = match mismatch {
            Some(p) => p,
            None => crate::sample::argmax(&logits_all[draft.len() * vocab..(draft.len() + 1) * vocab]),
        };
        pos = seq.len(); // KV beyond the accepted logical seq is garbage; overwritten next forward
        *kv_len = pos;
    }
    *history = seq;
    *kv_len = (*kv_len).min(history.len());
    Ok(GenOut { ids: generated, finish, cached_tokens, aborted })
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn json_escape(s: &str) -> String { json::escape(s) }

struct Ctx<'a> {
    model: Box<dyn Decoder + 'a>,
    tok: Tokenizer<'a>,
    template: Option<String>,
    history: Vec<u32>,
    history_kv_len: usize,
    model_name: String,
    kv_cap: usize,
}

impl<'a> Ctx<'a> {
    fn usage(&self, prompt_tokens: usize, completion_tokens: usize, cached: usize) -> Json {
        Json::Obj(vec![
            ("prompt_tokens".into(), Json::Num(prompt_tokens as f64)),
            ("completion_tokens".into(), Json::Num(completion_tokens as f64)),
            ("total_tokens".into(), Json::Num((prompt_tokens + completion_tokens) as f64)),
            ("prompt_tokens_details".into(), Json::Obj(vec![
                ("cached_tokens".into(), Json::Num(cached as f64)),
            ])),
        ])
    }
}

fn write_response(w: &mut impl Write, status: u16, content_type: &str, body: &str) -> Result<(), String> {
    let reason = match status { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", _ => "Internal Server Error" };
    write!(w, "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body).map_err(|e| e.to_string())
}

fn err_response(w: &mut impl Write, status: u16, msg: &str) -> Result<(), String> {
    let body = format!("{{\"error\":{{\"message\":{},\"type\":\"squeeze_error\"}}}}", json_escape(msg));
    write_response(w, status, "application/json", &body)
}

fn content_to_string(v: &Json) -> Result<String, String> {
    match v {
        Json::Str(s) => Ok(s.clone()),
        Json::Arr(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) { out.push_str(t); }
                else if let Some(t) = p.as_str() { out.push_str(t); }
            }
            Ok(out)
        }
        _ => Err("unsupported content type".into()),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat(
    ctx: &mut Ctx, w: &mut impl Write, body: &Json, stream: bool,
) -> Result<(), String> {
    let template = ctx.template.as_deref().ok_or("model has no chat template")?;
    let msgs_json = body.get("messages").and_then(|m| m.as_arr()).ok_or("missing messages array")?;
    let mut messages: Vec<Message> = Vec::new();
    for m in msgs_json {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        let content = m.get("content").map(|c| content_to_string(c)).transpose()?.unwrap_or_default();
        let tool_calls = m.get("tool_calls").cloned();
        messages.push(Message { role, content, tool_calls });
    }
    let tools = body.get("tools");
    let cctx = chat::build_context(&messages, tools, true);
    let prompt_text = chat::render(template, cctx)?;
    if std::env::var_os("SQUEEZE_DEBUG_PROMPT").is_some() {
        eprintln!("--- rendered prompt ---\n{prompt_text}\n---");
    }
    let prompt_ids = ctx.tok.encode(&prompt_text, true);
    finish_request(ctx, w, body, stream, prompt_ids, true)
}

#[allow(clippy::too_many_arguments)]
fn finish_request(
    ctx: &mut Ctx, w: &mut impl Write, body: &Json, stream: bool,
    prompt_ids: Vec<u32>, is_chat: bool,
) -> Result<(), String> {
    let max_tokens = body.get("max_tokens").or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64()).unwrap_or(256) as usize;
    if prompt_ids.len() + max_tokens > ctx.kv_cap {
        return err_response(w, 400, &format!(
            "prompt+max_tokens ({}+{}) exceeds --ctx {}", prompt_ids.len(), max_tokens, ctx.kv_cap));
    }
    let temp = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let top_p = body.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let top_k = body.get("top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let seed = body.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
    let repeat_penalty = body.get("repeat_penalty").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let mut sampler = Sampler::new(temp, top_k, top_p, seed, repeat_penalty);
    let id = format!("chatcmpl-{}", unix_now());
    let created = unix_now();
    let model_name = ctx.model_name.clone();
    let prompt_len = prompt_ids.len();

    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut text_accum = String::new();
    let mut sent_role = false;
    if stream {
        if write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n").is_err() {
            return Ok(()); // client already gone; don't burn a generation
        }
    }
    // Generation sink is std::io::Write via closure capture; use a scope block
    // with manual streaming writes inside a helper closure is awkward for
    // borrow rules, so generation is inlined here via generate() + sink.
    let out = {
        let w_ref = &mut *w;
        let tok_ref = &ctx.tok;
        let allow_spec = temp == 0.0 && repeat_penalty == 1.0 && std::env::var_os("SQUEEZE_NO_SPEC").is_none();
        generate(&mut *ctx.model, tok_ref, &mut ctx.history, &mut ctx.history_kv_len, &prompt_ids,
                 max_tokens, &mut sampler, allow_spec, |tid| {
            // decode incrementally: emit only valid UTF-8 prefix
            let piece = tok_ref.decode(&[tid]);
            if stream {
                utf8_buf.extend_from_slice(piece.as_bytes());
                let valid_up_to = match std::str::from_utf8(&utf8_buf) {
                    Ok(_) => utf8_buf.len(),
                    Err(e) => e.valid_up_to(),
                };
                if valid_up_to > 0 {
                    let s = String::from_utf8_lossy(&utf8_buf[..valid_up_to]).into_owned();
                    utf8_buf.drain(..valid_up_to);
                    let delta = if is_chat {
                        format!("{{\"role\":\"assistant\",\"content\":{}}}", json_escape(&s))
                    } else { format!("{{\"text\":{}}}", json_escape(&s)) };
                    let chunk = format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null}}]}}\n\n",
                        json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
                        created, json_escape(&model_name), delta);
                    if write!(w_ref, "{chunk}").is_err() || w_ref.flush().is_err() {
                        return false; // disconnected: abort generation
                    }
                    sent_role = true;
                }
            } else {
                text_accum.push_str(&piece);
            }
            true
        })?
    };
    let _ = sent_role;
    if out.aborted { return Ok(()); } // client disconnected; nothing to send
    if stream {
        if !utf8_buf.is_empty() {
            let s = String::from_utf8_lossy(&utf8_buf).into_owned();
            let delta = if is_chat {
                format!("{{\"content\":{}}}", json_escape(&s))
            } else { format!("{{\"text\":{}}}", json_escape(&s)) };
            let chunk = format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null}}]}}\n\n",
                json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
                created, json_escape(&model_name), delta);
            let _ = write!(w, "{chunk}");
        }
        let delta = if is_chat { "{}".to_string() } else { format!("{{\"text\":\"\"}}") };
        let chunk = format!("data: {{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
            json_escape(&id), json_escape(if is_chat { "chat.completion.chunk" } else { "text_completion.chunk" }),
            created, json_escape(&model_name), delta, json_escape(out.finish));
        write!(w, "{chunk}").map_err(|e| e.to_string())?;
        return Ok(());
    }
    text_accum = ctx.tok.decode_seq(&out.ids);
    // strip literal eos text if decoder emitted it (eos id excluded from ids
    // text by filtering): decode excludes nothing; remove trailing special.
    if let Some(eos) = ctx.tok.eos_id {
        if out.ids.last() == Some(&eos) {
            let content_ids = &out.ids[..out.ids.len() - 1];
            text_accum = ctx.tok.decode_seq(content_ids);
        }
    }
    let usage = ctx.usage(prompt_len, out.ids.len(), out.cached_tokens);
    let body_json = if is_chat {
        format!("{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":{}}}],\"usage\":{}}}",
            json_escape(&id), created, json_escape(&model_name), json_escape(&text_accum),
            json_escape(out.finish), json::stringify(&usage))
    } else {
        format!("{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{}}}",
            json_escape(&id), created, json_escape(&model_name), json_escape(&text_accum),
            json_escape(out.finish), json::stringify(&usage))
    };
    write_response(w, 200, "application/json", &body_json)
}

/// Lock-free server info: answered without touching generation state, so
/// /health and /v1/models stay instant while a generation runs.
struct ServerInfo {
    model_name: String,
}

pub fn run(model_path: &std::path::Path, port: u16, kv_cap: usize, cuda: bool) -> Result<(), String> {
    // Intentional process-lifetime leak: connection threads borrow the model
    // mapping for the whole server lifetime (the process never exits cleanly).
    let model_file: &'static Model = Box::leak(Box::new(Model::open(model_path).map_err(|e| e.to_string())?));
    let cfg = ArchConfig::from_model(model_file).map_err(|e| e.to_string())?;
    let model_name = model_file.get_str("general.name").unwrap_or(&cfg.arch).to_string();
    let template = model_file.get_str("tokenizer.chat_template").map(|s| s.to_string());
    let tok = Tokenizer::from_model(model_file).map_err(|e| e.to_string())?;
    let is_gemma = matches!(cfg.arch.as_str(), "gemma2" | "gemma3");
    let qmodel: Box<dyn Decoder + 'static> = if cuda && is_gemma {
        Box::new(crate::arch::cuda_gemma::CudaGemma::new(model_file, cfg, kv_cap)?)
    } else if cuda {
        Box::new(crate::arch::cuda_qwen2::CudaQwen2::new(model_file, cfg, kv_cap)?)
    } else if is_gemma {
        Box::new(Gemma::new(model_file, cfg, kv_cap)?)
    } else {
        Box::new(Qwen2::new(model_file, cfg, kv_cap)?)
    };
    let ctx = Ctx { model: qmodel, tok, template, history: Vec::new(), history_kv_len: 0, model_name: model_name.clone(), kv_cap };
    // One generation at a time (single GPU, single KV cache): the mutex
    // serialises compute, but connections are accepted on their own threads
    // so health/models and queued clients never block the accept loop.
    let shared = Arc::new(Mutex::new(ctx));
    let info = Arc::new(ServerInfo { model_name });
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    eprintln!("squeeze serving {} on http://127.0.0.1:{port} (ctx {kv_cap})", info.model_name);
    for stream in listener.incoming() {
        let mut stream = match stream { Ok(s) => s, Err(_) => continue };
        let shared = shared.clone();
        let info = info.clone();
        std::thread::spawn(move || {
            if let Err(e) = handle_conn(&shared, &info, &mut stream) {
                eprintln!("connection error: {e}");
            }
        });
    }
    Ok(())
}

fn handle_conn(shared: &Mutex<Ctx>, info: &ServerInfo, stream: &mut std::net::TcpStream) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut first = String::new();
    if reader.read_line(&mut first).map_err(|e| e.to_string())? == 0 { return Ok(()); }
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" { break; }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 { reader.read_exact(&mut body_bytes).map_err(|e| e.to_string())?; }
    let body_text = String::from_utf8_lossy(&body_bytes).into_owned();

    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => write_response(stream, 200, "application/json", "{\"status\":\"ok\"}"),
        ("GET", "/v1/models") => {
            let body = format!("{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\"}}]}}",
                json_escape(&info.model_name));
            write_response(stream, 200, "application/json", &body)
        }
        ("POST", "/v1/chat/completions") => {
            let body = json::parse(&body_text).map_err(|e| e.to_string())?;
            let stream_flag = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut ctx = shared.lock().unwrap();
            match handle_chat(&mut ctx, stream, &body, stream_flag) {
                Ok(()) => Ok(()),
                Err(e) => err_response(stream, 400, &e),
            }
        }
        ("POST", "/v1/completions") => {
            let body = json::parse(&body_text).map_err(|e| e.to_string())?;
            let stream_flag = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let prompt = match body.get("prompt") {
                Some(Json::Str(s)) => s.clone(),
                Some(Json::Arr(a)) if a.len() == 1 => a[0].as_str().unwrap_or("").to_string(),
                _ => return err_response(stream, 400, "missing prompt"),
            };
            let mut ctx = shared.lock().unwrap();
            let prompt_ids = ctx.tok.encode(&prompt, true);
            match finish_request(&mut ctx, stream, &body, stream_flag, prompt_ids, false) {
                Ok(()) => Ok(()),
                Err(e) => err_response(stream, 400, &e),
            }
        }
        _ => err_response(stream, 404, "not found"),
    }
}
