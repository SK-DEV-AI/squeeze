//! HuggingFace safetensors → GGUF converter (`squeeze convert`).
//!
//! Scope v1: architectures `llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`,
//! `qwen3moe` (dense text-only, from `config.json` `model_type`; gemma3 multimodal
//! checkpoints contribute their `text_config` + `model.language_model.*`
//! tensors, vision tensors are skipped). Qwen3-MoE expert tensors are
//! accepted in both HF forms — stacked `mlp.experts.gate_up_proj` /
//! `mlp.experts.down_proj` parameters (current transformers) and
//! per-expert `mlp.experts.{e}.gate_proj/up_proj/down_proj` ModuleList
//! weights (older checkpoints) — and stacked into the GGUF
//! `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` layout the runtime
//! consumes (dims [embd, ff_exp, n_expert] etc., per llama-arch tensor
//! table + vendored conversion `Qwen2MoeModel.modify_tensors` gate/up
//! split); dtypes F32/F16/BF16 passed through to ggml
//! types 0/1/30 with tensor bytes copied as-is and dims reversed into ggml
//! order (ggml `dims[0]` = safetensors last dim = contiguous) — with one
//! llama.cpp-mandated exception: 1-D tensors (norms, biases) are written as
//! F32 (`conversion/base.py` prepare_tensors: "1D tensors or norms only
//! handles F32 tensors"; llama.cpp rejects BF16/F16 norm buffers), so
//! F16/BF16 1-D tensors are upcast elementwise. Tensor-name
//! and metadata mapping follow llama.cpp's vendored conversion
//! (`vendor-ref/llama.cpp/conversion/{llama,qwen,base}.py` +
//! `gguf-py/gguf/tensor_mapping.py`, verified against
//! `TensorNameMap.get_name(..., try_suffixes=(".weight", ".bias"))`):
//! `model.embed_tokens`→`token_embd`, `model.layers.{i}.self_attn.q_proj`→
//! `blk.{i}.attn_q`, `…mlp.gate_proj`→`blk.{i}.ffn_gate`, `model.norm`→
//! `output_norm`, `lm_head`→`output` (omitted when tied), etc.
//!
//! llama-family Q/K weights+biases get llama.cpp's `permute`
//! (`LlamaModel.modify_tensors`, `undo_permute=True`): HF stores interleaved
//! RoPE layout, GGUF/squeeze use NeoX halves. Qwen weights are already NeoX
//! and are copied verbatim.
//!
//! Tokenizer: BPE only, from `tokenizer.json` (fast tokenizer). Tokens are
//! the vocab sorted by id plus `added_tokens`; merges keep list order
//! (both `"A B"` strings and `[A, B]` pairs). The `tokenizer.ggml.pre`
//! value is derived from the tokenizer's own `pre_tokenizer` Split regex
//! when present (`\p{N}{1,3}` ⇒ llama3, single `\p{N}` with the
//! `[^\r\n…]?` prefix class ⇒ qwen2, GPT-2 pattern ⇒ gpt2); only when no
//! Split pattern exists do we fall back to the arch family's canonical
//! pre-tokeniser (qwen2/qwen3 → `qwen2`, llama BPE → `llama-bpe`, matching
//! llama.cpp `llama-vocab.h` families) — never a vocab-size guess.
//! SentencePiece `tokenizer.model` (llama-1/2 style) dirs without a
//! `tokenizer.json` are supported via a minimal protobuf wire reader for
//! `ModelProto` (pieces field 1 {piece=1, score=2, type=3}; trainer_spec
//! ids unk/bos/eos/pad = fields 40/41/42/43; normalizer_spec
//! add_dummy_prefix = field 3 — field numbers verified against
//! `sentencepiece_model_pb2` and the official `sentencepiece_model.proto`).
//! Piece types map identity to GGUF token_type (both schemas:
//! NORMAL1 UNKNOWN2 CONTROL3 USER_DEFINED4 UNUSED5 BYTE6 — verified, not
//! assumed; note llama.cpp's processor-based extraction collapses
//! USER_DEFINED to NORMAL, we keep the proto value). `tokenizer.ggml.pre`
//! is omitted for SPM (llama.cpp writes "default" but ignores `pre` for
//! SPM vocab; squeeze's loader rejects unknown pre values). Absent
//! trainer_spec id fields take pb2 defaults (unk 0, bos 1, eos 2, pad -1);
//! explicit -1 means "none". `add_bos_token` = (effective bos_id present)
//! unless tokenizer_config says otherwise — engines prepend BOS when
//! encoding with specials, `SentencePieceProcessor.EncodeAsIds` does not,
//! so round-trips agree modulo BOS. Precompiled normalization charsmaps
//! are not applied (warned); squeeze/llama.cpp SPM sessions assume the
//! identity-ish normalization llama models ship.

use crate::json::Json;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Debug)]
pub struct Report {
    pub arch: String,
    pub tensors: usize,
    pub bytes: u64,
    pub tokenizer_tokens: usize,
}

// ---------------------------------------------------------------------------
// safetensors header parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HeaderTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Byte range within the data section (after 8 + header_len).
    pub start: u64,
    pub end: u64,
}

fn dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F32" => 4, "F64" => 8, "F16" | "BF16" => 2,
        "I64" => 8, "I32" => 4, "I16" => 2, "I8" | "U8" | "BOOL" => 1,
        "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

/// GGUF/ggml type for a passthrough dtype (v1: F32/F16/BF16 only).
fn ggml_type(dtype: &str, tensor: &str) -> Result<u32> {
    Ok(match dtype {
        "F32" => 0,
        "F16" => 1,
        "BF16" => 30,
        other => return Err(format!(
            "unsupported dtype {other} for tensor {tensor}: squeeze convert v1 passes through F32/F16/BF16 only")),
    })
}

/// Output ggml type for a source tensor: 1-D tensors (norms/biases) are
/// always F32, mirroring llama.cpp `prepare_tensors`; 2-D+ pass through.
fn out_type(dtype: &str, ndim: usize, tensor: &str) -> Result<u32> {
    if ndim <= 1 {
        // Still validate the dtype is a supported float type.
        ggml_type(dtype, tensor)?;
        Ok(0)
    } else {
        ggml_type(dtype, tensor)
    }
}

fn elem_to_f32(bytes: &[u8], dtype: &str) -> f32 {
    match dtype {
        "F16" => crate::quant::f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        "BF16" => crate::quant::bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        _ => f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
    }
}

fn num_u64(v: &Json, what: &str) -> Result<u64> {
    match v {
        Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 && n.is_finite() => Ok(*n as u64),
        _ => Err(format!("{what}: expected non-negative integer, got {v:?}")),
    }
}

/// Parse a whole safetensors file image (header only; data is referenced by
/// offset). Validates bounds against `bytes.len()`, duplicate keys, and
/// shape×dtype size vs `data_offsets`.
pub fn parse_header(bytes: &[u8]) -> Result<(Vec<HeaderTensor>, usize)> {
    if bytes.len() < 8 {
        return Err("truncated safetensors: file shorter than 8-byte header length".into());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize.checked_add(header_len)
        .ok_or("safetensors header length overflow")?;
    if data_start > bytes.len() {
        return Err(format!(
            "truncated safetensors: header_len {header_len} exceeds file size {}", bytes.len()));
    }
    let header_str = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|_| "safetensors header is not valid UTF-8")?;
    let doc = crate::json::parse(header_str)
        .map_err(|e| format!("safetensors header JSON: {e}"))?;
    let obj = match &doc {
        Json::Obj(m) => m,
        _ => return Err("safetensors header: top level is not a JSON object".into()),
    };
    let available = (bytes.len() - data_start) as u64;
    let mut seen: HashSet<&str> = HashSet::with_capacity(obj.len());
    let mut out = Vec::with_capacity(obj.len());
    for (name, v) in obj {
        if !seen.insert(name.as_str()) {
            return Err(format!("safetensors header: duplicate tensor name {name:?}"));
        }
        if name == "__metadata__" { continue; }
        let fields = |k: &str| -> Result<&Json> {
            v.get(k).ok_or_else(|| format!("safetensors tensor {name:?}: missing {k:?}"))
        };
        let dtype = fields("dtype")?.as_str()
            .ok_or_else(|| format!("safetensors tensor {name:?}: dtype is not a string"))?
            .to_string();
        let elem = dtype_size(&dtype)
            .ok_or_else(|| format!("safetensors tensor {name:?}: unknown dtype {dtype:?}"))?;
        let shape_arr = fields("shape")?.as_arr()
            .ok_or_else(|| format!("safetensors tensor {name:?}: shape is not an array"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(num_u64(d, &format!("safetensors tensor {name:?} shape"))?);
        }
        let offs = fields("data_offsets")?.as_arr()
            .ok_or_else(|| format!("safetensors tensor {name:?}: data_offsets is not an array"))?;
        if offs.len() != 2 {
            return Err(format!("safetensors tensor {name:?}: data_offsets must have 2 entries"));
        }
        let start = num_u64(&offs[0], "data_offsets[0]")?;
        let end = num_u64(&offs[1], "data_offsets[1]")?;
        if end < start {
            return Err(format!("safetensors tensor {name:?}: data_offsets end {end} < start {start}"));
        }
        if end > available {
            return Err(format!(
                "truncated safetensors: tensor {name:?} data [{start}, {end}) exceeds file \
                 data section ({available} bytes available)"));
        }
        let numel: u64 = shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d))
            .ok_or_else(|| format!("safetensors tensor {name:?}: shape overflow"))?;
        let expect = numel.checked_mul(elem)
            .ok_or_else(|| format!("safetensors tensor {name:?}: byte size overflow"))?;
        if expect != end - start {
            return Err(format!(
                "safetensors tensor {name:?}: shape×dtype is {expect} bytes but data_offsets span {}",
                end - start));
        }
        out.push(HeaderTensor { name: name.clone(), dtype, shape, start, end });
    }
    Ok((out, data_start))
}

struct Shard {
    map: memmap2::Mmap,
    data_start: usize,
    tensors: Vec<HeaderTensor>,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        // SAFETY: read-only mapping of a checkpoint file we never write through.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| format!("cannot mmap {}: {e}", path.display()))?;
        let (tensors, data_start) = parse_header(&map)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self { map, data_start, tensors })
    }
}

struct SrcTensor {
    shard: usize,
    entry: HeaderTensor,
}

/// Load all tensors of a checkpoint dir (single file or sharded via
/// `model.safetensors.index.json` `weight_map`).
fn load_tensors(dir: &Path) -> Result<(Vec<Shard>, HashMap<String, SrcTensor>)> {
    let index_path = dir.join("model.safetensors.index.json");
    let mut shards: Vec<Shard> = Vec::new();
    let mut by_name: HashMap<String, SrcTensor> = HashMap::new();
    if index_path.is_file() {
        let text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("cannot read {}: {e}", index_path.display()))?;
        let doc = crate::json::parse(&text)
            .map_err(|e| format!("{}: {e}", index_path.display()))?;
        let weight_map = match doc.get("weight_map") {
            Some(Json::Obj(m)) => m.clone(),
            _ => return Err("model.safetensors.index.json: missing object weight_map".into()),
        };
        let mut shard_idx: HashMap<String, usize> = HashMap::new();
        for (tensor, shard_name) in &weight_map {
            let shard_name = shard_name.as_str()
                .ok_or_else(|| format!("index weight_map[{tensor:?}] is not a string"))?;
            let idx = match shard_idx.get(shard_name) {
                Some(&i) => i,
                None => {
                    shards.push(Shard::open(&dir.join(shard_name))?);
                    let i = shards.len() - 1;
                    shard_idx.insert(shard_name.to_string(), i);
                    i
                }
            };
            let entry = shards[idx].tensors.iter().find(|t| &t.name == tensor)
                .cloned()
                .ok_or_else(|| format!("tensor {tensor:?} listed in index but not in shard {shard_name}"))?;
            if by_name.insert(tensor.clone(), SrcTensor { shard: idx, entry }).is_some() {
                return Err(format!("index weight_map: duplicate tensor {tensor:?}"));
            }
        }
    } else {
        let path = dir.join("model.safetensors");
        if !path.is_file() {
            return Err(format!(
                "no model.safetensors (or model.safetensors.index.json) in {}", dir.display()));
        }
        let s = Shard::open(&path)?;
        shards.push(s);
        for t in &shards[0].tensors {
            by_name.insert(t.name.clone(), SrcTensor { shard: 0, entry: t.clone() });
        }
    }
    Ok((shards, by_name))
}

// ---------------------------------------------------------------------------
// HF config.json → architecture params
// ---------------------------------------------------------------------------


fn opt_u64(cfg: &Json, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|k| cfg.get(k).and_then(|v| v.as_u64()))
}
fn opt_f64(v: &Json, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_f64()))
}
fn opt_str(v: &Json, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| v.get(k).and_then(|x| x.as_str()).map(|s| s.to_string()))
}

#[derive(Default, Clone)]
struct RopeCfg {
    theta: Option<f64>,
    rope_type: Option<String>,
    factor: Option<f64>,
    orig_ctx: Option<u64>,
    attn_factor: Option<f64>,
    beta_fast: Option<f64>,
    beta_slow: Option<f64>,
    ext_factor: Option<f64>,
    truncate: Option<bool>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    swa_theta: Option<f64>,
}

fn rope_cfg(cfg: &Json) -> RopeCfg {
    // Sources mirror llama.cpp base.py: rope_parameters.full_attention (or the
    // flat rope_parameters dict), else legacy rope_scaling; rope_theta also
    // lives at top level in older configs. Gemma3 multimodal checkpoints nest
    // rope_parameters inside text_config (llama.cpp merges text_config over
    // the root config) — look there first.
    let tc = cfg.get("text_config").filter(|v| matches!(v, Json::Obj(_)));
    let rp = tc.and_then(|t| t.get("rope_parameters")).or_else(|| cfg.get("rope_parameters"));
    let full = rp.and_then(|r| r.get("full_attention")).or(rp);
    let scaling = cfg.get("rope_scaling");
    let pick = |keys: &[&str]| -> Option<f64> {
        full.and_then(|v| opt_f64(v, keys))
            .or_else(|| scaling.and_then(|v| opt_f64(v, keys)))
    };
    let mut r = RopeCfg::default();
    r.theta = pick(&["rope_theta"])
        .or_else(|| tc.and_then(|t| opt_f64(t, &["rope_theta"])))
        .or_else(|| opt_f64(cfg, &["rope_theta"]));
    r.rope_type = full.and_then(|v| opt_str(v, &["rope_type"]))
        .or_else(|| scaling.and_then(|v| opt_str(v, &["rope_type"])));
    r.factor = pick(&["factor"]);
    r.orig_ctx = full.and_then(|v| opt_u64(v, &["original_max_position_embeddings"]))
        .or_else(|| scaling.and_then(|v| opt_u64(v, &["original_max_position_embeddings"])));
    r.attn_factor = pick(&["attention_factor", "attn_factor"]);
    r.beta_fast = pick(&["beta_fast"]);
    r.beta_slow = pick(&["beta_slow"]);
    r.ext_factor = pick(&["extrapolation_factor"]);
    r.truncate = full.and_then(|v| v.get("truncate").and_then(|x| x.as_bool()))
        .or_else(|| scaling.and_then(|v| v.get("truncate").and_then(|x| x.as_bool())));
    r.low_freq_factor = pick(&["low_freq_factor"]);
    r.high_freq_factor = pick(&["high_freq_factor"]);
    r.swa_theta = rp.and_then(|v| v.get("sliding_attention"))
        .and_then(|v| opt_f64(v, &["rope_theta"]));
    r
}

struct ArchParams {
    arch: String,
    context_length: u64,
    embedding_length: u64,
    block_count: u64,
    feed_forward_length: Option<u64>,
    head_count: u64,
    head_count_kv: u64,
    head_dim: u64,
    rms_eps: f64,
    rope: RopeCfg,
    rope_theta: f64,
    /// True rotated width from HF `partial_rotary_factor` (F2): head_dim *
    /// factor rounded; None when the config carries no factor (full rotary).
    rope_dim_count: Option<u64>,
    sliding_window: Option<u64>,
    sliding_pattern: Option<Vec<i32>>,
    vocab_size: Option<u64>,
    /// Gemma2 attention-logit softcap (HF default 50.0).
    attn_logit_softcapping: Option<f64>,
    /// Final-logit softcap (Gemma2 HF default 30.0; Gemma3 optional).
    final_logit_softcapping: Option<f64>,
    /// Fold +1 into every norm weight at conversion (Gemma RMSNorm semantics:
    /// HF computes x * (1 + w); GGUF/squeeze runtime stores w' = w + 1).
    norm_shift: bool,
    /// Explicit `head_dim` in config.json (qwen3moe: 128 != hidden/heads).
    head_dim_explicit: bool,
    // MoE (qwen3moe) fields; None/0 on dense archs.
    num_experts: Option<u64>,
    num_experts_per_tok: Option<u64>,
    moe_intermediate_size: Option<u64>,
    shared_expert_intermediate_size: Option<u64>,
    /// GGUF `expert_gating_func` U32 enum (1 softmax, 2 sigmoid, 4 sqrt_softplus).
    expert_gating_func: Option<u32>,
}

fn is_gemma_arch(arch: &str) -> bool {
    matches!(arch, "gemma2" | "gemma3")
}

fn parse_config(cfg: &Json) -> Result<ArchParams> {
    let arch_raw = cfg.get("model_type").and_then(|v| v.as_str())
        .ok_or("config.json: missing model_type")?.to_string();
    // Standalone Gemma3 text checkpoints carry model_type "gemma3_text"
    // (transformers >= 5.x Gemma3TextConfig); GGUF arch stays "gemma3".
    // Qwen3-MoE checkpoints carry model_type "qwen3_moe" (verified on
    // released Qwen/Qwen3-30B-A3B config.json); GGUF arch is "qwen3moe".
    let arch = match arch_raw.as_str() {
        "gemma3_text" => "gemma3".to_string(),
        "qwen3_moe" => "qwen3moe".to_string(),
        _ => arch_raw,
    };
    if !matches!(arch.as_str(), "llama" | "qwen2" | "qwen3" | "gemma2" | "gemma3" | "qwen3moe") {
        return Err(format!(
            "unsupported arch {arch:?}: squeeze convert v1 supports llama, qwen2, qwen3, qwen3moe, gemma2, gemma3"));
    }
    let moe = arch == "qwen3moe";
    let gemma = is_gemma_arch(&arch);
    // Gemma3 multimodal checkpoints nest the text config (llama.cpp base.py
    // merges text_config over the root): text_config fields win.
    let tc = cfg.get("text_config").filter(|v| matches!(v, Json::Obj(_)));
    let eff_u64 = |keys: &[&str]| -> Option<u64> {
        tc.and_then(|t| opt_u64(t, keys)).or_else(|| opt_u64(cfg, keys))
    };
    let eff_f64 = |keys: &[&str]| -> Option<f64> {
        tc.and_then(|t| opt_f64(t, keys)).or_else(|| opt_f64(cfg, keys))
    };
    let req_eff = |keys: &[&str], what: &str| -> Result<u64> {
        eff_u64(keys).ok_or_else(|| format!("config.json: missing {what} (tried keys {keys:?})"))
    };
    let embedding_length = req_eff(&["hidden_size", "n_embd", "dim"], "hidden_size")?;
    let head_count = req_eff(&["num_attention_heads", "n_head", "n_heads"], "num_attention_heads")?;
    let derived_hd = embedding_length / head_count.max(1);
    // Gemma-family checkpoints carry an explicit head_dim that may differ
    // from hidden/heads (written as attention.key_length; the squeeze
    // runtime honours the override). Other archs must agree with derived.
    let head_dim_explicit = eff_u64(&["head_dim"]).is_some();
    let head_dim = match eff_u64(&["head_dim"]) {
        Some(hd) => {
            // Explicit head_dim honoured for gemma and qwen3moe (released
            // Qwen3-30B-A3B: head_dim 128 vs hidden/heads 64; written as
            // attention.key_length, which the runtime honours). Other
            // archs must agree with derived.
            if hd != derived_hd && !gemma && !moe {
                return Err(format!(
                    "config.json head_dim {hd} != hidden_size/num_attention_heads ({derived_hd}): \
                     squeeze derives head_dim from embedding/heads for non-gemma archs"));
            }
            hd
        }
        None => derived_hd,
    };
    let block_count = req_eff(&["num_hidden_layers", "n_layer", "num_layers"], "num_hidden_layers")?;
    let context_length = req_eff(&["max_position_embeddings", "n_ctx", "n_positions", "max_length",
          "max_sequence_length", "model_max_length"], "max_position_embeddings")?;
    // HF class defaults when the checkpoint omits the field (Qwen2/3Config
    // rms_norm_eps=1e-6, rope_theta qwen2=1e4/qwen3=1e6; LlamaConfig 1e-5/1e4;
    // Gemma3TextConfig global theta 1e6, Gemma2 1e4).
    let rms_eps = eff_f64(&["rms_norm_eps", "norm_eps"])
        .unwrap_or(if arch == "llama" { 1e-5 } else { 1e-6 });
    let rope = rope_cfg(cfg);
    let rope_theta = rope.theta.unwrap_or(if arch == "qwen3" || arch == "qwen3moe" || arch == "gemma3" { 1_000_000.0 } else { 10_000.0 });
    // Sliding window: gated on use_sliding_window (HF configs carry a window
    // value even when disabled) or on an explicit layer_types list. Gemma2
    // always slides (alternating); Gemma3 slides unless pattern == 1
    // (llama.cpp Gemma3Model.set_gguf_parameters).
    let layer_types: Option<Vec<String>> = tc.and_then(|t| t.get("layer_types")).or_else(|| cfg.get("layer_types"))
        .and_then(|v| v.as_arr())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect());
    let swa_period = eff_u64(&["sliding_window_pattern"]);
    let use_swa = tc.and_then(|t| t.get("use_sliding_window")).or_else(|| cfg.get("use_sliding_window"))
            .and_then(|v| v.as_bool()).unwrap_or(false)
        || layer_types.as_ref().map(|lt| lt.iter().any(|t| t == "sliding_attention")).unwrap_or(false)
        || arch == "gemma2"
        || (arch == "gemma3" && swa_period.unwrap_or(6) != 1);
    let (sliding_window, sliding_pattern) = if use_swa {
        // HF defaults: Gemma2/Gemma3TextConfig sliding_window = 4096.
        let win = eff_u64(&["sliding_window", "sliding_window_size"])
            .or(if gemma { Some(4096) } else { None });
        match win {
            Some(w) if w > 0 => {
                let pat = layer_types.as_ref()
                    .filter(|lt| lt.len() as u64 == block_count)
                    .map(|lt| lt.iter().map(|t| if t == "sliding_attention" { 1 } else { 0 }).collect())
                    .or_else(|| if gemma {
                        // HF period rule: layer i slides iff (i+1) % period != 0
                        // (gemma2 period 2 alternating from layer 0; gemma3 period 6).
                        let period = swa_period.unwrap_or(if arch == "gemma2" { 2 } else { 6 });
                        if period > 1 {
                            Some((0..block_count).map(|i| if (i + 1) % period != 0 { 1 } else { 0 }).collect())
                        } else { None }
                    } else { None });
                (Some(w), pat)
            }
            _ => {
                eprintln!("warning: config declares sliding-window attention but no positive sliding_window; writing dense GGUF");
                (None, None)
            }
        }
    } else { (None, None) };
    // Logit softcapping (llama.cpp Gemma2Model/Gemma3Model): Gemma2 defaults
    // attn 50 / final 30; Gemma3 removed attn softcapping (asserted absent
    // upstream) and keeps an optional final softcap.
    let attn_logit_softcapping = eff_f64(&["attn_logit_softcapping"]);
    let final_logit_softcapping = eff_f64(&["final_logit_softcapping"]);
    let (attn_logit_softcapping, final_logit_softcapping) = match arch.as_str() {
        "gemma2" => (Some(attn_logit_softcapping.unwrap_or(50.0)),
                     Some(final_logit_softcapping.unwrap_or(30.0))),
        "gemma3" => {
            if attn_logit_softcapping.is_some() {
                return Err("gemma3 config carries attn_logit_softcapping: Gemma3 removed \
                            attention-logit softcapping (llama.cpp asserts it absent)".into());
            }
            (None, final_logit_softcapping)
        }
        _ => (attn_logit_softcapping, final_logit_softcapping),
    };
    // MoE fields (qwen3moe): num_experts (+num_local_experts alias per HF
    // attribute_map), num_experts_per_tok, moe_intermediate_size,
    // shared_expert_intermediate_size. norm_topk_prob must be true: the
    // GGUF runtime (llama.cpp build_moe_ffn norm_w=true, squeeze alike)
    // always renormalizes top-k weights, so a false/absent value cannot
    // be represented faithfully — fail loudly instead of mis-converting.
    let (num_experts, num_experts_per_tok, moe_intermediate_size,
         shared_expert_intermediate_size, expert_gating_func) = if moe {
        let n_exp = eff_u64(&["num_experts", "num_local_experts"])
            .ok_or("config.json: qwen3moe requires num_experts (or num_local_experts)")?;
        let n_per = eff_u64(&["num_experts_per_tok", "num_experts_per_token", "top_k_experts"])
            .ok_or("config.json: qwen3moe requires num_experts_per_tok")?;
        let moe_ff = eff_u64(&["moe_intermediate_size"])
            .ok_or("config.json: qwen3moe requires moe_intermediate_size")?;
        match tc.and_then(|t| t.get("norm_topk_prob")).or_else(|| cfg.get("norm_topk_prob")) {
            Some(Json::Bool(true)) => {}
            Some(Json::Bool(false)) => return Err(
                "config.json norm_topk_prob=false: squeeze/llama.cpp GGUF runtime always \
                 renormalizes top-k router weights; refusing to mis-convert".into()),
            _ => return Err(
                "config.json norm_topk_prob missing: cannot tell whether the checkpoint \
                 renormalizes top-k weights (GGUF runtime always does)".into()),
        }
        // Router scoring function keys mirror llama.cpp base.py find_hparam list.
        let score = ["score_function", "scoring_func", "score_func", "moe_router_activation",
                     "moe_router_activation_func", "expert_selection_fn", "router_score_func",
                     "router_score_function", "scorer", "routing_func"]
            .iter().find_map(|k| tc.and_then(|t| opt_str(t, &[k])).or_else(|| opt_str(cfg, &[k])));
        let gating = match score.as_deref() {
            None => None,
            Some("softmax") => Some(1),
            Some("sigmoid") => Some(2),
            Some("sqrt_softplus") | Some("sqrtsoftplus") => Some(4),
            Some(other) => return Err(format!(
                "unsupported MoE router scoring function {other:?} (softmax/sigmoid/sqrt_softplus only)")),
        };
        (Some(n_exp), Some(n_per), Some(moe_ff),
         eff_u64(&["shared_expert_intermediate_size"]), gating)
    } else {
        (None, None, None, None, None)
    };
    Ok(ArchParams {
        arch: arch.clone(),
        context_length,
        embedding_length,
        block_count,
        feed_forward_length: eff_u64(&["intermediate_size", "n_inner", "hidden_dim", "ffn_dim"]),
        head_count,
        head_count_kv: eff_u64(&["num_key_value_heads", "n_kv_heads", "num_kv_heads"])
            .unwrap_or(if arch == "gemma3" { 4 } else { head_count }),
        head_dim,
        rms_eps,
        rope,
        rope_theta,
        rope_dim_count: eff_f64(&["partial_rotary_factor"])
            .and_then(|f| if f > 0.0 && f <= 1.0 { Some((head_dim as f64 * f).round() as u64) } else { None }),
        sliding_window,
        sliding_pattern,
        vocab_size: eff_u64(&["vocab_size"]),
        attn_logit_softcapping,
        final_logit_softcapping,
        norm_shift: gemma,
        head_dim_explicit,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        expert_gating_func,
    })
}

// ---------------------------------------------------------------------------
// Tensor name mapping (HF → GGUF), per llama.cpp TensorNameMap
// ---------------------------------------------------------------------------

fn map_tensor_name(hf: &str, block_count: u64, gemma: bool) -> Result<Option<String>> {
    let (base, suffix) = if let Some(b) = hf.strip_suffix(".weight") {
        (b, ".weight")
    } else if let Some(b) = hf.strip_suffix(".bias") {
        (b, ".bias")
    } else {
        return Ok(None);
    };
    // llama.cpp TextModel.filter_tensors strips "language_model." anywhere
    // (Gemma3 multimodal checkpoints nest the text model under it).
    let b = base.strip_prefix("model.").unwrap_or(base);
    let b = b.strip_prefix("language_model.").unwrap_or(b);
    let mapped: String = if b == "embed_tokens" {
        "token_embd".into()
    } else if b == "norm" {
        "output_norm".into()
    } else if b == "lm_head" {
        "output".into()
    } else if let Some(rest) = b.strip_prefix("layers.") {
        let (idx_str, sub) = rest.split_once('.')
            .ok_or_else(|| format!("tensor {hf:?}: malformed layer name"))?;
        let i: u64 = idx_str.parse()
            .map_err(|_| format!("tensor {hf:?}: layer index {idx_str:?} is not a number"))?;
        if i >= block_count {
            return Err(format!("tensor {hf:?}: layer index {i} >= block_count {block_count}"));
        }
        let kind = match sub {
            "input_layernorm" => "attn_norm",
            "self_attn.q_proj" => "attn_q",
            "self_attn.k_proj" => "attn_k",
            "self_attn.v_proj" => "attn_v",
            "self_attn.o_proj" => "attn_output",
            "self_attn.q_norm" => "attn_q_norm",
            "self_attn.k_norm" => "attn_k_norm",
            // Gemma sandwich norms (llama.cpp tensor_mapping: ATTN_POST_NORM /
            // FFN_PRE_NORM / FFN_POST_NORM, GGUF names as in ggml-org files).
            // Dense llama/qwen keep post_attention_layernorm as the pre-FFN norm.
            "post_attention_layernorm" => if gemma { "post_attention_norm" } else { "ffn_norm" },
            "pre_feedforward_layernorm" => if gemma { "ffn_norm" } else { return Ok(None); },
            "post_feedforward_layernorm" => if gemma { "post_ffw_norm" } else { return Ok(None); },
            "mlp.gate_proj" => "ffn_gate",
            "mlp.up_proj" => "ffn_up",
            "mlp.down_proj" => "ffn_down",
            _ => return Ok(None),
        };
        format!("blk.{i}.{kind}")
    } else {
        return Ok(None);
    };
    Ok(Some(format!("{mapped}{suffix}")))
}

/// MoE 1:1 mappings (router + shared expert), per llama.cpp
/// TensorNameMap (FFN_GATE_INP / FFN_*_SHEXP / FFN_GATE_INP_SHEXP).
/// Stacked/per-expert expert weights are NOT 1:1 — handled by the
/// expert-plan pass in convert(), not here.
fn map_moe_tensor_name(hf: &str, block_count: u64) -> Result<Option<String>> {
    let (base, suffix) = if let Some(b) = hf.strip_suffix(".weight") {
        (b, ".weight")
    } else if let Some(b) = hf.strip_suffix(".bias") {
        (b, ".bias")
    } else {
        return Ok(None);
    };
    let b = base.strip_prefix("model.").unwrap_or(base);
    let Some(rest) = b.strip_prefix("layers.") else { return Ok(None) };
    let (idx_str, sub) = rest.split_once('.')
        .ok_or_else(|| format!("tensor {hf:?}: malformed layer name"))?;
    let i: u64 = idx_str.parse()
        .map_err(|_| format!("tensor {hf:?}: layer index {idx_str:?} is not a number"))?;
    if i >= block_count {
        return Err(format!("tensor {hf:?}: layer index {i} >= block_count {block_count}"));
    }
    let kind = match sub {
        "mlp.gate" => "ffn_gate_inp",
        "mlp.shared_expert.gate_proj" => "ffn_gate_shexp",
        "mlp.shared_expert.up_proj" => "ffn_up_shexp",
        "mlp.shared_expert.down_proj" => "ffn_down_shexp",
        "mlp.shared_expert_gate" => "ffn_gate_inp_shexp",
        _ => return Ok(None),
    };
    Ok(Some(format!("blk.{i}.{kind}{suffix}")))
}

/// llama.cpp `LlamaModel.permute` row order: for each head, dst rows
/// interleave the two halves of the source head block.
fn permuted_row_order(rows: u64, heads: u64) -> Result<Vec<u64>> {
    if heads == 0 || rows % heads != 0 {
        return Err(format!("cannot permute {rows} rows over {heads} heads"));
    }
    let hd = rows / heads;
    if hd % 2 != 0 {
        return Err(format!("Q/K permute needs even head_dim, got {hd}"));
    }
    let mut order = Vec::with_capacity(rows as usize);
    for h in 0..heads {
        for bb in 0..hd / 2 {
            for a in 0..2 {
                order.push(h * hd + a * (hd / 2) + bb);
            }
        }
    }
    Ok(order)
}

// ---------------------------------------------------------------------------
// Tokenizer (tokenizer.json BPE → GGUF tokenizer.ggml.*)
// ---------------------------------------------------------------------------

const TOKEN_NORMAL: i32 = 1;
const TOKEN_CONTROL: i32 = 3;
const TOKEN_USER: i32 = 4;
const TOKEN_UNUSED: i32 = 5;

struct TokData {
    /// GGUF `tokenizer.ggml.model`: "gpt2" (BPE) or "llama" (SPM).
    model_kind: &'static str,
    tokens: Vec<String>,
    merges: Vec<String>,
    /// SPM merge scores (empty for BPE).
    scores: Vec<f32>,
    types: Vec<i32>,
    bos: Option<u64>,
    eos: Option<u64>,
    unk: Option<u64>,
    pad: Option<u64>,
    add_bos: Option<bool>,
    add_space_prefix: Option<bool>,
    /// GGUF `tokenizer.ggml.pre` (None = omit key; SPM path).
    pre: Option<String>,
    chat_template: Option<String>,
}

fn json_file(path: &Path) -> Result<Json> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    crate::json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn collect_split_patterns(v: &Json, out: &mut Vec<String>) {
    match v {
        Json::Obj(_) => {
            if v.get("type").and_then(|t| t.as_str()) == Some("Split") {
                if let Some(p) = v.get("pattern") {
                    match p {
                        Json::Obj(_) => {
                            for k in ["Regex", "String"] {
                                if let Some(s) = p.get(k).and_then(|x| x.as_str()) {
                                    out.push(s.to_string());
                                }
                            }
                        }
                        Json::Str(s) => out.push(s.clone()),
                        _ => {}
                    }
                }
            }
            if let Json::Obj(m) = v {
                for (_, x) in m { collect_split_patterns(x, out); }
            }
        }
        Json::Arr(a) => for x in a { collect_split_patterns(x, out); },
        _ => {}
    }
}

fn detect_pre(tok: &Json, arch: &str) -> Result<String> {
    let mut patterns = Vec::new();
    if let Some(pt) = tok.get("pre_tokenizer") { collect_split_patterns(pt, &mut patterns); }
    if let Some(p) = patterns.first() {
        // llama3: qwen2 pattern with \p{N}{1,3} digit groups (llama-vocab.cpp).
        if p.contains("\\p{N}{1,3}") || p.contains("\\p{N}{1, 3}") {
            return Ok("llama-bpe".into());
        }
        // qwen2: single digit, optional prefix char before letters.
        if p.contains("[^\\r\\n\\p{L}\\p{N}]?\\p{L}+") && p.contains("|\\p{N}|") {
            return Ok("qwen2".into());
        }
        // GPT-2: ?\p{L}+ / ?\p{N}+ runs.
        if p.contains("?\\p{L}+") && p.contains("?\\p{N}+") {
            return Ok("gpt2".into());
        }
        return Err(format!(
            "unrecognized pre-tokenizer Split pattern in tokenizer.json: {p:.120}… \
             (squeeze supports the gpt2/qwen2/llama3 patterns only)"));
    }
    // ByteLevel-only pre-tokeniser uses regex implicitly = GPT-2 pattern,
    // unless use_regex is explicitly false (then the split happened earlier
    // in a stage we cannot see; arch-family default below is the fallback).
    if let Some(pt) = tok.get("pre_tokenizer") {
        if bytelevel_use_regex(pt) == Some(true) { return Ok("gpt2".into()); }
    }
    // No explicit pattern: arch family's canonical pre-tokeniser (llama.cpp
    // llama-vocab families), documented fallback — not a vocab-size guess.
    Ok(match arch {
        "qwen2" | "qwen3" | "qwen3moe" => "qwen2",
        _ => "llama-bpe",
    }.into())
}

/// add_bos from a tokenizer.json post_processor: TemplateProcessing whose
/// single sequence starts with a SpecialToken ⇒ true; ByteLevel ⇒ false.
fn post_processor_add_bos(v: &Json, add_bos: &mut Option<bool>) {
    match v {
        Json::Obj(_) => {
            match v.get("type").and_then(|t| t.as_str()) {
                Some("TemplateProcessing") => {
                    if let Some(single) = v.get("single").and_then(|s| s.as_arr()) {
                        if single.len() > 1 && single[0].get("SpecialToken").is_some() {
                            *add_bos = Some(true);
                        }
                    }
                }
                Some("ByteLevel") => {
                    if add_bos.is_none() { *add_bos = Some(false); }
                }
                _ => {}
            }
            if let Json::Obj(m) = v { for (_, x) in m { post_processor_add_bos(x, add_bos); } }
        }
        Json::Arr(a) => for x in a { post_processor_add_bos(x, add_bos); },
        _ => {}
    }
}

fn bytelevel_use_regex(v: &Json) -> Option<bool> {
    match v {
        Json::Obj(_) => {
            if v.get("type").and_then(|t| t.as_str()) == Some("ByteLevel") {
                return Some(v.get("use_regex").and_then(|x| x.as_bool()).unwrap_or(true));
            }
            if let Json::Obj(m) = v {
                for (_, x) in m {
                    if let Some(b) = bytelevel_use_regex(x) { return Some(b); }
                }
            }
            None
        }
        Json::Arr(a) => a.iter().find_map(bytelevel_use_regex),
        _ => None,
    }
}

fn special_content(v: Option<&Json>) -> Option<String> {
    let v = v?;
    match v {
        Json::Str(s) => Some(s.clone()),
        Json::Obj(_) => v.get("content").and_then(|c| c.as_str()).map(|s| s.to_string()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// SentencePiece .model (ModelProto protobuf) extraction
// ---------------------------------------------------------------------------

fn pb_varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v: u64 = 0;
    let mut shift = 0u32;
    loop {
        let byte = *b.get(*pos).ok_or("truncated protobuf varint")?;
        *pos += 1;
        if shift >= 64 { return Err("protobuf varint overflow".into()); }
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 { return Ok(v); }
        shift += 7;
    }
}
fn pb_tag(b: &[u8], pos: &mut usize) -> Result<(u32, u32)> {
    let v = pb_varint(b, pos)?;
    let field = (v >> 3) as u32;
    if field == 0 { return Err("protobuf: field number 0".into()); }
    Ok((field, (v & 7) as u32))
}
fn pb_bytes<'a>(b: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = pb_varint(b, pos)? as usize;
    let end = pos.checked_add(len).ok_or("protobuf length overflow")?;
    if end > b.len() { return Err("truncated protobuf length-delimited field".into()); }
    let s = &b[*pos..end];
    *pos = end;
    Ok(s)
}
fn pb_skip(b: &[u8], pos: &mut usize, wire: u32) -> Result<()> {
    match wire {
        0 => { pb_varint(b, pos)?; }
        1 => { if *pos + 8 > b.len() { return Err("truncated protobuf 64-bit field".into()); } *pos += 8; }
        2 => { pb_bytes(b, pos)?; }
        5 => { if *pos + 4 > b.len() { return Err("truncated protobuf 32-bit field".into()); } *pos += 4; }
        w => return Err(format!("unsupported protobuf wire type {w}")),
    }
    Ok(())
}

#[derive(Debug)]
struct SpmProto {
    pieces: Vec<(String, f32, i32)>,
    unk_id: Option<i64>, bos_id: Option<i64>, eos_id: Option<i64>, pad_id: Option<i64>,
    add_dummy_prefix: Option<bool>,
    has_charsmap: bool,
}

/// Parse a sentencepiece ModelProto. Field numbers per
/// `sentencepiece_model.proto`: pieces=1; SentencePiece piece=1(score=2,
/// type=3); trainer_spec unk/bos/eos/pad ids = 40/41/42/43 (int32);
/// normalizer_spec add_dummy_prefix=3, precompiled_charsmap=2.
fn parse_sentencepiece(bytes: &[u8]) -> Result<SpmProto> {
    let mut out = SpmProto {
        pieces: Vec::new(), unk_id: None, bos_id: None, eos_id: None, pad_id: None,
        add_dummy_prefix: None, has_charsmap: false,
    };
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire) = pb_tag(bytes, &mut pos)?;
        match field {
            1 => {
                if wire != 2 { return Err(format!("ModelProto.pieces: wire type {wire}, expected 2")); }
                let msg = pb_bytes(bytes, &mut pos)?;
                let (piece, score, ty) = parse_sp_piece(msg)?;
                out.pieces.push((piece, score, ty));
            }
            2 => {
                if wire != 2 { return Err(format!("ModelProto.trainer_spec: wire type {wire}, expected 2")); }
                let msg = pb_bytes(bytes, &mut pos)?;
                parse_sp_trainer_spec(msg, &mut out)?;
            }
            3 => {
                if wire != 2 { return Err(format!("ModelProto.normalizer_spec: wire type {wire}, expected 2")); }
                let msg = pb_bytes(bytes, &mut pos)?;
                parse_sp_normalizer_spec(msg, &mut out)?;
            }
            _ => pb_skip(bytes, &mut pos, wire)?,
        }
    }
    if out.pieces.is_empty() {
        return Err("tokenizer.model: no pieces found (not a sentencepiece ModelProto?)".into());
    }
    Ok(out)
}

fn parse_sp_piece(msg: &[u8]) -> Result<(String, f32, i32)> {
    let mut piece: Option<String> = None;
    let mut score: f32 = 0.0;
    let mut ty: i64 = 1; // proto default NORMAL
    let mut pos = 0usize;
    while pos < msg.len() {
        let (field, wire) = pb_tag(msg, &mut pos)?;
        match field {
            1 => {
                if wire != 2 { return Err(format!("SentencePiece.piece: wire type {wire}, expected 2")); }
                let raw = pb_bytes(msg, &mut pos)?;
                piece = Some(String::from_utf8(raw.to_vec())
                    .map_err(|_| "SentencePiece.piece is not valid UTF-8")?);
            }
            2 => {
                if wire != 5 { return Err(format!("SentencePiece.score: wire type {wire}, expected 5 (float)")); }
                if pos + 4 > msg.len() { return Err("truncated SentencePiece.score".into()); }
                score = f32::from_le_bytes(msg[pos..pos + 4].try_into().unwrap());
                pos += 4;
            }
            3 => {
                if wire != 0 { return Err(format!("SentencePiece.type: wire type {wire}, expected 0 (enum)")); }
                ty = pb_varint(msg, &mut pos)? as i64;
            }
            _ => pb_skip(msg, &mut pos, wire)?,
        }
    }
    let piece = piece.ok_or("SentencePiece entry missing piece field")?;
    // Identity map: SPM Type enum == GGUF TokenType numbering (verified
    // against sentencepiece_model_pb2 and gguf constants.py).
    let ty = match ty {
        1..=6 => ty as i32,
        other => return Err(format!("SentencePiece {piece:?}: unknown piece type {other}")),
    };
    Ok((piece, score, ty))
}

fn parse_sp_trainer_spec(msg: &[u8], out: &mut SpmProto) -> Result<()> {
    let mut pos = 0usize;
    while pos < msg.len() {
        let (field, wire) = pb_tag(msg, &mut pos)?;
        match field {
            40 | 41 | 42 | 43 => {
                if wire != 0 { return Err(format!("TrainerSpec field {field}: wire type {wire}, expected 0")); }
                let v = pb_varint(msg, &mut pos)? as i64;
                match field {
                    40 => out.unk_id = Some(v),
                    41 => out.bos_id = Some(v),
                    42 => out.eos_id = Some(v),
                    _ => out.pad_id = Some(v),
                }
            }
            _ => pb_skip(msg, &mut pos, wire)?,
        }
    }
    Ok(())
}

fn parse_sp_normalizer_spec(msg: &[u8], out: &mut SpmProto) -> Result<()> {
    let mut pos = 0usize;
    while pos < msg.len() {
        let (field, wire) = pb_tag(msg, &mut pos)?;
        match field {
            2 => {
                if wire != 2 { return Err(format!("NormalizerSpec.precompiled_charsmap: wire type {wire}")); }
                if !pb_bytes(msg, &mut pos)?.is_empty() { out.has_charsmap = true; }
            }
            3 => {
                if wire != 0 { return Err(format!("NormalizerSpec.add_dummy_prefix: wire type {wire}")); }
                out.add_dummy_prefix = Some(pb_varint(msg, &mut pos)? != 0);
            }
            _ => pb_skip(msg, &mut pos, wire)?,
        }
    }
    Ok(())
}

/// Effective trainer id with pb2 semantics: explicit value wins (negative
/// = none), absent field falls back to the pb2 descriptor default.
fn spm_effective_id(present: Option<i64>, default: i64, n: usize, fallback: Option<u64>) -> Option<u64> {
    match present {
        Some(v) => if v >= 0 && (v as usize) < n { Some(v as u64) } else if v < 0 { None } else { fallback },
        None => if default >= 0 && (default as usize) < n { Some(default as u64) } else { fallback },
    }
}

fn load_spm_tokenizer(dir: &Path, cfg: &Json, vocab_size: Option<u64>) -> Result<TokData> {
    let path = dir.join("tokenizer.model");
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let proto = parse_sentencepiece(&bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if proto.has_charsmap {
        eprintln!("warning: tokenizer.model carries a precompiled normalization charsmap; \
                   squeeze/llama.cpp SPM sessions do not apply it (assumes llama-style identity normalization)");
    }
    let n_pieces = proto.pieces.len();
    let target = vocab_size.unwrap_or(n_pieces as u64);
    if (n_pieces as u64) > target {
        return Err(format!(
            "tokenizer.model has {n_pieces} pieces but config vocab_size is {target}: embedding would be too small"));
    }
    let mut tokens: Vec<String> = Vec::with_capacity(target as usize);
    let mut scores: Vec<f32> = Vec::with_capacity(target as usize);
    let mut types: Vec<i32> = Vec::with_capacity(target as usize);
    for (piece, score, ty) in &proto.pieces {
        tokens.push(piece.clone());
        scores.push(*score);
        types.push(*ty);
    }
    // Pad to config vocab_size like llama.cpp _create_vocab_sentencepiece
    // (preallocated [PAD{i}] / UNUSED / score -10000).
    for id in n_pieces..target as usize {
        tokens.push(format!("[PAD{id}]"));
        scores.push(-10000.0);
        types.push(TOKEN_UNUSED);
    }
    let tc_path = dir.join("tokenizer_config.json");
    let tc: Option<Json> = if tc_path.is_file() { Some(json_file(&tc_path)?) } else { None };
    // Vendor overlay (base.py): added_tokens.json then added_tokens_decoder
    // replace slots < target, score -1000; special→CONTROL else USER_DEFINED.
    if let Some(added) = {
        let p = dir.join("added_tokens.json");
        if p.is_file() { Some(json_file(&p)?) } else { None }
    } {
        if let Json::Obj(m) = &added {
            for (content, id_json) in m {
                let Some(id) = id_json.as_u64() else { continue };
                if (id as usize) >= target as usize {
                    eprintln!("warning: ignore added token {content:?} id {id}: out of range (max {})", target - 1);
                    continue;
                }
                tokens[id as usize] = content.clone();
                scores[id as usize] = -1000.0;
                types[id as usize] = TOKEN_USER;
            }
        }
    }
    if let Some(decoder) = tc.as_ref().and_then(|c| c.get("added_tokens_decoder")) {
        if let Json::Obj(m) = decoder {
            for (id_str, data) in m {
                let Ok(id) = id_str.parse::<u64>() else { continue };
                let Some(content) = data.get("content").and_then(|v| v.as_str()) else { continue };
                if (id as usize) >= target as usize {
                    eprintln!("warning: ignore added token {content:?} id {id}: out of range (max {})", target - 1);
                    continue;
                }
                let special = data.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                if special {
                    types[id as usize] = TOKEN_CONTROL;
                    tokens[id as usize] = content.to_string();
                } else {
                    types[id as usize] = TOKEN_USER;
                    tokens[id as usize] = content.replace("\u{2581}", " ");
                }
                scores[id as usize] = -1000.0;
            }
        }
    }
    let id_of: HashMap<&str, u64> = tokens.iter().enumerate()
        .map(|(i, t)| (t.as_str(), i as u64)).collect();
    let tc_content = |key: &str| -> Option<u64> {
        let content = special_content(tc.as_ref().and_then(|c| c.get(key)))?;
        id_of.get(content.as_str()).copied()
    };
    let cfg_id = |key: &str| -> Option<u64> {
        match cfg.get(key)? {
            Json::Arr(a) => a.first().and_then(|v| v.as_u64()),
            v => v.as_u64(),
        }
    };
    let n = n_pieces;
    let unk = spm_effective_id(proto.unk_id, 0, n, tc_content("unk_token").or_else(|| cfg_id("unk_token_id")));
    let bos = spm_effective_id(proto.bos_id, 1, n, tc_content("bos_token").or_else(|| cfg_id("bos_token_id")));
    let eos = spm_effective_id(proto.eos_id, 2, n, tc_content("eos_token").or_else(|| cfg_id("eos_token_id")));
    let pad = spm_effective_id(proto.pad_id, -1, n, tc_content("pad_token").or_else(|| cfg_id("pad_token_id")));
    let add_bos = tc.as_ref().and_then(|c| c.get("add_bos_token")).and_then(|v| v.as_bool())
        .or(Some(bos.is_some()));
    // pb2 NormalizerSpec.add_dummy_prefix default is true.
    let add_space_prefix = Some(proto.add_dummy_prefix.unwrap_or(true));
    let chat_template = tc.as_ref()
        .and_then(|c| c.get("chat_template")).and_then(|v| v.as_str()).map(|s| s.to_string())
        .or_else(|| {
            let p = dir.join("chat_template.jinja");
            if p.is_file() { std::fs::read_to_string(&p).ok() } else { None }
        });
    Ok(TokData {
        model_kind: "llama",
        tokens, merges: Vec::new(), scores, types,
        bos, eos, unk, pad, add_bos, add_space_prefix,
        pre: None,
        chat_template,
    })
}

/// tokenizer.json with `model.byte_fallback=true`: an SPM vocab converted to
/// fast-tokenizer BPE form (raw ▁ pieces, `<0xXX>` byte pieces, [A,B] merges,
/// Split-on-space pre-tokenizer). Emitted as GGUF SPM (`llama` model kind):
/// pieces verbatim, scores derived from merge ranks (piece created by merge
/// rank r gets score -r; never-merged pieces sort below all merges), BYTE
/// type for `<0xXX>` pieces. The fast normalizer is metaspace-only; the
/// runtime's SPM NFKC approximation is the documented residual (same as the
/// tokenizer.model path).
fn load_bytefallback_tokenizer(dir: &Path, tok: &Json, cfg: &Json, vocab_size: Option<u64>) -> Result<TokData> {
    let model = tok.get("model").ok_or("tokenizer.json: missing model")?;
    let vocab_obj = match model.get("vocab") {
        Some(Json::Obj(m)) => m.clone(),
        _ => return Err("tokenizer.json (byte_fallback): model.vocab is not an object".into()),
    };
    let is_byte_piece = |s: &str| -> bool {
        s.len() == 6 && s.starts_with("<0x") && s.ends_with('>')
            && s[3..5].chars().all(|c| c.is_ascii_hexdigit())
    };
    let mut by_id: HashMap<u64, (String, i32)> = HashMap::new();
    for (content, id_json) in &vocab_obj {
        let id = num_u64(id_json, "tokenizer vocab id")?;
        let ty = if is_byte_piece(content) { 6 } else { TOKEN_NORMAL };
        if by_id.insert(id, (content.clone(), ty)).is_some() {
            return Err(format!("tokenizer.json: duplicate vocab id {id}"));
        }
    }
    if let Some(added) = tok.get("added_tokens").and_then(|v| v.as_arr()) {
        for item in added {
            let id = item.get("id").and_then(|v| v.as_u64())
                .ok_or("tokenizer.json added_tokens entry missing numeric id")?;
            let content = item.get("content").and_then(|v| v.as_str())
                .ok_or("tokenizer.json added_tokens entry missing content")?.to_string();
            let special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
            let ty = if special { TOKEN_CONTROL } else { TOKEN_USER };
            match by_id.get_mut(&id) {
                Some((existing, ety)) if *existing == content => { *ety = ty; }
                Some((existing, _)) => {
                    return Err(format!(
                        "tokenizer.json: added token id {id} conflicts: vocab has {existing:?}, added says {content:?}"));
                }
                None => { by_id.insert(id, (content, ty)); }
            }
        }
    }
    if by_id.is_empty() { return Err("tokenizer.json: empty vocab".into()); }
    let max_id = *by_id.keys().max().unwrap();
    let target = vocab_size.unwrap_or(max_id + 1);
    if max_id + 1 > target {
        return Err(format!(
            "tokenizer has ids up to {max_id} but config vocab_size is {target}: embedding would be too small"));
    }
    let mut tokens: Vec<String> = Vec::with_capacity(target as usize);
    let mut types: Vec<i32> = Vec::with_capacity(target as usize);
    for id in 0..target {
        match by_id.get(&id) {
            Some((content, ty)) => { tokens.push(content.clone()); types.push(*ty); }
            None => { tokens.push(format!("[PAD{id}]")); types.push(TOKEN_UNUSED); }
        }
    }
    let id_of: HashMap<&str, u64> = tokens.iter().enumerate()
        .map(|(i, t)| (t.as_str(), i as u64)).collect();
    // Scores from merge ranks (first merge creating a piece wins).
    let mut scores: Vec<f32> = (0..target).map(|i| -1_000_000.0f32 - i as f32).collect();
    let mut scored = vec![false; target as usize];
    if let Some(ms) = model.get("merges").and_then(|v| v.as_arr()) {
        for (rank, m) in ms.iter().enumerate() {
            let concat: Option<String> = match m {
                Json::Str(s) => s.split_once(' ').map(|(a, b)| format!("{a}{b}")),
                Json::Arr(pair) if pair.len() == 2 => match (pair[0].as_str(), pair[1].as_str()) {
                    (Some(a), Some(b)) => Some(format!("{a}{b}")),
                    _ => None,
                },
                _ => None,
            };
            if let Some(c) = concat {
                if let Some(&id) = id_of.get(c.as_str()) {
                    if !scored[id as usize] {
                        scored[id as usize] = true;
                        scores[id as usize] = -(rank as f32);
                    }
                }
            }
        }
    } else {
        eprintln!("warning: byte_fallback tokenizer.json without merges: SPM scores fall back to token-id order");
    }

    let tc_path = dir.join("tokenizer_config.json");
    let tc: Option<Json> = if tc_path.is_file() { Some(json_file(&tc_path)?) } else { None };
    let lookup_content = |key: &str| -> Option<u64> {
        let content = special_content(tc.as_ref().and_then(|c| c.get(key)))?;
        id_of.get(content.as_str()).copied()
    };
    let lookup_cfg_id = |key: &str| -> Option<u64> {
        match cfg.get(key)? {
            Json::Arr(a) => a.first().and_then(|v| v.as_u64()),
            v => v.as_u64(),
        }
    };
    let bos = lookup_content("bos_token").or_else(|| lookup_cfg_id("bos_token_id"));
    let eos = lookup_content("eos_token").or_else(|| lookup_cfg_id("eos_token_id"));
    let unk = lookup_content("unk_token").or_else(|| lookup_cfg_id("unk_token_id"))
        .or_else(|| special_content(model.get("unk_token"))
            .and_then(|c| id_of.get(c.as_str()).copied()));
    let pad = lookup_content("pad_token").or_else(|| lookup_cfg_id("pad_token_id"));

    let mut add_bos: Option<bool> = None;
    if let Some(pp) = tok.get("post_processor") { post_processor_add_bos(pp, &mut add_bos); }
    if add_bos.is_none() {
        add_bos = tc.as_ref().and_then(|c| c.get("add_bos_token")).and_then(|v| v.as_bool());
    }
    let chat_template = tc.as_ref()
        .and_then(|c| c.get("chat_template")).and_then(|v| v.as_str()).map(|s| s.to_string())
        .or_else(|| {
            let p = dir.join("chat_template.jinja");
            if p.is_file() { std::fs::read_to_string(&p).ok() } else { None }
        });

    Ok(TokData {
        model_kind: "llama",
        tokens, merges: Vec::new(), scores, types, bos, eos, unk, pad, add_bos,
        // Split-on-space pre-tokenizer = metaspace without dummy prefix.
        add_space_prefix: Some(false),
        pre: None,
        chat_template,
    })
}

fn load_tokenizer(dir: &Path, arch: &str, cfg: &Json, vocab_size: Option<u64>) -> Result<TokData> {
    let tj_path = dir.join("tokenizer.json");
    if !tj_path.is_file() {
        if dir.join("tokenizer.model").is_file() {
            return load_spm_tokenizer(dir, cfg, vocab_size);
        }
        return Err(format!(
            "no tokenizer.json or tokenizer.model in {}: squeeze convert does not write tokenizer-less GGUFs \
             (squeeze run/serve need tokenizer.ggml.*); provide a BPE tokenizer.json or SentencePiece tokenizer.model",
            dir.display()));
    }
    let tok = json_file(&tj_path)?;
    let model = tok.get("model").ok_or("tokenizer.json: missing model")?;
    let mtype = model.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if mtype != "BPE" {
        return Err(format!(
            "unsupported tokenizer.json model.type {mtype:?}: squeeze convert v1 handles BPE only \
             (WordPiece/Unigram/SentencePiece are out of scope)"));
    }
    if model.get("byte_fallback").and_then(|v| v.as_bool()).unwrap_or(false) {
        // SPM-derived fast tokenizer (Gemma3 dirs without tokenizer.model):
        // emit GGUF SPM tokenizer instead of GPT2 BPE.
        return load_bytefallback_tokenizer(dir, &tok, cfg, vocab_size);
    }
    if let Some(dec) = tok.get("decoder") {
        let dt = dec.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if !dt.is_empty() && dt != "ByteLevel" {
            return Err(format!("unsupported tokenizer.json decoder.type {dt:?}: expected ByteLevel"));
        }
    }
    let vocab_obj = match model.get("vocab") {
        Some(Json::Obj(m)) => m.clone(),
        _ => return Err("tokenizer.json model.vocab is not an object".into()),
    };
    // id -> (content, is_added, special)
    let mut by_id: HashMap<u64, (String, i32)> = HashMap::new();
    for (content, id_json) in &vocab_obj {
        let id = num_u64(id_json, "tokenizer vocab id")?;
        if by_id.insert(id, (content.clone(), TOKEN_NORMAL)).is_some() {
            return Err(format!("tokenizer.json: duplicate vocab id {id}"));
        }
    }
    if let Some(added) = tok.get("added_tokens").and_then(|v| v.as_arr()) {
        for item in added {
            let id = item.get("id").and_then(|v| v.as_u64())
                .ok_or("tokenizer.json added_tokens entry missing numeric id")?;
            let content = item.get("content").and_then(|v| v.as_str())
                .ok_or("tokenizer.json added_tokens entry missing content")?.to_string();
            let special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
            let ty = if special { TOKEN_CONTROL } else { TOKEN_USER };
            match by_id.get(&id) {
                Some((existing, _)) if *existing == content => {}
                Some((existing, _)) => {
                    return Err(format!(
                        "tokenizer.json: added token id {id} conflicts: vocab has {existing:?}, added says {content:?}"));
                }
                None => { by_id.insert(id, (content, ty)); }
            }
        }
    }
    if by_id.is_empty() { return Err("tokenizer.json: empty vocab".into()); }
    let max_id = *by_id.keys().max().unwrap();
    let target = vocab_size.unwrap_or(max_id + 1);
    if max_id + 1 > target {
        return Err(format!(
            "tokenizer has ids up to {max_id} but config vocab_size is {target}: embedding would be too small"));
    }
    let mut tokens: Vec<String> = Vec::with_capacity(target as usize);
    let mut types: Vec<i32> = Vec::with_capacity(target as usize);
    for id in 0..target {
        match by_id.get(&id) {
            Some((content, ty)) => { tokens.push(content.clone()); types.push(*ty); }
            None => { tokens.push(format!("[PAD{id}]")); types.push(TOKEN_UNUSED); }
        }
    }
    let id_of: HashMap<&str, u64> = tokens.iter().enumerate()
        .map(|(i, t)| (t.as_str(), i as u64)).collect();

    // merges: list order = rank order. Accept "A B" strings and [A, B] pairs
    // (transformers >= 4.45 pair format; literal spaces become U+0120, the
    // byte-level space, as in llama.cpp vocab.py).
    let mut merges: Vec<String> = Vec::new();
    if let Some(ms) = model.get("merges").and_then(|v| v.as_arr()) {
        for m in ms {
            match m {
                Json::Str(s) => merges.push(s.clone()),
                Json::Arr(pair) if pair.len() == 2 => {
                    let a = pair[0].as_str().ok_or("tokenizer merges pair entry is not a string")?;
                    let b = pair[1].as_str().ok_or("tokenizer merges pair entry is not a string")?;
                    merges.push(format!("{} {}", a.replace(' ', "\u{0120}"), b.replace(' ', "\u{0120}")));
                }
                _ => return Err("tokenizer.json model.merges: entry is neither string nor [A, B] pair".into()),
            }
        }
    }

    let tc_path = dir.join("tokenizer_config.json");
    let tc: Option<Json> = if tc_path.is_file() { Some(json_file(&tc_path)?) } else { None };
    let lookup_content = |key: &str| -> Option<u64> {
        let content = special_content(tc.as_ref().and_then(|c| c.get(key)))?;
        id_of.get(content.as_str()).copied()
    };
    let lookup_cfg_id = |key: &str| -> Option<u64> {
        match cfg.get(key)? {
            Json::Arr(a) => a.first().and_then(|v| v.as_u64()),
            v => v.as_u64(),
        }
    };
    // Precedence mirrors llama.cpp SpecialVocab: tokenizer files first,
    // config.json *_token_id only fills gaps.
    let bos = lookup_content("bos_token").or_else(|| lookup_cfg_id("bos_token_id"));
    let eos = lookup_content("eos_token").or_else(|| lookup_cfg_id("eos_token_id"));
    let unk = lookup_content("unk_token")
        .or_else(|| lookup_cfg_id("unk_token_id"))
        .or_else(|| special_content(model.get("unk_token"))
            .and_then(|c| id_of.get(c.as_str()).copied()));
    let pad = lookup_content("pad_token").or_else(|| lookup_cfg_id("pad_token_id"));

    // add_bos: post_processor wins over tokenizer_config (vocab.py).
    let mut add_bos: Option<bool> = None;
    if let Some(pp) = tok.get("post_processor") { post_processor_add_bos(pp, &mut add_bos); }
    if add_bos.is_none() {
        add_bos = tc.as_ref().and_then(|c| c.get("add_bos_token")).and_then(|v| v.as_bool());
    }

    let chat_template = tc.as_ref()
        .and_then(|c| c.get("chat_template")).and_then(|v| v.as_str()).map(|s| s.to_string())
        .or_else(|| {
            let p = dir.join("chat_template.jinja");
            if p.is_file() { std::fs::read_to_string(&p).ok() } else { None }
        });

    Ok(TokData {
        model_kind: "gpt2",
        tokens, merges, scores: Vec::new(), types, bos, eos, unk, pad, add_bos,
        add_space_prefix: None,
        pre: Some(detect_pre(&tok, arch)?),
        chat_template,
    })
}

// ---------------------------------------------------------------------------
// GGUF writing
// ---------------------------------------------------------------------------

enum Meta {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
    F32Arr(Vec<f32>),
}

fn w_str(w: &mut impl Write, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(s.as_bytes()).map_err(|e| e.to_string())
}
fn align_up(v: u64, a: u64) -> u64 { (v + a - 1) / a * a }

fn put(w: &mut impl Write, bytes: &[u8]) -> Result<()> {
    w.write_all(bytes).map_err(|e| e.to_string())
}

struct CountingWriter<W: Write> { w: W, n: u64 }
impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.w.write(buf)?;
        self.n += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> { self.w.flush() }
}

enum TensorData {
    Shard { shard: usize, start: u64, end: u64, permute_heads: Option<u64>,
            upcast_f32: bool, dtype: String,
            /// Gemma norm fold: write elementwise (x + 1) as f32.
            norm_shift: bool },
    /// Byte segments (shard, start, end; data-section-relative) written
    /// sequentially — MoE expert stacking/splitting gathers.
    Gathered(Vec<(usize, u64, u64)>),
    Generated(Vec<u8>),
}

/// Byte segments (tensor-relative offsets) for one part of a stacked HF
/// expert tensor. Gate/up come from `gate_up_proj` shape [E, 2*ff, embd]
/// (gate = first ff rows per expert — llama.cpp Qwen2MoeModel split,
/// HF Qwen3MoeExperts chunk(2) agrees); down from `down_proj` shape
/// [E, embd, ff]. Returns (segments, ff).
fn stacked_expert_segments(shape: &[u64], dtype: &str, part: u32,
                           num_experts: u64) -> Result<(Vec<(u64, u64)>, u64)> {
    let elem = dtype_size(dtype).ok_or_else(|| format!("stacked experts: unknown dtype {dtype}"))?;
    if part == 2 {
        if shape.len() != 3 || shape[0] != num_experts {
            return Err(format!("experts.down_proj: expected shape [num_experts={num_experts}, embd, ff], got {shape:?}"));
        }
        let (embd, ff) = (shape[1], shape[2]);
        let block = embd.checked_mul(ff).and_then(|n| n.checked_mul(elem))
            .ok_or("experts.down_proj: size overflow")?;
        let segs = (0..num_experts).map(|e| (e * block, (e + 1) * block)).collect();
        Ok((segs, ff))
    } else {
        if shape.len() != 3 || shape[0] != num_experts || shape[1] % 2 != 0 {
            return Err(format!("experts.gate_up_proj: expected shape [num_experts={num_experts}, 2*ff, embd], got {shape:?}"));
        }
        let (two_ff, embd) = (shape[1], shape[2]);
        let ff = two_ff / 2;
        let block = ff.checked_mul(embd).and_then(|n| n.checked_mul(elem))
            .ok_or("experts.gate_up_proj: size overflow")?;
        let segs = (0..num_experts)
            .map(|e| {
                let base = e * 2 * block + part as u64 * block;
                (base, base + block)
            })
            .collect();
        Ok((segs, ff))
    }
}

struct OutTensor {
    name: String,
    dims_ggml: Vec<u64>,
    ty: u32,
    data: TensorData,
    size_bytes: u64,
}

/// Embedding/reranker detection (subset of llama.cpp conversion/base.py
/// `_try_set_pooling_type` + qwen.py rerank detection): sentence-
/// transformers `modules.json` Pooling module, `embedding_config.json`,
/// or Qwen3-Reranker name/README/architecture hints. Undetectable
/// pooling layouts in such dirs are loud errors, never silent
/// generator conversion.
struct PoolingInfo {
    pooling_type: u32, // GGUF: 1 mean, 2 cls, 3 last, 4 rank
    rerank: bool,
}

fn detect_pooling(hf_dir: &Path, cfg: &Json) -> Result<Option<PoolingInfo>> {
    // Qwen3 reranker (vendored qwen.py _is_qwen3_reranker, mirrored).
    let arch0 = cfg.get("architectures")
        .and_then(|a| a.as_arr())
        .and_then(|a| a.first())
        .and_then(|a| a.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut hints: Vec<String> = vec![arch0.clone()];
    for k in ["_name_or_path", "model_type"] {
        if let Some(s) = opt_str(cfg, &[k]) { hints.push(s.to_ascii_lowercase()); }
    }
    if let Some(n) = hf_dir.file_name().map(|s| s.to_string_lossy().to_ascii_lowercase()) {
        hints.push(n);
    }
    let readme = std::fs::read_to_string(hf_dir.join("README.md"))
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_rerank = arch0.contains("sequenceclassification")
        || readme.contains("# qwen3-reranker")
        || readme.contains("# qwen3-vl-reranker")
        || hints.iter().any(|h| h.contains("qwen3-reranker") || h.contains("qwen3-vl-reranker"));
    if is_rerank {
        return Ok(Some(PoolingInfo { pooling_type: 4, rerank: true }));
    }
    // sentence-transformers layout: modules.json -> Pooling module dir.
    let modules_path = hf_dir.join("modules.json");
    if modules_path.is_file() {
        let text = std::fs::read_to_string(&modules_path)
            .map_err(|e| format!("cannot read {}: {e}", modules_path.display()))?;
        let doc = crate::json::parse(&text)?;
        if let Some(mods) = doc.as_arr() {
            for m in mods {
                let ty = opt_str(m, &["type"]).unwrap_or_default();
                if ty.ends_with("Pooling") {
                    let rel = opt_str(m, &["path"])
                        .ok_or("modules.json Pooling entry without path")?;
                    let pcfg = json_file(&hf_dir.join(&rel).join("config.json"))?;
                    let b = |k: &str| pcfg.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
                    let pt = if b("pooling_mode_mean_tokens") { 1 }
                        else if b("pooling_mode_cls_token") { 2 }
                        else if b("pooling_mode_lasttoken") { 3 }
                        else {
                            match opt_str(&pcfg, &["pooling_mode"]).as_deref() {
                                Some("mean") => 1,
                                Some("cls") => 2,
                                Some("lasttoken") => 3,
                                other => return Err(format!(
                                    "embedding conversion: unsupported pooling_mode {other:?} (mean/cls/lasttoken only; use official GGUF)")),
                            }
                        };
                    return Ok(Some(PoolingInfo { pooling_type: pt, rerank: false }));
                }
            }
            return Err("embedding conversion: modules.json present but no Pooling module found (unsupported layout; use official GGUF)".into());
        }
    }
    let emb_cfg = hf_dir.join("embedding_config.json");
    if emb_cfg.is_file() {
        let doc = json_file(&emb_cfg)?;
        match opt_str(&doc, &["pooling"]).as_deref() {
            Some("last_token") => return Ok(Some(PoolingInfo { pooling_type: 3, rerank: false })),
            Some(other) => return Err(format!(
                "embedding conversion: unsupported embedding_config.json pooling {other:?} (use official GGUF)")),
            None => {}
        }
    }
    Ok(None)
}

/// llama.cpp generate_extra_tensors(LlamaModel): rope_freqs factors for
/// rope_type "llama3", as f32 bytes (tensor `rope_freqs.weight`).
fn llama3_rope_freqs(rope: &RopeCfg, theta: f64, head_dim: u64) -> Result<Vec<u8>> {
    let dim = head_dim as f64;
    let factor = rope.factor.unwrap_or(8.0);
    let low_f = rope.low_freq_factor.unwrap_or(1.0);
    let high_f = rope.high_freq_factor.unwrap_or(4.0);
    let old_ctx = rope.orig_ctx.unwrap_or(8192) as f64;
    let low_wl = old_ctx / low_f;
    let high_wl = old_ctx / high_f;
    let mut bytes = Vec::with_capacity((head_dim / 2 * 4) as usize);
    for i in 0..head_dim / 2 {
        let freq = 1.0f64 / theta.powf((2.0 * i as f64) / dim);
        let wavelen = 2.0 * std::f64::consts::PI / freq;
        let f = if wavelen < high_wl {
            1.0
        } else if wavelen > low_wl {
            factor
        } else {
            let smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
            1.0 / ((1.0 - smooth) / factor + smooth)
        };
        bytes.extend_from_slice(&(f as f32).to_le_bytes());
    }
    Ok(bytes)
}

pub fn convert(hf_dir: &Path, out_path: &Path) -> Result<Report> {
    let cfg_path = hf_dir.join("config.json");
    let cfg = json_file(&cfg_path)?;
    let mut params = parse_config(&cfg)?;
    let (shards, by_hf) = load_tensors(hf_dir)?;

    // HF name -> GGUF name, detecting collisions.
    let gemma = is_gemma_arch(&params.arch);
    let moe_arch = params.arch == "qwen3moe";
    let mut gguf_of: HashMap<String, String> = HashMap::new(); // gguf -> hf
    for hf in by_hf.keys() {
        let mapped = if moe_arch {
            match map_moe_tensor_name(hf, params.block_count)? {
                Some(g) => Some(g),
                None => map_tensor_name(hf, params.block_count, gemma)?,
            }
        } else {
            map_tensor_name(hf, params.block_count, gemma)?
        };
        if let Some(g) = mapped {
            if let Some(prev) = gguf_of.insert(g.clone(), hf.clone()) {
                return Err(format!("tensors {prev:?} and {hf:?} both map to GGUF tensor {g:?}"));
            }
        } else if !(gemma && (hf.contains("vision_tower") || hf.contains("multi_modal_projector")
            || hf.contains("vision_model")))
            && !(moe_arch && hf.contains(".mlp.experts.")) {
            // Text-only converter: Gemma3 vision tensors are expected here.
            // MoE expert tensors are consumed by the expert-plan pass below.
            eprintln!("warning: skipping unmapped tensor {hf}");
        }
    }
    let src = |gguf: &str| -> Option<&SrcTensor> {
        gguf_of.get(gguf).and_then(|hf| by_hf.get(hf))
    };

    // Resolve fallbacks from tensor shapes (config omits vocab/intermediate).
    if params.vocab_size.is_none() {
        let e = src("token_embd.weight")
            .ok_or("missing required tensor model.embed_tokens.weight")?;
        if e.entry.shape.len() != 2 {
            return Err(format!("model.embed_tokens.weight: expected 2-D [vocab, hidden], got {:?}", e.entry.shape));
        }
        params.vocab_size = Some(e.entry.shape[0]);
    }
    if params.feed_forward_length.is_none() {
        if moe_arch {
            params.feed_forward_length = params.moe_intermediate_size;
        } else {
            let d = src("blk.0.ffn_down.weight")
                .ok_or("missing required tensor model.layers.0.mlp.down_proj.weight")?;
            if d.entry.shape.len() != 2 {
                return Err(format!("model.layers.0.mlp.down_proj.weight: expected 2-D [hidden, ff], got {:?}", d.entry.shape));
            }
            params.feed_forward_length = Some(d.entry.shape[1]);
        }
    }
    let ff = params.feed_forward_length.unwrap();
    let embd = params.embedding_length;
    let hd = params.head_dim;
    let vocab = params.vocab_size.unwrap();

    // ---- MoE expert plan (qwen3moe): stacked gate_up/down parameters or
    // per-expert ModuleList weights -> stacked GGUF expert tensors.
    // Presence is per layer: a layer with neither form falls back to a
    // dense FFN triple (HF mlp_only_layers / decoder_sparse_step > 1).
    let mut layer_is_moe: Vec<bool> = vec![false; params.block_count as usize];
    let mut expert_tensors: Vec<OutTensor> = Vec::new();
    let mut moe_ff_detected: Option<u64> = None;
    let mut shared_ff_detected: Option<u64> = None;
    if moe_arch {
        let n_exp = params.num_experts.unwrap_or(0);
        let moe_ff_cfg = params.moe_intermediate_size.unwrap_or(0);
        if n_exp == 0 {
            return Err("qwen3moe: num_experts is 0".into());
        }
        for i in 0..params.block_count as usize {
            let pfx = format!("model.layers.{i}.mlp.experts");
            // HF stacked experts are bare nn.Parameters (no .weight suffix
            // in safetensors); accept both spellings.
            let gu_name = format!("{pfx}.gate_up_proj.weight");
            let dn_name = format!("{pfx}.down_proj.weight");
            let gu = by_hf.get(&gu_name).or_else(|| by_hf.get(&format!("{pfx}.gate_up_proj")));
            let dn = by_hf.get(&dn_name).or_else(|| by_hf.get(&format!("{pfx}.down_proj")));
            let mut segs_gate: Vec<(usize, u64, u64)> = Vec::new();
            let mut segs_up: Vec<(usize, u64, u64)> = Vec::new();
            let mut segs_down: Vec<(usize, u64, u64)> = Vec::new();
            let mut dtype_gu = String::new();
            let mut dtype_dn = String::new();
            let mut ff_layer: u64 = 0;
            if gu.is_some() || dn.is_some() {
                let gu = gu.ok_or_else(|| format!("layer {i}: {dn_name} present but {gu_name} missing"))?;
                let dn = dn.ok_or_else(|| format!("layer {i}: {gu_name} present but {dn_name} missing"))?;
                if gu.entry.shape.get(2) != Some(&embd) {
                    return Err(format!("layer {i} {gu_name}: expected shape [num_experts, 2*ff, embd={embd}], got {:?}", gu.entry.shape));
                }
                if dn.entry.shape.get(1) != Some(&embd) {
                    return Err(format!("layer {i} {dn_name}: expected shape [num_experts, embd={embd}, ff], got {:?}", dn.entry.shape));
                }
                let (gsegs, ff) = stacked_expert_segments(&gu.entry.shape, &gu.entry.dtype, 0, n_exp)
                    .map_err(|e| format!("layer {i} {gu_name}: {e}"))?;
                let (usegs, _) = stacked_expert_segments(&gu.entry.shape, &gu.entry.dtype, 1, n_exp)
                    .map_err(|e| format!("layer {i} {gu_name}: {e}"))?;
                let (dsegs, ffd) = stacked_expert_segments(&dn.entry.shape, &dn.entry.dtype, 2, n_exp)
                    .map_err(|e| format!("layer {i} {dn_name}: {e}"))?;
                if ff != ffd {
                    return Err(format!("layer {i}: gate_up ff {ff} != down ff {ffd}"));
                }
                ff_layer = ff;
                dtype_gu = gu.entry.dtype.clone();
                dtype_dn = dn.entry.dtype.clone();
                segs_gate = gsegs.iter().map(|&(a, b)| (gu.shard, gu.entry.start + a, gu.entry.start + b)).collect();
                segs_up = usegs.iter().map(|&(a, b)| (gu.shard, gu.entry.start + a, gu.entry.start + b)).collect();
                segs_down = dsegs.iter().map(|&(a, b)| (dn.shard, dn.entry.start + a, dn.entry.start + b)).collect();
            } else if by_hf.contains_key(&format!("{pfx}.0.gate_proj.weight")) {
                for e in 0..n_exp {
                    let gn = format!("{pfx}.{e}.gate_proj.weight");
                    let un = format!("{pfx}.{e}.up_proj.weight");
                    let dn2 = format!("{pfx}.{e}.down_proj.weight");
                    let g = by_hf.get(&gn).ok_or_else(|| format!("missing per-expert tensor {gn} (num_experts={n_exp})"))?;
                    let u = by_hf.get(&un).ok_or_else(|| format!("missing per-expert tensor {un}"))?;
                    let d = by_hf.get(&dn2).ok_or_else(|| format!("missing per-expert tensor {dn2}"))?;
                    if g.entry.shape.len() != 2 || g.entry.shape[1] != embd {
                        return Err(format!("{gn}: expected shape [ff, embd={embd}], got {:?}", g.entry.shape));
                    }
                    if u.entry.shape != g.entry.shape {
                        return Err(format!("{un}: shape {:?} != gate shape {:?}", u.entry.shape, g.entry.shape));
                    }
                    if d.entry.shape.len() != 2 || d.entry.shape != vec![embd, g.entry.shape[0]] {
                        return Err(format!("{dn2}: expected shape [embd={embd}, ff={}], got {:?}", g.entry.shape[0], d.entry.shape));
                    }
                    if e == 0 {
                        ff_layer = g.entry.shape[0];
                        dtype_gu = g.entry.dtype.clone();
                        dtype_dn = d.entry.dtype.clone();
                    }
                    if g.entry.shape[0] != ff_layer {
                        return Err(format!("layer {i} expert {e}: ff {} != {ff_layer} (uniform expert size required)", g.entry.shape[0]));
                    }
                    segs_gate.push((g.shard, g.entry.start, g.entry.end));
                    segs_up.push((u.shard, u.entry.start, u.entry.end));
                    segs_down.push((d.shard, d.entry.start, d.entry.end));
                }
            } else if src(&format!("blk.{i}.ffn_gate.weight")).is_some() {
                continue; // dense layer (mlp_only_layers / sparse step)
            } else {
                return Err(format!(
                    "layer {i}: no MoE experts ({gu_name} or per-expert {pfx}.{{e}}.*.weight) and no dense FFN triple"));
            }
            layer_is_moe[i] = true;
            if moe_ff_cfg > 0 && ff_layer != moe_ff_cfg {
                return Err(format!("layer {i}: expert ff {ff_layer} != moe_intermediate_size {moe_ff_cfg}"));
            }
            match moe_ff_detected {
                None => moe_ff_detected = Some(ff_layer),
                Some(prev) if prev != ff_layer => {
                    return Err(format!("layer {i}: ff_exp {ff_layer} != {prev} from earlier layers (uniform required in v1)"));
                }
                _ => {}
            }
            let mk = |name: String, dims: Vec<u64>, dtype: &str,
                      segs: Vec<(usize, u64, u64)>| -> Result<OutTensor> {
                let ty = ggml_type(dtype, &name)?;
                let size_bytes: u64 = segs.iter().map(|(_, a, b)| b - a).sum();
                Ok(OutTensor { name, dims_ggml: dims, ty, data: TensorData::Gathered(segs), size_bytes })
            };
            expert_tensors.push(mk(format!("blk.{i}.ffn_gate_exps.weight"),
                vec![embd, ff_layer, n_exp], &dtype_gu, segs_gate)?);
            expert_tensors.push(mk(format!("blk.{i}.ffn_up_exps.weight"),
                vec![embd, ff_layer, n_exp], &dtype_gu, segs_up)?);
            expert_tensors.push(mk(format!("blk.{i}.ffn_down_exps.weight"),
                vec![ff_layer, embd, n_exp], &dtype_dn, segs_down)?);
        }
        // Shared-expert width from tensors (any layer) for metadata.
        for i in 0..params.block_count as usize {
            if let Some(s) = src(&format!("blk.{i}.ffn_gate_shexp.weight")) {
                // HF shape [shared_ff, embd]; GGUF dims reversed to [embd, shared_ff].
                if s.entry.shape.len() != 2 || s.entry.shape[1] != embd {
                    return Err(format!("blk.{i}.ffn_gate_shexp.weight: expected HF shape [shared_ff, embd={embd}], got {:?}", s.entry.shape));
                }
                match shared_ff_detected {
                    None => shared_ff_detected = Some(s.entry.shape[0]),
                    Some(prev) if prev != s.entry.shape[0] => {
                        return Err(format!("layer {i}: shared_ff {} != {prev} (uniform required in v1)", s.entry.shape[0]));
                    }
                    _ => {}
                }
            }
        }
        if let (Some(want), Some(got)) = (params.shared_expert_intermediate_size, shared_ff_detected) {
            if want != got {
                return Err(format!("shared_expert_intermediate_size {want} != tensor shared_ff {got}"));
            }
        }
    }

    // Validate required tensors + shapes against config.
    let mut required: Vec<String> = vec![
        "token_embd.weight".into(), "output_norm.weight".into(),
    ];
    for i in 0..params.block_count {
        for k in ["attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                  "attn_output.weight", "ffn_norm.weight"] {
            required.push(format!("blk.{i}.{k}"));
        }
        if moe_arch {
            if layer_is_moe[i as usize] {
                required.push(format!("blk.{i}.ffn_gate_inp.weight"));
            } else {
                for k in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    required.push(format!("blk.{i}.{k}"));
                }
            }
        } else {
            for k in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                required.push(format!("blk.{i}.{k}"));
            }
        }
        if gemma {
            // Gemma sandwich norms are mandatory (runtime rejects layers
            // without post-norm tensors).
            required.push(format!("blk.{i}.post_attention_norm.weight"));
            required.push(format!("blk.{i}.post_ffw_norm.weight"));
        }
    }
    let missing: Vec<&str> = required.iter()
        .filter(|g| src(g).is_none())
        .map(|g| g.as_str()).collect();
    if !missing.is_empty() {
        return Err(format!(
            "missing required tensors for the squeeze dense module: {} \
             (arch {:?}, block_count {}) — check config.json tensor naming",
            missing.join(", "), params.arch, params.block_count));
    }
    // Shape checks: HF shape [rows, cols]; ggml dims reversed on write.
    let check = |gguf: &str, want: &[u64]| -> Result<()> {
        let s = src(gguf).unwrap();
        if s.entry.shape.as_slice() != want {
            return Err(format!(
                "tensor {} (GGUF {:?}): HF shape {:?} != expected {:?} from config.json",
                gguf_of[gguf], gguf, s.entry.shape, want));
        }
        Ok(())
    };
    check("token_embd.weight", &[vocab, embd])?;
    check("output_norm.weight", &[embd])?;
    if let Some(o) = src("output.weight") {
        let _ = o;
        check("output.weight", &[vocab, embd])?;
    }
    let q_rows = params.head_count.checked_mul(hd)
        .ok_or("head_count*head_dim overflow")?;
    let kv_rows = params.head_count_kv.checked_mul(hd)
        .ok_or("head_count_kv*head_dim overflow")?;
    for i in 0..params.block_count {
        let p = format!("blk.{i}");
        check(&format!("{p}.attn_norm.weight"), &[embd])?;
        check(&format!("{p}.attn_q.weight"), &[q_rows, embd])?;
        check(&format!("{p}.attn_k.weight"), &[kv_rows, embd])?;
        check(&format!("{p}.attn_v.weight"), &[kv_rows, embd])?;
        // [embd, heads*hd]: == [embd, embd] except Gemma explicit head_dim.
        check(&format!("{p}.attn_output.weight"), &[embd, q_rows])?;
        check(&format!("{p}.ffn_norm.weight"), &[embd])?;
        if moe_arch && layer_is_moe[i as usize] {
            // Expert tensor shapes validated in the expert-plan pass.
            check(&format!("{p}.ffn_gate_inp.weight"), &[params.num_experts.unwrap(), embd])?;
        } else if moe_arch {
            // Dense layer in a MoE checkpoint: ff from its own tensors.
            let gs = src(&format!("{p}.ffn_gate.weight")).unwrap().entry.shape.clone();
            if gs.len() != 2 || gs[1] != embd {
                return Err(format!("{p}.ffn_gate.weight: expected [ff, embd={embd}], got {gs:?}"));
            }
            let ffi = gs[0];
            check(&format!("{p}.ffn_up.weight"), &[ffi, embd])?;
            check(&format!("{p}.ffn_down.weight"), &[embd, ffi])?;
        } else {
            check(&format!("{p}.ffn_gate.weight"), &[ff, embd])?;
            check(&format!("{p}.ffn_up.weight"), &[ff, embd])?;
            check(&format!("{p}.ffn_down.weight"), &[embd, ff])?;
        }
        if gemma {
            check(&format!("{p}.post_attention_norm.weight"), &[embd])?;
            check(&format!("{p}.post_ffw_norm.weight"), &[embd])?;
        }
        if src(&format!("{p}.attn_q.bias")).is_some() {
            check(&format!("{p}.attn_q.bias"), &[q_rows])?;
        }
        if src(&format!("{p}.attn_k.bias")).is_some() {
            check(&format!("{p}.attn_k.bias"), &[kv_rows])?;
        }
        if src(&format!("{p}.attn_v.bias")).is_some() {
            check(&format!("{p}.attn_v.bias"), &[kv_rows])?;
        }
        if src(&format!("{p}.attn_q_norm.weight")).is_some() {
            check(&format!("{p}.attn_q_norm.weight"), &[hd])?;
        }
        if src(&format!("{p}.attn_k_norm.weight")).is_some() {
            check(&format!("{p}.attn_k_norm.weight"), &[hd])?;
        }
    }

    // Tokenizer (loud failure — no fake tokenizer).
    let mut tok = load_tokenizer(hf_dir, &params.arch, &cfg, params.vocab_size)?;
    if gemma && tok.model_kind == "llama" {
        // llama.cpp Gemma/Gemma2/Gemma3 set_vocab: add_add_space_prefix(False).
        tok.add_space_prefix = Some(false);
    }

    // Embedding/reranker detection (loud on unsupported layouts).
    let pooling = detect_pooling(hf_dir, &cfg)?;

    // ---- metadata ----
    let arch = params.arch.clone();
    let get = |suffix: &str| format!("{arch}.{suffix}");
    let model_name: String = hf_dir.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .or_else(|| std::fs::canonicalize(hf_dir).ok()
            .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned())))
        .unwrap_or_else(|| "model".into());
    let mut meta: Vec<(String, Meta)> = vec![
        ("general.alignment".into(), Meta::U32(32)),
        ("general.architecture".into(), Meta::Str(arch.clone())),
        ("general.name".into(), Meta::Str(model_name)),
        (get("vocab_size"), Meta::U32(vocab as u32)),
        (get("context_length"), Meta::U32(params.context_length as u32)),
        (get("embedding_length"), Meta::U32(embd as u32)),
        (get("block_count"), Meta::U32(params.block_count as u32)),
        (get("feed_forward_length"), Meta::U32(ff as u32)),
        (get("attention.head_count"), Meta::U32(params.head_count as u32)),
        (get("attention.head_count_kv"), Meta::U32(params.head_count_kv as u32)),
        (get("attention.layer_norm_rms_epsilon"), Meta::F32(params.rms_eps as f32)),
        (get("rope.freq_base"), Meta::F32(params.rope_theta as f32)),
        // F2: preserve the true rotated width (HF partial_rotary_factor);
        // absent factor keeps the historical full-width write.
        (get("rope.dimension_count"), Meta::U32(params.rope_dim_count.unwrap_or(hd) as u32)),
    ];
    if let Some(w) = params.sliding_window {
        meta.push((get("attention.sliding_window"), Meta::U32(w as u32)));
        if let Some(pat) = &params.sliding_pattern {
            meta.push((get("attention.sliding_window_pattern"), Meta::I32Arr(pat.clone())));
        }
    }
    if let Some(t) = params.rope.swa_theta {
        meta.push((get("rope.freq_base_swa"), Meta::F32(t as f32)));
    }
    if gemma || (moe_arch && params.head_dim_explicit) {
        // llama.cpp writes explicit key/value lengths for the Gemma family;
        // the runtime's head_dim_override needs them when head_dim was
        // carried explicitly in config (e.g. Gemma 256 vs 288 derived,
        // Qwen3-MoE 128 vs 64 on the 30B-A3B checkpoint).
        meta.push((get("attention.key_length"), Meta::U32(hd as u32)));
        meta.push((get("attention.value_length"), Meta::U32(hd as u32)));
    }
    if moe_arch {
        meta.push((get("expert_count"), Meta::U32(params.num_experts.unwrap() as u32)));
        meta.push((get("expert_used_count"), Meta::U32(params.num_experts_per_tok.unwrap() as u32)));
        meta.push((get("expert_feed_forward_length"), Meta::U32(moe_ff_detected.unwrap_or(params.moe_intermediate_size.unwrap()) as u32)));
        if shared_ff_detected.is_some() {
            meta.push((get("expert_shared_count"), Meta::U32(1)));
            meta.push((get("expert_shared_feed_forward_length"), Meta::U32(shared_ff_detected.unwrap() as u32)));
        }
        if let Some(g) = params.expert_gating_func {
            meta.push((get("expert_gating_func"), Meta::U32(g)));
        }
    }
    if let Some(sc) = params.attn_logit_softcapping {
        meta.push((get("attn_logit_softcapping"), Meta::F32(sc as f32)));
    }
    if let Some(sc) = params.final_logit_softcapping {
        meta.push((get("final_logit_softcapping"), Meta::F32(sc as f32)));
    }
    if let Some(p) = &pooling {
        meta.push((get("pooling_type"), Meta::U32(p.pooling_type)));
        if p.rerank {
            meta.push((get("classifier.output_labels"),
                       Meta::StrArr(vec!["yes".into(), "no".into()])));
        }
    }
    // Rope scaling metadata mirrors llama.cpp base.py; the squeeze runtime
    // applies linear/yarn/llama3 scaling from these keys (config.rs
    // rope_freqs). Longrope is written but rejected at load (loud error).
    let rope_type_l = params.rope.rope_type.as_deref().unwrap_or("").to_ascii_lowercase();
    let gen_rope_freqs = params.arch == "llama" && rope_type_l == "llama3";
    match rope_type_l.as_str() {
        "linear" => {
            if let Some(f) = params.rope.factor {
                meta.push((get("rope.scaling.type"), Meta::Str("linear".into())));
                meta.push((get("rope.scaling.factor"), Meta::F32(f as f32)));
            }
        }
        "yarn" => {
            if let Some(f) = params.rope.factor {
                meta.push((get("rope.scaling.type"), Meta::Str("yarn".into())));
                meta.push((get("rope.scaling.factor"), Meta::F32(f as f32)));
                if let Some(o) = params.rope.orig_ctx {
                    meta.push((get("rope.scaling.original_context_length"), Meta::U32(o as u32)));
                }
                if let Some(b) = params.rope.truncate {
                    meta.push((get("rope.scaling.yarn_truncate"), Meta::Bool(b)));
                }
                if let Some(x) = params.rope.ext_factor {
                    meta.push((get("rope.scaling.yarn_ext_factor"), Meta::F32(x as f32)));
                }
                if let Some(x) = params.rope.attn_factor {
                    meta.push((get("rope.scaling.yarn_attn_factor"), Meta::F32(x as f32)));
                }
                if let Some(x) = params.rope.beta_fast {
                    meta.push((get("rope.scaling.yarn_beta_fast"), Meta::F32(x as f32)));
                }
                if let Some(x) = params.rope.beta_slow {
                    meta.push((get("rope.scaling.yarn_beta_slow"), Meta::F32(x as f32)));
                }
            }
        }
        "su" | "longrope" => {
            meta.push((get("rope.scaling.type"), Meta::Str("longrope".into())));
            eprintln!("warning: rope_type {rope_type_l}: written, but squeeze rejects longrope at load");
        }
        "llama3" => {
            // Keys for the squeeze runtime (config.rs parses type llama3);
            // the rope_freqs tensor below serves llama.cpp (its runtime
            // prefers the tensor when present). Same HF params both ways.
            meta.push((get("rope.scaling.type"), Meta::Str("llama3".into())));
            if let Some(f) = params.rope.factor {
                meta.push((get("rope.scaling.factor"), Meta::F32(f as f32)));
            }
            if let Some(x) = params.rope.low_freq_factor {
                meta.push((get("rope.scaling.low_freq_factor"), Meta::F32(x as f32)));
            }
            if let Some(x) = params.rope.high_freq_factor {
                meta.push((get("rope.scaling.high_freq_factor"), Meta::F32(x as f32)));
            }
            if let Some(o) = params.rope.orig_ctx {
                meta.push((get("rope.scaling.original_context_length"), Meta::U32(o as u32)));
            }
        }
        "" | "default" => {}
        other => eprintln!("warning: unknown rope_type {other:?}: no scaling metadata written"),
    }
    meta.push(("tokenizer.ggml.model".into(), Meta::Str(tok.model_kind.into())));
    if let Some(pre) = &tok.pre {
        meta.push(("tokenizer.ggml.pre".into(), Meta::Str(pre.clone())));
    }
    meta.push(("tokenizer.ggml.tokens".into(), Meta::StrArr(tok.tokens.clone())));
    if tok.model_kind == "gpt2" {
        meta.push(("tokenizer.ggml.merges".into(), Meta::StrArr(tok.merges.clone())));
    }
    if !tok.scores.is_empty() {
        meta.push(("tokenizer.ggml.scores".into(), Meta::F32Arr(tok.scores.clone())));
    }
    meta.push(("tokenizer.ggml.token_type".into(), Meta::I32Arr(tok.types.clone())));
    if let Some(b) = tok.add_space_prefix {
        meta.push(("tokenizer.ggml.add_space_prefix".into(), Meta::Bool(b)));
    }
    if let Some(b) = tok.bos { meta.push(("tokenizer.ggml.bos_token_id".into(), Meta::U32(b as u32))); }
    if let Some(e) = tok.eos { meta.push(("tokenizer.ggml.eos_token_id".into(), Meta::U32(e as u32))); }
    if let Some(u) = tok.unk { meta.push(("tokenizer.ggml.unknown_token_id".into(), Meta::U32(u as u32))); }
    if let Some(p) = tok.pad { meta.push(("tokenizer.ggml.padding_token_id".into(), Meta::U32(p as u32))); }
    if let Some(b) = tok.add_bos { meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(b))); }
    if let Some(ct) = &tok.chat_template {
        meta.push(("tokenizer.chat_template".into(), Meta::Str(ct.clone())));
    }

    // ---- output tensor list (deterministic order) ----
    let mut order: Vec<String> = vec![
        "token_embd.weight".into(), "output_norm.weight".into(),
        "output.weight".into(), "output.bias".into(),
    ];
    for i in 0..params.block_count {
        let p = format!("blk.{i}");
        for k in ["attn_norm.weight", "attn_q.weight", "attn_q.bias", "attn_q_norm.weight",
                  "attn_k.weight", "attn_k.bias", "attn_k_norm.weight",
                  "attn_v.weight", "attn_v.bias", "attn_output.weight",
                  "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
            order.push(format!("{p}.{k}"));
        }
        if gemma {
            order.push(format!("{p}.post_attention_norm.weight"));
            order.push(format!("{p}.post_ffw_norm.weight"));
        }
        if moe_arch {
            for k in ["ffn_gate_inp.weight", "ffn_gate_inp.bias", "ffn_gate_shexp.weight",
                      "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"] {
                order.push(format!("{p}.{k}"));
            }
        }
    }
    let is_llama = params.arch == "llama";
    let mut out_tensors: Vec<OutTensor> = Vec::new();
    for gname in &order {
        let Some(s) = src(gname) else { continue };
        let ty = out_type(&s.entry.dtype, s.entry.shape.len(), gname)?;
        // ggml dims = reversed HF shape; bytes copied as-is (except 1-D upcast).
        let mut dims: Vec<u64> = s.entry.shape.clone();
        dims.reverse();
        let permute_heads = if is_llama
            && (gname.ends_with(".attn_q.weight") || gname.ends_with(".attn_q.bias")) {
            Some(params.head_count)
        } else if is_llama
            && (gname.ends_with(".attn_k.weight") || gname.ends_with(".attn_k.bias")) {
            Some(params.head_count_kv)
        } else { None };
        let upcast_f32 = s.entry.shape.len() <= 1 && s.entry.dtype != "F32";
        // Gemma RMSNorm fold (+1) applies to every *_norm.weight tensor
        // (attn/q/k norms, ffn_norm, post norms, output_norm) — all 1-D.
        let norm_shift = params.norm_shift && gname.ends_with("_norm.weight");
        debug_assert!(!norm_shift || permute_heads.is_none(),
                      "norm-shift and Q/K permute must not coincide ({gname})");
        let size_bytes = if upcast_f32 || norm_shift {
            s.entry.shape.iter().product::<u64>() * 4
        } else {
            s.entry.end - s.entry.start
        };
        out_tensors.push(OutTensor {
            name: gname.clone(),
            dims_ggml: dims,
            ty,
            data: TensorData::Shard {
                shard: s.shard, start: s.entry.start, end: s.entry.end, permute_heads,
                upcast_f32, dtype: s.entry.dtype.clone(), norm_shift,
            },
            size_bytes,
        });
    }
    // Stacked expert tensors (built by the expert-plan pass).
    out_tensors.extend(expert_tensors);
    if gen_rope_freqs {
        let bytes = llama3_rope_freqs(&params.rope, params.rope_theta, hd)?;
        out_tensors.push(OutTensor {
            name: "rope_freqs.weight".into(),
            dims_ggml: vec![hd / 2],
            ty: 0,
            data: TensorData::Generated(bytes.clone()),
            size_bytes: bytes.len() as u64,
        });
    }

    // Reranker cls head: "cls.output.weight" = [yes_row; no_row] stacked
    // from lm_head (untied) or embed_tokens (tied), mirroring vendored
    // qwen.py _get_cls_out_tensor. Runtime (embed.rs) reads rows as
    // [yes, no] matching classifier.output_labels.
    if pooling.as_ref().map_or(false, |p| p.rerank) {
        let find_tok = |t: &str| tok.tokens.iter().position(|x| x == t)
            .ok_or_else(|| format!("reranker conversion: {t:?} token not in vocab"));
        let (yes_id, no_id) = (find_tok("yes")?, find_tok("no")?);
        let src_name = if by_hf.contains_key("lm_head.weight") {
            "lm_head.weight"
        } else {
            "model.embed_tokens.weight"
        };
        let s = by_hf.get(src_name)
            .ok_or_else(|| format!("reranker conversion: missing {src_name}"))?;
        if s.entry.shape.len() != 2 {
            return Err(format!("reranker conversion: {src_name} expected 2-D [vocab, hidden], got {:?}", s.entry.shape));
        }
        let (rows, cols) = (s.entry.shape[0] as usize, s.entry.shape[1] as usize);
        let total = (s.entry.end - s.entry.start) as usize;
        if rows == 0 || total % rows != 0 {
            return Err(format!("reranker conversion: {src_name} byte size {total} not divisible by rows {rows}"));
        }
        let row_bytes = total / rows;
        let shard_ref = &shards[s.shard];
        let a = shard_ref.data_start + s.entry.start as usize;
        let slice = &shard_ref.map[a..a + total];
        let mut bytes = Vec::with_capacity(2 * row_bytes);
        for r in [yes_id, no_id] {
            bytes.extend_from_slice(&slice[r * row_bytes..(r + 1) * row_bytes]);
        }
        let ty = out_type(&s.entry.dtype, 2, "cls.output.weight")?;
        out_tensors.push(OutTensor {
            name: "cls.output.weight".into(),
            dims_ggml: vec![cols as u64, 2],
            ty,
            data: TensorData::Generated(bytes.clone()),
            size_bytes: bytes.len() as u64,
        });
    }

    // ---- write GGUF v3 ----
    let align: u64 = 32;
    let file = std::fs::File::create(out_path)
        .map_err(|e| format!("cannot create {}: {e}", out_path.display()))?;
    let mut w = CountingWriter {
        w: std::io::BufWriter::with_capacity(1 << 20, file), n: 0,
    };
    put(&mut w, b"GGUF")?;
    put(&mut w, &3u32.to_le_bytes())?;
    put(&mut w, &(out_tensors.len() as u64).to_le_bytes())?;
    put(&mut w, &(meta.len() as u64).to_le_bytes())?;
    for (k, v) in &meta {
        w_str(&mut w, k)?;
        match v {
            Meta::U32(x) => { put(&mut w, &4u32.to_le_bytes())?; put(&mut w, &x.to_le_bytes())?; }
            Meta::F32(x) => { put(&mut w, &6u32.to_le_bytes())?; put(&mut w, &x.to_le_bytes())?; }
            Meta::Bool(x) => { put(&mut w, &7u32.to_le_bytes())?; put(&mut w, &(*x as u8).to_le_bytes())?; }
            Meta::Str(s) => { put(&mut w, &8u32.to_le_bytes())?; w_str(&mut w, s)?; }
            Meta::StrArr(a) => {
                put(&mut w, &9u32.to_le_bytes())?;
                put(&mut w, &8u32.to_le_bytes())?;
                put(&mut w, &(a.len() as u64).to_le_bytes())?;
                for s in a { w_str(&mut w, s)?; }
            }
            Meta::I32Arr(a) => {
                put(&mut w, &9u32.to_le_bytes())?;
                put(&mut w, &5u32.to_le_bytes())?;
                put(&mut w, &(a.len() as u64).to_le_bytes())?;
                for x in a { put(&mut w, &x.to_le_bytes())?; }
            }
            Meta::F32Arr(a) => {
                put(&mut w, &9u32.to_le_bytes())?;
                put(&mut w, &6u32.to_le_bytes())?;
                put(&mut w, &(a.len() as u64).to_le_bytes())?;
                for x in a { put(&mut w, &x.to_le_bytes())?; }
            }
        }
    }
    // Tensor directory with aligned relative offsets.
    let mut offsets: Vec<u64> = Vec::with_capacity(out_tensors.len());
    let mut rel: u64 = 0;
    for t in &out_tensors {
        offsets.push(rel);
        rel = align_up(rel + t.size_bytes, align);
    }
    for (t, off) in out_tensors.iter().zip(&offsets) {
        w_str(&mut w, &t.name)?;
        put(&mut w, &(t.dims_ggml.len() as u32).to_le_bytes())?;
        for d in &t.dims_ggml { put(&mut w, &d.to_le_bytes())?; }
        put(&mut w, &t.ty.to_le_bytes())?;
        put(&mut w, &off.to_le_bytes())?;
    }
    // Pad to alignment = data section start, then payloads at aligned
    // offsets (CountingWriter.n tracks the exact file position).
    let data_start = align_up(w.n, align);
    if data_start > w.n {
        let padn = (data_start - w.n) as usize;
        put(&mut w, &vec![0u8; padn])?;
    }
    for (t, off) in out_tensors.iter().zip(&offsets) {
        let want = data_start + off;
        if want > w.n {
            let padn = (want - w.n) as usize;
            put(&mut w, &vec![0u8; padn])?;
        }
        debug_assert_eq!(w.n, want);
        match &t.data {
            TensorData::Shard { shard, start, end, permute_heads, upcast_f32, dtype, norm_shift } => {
                let shard_ref = &shards[*shard];
                let a = shard_ref.data_start + *start as usize;
                let b = shard_ref.data_start + *end as usize;
                let slice = &shard_ref.map[a..b];
                match *permute_heads {
                    None if *norm_shift => write_upcast_shifted(&mut w, slice, dtype)?,
                    None if *upcast_f32 => write_upcast(&mut w, slice, dtype)?,
                    None => put(&mut w, slice)?,
                    Some(heads) => {
                        let hf_name = &gguf_of[&t.name];
                        let shape = &by_hf[hf_name].entry.shape;
                        write_permuted(&mut w, slice, shape, heads, dtype, *upcast_f32)?;
                    }
                }
            }
            TensorData::Gathered(segs) => {
                for (shard_i, start, end) in segs {
                    let shard_ref = &shards[*shard_i];
                    let a = shard_ref.data_start + *start as usize;
                    let b = shard_ref.data_start + *end as usize;
                    put(&mut w, &shard_ref.map[a..b])?;
                }
            }
            TensorData::Generated(bytes) => put(&mut w, bytes)?,
        }
    }
    let end_pos = align_up(w.n, align);
    if end_pos > w.n {
        let padn = (end_pos - w.n) as usize;
        put(&mut w, &vec![0u8; padn])?;
    }
    w.flush().map_err(|e| e.to_string())?;

    let total: u64 = out_tensors.iter().map(|t| t.size_bytes).sum();
    Ok(Report {
        arch: params.arch.clone(),
        tensors: out_tensors.len(),
        bytes: total,
        tokenizer_tokens: tok.tokens.len(),
    })
}

fn write_upcast(w: &mut impl Write, src: &[u8], dtype: &str) -> Result<()> {
    let eb = dtype_size(dtype).ok_or_else(|| format!("upcast: unknown dtype {dtype}"))? as usize;
    let mut buf = [0u8; 4 * 1024];
    let mut n = 0usize;
    for chunk in src.chunks_exact(eb) {
        if n + 4 > buf.len() {
            w.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            n = 0;
        }
        buf[n..n + 4].copy_from_slice(&elem_to_f32(chunk, dtype).to_le_bytes());
        n += 4;
    }
    if n > 0 { w.write_all(&buf[..n]).map_err(|e| e.to_string())?; }
    Ok(())
}

/// Gemma norm fold: elementwise (x + 1) written as f32 (1-D tensors are
/// always f32 in GGUF, so this also covers the F16/BF16 upcast).
fn write_upcast_shifted(w: &mut impl Write, src: &[u8], dtype: &str) -> Result<()> {
    let eb = dtype_size(dtype).ok_or_else(|| format!("norm-shift: unknown dtype {dtype}"))? as usize;
    let mut buf = [0u8; 4 * 1024];
    let mut n = 0usize;
    for chunk in src.chunks_exact(eb) {
        if n + 4 > buf.len() {
            w.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            n = 0;
        }
        buf[n..n + 4].copy_from_slice(&(elem_to_f32(chunk, dtype) + 1.0).to_le_bytes());
        n += 4;
    }
    if n > 0 { w.write_all(&buf[..n]).map_err(|e| e.to_string())?; }
    Ok(())
}

fn write_permuted(w: &mut impl Write, src: &[u8], shape: &[u64], heads: u64,
                  dtype: &str, upcast_f32: bool) -> Result<()> {
    let elem_bytes = dtype_size(dtype).ok_or_else(|| format!("permute: unknown dtype {dtype}"))? as usize;
    match shape.len() {
        2 => {
            let (rows, cols) = (shape[0], shape[1]);
            let order = permuted_row_order(rows, heads)?;
            let row_bytes = (cols as usize) * elem_bytes;
            for r in order {
                let a = r as usize * row_bytes;
                let row = &src[a..a + row_bytes];
                if upcast_f32 {
                    write_upcast(w, row, dtype)?;
                } else {
                    w.write_all(row).map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        }
        1 => {
            let order = permuted_row_order(shape[0], heads)?;
            for r in order {
                let a = r as usize * elem_bytes;
                let el = &src[a..a + elem_bytes];
                if upcast_f32 {
                    w.write_all(&elem_to_f32(el, dtype).to_le_bytes()).map_err(|e| e.to_string())?;
                } else {
                    w.write_all(el).map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        }
        _ => Err(format!("Q/K permute: unsupported shape {shape:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file_with_header(header: &str, data_len: usize) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.resize(v.len() + data_len, 0);
        v
    }

    #[test]
    fn header_parses_tensor() {
        let h = r#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"__metadata__":{"format":"pt"}}"#;
        let bytes = file_with_header(h, 24);
        let (ts, ds) = parse_header(&bytes).unwrap();
        assert_eq!(ts.len(), 1);
        assert_eq!(ts[0].name, "w");
        assert_eq!(ts[0].shape, vec![2, 3]);
        assert_eq!(ds, 8 + h.len());
    }

    #[test]
    fn header_truncated_data_is_error() {
        let h = r#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let bytes = file_with_header(h, 10); // only 10 of 24 data bytes
        let e = parse_header(&bytes).unwrap_err();
        assert!(e.contains("truncated"), "{e}");
        // Header itself truncated.
        let short = vec![0u8; 100];
        let mut bad = (1000u64).to_le_bytes().to_vec();
        bad.extend_from_slice(&short);
        assert!(parse_header(&bad).unwrap_err().contains("truncated"));
        assert!(parse_header(&[0u8; 4]).unwrap_err().contains("truncated"));
    }

    #[test]
    fn header_duplicate_keys_is_error() {
        let h = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let bytes = file_with_header(h, 4);
        let e = parse_header(&bytes).unwrap_err();
        assert!(e.contains("duplicate"), "{e}");
    }

    #[test]
    fn header_size_mismatch_is_error() {
        let h = r#"{"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,20]}}"#;
        let bytes = file_with_header(h, 20);
        let e = parse_header(&bytes).unwrap_err();
        assert!(e.contains("shape×dtype") || e.contains("span"), "{e}");
    }

    #[test]
    fn header_bad_json_is_error() {
        let bytes = file_with_header("{not json", 0);
        assert!(parse_header(&bytes).is_err());
    }

    #[test]
    fn detect_pooling_fixtures() {
        // Fixture dirs under ../test-fixtures/finalready/pooling-* (metadata only).
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../test-fixtures/finalready");
        let det = |name: &str| -> Result<Option<(u32, bool)>> {
            let dir = base.join(name);
            let cfg = json_file(&dir.join("config.json"))?;
            Ok(detect_pooling(&dir, &cfg)?.map(|p| (p.pooling_type, p.rerank)))
        };
        assert_eq!(det("pooling-lasttoken").unwrap(), Some((3, false)));
        assert_eq!(det("pooling-mean").unwrap(), Some((1, false)));
        assert_eq!(det("pooling-embcfg").unwrap(), Some((3, false)));
        assert_eq!(det("pooling-rerank").unwrap(), Some((4, true)));
        assert_eq!(det("pooling-seqcls").unwrap(), Some((4, true)));
        assert_eq!(det("pooling-none").unwrap(), None);
        let e = det("pooling-badmode").unwrap_err();
        assert!(e.contains("unsupported pooling"), "badmode must fail loudly: {e}");
    }

    #[test]
    fn tensor_name_mapping() {
        assert_eq!(map_tensor_name("model.embed_tokens.weight", 2, false).unwrap().as_deref(),
                   Some("token_embd.weight"));
        assert_eq!(map_tensor_name("model.layers.1.self_attn.q_proj.bias", 2, false).unwrap().as_deref(),
                   Some("blk.1.attn_q.bias"));
        assert_eq!(map_tensor_name("model.layers.0.self_attn.k_norm.weight", 2, false).unwrap().as_deref(),
                   Some("blk.0.attn_k_norm.weight"));
        assert_eq!(map_tensor_name("model.layers.0.mlp.down_proj.weight", 2, false).unwrap().as_deref(),
                   Some("blk.0.ffn_down.weight"));
        assert_eq!(map_tensor_name("layers.0.mlp.gate_proj.weight", 2, false).unwrap().as_deref(),
                   Some("blk.0.ffn_gate.weight"));
        assert_eq!(map_tensor_name("model.norm.weight", 2, false).unwrap().as_deref(),
                   Some("output_norm.weight"));
        assert_eq!(map_tensor_name("lm_head.weight", 2, false).unwrap().as_deref(),
                   Some("output.weight"));
        assert_eq!(map_tensor_name("model.rotary_emb.inv_freq", 2, false).unwrap(), None);
        assert!(map_tensor_name("model.layers.5.attn_norm.weight", 2, false).is_err());
        assert!(map_tensor_name("model.layers.x.self_attn.q_proj.weight", 2, false).is_err());
        // Dense archs: post_attention_layernorm IS the pre-FFN norm.
        assert_eq!(map_tensor_name("model.layers.0.post_attention_layernorm.weight", 2, false).unwrap().as_deref(),
                   Some("blk.0.ffn_norm.weight"));
        assert_eq!(map_tensor_name("model.layers.0.pre_feedforward_layernorm.weight", 2, false).unwrap(), None);
    }

    #[test]
    fn tensor_name_mapping_gemma() {
        // Gemma sandwich norms map to the ggml-org GGUF names.
        assert_eq!(map_tensor_name("model.layers.1.post_attention_layernorm.weight", 2, true).unwrap().as_deref(),
                   Some("blk.1.post_attention_norm.weight"));
        assert_eq!(map_tensor_name("model.layers.1.pre_feedforward_layernorm.weight", 2, true).unwrap().as_deref(),
                   Some("blk.1.ffn_norm.weight"));
        assert_eq!(map_tensor_name("model.layers.1.post_feedforward_layernorm.weight", 2, true).unwrap().as_deref(),
                   Some("blk.1.post_ffw_norm.weight"));
        assert_eq!(map_tensor_name("model.layers.0.self_attn.q_norm.weight", 2, true).unwrap().as_deref(),
                   Some("blk.0.attn_q_norm.weight"));
        // Gemma3 multimodal nesting: language_model. stripped anywhere.
        assert_eq!(map_tensor_name("model.language_model.embed_tokens.weight", 2, true).unwrap().as_deref(),
                   Some("token_embd.weight"));
        assert_eq!(map_tensor_name("model.language_model.layers.0.mlp.up_proj.weight", 2, true).unwrap().as_deref(),
                   Some("blk.0.ffn_up.weight"));
        assert_eq!(map_tensor_name("model.language_model.norm.weight", 2, true).unwrap().as_deref(),
                   Some("output_norm.weight"));
        // Vision tensors stay unmapped (skipped by the caller).
        assert_eq!(map_tensor_name("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight", 2, true).unwrap(), None);
        assert_eq!(map_tensor_name("model.multi_modal_projector.mm_input_projection_weight", 2, true).unwrap(), None);
    }

    #[test]
    fn gemma_config_parsing() {
        // Gemma3 multimodal: text_config wins; explicit head_dim differs
        // from hidden/heads (1152/4=288 vs 256) and must be honoured.
        let v: Json = crate::json::parse(r#"{
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "text_config": {
                "hidden_size": 1152, "intermediate_size": 4304,
                "num_hidden_layers": 26, "num_attention_heads": 4,
                "num_key_value_heads": 1, "head_dim": 256,
                "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
                "sliding_window": 512, "sliding_window_pattern": 6,
                "vocab_size": 262208,
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
                }
            }
        }"#).unwrap();
        let p = parse_config(&v).unwrap();
        assert_eq!(p.arch, "gemma3");
        assert_eq!(p.head_dim, 256);
        assert_eq!(p.head_count_kv, 1);
        assert_eq!(p.rope_theta, 1_000_000.0);
        assert_eq!(p.rope.swa_theta, Some(10_000.0));
        assert_eq!(p.sliding_window, Some(512));
        let pat = p.sliding_pattern.unwrap();
        assert_eq!(pat.len(), 26);
        assert_eq!(pat[..5], [1, 1, 1, 1, 1]);
        assert_eq!(pat[5], 0); // every 6th layer is full attention
        assert!(p.norm_shift);
        assert_eq!(p.final_logit_softcapping, None);

        // Gemma2 flat config: softcap HF defaults, alternating pattern,
        // explicit head_dim (2304/8=288 vs 256) honoured.
        let v: Json = crate::json::parse(r#"{
            "model_type": "gemma2", "hidden_size": 2304, "intermediate_size": 9216,
            "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4,
            "head_dim": 256, "max_position_embeddings": 8192, "rms_norm_eps": 1e-6,
            "sliding_window": 4096, "vocab_size": 256000, "rope_theta": 10000.0
        }"#).unwrap();
        let p = parse_config(&v).unwrap();
        assert_eq!(p.head_dim, 256);
        assert_eq!(p.attn_logit_softcapping, Some(50.0));
        assert_eq!(p.final_logit_softcapping, Some(30.0));
        assert_eq!(p.sliding_pattern.as_deref(), Some([1, 0, 1, 0].as_slice()));
        assert!(p.norm_shift);

        // Non-gemma explicit head_dim mismatch still rejected.
        let v: Json = crate::json::parse(r#"{
            "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 1024,
            "num_hidden_layers": 2, "num_attention_heads": 4, "head_dim": 32,
            "max_position_embeddings": 4096
        }"#).unwrap();
        assert!(parse_config(&v).is_err());
    }

    #[test]
    fn gemma3_text_model_type_alias() {
        // Standalone Gemma3 text checkpoints: model_type "gemma3_text" must
        // normalize to GGUF arch "gemma3" (hf-tiny-v2 tiny-random fixture).
        let v: Json = crate::json::parse(r#"{
            "model_type": "gemma3_text", "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 16, "max_position_embeddings": 512, "vocab_size": 100,
            "layer_types": ["full_attention", "sliding_attention"],
            "rope_parameters": {"full_attention": {"rope_theta": 1000000.0},
                                "sliding_attention": {"rope_theta": 10000.0}}
        }"#).unwrap();
        let p = parse_config(&v).unwrap();
        assert_eq!(p.arch, "gemma3");
        assert_eq!(p.sliding_pattern.as_deref(), Some([0, 1].as_slice()));
        assert!(p.norm_shift);
    }

    #[test]
    fn post_processor_add_bos_detection() {
        let v: Json = crate::json::parse(r#"{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<bos>"}},{"Sequence":{"id":"A"}}]}"#).unwrap();
        let mut a = None;
        post_processor_add_bos(&v, &mut a);
        assert_eq!(a, Some(true));
        let v: Json = crate::json::parse(r#"{"type":"ByteLevel"}"#).unwrap();
        let mut a = None;
        post_processor_add_bos(&v, &mut a);
        assert_eq!(a, Some(false));
    }

    #[test]
    fn norm_shift_writer_adds_one() {
        // F32 input [0.5, -1.0, 2.0] -> [1.5, 0.0, 3.0]; BF16 0.5 -> 1.5.
        let src_f32: Vec<u8> = [0.5f32, -1.0, 2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut out: Vec<u8> = Vec::new();
        write_upcast_shifted(&mut out, &src_f32, "F32").unwrap();
        let got: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![1.5, 0.0, 3.0]);
        let src_bf16: Vec<u8> = 0x3f00u16.to_le_bytes().to_vec(); // bf16 0.5
        let mut out: Vec<u8> = Vec::new();
        write_upcast_shifted(&mut out, &src_bf16, "BF16").unwrap();
        assert_eq!(f32::from_le_bytes(out[..4].try_into().unwrap()), 1.5);
    }

    #[test]
    fn permute_row_order_llama_style() {
        // 2 heads x hd=4: halves interleaved (llama.cpp LlamaModel.permute).
        assert_eq!(permuted_row_order(8, 2).unwrap(), vec![0, 2, 1, 3, 4, 6, 5, 7]);
        assert!(permuted_row_order(7, 2).is_err());
        assert!(permuted_row_order(6, 2).is_err()); // hd=3 odd
    }

    #[test]
    fn ggml_type_passthrough() {
        assert_eq!(ggml_type("F32", "t").unwrap(), 0);
        assert_eq!(ggml_type("F16", "t").unwrap(), 1);
        assert_eq!(ggml_type("BF16", "t").unwrap(), 30);
        assert!(ggml_type("I64", "t").unwrap_err().contains("unsupported dtype"));
        // llama.cpp prepare_tensors: 1-D/norm tensors are always F32.
        assert_eq!(out_type("BF16", 1, "t").unwrap(), 0);
        assert_eq!(out_type("F16", 1, "t").unwrap(), 0);
        assert_eq!(out_type("BF16", 2, "t").unwrap(), 30);
        assert!(out_type("I64", 1, "t").is_err());
    }

    #[test]
    fn pre_detection_patterns() {
        // JSON text double-escapes backslashes (\\r in the file), so the
        // parsed pattern contains \r-style two-char sequences like real
        // tokenizer.json files.
        let qwen = r#"{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}]}}"#;
        let v: Json = crate::json::parse(qwen).unwrap();
        assert_eq!(detect_pre(&v, "qwen3").unwrap(), "qwen2");
        let llama = r#"{"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}]}}"#;
        let v: Json = crate::json::parse(llama).unwrap();
        assert_eq!(detect_pre(&v, "llama").unwrap(), "llama-bpe");
    }

    // ---- sentencepiece proto helpers (test-side encoders) ----
    fn enc_varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 { out.push(byte); break; }
            out.push(byte | 0x80);
        }
        out
    }
    fn fld_bytes(field: u64, data: &[u8]) -> Vec<u8> {
        let mut o = enc_varint((field << 3) | 2);
        o.extend(enc_varint(data.len() as u64));
        o.extend_from_slice(data);
        o
    }
    fn fld_varint(field: u64, v: u64) -> Vec<u8> {
        let mut o = enc_varint(field << 3);
        o.extend(enc_varint(v));
        o
    }
    fn fld_f32(field: u64, x: f32) -> Vec<u8> {
        let mut o = enc_varint((field << 3) | 5);
        o.extend(x.to_le_bytes());
        o
    }
    fn piece_msg(piece: &str, score: f32, ty: u64) -> Vec<u8> {
        let mut m = fld_bytes(1, piece.as_bytes());
        m.extend(fld_f32(2, score));
        m.extend(fld_varint(3, ty));
        m
    }

    #[test]
    fn spm_proto_parses_pieces_and_specs() {
        let mut model = Vec::new();
        model.extend(fld_bytes(1, &piece_msg("<unk>", 0.0, 2)));
        model.extend(fld_bytes(1, &piece_msg("<s>", 0.0, 3)));
        model.extend(fld_bytes(1, &piece_msg("\u{2581}hello", -2.5, 1)));
        model.extend(fld_bytes(1, &piece_msg("<0x41>", 0.0, 6)));
        model.extend(fld_bytes(1, &piece_msg("<mask>", -1.0, 4)));
        let mut ts = fld_varint(41, 1); // bos_id
        ts.extend(fld_varint(43, u64::MAX)); // pad_id = -1 (10-byte varint)
        model.extend(fld_bytes(2, &ts));
        model.extend(fld_bytes(3, &fld_varint(3, 0))); // add_dummy_prefix=false
        let p = parse_sentencepiece(&model).unwrap();
        assert_eq!(p.pieces.len(), 5);
        assert_eq!(p.pieces[0], ("<unk>".into(), 0.0, 2));
        assert_eq!(p.pieces[2].0, "\u{2581}hello");
        assert_eq!(p.pieces[2].1, -2.5);
        assert_eq!(p.pieces[2].2, TOKEN_NORMAL);
        assert_eq!(p.pieces[3].2, 6); // BYTE identity
        assert_eq!(p.pieces[4].2, TOKEN_USER); // USER_DEFINED preserved
        assert_eq!(p.bos_id, Some(1));
        assert_eq!(p.pad_id, Some(-1));
        assert_eq!(p.eos_id, None); // absent -> pb2 default applies downstream
        assert_eq!(p.add_dummy_prefix, Some(false));
        assert!(!p.has_charsmap);
    }

    #[test]
    fn spm_proto_rejects_malformed() {
        // Truncated piece submessage.
        let mut model = fld_bytes(1, &piece_msg("abc", 0.0, 1));
        model.truncate(model.len() - 2);
        assert!(parse_sentencepiece(&model).is_err());
        // Unknown piece type.
        let bad = fld_bytes(1, &piece_msg("x", 0.0, 9));
        assert!(parse_sentencepiece(&bad).unwrap_err().contains("unknown piece type"));
        // Unknown wire type (6).
        let bad_wire = enc_varint((9 << 3) | 6);
        assert!(parse_sentencepiece(&bad_wire).unwrap_err().contains("wire type"));
        // No pieces.
        assert!(parse_sentencepiece(&fld_varint(9, 1)).is_err());
        // Missing piece string.
        let no_piece = fld_bytes(1, &fld_f32(2, 1.0));
        assert!(parse_sentencepiece(&no_piece).is_err());
        // Invalid UTF-8 piece.
        let mut m = fld_bytes(1, &[0xff, 0xfe]);
        m.extend(fld_varint(3, 1));
        assert!(parse_sentencepiece(&fld_bytes(1, &m)).is_err());
    }

    #[test]
    fn qwen3moe_config_parsing() {
        // Released Qwen3-30B-A3B shape: model_type qwen3_moe, explicit
        // head_dim 128 != hidden/heads (64), norm_topk_prob true.
        let v: Json = crate::json::parse(r#"{
            "model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 2, "num_attention_heads": 32, "num_key_value_heads": 4,
            "head_dim": 128, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "vocab_size": 151936,
            "num_experts": 128, "num_experts_per_tok": 8,
            "moe_intermediate_size": 768, "norm_topk_prob": true
        }"#).unwrap();
        let p = parse_config(&v).unwrap();
        assert_eq!(p.arch, "qwen3moe");
        assert_eq!(p.head_dim, 128);
        assert!(p.head_dim_explicit);
        assert_eq!(p.num_experts, Some(128));
        assert_eq!(p.num_experts_per_tok, Some(8));
        assert_eq!(p.moe_intermediate_size, Some(768));
        assert_eq!(p.rope_theta, 1_000_000.0);
        // norm_topk_prob=false cannot be represented (runtime always renorms).
        let v2: Json = crate::json::parse(r#"{
            "model_type": "qwen3_moe", "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 4096,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "norm_topk_prob": false
        }"#).unwrap();
        assert!(parse_config(&v2).err().unwrap().contains("norm_topk_prob"));
        // Unknown scorer rejected loudly.
        let v3: Json = crate::json::parse(r#"{
            "model_type": "qwen3_moe", "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 4096,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "norm_topk_prob": true, "scorer": "topk_softmax"
        }"#).unwrap();
        assert!(parse_config(&v3).is_err());
    }

    #[test]
    fn moe_tensor_name_mapping() {
        assert_eq!(map_moe_tensor_name("model.layers.1.mlp.gate.weight", 2).unwrap().as_deref(),
                   Some("blk.1.ffn_gate_inp.weight"));
        assert_eq!(map_moe_tensor_name("model.layers.0.mlp.shared_expert_gate.weight", 2).unwrap().as_deref(),
                   Some("blk.0.ffn_gate_inp_shexp.weight"));
        assert_eq!(map_moe_tensor_name("model.layers.0.mlp.shared_expert.down_proj.weight", 2).unwrap().as_deref(),
                   Some("blk.0.ffn_down_shexp.weight"));
        assert_eq!(map_moe_tensor_name("model.layers.0.mlp.experts.gate_up_proj.weight", 2).unwrap(), None);
        assert!(map_moe_tensor_name("model.layers.5.mlp.gate.weight", 2).is_err());
    }

    #[test]
    fn stacked_expert_segments_slicing() {
        // gate_up [E=3, 2*ff=4, embd=2] F32: per-expert block = 4 elems*4B = 16B;
        // gate segs at e*32, up at e*32+16.
        let shape = [3u64, 4, 2];
        let (g, ff) = stacked_expert_segments(&shape, "F32", 0, 3).unwrap();
        assert_eq!(ff, 2);
        assert_eq!(g, vec![(0, 16), (32, 48), (64, 80)]);
        let (u, _) = stacked_expert_segments(&shape, "F32", 1, 3).unwrap();
        assert_eq!(u, vec![(16, 32), (48, 64), (80, 96)]);
        // down [E=3, embd=2, ff=2]: block 16B sequential.
        let (d, ff2) = stacked_expert_segments(&[3, 2, 2], "F32", 2, 3).unwrap();
        assert_eq!(ff2, 2);
        assert_eq!(d, vec![(0, 16), (16, 32), (32, 48)]);
        // BF16 elem size halves byte offsets.
        let (g16, _) = stacked_expert_segments(&shape, "BF16", 0, 3).unwrap();
        assert_eq!(g16, vec![(0, 8), (16, 24), (32, 40)]);
        assert!(stacked_expert_segments(&[3, 3, 2], "F32", 0, 3).is_err()); // odd 2*ff
        assert!(stacked_expert_segments(&[2, 4, 2], "F32", 0, 3).is_err()); // E mismatch
    }

    #[test]
    fn spm_effective_id_pb2_defaults() {
        // Absent -> pb2 defaults (unk0 bos1 eos2 pad-1).
        assert_eq!(spm_effective_id(None, 0, 5, None), Some(0));
        assert_eq!(spm_effective_id(None, 1, 5, None), Some(1));
        assert_eq!(spm_effective_id(None, -1, 5, None), None);
        // Explicit -1 -> none, no fallback.
        assert_eq!(spm_effective_id(Some(-1), 1, 5, Some(9)), None);
        // Explicit valid wins; out-of-range falls back.
        assert_eq!(spm_effective_id(Some(3), 1, 5, None), Some(3));
        assert_eq!(spm_effective_id(Some(99), 1, 5, Some(2)), Some(2));
        // Default out of range (tiny vocab) -> fallback/None.
        assert_eq!(spm_effective_id(None, 2, 2, Some(1)), Some(1));
        assert_eq!(spm_effective_id(None, 2, 2, None), None);
    }
}
