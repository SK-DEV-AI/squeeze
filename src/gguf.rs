//! GGUF v2/v3 reader over an mmap. Zero-copy: strings/tensor bytes are slices
//! (or ranges) into the mapping; the only allocations are the metadata key
//! set and tensor directory parsed once at startup.
//! Spec: ggml-org/ggml docs/gguf.md (v3), ggml_type table from ggml.h/ggml-common.h.

use memmap2::Mmap;
use std::fmt;
use std::ops::Range;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    BadMagic,
    UnsupportedVersion(u32),
    Truncated(&'static str),
    BadValueType(u32),
    BadTensorType(u32),
    Misaligned,
    Overflow(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::BadMagic => write!(f, "bad magic (not GGUF)"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Error::Truncated(what) => write!(f, "truncated while reading {what}"),
            Error::BadValueType(t) => write!(f, "unknown metadata value type {t}"),
            Error::BadTensorType(t) => write!(f, "unknown tensor type {t}"),
            Error::Misaligned => write!(f, "tensor offset not alignment-multiple"),
            Error::Overflow(what) => write!(f, "overflow computing {what}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self { Error::Io(e) }
}

// Metadata value type codes (gguf_metadata_value_type).
pub const MT_U8: u32 = 0;
pub const MT_I8: u32 = 1;
pub const MT_U16: u32 = 2;
pub const MT_I16: u32 = 3;
pub const MT_U32: u32 = 4;
pub const MT_I32: u32 = 5;
pub const MT_F32: u32 = 6;
pub const MT_BOOL: u32 = 7;
pub const MT_STR: u32 = 8;
pub const MT_ARRAY: u32 = 9;
pub const MT_U64: u32 = 10;
pub const MT_I64: u32 = 11;
pub const MT_F64: u32 = 12;

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32),
    F32(f32), Bool(bool), U64(u64), I64(i64), F64(f64),
    /// Byte range of the string payload in the mmap (no copy).
    Str(Range<usize>),
    /// elem_type + element count + byte range of the elements payload.
    /// Elements are decoded on demand (see Model::string_array).
    Array { elem_type: u32, len: u64, range: Range<usize> },
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64), MetaValue::I8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64), MetaValue::I16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64), MetaValue::I32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v as f64), MetaValue::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: [u64; 4],
    pub n_dims: u8,
    pub ty: u32,
    /// Absolute file offset of tensor data (data_start + rel offset).
    pub offset: u64,
    pub size_bytes: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> u64 {
        // Saturating: a crafted dims product must not wrap into a small
        // plausible-looking count (parse() rejects overflow outright).
        self.dims[..self.n_dims as usize].iter().fold(1u64, |a, d| a.saturating_mul(*d))
    }
    pub fn type_name(&self) -> &'static str {
        type_name(self.ty).unwrap_or("?")
    }
}

/// (elements per block, bytes per block, name) per ggml_type.
/// Source: ggml-common.h block structs (QK_K=256, QK*0=32) + ggml.h enum.
pub fn type_block(ty: u32) -> Option<(u32, u32, &'static str)> {
    Some(match ty {
        0 => (1, 4, "f32"), 1 => (1, 2, "f16"), 2 => (32, 18, "q4_0"),
        3 => (32, 20, "q4_1"), 6 => (32, 22, "q5_0"), 7 => (32, 24, "q5_1"),
        8 => (32, 34, "q8_0"), 9 => (32, 36, "q8_1"),
        10 => (256, 84, "q2_k"), 11 => (256, 110, "q3_k"), 12 => (256, 144, "q4_k"),
        13 => (256, 176, "q5_k"), 14 => (256, 210, "q6_k"), 15 => (256, 292, "q8_k"),
        16 => (256, 66, "iq2_xxs"), 17 => (256, 74, "iq2_xs"), 18 => (256, 98, "iq3_xxs"),
        19 => (256, 82, "iq1_s"), 20 => (32, 18, "iq4_nl"), 21 => (256, 110, "iq3_s"),
        22 => (256, 82, "iq2_s"), 23 => (256, 136, "iq4_xs"),
        24 => (1, 1, "i8"), 25 => (1, 2, "i16"), 26 => (1, 4, "i32"),
        27 => (1, 8, "i64"), 28 => (1, 8, "f64"), 29 => (256, 38, "iq1_m"),
        30 => (1, 2, "bf16"), 35 => (256, 66, "tq2_0"), 39 => (32, 17, "mxfp4"), 40 => (64, 36, "nvfp4"),
        41 => (128, 18, "q1_0"), 42 => (64, 18, "q2_0"), 43 => (1, 1, "f8_e4m3"),
        _ => return None,
    })
}
pub fn type_name(ty: u32) -> Option<&'static str> {
    type_block(ty).map(|t| t.2)
}

/// Kernel support for one ggml_type, derived from the actual dispatch
/// sites (the single table `inspect` prints — keep it in sync with them):
/// - CPU: `quant::dequant_row` match arms in quant.rs (matvec/matmat fall
///   back to it for every type not on a fast path).
/// - CUDA: `dequant_elem` cases in arch/cuda_kernels.cu (scalar GEMV
///   fallback + generic GEMM weight staging); the dp4a GEMV fast paths
///   (cuda_common `gemv_slice`: types 14, 8|6|2, 12) and the packed-word
///   GEMM staging fast paths are strict subsets of that case set.
/// A type in neither set is the dangerous silent case: CPU errors loudly
/// (`dequant_row` → ERR) but CUDA `dequant_elem`'s default arm returns
/// 0.0 — weights would silently dequantise to zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeSupport {
    pub cpu: bool,
    pub cuda: bool,
}

impl TypeSupport {
    pub fn label(&self) -> &'static str {
        match (self.cpu, self.cuda) {
            (true, true) => "cpu+cuda",
            (true, false) => "cpu-only",
            (false, true) => "cuda-only",
            (false, false) => "UNSUPPORTED",
        }
    }
}

pub const fn type_support(ty: u32) -> TypeSupport {
    // The 17 types with both a CPU dequant_row arm and a CUDA
    // dequant_elem case (sets currently identical — see doc above).
    let (cpu, cuda) = match ty {
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 20 | 23 | 30 | 35 => (true, true),
        _ => (false, false),
    };
    TypeSupport { cpu, cuda }
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(Error::Overflow(what))?;
        if end > self.b.len() { return Err(Error::Truncated(what)); }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1, "u8")?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.take(2, "u16")?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4, "u32")?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8, "u64")?.try_into().unwrap())) }
    fn i64(&mut self) -> Result<i64> { Ok(self.u64()? as i64) }
    fn f32(&mut self) -> Result<f32> { Ok(f32::from_bits(self.u32()?)) }
    fn f64(&mut self) -> Result<f64> { Ok(f64::from_bits(self.u64()?)) }
    fn count(&mut self, v3: bool) -> Result<u64> { if v3 { self.u64() } else { Ok(self.u32()? as u64) } }
    fn string(&mut self, v3: bool) -> Result<Range<usize>> {
        let len = self.count(v3)? as usize;
        let start = self.pos;
        self.take(len, "string")?;
        Ok(start..start + len)
    }
}

fn skip_value(cur: &mut Cursor, ty: u32, v3: bool, depth: u32) -> Result<MetaValue> {
    if depth > 8 { return Err(Error::Overflow("nested metadata")); }
    Ok(match ty {
        MT_U8 => MetaValue::U8(cur.u8()?),
        MT_I8 => MetaValue::I8(cur.u8()? as i8),
        MT_U16 => MetaValue::U16(cur.u16()?),
        MT_I16 => MetaValue::I16(cur.u16()? as i16),
        MT_U32 => MetaValue::U32(cur.u32()?),
        MT_I32 => MetaValue::I32(cur.u32()? as i32),
        MT_F32 => MetaValue::F32(cur.f32()?),
        MT_BOOL => MetaValue::Bool(cur.u8()? != 0),
        MT_STR => MetaValue::Str(cur.string(v3)?),
        MT_U64 => MetaValue::U64(cur.u64()?),
        MT_I64 => MetaValue::I64(cur.i64()?),
        MT_F64 => MetaValue::F64(cur.f64()?),
        MT_ARRAY => {
            let elem = cur.u32()?;
            let len = cur.count(v3)?;
            let start = cur.pos;
            if elem == MT_ARRAY {
                for _ in 0..len { skip_value(cur, elem, v3, depth + 1)?; }
            } else {
                // Fast skip for fixed-size / string elements without decoding.
                for _ in 0..len { skip_value(cur, elem, v3, depth + 1)?; }
            }
            MetaValue::Array { elem_type: elem, len, range: start..cur.pos }
        }
        t => return Err(Error::BadValueType(t)),
    })
}

pub struct Model {
    map: Mmap,
    pub version: u32,
    pub alignment: u32,
    pub data_start: u64,
    meta: Vec<(String, MetaValue)>,
    tensors: Vec<TensorInfo>,
}

/// MADV_HUGEPAGE on the model mmap, env-gated (audit2 #9, measure-first):
/// `SQUEEZE_HUGEPAGE=1` opts in, `SQUEEZE_NO_HUGEPAGE=1` always disables.
/// Default is decided by A/B measurement on this box (see hugepage_enabled).
/// Best-effort: kernel refusals (THP=never, file-backed ranges the kernel
/// won't collapse) are ignored — the mapping stays valid either way.
fn maybe_madvise_hugepage(map: &Mmap) {
    if !hugepage_enabled() || map.is_empty() { return; }
    // SAFETY: addr/len describe our own read-only mapping; madvise with
    // MADV_HUGEPAGE does not change permissions or contents.
    unsafe {
        libc::madvise(map.as_ptr() as *mut libc::c_void, map.len(), libc::MADV_HUGEPAGE);
    }
}

fn hugepage_enabled() -> bool {
    // Default-off until/unless measurement on this hardware shows a gain;
    // SQUEEZE_NO_HUGEPAGE is the permanent escape if it ever defaults on.
    if std::env::var_os("SQUEEZE_NO_HUGEPAGE").is_some_and(|v| v != "0") { return false; }
    std::env::var("SQUEEZE_HUGEPAGE").map(|v| v == "1").unwrap_or(false)
}

impl Model {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: file is a regular model file opened read-only; we never write through the map.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        maybe_madvise_hugepage(&map);
        Self::parse(map)
    }

    pub fn parse(map: Mmap) -> Result<Self> {
        let bytes: &[u8] = &map;
        if bytes.len() < 24 || &bytes[0..4] != b"GGUF" { return Err(Error::BadMagic); }
        let mut cur = Cursor { b: bytes, pos: 4 };
        let version = cur.u32()?;
        if version != 2 && version != 3 { return Err(Error::UnsupportedVersion(version)); }
        let v3 = version == 3;
        let tensor_count = cur.count(v3)?;
        let kv_count = cur.count(v3)?;

        let mut alignment: u32 = 32;
        let mut meta: Vec<(String, MetaValue)> = Vec::with_capacity(kv_count.min(1 << 16) as usize);
        for _ in 0..kv_count {
            let kr = cur.string(v3)?;
            let key = String::from_utf8_lossy(&bytes[kr]).into_owned();
            let ty = cur.u32()?;
            let val = skip_value(&mut cur, ty, v3, 0)?;
            if key == "general.alignment" {
                if let Some(a) = val.as_u64() {
                    // Reject before the u32 cast: values that only look
                    // like a sane alignment after truncation (e.g.
                    // 2^32+32) must not slip through (oss-sec GGUF class).
                    if a == 0 || a > u32::MAX as u64 || !a.is_power_of_two() {
                        return Err(Error::Misaligned);
                    }
                    alignment = a as u32;
                }
            }
            meta.push((key, val));
        }

        let mut tensors: Vec<TensorInfo> = Vec::with_capacity(tensor_count.min(1 << 16) as usize);
        for _ in 0..tensor_count {
            let nr = cur.string(v3)?;
            let name = String::from_utf8_lossy(&bytes[nr]).into_owned();
            let nd = cur.u32()?;
            if nd > 4 { return Err(Error::Overflow("tensor dims")); }
            let mut dims = [0u64; 4];
            for d in dims[..nd as usize].iter_mut() { *d = cur.u64()?; }
            let ty = cur.u32()?;
            let rel = if v3 { cur.u64()? } else { cur.u32()? as u64 };
            tensors.push(TensorInfo { name, dims, n_dims: nd as u8, ty, offset: rel, size_bytes: 0 });
        }

        let align = alignment as u64;
        if align == 0 || !align.is_power_of_two() { return Err(Error::Misaligned); }
        let data_start = cur.pos as u64;
        let data_start = data_start.div_ceil(align) * align;

        for t in &mut tensors {
            if t.offset % align != 0 { return Err(Error::Misaligned); }
            let (per_block, block_bytes, _) = type_block(t.ty).ok_or(Error::BadTensorType(t.ty))?;
            let total: u64 = t.dims[..t.n_dims as usize].iter()
                .try_fold(1u64, |a, d| a.checked_mul(*d)).ok_or(Error::Overflow("tensor dims"))?;
            let rows = total.checked_div(per_block as u64).ok_or(Error::Overflow("tensor rows"))?;
            if t.n_dims > 0 && total % per_block as u64 != 0 { return Err(Error::Overflow("tensor not block-divisible")); }
            t.size_bytes = rows.checked_mul(block_bytes as u64).ok_or(Error::Overflow("tensor bytes"))?;
            t.offset += data_start;
            if t.offset.checked_add(t.size_bytes).ok_or(Error::Overflow("tensor end"))? > bytes.len() as u64 {
                return Err(Error::Truncated("tensor data"));
            }
        }
        Ok(Model { map, version, alignment, data_start, meta, tensors })
    }

    pub fn bytes(&self) -> &[u8] { &self.map }
    pub fn tensors(&self) -> &[TensorInfo] { &self.tensors }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn tensor_bytes<'a>(&'a self, t: &TensorInfo) -> &'a [u8] {
        &self.map[t.offset as usize..(t.offset + t.size_bytes) as usize]
    }
    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.meta(key)? {
            MetaValue::Str(r) => std::str::from_utf8(&self.map[r.clone()]).ok(),
            _ => None,
        }
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> { self.meta(key)?.as_u64() }
    pub fn get_f64(&self, key: &str) -> Option<f64> { self.meta(key)?.as_f64() }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.meta(key)? { MetaValue::Bool(b) => Some(*b), v => v.as_u64().map(|x| x != 0) }
    }

    /// Decode an i32-array metadata entry (e.g. tokenizer.ggml.token_type).
    pub fn i32_array(&self, key: &str) -> Option<Vec<i32>> {
        let (elem, len, range) = match self.meta(key)? {
            MetaValue::Array { elem_type, len, range } => (*elem_type, *len, range.clone()),
            _ => return None,
        };
        if elem != MT_I32 { return None; }
        // Validate against the parsed byte range BEFORE allocating: len
        // comes from file metadata and must never size an allocation on
        // its own (panic=abort profile turns capacity overflow into a
        // process kill). Well-formed arrays satisfy len*4 == range len.
        if len.checked_mul(4).map(|need| need > (range.end - range.start) as u64).unwrap_or(true) {
            return None;
        }
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len as usize {
            let s = range.start + i * 4;
            out.push(i32::from_le_bytes(self.map[s..s + 4].try_into().ok()?));
        }
        Some(out)
    }

    /// Decode an f32-array metadata entry (e.g. tokenizer.ggml.scores, SPM).
    pub fn f32_array(&self, key: &str) -> Option<Vec<f32>> {
        let (elem, len, range) = match self.meta(key)? {
            MetaValue::Array { elem_type, len, range } => (*elem_type, *len, range.clone()),
            _ => return None,
        };
        if elem != MT_F32 { return None; }
        if len.checked_mul(4).map(|need| need > (range.end - range.start) as u64).unwrap_or(true) {
            return None;
        }
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len as usize {
            let s = range.start + i * 4;
            out.push(f32::from_le_bytes(self.map[s..s + 4].try_into().ok()?));
        }
        Some(out)
    }

    /// Decode a string-array metadata entry (e.g. tokenizer.ggml.tokens)
    /// as borrowed slices into the mmap. One Vec allocation total.
    pub fn string_array<'a>(&'a self, key: &str) -> Option<Vec<&'a [u8]>> {
        let (elem, len, range) = match self.meta(key)? {
            MetaValue::Array { elem_type, len, range } => (*elem_type, *len, range.clone()),
            _ => return None,
        };
        if elem != MT_STR { return None; }
        let v3 = self.version == 3;
        let mut cur = Cursor { b: &self.map, pos: range.start };
        // Each string costs at least its 4/8-byte length prefix inside
        // `range`; cap the reservation by what the bytes can hold.
        let cap = (len as usize).min((range.end - range.start) / 4 + 1);
        let mut out = Vec::with_capacity(cap);
        for _ in 0..len {
            let r = cur.string(v3).ok()?;
            out.push(&self.map[r]);
        }
        debug_assert_eq!(cur.pos, range.end);
        Some(out)
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().fold(0u64, |a, t| a.saturating_add(t.size_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w_str3(v: &mut Vec<u8>, s: &str) {
        v.extend_from_slice(&(s.len() as u64).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
    }
    /// Minimal GGUF v3: optional general.alignment (U64), one f32 tensor
    /// "x.weight" with `dims`, zero payload after alignment padding.
    fn craft_gguf(alignment: Option<u64>, dims: &[u64]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes()); // version 3
        v.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        let n_kv: u64 = if alignment.is_some() { 1 } else { 0 };
        v.extend_from_slice(&n_kv.to_le_bytes());
        if let Some(a) = alignment {
            w_str3(&mut v, "general.alignment");
            v.extend_from_slice(&10u32.to_le_bytes()); // MT_U64
            v.extend_from_slice(&a.to_le_bytes());
        }
        w_str3(&mut v, "x.weight");
        v.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims { v.extend_from_slice(&d.to_le_bytes()); }
        v.extend_from_slice(&0u32.to_le_bytes()); // ty f32
        v.extend_from_slice(&0u64.to_le_bytes()); // offset
        while v.len() % 32 != 0 { v.push(0); }
        v.resize(v.len() + 64, 0); // payload slack
        v
    }

    fn open_crafted(tag: &str, bytes: &[u8]) -> Result<Model> {
        let path = std::env::temp_dir().join(format!("squeeze-gguf-{tag}-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let r = Model::open(&path);
        let _ = std::fs::remove_file(&path);
        r
    }

    #[test]
    fn crafted_dims_overflow_is_error() {
        // 2^33 x 2^33 f32: product overflows u64; must Err, never wrap
        // into a plausible small size (release wrap then slice panic).
        let bytes = craft_gguf(Some(32), &[1u64 << 33, 1u64 << 33]);
        assert!(open_crafted("dims-overflow", &bytes).is_err());
    }

    #[test]
    fn crafted_alignment_truncation_is_error() {
        // 2^32+32 truncates to 32 as u32 — must be rejected pre-cast.
        let bytes = craft_gguf(Some(0x1_0000_0020), &[4]);
        assert!(open_crafted("align-trunc", &bytes).is_err());
        // Non-power-of-two and zero are also loud errors.
        assert!(open_crafted("align-24", &craft_gguf(Some(24), &[4])).is_err());
        assert!(open_crafted("align-0", &craft_gguf(Some(0), &[4])).is_err());
    }

    #[test]
    fn crafted_absurd_array_len_is_error() {
        // Metadata array claiming 2^40 i32 elements with no payload:
        // parse must Err (truncated) without allocating for `len`.
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        v.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        w_str3(&mut v, "k");
        v.extend_from_slice(&9u32.to_le_bytes()); // MT_ARRAY
        v.extend_from_slice(&5u32.to_le_bytes()); // elem I32
        v.extend_from_slice(&(1u64 << 40).to_le_bytes());
        assert!(open_crafted("array-huge", &v).is_err());
    }

    #[test]
    fn crafted_valid_minimal_parses() {
        let bytes = craft_gguf(Some(32), &[4]);
        let m = open_crafted("valid", &bytes).expect("valid minimal GGUF must parse");
        assert_eq!(m.tensors().len(), 1);
        assert_eq!(m.tensor_bytes(&m.tensors()[0]).len(), 16);
    }
    #[test]
    fn block_table_spot_checks() {
        assert_eq!(type_block(0), Some((1, 4, "f32")));
        assert_eq!(type_block(8), Some((32, 34, "q8_0")));
        assert_eq!(type_block(12), Some((256, 144, "q4_k")));
        assert_eq!(type_block(999), None);
    }
    #[test]
    fn type_support_spot_checks() {
        // Supported on both backends (dequant_row arm + dequant_elem case).
        for ty in [0u32, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 23, 30, 35] {
            let s = type_support(ty);
            assert!(s.cpu && s.cuda, "ty {ty} should be cpu+cuda, got {s:?}");
        }
        // Known ggml types with no dispatch arm anywhere.
        for ty in [15u32, 16, 17, 18, 19, 21, 22, 24, 25, 26, 27, 28, 29, 34, 39, 40, 41, 42, 43] {
            let s = type_support(ty);
            assert!(!s.cpu && !s.cuda, "ty {ty} should be UNSUPPORTED, got {s:?}");
        }
        assert_eq!(type_support(999).label(), "UNSUPPORTED");
    }
}
