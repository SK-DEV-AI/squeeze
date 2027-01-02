//! Dequantisation + matvec for GGML row types.
//! Formulas transcribed from ggml-org/ggml `src/ggml-quants.c`
//! (dequantize_row_q4_0/q5_0/q8_0/q4_K/q6_K) — read 2026-12-24.
//! Scalar reference path: correct first, allocation-free (dot products are
//! accumulated block-by-block, no materialised f32 rows). AVX2 kernels
//! replace these bodies later behind the same signatures.

/// Reused per-matvec workspace (no heap allocation after construction):
/// `scratch` for scalar dequant chunks, `aq`/`ascales` for Q8_0-quantised
/// activations (fast integer-dot path). Stack-sized for cols <= 8192.
pub struct Workspace {
    pub scratch: [f32; 256],
    aq: [i8; 8192],
    ascales: [f32; 256],
    /// Grow-once buffers for batched prefill (matmat): dequantised row and
    /// per-token Q8_0 activations for all prompt tokens.
    deq: Vec<f32>,
    aq_all: Vec<i8>,
    ascales_all: Vec<f32>,
    tile_i8: Vec<i8>,
    tile_scales: Vec<f32>,
    /// Worker-local attention scores scratch (parallel-heads attention,
    /// pool AttnHeads jobs): sized to max visible pos+1, reused across jobs.
    pub attn_scores: Vec<f32>,
    /// Q4_K tile mins (per-32-group mm = dmin*m) and per-token Q8_0 code
    /// block sums for the correction term (tile_mins rows x cols/32;
    /// block_sums tokens x cols/32).
    tile_mins: Vec<f32>,
    block_sums: Vec<f32>,
}
impl Workspace {
    pub fn new() -> Self {
        Workspace { scratch: [0.0; 256], aq: [0; 8192], ascales: [0.0; 256],
                    deq: Vec::new(), aq_all: Vec::new(), ascales_all: Vec::new(), tile_i8: Vec::new(),
                    tile_scales: Vec::new(), attn_scores: Vec::new(), tile_mins: Vec::new(), block_sums: Vec::new() }
    }
    fn quantize_activation(&mut self, x: &[f32]) -> Result<(), &'static str> {
        if x.len() > self.aq.len() { return Err("activation too long for workspace"); }
        #[cfg(target_arch = "x86_64")]
        if isa_level() != Isa::Scalar && x.len() % 32 == 0 && !x.is_empty() {
            for (blk, chunk) in x.chunks_exact(32).enumerate() {
                self.ascales[blk] = unsafe {
                    avx::quantize_act32_avx2(chunk.as_ptr(), self.aq.as_mut_ptr().add(blk * 32))
                };
            }
            return Ok(());
        }
        for (blk, chunk) in x.chunks(32).enumerate() {
            let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            self.ascales[blk] = scale;
            for (j, v) in chunk.iter().enumerate() {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i32;
                self.aq[blk * 32 + j] = q as i8;
            }
        }
        Ok(())
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal: normalise mantissa.
            let (mut e, mut f) = (-14i32, frac);
            while f & 0x400 == 0 { f <<= 1; e -= 1; }
            sign | (((e + 127) as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | (((exp + 112) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
pub fn bf16_to_f32(h: u16) -> f32 { f32::from_bits((h as u32) << 16) }

/// f32 -> f16 bits (round-to-nearest-even), for Q8_0 KV scale storage.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127; // unbiased exponent
    let frac = bits & 0x7fffff;
    if exp >= 16 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    if exp < -14 {
        // f16 subnormal (or zero): value in units of 2^-24 is
        // significand * 2^(exp+1) (significand = m / 2^23), rounded
        // ties-to-even. (Pre-fix shift was 14-exp, flushing every
        // subnormal scale to 0 — found by the Q lane roundtrip test.)
        if exp < -25 { return sign; }
        let shift = (-exp - 1) as u32; // 14..=24 for exp in -15..=-25
        let m = (frac | 0x800000) as u64;
        let rounded = (m + ((1u64 << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    // normal f16: biased exp = exp+15 in [1,31]
    let round_inc = ((frac & 0x1fff) > 0x1000 || ((frac & 0x1fff) == 0x1000 && ((frac >> 13) & 1) == 1)) as u16;
    sign | (((exp + 15) as u16) << 10) + ((frac >> 13) as u16) + round_inc
}

/// Quantise one 32-wide block to Q8_0 (i8 codes + f16 scale bits).
pub fn quantize_q8_0_block(x: &[f32], codes: &mut [i8]) -> u16 {
    debug_assert_eq!(x.len(), 32);
    debug_assert_eq!(codes.len(), 32);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if amax == 0.0 {
        codes.fill(0);
        return 0;
    }
    let scale = amax / 127.0;
    for (c, v) in codes.iter_mut().zip(x) {
        // ggml quantize_row_q8_0 uses rintf (ties-to-even), matching here
        // keeps CPU KV bytes identical to the CUDA quantize kernels.
        *c = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    f32_to_f16_bits(scale)
}

pub const IQ4NL_VALUES: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
fn half_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

const ERR: &str = "unsupported tensor type for quant kernel";

/// Dequantise one row (row_len elements) into `out`. Panics-free: returns
/// Err on unsupported type or short buffers.
pub fn dequant_row(ty: u32, bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    match ty {
        0 => { // f32
            if bytes.len() < out.len() * 4 { return Err("short f32 row"); }
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        1 => { // f16
            if bytes.len() < out.len() * 2 { return Err("short f16 row"); }
            for (i, o) in out.iter_mut().enumerate() { *o = half_at(bytes, i * 2); }
        }
        30 => { // bf16
            if bytes.len() < out.len() * 2 { return Err("short bf16 row"); }
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]));
            }
        }
        8 => { // q8_0: blocks of 32, [f16 d][i8 qs*32] = 34 B
            if bytes.len() < out.len() / 32 * 34 { return Err("short q8_0 row"); }
            for (blk, chunk) in out.chunks_mut(32).enumerate() {
                let base = blk * 34;
                let d = half_at(bytes, base);
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = bytes[base + 2 + j] as i8 as f32 * d;
                }
            }
        }
        2 | 3 => { // q4_0 / q4_1: blocks of 32, [f16 d][f16 m?][nibbles*16]
            let bs = if ty == 2 { 18 } else { 20 };
            if bytes.len() < out.len() / 32 * bs { return Err("short q4 row"); }
            for (blk, chunk) in out.chunks_mut(32).enumerate() {
                let base = blk * bs;
                let d = half_at(bytes, base);
                let m = if ty == 3 { half_at(bytes, base + 2) } else { 0.0 };
                let off = if ty == 2 { -8.0 } else { 0.0 };
                let qb = base + if ty == 2 { 2 } else { 4 };
                for j in 0..16 {
                    let q = bytes[qb + j];
                    chunk[j] = (q & 0x0f) as f32 * d + m + off * d;
                    chunk[j + 16] = (q >> 4) as f32 * d + m + off * d;
                }
            }
        }
        6 | 7 => { // q5_0 / q5_1: blocks of 32, [f16 d][f16 m?][qh*4][nibbles*16]
            let bs = if ty == 6 { 22 } else { 24 };
            if bytes.len() < out.len() / 32 * bs { return Err("short q5 row"); }
            for (blk, chunk) in out.chunks_mut(32).enumerate() {
                let base = blk * bs;
                let d = half_at(bytes, base);
                let (m, off) = if ty == 7 { (half_at(bytes, base + 2), 0f32) } else { (0.0, -16.0) };
                let qh_off = base + if ty == 6 { 2 } else { 4 };
                let qh = u32::from_le_bytes(bytes[qh_off..qh_off + 4].try_into().unwrap());
                let qb = qh_off + 4;
                for j in 0..16 {
                    let q = bytes[qb + j];
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4; // bit i -> element i (gguf-py packbits/quantize layout; ggml scalar dequantize's j+12 is inconsistent with its own quantize)
                    chunk[j] = ((q & 0x0f) | xh0 as u8) as f32 * d + m + off * d;
                    chunk[j + 16] = ((q >> 4) | xh1 as u8) as f32 * d + m + off * d;
                }
            }
        }
        20 => { // iq4_nl: blocks of 32, [f16 d][nibbles*16], NL codebook
            if bytes.len() < out.len() / 32 * 18 { return Err("short iq4_nl row"); }
            #[cfg(target_arch = "x86_64")]
            if isa_level() != Isa::Scalar && out.len() % 32 == 0 {
                unsafe { avx::dequant_iq4nl_avx2(bytes, out) };
                return Ok(());
            }
            for (blk, chunk) in out.chunks_mut(32).enumerate() {
                let base = blk * 18;
                let d = half_at(bytes, base);
                for j in 0..16 {
                    let q = bytes[base + 2 + j];
                    chunk[j] = d * IQ4NL_VALUES[(q & 0x0f) as usize] as f32;
                    chunk[j + 16] = d * IQ4NL_VALUES[(q >> 4) as usize] as f32;
                }
            }
        }
        23 => { // iq4_xs: blocks of 256, [f16 d][u16 scales_h][scales_l*4][nibbles*128]
            if bytes.len() < out.len() / 256 * 136 { return Err("short iq4_xs row"); }
            #[cfg(target_arch = "x86_64")]
            if isa_level() != Isa::Scalar && out.len() % 256 == 0 {
                unsafe { avx::dequant_iq4xs_avx2(bytes, out) };
                return Ok(());
            }
            for (blk, chunk) in out.chunks_mut(256).enumerate() {
                let base = blk * 136;
                let d = half_at(bytes, base);
                let scales_h = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
                let scales_l = &bytes[base + 4..base + 8];
                let qs = &bytes[base + 8..base + 136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> 4 * (ib % 2)) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) << 4) as i32);
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        let q = qs[ib * 16 + j];
                        chunk[ib * 32 + j] = dl * IQ4NL_VALUES[(q & 0x0f) as usize] as f32;
                        chunk[ib * 32 + j + 16] = dl * IQ4NL_VALUES[(q >> 4) as usize] as f32;
                    }
                }
            }
        }
        9 => { // q8_1: blocks of 32, [f16 d][f16 s][i8 qs*32] = 36 B (s unused here)
            if bytes.len() < out.len() / 32 * 36 { return Err("short q8_1 row"); }
            for (blk, chunk) in out.chunks_mut(32).enumerate() {
                let base = blk * 36;
                let d = half_at(bytes, base);
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = bytes[base + 4 + j] as i8 as f32 * d;
                }
            }
        }
        10 => dequant_q2_k(bytes, out)?,
        11 => dequant_q3_k(bytes, out)?,
        12 => dequant_q4_k(bytes, out)?,
        13 => {
            #[cfg(target_arch = "x86_64")]
            if isa_level() != Isa::Scalar && out.len() % 256 == 0 && bytes.len() >= out.len() / 256 * 176 {
                unsafe { avx::dequant_q5k_avx2(bytes, out) };
            } else {
                dequant_q5_k(bytes, out)?;
            }
            #[cfg(not(target_arch = "x86_64"))]
            dequant_q5_k(bytes, out)?;
        }
        14 => dequant_q6_k(bytes, out)?,
        35 => dequant_tq2_0(bytes, out)?,
        _ => return Err(ERR),
    }
    Ok(())
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) }
    else { ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) }
}

fn dequant_q4_k(bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    // block_q4_K (144 B / 256): [f16 d][f16 dmin][scales*12][qs*128]
    if bytes.len() < out.len() / 256 * 144 { return Err("short q4_k row"); }
    for (blk, chunk) in out.chunks_mut(256).enumerate() {
        let base = blk * 144;
        let d = half_at(bytes, base);
        let min = half_at(bytes, base + 2);
        let scales = &bytes[base + 4..base + 16];
        let mut q = &bytes[base + 16..base + 144];
        let mut is = 0usize;
        let mut y = 0usize;
        for _ in 0..4 {
            let (sc, m) = scale_min_k4(is, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = scale_min_k4(is + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            for l in 0..32 { chunk[y + l] = d1 * (q[l] & 0xf) as f32 - m1; }
            for l in 0..32 { chunk[y + 32 + l] = d2 * (q[l] >> 4) as f32 - m2; }
            q = &q[32..]; y += 64; is += 2;
        }
    }
    Ok(())
}

fn dequant_q5_k(bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    // block_q5_K (176 B / 256): [f16 d][f16 dmin][scales*12][qh*32][qs*128].
    // 5th bit per element from qh with rotating masks u1=1,4,16,64 / u2=2,8,32,128
    // per 64-element chunk (ggml dequantize_row_q5_K).
    if bytes.len() < out.len() / 256 * 176 { return Err("short q5_k row"); }
    for (blk, chunk) in out.chunks_mut(256).enumerate() {
        let base = blk * 176;
        let d = half_at(bytes, base);
        let min = half_at(bytes, base + 2);
        let scales = &bytes[base + 4..base + 16];
        let qh = &bytes[base + 16..base + 48];
        let qs = &bytes[base + 48..base + 176];
        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        for c in 0..4 {
            let (sc, m) = scale_min_k4(is, scales);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            let (sc, m) = scale_min_k4(is + 1, scales);
            let (d2, m2) = (d * sc as f32, min * m as f32);
            let ql = &qs[c * 32..c * 32 + 32];
            let qhb = qh; // 32 bytes total; chunk selects bit-plane via u1/u2 masks
            for l in 0..32 {
                let h1 = if qhb[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qhb[l] & u2 != 0 { 16 } else { 0 };
                chunk[c * 64 + l] = d1 * ((ql[l] & 0x0f) as u32 + h1) as f32 - m1;
                chunk[c * 64 + 32 + l] = d2 * ((ql[l] >> 4) as u32 + h2) as f32 - m2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(())
}

fn dequant_q6_k(bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    // block_q6_K (210 B / 256): [ql*128][qh*64][scales i8*16][f16 d]
    if bytes.len() < out.len() / 256 * 210 { return Err("short q6_k row"); }
    for (blk, chunk) in out.chunks_mut(256).enumerate() {
        let base = blk * 210;
        let d = half_at(bytes, base + 208);
        let ql = &bytes[base..base + 128];
        let qh = &bytes[base + 128..base + 192];
        let sc = &bytes[base + 192..base + 208];
        for half in 0..2 {
            for l in 0..32 {
                let i = half * 64 + l;
                let is = (l / 16) as i32;
                let scb = half * 8;
                let h = half * 32 + l; // qh advances 32 bytes per 128-element chunk
                let q1 = ((ql[i] & 0xf) | (((qh[h] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[i + 32] & 0xf) | (((qh[h] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[i] >> 4) | (((qh[h] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[i + 32] >> 4) | (((qh[h] >> 6) & 3) << 4)) as i32 - 32;
                let y = half * 128 + l;
                chunk[y] = d * sc[scb + is as usize] as i8 as f32 * q1 as f32;
                chunk[y + 32] = d * sc[scb + is as usize + 2] as i8 as f32 * q2 as f32;
                chunk[y + 64] = d * sc[scb + is as usize + 4] as i8 as f32 * q3 as f32;
                chunk[y + 96] = d * sc[scb + is as usize + 6] as i8 as f32 * q4 as f32;
            }
        }
    }
    Ok(())
}

fn dequant_q2_k(bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    // block_q2_K (84 B / 256): [scales*16][qs*64][f16 d][f16 dmin].
    // Per 16-group g: dl = d*(sc&0xF), ml = dmin*(sc>>4), value = dl*code - ml,
    // code in 0..3. qs byte l of a 128-chunk holds elems l,l+32,l+64,l+96 at
    // shifts 0,2,4,6 (quantize_row_q2_K_ref packing, verified vs gguf-py).
    if bytes.len() < out.len() / 256 * 84 { return Err("short q2_k row"); }
    for (blk, chunk) in out.chunks_mut(256).enumerate() {
        let base = blk * 84;
        let scales = &bytes[base..base + 16];
        let qs = &bytes[base + 16..base + 80];
        let d = half_at(bytes, base + 80);
        let dmin = half_at(bytes, base + 82);
        let mut is = 0usize;
        for c in 0..2 {
            for j in 0..4 {
                let shift = 2 * j;
                let sc = scales[is]; is += 1;
                let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                for l in 0..16 {
                    chunk[c * 128 + j * 32 + l] =
                        dl * ((qs[c * 32 + l] >> shift) & 3) as f32 - ml;
                }
                let sc = scales[is]; is += 1;
                let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                for l in 0..16 {
                    chunk[c * 128 + j * 32 + 16 + l] =
                        dl * ((qs[c * 32 + 16 + l] >> shift) & 3) as f32 - ml;
                }
            }
        }
    }
    Ok(())
}

fn dequant_q3_k(bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    // block_q3_K (110 B / 256): [hmask*32][qs*64][scales*12][f16 d].
    // Stored scale s in 0..63 (dl = d*(s-32)); low nibble from bytes 0..7
    // (groups 0..7 low / 8..15 high), top 2 bits from bytes 8..11 (gguf-py
    // Q3_K packing, verified). value = dl*(code2 - (hmask_bit ? 0 : 4)),
    // code2 in 0..3 -> signed range -4..3; hmask bit for elem e is
    // byte e%32, bit e/32.
    if bytes.len() < out.len() / 256 * 110 { return Err("short q3_k row"); }
    for (blk, chunk) in out.chunks_mut(256).enumerate() {
        let base = blk * 110;
        let hmask = &bytes[base..base + 32];
        let qs = &bytes[base + 32..base + 96];
        let sb = &bytes[base + 96..base + 108];
        let d = half_at(bytes, base + 108);
        let mut dl_g = [0f32; 16];
        for g in 0..16 {
            let lo = if g < 8 { sb[g] & 0xF } else { sb[g - 8] >> 4 };
            let hi = (sb[8 + g % 4] >> (2 * (g / 4))) & 3;
            let stored = ((hi << 4) | lo) as i32;
            dl_g[g] = d * (stored - 32) as f32;
        }
        let mut is = 0usize;
        for c in 0..2 {
            for j in 0..4 {
                let shift = 2 * j;
                let bit = (c * 4 + j) as u32;
                let dl = dl_g[is]; is += 1;
                for l in 0..16 {
                    let code = ((qs[c * 32 + l] >> shift) & 3) as i32;
                    let adj = if (hmask[l] >> bit) & 1 == 1 { 0 } else { 4 };
                    chunk[c * 128 + j * 32 + l] = dl * (code - adj) as f32;
                }
                let dl = dl_g[is]; is += 1;
                for l in 0..16 {
                    let code = ((qs[c * 32 + 16 + l] >> shift) & 3) as i32;
                    let adj = if (hmask[16 + l] >> bit) & 1 == 1 { 0 } else { 4 };
                    chunk[c * 128 + j * 32 + 16 + l] = dl * (code - adj) as f32;
                }
            }
        }
    }
    Ok(())
}

fn dequant_tq2_0(bytes: &[u8], out: &mut [f32]) -> Result<(), &'static str> {
    // block_tq2_0 (66 B / 256): [qs*64][f16 d]; 2 bits/elem, value (code-1)*d.
    // Order (ggml dequantize_row_tq2_0): per 128-elem chunk, shift l=0..3
    // sweeps the chunk's 32 bytes; element idx = chunk*128 + l*32 + m.
    if bytes.len() < out.len() / 256 * 66 { return Err("short tq2_0 row"); }
    for (blk, chunk) in out.chunks_mut(256).enumerate() {
        let base = blk * 66;
        let d = half_at(bytes, base + 64);
        let mut idx = 0;
        for j in (0..64).step_by(32) {
            for l in 0..4 {
                for m in 0..32 {
                    let code = ((bytes[base + j + m] >> (2 * l)) & 3) as i32;
                    chunk[idx] = (code - 1) as f32 * d;
                    idx += 1;
                }
            }
        }
    }
    Ok(())
}

/// dst[i] += dequant(bytes)[i], chunked through a 256-wide scratch so any
/// dst length works with no allocation (bias tensors are usually f32).
pub fn add_dequantized(ty: u32, bytes: &[u8], dst: &mut [f32], scratch: &mut [f32])
    -> Result<(), &'static str>
{
    for (off, chunk) in dst.chunks_mut(256).enumerate() {
        let (per, bb, _) = crate::gguf::type_block(ty).ok_or(ERR)?;
        let byte_off = off * 256 / per as usize * bb as usize;
        dequant_row(ty, &bytes[byte_off..], &mut scratch[..chunk.len()])?;
        for (d, s) in chunk.iter_mut().zip(scratch.iter()) { *d += s; }
    }
    Ok(())
}

// ---- AVX2 / AVX-VNNI integer dot kernels (ggml x86-quants.c patterns) ----
#[derive(Clone, Copy, PartialEq)]
enum Isa { Scalar, Avx2, AvxVnni }
fn isa_level() -> Isa {
    static L: std::sync::OnceLock<Isa> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avxvnni") && std::is_x86_feature_detected!("avx2") {
                return Isa::AvxVnni;
            }
            if std::is_x86_feature_detected!("avx2") { return Isa::Avx2; }
        }
        Isa::Scalar
    })
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod avx {
    use super::half_at;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mul_sum_i8_pairs_float_avx2(x: __m256i, y: __m256i) -> __m256 {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        let dot = _mm256_maddubs_epi16(ax, sy);
        let summed = _mm256_madd_epi16(dot, _mm256_set1_epi16(1));
        _mm256_cvtepi32_ps(summed)
    }
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub unsafe fn mul_sum_i8_pairs_float_vnni(x: __m256i, y: __m256i) -> __m256 {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        let summed = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sy);
        _mm256_cvtepi32_ps(summed)
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bytes_from_nibbles_32(rsi: *const u8) -> __m256i {
        let tmp = _mm_loadu_si128(rsi as *const __m128i);
        let bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
        _mm256_and_si256(bytes, _mm256_set1_epi8(0x0f))
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bytes_from_bits_32(x: *const u8) -> __m256i {
        let x32 = std::ptr::read_unaligned(x as *const u32);
        let shuf_mask = _mm256_set_epi64x(
            0x0303030303030303, 0x0202020202020202,
            0x0101010101010101, 0x0000000000000000);
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(x32 as i32), shuf_mask);
        let bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
        let bytes = _mm256_or_si256(bytes, bit_mask);
        _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1))
    }

    /// Quantise one 32-wide activation block to Q8_0 codes; returns scale.
    /// Matches the scalar path exactly (amax/127 scale via div_ps, clamp
    /// [-127,127], round half-away-from-zero via floor/ceil blend — the
    /// plain round-to-nearest-even intrinsic would differ on .5 ties).
    /// NaN inputs saturate in the pack step whereas scalar casts give 0;
    /// finite activations (valid forwards) are unaffected.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_act32_avx2(x: *const f32, out: *mut i8) -> f32 {
        let abs_c = _mm256_set1_epi32(0x7FFF_FFFF);
        let maxps = |a: __m256, b: __m256| _mm256_max_ps(a, b);
        let a0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x)), abs_c));
        let a1 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x.add(8))), abs_c));
        let a2 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x.add(16))), abs_c));
        let a3 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x.add(24))), abs_c));
        let m = maxps(maxps(a0, a1), maxps(a2, a3));
        let s = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        let s = _mm_max_ps(s, _mm_shuffle_ps(s, s, 0b01_00_11_10)); // [e2,e3,e0,e1]
        let s = _mm_max_ps(s, _mm_shuffle_ps(s, s, 0b01_01_01_01)); // broadcast lane1
        let amax = _mm_cvtss_f32(s);
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let sv = _mm256_set1_ps(scale);
        let half = _mm256_set1_ps(0.5);
        let zero = _mm256_setzero_ps();
        let round_q = |v: __m256| -> __m256i {
            let d = _mm256_div_ps(v, sv);
            let pos = _mm256_round_ps(_mm256_add_ps(d, half), 1); // floor(d+0.5)
            let neg = _mm256_round_ps(_mm256_sub_ps(d, half), 2); // ceil(d-0.5)
            let r = _mm256_blendv_ps(neg, pos, _mm256_cmp_ps(d, zero, 0x1D)); // d>=0
            let r = _mm256_min_ps(_mm256_max_ps(r, _mm256_set1_ps(-127.0)), _mm256_set1_ps(127.0));
            _mm256_cvtps_epi32(r)
        };
        let q0 = round_q(_mm256_loadu_ps(x));
        let q1 = round_q(_mm256_loadu_ps(x.add(8)));
        let q2 = round_q(_mm256_loadu_ps(x.add(16)));
        let q3 = round_q(_mm256_loadu_ps(x.add(24)));
        let lo = |q: __m256i| _mm256_castsi256_si128(q);
        let hi = |q: __m256i| _mm256_extracti128_si256(q, 1);
        let p16_0 = _mm_packs_epi32(lo(q0), hi(q0));
        let p16_1 = _mm_packs_epi32(lo(q1), hi(q1));
        let p16_2 = _mm_packs_epi32(lo(q2), hi(q2));
        let p16_3 = _mm_packs_epi32(lo(q3), hi(q3));
        _mm_storeu_si128(out as *mut __m128i, _mm_packs_epi16(p16_0, p16_1));
        _mm_storeu_si128(out.add(16) as *mut __m128i, _mm_packs_epi16(p16_2, p16_3));
        scale
    }

    // Dot one row (ty = 8 q8_0 | 6 q5_0 | 2 q4_0) against Q8_0 activations.
    // Two variants only in the multiply-sum primitive; loop identical.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let n = a.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(av, bv, acc);
        }
        let mut s = hsum_ps(acc);
        for i in n..a.len() { s += a[i] * b[i]; }
        s
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_avx2<const TY: u32>(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 32 {
            let (bs, qoff) = if TY == 8 { (34usize, 2usize) } else if TY == 6 { (22usize, 6usize) } else { (18usize, 2usize) };
            let base = blk * bs;
            let d = _mm256_set1_ps(half_at(row, base) * ascales[blk]);
            let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
            let qx = if TY == 8 {
                _mm256_loadu_si256(row.as_ptr().add(base + qoff) as *const __m256i)
            } else if TY == 6 {
                let nib = bytes_from_nibbles_32(row.as_ptr().add(base + qoff));
                let bits = bytes_from_bits_32(row.as_ptr().add(base + 2));
                // ggml trick: ANDNOT(bits,0xF0) OR nibble, read as i8, already
                // equals value-16 (set bit -> nibble, clear -> nibble|0xF0 = nibble-16 signed).
                let hi = _mm256_andnot_si256(bits, _mm256_set1_epi8(-16));
                _mm256_or_si256(nib, hi)
            } else {
                _mm256_sub_epi8(bytes_from_nibbles_32(row.as_ptr().add(base + qoff)), _mm256_set1_epi8(8))
            };
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_avx2(qx, qy), acc);
        }
        hsum_ps(acc)
    }
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub unsafe fn dot_row_vnni<const TY: u32>(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 32 {
            let (bs, qoff) = if TY == 8 { (34usize, 2usize) } else if TY == 6 { (22usize, 6usize) } else { (18usize, 2usize) };
            let base = blk * bs;
            let d = _mm256_set1_ps(half_at(row, base) * ascales[blk]);
            let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
            let qx = if TY == 8 {
                _mm256_loadu_si256(row.as_ptr().add(base + qoff) as *const __m256i)
            } else if TY == 6 {
                let nib = bytes_from_nibbles_32(row.as_ptr().add(base + qoff));
                let bits = bytes_from_bits_32(row.as_ptr().add(base + 2));
                let hi = _mm256_andnot_si256(bits, _mm256_set1_epi8(-16));
                _mm256_or_si256(nib, hi)
            } else {
                _mm256_sub_epi8(bytes_from_nibbles_32(row.as_ptr().add(base + qoff)), _mm256_set1_epi8(8))
            };
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_vnni(qx, qy), acc);
        }
        hsum_ps(acc)
    }

    /// IQ4_NL codebook as epi8, duplicated into both 128-bit lanes for
    /// pshufb lookup (values are i8 in -127..113, bit patterns exact).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn iq4nl_table256() -> __m256i {
        let t = _mm_set_epi8(113, 89, 69, 53, 38, 25, 13, 1, -10, -22, -35, -49, -65, -83, -104, -127);
        _mm256_set_m128i(t, t)
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn lookup_iq4nl(nib: __m256i) -> __m256i {
        _mm256_shuffle_epi8(iq4nl_table256(), nib)
    }
    /// Signed epi8 chunk (8 elems) -> f32. Counterpart of epi8_chunk_to_ps
    /// for signed lookup results (IQ4_NL values are negative-capable).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn epi8s_chunk_to_ps(v: __m256i, chunk: usize) -> __m256 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let src = match chunk {
            0 => lo,
            1 => _mm_srli_si128(lo, 8),
            2 => hi,
            _ => _mm_srli_si128(hi, 8),
        };
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(src))
    }

    // IQ4_NL row dot vs Q8_0 activations (ggml vec_dot_iq4_nl shape):
    // pshufb codebook lookup -> maddubs/vpdpbusd int dot -> per-block
    // f32 scale d*ascale. Integer-exact dot; scale expression mirrors
    // dot_row_avx2 (half_at * ascale, FMA accumulate).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_iq4nl_avx2(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 32 {
            let base = blk * 18;
            let d = _mm256_set1_ps(half_at(row, base) * ascales[blk]);
            let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
            let nib = bytes_from_nibbles_32(row.as_ptr().add(base + 2));
            let qx = lookup_iq4nl(nib);
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_avx2(qx, qy), acc);
        }
        hsum_ps(acc)
    }
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub unsafe fn dot_row_iq4nl_vnni(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 32 {
            let base = blk * 18;
            let d = _mm256_set1_ps(half_at(row, base) * ascales[blk]);
            let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
            let nib = bytes_from_nibbles_32(row.as_ptr().add(base + 2));
            let qx = lookup_iq4nl(nib);
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float_vnni(qx, qy), acc);
        }
        hsum_ps(acc)
    }
    // IQ4_XS row dot: per-32-group scale dl = d*(ls-32) (ls from
    // scales_l nibbles + scales_h 2-bit fields), codebook lookup as above.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_iq4xs_avx2(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 256 {
            let base = blk * 136;
            let d = half_at(row, base);
            let sh = u16::from_le_bytes([row[base + 2], row[base + 3]]);
            for ib in 0..8usize {
                let ls = (((row[base + 4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                    | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                let dl = d * (ls - 32) as f32;
                let g = blk * 8 + ib;
                let dd = _mm256_set1_ps(dl * ascales[g]);
                let qy = _mm256_loadu_si256(aq.as_ptr().add(g * 32) as *const __m256i);
                let nib = bytes_from_nibbles_32(row.as_ptr().add(base + 8 + ib * 16));
                let qx = lookup_iq4nl(nib);
                acc = _mm256_fmadd_ps(dd, mul_sum_i8_pairs_float_avx2(qx, qy), acc);
            }
        }
        hsum_ps(acc)
    }
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub unsafe fn dot_row_iq4xs_vnni(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 256 {
            let base = blk * 136;
            let d = half_at(row, base);
            let sh = u16::from_le_bytes([row[base + 2], row[base + 3]]);
            for ib in 0..8usize {
                let ls = (((row[base + 4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                    | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                let dl = d * (ls - 32) as f32;
                let g = blk * 8 + ib;
                let dd = _mm256_set1_ps(dl * ascales[g]);
                let qy = _mm256_loadu_si256(aq.as_ptr().add(g * 32) as *const __m256i);
                let nib = bytes_from_nibbles_32(row.as_ptr().add(base + 8 + ib * 16));
                let qx = lookup_iq4nl(nib);
                acc = _mm256_fmadd_ps(dd, mul_sum_i8_pairs_float_vnni(qx, qy), acc);
            }
        }
        hsum_ps(acc)
    }
    /// Q5_K 64-group nibble vectors: qs holds 32 bytes; lo subgroup =
    /// lo nibbles of all 32 bytes, hi subgroup = hi nibbles (K-quant
    /// layout, unlike the 32-block types). Returns (lo_vec, hi_vec).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q5k_nibbles_64(qs32: *const u8) -> (__m256i, __m256i) {
        let n1 = bytes_from_nibbles_32(qs32);
        let n2 = bytes_from_nibbles_32(qs32.add(16));
        let lo = _mm256_set_m128i(_mm256_castsi256_si128(n2), _mm256_castsi256_si128(n1));
        let hi = _mm256_set_m128i(_mm256_extracti128_si256(n2, 1), _mm256_extracti128_si256(n1, 1));
        (lo, hi)
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn q5k_hi_bits<const SG: i32>(qh: __m256i) -> __m256i {
        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16::<SG>(qh), _mm256_set1_epi8(1)), 4)
    }
    // Q5_K row dot vs Q8_0 activations, q4k-algebra (dw*nib - mm with
    // per-block aq-sum correction): nibbles carry the qh high bit via an
    // epi16 shift+mask per 32-subgroup (bit sg of qh byte j for element
    // j of the subgroup — the ggml rotating-mask trick in vector form).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_q5k_avx2(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut corr = 0f32;
        let ones = _mm256_set1_epi8(1);
        for blk in 0..cols / 256 {
            let base = blk * 176;
            let d = half_at(row, base);
            let min = half_at(row, base + 2);
            let scales_b = &row[base + 4..base + 16];
            let qh = _mm256_loadu_si256(row.as_ptr().add(base + 16) as *const __m256i);
            for c in 0..4usize {
                let (lo_vec, hi_vec) = q5k_nibbles_64(row.as_ptr().add(base + 48 + c * 32));
                for half in 0..2usize {
                    let sg = 2 * c + half;
                    let (sc, m) = super::scale_min_k4(sg, scales_b);
                    let dw = d * sc as f32;
                    let mm = min * m as f32;
                    let g = blk * 8 + sg;
                    let qy = _mm256_loadu_si256(aq.as_ptr().add(g * 32) as *const __m256i);
                    let nib = if half == 0 { lo_vec } else { hi_vec };
                    let hi = match sg {
                        0 => q5k_hi_bits::<0>(qh), 1 => q5k_hi_bits::<1>(qh),
                        2 => q5k_hi_bits::<2>(qh), 3 => q5k_hi_bits::<3>(qh),
                        4 => q5k_hi_bits::<4>(qh), 5 => q5k_hi_bits::<5>(qh),
                        6 => q5k_hi_bits::<6>(qh), _ => q5k_hi_bits::<7>(qh),
                    };
                    let qx = _mm256_or_si256(nib, hi);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(ascales[g] * dw), mul_sum_i8_pairs_float_avx2(qx, qy), acc);
                    corr += ascales[g] * mm * hsum_ps(mul_sum_i8_pairs_float_avx2(qy, ones));
                }
            }
        }
        hsum_ps(acc) - corr
    }
    #[target_feature(enable = "avx2,avxvnni,fma")]
    pub unsafe fn dot_row_q5k_vnni(row: &[u8], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut corr = 0f32;
        let ones = _mm256_set1_epi8(1);
        for blk in 0..cols / 256 {
            let base = blk * 176;
            let d = half_at(row, base);
            let min = half_at(row, base + 2);
            let scales_b = &row[base + 4..base + 16];
            let qh = _mm256_loadu_si256(row.as_ptr().add(base + 16) as *const __m256i);
            for c in 0..4usize {
                let (lo_vec, hi_vec) = q5k_nibbles_64(row.as_ptr().add(base + 48 + c * 32));
                for half in 0..2usize {
                    let sg = 2 * c + half;
                    let (sc, m) = super::scale_min_k4(sg, scales_b);
                    let dw = d * sc as f32;
                    let mm = min * m as f32;
                    let g = blk * 8 + sg;
                    let qy = _mm256_loadu_si256(aq.as_ptr().add(g * 32) as *const __m256i);
                    let nib = if half == 0 { lo_vec } else { hi_vec };
                    let hi = match sg {
                        0 => q5k_hi_bits::<0>(qh), 1 => q5k_hi_bits::<1>(qh),
                        2 => q5k_hi_bits::<2>(qh), 3 => q5k_hi_bits::<3>(qh),
                        4 => q5k_hi_bits::<4>(qh), 5 => q5k_hi_bits::<5>(qh),
                        6 => q5k_hi_bits::<6>(qh), _ => q5k_hi_bits::<7>(qh),
                    };
                    let qx = _mm256_or_si256(nib, hi);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(ascales[g] * dw), mul_sum_i8_pairs_float_vnni(qx, qy), acc);
                    corr += ascales[g] * mm * hsum_ps(mul_sum_i8_pairs_float_vnni(qy, ones));
                }
            }
        }
        hsum_ps(acc) - corr
    }

    // AVX2 dequantisation (byte-identical to the scalar arms: integer
    // lookup/unpack is exact, and the final mul/sub expressions mirror
    // the scalar forms element-for-element).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_iq4nl_avx2(bytes: &[u8], out: &mut [f32]) {
        for blk in 0..out.len() / 32 {
            let base = blk * 18;
            let d = _mm256_set1_ps(half_at(bytes, base));
            let nib = bytes_from_nibbles_32(bytes.as_ptr().add(base + 2));
            let vals = lookup_iq4nl(nib);
            for sub in 0..4 {
                let v = _mm256_mul_ps(epi8s_chunk_to_ps(vals, sub), d);
                _mm256_storeu_ps(out.as_mut_ptr().add(blk * 32 + sub * 8), v);
            }
        }
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_iq4xs_avx2(bytes: &[u8], out: &mut [f32]) {
        for blk in 0..out.len() / 256 {
            let base = blk * 136;
            let d = half_at(bytes, base);
            let sh = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
            for ib in 0..8usize {
                let ls = (((bytes[base + 4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                    | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                let dl = _mm256_set1_ps(d * (ls - 32) as f32);
                let nib = bytes_from_nibbles_32(bytes.as_ptr().add(base + 8 + ib * 16));
                let vals = lookup_iq4nl(nib);
                for sub in 0..4 {
                    let v = _mm256_mul_ps(epi8s_chunk_to_ps(vals, sub), dl);
                    _mm256_storeu_ps(out.as_mut_ptr().add(blk * 256 + ib * 32 + sub * 8), v);
                }
            }
        }
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequant_q5k_avx2(bytes: &[u8], out: &mut [f32]) {
        for blk in 0..out.len() / 256 {
            let base = blk * 176;
            let d = half_at(bytes, base);
            let min = half_at(bytes, base + 2);
            let scales_b = &bytes[base + 4..base + 16];
            let qh = _mm256_loadu_si256(bytes.as_ptr().add(base + 16) as *const __m256i);
            for c in 0..4usize {
                let (lo_vec, hi_vec) = q5k_nibbles_64(bytes.as_ptr().add(base + 48 + c * 32));
                for half in 0..2usize {
                    let sg = 2 * c + half;
                    let (sc, m) = super::scale_min_k4(sg, scales_b);
                    let dw = _mm256_set1_ps(d * sc as f32);
                    let mm = _mm256_set1_ps(min * m as f32);
                    let nib = if half == 0 { lo_vec } else { hi_vec };
                    let hi = match sg {
                        0 => q5k_hi_bits::<0>(qh), 1 => q5k_hi_bits::<1>(qh),
                        2 => q5k_hi_bits::<2>(qh), 3 => q5k_hi_bits::<3>(qh),
                        4 => q5k_hi_bits::<4>(qh), 5 => q5k_hi_bits::<5>(qh),
                        6 => q5k_hi_bits::<6>(qh), _ => q5k_hi_bits::<7>(qh),
                    };
                    let full = _mm256_or_si256(nib, hi);
                    for sub in 0..4 {
                        let v = _mm256_sub_ps(_mm256_mul_ps(epi8_chunk_to_ps(full, sub, 0), dw), mm);
                        _mm256_storeu_ps(out.as_mut_ptr().add(blk * 256 + sg * 32 + sub * 8), v);
                    }
                }
            }
        }
    }

    macro_rules! dot_tile_row {
        ($name:ident, $mul:ident, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub unsafe fn $name(tile: &[i8], scales: &[f32], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
                let mut acc = _mm256_setzero_ps();
                for blk in 0..cols / 32 {
                    let d = _mm256_set1_ps(scales[blk] * ascales[blk]);
                    let qx = _mm256_loadu_si256(tile.as_ptr().add(blk * 32) as *const __m256i);
                    let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
                    acc = _mm256_fmadd_ps(d, $mul(qx, qy), acc);
                }
                hsum_ps(acc)
            }
        };
    }
    dot_tile_row!(dot_tile_row_avx2, mul_sum_i8_pairs_float_avx2, "avx2,fma");
    dot_tile_row!(dot_tile_row_vnni, mul_sum_i8_pairs_float_vnni, "avx2,avxvnni,fma");

    macro_rules! dot_tile_q6k {
        ($name:ident, $mul:ident, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub unsafe fn $name(tile: &[i8], scales: &[f32], aq: &[i8], ascales: &[f32], cols: usize) -> f32 {
                let mut acc = _mm256_setzero_ps();
                for blk in 0..cols / 32 {
                    let d = _mm256_set1_ps(ascales[blk]);
                    let sv = _mm256_set_ps(scales[blk * 2 + 1], scales[blk * 2 + 1],
                                           scales[blk * 2 + 1], scales[blk * 2 + 1],
                                           scales[blk * 2], scales[blk * 2],
                                           scales[blk * 2], scales[blk * 2]);
                    let qx = _mm256_loadu_si256(tile.as_ptr().add(blk * 32) as *const __m256i);
                    let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
                    let q = _mm256_mul_ps(sv, $mul(qx, qy));
                    acc = _mm256_fmadd_ps(d, q, acc);
                }
                hsum_ps(acc)
            }
        };
    }
    dot_tile_q6k!(dot_tile_q6k_avx2, mul_sum_i8_pairs_float_avx2, "avx2,fma");
    dot_tile_q6k!(dot_tile_q6k_vnni, mul_sum_i8_pairs_float_vnni, "avx2,avxvnni,fma");

    // Q4_K tile dot: value = dw*nibble - mm per 32-group, so per block
    // ascales*(dw*dot(nibbles,aq) - mm*sum(aq)). Same identity as ggml's
    // x86 q4_K dot (bsums correction); derived from dequant_q4_k.
    macro_rules! dot_tile_q4k {
        ($name:ident, $mul:ident, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub unsafe fn $name(tile: &[i8], scales: &[f32], mins: &[f32], aq: &[i8],
                                ascales: &[f32], bsums: &[f32], cols: usize) -> f32 {
                let mut acc = _mm256_setzero_ps();
                // Correction mm*sum(aq) is a per-block scalar: accumulate it
                // outside the lane vector (broadcasting it into lanes would
                // count it 8x after hsum).
                let mut corr = 0f32;
                for blk in 0..cols / 32 {
                    let qx = _mm256_loadu_si256(tile.as_ptr().add(blk * 32) as *const __m256i);
                    let qy = _mm256_loadu_si256(aq.as_ptr().add(blk * 32) as *const __m256i);
                    acc = _mm256_fmadd_ps(
                        _mm256_set1_ps(ascales[blk] * scales[blk]), $mul(qx, qy), acc);
                    corr += ascales[blk] * mins[blk] * bsums[blk];
                }
                hsum_ps(acc) - corr
            }
        };
    }
    dot_tile_q4k!(dot_tile_q4k_avx2, mul_sum_i8_pairs_float_avx2, "avx2,fma");
    dot_tile_q4k!(dot_tile_q4k_vnni, mul_sum_i8_pairs_float_vnni, "avx2,avxvnni,fma");

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn epi8_chunk_to_ps(v: __m256i, chunk: usize, offset: i32) -> __m256 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let src = match chunk {
            0 => lo,                    // bytes 0..8
            1 => _mm_srli_si128(lo, 8), // bytes 8..16
            2 => hi,                    // bytes 16..24
            _ => _mm_srli_si128(hi, 8), // bytes 24..32
        };
        let e = _mm256_cvtepu8_epi32(src);
        _mm256_cvtepi32_ps(_mm256_sub_epi32(e, _mm256_set1_epi32(offset)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_q6k_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 256 {
            let base = blk * 210;
            let d = half_at(row, base + 208);
            for chunk in 0..2 {
                let ql = row.as_ptr().add(base + chunk * 64);
                let qh = row.as_ptr().add(base + 128 + chunk * 32);
                let q4bits1 = _mm256_loadu_si256(ql as *const __m256i);
                let q4bits2 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
                let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
                let m3 = _mm256_set1_epi8(3);
                let m15 = _mm256_set1_epi8(15);
                let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m3), 4);
                let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(12)), 2);
                let q4h_2 = _mm256_and_si256(q4bits_h, _mm256_set1_epi8(48));
                let q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bits_h, _mm256_set1_epi8(-64)), 2);
                let segs = [
                    _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0),
                    _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3),
                ];
                for seg in 0..4 {
                    for sub in 0..4 {
                        let elem = blk * 256 + chunk * 128 + seg * 32 + sub * 8;
                        let sidx = chunk * 8 + seg * 2 + sub / 2;
                        let scale = d * row[base + 192 + sidx] as i8 as f32;
                        let val = epi8_chunk_to_ps(segs[seg], sub, 32);
                        let act = _mm256_loadu_ps(x.as_ptr().add(elem));
                        acc = _mm256_fmadd_ps(act, _mm256_mul_ps(val, _mm256_set1_ps(scale)), acc);
                    }
                }
            }
        }
        hsum_ps(acc)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_row_q4k_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for blk in 0..cols / 256 {
            let base = blk * 144;
            let d = half_at(row, base);
            let min = half_at(row, base + 2);
            let scales = &row[base + 4..base + 16];
            let mut is = 0usize;
            for g in 0..4 {
                let (sc1, m1) = super::scale_min_k4(is, scales);
                let (sc2, m2) = super::scale_min_k4(is + 1, scales);
                let (d1, mm1) = (d * sc1 as f32, min * m1 as f32);
                let (d2, mm2) = (d * sc2 as f32, min * m2 as f32);
                let qv = _mm256_loadu_si256(row.as_ptr().add(base + 16 + g * 32) as *const __m256i);
                let low = _mm256_and_si256(qv, _mm256_set1_epi8(15));
                let high = _mm256_and_si256(_mm256_srli_epi16(qv, 4), _mm256_set1_epi8(15));
                let y = blk * 256 + g * 64;
                for sub in 0..4 {
                    let v = epi8_chunk_to_ps(low, sub, 0);
                    let deq = _mm256_sub_ps(_mm256_mul_ps(v, _mm256_set1_ps(d1)), _mm256_set1_ps(mm1));
                    let act = _mm256_loadu_ps(x.as_ptr().add(y + sub * 8));
                    acc = _mm256_fmadd_ps(act, deq, acc);
                    let v = epi8_chunk_to_ps(high, sub, 0);
                    let deq = _mm256_sub_ps(_mm256_mul_ps(v, _mm256_set1_ps(d2)), _mm256_set1_ps(mm2));
                    let act = _mm256_loadu_ps(x.as_ptr().add(y + 32 + sub * 8));
                    acc = _mm256_fmadd_ps(act, deq, acc);
                }
                is += 2;
            }
        }
        hsum_ps(acc)
    }
}

use crate::pool::Job;

/// y[row] = dot(W[row, :], x) for every row. `weight` is the raw tensor
/// bytes (row-major, GGUF ne[0] contiguous). No allocation.
/// Large matvecs fan out over the persistent P-core pool; small ones
/// (bias-sized, per-head) stay on the calling thread.
pub fn matvec(ty: u32, weight: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32],
              ws: &mut Workspace)
    -> Result<(), &'static str>
{
    let n = crate::pool::decode_threads();
    if n > 1 && rows >= n && (rows as u64) * (cols as u64) >= 1 << 16 {
        let per = rows.div_ceil(n);
        let (_, bb, _) = crate::gguf::type_block(ty).ok_or(ERR)?;
        let row_bytes = cols / crate::gguf::type_block(ty).ok_or(ERR)?.0 as usize * bb as usize;
        let wbase = weight.as_ptr() as usize;
        let xbase = x.as_ptr() as usize;
        let mut jobs = Vec::with_capacity(n);
        {
            let mut offset = 0usize;
            for ychunk in y.chunks_mut(per) {
                jobs.push(Job::MatVec {
                    ty, weight: wbase + offset * row_bytes,
                    wlen: ychunk.len() * row_bytes, rows: ychunk.len(), cols,
                    x: xbase, y: ychunk.as_mut_ptr() as usize,
                });
                offset += ychunk.len();
            }
        }
        return crate::pool::pool().submit(&jobs);
    }
    matvec_scalar(ty, weight, rows, cols, x, y, ws)
}

pub(crate) fn matvec_scalar(ty: u32, weight: &[u8], rows: usize, cols: usize, x: &[f32], y: &mut [f32],
              ws: &mut Workspace)
    -> Result<(), &'static str>
{
    if x.len() != cols || y.len() != rows { return Err("matvec shape mismatch"); }
    let (_, block_bytes, _) = crate::gguf::type_block(ty).ok_or(ERR)?;
    let row_bytes = cols / crate::gguf::type_block(ty).unwrap().0 as usize * block_bytes as usize;
    // K-type AVX2 dequant-FMA path (against f32 activations).
    #[cfg(target_arch = "x86_64")]
    if matches!(ty, 12 | 14) && cols % 256 == 0 && isa_level() != Isa::Scalar {
        for r in 0..rows {
            let row = &weight[r * row_bytes..(r + 1) * row_bytes];
            y[r] = unsafe {
                if ty == 14 { avx::dot_row_q6k_avx2(row, x, cols) }
                else { avx::dot_row_q4k_avx2(row, x, cols) }
            };
        }
        return Ok(());
    }
    // Fast integer-dot path: quantise activations to Q8_0 once, then per-row
    // AVX2 (maddubs) or AVX-VNNI (vpdpbusd) dot against packed weights.
    #[cfg(target_arch = "x86_64")]
    if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 && isa_level() != Isa::Scalar {
        ws.quantize_activation(x)?;
        for r in 0..rows {
            let row = &weight[r * row_bytes..(r + 1) * row_bytes];
            y[r] = unsafe { match (ty, isa_level()) {
                (8, Isa::AvxVnni) => avx::dot_row_vnni::<8>(row, &ws.aq, &ws.ascales, cols),
                (6, Isa::AvxVnni) => avx::dot_row_vnni::<6>(row, &ws.aq, &ws.ascales, cols),
                (_, Isa::AvxVnni) => avx::dot_row_vnni::<2>(row, &ws.aq, &ws.ascales, cols),
                (8, _) => avx::dot_row_avx2::<8>(row, &ws.aq, &ws.ascales, cols),
                (6, _) => avx::dot_row_avx2::<6>(row, &ws.aq, &ws.ascales, cols),
                _ => avx::dot_row_avx2::<2>(row, &ws.aq, &ws.ascales, cols),
            }};
        }
        return Ok(());
    }
    // IQ4_NL/IQ4_XS/Q5_K integer-dot path (AVX2 maddubs / AVX-VNNI):
    // activations quantised once like the 8|6|2 path; weights unpacked
    // on the fly (pshufb codebook lookup for IQ4, dw/mm correction for
    // Q5_K). Falls back to the scalar dequant loop below when cols are
    // not block-aligned or exceed the activation-scratch bound.
    #[cfg(target_arch = "x86_64")]
    if matches!(ty, 13 | 20 | 23) && cols % 32 == 0 && cols <= 8192 && isa_level() != Isa::Scalar
        && (ty == 20 || cols % 256 == 0) {
        ws.quantize_activation(x)?;
        for r in 0..rows {
            let row = &weight[r * row_bytes..(r + 1) * row_bytes];
            y[r] = unsafe { match (ty, isa_level()) {
                (13, Isa::AvxVnni) => avx::dot_row_q5k_vnni(row, &ws.aq, &ws.ascales, cols),
                (13, _) => avx::dot_row_q5k_avx2(row, &ws.aq, &ws.ascales, cols),
                (20, Isa::AvxVnni) => avx::dot_row_iq4nl_vnni(row, &ws.aq, &ws.ascales, cols),
                (20, _) => avx::dot_row_iq4nl_avx2(row, &ws.aq, &ws.ascales, cols),
                (_, Isa::AvxVnni) => avx::dot_row_iq4xs_vnni(row, &ws.aq, &ws.ascales, cols),
                _ => avx::dot_row_iq4xs_avx2(row, &ws.aq, &ws.ascales, cols),
            }};
        }
        return Ok(());
    }
    let acc_row = &mut ws.scratch;
    for r in 0..rows {
        let row = &weight[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0f32;
        for (ci, chunk) in x.chunks(256).enumerate() {
            let (_, bb, _) = crate::gguf::type_block(ty).unwrap();
            let per = crate::gguf::type_block(ty).unwrap().0 as usize;
            let byte_off = ci * 256 / per * bb as usize;
            if chunk.len() == 256 || ty == 0 || ty == 1 || ty == 30 || ty == 8 || ty == 2 || ty == 3 || ty == 6 || ty == 7 {
                dequant_row(ty, &row[byte_off..], &mut acc_row[..chunk.len()])?;
                for j in 0..chunk.len() { acc += acc_row[j] * chunk[j]; }
            } else {
                // Tail < 256 for K-types (block=256): handled by caller shapes
                // (cols are multiples of 256 for q4_k/q6_k tensors in practice).
                return Err("matvec tail unsupported for K-types");
            }
        }
        y[r] = acc;
    }
    Ok(())
}

/// Batched GEMM for prefill: Y[t, r] = dot(W[r, :], X[t, :]) with X/Y in
/// token-major layout ([t][cols] / [t][rows]). Weights are read/dequantised
/// once per row and reused across all T tokens (vs T matvec passes).
pub fn matmat(ty: u32, weight: &[u8], rows: usize, cols: usize, x: &[f32], t_count: usize,
              y: &mut [f32], ws: &mut Workspace) -> Result<(), &'static str> {
    if x.len() != t_count * cols || y.len() != t_count * rows { return Err("matmat shape mismatch"); }
    if t_count == 0 { return Ok(()); }
    let n = crate::pool::prefill_threads();
    let work = (rows as u64) * (cols as u64) * (t_count as u64);
    if n > 1 && rows >= n && work >= 1 << 19 {
        // Row-split across threads. Y is token-major, so thread row-ranges
        // write disjoint elements y[t*rows + r]; each thread writes through
        // the raw pointer only to its own r range (no overlapping writes).
        let per = rows.div_ceil(n);
        let mut jobs = Vec::with_capacity(n);
        for ci in 0..n {
            let start = ci * per;
            if start >= rows { break; }
            jobs.push(Job::MatMat {
                ty, weight: weight.as_ptr() as usize, rows, cols,
                x: x.as_ptr() as usize, t: t_count, y: y.as_mut_ptr() as usize,
                row_start: start, row_count: per.min(rows - start),
            });
        }
        return crate::pool::pool().submit(&jobs);
    }
    matmat_inner(ty, weight.as_ptr(), rows, cols, x.as_ptr(), t_count, y.as_mut_ptr(), ws, 0, rows)
}

/// Sequential-accumulation GEMM row range (A3 item 12): dequantize each
/// weight row once, then per token accumulate strictly sequentially over
/// columns — the exact order of gemma4's former scoped-thread
/// `run_range_on`, so results are bitwise identical regardless of which
/// physical rows a worker takes. Uses the caller/worker Workspace scratch.
#[allow(clippy::too_many_arguments)]
pub fn matmat_seq_range(ty: u32, weight: *const u8, cols: usize, row_bytes: usize,
                        x: *const f32, t_count: usize, rows: usize, dst: *mut f32,
                        ws: &mut Workspace, row_start: usize, row_count: usize)
    -> Result<(), &'static str> {
    ws.deq.resize(cols, 0.0);
    let x_all: &[f32] = unsafe { std::slice::from_raw_parts(x, t_count * cols) };
    let dst_all: &mut [f32] = unsafe { std::slice::from_raw_parts_mut(dst, t_count * rows) };
    for r in row_start..row_start + row_count {
        let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
        dequant_row(ty, row, &mut ws.deq)?;
        for tok in 0..t_count {
            let xs = &x_all[tok * cols..(tok + 1) * cols];
            let mut acc = 0f32;
            for j in 0..cols { acc += ws.deq[j] * xs[j]; }
            dst_all[tok * rows + r] = acc;
        }
    }
    Ok(())
}

/// Pool-submitted wrapper for `matmat_seq_range` (A3 item 12): row-split
/// across the pinned prefill pool instead of per-call scoped-thread
/// spawns. Same shape/work thresholds as `matmat`'s pool path and
/// gemma4's former scoped path (work >= 2^20), so scheduling changes
/// only in thread placement/reuse, never in arithmetic order.
pub fn matmat_seq_rows_pool(ty: u32, weight: &[u8], cols: usize, rows: usize,
                            x: &[f32], t_count: usize, y: &mut [f32], ws: &mut Workspace)
    -> Result<(), &'static str> {
    if x.len() != t_count * cols || y.len() != t_count * rows { return Err("matmat_seq shape mismatch"); }
    if t_count == 0 { return Ok(()); }
    let (_, bb, _) = crate::gguf::type_block(ty).ok_or(ERR)?;
    let row_bytes = cols / crate::gguf::type_block(ty).unwrap().0 as usize * bb as usize;
    let n = crate::pool::prefill_threads();
    let work = (rows as u64) * (cols as u64) * (t_count as u64);
    if n > 1 && rows >= n && work >= (1 << 20) {
        let per = rows.div_ceil(n);
        let mut jobs = Vec::with_capacity(n);
        for ci in 0..n {
            let start = ci * per;
            if start >= rows { break; }
            jobs.push(crate::pool::Job::SeqRows {
                ty, weight: weight.as_ptr() as usize, cols, row_bytes,
                x: x.as_ptr() as usize, t: t_count, rows, y: y.as_mut_ptr() as usize,
                row_start: start, row_count: per.min(rows - start),
            });
        }
        return crate::pool::pool().submit(&jobs);
    }
    matmat_seq_range(ty, weight.as_ptr(), cols, row_bytes, x.as_ptr(), t_count, rows,
                     y.as_mut_ptr(), ws, 0, rows)
}

#[allow(clippy::too_many_arguments)]
/// Unpack one packed row to signed i8 values (tile materialisation).
/// Scales are PER BLOCK for q8/q5/q4 (each 32-block has its own f16 d) —
/// written to `scales` (cols/32 entries).
fn unpack_row_i8(ty: u32, row: &[u8], cols: usize, out: &mut [i8], scales: &mut [f32]) -> Result<(), &'static str> {
    match ty {
        8 => {
            for blk in 0..cols / 32 {
                scales[blk] = half_at(row, blk * 34);
                out[blk * 32..(blk + 1) * 32].copy_from_slice(
                    unsafe { std::slice::from_raw_parts(row.as_ptr().add(blk * 34 + 2) as *const i8, 32) });
            }
            Ok(())
        }
        6 => {
            for blk in 0..cols / 32 {
                let base = blk * 22;
                scales[blk] = half_at(row, base);
                let qh = u32::from_le_bytes(row[base + 2..base + 6].try_into().unwrap());
                for j in 0..16 {
                    let q = row[base + 6 + j] as u32;
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4; // bit i -> element i (gguf-py packbits/quantize layout; ggml scalar dequantize's j+12 is inconsistent with its own quantize)
                    out[blk * 32 + j] = (((q & 0x0f) | xh0) as i32 - 16) as i8;
                    out[blk * 32 + j + 16] = ((((q >> 4) | xh1) as i32) - 16) as i8;
                }
            }
            Ok(())
        }
        2 => {
            for blk in 0..cols / 32 {
                let base = blk * 18;
                scales[blk] = half_at(row, base);
                for j in 0..16 {
                    let q = row[base + 2 + j];
                    out[blk * 32 + j] = (q & 0x0f) as i8 - 8;
                    out[blk * 32 + j + 16] = (q >> 4) as i8 - 8;
                }
            }
            Ok(())
        }
        _ => Err("unpack_row_i8: unsupported type"),
    }
}

/// Unpack a Q6_K row to signed i8 values; per-16 scales (incl. block d)
/// written to `scales` (cols/16 entries). Formula mirrors dequant_q6_k.
fn unpack_q6k_row(row: &[u8], cols: usize, out: &mut [i8], scales: &mut [f32]) {
    for blk in 0..cols / 256 {
        let base = blk * 210;
        let d = half_at(row, base + 208);
        let ql = &row[base..base + 128];
        let qh = &row[base + 128..base + 192];
        let sc = &row[base + 192..base + 208];
        for g in 0..16 { scales[blk * 16 + g] = d * sc[g] as i8 as f32; }
        for half in 0..2 {
            for l in 0..32 {
                let i = half * 64 + l;
                let h = half * 32 + l;
                let y = blk * 256 + half * 128 + l;
                out[y] = (((ql[i] & 0xf) | (((qh[h] >> 0) & 3) << 4)) as i32 - 32) as i8;
                out[y + 32] = (((ql[i + 32] & 0xf) | (((qh[h] >> 2) & 3) << 4)) as i32 - 32) as i8;
                out[y + 64] = (((ql[i] >> 4) | (((qh[h] >> 4) & 3) << 4)) as i32 - 32) as i8;
                out[y + 96] = (((ql[i + 32] >> 4) | (((qh[h] >> 6) & 3) << 4)) as i32 - 32) as i8;
            }
        }
    }
}

/// Unpack a Q4_K row to unsigned nibbles as i8 (0..15, positive epi8 for the
/// sign-trick mul_sum); per-32-group dw (= d*sc) to `scales` and mm
/// (= dmin*m) to `mins`, each cols/32 entries. Element order mirrors
/// dequant_q4_k: group g covers elems [32g, 32g+32), low nibbles first.
fn unpack_q4k_row(row: &[u8], cols: usize, out: &mut [i8], scales: &mut [f32], mins: &mut [f32]) {
    for blk in 0..cols / 256 {
        let base = blk * 144;
        let d = half_at(row, base);
        let dmin = half_at(row, base + 2);
        let scb = &row[base + 4..base + 16];
        let qs = &row[base + 16..base + 144];
        let mut is = 0usize;
        for it in 0..4 {
            for half in 0..2 {
                let (sc, m) = scale_min_k4(is, scb);
                is += 1;
                let g = blk * 8 + it * 2 + half;
                scales[g] = d * sc as f32;
                mins[g] = dmin * m as f32;
                let qoff = it * 32;
                let y = blk * 256 + it * 64 + half * 32;
                for l in 0..32 {
                    out[y + l] = if half == 0 { qs[qoff + l] & 0xF } else { qs[qoff + l] >> 4 } as i8;
                }
            }
        }
    }
}

/// Unpack an IQ4_NL row to signed codebook values (i8) + per-32 scales
/// (tile materialisation for the integer-tile matmat path; values are the
/// exact IQ4NL_VALUES entries, dot mirrors ggml vec_dot_iq4_nl).
fn unpack_iq4nl_row(row: &[u8], cols: usize, out: &mut [i8], scales: &mut [f32]) {
    for blk in 0..cols / 32 {
        let base = blk * 18;
        scales[blk] = half_at(row, base);
        for j in 0..16 {
            let q = row[base + 2 + j];
            out[blk * 32 + j] = IQ4NL_VALUES[(q & 0x0f) as usize] as i8;
            out[blk * 32 + 16 + j] = IQ4NL_VALUES[(q >> 4) as usize] as i8;
        }
    }
}

/// Unpack an IQ4_XS row likewise (per-32 sub-block scales dl = d*(ls-32)).
fn unpack_iq4xs_row(row: &[u8], cols: usize, out: &mut [i8], scales: &mut [f32]) {
    for blk in 0..cols / 256 {
        let base = blk * 136;
        let d = half_at(row, base);
        let sh = u16::from_le_bytes([row[base + 2], row[base + 3]]);
        for ib in 0..8usize {
            let ls = (((row[base + 4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                | ((((sh >> (2 * ib)) & 3) << 4) as i32);
            scales[blk * 8 + ib] = d * (ls - 32) as f32;
            for j in 0..16 {
                let q = row[base + 8 + ib * 16 + j];
                out[blk * 256 + ib * 32 + j] = IQ4NL_VALUES[(q & 0x0f) as usize] as i8;
                out[blk * 256 + ib * 32 + 16 + j] = IQ4NL_VALUES[(q >> 4) as usize] as i8;
            }
        }
    }
}

/// Unpack a Q5_K row to unsigned nibbles (0..31, incl. qh high bit) as i8
/// + per-32 dw/mm (tile materialisation; mirrors unpack_q4k_row layout so
/// the q4k tile dot with bsums correction applies unchanged).
fn unpack_q5k_row(row: &[u8], cols: usize, out: &mut [i8], scales: &mut [f32], mins: &mut [f32]) {
    for blk in 0..cols / 256 {
        let base = blk * 176;
        let d = half_at(row, base);
        let dmin = half_at(row, base + 2);
        let scb = &row[base + 4..base + 16];
        let qh = &row[base + 16..base + 48];
        let qs = &row[base + 48..base + 176];
        for sg in 0..8usize {
            let (sc, m) = scale_min_k4(sg, scb);
            let g = blk * 8 + sg;
            scales[g] = d * sc as f32;
            mins[g] = dmin * m as f32;
            let qoff = (sg / 2) * 32;
            let y = blk * 256 + sg * 32;
            for l in 0..32 {
                // 64-group layout: subgroup elements take the lo (even sg)
                // or hi (odd sg) nibble of 32 consecutive qs bytes.
                let nib = if sg % 2 == 0 { qs[qoff + l] & 0x0f } else { qs[qoff + l] >> 4 };
                let hi = if (qh[l] >> sg) & 1 == 1 { 16 } else { 0 };
                out[y + l] = (nib + hi) as i8;
            }
        }
    }
}

fn dot_deq(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if isa_level() != Isa::Scalar {
        return unsafe { avx::dot_f32_avx2(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut a0 = 0.0f32; let mut a1 = 0.0f32; let mut a2 = 0.0f32; let mut a3 = 0.0f32;
        let n = a.len() / 4 * 4;
        for i in (0..n).step_by(4) {
            a0 += a[i] * b[i]; a1 += a[i + 1] * b[i + 1];
            a2 += a[i + 2] * b[i + 2]; a3 += a[i + 3] * b[i + 3];
        }
        let mut s = (a0 + a1) + (a2 + a3);
        for i in n..a.len() { s += a[i] * b[i]; }
        s
    }
}

pub(crate) fn matmat_inner(ty: u32, weight: *const u8, rows: usize, cols: usize, x: *const f32,
                t_count: usize, y: *mut f32, ws: &mut Workspace, row_start: usize, row_count: usize)
    -> Result<(), &'static str> {
    let x_all: &[f32] = unsafe { std::slice::from_raw_parts(x, t_count * cols) };
    let (_, block_bytes, _) = crate::gguf::type_block(ty).ok_or(ERR)?;
    let row_bytes = cols / crate::gguf::type_block(ty).unwrap().0 as usize * block_bytes as usize;
    // Tiled GEMM for long prompts: dequantise a 32-row weight tile ONCE and
    // FMA it against every token from cache. Per-token unpack (shuffle-port
    // bound) is amortised over all T tokens instead of paid per token.
    // Small-T (MTP verify rounds, T=2..7): the Q4_K/Q6_K/q8_0 integer-tile
    // paths also run here — measured they beat the generic small paths at
    // T=2..7 (2048x2048 bench: Q4_K T7 0.97->0.54ms, Q6_K T7 0.90->0.54,
    // q8_0 T7 0.78->0.33; Q5_0/Q4_0 tiled measured WORSE at small T — their
    // scalar unpack is not amortized — so they stay on the direct path).
    // R2 re-test (2026-12-30, finalpass-perf/R2-REPORT): Q5_0/Q4_0 tile
    // inclusion measured slower-or-equal at every T=2..7 cell in
    // interleaved bench pairs (scalar unpack_row_i8 not amortized);
    // rejection re-confirmed with fresh numbers, direct path kept.
    if t_count >= 8 || (t_count >= 2 && matches!(ty, 12 | 14 | 8)) {
        // Q6_K integer-tile path: unpack rows to i8 + per-16 scales once.
        #[cfg(target_arch = "x86_64")]
        if ty == 14 && cols % 256 == 0 && cols <= 8192 && isa_level() != Isa::Scalar {
            let nb = cols / 32;
            ws.aq_all.resize(t_count * cols, 0);
            ws.ascales_all.resize(t_count * nb, 0.0);
            for t in 0..t_count {
                ws.quantize_activation(&x_all[t * cols..(t + 1) * cols])?;
                ws.aq_all[t * cols..(t + 1) * cols].copy_from_slice(&ws.aq[..cols]);
                ws.ascales_all[t * nb..(t + 1) * nb].copy_from_slice(&ws.ascales[..nb]);
            }
            const TILE_ROWS: usize = 32;
            ws.tile_i8.resize(TILE_ROWS * cols, 0);
            ws.tile_scales.resize(TILE_ROWS * (cols / 16), 0.0);
            let mut rb = row_start;
            while rb < row_start + row_count {
                let tile_rows = TILE_ROWS.min(row_start + row_count - rb);
                for r in rb..rb + tile_rows {
                    let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
                    unpack_q6k_row(row, cols,
                        &mut ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols],
                        &mut ws.tile_scales[(r - rb) * (cols / 16)..(r - rb + 1) * (cols / 16)]);
                }
                for t in 0..t_count {
                    let aq = &ws.aq_all[t * cols..(t + 1) * cols];
                    let asc = &ws.ascales_all[t * nb..(t + 1) * nb];
                    for r in rb..rb + tile_rows {
                        let tile = &ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols];
                        let sc = &ws.tile_scales[(r - rb) * (cols / 16)..(r - rb + 1) * (cols / 16)];
                        let acc = unsafe {
                            if isa_level() == Isa::AvxVnni {
                                avx::dot_tile_q6k_vnni(tile, sc, aq, asc, cols)
                            } else {
                                avx::dot_tile_q6k_avx2(tile, sc, aq, asc, cols)
                            }
                        };
                        unsafe { y.add(t * rows + r).write(acc); }
                    }
                }
                rb += tile_rows;
            }
            return Ok(());
        }
        // Q4_K integer-tile path: unpack tile rows to nibbles once; per-group
        // dw/mm correction via precomputed per-token block sums of aq codes.
        #[cfg(target_arch = "x86_64")]
        if matches!(ty, 12 | 13) && cols % 256 == 0 && cols <= 8192 && isa_level() != Isa::Scalar {
            let nb = cols / 32;
            ws.aq_all.resize(t_count * cols, 0);
            ws.ascales_all.resize(t_count * nb, 0.0);
            ws.block_sums.resize(t_count * nb, 0.0);
            for t in 0..t_count {
                ws.quantize_activation(&x_all[t * cols..(t + 1) * cols])?;
                ws.aq_all[t * cols..(t + 1) * cols].copy_from_slice(&ws.aq[..cols]);
                ws.ascales_all[t * nb..(t + 1) * nb].copy_from_slice(&ws.ascales[..nb]);
                for blk in 0..nb {
                    ws.block_sums[t * nb + blk] =
                        ws.aq_all[t * cols + blk * 32..t * cols + (blk + 1) * 32]
                            .iter().map(|&v| v as i32).sum::<i32>() as f32;
                }
            }
            const TILE_ROWS: usize = 32;
            ws.tile_i8.resize(TILE_ROWS * cols, 0);
            ws.tile_scales.resize(TILE_ROWS * nb, 0.0);
            ws.tile_mins.resize(TILE_ROWS * nb, 0.0);
            let mut rb = row_start;
            while rb < row_start + row_count {
                let tile_rows = TILE_ROWS.min(row_start + row_count - rb);
                for r in rb..rb + tile_rows {
                    let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
                    if ty == 13 {
                        unpack_q5k_row(row, cols,
                            &mut ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols],
                            &mut ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb],
                            &mut ws.tile_mins[(r - rb) * nb..(r - rb + 1) * nb]);
                    } else {
                        unpack_q4k_row(row, cols,
                            &mut ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols],
                            &mut ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb],
                            &mut ws.tile_mins[(r - rb) * nb..(r - rb + 1) * nb]);
                    }
                }
                for t in 0..t_count {
                    let aq = &ws.aq_all[t * cols..(t + 1) * cols];
                    let asc = &ws.ascales_all[t * nb..(t + 1) * nb];
                    let bs = &ws.block_sums[t * nb..(t + 1) * nb];
                    for r in rb..rb + tile_rows {
                        let tile = &ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols];
                        let sc = &ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb];
                        let mn = &ws.tile_mins[(r - rb) * nb..(r - rb + 1) * nb];
                        let acc = unsafe {
                            if isa_level() == Isa::AvxVnni {
                                avx::dot_tile_q4k_vnni(tile, sc, mn, aq, asc, bs, cols)
                            } else {
                                avx::dot_tile_q4k_avx2(tile, sc, mn, aq, asc, bs, cols)
                            }
                        };
                        unsafe { y.add(t * rows + r).write(acc); }
                    }
                }
                rb += tile_rows;
            }
            return Ok(());
        }
        // Integer-tile path for q8_0/q5_0/q4_0 on AVX2/VNNI: unpack tile rows
        // to i8 once, VNNI-dot per token (32 elems/instr vs FMA's 8).
        #[cfg(target_arch = "x86_64")]
        if matches!(ty, 8 | 6 | 2 | 20 | 23) && cols % 32 == 0 && cols <= 8192 && isa_level() != Isa::Scalar {
            let nb = cols / 32;
            ws.aq_all.resize(t_count * cols, 0);
            ws.ascales_all.resize(t_count * nb, 0.0);
            for t in 0..t_count {
                ws.quantize_activation(&x_all[t * cols..(t + 1) * cols])?;
                ws.aq_all[t * cols..(t + 1) * cols].copy_from_slice(&ws.aq[..cols]);
                ws.ascales_all[t * nb..(t + 1) * nb].copy_from_slice(&ws.ascales[..nb]);
            }
            const TILE_ROWS: usize = 32;
            ws.tile_i8.resize(TILE_ROWS * cols, 0);
            ws.tile_scales.resize(TILE_ROWS * nb, 0.0);
            let mut rb = row_start;
            while rb < row_start + row_count {
                let tile_rows = TILE_ROWS.min(row_start + row_count - rb);
                for r in rb..rb + tile_rows {
                    let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
                    match ty {
                        20 => unpack_iq4nl_row(row, cols,
                            &mut ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols],
                            &mut ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb]),
                        23 => unpack_iq4xs_row(row, cols,
                            &mut ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols],
                            &mut ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb]),
                        _ => unpack_row_i8(ty, row, cols,
                            &mut ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols],
                            &mut ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb])?,
                    }
                }
                for t in 0..t_count {
                    let aq = &ws.aq_all[t * cols..(t + 1) * cols];
                    let asc = &ws.ascales_all[t * nb..(t + 1) * nb];
                    for r in rb..rb + tile_rows {
                        let tile = &ws.tile_i8[(r - rb) * cols..(r - rb + 1) * cols];
                        let sc = &ws.tile_scales[(r - rb) * nb..(r - rb + 1) * nb];
                        let acc = unsafe {
                            if isa_level() == Isa::AvxVnni {
                                avx::dot_tile_row_vnni(tile, sc, aq, asc, cols)
                            } else {
                                avx::dot_tile_row_avx2(tile, sc, aq, asc, cols)
                            }
                        };
                        unsafe { y.add(t * rows + r).write(acc); }
                    }
                }
                rb += tile_rows;
            }
            return Ok(());
        }
        const TILE_ROWS: usize = 32;
        ws.deq.resize(TILE_ROWS * cols, 0.0);
        let mut rb = row_start;
        while rb < row_start + row_count {
            let tile_rows = TILE_ROWS.min(row_start + row_count - rb);
            for r in rb..rb + tile_rows {
                let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
                dequant_row(ty, row, &mut ws.deq[(r - rb) * cols..(r - rb + 1) * cols])?;
            }
            for t in 0..t_count {
                let xs = &x_all[t * cols..(t + 1) * cols];
                for r in rb..rb + tile_rows {
                    let acc = dot_deq(&ws.deq[(r - rb) * cols..(r - rb + 1) * cols], xs);
                    unsafe { y.add(t * rows + r).write(acc); }
                }
            }
            rb += tile_rows;
        }
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(ty, 8 | 6 | 2) && cols % 32 == 0 && cols <= 8192 && isa_level() != Isa::Scalar {
        let nb = cols / 32;
        ws.aq_all.resize(t_count * cols, 0);
        ws.ascales_all.resize(t_count * nb, 0.0);
        for t in 0..t_count {
            ws.quantize_activation(&x_all[t * cols..(t + 1) * cols])?;
            ws.aq_all[t * cols..(t + 1) * cols].copy_from_slice(&ws.aq[..cols]);
            ws.ascales_all[t * nb..(t + 1) * nb].copy_from_slice(&ws.ascales[..nb]);
        }
        for r in row_start..row_start + row_count {
            let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
            for t in 0..t_count {
                let v = unsafe { match (ty, isa_level()) {
                    (8, Isa::AvxVnni) => avx::dot_row_vnni::<8>(row, &ws.aq_all[t * cols..(t + 1) * cols], &ws.ascales_all[t * nb..(t + 1) * nb], cols),
                    (6, Isa::AvxVnni) => avx::dot_row_vnni::<6>(row, &ws.aq_all[t * cols..(t + 1) * cols], &ws.ascales_all[t * nb..(t + 1) * nb], cols),
                    (_, Isa::AvxVnni) => avx::dot_row_vnni::<2>(row, &ws.aq_all[t * cols..(t + 1) * cols], &ws.ascales_all[t * nb..(t + 1) * nb], cols),
                    (8, _) => avx::dot_row_avx2::<8>(row, &ws.aq_all[t * cols..(t + 1) * cols], &ws.ascales_all[t * nb..(t + 1) * nb], cols),
                    (6, _) => avx::dot_row_avx2::<6>(row, &ws.aq_all[t * cols..(t + 1) * cols], &ws.ascales_all[t * nb..(t + 1) * nb], cols),
                    _ => avx::dot_row_avx2::<2>(row, &ws.aq_all[t * cols..(t + 1) * cols], &ws.ascales_all[t * nb..(t + 1) * nb], cols),
                }};
                unsafe { y.add(t * rows + r).write(v); }
            }
        }
        return Ok(());
    }
    ws.deq.resize(cols, 0.0);
    for r in row_start..row_start + row_count {
        let row: &[u8] = unsafe { std::slice::from_raw_parts(weight.add(r * row_bytes), row_bytes) };
        dequant_row(ty, row, &mut ws.deq)?;
        for t in 0..t_count {
            let xs = &x_all[t * cols..(t + 1) * cols];
            let acc = dot_deq(&ws.deq, xs);
            unsafe { y.add(t * rows + r).write(acc); }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f16_bits(v: f32) -> u16 {
        // test helper for common values via reference conversions below
        match v { 0.0 => 0x0000, 1.0 => 0x3c00, 2.0 => 0x4000, 0.5 => 0x3800, -1.0 => 0xbc00, _ => panic!("helper") }
    }
    #[test]
    fn type_support_table_matches_dequant_dispatch() {
        // The gguf::type_support table (printed by `inspect`) must agree
        // with the actual CPU dispatch: every type marked cpu-supported
        // dequantises a zero block, every other known type errors.
        // (CUDA side shares the same set via dequant_elem cases — see the
        // table's doc in gguf.rs; pinned here as cpu == cuda until a
        // backend diverges, at which point table + docs move together.)
        for ty in 0..44u32 {
            let Some((per, bb, _)) = crate::gguf::type_block(ty) else { continue };
            let bytes = vec![0u8; bb as usize];
            let mut out = vec![0f32; per as usize];
            let ok = dequant_row(ty, &bytes, &mut out).is_ok();
            let s = crate::gguf::type_support(ty);
            assert_eq!(ok, s.cpu, "ty {ty} ({}): dequant_row ok={ok} but table cpu={}", crate::gguf::type_name(ty).unwrap_or("?"), s.cpu);
            assert_eq!(s.cuda, s.cpu, "ty {ty}: cuda/cpu support diverged — update gguf::type_support + docs");
        }
    }
    #[test]
    fn q2k_q3k_match_gguf_py_full_row() {
        // Gotcha-14 discipline: verify Q2_K/Q3_K dequant over full blocks
        // vs gguf-py (fixtures: random blocks + gguf.quants.dequantize
        // output, persisted under ../test-fixtures/finalready/).
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../test-fixtures/finalready");
        for (ty, name) in [(10u32, "q2k"), (11u32, "q3k"), (9u32, "q81"), (35u32, "tq20")] {
            let blocks = std::fs::read(dir.join(format!("{name}-blocks.bin")))
                .unwrap_or_else(|e| panic!("missing {name} fixture ({e}) — regenerate via tokvenv gguf-py"));
            let expb = std::fs::read(dir.join(format!("{name}-expected.bin"))).unwrap();
            let expected: Vec<f32> = expb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut out = vec![0f32; expected.len()];
            dequant_row(ty, &blocks, &mut out).unwrap();
            let md = out.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(md < 1e-6, "{name}: max abs diff vs gguf-py = {md} over {} elems", expected.len());
        }
    }
    #[test]
    fn f16_spot() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x0001), f32::exp2(-24.0)); // smallest subnormal
        assert!(f16_to_f32(0x7c00).is_infinite());
    }
    #[test]
    fn f16_roundtrip() {
        for v in [0.0f32, 1.0, -1.0, 0.5, -2.0, 0.1, -0.001, 123.5, 1e-4] {
            let back = f16_to_f32(f32_to_f16_bits(v));
            let rel = (back - v).abs() / v.abs().max(1e-30);
            assert!(rel < 0.002 || (v == 0.0 && back == 0.0), "{v} -> {back}");
        }
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
    }
    #[test]
    fn iq4_xs_row() {
        // d=1, all scales zero => ls=0, dl=-32; nibbles 8 => codebook 1 => -32 everywhere
        let mut b = vec![0u8; 136];
        b[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for i in 8..136 { b[i] = 0x88; }
        let mut out = [0f32; 256];
        dequant_row(23, &b, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == -32.0));
    }
    #[test]
    fn q8_block_roundtrip() {
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
        let mut codes = [0i8; 32];
        let sb = quantize_q8_0_block(&x, &mut codes);
        let scale = f16_to_f32(sb);
        for (i, &v) in x.iter().enumerate() {
            assert!((codes[i] as f32 * scale - v).abs() < scale * 0.51, "i{i}");
        }
    }
    #[test]
    fn q8_kv_block_roundtrip_randomized() {
        // KV-store path (quantize_q8_0_block -> dequant Q8_0 row): scale
        // must be f16(amax/127) exactly and every element within half a
        // code step (plus scale's own f16 rounding) — value-level bound
        // over randomized/spike/zero blocks (final-quality lane Q).
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            ((seed >> 8) as f32) / 16777216.0 - 0.5
        };
        for trial in 0..64u32 {
            let mut x: Vec<f32> = (0..32).map(|_| rnd() * match trial % 4 { 0 => 0.0, 1 => 0.001, 2 => 30.0, _ => 3.0 }).collect();
            if trial % 4 == 2 { x[(trial % 32) as usize] = 25.0; } // single spike: amax at one elem
            if trial % 4 == 0 { x = vec![0.0; 32]; }
            let amax = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let mut codes = [0i8; 32];
            let sb = quantize_q8_0_block(&x, &mut codes);
            let scale = f16_to_f32(sb);
            if amax == 0.0 {
                assert_eq!(sb, 0, "zero block must store scale 0");
                assert!(codes.iter().all(|&c| c == 0));
                continue;
            }
            let expect_sb = f32_to_f16_bits(amax / 127.0);
            assert_eq!(sb, expect_sb, "trial {trial}: scale bits {sb:#x} != f16(amax/127) {expect_sb:#x}");
            for (i, &v) in x.iter().enumerate() {
                let back = codes[i] as f32 * scale;
                // half code step + f16 scale-rounding slack (relative
                // scale error grows for subnormal scales: up to ~3% at
                // the smallest magnitudes exercised here).
                let tol = scale * 1.51 + v.abs() * 0.03;
                assert!((back - v).abs() <= tol, "trial {trial} i{i}: {back} vs {v} (scale {scale})");
            }
            // codes are the nearest grid points to x/scale_f32 (the
            // quantizer divides by the UNROUNDED scale, ggml-style; the
            // stored f16 scale only affects readback, bounded above).
            let scale_f32 = amax / 127.0;
            for (i, &v) in x.iter().enumerate() {
                let want = (v / scale_f32).round_ties_even().clamp(-127.0, 127.0) as i32;
                assert_eq!(codes[i] as i32, want, "trial {trial} i{i} code");
            }
        }
    }
    #[test]
    fn iq4_nl_row() {
        // d=1.0, all nibbles 8 -> value 1 (codebook[8]=1); nibble 0 -> -127
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for i in 0..16 { b[2 + i] = 0x88; }
        b[2] = 0x80; // elem0 code 0 -> -127, elem16 code 8 -> 1
        let mut out = [0f32; 32];
        dequant_row(20, &b, &mut out).unwrap();
        assert_eq!(out[0], -127.0);
        assert_eq!(out[1], 1.0);
        assert_eq!(out[16], 1.0);
    }
    #[test]
    fn q8_0_row() {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&f16_bits(2.0).to_le_bytes());
        b[2] = (-8i8) as u8; b[3] = 8;
        let mut out = [0f32; 32];
        dequant_row(8, &b, &mut out).unwrap();
        assert_eq!(out[0], -16.0); assert_eq!(out[1], 16.0); assert_eq!(out[2], 0.0);
    }
    #[test]
    fn q4_0_row_layout() {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        b[2] = 0x0f; // low nibble -> elem0 (15-8)=7; high nibble -> elem16 (0-8)=-8
        let mut out = [0f32; 32];
        dequant_row(2, &b, &mut out).unwrap();
        assert_eq!(out[0], 7.0); assert_eq!(out[16], -8.0);
    }
    #[test]
    fn q6_k_zero_codes() {
        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for s in &mut b[192..208] { *s = 1; } // scales = 1, codes 0 -> (0-32)*1*1
        let mut out = [0f32; 256];
        dequant_row(14, &b, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == -32.0));
    }
    #[test]
    fn q5k_row_layout() {
        // scales chosen so every group has sc=1, m=0; d=1. qs=0x21 (lo=1,hi=2).
        let mut b = vec![0u8; 176];
        b[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        b[4..8].copy_from_slice(&[1, 1, 1, 1]); // d0..3 = 1
        // b[8..12] stay 0          // m0..3 = 0
        b[12..16].copy_from_slice(&[1, 1, 1, 1]); // d4..7 low nibble 1, m4..7 high nibble 0
        for i in 0..128 { b[48 + i] = 0x21; }
        let mut out = [0f32; 256];
        // qh = 0 -> values 1 (lo) / 2 (hi)
        dequant_row(13, &b, &mut out).unwrap();
        let bad0 = out.iter().enumerate().find(|(i, v)| **v != if i % 64 < 32 { 1.0 } else { 2.0 }).map(|(i, v)| (i, *v));
        assert!(bad0.is_none(), "qh=0 first mismatch: {:?}", bad0);
        // qh = 0xFF -> all +16
        for i in 0..32 { b[16 + i] = 0xFF; }
        dequant_row(13, &b, &mut out).unwrap();
        assert!(out.iter().enumerate().all(|(i, &v)| v == if i % 64 < 32 { 17.0 } else { 18.0 }), "qh=FF: {:?}", &out[..70]);
        // qh bit0 only: chunk0 lo-half +16, everything else plain (u1=1,u2=2 then rotate)
        for i in 0..32 { b[16 + i] = 0x01; }
        dequant_row(13, &b, &mut out).unwrap();
        assert_eq!(out[0], 17.0); assert_eq!(out[32], 2.0);
        assert_eq!(out[64], 1.0); assert_eq!(out[96], 2.0);
    }
    #[test]
    fn matvec_q8_0() {
        // 2 rows x 32 cols q8_0, d=1: row0 = e0, row1 = all ones*1
        let mut w = vec![0u8; 68];
        w[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes()); w[2] = 1;
        w[34..36].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for i in 0..32 { w[36 + i] = 1; }
        let x = [2.0f32; 32];
        let mut y = [0f32; 2];
        let mut ws = Workspace::new();
        matvec(8, &w, 2, 32, &x, &mut y, &mut ws).unwrap();
        assert_eq!(y, [2.0, 64.0]);
    }
    #[test]
    fn matvec_multichunk_offsets() {
        // Regression: chunk byte-offset must scale by 256 elements per chunk.
        // 1 row x 512 cols q8_0: blocks 0..8 have qs=1, blocks 8..16 have qs=2.
        let mut w = vec![0u8; 16 * 34];
        for blk in 0..16 {
            w[blk * 34..blk * 34 + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            let v = if blk < 8 { 1u8 } else { 2u8 };
            for i in 0..32 { w[blk * 34 + 2 + i] = v; }
        }
        let x = [1.0f32; 512];
        let mut y = [0f32; 1];
        let mut ws = Workspace::new();
        matvec(8, &w, 1, 512, &x, &mut y, &mut ws).unwrap();
        assert_eq!(y[0], 256.0 * 1.0 + 256.0 * 2.0);
    }
    #[test]
    fn matvec_q5_0_avx_path() {
        // 1 row x 32 cols q5_0, d=1: elem0 has high bit set + low nibble 0 -> 0;
        // all other nibbles 8 -> -8. x = all 1.0 => dot = -248.
        let mut w = vec![0u8; 22];
        w[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        w[2] = 0x01; // qh bit0
        for i in 0..16 { w[6 + i] = 0x88; }
        w[6] = 0x80; // byte0: low nibble 0 (elem0), high nibble 8 (elem16)
        let x = [1.0f32; 32];
        let mut y = [0f32; 1];
        let mut ws = Workspace::new();
        matvec(6, &w, 1, 32, &x, &mut y, &mut ws).unwrap();
        assert!((y[0] - -248.0).abs() < 0.01, "got {}", y[0]);
    }
    fn lcg_bytes(n: usize, mut s: u32) -> Vec<u8> {
        (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 24) as u8 }).collect()
    }
    fn scalar_dot(ty: u32, w: &[u8], x: &[f32]) -> f32 {
        let mut row = vec![0f32; x.len()];
        dequant_row(ty, w, &mut row).unwrap();
        row.iter().zip(x).map(|(a, b)| a * b).sum()
    }
    #[test]
    fn matvec_q6k_avx_vs_scalar() {
        let mut w = lcg_bytes(210, 12345);
        w[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let expect = scalar_dot(14, &w, &x);
        let mut y = [0f32; 1];
        let mut ws = Workspace::new();
        matvec(14, &w, 1, 256, &x, &mut y, &mut ws).unwrap();
        assert!((y[0] - expect).abs() < 0.05 * expect.abs().max(1.0), "avx {} scalar {}", y[0], expect);
    }
    #[test]
    fn matvec_q4k_avx_vs_scalar() {
        let mut w = lcg_bytes(144, 6789);
        w[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        w[2..4].copy_from_slice(&f16_bits(0.5).to_le_bytes());
        for s in &mut w[4..16] { *s &= 63; }
        let x: Vec<f32> = (0..256).map(|i| ((i % 17) as f32) * 0.1 - 0.8).collect();
        let expect = scalar_dot(12, &w, &x);
        let mut y = [0f32; 1];
        let mut ws = Workspace::new();
        matvec(12, &w, 1, 256, &x, &mut y, &mut ws).unwrap();
        assert!((y[0] - expect).abs() < 0.05 * expect.abs().max(1.0), "avx {} scalar {}", y[0], expect);
    }
    #[test]
    fn matmat_matches_per_token_scalar() {
        // 2 rows x 32 cols q8_0, T=3 tokens
        let mut w = vec![0u8; 68];
        w[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for i in 0..32 { w[2 + i] = (i as i8).wrapping_add(3) as u8; }
        w[34..36].copy_from_slice(&f16_bits(0.5).to_le_bytes());
        for i in 0..32 { w[36 + i] = 5u8; }
        let x: Vec<f32> = (0..3 * 32).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
        let mut y = vec![0f32; 3 * 2];
        let mut ws = Workspace::new();
        matmat(8, &w, 2, 32, &x, 3, &mut y, &mut ws).unwrap();
        for t in 0..3 {
            for r in 0..2 {
                let expect = scalar_dot(8, &w[r * 34..(r + 1) * 34], &x[t * 32..(t + 1) * 32]);
                assert!((y[t * 2 + r] - expect).abs() < 0.05 * expect.abs().max(1.0),
                    "t{t} r{r}: {} vs {expect}", y[t * 2 + r]);
            }
        }
    }
    #[test]
    fn matmat_q6k_tiled_matches_scalar() {
        let mut w = lcg_bytes(210, 999);
        w[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for s in &mut w[192..208] { *s = (( *s % 5) as i32 - 2) as u8; } // realistic small scales
        let x: Vec<f32> = (0..16 * 256).map(|i| (i % 13) as f32 * 0.07 - 0.4).collect();
        let expect: Vec<f32> = (0..16).map(|t| scalar_dot(14, &w, &x[t * 256..(t + 1) * 256])).collect();
        let mut y = vec![0f32; 16];
        let mut ws = Workspace::new();
        matmat(14, &w, 1, 256, &x, 16, &mut y, &mut ws).unwrap();
        for t in 0..16 {
            assert!((y[t] - expect[t]).abs() < 0.05 * expect[t].abs().max(1.0),
                "t{t}: {} vs {}", y[t], expect[t]);
        }
    }
    #[test]
    fn matvec_q5_0_vs_scalar() {
        // AVX dot (bytes_from_bits) vs scalar dequant_row, 2 blocks/row.
        let mut w = lcg_bytes(2 * 44, 777);
        for r in 0..2 {
            w[r * 44..r * 44 + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            w[r * 44 + 22..r * 44 + 24].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        }
        let x: Vec<f32> = (0..64).map(|i| (i % 3) as f32 - 1.0).collect();
        let mut y = [0f32; 2];
        let mut ws = Workspace::new();
        matvec(6, &w, 2, 64, &x, &mut y, &mut ws).unwrap();
        for r in 0..2 {
            let expect = scalar_dot(6, &w[r * 44..(r + 1) * 44], &x);
            assert!((y[r] - expect).abs() < 0.02 * expect.abs().max(1.0),
                "r{r}: avx {} scalar {expect}", y[r]);
        }
    }
    #[test]
    fn matmat_q5_tiled_multiblock() {
        // 2 rows x 64 cols q5_0 (2 blocks/row), T=16 (tiled path)
        let mut w = lcg_bytes(2 * 44, 4242);
        for r in 0..2 {
            w[r * 44..r * 44 + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            w[r * 44 + 22..r * 44 + 24].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        }
        // activations in {-1,0,1}: exactly representable in Q8_0, so the
        // integer path must match the scalar reference (near-)exactly.
        let x: Vec<f32> = (0..16 * 64).map(|i| (i % 3) as f32 - 1.0).collect();
        let mut y = vec![0f32; 16 * 2];
        let mut ws = Workspace::new();
        matmat(6, &w, 2, 64, &x, 16, &mut y, &mut ws).unwrap();
        for t in 0..16 {
            for r in 0..2 {
                let expect = scalar_dot(6, &w[r * 44..(r + 1) * 44], &x[t * 64..(t + 1) * 64]);
                assert!((y[t * 2 + r] - expect).abs() < 0.05 * expect.abs().max(1.0),
                    "t{t} r{r}: {} vs {expect}", y[t * 2 + r]);
            }
        }
    }
    #[test]
    fn matmat_tiled_matches_scalar() {
        // T=16 forces the tiled path (>=8); same weights as above.
        let mut w = vec![0u8; 68];
        w[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        for i in 0..32 { w[2 + i] = (i as i8).wrapping_add(3) as u8; }
        w[34..36].copy_from_slice(&f16_bits(0.5).to_le_bytes());
        for i in 0..32 { w[36 + i] = 5u8; }
        let x: Vec<f32> = (0..16 * 32).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
        let mut y = vec![0f32; 16 * 2];
        let mut ws = Workspace::new();
        matmat(8, &w, 2, 32, &x, 16, &mut y, &mut ws).unwrap();
        for t in 0..16 {
            for r in 0..2 {
                let expect = scalar_dot(8, &w[r * 34..(r + 1) * 34], &x[t * 32..(t + 1) * 32]);
                assert!((y[t * 2 + r] - expect).abs() < 0.05 * expect.abs().max(1.0),
                    "t{t} r{r}: {} vs {expect}", y[t * 2 + r]);
            }
        }
    }
    #[test]
    fn q2k_row_layout() {
        // d=1, dmin=0.5; scales[g] = (minq<<4)|scaleq, scaleq=(g%3)+1, minq=g%4.
        // qs bytes 0xE4: codes by shift 0,2,4,6 are 0,1,2,3.
        let mut b = vec![0u8; 84];
        for g in 0..16 { b[g] = (((g % 4) << 4) | ((g % 3) + 1)) as u8; }
        for i in 0..64 { b[16 + i] = 0xE4; }
        b[80..82].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        b[82..84].copy_from_slice(&f16_bits(0.5).to_le_bytes());
        let mut out = [0f32; 256];
        dequant_row(10, &b, &mut out).unwrap();
        // Independent spec loop: chunk c, j in 0..4 (shift 2j), A/B halves.
        let mut is = 0usize;
        for c in 0..2 {
            for j in 0..4 {
                for half in 0..2 {
                    let sc = b[is]; is += 1;
                    let dl = (sc & 0xF) as f32;
                    let ml = 0.5 * (sc >> 4) as f32;
                    let code = ((0xE4u8 >> (2 * j)) & 3) as f32;
                    for l in 0..16 {
                        assert_eq!(out[c * 128 + j * 32 + half * 16 + l], dl * code - ml,
                            "c{c} j{j} half{half} l{l}");
                    }
                }
            }
        }
        assert_eq!(out[0], 0.0); // g0: dl=1, ml=0, code0
        assert_eq!(out[32], 2.0); // g2: dl=3, ml=1.0, code1 (shift2)
        assert_eq!(out[112], 4.5); // g7 (chunk0 j3 B): dl=2, ml=1.5, code3
    }
    #[test]
    fn q3k_row_layout() {
        // d=1; stored scales s_g = 30+g (dl = g-2), packed per quantize rules:
        // low nibble bytes0..7 (j<8 low, j>=8 high), top bits bytes8..11.
        let mut b = vec![0u8; 110];
        for j in 0..16usize {
            let l: u8 = (30 + j) as u8;
            if j < 8 { b[96 + j] = l & 0xF; } else { b[96 + j - 8] |= (l & 0xF) << 4; }
            b[96 + 8 + j % 4] |= ((l >> 4) & 3) << (2 * (j / 4));
        }
        for i in 0..64 { b[32 + i] = 0xE4; } // codes by shift: 0,1,2,3
        b[108..110].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        // hmask all set: adj=0, value = dl*code.
        for i in 0..32 { b[i] = 0xFF; }
        let mut out = [0f32; 256];
        dequant_row(11, &b, &mut out).unwrap();
        let mut is = 0usize;
        for c in 0..2 {
            for j in 0..4 {
                for half in 0..2 {
                    let dl = (is as i32 - 2) as f32; is += 1;
                    let code = ((0xE4u8 >> (2 * j)) & 3) as i32;
                    for l in 0..16 {
                        assert_eq!(out[c * 128 + j * 32 + half * 16 + l], dl * code as f32,
                            "c{c} j{j} half{half} l{l}");
                    }
                }
            }
        }
        assert_eq!(out[0], 0.0); // g0 dl=-2, code0
        assert_eq!(out[32], 0.0); // g2 dl=0
        assert_eq!(out[48], 1.0); // g3 dl=1, B-half shift2 code1
        assert_eq!(out[128], 0.0); // chunk1 g8 dl=6, code0
        // hmask clear: adj=4, value = dl*(code-4).
        for i in 0..32 { b[i] = 0x00; }
        dequant_row(11, &b, &mut out).unwrap();
        assert_eq!(out[0], 8.0); // dl=-2 * (0-4)
        assert_eq!(out[32], 0.0); // dl=0
        assert_eq!(out[48], -3.0); // dl=1 * (1-4)
    }
    #[test]
    fn q4k_unpack_and_dot_exact() {
        // Multi-block row (2 K-blocks): unpack reconstruction must reproduce
        // scalar dequant exactly, and both tile dots must reproduce the
        // manual integer computation with {-1,0,1} activations (exact in Q8_0).
        let mut row = lcg_bytes(288, 3100);
        for blk in 0..2 {
            let base = blk * 144;
            row[base..base + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            row[base + 2..base + 4].copy_from_slice(&f16_bits(0.5).to_le_bytes());
            for s in &mut row[base + 4..base + 16] { *s &= 63; }
        }
        let mut deq = [0f32; 512];
        dequant_row(12, &row, &mut deq).unwrap();
        let mut tile = [0i8; 512];
        let mut sc = [0f32; 16];
        let mut mn = [0f32; 16];
        unpack_q4k_row(&row, 512, &mut tile, &mut sc, &mut mn);
        let mut bad = 0usize;
        for i in 0..512 {
            let rec = sc[i / 32] * tile[i] as f32 - mn[i / 32];
            if (rec - deq[i]).abs() > 1e-6 { bad += 1; }
        }
        assert_eq!(bad, 0, "unpack reconstruction mismatches");
        let x0: Vec<f32> = (0..512).map(|i| ((i * 7) % 3) as f32 - 1.0).collect();
        let mut ws = Workspace::new();
        ws.quantize_activation(&x0).unwrap();
        let aq: Vec<i8> = ws.aq[..512].to_vec();
        let asc: Vec<f32> = ws.ascales[..16].to_vec();
        let bsums: Vec<f32> = (0..16).map(|b| aq[b*32..(b+1)*32].iter().map(|&v| v as i32).sum::<i32>() as f32).collect();
        let manual: f32 = (0..512).map(|i| (sc[i/32] * tile[i] as f32 - mn[i/32]) * x0[i]).sum();
        assert!((manual - scalar_dot(12, &row, &x0)).abs() < 0.01, "manual vs scalar");
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let tv = avx::dot_tile_q4k_vnni(&tile, &sc, &mn, &aq, &asc, &bsums, 512);
            let ta = avx::dot_tile_q4k_avx2(&tile, &sc, &mn, &aq, &asc, &bsums, 512);
            assert!((tv - manual).abs() < 0.01 * manual.abs().max(1.0), "vnni {tv} vs {manual}");
            assert!((ta - manual).abs() < 0.01 * manual.abs().max(1.0), "avx2 {ta} vs {manual}");
        }
    }
    #[test]
    fn quantize_activation_matches_scalar() {
        // AVX quantize_activation must reproduce scalar codes exactly,
        // including a tie-crafted block (amax=254 -> scale=2, odd values
        // hit .5 ties after division; guards round-half-away + amax reduce).
        let mut cases: Vec<Vec<f32>> = Vec::new();
        let mut tie = vec![0f32; 32];
        tie[0] = 254.0;
        for i in 1..32 { tie[i] = (i as f32) * 2.0 - 31.0; }
        cases.push(tie);
        let mut rnd = vec![0f32; 64];
        let mut s = 777u32;
        for v in rnd.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((s >> 8) as f32) / 16777216.0 * 20.0 - 10.0;
        }
        cases.push(rnd);
        let mut ws = Workspace::new();
        for x in &cases {
            ws.quantize_activation(x).unwrap();
            for (blk, chunk) in x.chunks(32).enumerate() {
                let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                assert_eq!(ws.ascales[blk], scale, "scale blk{blk}");
                for (j, v) in chunk.iter().enumerate() {
                    let expect = (v / scale).round().clamp(-127.0, 127.0) as i32;
                    assert_eq!(ws.aq[blk * 32 + j] as i32, expect, "blk{blk} j{j} v={v}");
                }
            }
        }
    }
    #[test]
    fn matmat_smallt_matches_scalar() {
        // Small-T (2..7) must take the tiled integer paths for q4_K/q6_K/q8_0
        // and match the scalar dequant reference within activation-quant
        // tolerance; T=1 stays on the generic path (also checked).
        let cols = 512usize;
        let rows = 3usize;
        // Q4_K weights (2 K-blocks/row)
        let mut w4 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(288, 3100 + r as u32 * 77);
            for blk in 0..2 {
                let base = blk * 144;
                row[base..base + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
                row[base + 2..base + 4].copy_from_slice(&f16_bits(0.5).to_le_bytes());
                for s in &mut row[base + 4..base + 16] { *s &= 63; }
            }
            w4.extend_from_slice(&row);
        }
        // Q6_K weights (2 blocks/row)
        let mut w6 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(420, 999 + r as u32 * 31);
            for blk in 0..2 {
                let base = blk * 210;
                row[base + 208..base + 210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
                for s in &mut row[base + 192..base + 208] { *s = ((*s % 5) as i32 - 2) as u8; }
            }
            w6.extend_from_slice(&row);
        }
        // Q8_0 weights (16 blocks/row)
        let mut w8 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(16 * 34, 555 + r as u32 * 13);
            for blk in 0..16 {
                row[blk * 34..blk * 34 + 2].copy_from_slice(&f16_bits(0.5).to_le_bytes());
            }
            w8.extend_from_slice(&row);
        }
        // Q5_0 weights (16 blocks/row x 22 B)
        let mut w5 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(16 * 22, 777 + r as u32 * 17);
            for blk in 0..16 {
                row[blk * 22..blk * 22 + 2].copy_from_slice(&f16_bits(0.5).to_le_bytes());
            }
            w5.extend_from_slice(&row);
        }
        // Q4_0 weights (16 blocks/row x 18 B)
        let mut w40 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(16 * 18, 888 + r as u32 * 19);
            for blk in 0..16 {
                row[blk * 18..blk * 18 + 2].copy_from_slice(&f16_bits(0.5).to_le_bytes());
            }
            w40.extend_from_slice(&row);
        }
        for (ty, w, rb) in [(12u32, &w4, 288usize), (14, &w6, 420), (8, &w8, 544), (6, &w5, 352), (2, &w40, 288)] {
            for t in [1usize, 2, 3, 4, 7, 8] {
                // Activations in {-1,0,1}: exactly representable in Q8_0, so
                // the integer tile path must match scalar dequant to ~1%.
                let x: Vec<f32> = (0..t * cols).map(|i| ((i * 7 + i / cols * 3) % 3) as f32 - 1.0).collect();
                let mut y = vec![0f32; t * rows];
                let mut ws = Workspace::new();
                matmat(ty, w, rows, cols, &x, t, &mut y, &mut ws).unwrap();
                for tt in 0..t {
                    for r in 0..rows {
                        let expect = scalar_dot(ty, &w[r * rb..(r + 1) * rb], &x[tt * cols..(tt + 1) * cols]);
                        assert!((y[tt * rows + r] - expect).abs() < 0.02 * expect.abs().max(1.0) + 0.01,
                            "ty{ty} T{t} t{tt} r{r}: {} vs {expect}", y[tt * rows + r]);
                    }
                }
            }
        }
    }
    #[test]
    fn matmat_smallt_q5q40_bitwise_vs_matvec() {
        // R2 adoption gate: small-T tile path (ty 6|2) must be bitwise
        // identical to per-token matvec_scalar (same quantize_activation,
        // same per-block maddubs accumulation order) on general activations.
        let cols = 512usize;
        let rows = 3usize;
        let mut w5 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(16 * 22, 777 + r as u32 * 17);
            for blk in 0..16 {
                row[blk * 22..blk * 22 + 2].copy_from_slice(&f16_bits(0.5).to_le_bytes());
            }
            w5.extend_from_slice(&row);
        }
        let mut w40 = Vec::new();
        for r in 0..rows {
            let mut row = lcg_bytes(16 * 18, 888 + r as u32 * 19);
            for blk in 0..16 {
                row[blk * 18..blk * 18 + 2].copy_from_slice(&f16_bits(0.5).to_le_bytes());
            }
            w40.extend_from_slice(&row);
        }
        for (ty, w) in [(6u32, &w5), (2u32, &w40)] {
            for t in [2usize, 3, 7] {
                let x: Vec<f32> = (0..t * cols).map(|i| ((i % 29) as f32) * 0.03 - 0.4).collect();
                let mut y = vec![0f32; t * rows];
                let mut ws = Workspace::new();
                matmat(ty, w, rows, cols, &x, t, &mut y, &mut ws).unwrap();
                let mut ws2 = Workspace::new();
                for tt in 0..t {
                    let mut y1 = vec![0f32; rows];
                    matvec_scalar(ty, w, rows, cols, &x[tt * cols..(tt + 1) * cols], &mut y1, &mut ws2).unwrap();
                    for r in 0..rows {
                        assert_eq!(y[tt * rows + r].to_bits(), y1[r].to_bits(),
                            "ty{ty} T{t} t{tt} r{r}: matmat {} vs matvec {}", y[tt * rows + r], y1[r]);
                    }
                }
            }
        }
    }
    #[test]
    #[ignore = "bench: run with --ignored --nocapture"]
    fn matmat_smallt_bench() {
        // Per-call wall time for matmat() (pooled path) by type and T.
        // Weights are patterned bytes (timing only; values irrelevant).
        let (rows, cols) = (2048usize, 2048usize);
        let x: Vec<f32> = (0..16 * cols).map(|i| ((i % 29) as f32) * 0.03 - 0.4).collect();
        for ty in [12u32, 14, 6, 2, 8] {
            let (per, bb, _) = crate::gguf::type_block(ty).unwrap();
            let rb = cols / per as usize * bb as usize;
            let w = lcg_bytes(rows * rb, 4242 + ty);
            let mut line = format!("ty={ty}");
            for t in [1usize, 2, 3, 4, 6, 7, 8, 16] {
                let iters = if t <= 4 { 20 } else { 8 };
                let mut y = vec![0f32; t * rows];
                let mut ws = Workspace::new();
                let x_t = &x[..t * cols];
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    matmat(ty, &w, rows, cols, x_t, t, &mut y, &mut ws).unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                line.push_str(&format!(" T{t}={ms:.2}ms"));
            }
            eprintln!("{line}");
        }
    }
    #[test]
    fn matmat_q4k_tiled_matches_scalar() {
        // 3 rows x 512 cols (2 K-blocks/row: multi-block regression guard),
        // T=16 forces the tiled path. Activations in {-1,0,1} are exactly
        // representable in Q8_0, so the integer tile must match the scalar
        // dequant reference to float-rounding only.
        let mut w = Vec::new();
        for r in 0..3u32 {
            let mut row = lcg_bytes(288, 3100 + r * 77);
            for blk in 0..2 {
                let base = blk * 144;
                row[base..base + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
                row[base + 2..base + 4].copy_from_slice(&f16_bits(0.5).to_le_bytes());
                for s in &mut row[base + 4..base + 16] { *s &= 63; }
            }
            w.extend_from_slice(&row);
        }
        let cols = 512usize;
        let x: Vec<f32> = (0..16 * cols).map(|i| ((i * 7 + i / cols * 3) % 3) as f32 - 1.0).collect();
        let mut y = vec![0f32; 16 * 3];
        let mut ws = Workspace::new();
        matmat(12, &w, 3, cols, &x, 16, &mut y, &mut ws).unwrap();
        for t in 0..16 {
            for r in 0..3 {
                let expect = scalar_dot(12, &w[r * 288..(r + 1) * 288], &x[t * cols..(t + 1) * cols]);
                assert!((y[t * 3 + r] - expect).abs() < 0.01 * expect.abs().max(1.0) + 0.01,
                    "t{t} r{r}: {} vs {expect}", y[t * 3 + r]);
            }
        }
    }

    // ---- IQ4_NL / IQ4_XS / Q5_K AVX fast paths (feat/avx-iq-q5k) ----
    // Independent scalar references (format formulas written out in the
    // test, not via dequant_row) so AVX dequant must match bit-for-bit.
    fn expect_iq4nl(bytes: &[u8], out: &mut [f32]) {
        for (blk, chunk) in out.chunks_mut(32).enumerate() {
            let base = blk * 18;
            let d = half_at(bytes, base);
            for j in 0..16 {
                let q = bytes[base + 2 + j];
                chunk[j] = d * IQ4NL_VALUES[(q & 0x0f) as usize] as f32;
                chunk[j + 16] = d * IQ4NL_VALUES[(q >> 4) as usize] as f32;
            }
        }
    }
    fn expect_iq4xs(bytes: &[u8], out: &mut [f32]) {
        for (blk, chunk) in out.chunks_mut(256).enumerate() {
            let base = blk * 136;
            let d = half_at(bytes, base);
            let sh = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
            for ib in 0..8 {
                let ls = (((bytes[base + 4 + ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                    | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    chunk[ib * 32 + j] = dl * IQ4NL_VALUES[(bytes[base + 8 + ib * 16 + j] & 0x0f) as usize] as f32;
                    chunk[ib * 32 + 16 + j] = dl * IQ4NL_VALUES[(bytes[base + 8 + ib * 16 + j] >> 4) as usize] as f32;
                }
            }
        }
    }
    fn expect_q5k(bytes: &[u8], out: &mut [f32]) {
        for (blk, chunk) in out.chunks_mut(256).enumerate() {
            let base = blk * 176;
            let d = half_at(bytes, base);
            let min = half_at(bytes, base + 2);
            let scb = &bytes[base + 4..base + 16];
            let qh = &bytes[base + 16..base + 48];
            let qs = &bytes[base + 48..base + 176];
            let mut is = 0usize;
            let (mut u1, mut u2) = (1u8, 2u8);
            for c in 0..4 {
                let (sc, m) = scale_min_k4(is, scb);
                let (d1, m1) = (d * sc as f32, min * m as f32);
                let (sc, m) = scale_min_k4(is + 1, scb);
                let (d2, m2) = (d * sc as f32, min * m as f32);
                for l in 0..32 {
                    let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                    let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                    chunk[c * 64 + l] = d1 * ((qs[c * 32 + l] & 0x0f) as u32 + h1) as f32 - m1;
                    chunk[c * 64 + 32 + l] = d2 * ((qs[c * 32 + l] >> 4) as u32 + h2) as f32 - m2;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
    fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{what} elem {i}: {x} vs {y}");
        }
    }
    #[test]
    fn dequant_iq4_q5k_avx_matches_scalar_bits() {
        // Adversarial patterns: random bytes, all-ones qh, zero scales,
        // subnormal/max f16 scales, alternating nibbles.
        let mut cases: Vec<(u32, Vec<u8>, usize)> = Vec::new();
        for seed in [1u32, 777, 31337] {
            let mut w20 = lcg_bytes(18 * 4, seed);
            let mut w23 = lcg_bytes(136 * 2, seed + 5);
            let mut w13 = lcg_bytes(176 * 2, seed + 9);
            for blk in 0..4 { w20[blk * 18..blk * 18 + 2].copy_from_slice(&f16_bits(0.5).to_le_bytes()); }
            w20[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            w20[18..20].copy_from_slice(&[0x01, 0x00]); // subnormal d
            w20[36..38].copy_from_slice(&[0xff, 0x7b]); // near-max f16 d
            w20[54..56].copy_from_slice(&[0x00, 0x00]); // d = 0 block
            w23[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            for s in &mut w23[2..8] { *s = 0xff; } // all scales max
            w13[16..48].iter_mut().for_each(|b| *b = 0xff); // qh all ones (2 blocks: second set below)
            w13[176 + 16..176 + 48].iter_mut().for_each(|b| *b = 0x00); // qh all zero
            w13[0..2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
            w13[176..178].copy_from_slice(&f16_bits(2.0).to_le_bytes());
            cases.push((20, w20, 128));
            cases.push((23, w23, 512));
            cases.push((13, w13, 512));
        }
        for (ty, w, n) in &cases {
            let mut expect = vec![0f32; *n];
            match ty {
                20 => expect_iq4nl(&w, &mut expect),
                23 => expect_iq4xs(&w, &mut expect),
                _ => expect_q5k(&w, &mut expect),
            }
            let mut got = vec![0f32; *n];
            dequant_row(*ty, &w, &mut got).unwrap();
            assert_bits_eq(&got, &expect, &format!("ty{ty} dequant"));
        }
    }
    #[test]
    fn matvec_matmat_iq4_q5k_vs_scalar() {
        // matvec (int-dot fast paths) + matmat T=8 tile vs scalar_dot,
        // existing tolerance class for integer-dot paths.
        let x: Vec<f32> = (0..1024).map(|i| ((i % 13) as f32) * 0.07 - 0.4).collect();
        let mut ws = Workspace::new();
        for (ty, (per, bb, _)) in [(20u32, crate::gguf::type_block(20).unwrap()),
                                   (23, crate::gguf::type_block(23).unwrap()),
                                   (13, crate::gguf::type_block(13).unwrap())] {
            let rb = 1024 / per as usize * bb as usize;
            let mut w = lcg_bytes(3 * rb, 9000 + ty);
            // sane scales: set d/dmin-like fields per block where applicable
            for r in 0..3 {
                let row = &mut w[r * rb..(r + 1) * rb];
                match ty {
                    20 => for blk in 0..1024 / 32 { row[blk * 18..blk * 18 + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes()); },
                    23 => for blk in 0..4 { row[blk * 136..blk * 136 + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes()); },
                    _ => for blk in 0..4 {
                        row[blk * 176..blk * 176 + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
                        row[blk * 176 + 2..blk * 176 + 4].copy_from_slice(&f16_bits(0.5).to_le_bytes());
                        for s in &mut row[blk * 176 + 4..blk * 176 + 16] { *s &= 63; }
                    },
                }
            }
            let mut y = [0f32; 3];
            matvec(ty, &w, 3, 1024, &x, &mut y, &mut ws).unwrap();
            for r in 0..3 {
                let expect = scalar_dot(ty, &w[r * rb..(r + 1) * rb], &x);
                let mut deqr = vec![0f32; 1024];
                dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut deqr).unwrap();
                let mag: f32 = deqr.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                assert!((y[r] - expect).abs() < 0.02 * mag + 0.01,
                    "matvec ty{ty} r{r}: {} vs {expect} (mag {mag})", y[r]);
            }
            // matmat T=8 (tile path) and T=3 (generic small path)
            for t_count in [8usize, 3] {
                let xt: Vec<f32> = (0..t_count * 1024).map(|i| ((i % 11) as f32) * 0.05 - 0.25).collect();
                let mut ym = vec![0f32; t_count * 3];
                matmat(ty, &w, 3, 1024, &xt, t_count, &mut ym, &mut ws).unwrap();
                for t in 0..t_count {
                    for r in 0..3 {
                        let expect = scalar_dot(ty, &w[r * rb..(r + 1) * rb], &xt[t * 1024..(t + 1) * 1024]);
                        let mut deqr = vec![0f32; 1024];
                        dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut deqr).unwrap();
                        let mag: f32 = deqr.iter().zip(&xt[t * 1024..(t + 1) * 1024]).map(|(a, b)| (a * b).abs()).sum();
                        assert!((ym[t * 3 + r] - expect).abs() < 0.02 * mag + 0.01,
                            "matmat ty{ty} T{t_count} t{t} r{r}: {} vs {expect} (mag {mag})", ym[t * 3 + r]);
                    }
                }
            }
        }
    }
    #[test]
    #[ignore = "bench: run with --ignored --nocapture (synthetic patterned weights; times printed, not asserted)"]
    fn iq_q5k_bench() {
        // Synthetic throughput: matvec 2048x2048 (single row-batch call,
        // pooled) + matmat T=32 tile, per type. Values irrelevant.
        let (rows, cols) = (2048usize, 2048usize);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32) * 0.03 - 0.4).collect();
        let xt: Vec<f32> = (0..32 * cols).map(|i| ((i % 29) as f32) * 0.03 - 0.4).collect();
        let mut ws = Workspace::new();
        for ty in [13u32, 20, 23] {
            let (per, bb, _) = crate::gguf::type_block(ty).unwrap();
            let rb = cols / per as usize * bb as usize;
            let w = lcg_bytes(rows * rb, 5150 + ty);
            let mut y = vec![0f32; rows];
            let iters = 3;
            let t0 = std::time::Instant::now();
            for _ in 0..iters { matvec(ty, &w, rows, cols, &x, &mut y, &mut ws).unwrap(); }
            let mv_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let mut ym = vec![0f32; 32 * rows];
            let t0 = std::time::Instant::now();
            for _ in 0..iters { matmat(ty, &w, rows, cols, &xt, 32, &mut ym, &mut ws).unwrap(); }
            let mm_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            // Scalar-reference matvec timing (dequant + sequential dot per
            // row; dequant itself is AVX now, so this UNDERSTATES the old
            // scalar-vs-AVX gap — conservative bound).
            let t0 = std::time::Instant::now();
            let mut acc = 0f32;
            for _ in 0..iters {
                for r in 0..rows { acc += scalar_dot(ty, &w[r * rb..(r + 1) * rb], &x); }
            }
            let sc_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            std::hint::black_box(acc);
            eprintln!("ty={ty} matvec2048={mv_ms:.2}ms scalar_ref={sc_ms:.2}ms ({:.1}x) matmatT32={mm_ms:.2}ms (synthetic)", sc_ms / mv_ms);
        }
    }
}
