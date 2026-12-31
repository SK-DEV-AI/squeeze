//! Qwen3.5-class hybrid forward (CPU): GatedDeltaNet (GDN) linear-attention
//! layers + full-attention layers every interval, dense SwiGLU FFN everywhere.
//! Equations per `gdn-spec/REPORT.md` §1, independently re-verified against
//! HF `modeling_qwen3_next.py` (recurrent rule, chunk/sigmoid attention gate,
//! grouped HF order) and llama.cpp vendored `qwen35.cpp` / conversion
//! (GGUF tiled V/Z order `hv % Hk`, `ssm_a = -exp(A_log)`, per-head
//! interleaved `[q|gate]` full-attention rows, partial-rotary RoPE).
//!
//! State: per GDN layer a recurrent matrix `M = Sᵀ` `[hv][dv][dk]` plus a
//! 3-token conv1d history — both folded sequentially for *every* token, so
//! `state_pos` (tokens folded into GDN state and full-attention KV) is the
//! single position cursor; forwards assert `pos == state_pos` on entry.
//! Prefill and decode share the same scan (`gdn_step_head`), making
//! prefill/decode equivalence a testable identity. Prefill is token-blocked
//! (≤512 tokens resident) so activation memory is bounded independent of
//! prompt length. The scan is sequential in v1 (see debt notes in commit).

use crate::arch::qwen2::{attn_par_on, do_add_bias, do_matmat, do_matvec, do_rmsnorm, kv_accum, kv_dot,
                         qk_norm_inplace, run_attn_parallel, softmax, ATTN_PAR_MIN_POS, ATTN_PAR_MIN_WORK};
use crate::config::{ArchConfig, HybridLayerTensors};
use crate::gguf::Model;
use crate::quant;

type Res<T> = Result<T, String>;

/// Per-GDN-slot small weights, dequantised once at load (1D tensors are
/// kept F32 by converters; conv1d is F32 with 4 taps per channel).
struct GdnSmall {
    a: Vec<f32>,    // ssm_a = -exp(A_log) < 0, [Hv]
    dt: Vec<f32>,   // ssm_dt.bias (HF dt_bias), [Hv]
    norm: Vec<f32>, // ssm_norm.weight (plain multiplier, no +1 fold), [dv]
    conv: Vec<f32>, // ssm_conv1d taps [conv_dim][d_conv], oldest..newest
}

pub struct Qwen35<'m> {
    m: &'m Model,
    cfg: ArchConfig,
    layers: Vec<HybridLayerTensors>,
    tok_embd: usize,
    output_norm: usize,
    output: usize,
    output_bias: Option<usize>,
    vocab: usize,
    kv_cap: usize,
    // Compact full-layer KV slots (only Full layers allocate KV):
    // [slot][pos][kv_dim] Q8_0 codes + per-32 f16 scales.
    kv_slot_of_layer: Vec<Option<usize>>,
    kv_k_codes: Vec<i8>,
    kv_k_scales: Vec<u16>,
    kv_v_codes: Vec<i8>,
    kv_v_scales: Vec<u16>,
    // GDN geometry (dk == dv asserted at load).
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    d_conv: usize,
    gdn_slot_of_layer: Vec<Option<usize>>,
    gdn_small: Vec<GdnSmall>,
    // Recurrent state: [g][hv][dv][dk] (M = Sᵀ) + conv history [g][3][conv_dim].
    gdn_state: Vec<f32>,
    conv_hist: Vec<f32>,
    state_pos: usize,
    state_snap: Option<(Vec<f32>, Vec<f32>, usize, Vec<f32>, bool)>,
    // MTP (NextN) draft block (CPU slice): 1 full-attention layer + eh_proj,
    // own Q8_0 KV (1 layer), pending trunk hidden row for shifted pairing.
    mtp: Option<crate::config::MtpTensors>,
    mtp_active: bool,
    mtp_kv_k_codes: Vec<i8>,
    mtp_kv_k_scales: Vec<u16>,
    mtp_kv_v_codes: Vec<i8>,
    mtp_kv_v_scales: Vec<u16>,
    pending_h: Vec<f32>,
    /// Preserves h_t across mtp_step scratch reuse in the token-loop
    /// catch-up (was a per-token clone; vision-packed lane Item 3).
    mtp_hsave: Vec<f32>,
    pending_valid: bool,
    concat2: Vec<f32>,
    mtp_logits: Vec<f32>,
    // Partial-rotary width (first n_rot elems of each full-attn head rotated).
    n_rot: usize,
    // Persistent prompt-inner block buffers (take/putback per call): the
    // verify path calls forward_prompt_inner with T=3 dozens of times per
    // generation; per-call allocation+zeroing of 17 buffers dominated it.
    pbuf_x: Vec<f32>, pbuf_h: Vec<f32>, pbuf_tmp: Vec<f32>,
    pbuf_qg: Vec<f32>, pbuf_k: Vec<f32>, pbuf_v: Vec<f32>, pbuf_a: Vec<f32>,
    pbuf_gate: Vec<f32>, pbuf_up: Vec<f32>, pbuf_qkvz: Vec<f32>,
    pbuf_u: Vec<f32>, pbuf_ba: Vec<f32>, pbuf_z: Vec<f32>,
    pbuf_post: Vec<f32>, pbuf_o: Vec<f32>, pbuf_cos: Vec<f32>, pbuf_sin: Vec<f32>,
    pbuf_bb: Vec<f32>, pbuf_ab2: Vec<f32>,
    // Decode scratch.
    x: Vec<f32>,
    h: Vec<f32>,
    tmp: Vec<f32>,
    qgate: Vec<f32>,
    k_full: Vec<f32>,
    v_full: Vec<f32>,
    attn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    mid: Vec<f32>,
    qkvz: Vec<f32>,
    u_buf: Vec<f32>,
    ba: Vec<f32>,
    zbuf: Vec<f32>,
    qkv_post: Vec<f32>,
    o_buf: Vec<f32>,
    norm_w: Vec<f32>,
    scores: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    ws: quant::Workspace,
    logits: Vec<f32>,
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// L2 normalise in place: `x / sqrt(Σx² + eps)` (no weight, no mean).
pub fn l2norm_inplace(x: &mut [f32], eps: f32) {
    #[cfg(target_arch = "x86_64")]
    if gdn_vec_mode() >= 1 && x.len() >= 8 {
        let ss = if gdn_vec_mode() == 3 {
            x.iter().map(|v| v * v).sum::<f32>()
        } else {
            unsafe { dot256(x, x) }
        };
        let inv = (ss + eps).sqrt().recip();
        unsafe { scale256_w(x, inv) };
        return;
    }
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = (ss + eps).sqrt().recip();
    for v in x.iter_mut() { *v *= inv; }
}

fn has_avx2_fma() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        { false }
    })
}

/// GDN scan vectorization mode (SQUEEZE_GDN_VEC): 0=scalar, 1=full AVX
/// (FMA dots + polynomial exp), 2=AVX dots + scalar libm exp in silu,
/// 3=bit-exact vectorization (per-element ops only; sequential dots),
/// 4=exact conv taps + FMA dots + scalar exp.
/// Default 3 (bit-exact): modes 1/2/4 all flipped greedy tokens on
/// 0.8B/2B files at 128-token tests (mode 1 via poly exp, modes 2/4 via
/// FMA dot reassociation) and are rejected for default use.
fn gdn_vec_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        if !has_avx2_fma() { return 0; }
        match std::env::var("SQUEEZE_GDN_VEC").ok().as_deref() {
            Some("0") => 0,
            Some("1") => 1,
            Some("2") => 2,
            Some("4") => 4,
            _ => 3,
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
mod vec256 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }

    /// FMA dot with two accumulators (reassociated vs scalar sequential sum).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot256(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len() / 8 * 8;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8)), acc1);
            i += 16;
        }
        if i < n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        }
        let mut s = hsum256(_mm256_add_ps(acc0, acc1));
        for j in n..a.len() { s += a[j] * b[j]; }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale256(x: &mut [f32], s: f32) {
        let sv = _mm256_set1_ps(s);
        let n = x.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(v, sv));
        }
        for j in n..x.len() { x[j] *= s; }
    }

    /// Polynomial exp (Cephes-style range reduction + degree-6 poly on r²).
    /// Max rel error ~1e-6 over the clamped range — silu inputs here are
    /// activations (small); greedy-identity is verified empirically.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp256(x: __m256) -> __m256 {
        let x = _mm256_min_ps(x, _mm256_set1_ps(87.3365));
        let x = _mm256_max_ps(x, _mm256_set1_ps(-87.3365));
        let log2e = _mm256_set1_ps(1.44269504088896341);
        let fx = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5)));
        let c1 = _mm256_set1_ps(0.693359375);
        let c2 = _mm256_set1_ps(-2.12194440e-4);
        let r = _mm256_fnmadd_ps(fx, c1, _mm256_fnmadd_ps(fx, c2, x));
        // Horner in r (degree 7): exp(r) ~= 1 + r(1 + r(1/2 + r(1/6 + ... + r/5040)))
        let mut y = _mm256_set1_ps(1.0 / 5040.0);
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0 / 720.0));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0 / 120.0));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0 / 24.0));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0 / 6.0));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0));
        y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0));
        // ldexp: 2^fx via integer formation (biased exponent fx+127 must
        // stay in [1, 254] — clamp fx first).
        let fx = _mm256_max_ps(_mm256_min_ps(fx, _mm256_set1_ps(126.0)), _mm256_set1_ps(-126.0));
        let emm = _mm256_add_ps(fx, _mm256_set1_ps(127.0));
        let emmi = _mm256_slli_epi32(_mm256_cvtps_epi32(emm), 23);
        _mm256_mul_ps(y, _mm256_castsi256_ps(emmi))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu256(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let e = exp256(_mm256_sub_ps(_mm256_setzero_ps(), x));
        _mm256_div_ps(x, _mm256_add_ps(one, e))
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn dot256(a: &[f32], b: &[f32]) -> f32 { unsafe { vec256::dot256(a, b) } }
#[cfg(target_arch = "x86_64")]
unsafe fn scale256_w(x: &mut [f32], s: f32) { unsafe { vec256::scale256(x, s) } }

/// One GDN recurrent step for a single value head, M = Sᵀ layout
/// (`state[v·dk + k]`): decay, `mem = M·k`, delta write, read with q
/// (read-after-write, current token included).
pub fn gdn_step_head(state: &mut [f32], q: &[f32], k: &[f32], v: &[f32],
                     alpha: f32, beta: f32, dk: usize, dv: usize, out: &mut [f32]) {
    debug_assert_eq!(state.len(), dv * dk);
    debug_assert_eq!(q.len(), dk);
    debug_assert_eq!(k.len(), dk);
    debug_assert_eq!(v.len(), dv);
    debug_assert_eq!(out.len(), dv);
    #[cfg(target_arch = "x86_64")]
    if gdn_vec_mode() >= 1 && dk % 8 == 0 {
        unsafe { gdn_step_head_avx(state, q, k, v, alpha, beta, dk, dv, out, gdn_vec_mode() == 3) };
        return;
    }
    for s in state.iter_mut() { *s *= alpha; }
    for vv in 0..dv {
        let row = &mut state[vv * dk..(vv + 1) * dk];
        let mut mem = 0f32;
        for kk in 0..dk { mem += row[kk] * k[kk]; }
        let delta = beta * (v[vv] - mem);
        let mut o = 0f32;
        for kk in 0..dk {
            row[kk] += k[kk] * delta;
            o += row[kk] * q[kk];
        }
        out[vv] = o;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2,fma")]
unsafe fn gdn_step_head_avx(state: &mut [f32], q: &[f32], k: &[f32], v: &[f32],
                            alpha: f32, beta: f32, dk: usize, dv: usize, out: &mut [f32],
                            exact_dots: bool) {
    use std::arch::x86_64::*;
    // Decay: per-element multiply (bit-identical to scalar).
    {
        let av = _mm256_set1_ps(alpha);
        let n = state.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            let s = _mm256_loadu_ps(state.as_ptr().add(i));
            _mm256_storeu_ps(state.as_mut_ptr().add(i), _mm256_mul_ps(s, av));
        }
        for j in n..state.len() { state[j] *= alpha; }
    }
    for vv in 0..dv {
        let row = &mut state[vv * dk..(vv + 1) * dk];
        let mem = if exact_dots {
            let mut m = 0f32;
            for kk in 0..dk { m += row[kk] * k[kk]; }
            m
        } else {
            vec256::dot256(row, k)
        };
        let delta = beta * (v[vv] - mem);
        // Write: row += k*delta with separate mul+add (per-element identical
        // to scalar in all modes).
        let dv_ = _mm256_set1_ps(delta);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut kk = 0usize;
        while kk + 16 <= dk {
            let r0 = _mm256_loadu_ps(row.as_ptr().add(kk));
            let n0 = _mm256_add_ps(r0, _mm256_mul_ps(_mm256_loadu_ps(k.as_ptr().add(kk)), dv_));
            _mm256_storeu_ps(row.as_mut_ptr().add(kk), n0);
            if !exact_dots {
                acc0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(q.as_ptr().add(kk)), acc0);
            }
            let r1 = _mm256_loadu_ps(row.as_ptr().add(kk + 8));
            let n1 = _mm256_add_ps(r1, _mm256_mul_ps(_mm256_loadu_ps(k.as_ptr().add(kk + 8)), dv_));
            _mm256_storeu_ps(row.as_mut_ptr().add(kk + 8), n1);
            if !exact_dots {
                acc1 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(q.as_ptr().add(kk + 8)), acc1);
            }
            kk += 16;
        }
        if kk < dk {
            let r0 = _mm256_loadu_ps(row.as_ptr().add(kk));
            let n0 = _mm256_add_ps(r0, _mm256_mul_ps(_mm256_loadu_ps(k.as_ptr().add(kk)), dv_));
            _mm256_storeu_ps(row.as_mut_ptr().add(kk), n0);
            if !exact_dots {
                acc0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(q.as_ptr().add(kk)), acc0);
            }
        }
        let mut o = if exact_dots {
            let mut s = 0f32;
            for j in 0..dk { s += row[j] * q[j]; }
            s
        } else {
            let mut s = vec256::hsum256(_mm256_add_ps(acc0, acc1));
            for j in kk..dk { s += row[j] * q[j]; }
            s
        };
        out[vv] = o;
    }
}

/// One depthwise causal-conv step (kernel `K = w.len()/C`, history =
/// last `K-1` inputs oldest→newest in `hist[(K-1)][C]`): emit
/// `silu(Σ_j tap_j · win_j)`, then shift history and append `u`.
pub fn conv1d_step(hist: &mut [f32], u: &[f32], w: &[f32], out: &mut [f32]) {
    let c = u.len();
    let kk = w.len() / c;
    debug_assert_eq!(hist.len(), (kk - 1) * c);
    debug_assert_eq!(out.len(), c);
    #[cfg(target_arch = "x86_64")]
    if gdn_vec_mode() >= 1 && c >= 8 {
        unsafe { conv1d_step_avx(hist, u, w, out, c, kk, gdn_vec_mode()) };
    } else {
        conv1d_step_scalar(hist, u, w, out, c, kk);
    }
    #[cfg(not(target_arch = "x86_64"))]
    conv1d_step_scalar(hist, u, w, out, c, kk);
}

fn conv1d_step_scalar(hist: &mut [f32], u: &[f32], w: &[f32], out: &mut [f32], c: usize, kk: usize) {
    for ch in 0..c {
        let mut acc = w[ch * kk + (kk - 1)] * u[ch];
        for j in 0..kk - 1 {
            acc += w[ch * kk + j] * hist[j * c + ch];
        }
        out[ch] = silu(acc);
    }
    for slot in 0..kk - 2 {
        hist.copy_within((slot + 1) * c..(slot + 2) * c, slot * c);
    }
    hist[(kk - 2) * c..].copy_from_slice(u);
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv1d_step_avx(hist: &mut [f32], u: &[f32], w: &[f32], out: &mut [f32], c: usize, kk: usize, mode: u8) {
    use std::arch::x86_64::*;
    let n8 = c / 8 * 8;
    let idxs = |base: usize| _mm256_setr_epi32(
        base as i32, (base + kk) as i32, (base + 2 * kk) as i32, (base + 3 * kk) as i32,
        (base + 4 * kk) as i32, (base + 5 * kk) as i32, (base + 6 * kk) as i32, (base + 7 * kk) as i32);
    for ch in (0..n8).step_by(8) {
        let idx_last = idxs(ch * kk + (kk - 1));
        let mut acc = _mm256_mul_ps(
            _mm256_i32gather_ps(w.as_ptr(), idx_last, 4),
            _mm256_loadu_ps(u.as_ptr().add(ch)));
        for j in 0..kk - 1 {
            let idx = idxs(ch * kk + j);
            let prod = _mm256_mul_ps(
                _mm256_i32gather_ps(w.as_ptr(), idx, 4),
                _mm256_loadu_ps(hist.as_ptr().add(j * c + ch)));
            acc = if mode >= 3 { _mm256_add_ps(acc, prod) } else { _mm256_fmadd_ps(_mm256_i32gather_ps(w.as_ptr(), idx, 4), _mm256_loadu_ps(hist.as_ptr().add(j * c + ch)), acc) };
            // mode 4: exact conv taps (mul+add) like mode 3, FMA dots elsewhere.
        }
        if mode == 1 {
            _mm256_storeu_ps(out.as_mut_ptr().add(ch), vec256::silu256(acc));
        } else {
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            for i in 0..8 { out[ch + i] = silu(tmp[i]); }
        }
    }
    for ch in n8..c {
        let mut acc = w[ch * kk + (kk - 1)] * u[ch];
        for j in 0..kk - 1 {
            acc += w[ch * kk + j] * hist[j * c + ch];
        }
        out[ch] = silu(acc);
    }
    for slot in 0..kk - 2 {
        hist.copy_within((slot + 1) * c..(slot + 2) * c, slot * c);
    }
    hist[(kk - 2) * c..].copy_from_slice(u);
}

/// Gated RMSNorm for one GDN head, in place on `o` (len dv):
/// `o · rsqrt(mean(o²)+eps) · w · silu(z)`.
pub fn gated_rmsnorm_head(o: &mut [f32], z: &[f32], w: &[f32], eps: f32) {
    debug_assert_eq!(o.len(), z.len());
    debug_assert_eq!(o.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    if gdn_vec_mode() >= 1 && o.len() >= 8 {
        unsafe { gated_rmsnorm_head_avx(o, z, w, eps, gdn_vec_mode()) };
        return;
    }
    let ms: f32 = o.iter().map(|v| v * v).sum::<f32>() / o.len().max(1) as f32;
    let inv = (ms + eps).sqrt().recip();
    for i in 0..o.len() {
        o[i] *= inv * w[i] * silu(z[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2,fma")]
unsafe fn gated_rmsnorm_head_avx(o: &mut [f32], z: &[f32], w: &[f32], eps: f32, mode: u8) {
    use std::arch::x86_64::*;
    let n = o.len();
    let ms = if mode == 3 {
        o.iter().map(|v| v * v).sum::<f32>() / n.max(1) as f32
    } else {
        vec256::dot256(o, o) / n.max(1) as f32
    };
    let inv_s = (ms + eps).sqrt().recip();
    let inv = _mm256_set1_ps(inv_s);
    let n8 = n / 8 * 8;
    if mode == 1 {
        for i in (0..n8).step_by(8) {
            let ov = _mm256_loadu_ps(o.as_ptr().add(i));
            let t = _mm256_mul_ps(_mm256_loadu_ps(w.as_ptr().add(i)), vec256::silu256(_mm256_loadu_ps(z.as_ptr().add(i))));
            let t = _mm256_mul_ps(t, inv);
            _mm256_storeu_ps(o.as_mut_ptr().add(i), _mm256_mul_ps(ov, t));
        }
    } else {
        for i in (0..n8).step_by(8) {
            for j in 0..8 {
                o[i + j] *= inv_s * w[i + j] * silu(z[i + j]);
            }
        }
    }
    for i in n8..n {
        o[i] *= inv_s * w[i] * silu(z[i]);
    }
}

/// NeoX partial RoPE: rotate only the first `n_rot` elems of each head
/// (halves at `n_rot/2`). `stride` is the per-head pitch in `v`
/// (2·hd for interleaved q/gate rows, hd for k rows).
pub fn rope_partial_rotate(v: &mut [f32], heads: usize, stride: usize, n_rot: usize,
                           cos: &[f32], sin: &[f32]) {
    let half = n_rot / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    for h in 0..heads {
        let base = h * stride;
        for i in 0..half {
            let (a, b) = (v[base + i], v[base + i + half]);
            let (c, s) = (cos[i], sin[i]);
            v[base + i] = a * c - b * s;
            v[base + i + half] = b * c + a * s;
        }
    }
}

impl<'m> Qwen35<'m> {
    pub fn new(m: &'m Model, cfg: ArchConfig, kv_cap: usize) -> Res<Self> {
        if cfg.arch != "qwen35" {
            return Err(format!("qwen35 module: unsupported arch {}", cfg.arch));
        }
        // GDN geometry via the shared config.rs contract (identical
        // checks/messages to the CUDA module; dk == dv asserted there).
        let geom = crate::config::gdn_geometry(&cfg)?;
        let (hk, hv, dk, dv) = (geom.hk, geom.hv, geom.dk, geom.dv);
        let (key_dim, value_dim) = (geom.key_dim, geom.value_dim);
        let conv_dim = geom.conv_dim;
        let d_conv = geom.d_conv;
        let idx = |name: &str| -> Res<usize> {
            m.tensors().iter().position(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}"))
        };
        let idx_opt = |name: &str| m.tensors().iter().position(|t| t.name == name);
        let layers = crate::config::resolve_hybrid_layers(m, &cfg)?;
        let mtp = crate::config::resolve_mtp_block(m, &cfg)?;
        let tok_embd = idx("token_embd.weight")?;
        let vocab = m.tensors()[tok_embd].dims[1] as usize;
        let output = idx_opt("output.weight").unwrap_or(tok_embd);
        let embd = cfg.embedding_length as usize;
        let ff = cfg.feed_forward_length as usize;
        let hd = cfg.head_dim() as usize;
        let _ = hd;
        // Tensor-shape validation + slot assignment via the shared
        // config.rs contract (identical checks/messages/order to the CUDA
        // module): kv_dim%32, rope width, per-layer row/dim/type checks,
        // MTP block checks.
        let validated = crate::config::validate_qwen35_tensors(m, &cfg, &layers, &mtp, vocab, &geom)?;
        let kv_dim = validated.kv_dim;
        let q_dim = validated.q_dim;
        let n_rot = validated.n_rot;
        let kv_slot_of_layer = validated.kv_slot_of_layer;
        let gdn_slot_of_layer = validated.gdn_slot_of_layer;
        let n_full = validated.n_full;
        let n_gdn = validated.n_gdn;
        // Preload per-GDN-slot small weights (backend-specific: stays here).
        let mut gdn_small: Vec<GdnSmall> = Vec::with_capacity(n_gdn);
        for l in layers.iter() {
            if let Some(gt) = l.gdn {
                // Preload small weights (F32/F16/BF16 only: block-quant
                // types cannot hold 4-wide conv rows or Hv-vectors).
                let load1d = |ti: usize, n: usize, what: &str| -> Res<Vec<f32>> {
                    let t = &m.tensors()[ti];
                    if !matches!(t.ty, 0 | 1 | 30) {
                        return Err(format!("{what} {}: type {} not supported (expected f32/f16/bf16)", t.name, t.type_name()));
                    }
                    let mut v = vec![0f32; n];
                    quant::dequant_row(t.ty, m.tensor_bytes(t), &mut v)
                        .map_err(|e| format!("{what} {}: {e}", t.name))?;
                    Ok(v)
                };
                let a = load1d(gt.a, hv, "ssm_a")?;
                let dt = load1d(gt.dt_bias, hv, "ssm_dt")?;
                let norm = load1d(gt.norm, dv, "ssm_norm")?;
                let ct = &m.tensors()[gt.conv1d];
                if !matches!(ct.ty, 0 | 1 | 30) {
                    return Err(format!("ssm_conv1d {}: type {} not supported (expected f32/f16/bf16)", ct.name, ct.type_name()));
                }
                let mut conv = vec![0f32; conv_dim * d_conv];
                let crow_bytes = ct.size_bytes as usize / conv_dim;
                for c in 0..conv_dim {
                    let row = &m.tensor_bytes(ct)[c * crow_bytes..(c + 1) * crow_bytes];
                    quant::dequant_row(ct.ty, row, &mut conv[c * d_conv..(c + 1) * d_conv])
                        .map_err(|e| format!("ssm_conv1d {}: {e}", ct.name))?;
                }
                gdn_small.push(GdnSmall { a, dt, norm, conv });
            }
        }
        Ok(Qwen35 {
            m, cfg, layers, tok_embd, vocab,
            output_norm: idx("output_norm.weight")?,
            output, output_bias: idx_opt("output.bias"),
            kv_cap,
            kv_k_codes: vec![0; n_full * kv_cap * kv_dim],
            kv_k_scales: vec![0; n_full * kv_cap * (kv_dim / 32)],
            kv_v_codes: vec![0; n_full * kv_cap * kv_dim],
            kv_v_scales: vec![0; n_full * kv_cap * (kv_dim / 32)],
            kv_slot_of_layer,
            hk, hv, dk, dv, key_dim, value_dim, conv_dim, d_conv,
            gdn_slot_of_layer,
            gdn_small,
            gdn_state: vec![0.0; n_gdn * hv * dv * dk],
            conv_hist: vec![0.0; n_gdn * (d_conv - 1) * conv_dim],
            state_pos: 0,
            state_snap: None,
            mtp_active: mtp.is_some() && std::env::var_os("SQUEEZE_NO_SPEC").is_none(),
            mtp,
            mtp_kv_k_codes: vec![0; kv_cap * kv_dim],
            mtp_kv_k_scales: vec![0; kv_cap * (kv_dim / 32)],
            mtp_kv_v_codes: vec![0; kv_cap * kv_dim],
            mtp_kv_v_scales: vec![0; kv_cap * (kv_dim / 32)],
            pending_h: vec![0.0; embd],
            mtp_hsave: vec![0.0; embd],
            pending_valid: false,
            concat2: vec![0.0; 2 * embd],
            mtp_logits: vec![0.0; vocab],
            n_rot,
            pbuf_x: Vec::new(), pbuf_h: Vec::new(), pbuf_tmp: Vec::new(),
            pbuf_qg: Vec::new(), pbuf_k: Vec::new(), pbuf_v: Vec::new(), pbuf_a: Vec::new(),
            pbuf_gate: Vec::new(), pbuf_up: Vec::new(), pbuf_qkvz: Vec::new(),
            pbuf_u: Vec::new(), pbuf_ba: Vec::new(), pbuf_z: Vec::new(),
            pbuf_post: Vec::new(), pbuf_o: Vec::new(), pbuf_cos: Vec::new(), pbuf_sin: Vec::new(),
            pbuf_bb: Vec::new(), pbuf_ab2: Vec::new(),
            x: vec![0.0; embd], h: vec![0.0; embd], tmp: vec![0.0; embd],
            qgate: vec![0.0; 2 * q_dim], k_full: vec![0.0; kv_dim], v_full: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            gate: vec![0.0; ff], up: vec![0.0; ff], mid: vec![0.0; ff],
            qkvz: vec![0.0; 2 * key_dim + 2 * value_dim], u_buf: vec![0.0; conv_dim],
            ba: vec![0.0; 2 * hv], zbuf: vec![0.0; value_dim],
            qkv_post: vec![0.0; conv_dim], o_buf: vec![0.0; value_dim],
            norm_w: vec![0.0; embd.max(hd).max(dv)],
            scores: vec![0.0; kv_cap],
            rope_cos: vec![0.0; n_rot / 2], rope_sin: vec![0.0; n_rot / 2],
            ws: quant::Workspace::new(), logits: vec![0.0; vocab],
        })
    }

    pub fn config(&self) -> &ArchConfig { &self.cfg }
    pub fn vocab(&self) -> usize { self.vocab }
    pub fn state_pos(&self) -> usize { self.state_pos }

    /// Zero all recurrent state (GDN matrices + conv histories + MTP
    /// KV/pending); KV rows are logically truncated (overwritten by replay
    /// from position 0).
    pub fn reset_state(&mut self) {
        // A snapshot taken before this reset describes the old state;
        // drop it so restore_state cannot resurrect it (audit F3-4).
        self.state_snap = None;
        for v in self.gdn_state.iter_mut() { *v = 0.0; }
        for v in self.conv_hist.iter_mut() { *v = 0.0; }
        for v in self.mtp_kv_k_codes.iter_mut() { *v = 0; }
        for v in self.mtp_kv_k_scales.iter_mut() { *v = 0; }
        for v in self.mtp_kv_v_codes.iter_mut() { *v = 0; }
        for v in self.mtp_kv_v_scales.iter_mut() { *v = 0; }
        self.pending_valid = false;
        self.state_pos = 0;
    }

    /// Snapshot recurrent state (+ MTP pending hidden) into the internal
    /// slot, for speculative-verify restore. MTP KV rows are NOT snapshotted:
    /// replay rewrites them by position (same trick as trunk KV garbage).
    pub fn snapshot_state(&mut self) {
        self.state_snap = Some((self.gdn_state.clone(), self.conv_hist.clone(), self.state_pos,
                                self.pending_h.clone(), self.pending_valid));
    }

    pub fn restore_state(&mut self) {
        if let Some((s, c, p, ph, pv)) = self.state_snap.take() {
            self.gdn_state = s;
            self.conv_hist = c;
            self.state_pos = p;
            self.pending_h = ph;
            self.pending_valid = pv;
        }
    }

    pub fn mtp_available(&self) -> bool { self.mtp_active }

    pub fn mtp_pending_h(&self) -> Option<&[f32]> {
        if self.mtp_active && self.pending_valid { Some(&self.pending_h[..]) } else { None }
    }

    /// One MTP block step: embed `token_id`, fuse with `h_prev` (trunk hidden
    /// at pos-1) via eh_proj, run the full-attention block (writing MTP KV at
    /// `pos`), return the post-shared_head_norm hidden (next step's h_prev).
    /// No LM head here — catch-up callers skip it (417 MB saved per token);
    /// `mtp_draft` adds the head and argmaxes.
    fn mtp_step(&mut self, token_id: u32, h_prev: &[f32], pos: usize) -> Res<()> {
        let mt = self.mtp.expect("mtp_step requires resolved MTP block");
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as usize;
        let eps = self.cfg.norm_rms_eps as f32;
        // embed token (dedicated nextn embed table if present, else trunk)
        let emb_ti = mt.embed_tokens.unwrap_or(self.tok_embd);
        {
            let t = &self.m.tensors()[emb_ti];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
        }
        do_rmsnorm(self.m, mt.enorm, eps, &self.x, &mut self.concat2[..embd], &mut self.norm_w)?;
        do_rmsnorm(self.m, mt.hnorm, eps, h_prev, &mut self.concat2[embd..], &mut self.norm_w)?;
        do_matvec(self.m, mt.eh_proj, &self.concat2[..], &mut self.x, &mut self.ws)?;
        let l = mt.layer;
        self.rope_tables(pos);
        do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, l.attn_q, &self.h, &mut self.qgate, &mut self.ws)?;
        do_matvec(self.m, l.attn_k, &self.h, &mut self.k_full, &mut self.ws)?;
        do_matvec(self.m, l.attn_v, &self.h, &mut self.v_full, &mut self.ws)?;
        if let Some(ti) = l.attn_q_norm {
            let t = &self.m.tensors()[ti];
            quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
            let w: Vec<f32> = self.norm_w[..hd].to_vec();
            for hh in 0..heads {
                qk_norm_inplace(&mut self.qgate[hh * 2 * hd..hh * 2 * hd + hd], &w, eps);
            }
        }
        if let Some(ti) = l.attn_k_norm {
            let t = &self.m.tensors()[ti];
            quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
            let w: Vec<f32> = self.norm_w[..hd].to_vec();
            for hh in 0..kv_heads {
                qk_norm_inplace(&mut self.k_full[hh * hd..(hh + 1) * hd], &w, eps);
            }
        }
        rope_partial_rotate(&mut self.qgate, heads, 2 * hd, self.n_rot, &self.rope_cos, &self.rope_sin);
        rope_partial_rotate(&mut self.k_full, kv_heads, hd, self.n_rot, &self.rope_cos, &self.rope_sin);
        let kv_off = pos * kv_dim;
        let kv_soff = pos * (kv_dim / 32);
        for c in 0..kv_dim / 32 {
            self.mtp_kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                &self.k_full[c * 32..(c + 1) * 32], &mut self.mtp_kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
            self.mtp_kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                &self.v_full[c * 32..(c + 1) * 32], &mut self.mtp_kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
        }
        let scale = (hd as f32).sqrt().recip();
        for head in 0..heads {
            let kvh = head / group;
            let qb = head * hd;
            for t in 0..=pos {
                let row = t * kv_dim;
                let srow = t * (kv_dim / 32);
                let s = kv_dot(&self.qgate[head * 2 * hd..head * 2 * hd + hd],
                               &self.mtp_kv_k_codes[row..row + kv_dim],
                               &self.mtp_kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                self.scores[t] = s * scale;
            }
            softmax(&mut self.scores[..=pos]);
            self.attn[qb..qb + hd].fill(0.0);
            for t in 0..=pos {
                let p = self.scores[t];
                if p == 0.0 { continue; }
                let row = t * kv_dim;
                let srow = t * (kv_dim / 32);
                let (dst, vc, vs) = (&mut self.attn[qb..qb + hd],
                                     &self.mtp_kv_v_codes[row..row + kv_dim],
                                     &self.mtp_kv_v_scales[srow..srow + kv_dim / 32]);
                kv_accum(dst, p, vc, vs, kvh * hd, hd);
            }
            for j in 0..hd {
                self.attn[qb + j] *= sigmoid(self.qgate[head * 2 * hd + hd + j]);
            }
        }
        do_matvec(self.m, l.attn_out, &self.attn, &mut self.tmp, &mut self.ws)?;
        for i in 0..embd { self.x[i] += self.tmp[i]; }
        do_rmsnorm(self.m, l.ffn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, l.ffn_gate, &self.h, &mut self.gate, &mut self.ws)?;
        do_matvec(self.m, l.ffn_up, &self.h, &mut self.up, &mut self.ws)?;
        for i in 0..ff {
            let gv = self.gate[i];
            self.mid[i] = silu(gv) * self.up[i];
        }
        do_matvec(self.m, l.ffn_down, &self.mid, &mut self.tmp, &mut self.ws)?;
        for i in 0..embd { self.x[i] += self.tmp[i]; }
        let norm_ti = mt.shared_head_norm.unwrap_or(self.output_norm);
        do_rmsnorm(self.m, norm_ti, eps, &self.x, &mut self.tmp, &mut self.norm_w)?;
        // h_out now lives in self.tmp; mtp_draft copies it (1 alloc/step,
        // same as the old tmp.clone()), catch-up callers skip the copy.
        Ok(())
    }

    /// Greedy MTP draft step: run the block for `token_id` at `pos` with
    /// previous hidden `h_prev`, project through the shared head, return
    /// (argmax token, h_out) for chaining the next draft step.
    pub fn mtp_draft(&mut self, token_id: u32, h_prev: &[f32], pos: usize) -> Res<(u32, Vec<f32>)> {
        if !self.mtp_active { return Err("mtp not available".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        let mt = self.mtp.expect("mtp_active implies resolved block");
        self.mtp_step(token_id, h_prev, pos)?;
        let embd = self.cfg.embedding_length as usize;
        let h_out = self.tmp[..embd].to_vec();
        let head_ti = mt.shared_head_head.unwrap_or(self.output);
        do_matvec(self.m, head_ti, &h_out, &mut self.mtp_logits, &mut self.ws)?;
        if head_ti == self.output {
            do_add_bias(self.m, self.output_bias, &mut self.mtp_logits, &mut self.ws.scratch)?;
        }
        Ok((crate::sample::argmax(&self.mtp_logits), h_out))
    }

    fn rope_tables(&mut self, pos: usize) {
        let n_rot = self.n_rot;
        let (freqs, attn) = self.cfg.rope_freqs(self.cfg.rope_freq_base, n_rot);
        for i in 0..n_rot / 2 {
            let ang = pos as f32 * freqs[i];
            self.rope_cos[i] = ang.cos() * attn;
            self.rope_sin[i] = ang.sin() * attn;
        }
    }

    /// One decode step. Returns borrowed logits (valid until next call).
    /// On any mid-forward error the recurrent state is reset (audit F3-4):
    /// layers fold sequentially in place, so an Err after partial folding
    /// would otherwise leave state_pos behind mutated state, and a retry
    /// at the same pos would double-fold early layers. Reset (zero state,
    /// state_pos=0) forces the caller's resume-or-reset logic to replay
    /// from scratch instead of trusting a torn state.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Res<&[f32]> {
        match self.forward_token_inner(token_id, pos) {
            Ok(()) => Ok(&self.logits),
            Err(e) => {
                self.reset_state();
                Err(e)
            }
        }
    }

    fn forward_token_inner(&mut self, token_id: u32, pos: usize) -> Res<()> {
        if pos >= self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        if token_id as usize >= self.vocab { return Err("token id out of vocab".into()); }
        if pos != self.state_pos {
            return Err(format!("qwen35 state_pos mismatch: pos {pos} != state_pos {} (reset_state first)", self.state_pos));
        }
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as usize;
        let eps = self.cfg.norm_rms_eps as f32;
        let (hk, hv, dk, dv) = (self.hk, self.hv, self.dk, self.dv);
        let (key_dim, value_dim, conv_dim) = (self.key_dim, self.value_dim, self.conv_dim);
        // embedding row
        {
            let t = &self.m.tensors()[self.tok_embd];
            let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
            let rb = embd / per as usize * bb as usize;
            let bytes = self.m.tensor_bytes(t);
            let row = &bytes[token_id as usize * rb..(token_id as usize + 1) * rb];
            quant::dequant_row(t.ty, row, &mut self.x).map_err(|e| e.to_string())?;
        }
        self.rope_tables(pos);
        for li in 0..self.layers.len() {
            let l = self.layers[li];
            do_rmsnorm(self.m, l.attn_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            if let Some(f) = l.full {
                do_matvec(self.m, f.attn_q, &self.h, &mut self.qgate, &mut self.ws)?;
                do_matvec(self.m, f.attn_k, &self.h, &mut self.k_full, &mut self.ws)?;
                do_matvec(self.m, f.attn_v, &self.h, &mut self.v_full, &mut self.ws)?;
                if let Some(ti) = f.attn_q_norm {
                    let t = &self.m.tensors()[ti];
                    quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                    let w: Vec<f32> = self.norm_w[..hd].to_vec();
                    for hh in 0..heads {
                        qk_norm_inplace(&mut self.qgate[hh * 2 * hd..hh * 2 * hd + hd], &w, eps);
                    }
                }
                if let Some(ti) = f.attn_k_norm {
                    let t = &self.m.tensors()[ti];
                    quant::dequant_row(t.ty, self.m.tensor_bytes(t), &mut self.norm_w[..hd]).map_err(|e| e.to_string())?;
                    let w: Vec<f32> = self.norm_w[..hd].to_vec();
                    for hh in 0..kv_heads {
                        qk_norm_inplace(&mut self.k_full[hh * hd..(hh + 1) * hd], &w, eps);
                    }
                }
                rope_partial_rotate(&mut self.qgate, heads, 2 * hd, self.n_rot, &self.rope_cos, &self.rope_sin);
                rope_partial_rotate(&mut self.k_full, kv_heads, hd, self.n_rot, &self.rope_cos, &self.rope_sin);
                let slot = self.kv_slot_of_layer[li].unwrap();
                let kv_off = (slot * self.kv_cap + pos) * kv_dim;
                let kv_soff = (slot * self.kv_cap + pos) * (kv_dim / 32);
                for c in 0..kv_dim / 32 {
                    self.kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                        &self.k_full[c * 32..(c + 1) * 32], &mut self.kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                    self.kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                        &self.v_full[c * 32..(c + 1) * 32], &mut self.kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                }
                let scale = (hd as f32).sqrt().recip();
                let start = match self.cfg.layer_window(li) {
                    Some(w) => (pos + 1).saturating_sub(w as usize),
                    None => 0,
                };
                // Parallel-heads decode attention (pool; bitwise vs serial;
                // sigmoid gate over qgate second halves applied in-job).
                if attn_par_on() && pos >= ATTN_PAR_MIN_POS && heads >= 2
                    && crate::pool::decode_threads() > 1 {
                    let lo = slot * self.kv_cap * kv_dim;
                    let so = slot * self.kv_cap * (kv_dim / 32);
                    run_attn_parallel(
                        self.qgate.as_ptr() as usize, 2 * heads * hd, 2 * hd, heads * hd,
                        unsafe { self.kv_k_codes.as_ptr().add(lo) } as usize,
                        unsafe { self.kv_k_scales.as_ptr().add(so) } as usize,
                        unsafe { self.kv_v_codes.as_ptr().add(lo) } as usize,
                        unsafe { self.kv_v_scales.as_ptr().add(so) } as usize,
                        self.attn.as_mut_ptr() as usize,
                        self.qgate.as_ptr() as usize, 2 * heads * hd,
                        self.kv_cap, kv_dim, hd, group,
                        pos, 0, 1, heads,
                        self.cfg.layer_window(li).unwrap_or(0) as usize,
                        scale, 0.0, true)?;
                } else {
                for head in 0..heads {
                    let kvh = head / group;
                    let qb = head * hd;
                    for t in start..=pos {
                        let row = (slot * self.kv_cap + t) * kv_dim;
                        let srow = (slot * self.kv_cap + t) * (kv_dim / 32);
                        let s = kv_dot(&self.qgate[head * 2 * hd..head * 2 * hd + hd],
                                       &self.kv_k_codes[row..row + kv_dim],
                                       &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                        self.scores[t] = s * scale;
                    }
                    softmax(&mut self.scores[start..=pos]);
                    self.attn[qb..qb + hd].fill(0.0);
                    for t in start..=pos {
                        let p = self.scores[t];
                        if p == 0.0 { continue; }
                        let row = (slot * self.kv_cap + t) * kv_dim;
                        let srow = (slot * self.kv_cap + t) * (kv_dim / 32);
                        let (dst, vc, vs) = (&mut self.attn[qb..qb + hd],
                                             &self.kv_v_codes[row..row + kv_dim],
                                             &self.kv_v_scales[srow..srow + kv_dim / 32]);
                        kv_accum(dst, p, vc, vs, kvh * hd, hd);
                    }
                    // Per-head sigmoid gate (second hd half of q rows).
                    for j in 0..hd {
                        self.attn[qb + j] *= sigmoid(self.qgate[head * 2 * hd + hd + j]);
                    }
                }
                }
                do_matvec(self.m, f.attn_out, &self.attn, &mut self.tmp, &mut self.ws)?;
                for i in 0..embd { self.x[i] += self.tmp[i]; }
            } else if let Some(gt) = l.gdn {
                let slot = self.gdn_slot_of_layer[li].unwrap();
                // Projections: qkv(z) + beta/alpha into scratch buffers.
                if let Some(ti) = gt.qkvz {
                    do_matvec(self.m, ti, &self.h, &mut self.qkvz, &mut self.ws)?;
                } else {
                    do_matvec(self.m, gt.qkv.unwrap(), &self.h, &mut self.u_buf, &mut self.ws)?;
                    do_matvec(self.m, gt.gate_z.unwrap(), &self.h, &mut self.zbuf, &mut self.ws)?;
                }
                if let Some(ti) = gt.beta_alpha {
                    do_matvec(self.m, ti, &self.h, &mut self.ba, &mut self.ws)?;
                } else {
                    do_matvec(self.m, gt.beta.unwrap(), &self.h, &mut self.ba[..hv], &mut self.ws)?;
                    do_matvec(self.m, gt.alpha.unwrap(), &self.h, &mut self.ba[hv..], &mut self.ws)?;
                }
                // Conv1d + SiLU over the flat pre-repeat [q|k|v] concat.
                {
                    let hist_off = slot * (self.d_conv - 1) * conv_dim;
                    let hist = &mut self.conv_hist[hist_off..hist_off + (self.d_conv - 1) * conv_dim];
                    let small = &self.gdn_small[slot];
                    if gt.qkvz.is_some() {
                        let u = &self.qkvz[..conv_dim];
                        conv1d_step(hist, u, &small.conv, &mut self.qkv_post);
                    } else {
                        let u = &self.u_buf[..];
                        conv1d_step(hist, u, &small.conv, &mut self.qkv_post);
                    }
                }
                // L2 norm q/k (q also scaled by 1/sqrt(dk)).
                let q_scale = (dk as f32).sqrt().recip();
                for kh in 0..hk {
                    let seg = &mut self.qkv_post[kh * dk..(kh + 1) * dk];
                    l2norm_inplace(seg, eps);
                    for v in seg.iter_mut() { *v *= q_scale; }
                    let segk = &mut self.qkv_post[key_dim + kh * dk..key_dim + (kh + 1) * dk];
                    l2norm_inplace(segk, eps);
                }
                // Recurrent scan, one head at a time (tiled key head hv % Hk).
                // All borrows are disjoint fields — slices, no per-head copies.
                for vh in 0..hv {
                    let kh = vh % hk;
                    let (alpha_dt, beta) = {
                        let small = &self.gdn_small[slot];
                        (small.a[vh] * softplus(self.ba[hv + vh] + small.dt[vh]), sigmoid(self.ba[vh]))
                    };
                    let st_off = ((slot * hv + vh) * dv) * dk;
                    let (qseg, kseg, vseg) = (
                        &self.qkv_post[kh * dk..(kh + 1) * dk],
                        &self.qkv_post[key_dim + kh * dk..key_dim + (kh + 1) * dk],
                        &self.qkv_post[2 * key_dim + vh * dv..2 * key_dim + (vh + 1) * dv],
                    );
                    let out_seg = &mut self.o_buf[vh * dv..(vh + 1) * dv];
                    gdn_step_head(&mut self.gdn_state[st_off..st_off + dv * dk], qseg, kseg, vseg,
                                  alpha_dt.exp(), beta, dk, dv, out_seg);
                    {
                        let (oseg, nw) = (&mut self.o_buf[vh * dv..(vh + 1) * dv], &self.gdn_small[slot].norm);
                        if gt.qkvz.is_some() {
                            let zseg = &self.qkvz[2 * key_dim + value_dim + vh * dv..2 * key_dim + value_dim + (vh + 1) * dv];
                            gated_rmsnorm_head(oseg, zseg, nw, eps);
                        } else {
                            let zseg = &self.zbuf[vh * dv..(vh + 1) * dv];
                            gated_rmsnorm_head(oseg, zseg, nw, eps);
                        }
                    }
                }
                do_matvec(self.m, gt.out, &self.o_buf, &mut self.tmp, &mut self.ws)?;
                for i in 0..embd { self.x[i] += self.tmp[i]; }
            }
            // ---- ffn (dense SwiGLU on every layer) ----
            do_rmsnorm(self.m, l.post_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
            do_matvec(self.m, l.ffn_gate, &self.h, &mut self.gate, &mut self.ws)?;
            do_matvec(self.m, l.ffn_up, &self.h, &mut self.up, &mut self.ws)?;
            for i in 0..ff {
                let gv = self.gate[i];
                self.mid[i] = silu(gv) * self.up[i];
            }
            do_matvec(self.m, l.ffn_down, &self.mid, &mut self.tmp, &mut self.ws)?;
            for i in 0..embd { self.x[i] += self.tmp[i]; }
        }
        // ---- final norm + lm head ----
        do_rmsnorm(self.m, self.output_norm, eps, &self.x, &mut self.h, &mut self.norm_w)?;
        do_matvec(self.m, self.output, &self.h, &mut self.logits, &mut self.ws)?;
        do_add_bias(self.m, self.output_bias, &mut self.logits, &mut self.ws.scratch)?;
        if self.mtp_active {
            // Catch-up: pair this token with the previous hidden row (shifted
            // pairing); self.h currently holds h_t — preserve it across the
            // scratch reuse inside mtp_step (mtp_hsave, no per-token alloc).
            self.mtp_hsave.copy_from_slice(&self.h[..]);
            if self.pending_valid {
                // Take pending_h out for the call (mtp_step never writes
                // it), restore on both paths — no per-token alloc.
                let prev = std::mem::take(&mut self.pending_h);
                let r = self.mtp_step(token_id, &prev, pos);
                self.pending_h = prev;
                r?;
            }
            self.pending_h.copy_from_slice(&self.mtp_hsave[..]);
            self.pending_valid = true;
        }
        self.state_pos += 1;
        Ok(())
    }

    fn forward_prompt_inner(&mut self, ids: &[u32], start_pos: usize, all_logits: bool) -> Res<Vec<f32>> {
        if ids.is_empty() { return Err("empty prompt".into()); }
        if start_pos != self.state_pos {
            return Err(format!("qwen35 state_pos mismatch: start_pos {start_pos} != state_pos {} (reset_state first)", self.state_pos));
        }
        if start_pos + ids.len() > self.kv_cap { return Err("kv cache capacity exceeded".into()); }
        const BLOCK_TOK: usize = 512;
        // Env-gated section timers (SQUEEZE_MTP_PROFILE=1): attn / gdn / ffn /
        // head buckets; remainder (embed, allocs, MTP catch-up) by subtraction.
        let prof = std::env::var_os("SQUEEZE_MTP_PROFILE").is_some();
        let prof_tfn = std::time::Instant::now();
        let (mut prof_attn, mut prof_gdn, mut prof_ffn, mut prof_head, mut prof_catchup) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut prof_tl: Option<std::time::Instant> = None;
        let mut prof_tc: Option<std::time::Instant> = None;
        let t_total = ids.len();
        let bt_cap = t_total.min(BLOCK_TOK);
        let embd = self.cfg.embedding_length as usize;
        let ff = self.cfg.feed_forward_length as usize;
        let hd = self.cfg.head_dim() as usize;
        let kv_dim = (self.cfg.head_count_kv * hd as u64) as usize;
        let heads = self.cfg.head_count as usize;
        let kv_heads = self.cfg.head_count_kv as usize;
        let group = (heads / kv_heads.max(1)) as usize;
        let q_dim = heads * hd;
        let eps = self.cfg.norm_rms_eps as f32;
        let (hk, hv, dk, dv) = (self.hk, self.hv, self.dk, self.dv);
        let (key_dim, value_dim, conv_dim) = (self.key_dim, self.value_dim, self.conv_dim);
        let n_rot = self.n_rot;
        // Persistent block buffers (take/putback): resize only zeroes when
        // growing; steady-state verify calls (bt=3) reuse without touching
        // the allocator. Every buffer is fully written before read below.
        let mut xbuf = std::mem::take(&mut self.pbuf_x); xbuf.resize(bt_cap * embd, 0.0);
        let mut hbuf = std::mem::take(&mut self.pbuf_h); hbuf.resize(bt_cap * embd, 0.0);
        let mut tmpbuf = std::mem::take(&mut self.pbuf_tmp); tmpbuf.resize(bt_cap * embd, 0.0);
        let mut qgbuf = std::mem::take(&mut self.pbuf_qg); qgbuf.resize(bt_cap * 2 * q_dim, 0.0);
        let mut kbuf = std::mem::take(&mut self.pbuf_k); kbuf.resize(bt_cap * kv_dim, 0.0);
        let mut vbuf = std::mem::take(&mut self.pbuf_v); vbuf.resize(bt_cap * kv_dim, 0.0);
        let mut abuf = std::mem::take(&mut self.pbuf_a); abuf.resize(bt_cap * q_dim, 0.0);
        let mut gatebuf = std::mem::take(&mut self.pbuf_gate); gatebuf.resize(bt_cap * ff, 0.0);
        let mut upbuf = std::mem::take(&mut self.pbuf_up); upbuf.resize(bt_cap * ff, 0.0);
        let mut qkvzbuf = std::mem::take(&mut self.pbuf_qkvz); qkvzbuf.resize(bt_cap * (2 * key_dim + 2 * value_dim), 0.0);
        let mut ubuf = std::mem::take(&mut self.pbuf_u); ubuf.resize(bt_cap * conv_dim, 0.0);
        let mut babuf = std::mem::take(&mut self.pbuf_ba); babuf.resize(bt_cap * 2 * hv, 0.0);
        let mut zbuf = std::mem::take(&mut self.pbuf_z); zbuf.resize(bt_cap * value_dim, 0.0);
        let mut postbuf = std::mem::take(&mut self.pbuf_post); postbuf.resize(bt_cap * conv_dim, 0.0);
        let mut obuf = std::mem::take(&mut self.pbuf_o); obuf.resize(bt_cap * value_dim, 0.0);
        let mut cosbuf = std::mem::take(&mut self.pbuf_cos); cosbuf.resize(bt_cap * (n_rot / 2), 0.0);
        let mut sinbuf = std::mem::take(&mut self.pbuf_sin); sinbuf.resize(bt_cap * (n_rot / 2), 0.0);
        let mut bb = std::mem::take(&mut self.pbuf_bb);
        let mut ab2 = std::mem::take(&mut self.pbuf_ab2);
        let mut all_out = if all_logits { vec![0f32; t_total * self.vocab] } else { Vec::new() };
        let mut last_logits: Vec<f32> = Vec::new();
        let mut offset = 0usize;
        while offset < t_total {
            let bt = (t_total - offset).min(BLOCK_TOK);
            let bstart = start_pos + offset;
            debug_assert_eq!(self.state_pos, bstart);
            // embedding rows + rope tables for this block
            {
                let t = &self.m.tensors()[self.tok_embd];
                let (per, bb, _) = crate::gguf::type_block(t.ty).unwrap();
                let rb = embd / per as usize * bb as usize;
                let bytes = self.m.tensor_bytes(t);
                let (freqs_main, attn_main) = self.cfg.rope_freqs(self.cfg.rope_freq_base, n_rot);
                for (idx, &id) in ids[offset..offset + bt].iter().enumerate() {
                    if id as usize >= self.vocab { return Err("token id out of vocab".into()); }
                    let row = &bytes[id as usize * rb..(id as usize + 1) * rb];
                    quant::dequant_row(t.ty, row, &mut xbuf[idx * embd..(idx + 1) * embd])
                        .map_err(|e| e.to_string())?;
                    let pos = bstart + idx;
                    for i in 0..n_rot / 2 {
                        let ang = pos as f32 * freqs_main[i];
                        cosbuf[idx * (n_rot / 2) + i] = ang.cos() * attn_main;
                        sinbuf[idx * (n_rot / 2) + i] = ang.sin() * attn_main;
                    }
                }
            }
            if offset == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                eprintln!("DBG emb x[0..4]={:?}", &xbuf[0..4]);
            }
            for li in 0..self.layers.len() {
                let l = self.layers[li];
                for t in 0..bt {
                    do_rmsnorm(self.m, l.attn_norm, eps, &xbuf[t * embd..(t + 1) * embd],
                               &mut hbuf[t * embd..(t + 1) * embd], &mut self.norm_w)?;
                }
                prof_tl = if prof { Some(std::time::Instant::now()) } else { None };
                if let Some(f) = l.full {
                    do_matmat(self.m, f.attn_q, &hbuf[..bt * embd], bt, &mut qgbuf[..bt * 2 * q_dim], &mut self.ws)?;
                    do_matmat(self.m, f.attn_k, &hbuf[..bt * embd], bt, &mut kbuf[..bt * kv_dim], &mut self.ws)?;
                    do_matmat(self.m, f.attn_v, &hbuf[..bt * embd], bt, &mut vbuf[..bt * kv_dim], &mut self.ws)?;
                    let qnw: Option<Vec<f32>> = match f.attn_q_norm {
                        Some(ti) => {
                            let tref = &self.m.tensors()[ti];
                            let mut w = vec![0.0f32; hd];
                            quant::dequant_row(tref.ty, self.m.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                            Some(w)
                        }
                        None => None,
                    };
                    let knw: Option<Vec<f32>> = match f.attn_k_norm {
                        Some(ti) => {
                            let tref = &self.m.tensors()[ti];
                            let mut w = vec![0.0f32; hd];
                            quant::dequant_row(tref.ty, self.m.tensor_bytes(tref), &mut w).map_err(|e| e.to_string())?;
                            Some(w)
                        }
                        None => None,
                    };
                    let slot = self.kv_slot_of_layer[li].unwrap();
                    let scale = (hd as f32).sqrt().recip();
                    for t in 0..bt {
                        let pos = bstart + t;
                        if let Some(w) = &qnw {
                            for hh in 0..heads {
                                let b0 = t * 2 * q_dim + hh * 2 * hd;
                                qk_norm_inplace(&mut qgbuf[b0..b0 + hd], w, eps);
                            }
                        }
                        if let Some(w) = &knw {
                            for hh in 0..kv_heads {
                                qk_norm_inplace(&mut kbuf[t * kv_dim + hh * hd..t * kv_dim + (hh + 1) * hd], w, eps);
                            }
                        }
                        rope_partial_rotate(&mut qgbuf[t * 2 * q_dim..(t + 1) * 2 * q_dim], heads, 2 * hd, n_rot,
                                            &cosbuf[t * (n_rot / 2)..(t + 1) * (n_rot / 2)],
                                            &sinbuf[t * (n_rot / 2)..(t + 1) * (n_rot / 2)]);
                        rope_partial_rotate(&mut kbuf[t * kv_dim..(t + 1) * kv_dim], kv_heads, hd, n_rot,
                                            &cosbuf[t * (n_rot / 2)..(t + 1) * (n_rot / 2)],
                                            &sinbuf[t * (n_rot / 2)..(t + 1) * (n_rot / 2)]);
                        let kv_off = (slot * self.kv_cap + pos) * kv_dim;
                        let kv_soff = (slot * self.kv_cap + pos) * (kv_dim / 32);
                        for c in 0..kv_dim / 32 {
                            self.kv_k_scales[kv_soff + c] = quant::quantize_q8_0_block(
                                &kbuf[t * kv_dim + c * 32..t * kv_dim + (c + 1) * 32],
                                &mut self.kv_k_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                            self.kv_v_scales[kv_soff + c] = quant::quantize_q8_0_block(
                                &vbuf[t * kv_dim + c * 32..t * kv_dim + (c + 1) * 32],
                                &mut self.kv_v_codes[kv_off + c * 32..kv_off + (c + 1) * 32]);
                        }
                    }
                    // Attention phase: all rows of this block are stored now
                    // (prep above is per-row independent), so attention can
                    // run as a second loop — serial below, pool-parallel
                    // (split over query rows, bitwise) above threshold.
                    let attn_work = bt.saturating_mul(bstart + bt / 2);
                    if attn_par_on() && attn_work >= ATTN_PAR_MIN_WORK
                        && crate::pool::prefill_threads() > 1 {
                        let lo = slot * self.kv_cap * kv_dim;
                        let so = slot * self.kv_cap * (kv_dim / 32);
                        run_attn_parallel(
                            qgbuf.as_ptr() as usize, 2 * q_dim, 2 * hd, q_dim,
                            unsafe { self.kv_k_codes.as_ptr().add(lo) } as usize,
                            unsafe { self.kv_k_scales.as_ptr().add(so) } as usize,
                            unsafe { self.kv_v_codes.as_ptr().add(lo) } as usize,
                            unsafe { self.kv_v_scales.as_ptr().add(so) } as usize,
                            abuf.as_mut_ptr() as usize,
                            qgbuf.as_ptr() as usize, 2 * q_dim,
                            self.kv_cap, kv_dim, hd, group,
                            bstart, 0, bt, heads,
                            self.cfg.layer_window(li).unwrap_or(0) as usize,
                            scale, 0.0, false)?;
                    } else {
                    for t in 0..bt {
                        let pos = bstart + t;
                        let start = match self.cfg.layer_window(li) {
                            Some(w) => (pos + 1).saturating_sub(w as usize),
                            None => 0,
                        };
                        for head in 0..heads {
                            let kvh = head / group;
                            for tt in start..=pos {
                                let row = (slot * self.kv_cap + tt) * kv_dim;
                                let srow = (slot * self.kv_cap + tt) * (kv_dim / 32);
                                let s = kv_dot(&qgbuf[t * 2 * q_dim + head * 2 * hd..t * 2 * q_dim + head * 2 * hd + hd],
                                               &self.kv_k_codes[row..row + kv_dim],
                                               &self.kv_k_scales[srow..srow + kv_dim / 32], kvh * hd, hd);
                                self.scores[tt] = s * scale;
                            }
                            softmax(&mut self.scores[start..=pos]);
                            let ab = t * q_dim + head * hd;
                            abuf[ab..ab + hd].fill(0.0);
                            for tt in start..=pos {
                                let p = self.scores[tt];
                                if p == 0.0 { continue; }
                                let row = (slot * self.kv_cap + tt) * kv_dim;
                                let srow = (slot * self.kv_cap + tt) * (kv_dim / 32);
                                let vc = &self.kv_v_codes[row..row + kv_dim];
                                let vs = &self.kv_v_scales[srow..srow + kv_dim / 32];
                                kv_accum(&mut abuf[ab..ab + hd], p, vc, vs, kvh * hd, hd);
                            }
                            for j in 0..hd {
                                abuf[ab + j] *= sigmoid(qgbuf[t * 2 * q_dim + head * 2 * hd + hd + j]);
                            }
                        }
                    }
                    }
                    do_matmat(self.m, f.attn_out, &abuf[..bt * q_dim], bt, &mut tmpbuf[..bt * embd], &mut self.ws)?;
                    for i in 0..bt * embd { xbuf[i] += tmpbuf[i]; }
                    if offset == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        eprintln!("DBG L{li} post-attn x[0..4]={:?}", &xbuf[0..4]);
                    }
                } else if let Some(gt) = l.gdn {
                    let slot = self.gdn_slot_of_layer[li].unwrap();
                    if let Some(ti) = gt.qkvz {
                        do_matmat(self.m, ti, &hbuf[..bt * embd], bt, &mut qkvzbuf[..bt * (2 * key_dim + 2 * value_dim)], &mut self.ws)?;
                    } else {
                        do_matmat(self.m, gt.qkv.unwrap(), &hbuf[..bt * embd], bt, &mut ubuf[..bt * conv_dim], &mut self.ws)?;
                        do_matmat(self.m, gt.gate_z.unwrap(), &hbuf[..bt * embd], bt, &mut zbuf[..bt * value_dim], &mut self.ws)?;
                    }
                    if let Some(ti) = gt.beta_alpha {
                        do_matmat(self.m, ti, &hbuf[..bt * embd], bt, &mut babuf[..bt * 2 * hv], &mut self.ws)?;
                    } else {
                        // Split beta/alpha land in babuf halves via two passes
                        // over a strided view: do them into temporary rows.
                        bb.resize(bt * hv, 0.0);
                        ab2.resize(bt * hv, 0.0);
                        do_matmat(self.m, gt.beta.unwrap(), &hbuf[..bt * embd], bt, &mut bb, &mut self.ws)?;
                        do_matmat(self.m, gt.alpha.unwrap(), &hbuf[..bt * embd], bt, &mut ab2, &mut self.ws)?;
                        for t in 0..bt {
                            babuf[t * 2 * hv..t * 2 * hv + hv].copy_from_slice(&bb[t * hv..(t + 1) * hv]);
                            babuf[t * 2 * hv + hv..t * 2 * hv + 2 * hv].copy_from_slice(&ab2[t * hv..(t + 1) * hv]);
                        }
                    }
                    let q_scale = (dk as f32).sqrt().recip();
                    let small = &self.gdn_small[slot];
                    for t in 0..bt {
                        // u_t: fused rows are [q|k|v|z], u is the conv_dim prefix.
                        let u_t: &[f32] = if gt.qkvz.is_some() {
                            &qkvzbuf[t * (2 * key_dim + 2 * value_dim)..t * (2 * key_dim + 2 * value_dim) + conv_dim]
                        } else {
                            &ubuf[t * conv_dim..(t + 1) * conv_dim]
                        };
                        {
                            let hist_off = slot * (self.d_conv - 1) * conv_dim;
                            let hist = &mut self.conv_hist[hist_off..hist_off + (self.d_conv - 1) * conv_dim];
                            conv1d_step(hist, u_t, &small.conv, &mut postbuf[t * conv_dim..(t + 1) * conv_dim]);
                        }
                        if li == 0 && t == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                            eprintln!("DBG L0 conv post[0..4]={:?} post[key..key+2]={:?} post[2key..2key+2]={:?}",
                                &postbuf[0..4], &postbuf[key_dim..key_dim + 2], &postbuf[2 * key_dim..2 * key_dim + 2]);
                        }
                        for kh in 0..hk {
                            let seg = &mut postbuf[t * conv_dim + kh * dk..t * conv_dim + (kh + 1) * dk];
                            l2norm_inplace(seg, eps);
                            for v in seg.iter_mut() { *v *= q_scale; }
                            let segk = &mut postbuf[t * conv_dim + key_dim + kh * dk..t * conv_dim + key_dim + (kh + 1) * dk];
                            l2norm_inplace(segk, eps);
                        }
                        for vh in 0..hv {
                            let kh = vh % hk;
                            let alpha = (small.a[vh] * softplus(babuf[t * 2 * hv + hv + vh] + small.dt[vh])).exp();
                            let beta = sigmoid(babuf[t * 2 * hv + vh]);
                            let st_off = ((slot * hv + vh) * dv) * dk;
                            let (qseg, kseg, vseg) = (
                                &postbuf[t * conv_dim + kh * dk..t * conv_dim + (kh + 1) * dk],
                                &postbuf[t * conv_dim + key_dim + kh * dk..t * conv_dim + key_dim + (kh + 1) * dk],
                                &postbuf[t * conv_dim + 2 * key_dim + vh * dv..t * conv_dim + 2 * key_dim + (vh + 1) * dv],
                            );
                            let oseg = &mut obuf[t * value_dim + vh * dv..t * value_dim + (vh + 1) * dv];
                            gdn_step_head(&mut self.gdn_state[st_off..st_off + dv * dk], qseg, kseg, vseg,
                                          alpha, beta, dk, dv, oseg);
                            let zseg: &[f32] = if gt.qkvz.is_some() {
                                &qkvzbuf[t * (2 * key_dim + 2 * value_dim) + 2 * key_dim + value_dim + vh * dv
                                         ..t * (2 * key_dim + 2 * value_dim) + 2 * key_dim + value_dim + (vh + 1) * dv]
                            } else {
                                &zbuf[t * value_dim + vh * dv..t * value_dim + (vh + 1) * dv]
                            };
                            gated_rmsnorm_head(oseg, zseg, &small.norm, eps);
                            if li == 0 && t == 0 && vh == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                                eprintln!("DBG L0 gated o[0..4]={:?}", &oseg[0..4]);
                            }
                            if li == 0 && t == 0 && vh < 4 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                                eprintln!("DBG L0 vh{vh} beta={beta} alpha={alpha} o0={}", oseg[0]);
                            }
                        }
                    }
                    do_matmat(self.m, gt.out, &obuf[..bt * value_dim], bt, &mut tmpbuf[..bt * embd], &mut self.ws)?;
                    if li == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        let (mut s1, mut s2) = (0f32, 0f32);
                        for v in &obuf[..value_dim] { s1 += *v; s2 += v * v; }
                        eprintln!("DBG L0 out tmp[0..4]={:?} obufsum={s1} obufss={s2}", &tmpbuf[0..4]);
                    }
                    for i in 0..bt * embd { xbuf[i] += tmpbuf[i]; }
                    if offset == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                        eprintln!("DBG L{li} post-gdn x[0..4]={:?}", &xbuf[0..4]);
                    }
                }
                if let Some(t) = prof_tl {
                    if l.full.is_some() { prof_attn += t.elapsed().as_secs_f64(); }
                    else { prof_gdn += t.elapsed().as_secs_f64(); }
                }
                prof_tl = if prof { Some(std::time::Instant::now()) } else { None };
                // ---- ffn ----
                for t in 0..bt {
                    do_rmsnorm(self.m, l.post_norm, eps, &xbuf[t * embd..(t + 1) * embd],
                               &mut hbuf[t * embd..(t + 1) * embd], &mut self.norm_w)?;
                }
                do_matmat(self.m, l.ffn_gate, &hbuf[..bt * embd], bt, &mut gatebuf[..bt * ff], &mut self.ws)?;
                do_matmat(self.m, l.ffn_up, &hbuf[..bt * embd], bt, &mut upbuf[..bt * ff], &mut self.ws)?;
                for i in 0..bt * ff {
                    let gv = gatebuf[i];
                    gatebuf[i] = silu(gv) * upbuf[i];
                }
                do_matmat(self.m, l.ffn_down, &gatebuf[..bt * ff], bt, &mut tmpbuf[..bt * embd], &mut self.ws)?;
                for i in 0..bt * embd { xbuf[i] += tmpbuf[i]; }
                if offset == 0 && std::env::var_os("SQUEEZE_DEBUG_LOGITS").is_some() {
                    for t in 0..bt {
                        eprintln!("DBG L{li} t{t} x[0..4]={:?}", &xbuf[t * embd..t * embd + 4]);
                    }
                }
                if let Some(t) = prof_tl { prof_ffn += t.elapsed().as_secs_f64(); }
            }
            prof_tl = if prof { Some(std::time::Instant::now()) } else { None };
            // ---- final norm (all rows: MTP catch-up needs every h row) ----
            for t in 0..bt {
                do_rmsnorm(self.m, self.output_norm, eps, &xbuf[t * embd..(t + 1) * embd],
                           &mut hbuf[t * embd..(t + 1) * embd], &mut self.norm_w)?;
            }
            if all_logits {
                let dst = &mut all_out[offset * self.vocab..(offset + bt) * self.vocab];
                do_matmat(self.m, self.output, &hbuf[..bt * embd], bt, dst, &mut self.ws)?;
                for t in 0..bt {
                    do_add_bias(self.m, self.output_bias,
                                &mut all_out[(offset + t) * self.vocab..(offset + t + 1) * self.vocab], &mut self.ws.scratch)?;
                }
            } else if offset + bt == t_total {
                let last = (bt - 1) * embd;
                let mut lg = vec![0f32; self.vocab];
                do_matvec(self.m, self.output, &hbuf[last..last + embd], &mut lg, &mut self.ws)?;
                do_add_bias(self.m, self.output_bias, &mut lg, &mut self.ws.scratch)?;
                last_logits = lg;
            }
            if let Some(t) = prof_tl { prof_head += t.elapsed().as_secs_f64(); }
            prof_tc = if prof { Some(std::time::Instant::now()) } else { None };
            if self.mtp_active {
                // Catch-up: shifted (token_t, h_{t-1}) pairs over this block;
                // first token of the sequence has no predecessor (skipped).
                for t in 0..bt {
                    if t == 0 {
                        // Take pending_h out for the call (mtp_step never
                        // writes it; overwritten after the loop from hbuf),
                        // restore on both paths — no per-token alloc.
                        if self.pending_valid {
                            let prev = std::mem::take(&mut self.pending_h);
                            let r = self.mtp_step(ids[offset + t], &prev, bstart + t);
                            self.pending_h = prev;
                            r?;
                        }
                    } else {
                        // hbuf is the taken-back prompt buffer (not a self
                        // field), so the row borrows directly — no alloc.
                        self.mtp_step(ids[offset + t], &hbuf[(t - 1) * embd..t * embd], bstart + t)?;
                    }
                }
                self.pending_h.copy_from_slice(&hbuf[(bt - 1) * embd..bt * embd]);
                self.pending_valid = true;
            }
            self.state_pos += bt;
            offset += bt;
        }
        if prof {
            if let Some(t) = prof_tc { prof_catchup += t.elapsed().as_secs_f64(); }
            let total = prof_tfn.elapsed().as_secs_f64();
            eprintln!("prompt_inner bt={} total={total:.4}s attn={prof_attn:.4} gdn={prof_gdn:.4} ffn={prof_ffn:.4} head={prof_head:.4} catchup={prof_catchup:.4} rest={:.4}",
                bt_cap, total - prof_attn - prof_gdn - prof_ffn - prof_head - prof_catchup);
        }
        // Put buffers back for reuse (dropped on any early-? error above).
        self.pbuf_x = xbuf; self.pbuf_h = hbuf; self.pbuf_tmp = tmpbuf;
        self.pbuf_qg = qgbuf; self.pbuf_k = kbuf; self.pbuf_v = vbuf; self.pbuf_a = abuf;
        self.pbuf_gate = gatebuf; self.pbuf_up = upbuf; self.pbuf_qkvz = qkvzbuf;
        self.pbuf_u = ubuf; self.pbuf_ba = babuf; self.pbuf_z = zbuf;
        self.pbuf_post = postbuf; self.pbuf_o = obuf; self.pbuf_cos = cosbuf; self.pbuf_sin = sinbuf;
        self.pbuf_bb = bb; self.pbuf_ab2 = ab2;
        if all_logits { Ok(all_out) } else { Ok(last_logits) }
    }

    pub fn forward_prompt(&mut self, ids: &[u32], start_pos: usize) -> Res<&[f32]> {
        // Reset-on-error (audit F3-4, same rationale as forward_token):
        // completed blocks have already advanced state_pos and folded
        // GDN state; a torn state must never be resumed silently.
        match self.forward_prompt_inner(ids, start_pos, false) {
            Ok(lg) => {
                self.logits = lg;
                Ok(&self.logits)
            }
            Err(e) => {
                self.reset_state();
                Err(e)
            }
        }
    }

    /// Logits for every input position ([T][vocab]). Advances state like any
    /// forward (incl. MTP catch-up); the server's MTP verify path snapshots
    /// before calling this and restores+replays on partial acceptance.
    pub fn forward_prompt_all(&mut self, ids: &[u32], start_pos: usize) -> Res<Vec<f32>> {
        match self.forward_prompt_inner(ids, start_pos, true) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.reset_state();
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x - y).abs() < tol, "idx{i}: {x} vs {y}");
        }
    }

    #[test]
    fn gdn_step_matches_numpy_oracle() {
        // Oracle: independent NumPy implementation of the HQ recurrent rule
        // (decay -> mem -> delta-write -> read), dk=dv=4 random fixture.
        let mut state: Vec<f32> = vec![
            0.152359, -0.519992, 0.375226, 0.470282,
            -0.975518, -0.651090, 0.063920, -0.158121,
            -0.008401, -0.426522, 0.439699, 0.388896,
            0.033015, 0.563621, 0.233755, -0.429646,
        ];
        let q = [0.368751f32, -0.958883, 0.878450, -0.049926];
        let k = [-0.184862f32, -0.680930, 1.222541, -0.154529];
        let v = [-0.428328f32, -0.352134, 0.532309, 0.365444];
        let mut out = [0f32; 4];
        gdn_step_head(&mut state, &q, &k, &v, 0.740818, 0.7, 4, 4, &mut out);
        approx(&state, &[
            0.236550, 0.070348, -0.539952, 0.451780,
            -0.607491, -0.058043, -0.714429, -0.020850,
            -0.001344, -0.298003, 0.293470, 0.292180,
            -0.026448, 0.230031, 0.509824, -0.360843,
        ], 1e-5);
        approx(&out, &[-0.477103, -0.794905, 0.528466, 0.235544], 1e-5);
    }

    #[test]
    fn conv1d_step_matches_numpy_oracle() {
        // C=3 channels, K=4 taps, two sequential steps (hist evolution).
        let w: Vec<f32> = vec![
            1.020460, -1.277833, 0.209049, -0.283885,
            -0.226325, -0.107799, -1.009993, -0.115966,
            -0.432607, 1.661500, 0.112893, -0.176315,
        ];
        let mut hist: Vec<f32> = vec![
            -0.140644, -0.334023, -0.527575,
            -0.195400, 0.240973, -0.119277,
            0.478879, -0.099901, 0.012130,
        ];
        let u1 = [1.545821f32, 0.545106, -0.505229];
        let mut out = [0f32; 3];
        conv1d_step(&mut hist, &u1, &w, &mut out);
        approx(&out, &[-0.102819, 0.045558, 0.063877], 1e-5);
        approx(&hist, &[
            -0.195400, 0.240973, -0.119277,
            0.478879, -0.099901, 0.012130,
            1.545821, 0.545106, -0.505229,
        ], 1e-5);
        let u2 = [-0.182839f32, 0.540525, 1.935088];
        conv1d_step(&mut hist, &u2, &w, &mut out);
        approx(&out, &[-0.171292, -0.224310, -0.136823], 1e-5);
        approx(&hist, &[
            0.478879, -0.099901, 0.012130,
            1.545821, 0.545106, -0.505229,
            -0.182839, 0.540525, 1.935088,
        ], 1e-5);
    }

    #[test]
    fn gdn_avx_paths_match_scalar() {
        // dk=dv=128 exercises the AVX paths; reference = scalar loops written
        // out here (independent of the dispatched implementations).
        let (dk, dv) = (128usize, 128usize);
        let pat = |seed: u32, i: usize| -> f32 {
            let mut s = seed.wrapping_add(i as u32 * 2654435761);
            s ^= s >> 13; s = s.wrapping_mul(2246822519); s ^= s >> 15;
            ((s >> 8) as f32) / 16777216.0 - 0.5
        };
        let mut state: Vec<f32> = (0..dv * dk).map(|i| pat(7, i) * 0.3).collect();
        let q: Vec<f32> = (0..dk).map(|i| pat(11, i)).collect();
        let k: Vec<f32> = (0..dk).map(|i| pat(13, i)).collect();
        let v: Vec<f32> = (0..dv).map(|i| pat(17, i)).collect();
        let mut expect = state.clone();
        for s in expect.iter_mut() { *s *= 0.9; }
        let mut expect_out = vec![0f32; dv];
        for vv in 0..dv {
            let row = &mut expect[vv * dk..(vv + 1) * dk];
            let mut mem = 0f32;
            for kk in 0..dk { mem += row[kk] * k[kk]; }
            let delta = 0.7f32 * (v[vv] - mem);
            let mut o = 0f32;
            for kk in 0..dk { row[kk] += k[kk] * delta; o += row[kk] * q[kk]; }
            expect_out[vv] = o;
        }
        let mut out = vec![0f32; dv];
        gdn_step_head(&mut state, &q, &k, &v, 0.9, 0.7, dk, dv, &mut out);
        // Default mode 3 is bit-exact by construction: assert equality.
        // (Under SQUEEZE_GDN_VEC=1/2/4 env this test would need tolerances;
        // the suite runs with no env override by default.)
        for i in 0..state.len() {
            assert_eq!(state[i], expect[i], "state[{i}] {} vs {}", state[i], expect[i]);
        }
        for i in 0..dv {
            assert_eq!(out[i], expect_out[i], "out[{i}] {} vs {}", out[i], expect_out[i]);
        }
        // conv1d AVX (C=64, K=4) vs scalar silu reference.
        let (c, kk) = (64usize, 4usize);
        let u: Vec<f32> = (0..c).map(|i| pat(23, i)).collect();
        let w: Vec<f32> = (0..c * kk).map(|i| pat(29, i) * 0.4).collect();
        let mut hist: Vec<f32> = (0..(kk - 1) * c).map(|i| pat(31, i) * 0.3).collect();
        let mut hist_ex = hist.clone();
        let mut out_c = vec![0f32; c];
        let mut out_ex = vec![0f32; c];
        conv1d_step(&mut hist, &u, &w, &mut out_c);
        for ch in 0..c {
            let mut acc = w[ch * kk + (kk - 1)] * u[ch];
            for j in 0..kk - 1 { acc += w[ch * kk + j] * hist_ex[j * c + ch]; }
            out_ex[ch] = silu(acc);
        }
        for i in 0..c {
            assert_eq!(out_c[i], out_ex[i], "conv[{i}] {} vs {}", out_c[i], out_ex[i]);
        }
        // gated rmsnorm + l2norm AVX vs scalar.
        let mut o: Vec<f32> = (0..128).map(|i| pat(37, i)).collect();
        let z: Vec<f32> = (0..128).map(|i| pat(41, i)).collect();
        let wn: Vec<f32> = (0..128).map(|i| pat(43, i) * 0.5 + 1.0).collect();
        let mut o_ex = o.clone();
        {
            let ms: f32 = o_ex.iter().map(|v| v * v).sum::<f32>() / o_ex.len() as f32;
            let inv = (ms + 1e-6).sqrt().recip();
            for i in 0..o_ex.len() { o_ex[i] *= inv * wn[i] * silu(z[i]); }
        }
        gated_rmsnorm_head(&mut o, &z, &wn, 1e-6);
        for i in 0..128 {
            assert_eq!(o[i], o_ex[i], "grn[{i}] {} vs {}", o[i], o_ex[i]);
        }
        let mut x: Vec<f32> = (0..128).map(|i| pat(47, i)).collect();
        let mut x_ex = x.clone();
        {
            let ss: f32 = x_ex.iter().map(|v| v * v).sum();
            let inv = (ss + 1e-6).sqrt().recip();
            for v in x_ex.iter_mut() { *v *= inv; }
        }
        l2norm_inplace(&mut x, 1e-6);
        for i in 0..128 {
            assert_eq!(x[i], x_ex[i], "l2[{i}] {} vs {}", x[i], x_ex[i]);
        }
    }

    /// Batched prompt vs token loop on the tiny fixture (final-quality
    /// lane Q): both paths fold the same gdn_step_head sequentially, so
    /// this pins prompt-blocked vs decode equality (matmat projections
    /// may reassociate vs matvec — measured bound, argmax must agree).
    #[test]
    fn prompt_matches_token_loop_tiny() {
        let path = "/home/sk/inference-research/test-fixtures/tiny-qwen35-fused.gguf";
        assert!(std::path::Path::new(path).exists(),
            "tiny qwen35 fixture missing at {path} — regenerate: python3 /home/sk/inference-research/test-fixtures/mk_qwen35_tiny.py");
        let m = crate::gguf::Model::open(std::path::Path::new(path)).unwrap();
        let ids = [72u32, 101, 108, 108, 111];
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut batched = Qwen35::new(&m, cfg, 64).unwrap();
        let lb = batched.forward_prompt(&ids, 0).unwrap().to_vec();
        let cfg = crate::config::ArchConfig::from_model(&m).unwrap();
        let mut tok = Qwen35::new(&m, cfg, 64).unwrap();
        let mut lt = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            lt = tok.forward_token(id, i).unwrap().to_vec();
        }
        let maxdiff = lb.iter().zip(&lt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("qwen35 tiny prompt-vs-tokenloop argmax batched={} token={} maxdiff={maxdiff}",
            crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert_eq!(crate::sample::argmax(&lb), crate::sample::argmax(&lt));
        assert!(maxdiff < 5e-5, "prompt-vs-tokenloop maxdiff {maxdiff} outside measured class (measured 6.1e-6)");
    }

    #[test]
    fn l2norm_and_gated_norm_known() {
        let mut x = [3.0f32, 4.0];
        l2norm_inplace(&mut x, 0.0);
        approx(&x, &[0.6, 0.8], 1e-6);
        let mut o = [2.0f32, 2.0];
        gated_rmsnorm_head(&mut o, &[1.0, -1.0], &[1.0, 1.0], 0.0);
        // silu(1)=0.7310586, silu(-1)=-0.2689414; normed o = [1,1].
        approx(&o, &[0.7310586, -0.2689414], 1e-6);
    }

    #[test]
    fn rope_partial_known() {
        // hd=8, n_rot=4 (half=2): pairs (0,2) and (1,3) rotated, rest intact.
        let mut v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope_partial_rotate(&mut v, 1, 8, 4, &[1.0, 0.0], &[0.0, 1.0]);
        approx(&v, &[1.0, -4.0, 3.0, 2.0, 5.0, 6.0, 7.0, 8.0], 1e-6);
    }
}
