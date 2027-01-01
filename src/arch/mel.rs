//! Whisper log-mel frontend + WAV reader (CPU, std-only).
//!
//! Spec (whisper.cpp / OpenAI `whisper/audio.py`, cross-validated in
//! `../asr-research/REPORT.md` §2 against the saved `mel_A.npy`
//! fixture): 16 kHz mono, 400-sample Hann-periodic frames, hop 160,
//! reflect-pad 200 samples each side of a 480000-sample (30 s) window,
//! power spectrum -> Slaney mel filterbank -> log10, clamp at
//! (global max - 8), `(x + 4) / 4`. Exactly 3000 frames per window.
//!
//! FFT-400 is hand-rolled mixed-radix Cooley-Tukey (400 = 16 x 25):
//! DFT-16 stages, a twiddle pass, then DFT-25 stages, all in f64
//! internally. Direct small DFTs for the 16/25 kernels keep the
//! decomposition obviously correct (unit-tested vs a naive DFT-400).

pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const WINDOW_SAMPLES: usize = 480000; // 30 s
pub const N_FRAMES: usize = 3000;

/// Precomputed twiddle tables for the 16x25 decomposition.
struct FftTables {
    w16: [[(f64, f64); 16]; 16],
    w25: [[(f64, f64); 25]; 25],
    /// exp(-2*pi*i*n2*k1/400) for n2 in 0..25, k1 in 0..16.
    tw: [[(f64, f64); 16]; 25],
}

fn fft_tables() -> FftTables {
    let mk = |n: f64, a: usize, b: usize| {
        let ang = -2.0 * std::f64::consts::PI * (a * b) as f64 / n;
        (ang.cos(), ang.sin())
    };
    let mut w16 = [[(0.0, 0.0); 16]; 16];
    for a in 0..16 { for b in 0..16 { w16[a][b] = mk(16.0, a, b); } }
    let mut w25 = [[(0.0, 0.0); 25]; 25];
    for a in 0..25 { for b in 0..25 { w25[a][b] = mk(25.0, a, b); } }
    let mut tw = [[(0.0, 0.0); 16]; 25];
    for n2 in 0..25 { for k1 in 0..16 { tw[n2][k1] = mk(400.0, n2, k1); } }
    FftTables { w16, w25, tw }
}

/// Power spectrum (bins 0..=200) of one windowed 400-sample frame.
fn fft400_power(tab: &FftTables, x: &[f32; N_FFT], out: &mut [f32; 201]) {
    // Stage A: DFT16 over n1 for each n2 (index n = n1*25 + n2).
    let mut a = [(0.0f64, 0.0f64); 400]; // [k1][n2]
    for n2 in 0..25 {
        for k1 in 0..16 {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for n1 in 0..16 {
                let v = x[n1 * 25 + n2] as f64;
                let (wr, wi) = tab.w16[n1][k1];
                re += v * wr;
                im += v * wi;
            }
            a[k1 * 25 + n2] = (re, im);
        }
    }
    // Stage B: twiddle w^{n2*k1}.
    for n2 in 0..25 {
        for k1 in 0..16 {
            let (re, im) = a[k1 * 25 + n2];
            let (wr, wi) = tab.tw[n2][k1];
            a[k1 * 25 + n2] = (re * wr - im * wi, re * wi + im * wr);
        }
    }
    // Stage C: DFT25 over n2 for each k1 -> X[k2*16 + k1] (full 400
    // bins in scratch; caller keeps the first 201).
    let mut full = [0.0f32; 400];
    for k1 in 0..16 {
        for k2 in 0..25 {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for n2 in 0..25 {
                let (vr, vi) = a[k1 * 25 + n2];
                let (wr, wi) = tab.w25[n2][k2];
                re += vr * wr - vi * wi;
                im += vr * wi + vi * wr;
            }
            full[k2 * 16 + k1] = (re * re + im * im) as f32;
        }
    }
    out.copy_from_slice(&full[..201]);
}

/// Slaney mel filterbank, row-major [n_mel][n_fft/2+1]
/// (linear <1000 Hz slope 3/200, log step log(6.4)/27 above, area
/// norm 2/(f_r - f_l); matches whisper.cpp's stored filters).
pub fn slaney_filterbank(n_mel: usize, n_fft: usize, sr: f64) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let lin_slope = 3.0 / 200.0;
    let min_log_hz = 1000.0f64;
    let min_log_mel = min_log_hz * lin_slope;
    let log_step = (6.4f64).ln() / 27.0;
    let hz_to_mel = |f: f64| if f < min_log_hz { f * lin_slope } else { min_log_mel + (f / min_log_hz).ln() / log_step };
    let mel_to_hz = |m: f64| if m < min_log_mel { m / lin_slope } else { min_log_hz * ((m - min_log_mel) * log_step).exp() };
    let (m_lo, m_hi) = (hz_to_mel(0.0), hz_to_mel(sr / 2.0));
    let pts: Vec<f64> = (0..n_mel + 2)
        .map(|i| mel_to_hz(m_lo + (m_hi - m_lo) * i as f64 / (n_mel + 1) as f64))
        .collect();
    let mut fb = vec![0.0f32; n_mel * bins];
    for m in 0..n_mel {
        let (fl, fc, fr) = (pts[m], pts[m + 1], pts[m + 2]);
        let enorm = 2.0 / (fr - fl).max(1e-30);
        for (k, f) in fb[m * bins..(m + 1) * bins].iter_mut().enumerate() {
            let hz = k as f64 * sr / n_fft as f64;
            let w = if hz >= fl && hz <= fc {
                (hz - fl) / (fc - fl).max(1e-30)
            } else if hz > fc && hz <= fr {
                (fr - hz) / (fr - fc).max(1e-30)
            } else { 0.0 };
            *f = (w * enorm) as f32;
        }
    }
    fb
}

/// Log-mel for one <=30 s window of 16 kHz samples.
/// `filters` is row-major [n_mel][201]. Returns [3000][n_mel].
pub fn log_mel_window(samples: &[f32], filters: &[f32], n_mel: usize) -> Result<Vec<f32>, String> {
    let bins = N_FFT / 2 + 1;
    if filters.len() != n_mel * bins {
        return Err(format!("mel: filterbank len {} != n_mel {n_mel} * {bins}", filters.len()));
    }
    // pad_or_trim to 30 s, then reflect-pad 200 each side (center STFT).
    let mut x = vec![0.0f32; WINDOW_SAMPLES];
    let n = samples.len().min(WINDOW_SAMPLES);
    x[..n].copy_from_slice(&samples[..n]);
    let mut padded = vec![0.0f32; WINDOW_SAMPLES + N_FFT];
    padded[N_FFT / 2..N_FFT / 2 + WINDOW_SAMPLES].copy_from_slice(&x);
    for i in 0..N_FFT / 2 {
        padded[i] = x[N_FFT / 2 - i];
        padded[N_FFT / 2 + WINDOW_SAMPLES + i] = x[WINDOW_SAMPLES - 1 - i];
    }
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos())) as f32)
        .collect();
    let mut mel = vec![0.0f32; N_FRAMES * n_mel];
    let nthreads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(12).max(1);
    let tab = &fft_tables();
    let work = |out: &mut [f32], f0: usize| {
        let mut frame = [0.0f32; N_FFT];
        let mut power = [0.0f32; 201];
        for (i, slot) in out.chunks_mut(n_mel).enumerate() {
            let t = f0 + i;
            for j in 0..N_FFT {
                frame[j] = padded[t * HOP + j] * hann[j];
            }
            fft400_power(tab, &frame, &mut power);
            for m in 0..n_mel {
                let row = &filters[m * bins..(m + 1) * bins];
                let mut acc = 0.0f32;
                for k in 0..bins {
                    acc += row[k] * power[k];
                }
                slot[m] = acc;
            }
        }
    };
    if nthreads > 1 {
        let chunk = N_FRAMES.div_ceil(nthreads);
        std::thread::scope(|s| {
            for (ci, part) in mel.chunks_mut(chunk * n_mel).enumerate() {
                let f0 = ci * chunk;
                s.spawn(move || work(part, f0));
            }
        });
    } else {
        work(&mut mel, 0);
    }
    // log10(max(mel, 1e-10)), clamp to (max - 8), (x + 4) / 4.
    let mut mx = f32::NEG_INFINITY;
    for v in mel.iter_mut() {
        *v = v.max(1e-10).log10();
        if *v > mx { mx = *v; }
    }
    let floor = mx - 8.0;
    for v in mel.iter_mut() {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
    Ok(mel)
}

/// Parse a PCM16 mono 16 kHz WAV from bytes. Anything else is a loud
/// error (resampling / other formats are out of scope for v1).
pub fn parse_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let rd16 = |o: usize| -> Result<u16, String> {
        bytes.get(o..o + 2).map(|s| u16::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| "wav: truncated".to_string())
    };
    let rd32 = |o: usize| -> Result<u32, String> {
        bytes.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| "wav: truncated".to_string())
    };
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("wav: not a RIFF/WAVE file".into());
    }
    let (mut fmt, mut data): (Option<(u16, u16, u32, u16)>, Option<&[u8]>) = (None, None);
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = rd32(pos + 4)? as usize;
        let start = pos + 8;
        let end = start.checked_add(size).ok_or("wav: chunk size overflow")?;
        if end > bytes.len() { return Err("wav: chunk overruns file".into()); }
        match id {
            b"fmt " => {
                if size < 16 { return Err("wav: fmt chunk too small".into()); }
                fmt = Some((rd16(start)?, rd16(start + 2)?, rd32(start + 4)?, rd16(start + 14)?));
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        pos = end + (size & 1);
    }
    let (format, channels, rate, bits) = fmt.ok_or("wav: missing fmt chunk")?;
    if format != 1 || channels != 1 || rate != SAMPLE_RATE as u32 || bits != 16 {
        return Err(format!(
            "wav: unsupported format (format={format}, channels={channels}, \
             sample_rate={rate}, bits={bits}); want PCM16 mono 16000 Hz \
             (resampling is not supported in v1)"));
    }
    let data = data.ok_or("wav: missing data chunk")?;
    if data.len() % 2 != 0 { return Err("wav: odd PCM16 data length".into()); }
    Ok(data.chunks_exact(2)
        .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as f32 / 32768.0)
        .collect())
}

pub fn read_wav_file(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_wav(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 1.0
    }

    #[test]
    fn fft400_matches_naive_dft() {
        let tab = fft_tables();
        let mut seed = 0x1234_5678u64;
        let mut x = [0.0f32; N_FFT];
        for v in &mut x { *v = lcg(&mut seed); }
        let mut got = [0.0f32; 201];
        fft400_power(&tab, &x, &mut got);
        for k in 0..201usize {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, &v) in x.iter().enumerate() {
                let ang = -2.0 * std::f64::consts::PI * k as f64 * n as f64 / N_FFT as f64;
                re += v as f64 * ang.cos();
                im += v as f64 * ang.sin();
            }
            let want = (re * re + im * im) as f32;
            let tol = 1e-3 * want.max(1.0);
            assert!((got[k] - want).abs() <= tol, "bin {k}: got {} want {want}", got[k]);
        }
    }

    #[test]
    fn silence_mel_is_floor() {
        let fb = slaney_filterbank(80, N_FFT, 16000.0);
        let mel = log_mel_window(&[0.0; 16000], &fb, 80).expect("mel");
        assert_eq!(mel.len(), N_FRAMES * 80);
        for &v in &mel {
            assert!((v + 1.5).abs() < 1e-6, "silence mel {v} != -1.5");
        }
    }

    /// Minimal .npy (f64, C-order) reader for the persisted fixture.
    fn read_npy_f64(path: &std::path::Path) -> (Vec<usize>, Vec<f64>) {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(&b[0..6], b"\x93NUMPY", "bad npy magic");
        let hlen = u16::from_le_bytes(b[8..10].try_into().unwrap()) as usize;
        let header = String::from_utf8_lossy(&b[10..10 + hlen]).into_owned();
        assert!(header.contains("<f8"), "want f64 npy: {header}");
        let shape_s = header.split('(').nth(1).and_then(|s| s.split(')').next()).expect("shape");
        let shape: Vec<usize> = shape_s.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let data = &b[10 + hlen..];
        let vals: Vec<f64> = data.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        (shape, vals)
    }

    #[test]
    fn mel_matches_saved_fixture() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../test-fixtures");
        let samples = read_wav_file(&dir.join("jfk.wav")).expect("jfk fixture");
        let fb = slaney_filterbank(80, N_FFT, 16000.0);
        let mel = log_mel_window(&samples, &fb, 80).expect("mel");
        let (shape, refv) = read_npy_f64(&dir.join("mel_A.npy"));
        assert_eq!(shape, vec![80, 4101]);
        let mut maxdiff = 0.0f32;
        for t in 0..N_FRAMES {
            for m in 0..80 {
                let want = refv[m * 4101 + t] as f32;
                let d = (mel[t * 80 + m] - want).abs();
                if d > maxdiff { maxdiff = d; }
            }
        }
        eprintln!("mel vs mel_A fixture: max abs diff = {maxdiff:.3e}");
        // Criterion: f32 pipeline vs the float64 prototype fixture;
        // log10 compression keeps this ~1e-5 class (measured, printed
        // above). 1e-3 leaves >10x headroom over the measured value.
        assert!(maxdiff < 1e-3, "mel fixture maxdiff {maxdiff}");
    }
}
