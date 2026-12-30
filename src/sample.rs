//! Sampling: greedy / temperature / top-k / top-p over logits.
//! Scratch probability buffer reused across calls (no per-token allocation
//! after first call). RNG: xorshift64* (deterministic per seed).

#[derive(Clone, Debug)]
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    state: u64,
    probs: Vec<f32>,
    order: Vec<u32>,
    pen_logits: Vec<f32>,
    pen_mark: Vec<u32>,
    pen_seen: Vec<u32>,
    pen_count: Vec<u32>,
    pen_epoch: u32,
}

impl Sampler {
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64, repeat_penalty: f32) -> Self {
        Sampler {
            temperature, top_k, top_p, repeat_penalty,
            presence_penalty: 0.0, frequency_penalty: 0.0,
            state: seed ^ 0x9e3779b97f4a7c15,
            probs: Vec::new(), order: Vec::new(), pen_logits: Vec::new(),
            pen_mark: Vec::new(), pen_seen: Vec::new(), pen_count: Vec::new(), pen_epoch: 0,
        }
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn set_penalties(&mut self, presence_penalty: f32, frequency_penalty: f32) {
        self.presence_penalty = presence_penalty;
        self.frequency_penalty = frequency_penalty;
    }

    /// Sample with penalties applied:
    /// - OpenAI presence/frequency penalties (additive, generated tokens
    ///   only): logit -= presence + frequency * count_in_generated.
    /// - llama.cpp-style repeat penalty (unique tokens in prompt+gen
    ///   `history`): logit>0 divided, logit<=0 multiplied.
    /// Additive penalties apply first, then the multiplicative repeat
    /// penalty. All-zero penalties are an exact no-op (plain sample()).
    pub fn sample_penalized(&mut self, logits: &[f32], history: &[u32], generated: &[u32]) -> u32 {
        if logits.is_empty()
            || (self.repeat_penalty == 1.0 && self.presence_penalty == 0.0 && self.frequency_penalty == 0.0) {
            return self.sample(logits);
        }
        self.pen_logits.clear();
        self.pen_logits.extend_from_slice(logits);
        if self.pen_mark.len() < logits.len() {
            self.pen_mark.resize(logits.len(), 0);
            self.pen_seen.resize(logits.len(), 0);
            self.pen_count.resize(logits.len(), 0);
        }
        self.pen_epoch = self.pen_epoch.wrapping_add(1);
        if self.pen_epoch == 0 {
            self.pen_mark.iter_mut().for_each(|m| *m = 0);
            self.pen_seen.iter_mut().for_each(|m| *m = 0);
            self.pen_epoch = 1;
        }
        let epoch = self.pen_epoch;
        // OpenAI additive penalties from GENERATED-token counts.
        if self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 {
            let mut uniq: Vec<usize> = Vec::new();
            for &tid in generated {
                let t = tid as usize;
                if t < self.pen_logits.len() {
                    if self.pen_seen[t] != epoch {
                        self.pen_seen[t] = epoch;
                        self.pen_count[t] = 1;
                        uniq.push(t);
                    } else {
                        self.pen_count[t] += 1;
                    }
                }
            }
            for t in uniq {
                let adj = self.presence_penalty + self.frequency_penalty * self.pen_count[t] as f32;
                self.pen_logits[t] -= adj;
            }
        }
        if self.repeat_penalty != 1.0 {
            for &tid in history {
                let t = tid as usize;
                if t < self.pen_logits.len() && self.pen_mark[t] != epoch {
                    self.pen_mark[t] = epoch;
                    let l = &mut self.pen_logits[t];
                    if *l > 0.0 { *l /= self.repeat_penalty; } else { *l *= self.repeat_penalty; }
                }
            }
        }
        let pen = std::mem::take(&mut self.pen_logits);
        let r = self.sample(&pen);
        self.pen_logits = pen;
        r
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 || logits.is_empty() {
            return argmax(logits);
        }
        let n = logits.len();
        self.probs.clear();
        self.probs.resize(n, 0.0);
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / self.temperature;
        let mut sum = 0.0f32;
        for (p, &l) in self.probs.iter_mut().zip(logits) {
            *p = ((l - max) * inv_t).exp();
            sum += *p;
        }
        if !(sum > 0.0) || !sum.is_finite() { return argmax(logits); }
        for p in self.probs.iter_mut() { *p /= sum; }

        if self.top_k > 0 && self.top_k < n {
            self.order.clear();
            self.order.extend(0..n as u32);
            self.order.select_nth_unstable_by(self.top_k, |&a, &b| {
                self.probs[b as usize].partial_cmp(&self.probs[a as usize]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let keep_from = self.order[self.top_k] as usize;
            let thresh = self.probs[keep_from];
            for p in self.probs.iter_mut() { if *p < thresh { *p = 0.0; } }
        }
        if self.top_p < 1.0 {
            self.order.clear();
            self.order.extend(0..n as u32);
            self.order.sort_unstable_by(|&a, &b| {
                self.probs[b as usize].partial_cmp(&self.probs[a as usize]).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut cum = 0.0f32;
            for &idx in &self.order {
                cum += self.probs[idx as usize];
                if cum > self.top_p { self.probs[idx as usize] = 0.0; }
            }
        }
        let total: f32 = self.probs.iter().sum();
        if !(total > 0.0) { return argmax(logits); }
        let mut r = (self.next_f64() as f32) * total;
        for (i, &p) in self.probs.iter().enumerate() {
            r -= p;
            if r <= 0.0 { return i as u32; }
        }
        argmax(logits)
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn greedy_and_temp_bounds() {
        let logits = [0.0f32, 1.0, 3.0, 2.0];
        let mut g = Sampler::new(0.0, 0, 1.0, 42, 1.0);
        assert_eq!(g.sample(&logits), 2);
        let mut s = Sampler::new(0.7, 0, 1.0, 42, 1.0);
        for _ in 0..50 { assert!(s.sample(&logits) < 4); }
    }
    #[test]
    fn topk1_equals_greedy() {
        let logits = [0.0f32, 1.0, 3.0, 2.0];
        let mut s = Sampler::new(1.0, 1, 1.0, 7, 1.0);
        assert_eq!(s.sample(&logits), 2);
    }
    #[test]
    fn repeat_penalty_diverts_greedy() {
        let logits = [2.0f32, 1.0, 0.0];
        let mut s = Sampler::new(0.0, 0, 1.0, 1, 3.0);
        // token0 in history: 2.0/3 < 1.0 -> picks token1
        assert_eq!(s.sample_penalized(&logits, &[0], &[]), 1);
        // negative logit multiplied: token1 logit -1 *3 = -3 -> token0 stays argmax
        let logits2 = [0.5f32, -1.0, -2.0];
        assert_eq!(s.sample_penalized(&logits2, &[1], &[]), 0);
        // penalty 1.0 is a no-op identical to sample()
        let mut s1 = Sampler::new(0.0, 0, 1.0, 1, 1.0);
        assert_eq!(s1.sample_penalized(&logits, &[0], &[]), 0);
    }
    #[test]
    fn presence_frequency_penalties_generated_only() {
        let logits = [2.0f32, 1.9, 0.0];
        // presence: generated token0 penalized below token1
        let mut s = Sampler::new(0.0, 0, 1.0, 1, 1.0);
        s.set_penalties(1.0, 0.0);
        assert_eq!(s.sample_penalized(&logits, &[0, 1, 2], &[0]), 1);
        // prompt-only presence must NOT penalize (generated-only semantics)
        assert_eq!(s.sample_penalized(&logits, &[0, 1, 2], &[]), 0);
        // frequency scales with count: 2 occurrences * 0.6 = 1.2 off
        let mut s2 = Sampler::new(0.0, 0, 1.0, 1, 1.0);
        s2.set_penalties(0.0, 0.6);
        assert_eq!(s2.sample_penalized(&logits, &[0], &[0, 0]), 1);
        assert_eq!(s2.sample_penalized(&logits, &[0], &[0]), 1); // 2.0-0.6=1.4 < 1.9
        assert_eq!(s2.sample_penalized(&logits, &[0], &[2, 2]), 0); // others penalized, 0 stays top
        // zero penalties: identical to plain sample (RNG stream preserved)
        let mut a = Sampler::new(0.8, 0, 1.0, 5, 1.0);
        let mut b = Sampler::new(0.8, 0, 1.0, 5, 1.0);
        for _ in 0..10 {
            assert_eq!(a.sample_penalized(&logits, &[0, 1], &[0]), b.sample(&logits));
        }
    }
    #[test]
    fn deterministic_seed() {
        let logits = [0.0f32, 1.0, 3.0, 2.0, 0.5];
        let mut a = Sampler::new(0.8, 0, 0.95, 99, 1.0);
        let mut b = Sampler::new(0.8, 0, 0.95, 99, 1.0);
        for _ in 0..20 { assert_eq!(a.sample(&logits), b.sample(&logits)); }
    }
}
