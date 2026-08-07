use rand::Rng;
use crate::sdr::SDR;

#[derive(Clone)]
pub struct TRN {
    pub sdrs: Vec<SDR>,
    pub token_to_idx: std::collections::HashMap<String, usize>,
    pub position_sdrs: Vec<SDR>,
    pub energy: Vec<f32>,
    pub memory_keys: Vec<SDR>,
    pub memory_values: Vec<usize>,
    pub d: usize,
    pub w: usize,
    pub k: usize,
    pub token_count: usize,
    pub fatigue_decay: f32,
    pub fatigue_recovery: f32,
}

impl TRN {
    pub fn new(d: usize, w: usize, k: usize) -> Self {
        Self {
            sdrs: Vec::new(),
            token_to_idx: std::collections::HashMap::new(),
            position_sdrs: Vec::new(),
            energy: vec![1.0; d],
            memory_keys: Vec::new(),
            memory_values: Vec::new(),
            d, w, k,
            token_count: 0,
            fatigue_decay: 0.99,
            fatigue_recovery: 0.01,
        }
    }

    pub fn new_v2(d: usize, w: usize, k: usize) -> Self {
        Self::new(d, w, k)
    }

    pub fn get_or_add_token(&mut self, token: &str, rng: &mut impl Rng) -> usize {
        if let Some(&idx) = self.token_to_idx.get(token) {
            idx
        } else {
            let idx = self.token_count;
            let sdr = SDR::random(self.d, self.w, rng);
            self.sdrs.push(sdr);
            self.token_to_idx.insert(token.to_string(), idx);
            self.token_count += 1;
            idx
        }
    }

    pub fn init_positions(&mut self, n: usize, rng: &mut impl Rng) {
        self.position_sdrs.clear();
        for _ in 0..n {
            self.position_sdrs.push(SDR::random(self.d, self.w, rng));
        }
    }

    /// v2.1: Direct pattern memorization for XOR
    pub fn train_with_feedback(&mut self, inputs: &[String], target_token: &str, _was_wrong: bool, rng: &mut impl Rng) {
        if self.position_sdrs.is_empty() {
            self.init_positions(inputs.len() + 2, rng);
        }

        let target_idx = self.get_or_add_token(target_token, rng);
        let indices: Vec<usize> = inputs.iter()
            .map(|t| self.get_or_add_token(t, rng))
            .collect();

        // Create pattern: bind each input to its position, then bundle
        let mut bundled: Option<SDR> = None;
        for (i, &idx) in indices.iter().enumerate() {
            let bound = self.sdrs[idx].xor(&self.position_sdrs[i % self.position_sdrs.len()]);
            bundled = Some(match bundled {
                Some(b) => b.or(&bound),  // OR for bundling
                None => bound,
            });
        }

        if let Some(ref bundle) = bundled {
            let thinned = bundle.thin(self.w, &self.energy);
            self.memory_keys.push(thinned);
            self.memory_values.push(target_idx);
            
            for &bit in &bundle.bits {
                self.energy[bit as usize] *= self.fatigue_decay;
            }
        }
        for energy in self.energy.iter_mut() {
            *energy = (*energy + self.fatigue_recovery).min(1.0);
        }
    }

    pub fn predict(&mut self, context_tokens: &[String], _rng: &mut impl Rng) -> Option<(usize, f64)> {
        if context_tokens.is_empty() || self.position_sdrs.is_empty() {
            return None;
        }

        let indices: Vec<usize> = context_tokens.iter()
            .filter_map(|t| self.token_to_idx.get(t).copied())
            .collect();

        if indices.is_empty() { return None; }

        // Create query the same way as training
        let mut bundled: Option<SDR> = None;
        for (i, &idx) in indices.iter().enumerate() {
            let bound = self.sdrs[idx].xor(&self.position_sdrs[i % self.position_sdrs.len()]);
            bundled = Some(match bundled {
                Some(b) => b.or(&bound),
                None => bound,
            });
        }

        let query = bundled?.thin(self.w, &self.energy);

        // Search memory for best match
        let mut best_overlap = 0;
        let mut best_idx = 0;
        for (i, key) in self.memory_keys.iter().enumerate() {
            let ov = query.overlap(key);
            if ov > best_overlap {
                best_overlap = ov;
                best_idx = i;
            }
        }

        if best_overlap == 0 { return None; }

        let token_idx = self.memory_values[best_idx];
        let score = best_overlap as f64 / self.w as f64;
        Some((token_idx, score))
    }

    pub fn count_parameters(&self) -> usize {
        self.sdrs.iter().map(|s| s.bits.len()).sum::<usize>()
            + self.position_sdrs.iter().map(|s| s.bits.len()).sum::<usize>()
            + self.d
            + self.memory_keys.iter().map(|s| s.bits.len()).sum::<usize>()
    }

    pub fn estimate_flops_per_step(&self) -> usize {
        self.w * 4
    }
}
