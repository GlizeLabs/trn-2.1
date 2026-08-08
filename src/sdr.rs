/// Soft Differentiable SDR Operations
/// These allow gradient flow during training while maintaining binary semantics

pub struct SoftSDR {
    pub logits: Vec<f32>,  // Pre-activation values (learnable)
    pub dim: usize,
}

impl SoftSDR {
    pub fn new(dim: usize, rng: &mut impl rand::Rng) -> Self {
        let logits: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        Self { logits, dim }
    }

    pub fn from_logits(logits: Vec<f32>) -> Self {
        let dim = logits.len();
        Self { logits, dim }
    }

    /// Soft binary activation: sigmoid with temperature
    /// During training: smooth approximation
    /// During inference: hard binary (0 or 1)
    pub fn soft_binary(&self, temperature: f32) -> Vec<f32> {
        self.logits.iter().map(|&x| sigmoid(x * temperature)).collect()
    }

    pub fn hard_binary(&self) -> Vec<bool> {
        self.logits.iter().map(|&x| x > 0.0).collect()
    }

    /// Soft OR: element-wise max(a, b) approximated as log-sum-exp
    pub fn soft_or(a: &[f32], b: &[f32], temp: f32) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&ai, &bi)| {
            // soft-max approximation of OR
            let mx = ai.max(bi);
            let exp_a = ((ai - mx) * temp).exp();
            let exp_b = ((bi - mx) * temp).exp();
            mx + (exp_a + exp_b).ln() / temp
        }).collect()
    }

    /// Soft XOR: |a - b| approximated
    pub fn soft_xor(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&ai, &bi)| {
            ai + bi - 2.0 * ai * bi  // differentiable XOR
        }).collect()
    }

    /// Soft AND: element-wise min(a, b) approximated
    pub fn soft_and(a: &[f32], b: &[f32], temp: f32) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&ai, &bi)| {
            let mn = ai.min(bi);
            let exp_a = ((-ai + mn) * temp).exp();
            let exp_b = ((-bi + mn) * temp).exp();
            mn - (exp_a + exp_b).ln() / temp
        }).collect()
    }

    /// Overlap score (differentiable)
    pub fn overlap_score(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&ai, &bi)| ai * bi).sum()
    }

    /// Top-K selection (differentiable via softmax)
    pub fn soft_top_k(values: &[f32], k: usize, temp: f32) -> Vec<f32> {
        if k >= values.len() {
            return values.to_vec();
        }
        // Soft top-k using softmax with temperature
        let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = values.iter().map(|&x| ((x - max) * temp).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&x| x / sum).collect();

        // Sort by probability and zero out bottom (k-1) elements
        let mut indexed: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let mut result = vec![0.0; values.len()];
        for i in 0..k {
            result[indexed[i].0] = values[indexed[i].0];
        }
        result
    }

    /// Sparse activation: keep only top W elements
    pub fn sparsify(logits: &[f32], w: usize, temp: f32) -> Vec<f32> {
        Self::soft_top_k(logits, w, temp)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn test_soft_xor() {
        let a = vec![1.0, 0.0, 1.0, 0.0];
        let b = vec![0.0, 0.0, 1.0, 1.0];
        let result = SoftSDR::soft_xor(&a, &b);
        // XOR: 1,0,0,1
        assert!(result[0] > 0.5);
        assert!(result[1] < 0.5);
        assert!(result[2] < 0.5);
        assert!(result[3] > 0.5);
    }

    #[test]
    fn test_soft_or() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        let result = SoftSDR::soft_or(&a, &b, 10.0);
        assert!(result[0] > 0.5);
        assert!(result[1] > 0.5);
        assert!(result[2] < 0.5);
    }
}
