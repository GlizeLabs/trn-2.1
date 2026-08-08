use rand::{Rng, prelude::SliceRandom};
use std::collections::HashMap;

/// TRN v3.1: Neural TRN with analytical gradients
pub struct TRN {
    pub word_emb: Vec<Vec<f32>>,
    pub pos_emb: Vec<Vec<f32>>,
    pub out_w: Vec<Vec<f32>>,
    pub out_b: Vec<f32>,
    pub tok2idx: HashMap<String, usize>,
    pub idx2tok: Vec<String>,
    pub cls2idx: HashMap<String, usize>,
    pub idx2cls: Vec<String>,
    pub dim: usize,
    pub sparsity: usize,
    pub lr: f32,
}

impl TRN {
    pub fn new(dim: usize, sparsity: usize, lr: f32) -> Self {
        Self {
            word_emb: Vec::new(), pos_emb: Vec::new(),
            out_w: Vec::new(), out_b: Vec::new(),
            tok2idx: HashMap::new(), idx2tok: Vec::new(),
            cls2idx: HashMap::new(), idx2cls: Vec::new(),
            dim, sparsity, lr,
        }
    }

    pub fn add_token(&mut self, t: &str, rng: &mut impl Rng) -> usize {
        if let Some(&i) = self.tok2idx.get(t) { return i; }
        let i = self.idx2tok.len();
        self.word_emb.push((0..self.dim).map(|_| rng.gen_range(-0.1..0.1)).collect());
        self.tok2idx.insert(t.to_string(), i);
        self.idx2tok.push(t.to_string());
        i
    }

    pub fn add_class(&mut self, c: &str, rng: &mut impl Rng) -> usize {
        if let Some(&i) = self.cls2idx.get(c) { return i; }
        let i = self.idx2cls.len();
        if self.out_w.is_empty() {
            self.out_w = (0..self.dim).map(|_| vec![rng.gen_range(-0.1..0.1)]).collect();
        } else {
            for d in 0..self.dim { self.out_w[d].push(rng.gen_range(-0.1..0.1)); }
        }
        self.out_b.push(0.0);
        self.cls2idx.insert(c.to_string(), i);
        self.idx2cls.push(c.to_string());
        i
    }

    pub fn init_pos(&mut self, n: usize, rng: &mut impl Rng) {
        self.pos_emb = (0..n).map(|_| (0..self.dim).map(|_| rng.gen_range(-0.1..0.1)).collect()).collect();
    }

    /// Forward pass returning logits and intermediate values for backprop
    fn forward_impl(&self, ids: &[usize]) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<f32>) {
        let n = ids.len();
        let plen = self.pos_emb.len().max(1);

        // Word embeddings
        let we: Vec<Vec<f32>> = ids.iter().map(|&i| self.word_emb[i].clone()).collect();

        // XOR with positions: xored[i][d] = we[i][d] + pos[i%d][d] - 2*we[i][d]*pos[i%d][d]
        let xored: Vec<Vec<f32>> = we.iter().enumerate().map(|(i, e)| {
            let p = &self.pos_emb[i % plen];
            e.iter().zip(p.iter()).map(|(&a, &b)| a + b - 2.0 * a * b).collect()
        }).collect();

        // OR bundling (soft-max approximation): bundled[d] = max_i(xored[i][d])
        let mut bundled = xored[0].clone();
        let mut argmax = vec![0usize; self.dim];
        for i in 1..n {
            for d in 0..self.dim {
                if xored[i][d] > bundled[d] {
                    bundled[d] = xored[i][d];
                    argmax[d] = i;
                }
            }
        }

        // Sparsify: keep top-W by absolute value
        let mut indexed: Vec<(usize, f32)> = bundled.iter().enumerate().map(|(i, &v)| (i, v.abs())).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut sparse = vec![0.0f32; self.dim];
        let mut sparse_mask = vec![false; self.dim];
        for i in 0..self.sparsity.min(self.dim) {
            sparse[indexed[i].0] = bundled[indexed[i].0];
            sparse_mask[indexed[i].0] = true;
        }

        // Output: logits[j] = sum_d(sparse[d] * out_w[d][j]) + out_b[j]
        let nc = self.out_b.len();
        let mut logits = self.out_b.clone();
        for j in 0..nc {
            for d in 0..self.dim {
                logits[j] += sparse[d] * self.out_w[d][j];
            }
        }

        (logits, we, xored, sparse)
    }

    fn softmax(v: &[f32]) -> Vec<f32> {
        let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = v.iter().map(|&x| (x - mx).exp()).collect();
        let s: f32 = exps.iter().sum();
        exps.iter().map(|&x| x / s).collect()
    }

    /// Training step with analytical gradients (straight-through for sparse)
    pub fn train_step(&mut self, ids: &[usize], target: usize) -> f32 {
        let (logits, we, xored, sparse) = self.forward_impl(ids);
        let probs = Self::softmax(&logits);
        let loss = -probs[target].max(1e-8).ln();

        // d_logits = probs - one_hot(target)
        let nc = self.out_b.len();
        let mut d_logits = probs.clone();
        d_logits[target] -= 1.0;

        // Gradient for out_w and out_b
        for j in 0..nc {
            for d in 0..self.dim {
                self.out_w[d][j] -= self.lr * sparse[d] * d_logits[j];
            }
            self.out_b[j] -= self.lr * d_logits[j];
        }

        // Gradient for sparse (straight-through: just pass through)
        let mut d_sparse = vec![0.0f32; self.dim];
        for d in 0..self.dim {
            for j in 0..nc {
                d_sparse[d] += self.out_w[d][j] * d_logits[j];
            }
        }

        // Gradient for xored via OR (argmax routing)
        let plen = self.pos_emb.len().max(1);
        let n = ids.len();
        let mut d_xored = vec![vec![0.0f32; self.dim]; n];

        // For sparse top-k, gradient flows to the argmax sources
        let mut indexed: Vec<(usize, f32)> = sparse.iter().enumerate()
            .filter(|(_, &v)| v.abs() > 1e-8)
            .map(|(i, &v)| (i, v.abs())).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        // Determine which input contributed to each active sparse dimension
        let mut sparse_contrib = vec![vec![false; n]; self.dim];
        for &(d, _) in &indexed {
            // The contribution came from the OR argmax
            let mut best_val = f32::NEG_INFINITY;
            let mut best_i = 0;
            for i in 0..n {
                // Recompute xored for this dim
                let a = we[i][d];
                let b = self.pos_emb[i % plen][d];
                let xv = a + b - 2.0 * a * b;
                if xv > best_val {
                    best_val = xv;
                    best_i = i;
                }
            }
            sparse_contrib[d][best_i] = true;
        }

        // Backprop through sparsify -> OR -> XOR -> embeddings
        for d in 0..self.dim {
            for i in 0..n {
                if sparse_contrib[d][i] {
                    d_xored[i][d] = d_sparse[d];
                }
            }
        }

        // Backprop through XOR: xored = a + b - 2ab
        // d_a = d_xored * (1 - 2b), d_b = d_xored * (1 - 2a)
        for i in 0..n {
            for d in 0..self.dim {
                let a = we[i][d];
                let b = self.pos_emb[i % plen][d];
                let da = d_xored[i][d] * (1.0 - 2.0 * b);
                let db = d_xored[i][d] * (1.0 - 2.0 * a);

                // Update word embedding
                self.word_emb[ids[i]][d] -= self.lr * da;
                // Update position embedding
                self.pos_emb[i % plen][d] -= self.lr * db;
            }
        }

        loss
    }

    pub fn predict(&self, tokens: &[String]) -> (String, f32) {
        let ids: Vec<usize> = tokens.iter().filter_map(|t| self.tok2idx.get(t).copied()).collect();
        if ids.is_empty() || self.out_b.is_empty() {
            return ("?".to_string(), 0.0);
        }
        let (logits, _, _, _) = self.forward_impl(&ids);
        let probs = Self::softmax(&logits);
        let (best_i, &best_p) = probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        (self.idx2cls[best_i].clone(), best_p)
    }

    pub fn evaluate(&self, data: &[(Vec<String>, String)]) -> f32 {
        let mut correct = 0;
        for (tokens, expected) in data {
            let (pred, _) = self.predict(tokens);
            if pred == *expected { correct += 1; }
        }
        correct as f32 / data.len() as f32
    }

    pub fn train(&mut self, data: &[(Vec<String>, String)], epochs: usize, rng: &mut impl Rng) {
        for epoch in 0..epochs {
            let mut total_loss = 0.0;
            let mut shuffled = data.to_vec();
            shuffled.shuffle(rng);

            for (tokens, class) in &shuffled {
                let ids: Vec<usize> = tokens.iter().map(|t| self.add_token(t, rng)).collect();
                let cid = self.cls2idx[class];
                total_loss += self.train_step(&ids, cid);
            }

            if (epoch + 1) % 100 == 0 {
                let acc = self.evaluate(data) * 100.0;
                println!("  Epoch {}: loss={:.4} acc={:.1}%", epoch + 1, total_loss / data.len() as f32, acc);
            }
        }
    }

    pub fn count_params(&self) -> usize {
        self.word_emb.iter().map(|e| e.len()).sum::<usize>()
            + self.pos_emb.iter().map(|e| e.len()).sum::<usize>()
            + self.out_w.iter().map(|w| w.len()).sum::<usize>()
            + self.out_b.len()
    }
}
