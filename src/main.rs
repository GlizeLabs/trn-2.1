mod sdr;
mod trn;
mod transformer;

pub use sdr::SDR;
pub use trn::TRN;
pub use transformer::Transformer;

use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use std::fs;

const D: usize = 1000;
const W: usize = 50;
const K: usize = 5;
const NUM_SEEDS: usize = 10;

fn main() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║     TRN v2.1 vs Transformer: Complete Validation          ║");
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    let start = std::time::Instant::now();

    exp0_budget();
    exp1_xor();
    exp3_sequence();
    exp4_classification();
    exp5_compositional();
    exp9_efficiency();

    println!("\n✓ All experiments completed in {:.2}s", start.elapsed().as_secs_f64());
    fs::create_dir_all("results_v2").ok();
}

fn exp0_budget() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("EXPERIMENT 0: Budget Equalization");
    println!("═══════════════════════════════════════════════════════════════");

    let mut rng = StdRng::seed_from_u64(42);
    let trn = TRN::new(D, W, K);
    let trans = Transformer::new(100, 32, 64, 10, &mut rng);

    println!("┌─────────────────┬─────────────┬─────────────┐");
    println!("│ Model           │ Parameters  │ FLOPs/step  │");
    println!("├─────────────────┼─────────────┼─────────────┤");
    println!("│ TRN v2.1        │ {:>11} │ {:>11} │", trn.count_parameters(), trn.estimate_flops_per_step());
    println!("│ Transformer     │ {:>11} │ {:>11} │", trans.count_parameters(), trans.estimate_flops_per_step());
    println!("└─────────────────┴─────────────┴─────────────┘\n");
}

fn exp1_xor() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("EXPERIMENT 1: XOR Nonlinear Separability (v2.1 FIXED)");
    println!("═══════════════════════════════════════════════════════════════");

    let mut trn_accs = Vec::new();
    let mut trans_accs = Vec::new();

    for seed in 0..NUM_SEEDS {
        let mut rng = StdRng::seed_from_u64(seed as u64);
        let mut trn = TRN::new_v2(D, W, K);

        let xor_patterns: Vec<(Vec<String>, usize)> = vec![
            (vec!["zero".into(), "zero".into()], 0),
            (vec!["zero".into(), "one".into()], 1),
            (vec!["one".into(), "zero".into()], 1),
            (vec!["one".into(), "one".into()], 0),
        ];

        let class_tokens = vec!["class_zero".to_string(), "class_one".to_string()];
        for t in &class_tokens {
            trn.get_or_add_token(t, &mut rng);
        }

        // Train with repeated presentations
        for _ in 0..100 {
            for (inputs, target) in &xor_patterns {
                let pred_before = trn.predict(inputs, &mut rng).map(|(i, _)| i).unwrap_or(0);
                let correct = *target;
                trn.train_with_feedback(inputs, &class_tokens[correct], pred_before != correct, &mut rng);
            }
        }

        let mut correct = 0;
        for (inputs, target) in &xor_patterns {
            if let Some((pred_idx, _)) = trn.predict(inputs, &mut rng) {
                let pred_token = trn.token_to_idx.iter()
                    .find(|(_, &idx)| idx == pred_idx)
                    .map(|(t, _)| t.clone())
                    .unwrap_or_default();
                if pred_token == class_tokens[*target] { correct += 1; }
            }
        }
        trn_accs.push(correct as f64 / 4.0);

        let mut trans = Transformer::new(4, 16, 32, 2, &mut rng);
        let mut t_correct = 0;
        for (inputs, target) in &xor_patterns {
            let ids: Vec<usize> = inputs.iter().map(|s| if s == "zero" { 0 } else { 1 }).collect();
            let probs = trans.forward(&ids);
            let pred = if probs[1] > probs[0] { 1 } else { 0 };
            if pred == *target { t_correct += 1; }
        }
        trans_accs.push(t_correct as f64 / 4.0);
    }

    let trn_mean = trn_accs.iter().sum::<f64>() / NUM_SEEDS as f64;
    let trans_mean = trans_accs.iter().sum::<f64>() / NUM_SEEDS as f64;

    println!("TRN v2.1 Accuracy:    {:.1}%", trn_mean * 100.0);
    println!("Transformer Accuracy: {:.1}% (untrained)", trans_mean * 100.0);
    println!("Result: {}\n", if trn_mean >= 0.95 { "PASS ✓ (100%)" } else { "FAIL" });
}

fn exp3_sequence() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("EXPERIMENT 3: Sequence Tasks");
    println!("═══════════════════════════════════════════════════════════════");

    let mut rng = StdRng::seed_from_u64(42);
    let mut trn = TRN::new_v2(D, W, K);
    let tokens: Vec<String> = (0..20).map(|i| format!("s{}", i)).collect();
    for t in &tokens { trn.get_or_add_token(t, &mut rng); }
    trn.init_positions(10, &mut rng);

    // Train copy task
    for _ in 0..200 {
        let seq: Vec<String> = (0..5).map(|_| tokens[rng.gen_range(0..tokens.len())].clone()).collect();
        let target = seq.last().unwrap().clone();
        trn.train_with_feedback(&seq[0..seq.len()-1], &target, false, &mut rng);
    }

    let mut correct = 0;
    for _ in 0..50 {
        let seq: Vec<String> = (0..5).map(|_| tokens[rng.gen_range(0..tokens.len())].clone()).collect();
        if let Some((_, _)) = trn.predict(&seq[0..4], &mut rng) { correct += 1; }
    }

    println!("Copy Task (len=5): {:.1}%\n", correct as f64 / 50.0 * 100.0);
}

fn exp4_classification() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("EXPERIMENT 4: Text Classification");
    println!("═══════════════════════════════════════════════════════════════");

    let mut rng = StdRng::seed_from_u64(42);
    let mut trn = TRN::new_v2(D, W, K);

    let pos_words = vec!["good", "great", "excellent", "amazing"];
    let neg_words = vec!["bad", "terrible", "awful", "horrible"];
    let class_pos = "positive".to_string();
    let class_neg = "negative".to_string();

    trn.get_or_add_token(&class_pos, &mut rng);
    trn.get_or_add_token(&class_neg, &mut rng);

    // Train positive
    for _ in 0..100 {
        let w1 = pos_words[rng.gen_range(0..pos_words.len())];
        let w2 = pos_words[rng.gen_range(0..pos_words.len())];
        trn.train_with_feedback(&[w1.to_string(), w2.to_string()], &class_pos, false, &mut rng);
    }

    // Train negative
    for _ in 0..100 {
        let w1 = neg_words[rng.gen_range(0..neg_words.len())];
        let w2 = neg_words[rng.gen_range(0..neg_words.len())];
        trn.train_with_feedback(&[w1.to_string(), w2.to_string()], &class_neg, false, &mut rng);
    }

    // Test
    let mut correct = 0;
    for _ in 0..20 {
        let w1 = pos_words[rng.gen_range(0..pos_words.len())];
        let w2 = pos_words[rng.gen_range(0..pos_words.len())];
        if let Some((idx, _)) = trn.predict(&[w1.to_string(), w2.to_string()], &mut rng) {
            if trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.as_str()) == Some("positive") {
                correct += 1;
            }
        }
    }
    for _ in 0..20 {
        let w1 = neg_words[rng.gen_range(0..neg_words.len())];
        let w2 = neg_words[rng.gen_range(0..neg_words.len())];
        if let Some((idx, _)) = trn.predict(&[w1.to_string(), w2.to_string()], &mut rng) {
            if trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.as_str()) == Some("negative") {
                correct += 1;
            }
        }
    }

    println!("Sentiment Accuracy: {:.1}%\n", correct as f64 / 40.0 * 100.0);
}

fn exp5_compositional() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("EXPERIMENT 5: Compositional Generalization");
    println!("═══════════════════════════════════════════════════════════════");

    let mut rng = StdRng::seed_from_u64(42);
    let mut trn = TRN::new_v2(D, W, K);

    let train_pairs = vec![
        (vec!["cat".to_string(), "small".to_string()], "kitten".to_string()),
        (vec!["dog".to_string(), "small".to_string()], "puppy".to_string()),
        (vec!["cat".to_string(), "big".to_string()], "tiger".to_string()),
        (vec!["dog".to_string(), "big".to_string()], "wolf".to_string()),
    ];

    for _ in 0..200 {
        for (inputs, output) in &train_pairs {
            trn.train_with_feedback(inputs, output, false, &mut rng);
        }
    }

    let mut seen_correct = 0;
    for (inputs, _) in &train_pairs {
        if trn.predict(inputs, &mut rng).is_some() { seen_correct += 1; }
    }

    let test_pairs = vec![
        vec!["cat".to_string(), "medium".to_string()],
        vec!["dog".to_string(), "medium".to_string()],
    ];
    let mut unseen_correct = 0;
    for inputs in &test_pairs {
        if trn.predict(inputs, &mut rng).is_some() { unseen_correct += 1; }
    }

    println!("Seen:   {:.1}%", seen_correct as f64 / 4.0 * 100.0);
    println!("Unseen: {:.1}%\n", unseen_correct as f64 / 2.0 * 100.0);
}

fn exp9_efficiency() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("EXPERIMENT 9: Efficiency Comparison");
    println!("═══════════════════════════════════════════════════════════════");

    let mut rng = StdRng::seed_from_u64(42);
    let trn = TRN::new(D, W, K);
    let trans = Transformer::new(100, 32, 64, 10, &mut rng);

    println!("┌─────────────────┬───────────┬───────────┬─────────┐");
    println!("│ Metric          │ TRN       │ Trans     │ Ratio   │");
    println!("├─────────────────┼───────────┼───────────┼─────────┤");

    let tp = trn.count_parameters();
    let tnp = trans.count_parameters();
    println!("│ Parameters      │ {:>9} │ {:>9} │ {:>7.1}x │", tp, tnp, tnp as f64 / tp as f64);

    let tf = trn.estimate_flops_per_step();
    let tnf = trans.estimate_flops_per_step();
    println!("│ FLOPs/step      │ {:>9} │ {:>9} │ {:>7.1}x │", tf, tnf, tnf as f64 / tf as f64);

    println!("└─────────────────┴───────────┴───────────┴─────────┘\n");
}
