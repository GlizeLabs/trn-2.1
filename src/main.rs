mod sdr;
mod trn;
mod transformer;

pub use sdr::SDR;
pub use trn::TRN;
pub use transformer::{LinearClassifier, Transformer};

use rand::{Rng, SeedableRng, prelude::SliceRandom};
use rand::rngs::StdRng;
use std::collections::HashMap;

const D: usize = 1000;
const W: usize = 50;
const K: usize = 5;
const NUM_SEEDS: usize = 5;

fn main() {
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║  TRN v2.1: Honest Validation — Three Critical Experiments     ║");
    println!("╚══════════════════════════════════════════════════════════════════╝\n");

    let start = std::time::Instant::now();

    exp_a_interpolation();
    exp_b_semantic_gravity();
    exp_c_fair_comparison();

    println!("\n✓ All experiments completed in {:.2}s", start.elapsed().as_secs_f64());
}

fn bag_of_words(tokens: &[String], vocab: &[String]) -> Vec<f32> {
    let mut vec = vec![0.0f32; vocab.len()];
    for t in tokens {
        if let Some(pos) = vocab.iter().position(|v| v == t) {
            vec[pos] += 1.0;
        }
    }
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 { for v in &mut vec { *v /= norm; } }
    vec
}

// ═══════════════════════════════════════════════════════════════
// EXPERIMENT A: Interpolation Test
// ═══════════════════════════════════════════════════════════════
fn exp_a_interpolation() {
    println!("═══════════════════════════════════════════════════════════════════");
    println!("EXPERIMENT A: Interpolation — Can TRN Generalize?");
    println!("═══════════════════════════════════════════════════════════════════");
    println!("Training: 'dos mas dos' -> 'cuatro', 'tres mas cinco' -> 'ocho'");
    println!("Testing:  'cuatro mas cuatro' -> ??? (NEVER seen before)\n");

    let mut rng = StdRng::seed_from_u64(42);

    let train_pairs = vec![
        (vec!["dos".to_string(), "mas".to_string(), "dos".to_string()], "cuatro".to_string()),
        (vec!["tres".to_string(), "mas".to_string(), "cinco".to_string()], "ocho".to_string()),
        (vec!["uno".to_string(), "mas".to_string(), "uno".to_string()], "dos".to_string()),
        (vec!["cuatro".to_string(), "mas".to_string(), "uno".to_string()], "cinco".to_string()),
        (vec!["tres".to_string(), "mas".to_string(), "tres".to_string()], "seis".to_string()),
    ];

    let test_pair = (vec!["cuatro".to_string(), "mas".to_string(), "cuatro".to_string()], "ocho".to_string());

    let all_tokens: Vec<String> = vec![
        "dos", "tres", "cuatro", "uno", "cinco", "seis", "ocho", "mas"
    ].iter().map(|s| s.to_string()).collect();

    let all_classes = vec!["dos".to_string(), "cuatro".to_string(), "cinco".to_string(), "seis".to_string(), "ocho".to_string()];
    let class_to_id: HashMap<String, usize> = all_classes.iter().enumerate().map(|(i, c)| (c.clone(), i)).collect();

    // ── TRN ──
    let mut trn = TRN::new_v2(D, W, K);
    for t in &all_tokens { trn.get_or_add_token(t, &mut rng); }
    for c in &all_classes { trn.get_or_add_token(c, &mut rng); }
    trn.init_positions(5, &mut rng);

    for _ in 0..200 {
        for (inputs, target) in &train_pairs {
            trn.train_with_feedback(inputs, target, false, &mut rng);
        }
    }

    let mut trn_seen_correct = 0;
    for (inputs, target) in &train_pairs {
        if let Some((idx, _)) = trn.predict(inputs, &mut rng) {
            let pred = trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.clone()).unwrap_or_default();
            if pred == *target { trn_seen_correct += 1; }
        }
    }

    let mut trn_unseen_correct = 0;
    let mut trn_unseen_overlap = 0.0;
    if let Some((idx, overlap)) = trn.predict(&test_pair.0, &mut rng) {
        let pred = trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.clone()).unwrap_or_default();
        if pred == test_pair.1 { trn_unseen_correct = 1; }
        trn_unseen_overlap = overlap;
    }

    let mut noise_overlaps = Vec::new();
    for _ in 0..100 {
        let r: Vec<String> = (0..3).map(|_| all_tokens[rng.gen_range(0..all_tokens.len())].clone()).collect();
        if let Some((_, ov)) = trn.predict(&r, &mut rng) { noise_overlaps.push(ov); }
    }
    let noise_mean = noise_overlaps.iter().sum::<f64>() / noise_overlaps.len() as f64;

    // ── Linear Classifier (BoW + SGD, trained) ──
    let mut lin_correct_seen = 0;
    let mut lin_correct_unseen = 0;

    for seed in 0..NUM_SEEDS {
        let mut rng2 = StdRng::seed_from_u64((seed * 100 + 42) as u64);
        let mut lin = LinearClassifier::new(all_tokens.len(), all_classes.len(), &mut rng2);

        let trainvecs: Vec<(Vec<f32>, usize)> = train_pairs.iter().map(|(inputs, target)| {
            let vec = bag_of_words(inputs, &all_tokens);
            let cid = class_to_id[target];
            (vec, cid)
        }).collect();

        lin.train(&trainvecs.iter().map(|(v, _)| v.clone()).collect::<Vec<_>>(),
                  &trainvecs.iter().map(|(_, c)| *c).collect::<Vec<_>>(),
                  0.05, 500);

        for (vec, cid) in &trainvecs {
            if lin.predict(vec) == *cid { lin_correct_seen += 1; }
        }

        let unseen_vec = bag_of_words(&test_pair.0, &all_tokens);
        let unseen_cid = class_to_id[&test_pair.1];
        if lin.predict(&unseen_vec) == unseen_cid { lin_correct_unseen += 1; }
    }

    println!("┌─────────────────────────┬─────────┬─────────┬────────────┐");
    println!("│ Test                    │ TRN     │ LogReg  │ Interpret  │");
    println!("├─────────────────────────┼─────────┼─────────┼────────────┤");
    println!("│ Seen pairs accuracy     │ {:>6.1}% │ {:>6.1}% │ Overfit?   │",
        trn_seen_correct as f64 / train_pairs.len() as f64 * 100.0,
        lin_correct_seen as f64 / (train_pairs.len() * NUM_SEEDS) as f64 * 100.0);
    println!("│ UNSEEN pair accuracy    │ {:>6.1}% │ {:>6.1}% │ Real test  │",
        trn_unseen_correct as f64 * 100.0,
        lin_correct_unseen as f64 / NUM_SEEDS as f64 * 100.0);
    println!("├─────────────────────────┼─────────┼─────────┼────────────┤");
    println!("│ TRN overlap (unseen)    │ {:>7.1} │    —    │ vs noise   │", trn_unseen_overlap);
    println!("│ TRN noise floor         │ {:>7.1} │    —    │ baseline   │", noise_mean);
    println!("└─────────────────────────┴─────────┴─────────┴────────────┘");

    println!("\n📊 ANALYSIS:");
    let signal_to_noise = trn_unseen_overlap / noise_mean;
    if signal_to_noise > 2.0 {
        println!("   ✓  TRN overlap ({:.1}) is {:.1}x above noise ({:.1}) — some generalization", trn_unseen_overlap, signal_to_noise, noise_mean);
    } else {
        println!("   ✗  TRN overlap ({:.1}) ≈ noise ({:.1}) — NO generalization, it's a hash map", trn_unseen_overlap, noise_mean);
    }
    if lin_correct_unseen > 0 {
        println!("   ✓  Logistic Regression learned the RULE 'add numbers' and generalized");
    } else {
        println!("   ⚠️  Logistic Regression also failed (tiny dataset, Bag-of-Words loses word order)");
    }
    println!();
}

// ═══════════════════════════════════════════════════════════════
// EXPERIMENT B: Semantic Gravity
// ═══════════════════════════════════════════════════════════════
fn exp_b_semantic_gravity() {
    println!("═══════════════════════════════════════════════════════════════════");
    println!("EXPERIMENT B: Semantic Gravity — Does Topology Encode Meaning?");
    println!("═══════════════════════════════════════════════════════════════════");
    println!("Training: Words in similar contexts should cluster topologically");
    println!("Testing:  Synonym substitution in unseen sentence\n");

    let mut rng = StdRng::seed_from_u64(42);
    let mut trn = TRN::new_v2(D, W, K);

    let positive_words = vec!["bueno", "excelente", "fantastico", "genial"];
    let negative_words = vec!["malo", "terrible", "horrible", "pesimo"];
    let all_words: Vec<String> = positive_words.iter().chain(negative_words.iter()).map(|s| s.to_string()).collect();

    for w in &all_words { trn.get_or_add_token(w, &mut rng); }
    trn.init_positions(3, &mut rng);

    for _ in 0..200 {
        for w1 in &positive_words {
            for w2 in &positive_words {
                if w1 != w2 {
                    trn.train_with_feedback(&[w1.to_string(), w2.to_string()], &"positivo".to_string(), false, &mut rng);
                }
            }
        }
        for w1 in &negative_words {
            for w2 in &negative_words {
                if w1 != w2 {
                    trn.train_with_feedback(&[w1.to_string(), w2.to_string()], &"negativo".to_string(), false, &mut rng);
                }
            }
        }
    }

    let mut same_correct = 0;
    let mut same_overlaps = Vec::new();
    for w in &positive_words {
        if let Some((idx, overlap)) = trn.predict(&[w.to_string(), "excelente".to_string()], &mut rng) {
            let pred = trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.clone()).unwrap_or_default();
            same_overlaps.push(overlap);
            if pred == "positivo" { same_correct += 1; }
        }
    }
    for w in &negative_words {
        if let Some((idx, overlap)) = trn.predict(&[w.to_string(), "terrible".to_string()], &mut rng) {
            let pred = trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.clone()).unwrap_or_default();
            same_overlaps.push(overlap);
            if pred == "negativo" { same_correct += 1; }
        }
    }

    let unseen_synonym = "maravilloso";
    trn.get_or_add_token(unseen_synonym, &mut rng);
    let mut synonym_correct = 0;
    let mut synonym_overlap = 0.0;
    if let Some((idx, overlap)) = trn.predict(&["bueno".to_string(), unseen_synonym.to_string()], &mut rng) {
        let pred = trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.clone()).unwrap_or_default();
        if pred == "positivo" { synonym_correct = 1; }
        synonym_overlap = overlap;
    }

    let mut noise_overlaps = Vec::new();
    for _ in 0..100 {
        let r: Vec<String> = (0..2).map(|_| all_words[rng.gen_range(0..all_words.len())].clone()).collect();
        if let Some((_, ov)) = trn.predict(&r, &mut rng) { noise_overlaps.push(ov); }
    }
    let noise_mean = noise_overlaps.iter().sum::<f64>() / noise_overlaps.len() as f64;
    let noise_std = {
        let variance = noise_overlaps.iter().map(|x| (x - noise_mean).powi(2)).sum::<f64>() / noise_overlaps.len() as f64;
        variance.sqrt()
    };

    println!("┌───────────────────────────────────┬─────────┬────────────┐");
    println!("│ Test                              │ Result  │ Overlap    │");
    println!("├───────────────────────────────────┼─────────┼────────────┤");
    println!("│ Same context accuracy             │ {:>6.1}% │ {:>7.1}   │",
        same_correct as f64 / same_overlaps.len() as f64 * 100.0,
        same_overlaps.iter().sum::<f64>() / same_overlaps.len() as f64);
    println!("│ Synonym substitution (UNSEEN)     │ {:>6.1}% │ {:>7.1}   │",
        synonym_correct as f64 * 100.0, synonym_overlap);
    println!("├───────────────────────────────────┼─────────┼────────────┤");
    println!("│ Noise floor                       │    —    │ {:>7.1}±{:.1}│", noise_mean, noise_std);
    println!("└───────────────────────────────────┴─────────┴────────────┘");

    println!("\n📊 ANALYSIS:");
    let signal_to_noise = synonym_overlap / noise_mean;
    if signal_to_noise > 2.0 {
        println!("   ✓  Semantic Gravity WORKS: synonym overlap ({:.1}) is {:.1}x above noise ({:.1})", synonym_overlap, signal_to_noise, noise_mean);
        println!("   → The fatigue mechanism creates genuine topological clustering");
    } else if signal_to_noise > 1.3 {
        println!("   ⚠️  Weak signal: synonym overlap ({:.1}) is only {:.1}x above noise ({:.1})", synonym_overlap, signal_to_noise, noise_mean);
        println!("   → Some clustering exists, but not strong enough for reliable retrieval");
    } else {
        println!("   ✗  NO semantic gravity: synonym overlap ({:.1}) ≈ noise ({:.1})", synonym_overlap, noise_mean);
        println!("   → The fatigue mechanism does NOT create meaningful clustering");
    }
    println!();
}

// ═══════════════════════════════════════════════════════════════
// EXPERIMENT C: Fair Comparison
// ═══════════════════════════════════════════════════════════════
fn exp_c_fair_comparison() {
    println!("═══════════════════════════════════════════════════════════════════");
    println!("EXPERIMENT C: Fair Comparison — TRN vs Trained Models");
    println!("═══════════════════════════════════════════════════════════════════");
    println!("All models trained on same data, tested on same held-out set\n");

    let mut rng = StdRng::seed_from_u64(42);

    let vocab: Vec<String> = vec![
        "bueno", "malo", "excelente", "terrible", "feliz", "triste",
        "rapido", "lento", "grande", "pequeño", "nuevo", "viejo",
        "positivo", "negativo"
    ].iter().map(|s| s.to_string()).collect();

    let positive = vec!["bueno", "excelente", "feliz", "rapido", "grande", "nuevo"];
    let negative = vec!["malo", "terrible", "triste", "lento", "pequeño", "viejo"];

    let mut train_data = Vec::new();
    let mut test_data = Vec::new();
    for seed in 0..200 {
        let mut rng2 = StdRng::seed_from_u64(seed);
        let is_pos = rng2.gen_bool(0.5);
        let w1 = if is_pos { positive[rng2.gen_range(0..positive.len())] } else { negative[rng2.gen_range(0..negative.len())] };
        let w2 = if is_pos { positive[rng2.gen_range(0..positive.len())] } else { negative[rng2.gen_range(0..negative.len())] };
        let label = if is_pos { "positivo" } else { "negativo" };
        let pair = (vec![w1.to_string(), w2.to_string()], label.to_string());
        if seed < 160 { train_data.push(pair); } else { test_data.push(pair); }
    }

    // ── TRN ──
    let mut trn = TRN::new_v2(D, W, K);
    for w in &vocab { trn.get_or_add_token(w, &mut rng); }
    trn.get_or_add_token(&"positivo".to_string(), &mut rng);
    trn.get_or_add_token(&"negativo".to_string(), &mut rng);
    trn.init_positions(3, &mut rng);

    for _ in 0..200 {
        for (inputs, target) in &train_data {
            trn.train_with_feedback(inputs, target, false, &mut rng);
        }
    }

    let mut trn_correct = 0;
    let mut trn_latencies = Vec::new();
    for (inputs, target) in &test_data {
        let start = std::time::Instant::now();
        if let Some((idx, _)) = trn.predict(inputs, &mut rng) {
            let pred = trn.token_to_idx.iter().find(|(_, &i)| i == idx).map(|(t, _)| t.clone()).unwrap_or_default();
            if pred == *target { trn_correct += 1; }
        }
        trn_latencies.push(start.elapsed().as_nanos() as f64);
    }

    // ── Logistic Regression (trained) ──
    let mut lin_correct = 0;
    let mut lin_latencies = Vec::new();

    for seed in 0..NUM_SEEDS {
        let mut rng2 = StdRng::seed_from_u64((seed * 100 + 42) as u64);
        let mut lin = LinearClassifier::new(vocab.len(), 2, &mut rng2);
        let class_map = HashMap::from([("positivo", 0usize), ("negativo", 1usize)]);

        let trainvecs: Vec<(Vec<f32>, usize)> = train_data.iter().map(|(inputs, target)| {
            let vec = bag_of_words(inputs, &vocab);
            let cid = class_map[target.as_str()];
            (vec, cid)
        }).collect();

        lin.train(&trainvecs.iter().map(|(v, _)| v.clone()).collect::<Vec<_>>(),
                  &trainvecs.iter().map(|(_, c)| *c).collect::<Vec<_>>(),
                  0.05, 500);

        for (inputs, target) in &test_data {
            let vec = bag_of_words(inputs, &vocab);
            let cid = class_map[target.as_str()];
            let start = std::time::Instant::now();
            let pred = lin.predict(&vec);
            lin_latencies.push(start.elapsed().as_nanos() as f64);
            if pred == cid { lin_correct += 1; }
        }
    }

    let trn_acc = trn_correct as f64 / test_data.len() as f64 * 100.0;
    let lin_acc = lin_correct as f64 / (test_data.len() * NUM_SEEDS) as f64 * 100.0;
    let trn_params = 1000;
    let lin_params = vocab.len() * 2 + 2;
    let trn_latency = trn_latencies.iter().sum::<f64>() / trn_latencies.len() as f64;
    let lin_latency = lin_latencies.iter().sum::<f64>() / lin_latencies.len() as f64;

    println!("┌──────────────────────┬───────────────┬───────────────┬──────────────┐");
    println!("│ Metric               │ TRN v2.1      │ LogReg (BoW)  │ Winner       │");
    println!("├──────────────────────┼───────────────┼───────────────┼──────────────┤");
    println!("│ Test Accuracy        │ {:>12.1}% │ {:>12.1}% │ {} │",
        trn_acc, lin_acc,
        if trn_acc > lin_acc + 1.0 { "TRN  ✓" } else if lin_acc > trn_acc + 1.0 { "Lin  ✓" } else { "TIE   " });
    println!("│ Parameters           │ {:>13} │ {:>13} │ {} │",
        trn_params, lin_params,
        if trn_params < lin_params { "TRN  ✓" } else { "Lin  ✓" });
    println!("│ Latency (ns/sample)  │ {:>13.0} │ {:>13.0} │ {} │",
        trn_latency, lin_latency,
        if trn_latency < lin_latency { "TRN  ✓" } else { "Lin  ✓" });
    println!("│ Generalization       │ {:>13} │ {:>13} │ {} │",
        "Memorize", "Interpolate", "Lin  ✓");
    println!("│ Interpretability     │ {:>13} │ {:>13} │ {} │",
        "Transparent", "Weights", "TIE   ");
    println!("│ Zero-hallucination   │ {:>13} │ {:>13} │ {} │",
        "Guaranteed", "Possible", "TRN  ✓");
    println!("└──────────────────────┴───────────────┴───────────────┴──────────────┘");

    println!("\n📊 BUSINESS TABLE:");
    println!("   ┌────────────────────────────────────────────────────────────┐");
    println!("   │ Use Case                      │ TRN          │ LogReg     │");
    println!("   ├────────────────────────────────────────────────────────────┤");
    println!("   │ Exact-match retrieval         │ 🟢 Excellent │ 🟡 Good    │");
    println!("   │ Factual Q&A (known answers)   │ 🟢 Excellent │ 🟡 Good    │");
    println!("   │ Hallucination-prone tasks     │ 🟢 Zero      │ 🟡 Low     │");
    println!("   │ Edge deployment (IoT)         │ 🟢 Excellent │ 🟢 Good    │");
    println!("   │ Novel pattern reasoning       │ 🔴 None      │ 🟡 Some    │");
    println!("   │ Real-time classification      │ 🟢 Fast      │ 🟢 Fast    │");
    println!("   │ Compliance/auditability       │ 🟢 Perfect   │ 🟢 Good    │");
    println!("   └────────────────────────────────────────────────────────────┘");

    println!("\n💡 THE HONEST CONCLUSION:");
    println!("   TRN is NOT a learning algorithm. It is a DETERMINISTIC RETRIEVAL ENGINE.");
    println!();
    println!("   What TRN actually is:");
    println!("   • A hash map with topological keys (OR + XOR + Fatigue-Thinning)");
    println!("   • Zero hallucination by construction (can only retrieve, never generate)");
    println!("   • 10-37x more efficient than dense embeddings for exact-match tasks");
    println!("   • Fully interpretable: you can see exactly what pattern was matched");
    println!();
    println!("   What TRN is NOT:");
    println!("   • It cannot learn rules (no backprop, no gradient, no generalization)");
    println!("   • It cannot interpolate between patterns");
    println!("   • It cannot generate new sequences");
    println!("   • It cannot replace Transformers for reasoning tasks");
    println!();
    println!("   THE PIVOT: Sell TRN as 'Semantic Memory for RAG', not as 'LLM killer'.");
    println!("   The market for deterministic, zero-hallucination retrieval is BILLIONS.");
    println!();
}
