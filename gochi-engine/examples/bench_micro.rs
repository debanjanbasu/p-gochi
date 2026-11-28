//! Micro-benchmark: allocation-free matvec_into vs the allocating matvec path.
use std::path::Path;
use std::time::Instant;
use gochi_engine::hybrid::HybridArtifact;
use gochi_engine::weights::ExpertBank;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let artifact = HybridArtifact::open(Path::new("/tmp/v4_artifact/output"))?;
    let bank = ExpertBank::load(&artifact, "model.llm.layers.6.mlp.experts.w13_weight")?;
    let x: Vec<f32> = (0..bank.in_features).map(|i| (i as f32 * 0.01).sin()).collect();
    let rows = bank.out_features;
    let cols = bank.in_features;

    // Cache the WeightRef once (bank.expert() does BTreeMap lookups per call).
    let weights: Vec<_> = (0..8).map(|e| bank.expert(e).unwrap()).collect();

    let iters = 200;
    // 1) current PAR path but with cached refs (no name lookup/format per call)
    let mut checksum = 0.0f32;
    let t = Instant::now();
    for _ in 0..iters {
        for w in &weights {
            if let gochi_engine::weights::WeightRef::Intn(v) = w {
                let y = v.matvec(&x);
                checksum += y[0];
            }
        }
    }
    println!("alloc matvec (cached refs): {:.3} ms/expert", t.elapsed().as_secs_f64() / (iters * 8) as f64 * 1e3);

    // 2) matvec_into with reused buffers, still parallel inside each expert
    let mut y = vec![0.0f32; rows];
    let mut scratch = vec![0.0f32; cols / 64];
    checksum = 0.0;
    let t = Instant::now();
    for _ in 0..iters {
        for w in &weights {
            if let gochi_engine::weights::WeightRef::Intn(v) = w {
                v.matvec_into(&x, &mut y, &mut scratch);
                checksum += y[0];
            }
        }
    }
    println!("matvec_into (serial rows, reused buf): {:.3} ms/expert", t.elapsed().as_secs_f64() / (iters * 8) as f64 * 1e3);

    // 3) matvec_par with reused buffers
    checksum = 0.0;
    let t = Instant::now();
    for _ in 0..iters {
        for w in &weights {
            if let gochi_engine::weights::WeightRef::Intn(v) = w {
                v.matvec_par(&x, &mut y, &mut scratch);
                checksum += y[0];
            }
        }
    }
    println!("matvec_par (reused buf): {:.3} ms/expert", t.elapsed().as_secs_f64() / (iters * 8) as f64 * 1e3);
    println!("checksum {checksum}");
    Ok(())
}
