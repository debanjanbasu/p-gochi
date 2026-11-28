//! Generate from a v4 hybrid artifact on Apple hardware.
//!
//! ```sh
//! cargo run --release --example generate -- /tmp/v4_artifact/output "Hello" 32
//! ```

use std::path::Path;
use std::time::Instant;

use gochi_engine::hybrid::HybridArtifact;
use gochi_engine::load_artifact::load_artifact;
use gochi_engine::sampler::{sample, Rng, SamplingConfig};
use gochi_engine::text::Text;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir_arg = std::env::args().nth(1).unwrap_or_else(|| "/tmp/v4_artifact/output".into());
    let dir = Path::new(&dir_arg);
    let prompt = std::env::args().nth(2).unwrap_or_else(|| "Hello".into());
    let max_new: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(32);

    let t0 = Instant::now();
    let artifact = HybridArtifact::open(dir)?;
    eprintln!("artifact loaded (mmap) in {:?}; payload {:.2} GB", t0.elapsed(), artifact.total_payload_bytes() as f64 / 1e9);
    let t1 = Instant::now();
    let mut model = load_artifact(&artifact)?;
    eprintln!("model built in {:?}: {} layers, {} visits", t1.elapsed(), model.dims.layers, model.schedule.len());

    let text = Text::open(dir)?;
    let mut ids = text.encode(&prompt)?;
    eprintln!("prompt tokens: {:?}", ids);

    // Prefill.
    let t2 = Instant::now();
    let mut logits = Vec::new();
    for &t in &ids {
        logits = model.forward_token(t);
    }
    eprintln!("prefill {} tokens in {:?}", ids.len(), t2.elapsed());

    let cfg = SamplingConfig { temperature: 0.0, ..Default::default() };
    let mut rng = Rng::new(cfg.seed);
    let mut out = ids.clone();
    let t3 = Instant::now();
    for _ in 0..max_new {
        let next = sample(&logits, &cfg, &mut rng) as u32;
        if text.eos_id == Some(next) {
            break;
        }
        out.push(next);
        print!("{}", text.decode_one(next)?);
        use std::io::Write;
        std::io::stdout().flush()?;
        logits = model.forward_token(next);
    }
    let dt = t3.elapsed();
    println!();
    eprintln!("generated {} tokens in {:?} => {:.2} tok/s", out.len() - ids.len(), dt, (out.len() - ids.len()) as f64 / dt.as_secs_f64());
    eprintln!("full text: {}", text.decode(&out)?);
    Ok(())
}
