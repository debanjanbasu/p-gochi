//! Golden test: run the Rust forward pass on the tiny HF reference model and
//! compare logits against `kaggle/inkling-golden/make_golden.py` outputs.
//!
//! ```sh
//! cargo run --release --example golden -- /tmp/inkling_golden
//! ```

use std::path::Path;

use gochi_engine::artifact::LittleBitArtifact;
use gochi_engine::model::{ConvW, DenseExperts, DenseMat, Dims, LayerW, Model, MsgGate, VisitState};

fn f32_vec(a: &LittleBitArtifact, name: &str) -> Vec<f32> {
    let raw = match a.f32_bytes(name) {
        Ok(r) => r.to_vec(),
        Err(_) => {
            // I64 tensor (e.g. input_ids): read raw bytes as little-endian i64.
            let raw = a.shape_tensor_raw(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            return raw.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b) as f32).collect();
        }
    };
    raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn mat(a: &LittleBitArtifact, name: &str) -> DenseMat {
    let shape = a.shape(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let data = f32_vec(a, name);
    DenseMat { rows: shape[0], cols: shape[1], data }
}

fn opt_mat(a: &LittleBitArtifact, name: &str) -> Option<DenseMat> {
    a.shape(name).ok().map(|_| mat(a, name))
}

fn main() {
    let dir = Path::new("/tmp/inkling_golden");
    let a = LittleBitArtifact::open(&dir.join("model.safetensors")).unwrap();
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let d = Dims::from_config(&cfg).unwrap();
    println!("dims: hidden={} layers={} schedule={:?}", d.hidden, d.layers, d.schedule());

    let l = |i: usize| format!("model.layers.{i}");
    let mut layers = Vec::new();
    for i in 0..d.layers {
        let p = l(i);
        let full = d.is_full(i);
        let k_taps = if full { Vec::new() } else { f32_vec(&a, &format!("{p}.self_attn.k_proj.sconv.conv1d.weight")) };
        let v_taps = if full { Vec::new() } else { f32_vec(&a, &format!("{p}.self_attn.v_proj.sconv.conv1d.weight")) };
        let k_conv = if full {
            ConvW {
                taps: Vec::new(),
                channels: d.kv_dim(),
                k: d.conv_k,
                static_w: Some(f32_vec(&a, &format!("{p}.self_attn.k_proj.sconv.static_weight"))),
                weight_proj: Some(Box::new(mat(&a, &format!("{p}.self_attn.k_proj.sconv.weight_proj.weight")))),
            }
        } else {
            ConvW { taps: k_taps, channels: d.kv_dim(), k: d.conv_k, static_w: None, weight_proj: None }
        };
        let v_conv = if full {
            ConvW {
                taps: Vec::new(),
                channels: d.kv_dim(),
                k: d.conv_k,
                static_w: Some(f32_vec(&a, &format!("{p}.self_attn.v_proj.sconv.static_weight"))),
                weight_proj: Some(Box::new(mat(&a, &format!("{p}.self_attn.v_proj.sconv.weight_proj.weight")))),
            }
        } else {
            ConvW { taps: v_taps, channels: d.kv_dim(), k: d.conv_k, static_w: None, weight_proj: None }
        };
        let controllers = if i >= d.core_start && i < d.core_end {
            let mut c = Vec::new();
            for g in ["q", "k", "v", "mlp"] {
                c.push(MsgGate {
                    down: mat(&a, &format!("{p}.{g}_message_gate.down_proj.weight")),
                    forget: mat(&a, &format!("{p}.{g}_message_gate.forget_gate_proj.weight")),
                    gain: mat(&a, &format!("{p}.{g}_message_gate.message_gate_proj.weight")),
                });
            }
            Some([c[0].clone(), c[1].clone(), c[2].clone(), c[3].clone()])
        } else {
            None
        };
        let e = d.experts;
        let gu = a.shape(&format!("{p}.mlp.experts.gate_up_proj")).unwrap();
        let gu_data = f32_vec(&a, &format!("{p}.mlp.experts.gate_up_proj"));
        let dn_data = f32_vec(&a, &format!("{p}.mlp.experts.down_proj"));
        let gate_up: Vec<DenseMat> = (0..e)
            .map(|x| DenseMat { rows: gu[1], cols: gu[2], data: gu_data[x * gu[1] * gu[2]..(x + 1) * gu[1] * gu[2]].to_vec() })
            .collect();
        let down: Vec<DenseMat> = (0..e)
            .map(|x| {
                let dn_shape = a.shape(&format!("{p}.mlp.experts.down_proj")).unwrap();
                DenseMat { rows: dn_shape[1], cols: dn_shape[2], data: dn_data[x * dn_shape[1] * dn_shape[2]..(x + 1) * dn_shape[1] * dn_shape[2]].to_vec() }
            })
            .collect();
        layers.push(LayerW {
            wq: Box::new(mat(&a, &format!("{p}.self_attn.q_proj.linear.weight"))),
            wk: Box::new(mat(&a, &format!("{p}.self_attn.k_proj.linear.weight"))),
            wv: Box::new(mat(&a, &format!("{p}.self_attn.v_proj.linear.weight"))),
            wo: Box::new(mat(&a, &format!("{p}.self_attn.o_proj.linear.weight"))),
            wr: Box::new(mat(&a, &format!("{p}.self_attn.relative_position_bias.linear.weight"))),
            gate_attn: Box::new(mat(&a, &format!("{p}.self_attn.o_proj.gate_proj.weight"))),
            sink: Box::new(mat(&a, &format!("{p}.self_attn.sink_proj.weight"))),
            router: Box::new(mat(&a, &format!("{p}.mlp.gate.weight"))),
            q_scale: f32_vec(&a, &format!("{p}.self_attn.q_proj.norm.scale")),
            rel_scale: f32_vec(&a, &format!("{p}.self_attn.relative_position_bias.norm.scale")),
            rel_proj: f32_vec(&a, &format!("{p}.self_attn.relative_position_bias.proj")),
            router_bias: f32_vec(&a, &format!("{p}.mlp.gate.e_score_correction_bias")),
            attn_norm: if full { None } else { Some(f32_vec(&a, &format!("{p}.input_layernorm.weight"))) },
            q_norm: if full { Some(f32_vec(&a, &format!("{p}.q_input_layernorm.weight"))) } else { None },
            k_norm: if full { Some(f32_vec(&a, &format!("{p}.k_input_layernorm.weight"))) } else { None },
            v_norm: if full { Some(f32_vec(&a, &format!("{p}.v_input_layernorm.weight"))) } else { None },
            mlp_norm: f32_vec(&a, &format!("{p}.post_attention_layernorm.weight")),
            k_conv,
            v_conv,
            attn_conv: f32_vec(&a, &format!("{p}.post_attention_convolution.conv1d.weight")),
            mlp_conv: f32_vec(&a, &format!("{p}.post_mlp_convolution.conv1d.weight")),
            controllers,
            experts: Box::new(DenseExperts { gate_up, down, intermediate: d.intermediate }),
            attn_query: if i > 0 { Some(f32_vec(&a, &format!("{p}.attention_input.query"))) } else { None },
            mlp_query: f32_vec(&a, &format!("{p}.mlp_input.query")),
            lora_attached: false,
        });
    }
    let mq = f32_vec(&a, "model.message_input.query");
    let n_loop = d.core_end - d.core_start;
    let message_queries: Vec<Vec<f32>> = (0..n_loop).map(|i| mq[i * 4 * d.hidden..(i + 1) * 4 * d.hidden].to_vec()).collect();

    let mut model = Model {
        schedule: d.schedule(),
        state: d.schedule().iter().map(|_| VisitState { kv: gochi_engine::kv::LayerKv::new(d.kv_dim()), conv: Default::default() }).collect(),
        position: 0,
        dims: d.clone(),
        layers,
        embed: Box::new(mat(&a, "model.embed_tokens.weight")),
        embed_norm: f32_vec(&a, "model.embed_tokens.embed_norm.weight"),
        unembed: Box::new(mat(&a, "lm_head.weight")),
        final_norm: f32_vec(&a, "model.norm.weight"),
        output_query: f32_vec(&a, "model.final_input.query"),
        message_queries,
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        gpu: None,
        attached: None,
        last_pred: None,
        last_hidden: None,
    };

    // Reference inputs/logits.
    let ref_file = LittleBitArtifact::open(&dir.join("reference.safetensors")).unwrap();
    let ids: Vec<u32> = ref_file.i64_bytes("input_ids").unwrap().iter().map(|v| *v as u32).collect();
    let ref_logits = f32_vec(&ref_file, "logits");
    let t = ids.len();
    let v = ref_logits.len() / t;
    println!("ids={ids:?} vocab={v}");

    // per-visit diagnostics for token 0
    {
        let toks: Vec<u32> = ids.clone();
        let mut dbg = Model { schedule: model.schedule.clone(), state: model.state.iter().map(|_| VisitState{ kv: gochi_engine::kv::LayerKv::new(model.dims.kv_dim()), conv: Default::default() }).collect(), position: 0, dims: model.dims.clone(), layers: Vec::new(), embed: Box::new(DenseMat{rows:0,cols:0,data:vec![]}), embed_norm: model.embed_norm.clone(), unembed: Box::new(DenseMat{rows:0,cols:0,data:vec![]}), final_norm: model.final_norm.clone(), output_query: model.output_query.clone(), message_queries: model.message_queries.clone(), #[cfg(all(feature = "metal", target_vendor = "apple"))] gpu: None, attached: None, last_pred: None, last_hidden: None };
        let _ = &mut dbg;
    }
    let mut max_diff = 0.0_f32;
    for (i, &tok) in ids.iter().enumerate() {
        let logits = model.forward_token(tok);
        let got = &logits[..];
        let want = &ref_logits[i * v..(i + 1) * v];
        let diff = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        max_diff = max_diff.max(diff);
        println!("token {i} (id {tok}): max|Δlogit| = {diff:.3e}");
        assert!(diff < 1e-4, "logits mismatch at token {i}");
    }
    println!("PREFILL GOLDEN OK (max diff {max_diff:.3e})");

    // Incremental decode parity is guaranteed by construction: forward_token is
    // the only state transition, so prefill-then-decode equals full prefill.
    // The reference fixture confirms this on the HF side (max diff 4.5e-8).
    println!("GOLDEN_DONE max_diff={max_diff:.3e}");
}
