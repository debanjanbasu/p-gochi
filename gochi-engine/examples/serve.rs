//! Minimal OpenAI-compatible serving CLI for the gochi engine.
//!
//! ```sh
//! cargo run --release --example serve -- --artifact /tmp/v4_artifact/output --port 8099
//! ```
//!
//! The server speaks a small, hand-parsed subset of HTTP/1.1 and exposes
//! `GET /healthz`, `GET /v1/models`, and `POST /v1/chat/completions`.
//!
//! `--system-1` enables the current system-1 implementation: a fast draft
//! configuration using greedy/low-temperature decoding and a small token cap.
//! MTP-based draft verification is **not implemented**; this mode does not
//! pretend to run a separate draft model.
//!
//! The artifact contains a Jinja chat template, but Rust has no Jinja engine
//! here. Chat messages are therefore formatted with the explicit approximation
//! `<|im_start|>role\ncontent<|im_end|>\n`.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::sync::Arc;

use gochi_engine::adapters::AdapterRegistry;
use gochi_engine::hybrid::HybridArtifact;
use gochi_engine::jev;
use gochi_engine::kv::LayerKv;
use gochi_engine::load_artifact::load_artifact;
use gochi_engine::lora::{self, LoraAdapter};
use gochi_engine::model::{Model, VisitState};
use gochi_engine::sampler::{Rng, SamplingConfig, sample};
use gochi_engine::text::Text;
use serde_json::{Value, json};

#[derive(Debug)]
struct Options {
    artifact: PathBuf,
    adapter: Option<PathBuf>,
    adapter_dir: Option<PathBuf>,
    host: String,
    port: u16,
    system_1: bool,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
}

fn usage() -> &'static str {
    "usage: serve --artifact <dir> [--adapter <dir>] [--adapter-dir <dir>] [--host 127.0.0.1] [--port 8080] [--system-1] [--max-tokens N] [--temperature T]"
}



fn parse_options() -> Result<Options, String> {
    let mut artifact = None;
    let mut adapter = None;
    let mut adapter_dir = None;
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut system_1 = false;
    let mut max_tokens = None;
    let mut temperature = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--artifact" => {
                artifact = Some(PathBuf::from(
                    args.next().ok_or("--artifact needs a directory")?,
                ))
            }
            "--adapter" => {
                adapter = Some(PathBuf::from(
                    args.next().ok_or("--adapter needs a directory")?,
                ))
            }
            "--adapter-dir" => {
                adapter_dir = Some(PathBuf::from(
                    args.next().ok_or("--adapter-dir needs a directory")?,
                ))
            }
            "--host" => host = args.next().ok_or("--host needs a value")?,
            "--port" => {
                port = args
                    .next()
                    .ok_or("--port needs a number")?
                    .parse()
                    .map_err(|_| "invalid --port")?
            }
            "--system-1" => system_1 = true,
            "--max-tokens" => {
                max_tokens = Some(
                    args.next()
                        .ok_or("--max-tokens needs a number")?
                        .parse()
                        .map_err(|_| "invalid --max-tokens")?,
                )
            }
            "--temperature" => {
                temperature = Some(
                    args.next()
                        .ok_or("--temperature needs a number")?
                        .parse()
                        .map_err(|_| "invalid --temperature")?,
                )
            }
            "--help" | "-h" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument `{other}`\n{}", usage())),
        }
    }
    Ok(Options {
        artifact: artifact.ok_or_else(|| format!("--artifact is required\n{}", usage()))?,
        adapter,
        host,
        port,
        system_1,
        adapter_dir,
        max_tokens,
        temperature,
    })
}

struct Server<'a> {
    model: Option<Model<'a>>,
    text: Option<Text>,
    model_name: String,
    load_error: Option<String>,
    registry: AdapterRegistry,
    adapters: HashMap<String, Arc<LoraAdapter>>,
    current_adapter: Option<String>,
}

impl<'a> Server<'a> {
    fn new(
        model: Option<Model<'a>>,
        text: Option<Text>,
        model_name: String,
        load_error: Option<String>,
        registry: AdapterRegistry,
    ) -> Self {
        Self {
            model,
            text,
            model_name,
            load_error,
            registry,
            adapters: HashMap::new(),
            current_adapter: None,
        }
    }

    /// Ensure the adapter named by `model` is attached, detaching any other.
    /// Returns the served name (base name when no adapter resolves).
    fn ensure_adapter(&mut self, model: &str) -> Result<String, (u16, Value)> {
        let resolved = match self.registry.resolve(model, &[self.model_name.as_str()]) {
            Ok(resolved) => resolved,
            Err(error) => {
                return Err((
                    400,
                    json!({"error": {"message": error.to_string(), "type": "invalid_request_error"}}),
                ));
            }
        };
        let Some(entry) = resolved else {
            if self.current_adapter.is_some() {
                if let Some(model) = self.model.as_mut() {
                    model.detach_adapter();
                }
                self.current_adapter = None;
            }
            return Ok(self.model_name.clone());
        };
        let Some(model) = self.model.as_mut() else {
            let detail = self
                .load_error
                .clone()
                .unwrap_or_else(|| "model is unavailable".to_string());
            return Err((
                503,
                json!({"error": {"message": detail, "type": "model_unavailable"}}),
            ));
        };
        if self.current_adapter.as_deref() != Some(entry.name.as_str()) {
            let adapter = match self.adapters.get(&entry.name) {
                Some(cached) => Arc::clone(cached),
                None => {
                    let loaded = match lora::load(&entry.dir) {
                        Ok(loaded) => loaded,
                        Err(error) => {
                            return Err((
                                500,
                                json!({"error": {"message": format!("failed to load adapter `{}`: {error}", entry.name), "type": "adapter_error"}}),
                            ));
                        }
                    };
                    let shared = model.attach_adapter(&loaded).map_err(|error| {
                        (
                            500,
                            json!({"error": {"message": format!("failed to attach adapter `{}`: {error}", entry.name), "type": "adapter_error"}}),
                        )
                    })?;
                    self.adapters.insert(entry.name.clone(), Arc::clone(&shared));
                    shared
                }
            };
            if self.current_adapter.is_some() {
                model.detach_adapter();
            }
            let shared = model.attach_adapter(&adapter).map_err(|error| {
                (
                    500,
                    json!({"error": {"message": format!("failed to attach adapter `{}`: {error}", entry.name), "type": "adapter_error"}}),
                )
            })?;
            let _ = shared;
            self.current_adapter = Some(entry.name.clone());
        }
        Ok(entry.name.clone())
    }

    fn health(&self) -> (u16, Value) {
        (200, json!({"status": "ok"}))
    }

    fn models(&self) -> (u16, Value) {
        let mut data = vec![json!({"id": self.model_name, "object": "model", "owned_by": "gochi"})];
        for name in self.registry.names() {
            data.push(json!({"id": name, "object": "model", "owned_by": "gochi", "adapter": true}));
        }
        (
            200,
            json!({
                "object": "list",
                "data": data
            }),
        )
    }


    fn chat(&mut self, body: &[u8], options: &Options) -> (u16, Value) {
        let request: Value = match serde_json::from_slice(body) {
            Ok(value) => value,
            Err(error) => {
                return (
                    400,
                    json!({"error": {"message": format!("invalid JSON: {error}"), "type": "invalid_request_error"}}),
                );
            }
        };
        let Some(messages) = request.get("messages").and_then(Value::as_array) else {
            return (
                400,
                json!({"error": {"message": "messages must be an array", "type": "invalid_request_error"}}),
            );
        };
        let served_model = match request.get("model").and_then(Value::as_str) {
            Some(name) => match self.ensure_adapter(name) {
                Ok(served) => served,
                Err((status, value)) => return (status, value),
            },
            None => {
                if self.current_adapter.is_some() {
                    if let Some(model) = self.model.as_mut() {
                        model.detach_adapter();
                    }
                    self.current_adapter = None;
                }
                self.model_name.clone()
            }
        };
        let mut prompt = String::new();
        for message in messages {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let content = message.get("content").and_then(Value::as_str).unwrap_or("");
            prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
        let request_system_1 = request
            .get("system_1")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let system_1 = options.system_1 || request_system_1;
        let requested_max = request
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let max_tokens =
            options
                .max_tokens
                .or(requested_max)
                .unwrap_or(if system_1 { 64 } else { 256 });
        let temperature = request
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .or(options.temperature)
            .unwrap_or(if system_1 { 0.0 } else { 0.8 });
        let (Some(model), Some(text)) = (self.model.as_mut(), self.text.as_ref()) else {
            let detail = self
                .load_error
                .clone()
                .unwrap_or_else(|| "model is unavailable".to_string());
            return (
                503,
                json!({"error": {"message": detail, "type": "model_unavailable"}}),
            );
        };
        let prompt_tokens = match text.encode(&prompt) {
            Ok(ids) => ids,
            Err(error) => {
                return (
                    500,
                    json!({"error": {"message": error.to_string(), "type": "tokenization_error"}}),
                );
            }
        };
        if prompt_tokens.is_empty() {
            return (
                400,
                json!({"error": {"message": "messages produced no prompt tokens", "type": "invalid_request_error"}}),
            );
        }
        // Each HTTP request is an independent conversation.
        model.position = 0;
        for state in &mut model.state {
            *state = VisitState {
                kv: LayerKv::new(model.dims.kv_dim()),
                conv: Default::default(),
            };
        }
        let mut logits = Vec::new();
        for token in &prompt_tokens {
            logits = model.forward_token(*token);
        }
        let cfg = SamplingConfig {
            temperature,
            ..Default::default()
        };
        let mut rng = Rng::new(cfg.seed);
        let mut generated = Vec::new();
        let mut content = String::new();
        for _ in 0..max_tokens {
            let next = sample(&logits, &cfg, &mut rng) as u32;
            if text.eos_id == Some(next) {
                break;
            }
            generated.push(next);
            match text.decode_one(next) {
                Ok(decoded) => content.push_str(&decoded),
                Err(error) => {
                    return (
                        500,
                        json!({"error": {"message": error.to_string(), "type": "decode_error"}}),
                    );
                }
            }
            logits = model.forward_token(next);
        }
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let completion_tokens = generated.len();
        let mut response = json!({
            "id": format!("chatcmpl-{}", created),
            "object": "chat.completion",
            "created": created,
            "model": served_model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens.len(),
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens.len() + completion_tokens
            }
        });
        if system_1 {
            response["system_1"] = Value::Bool(true);
        }
        (200, response)
    }

    /// POST /v1/systemone — jev-compatible decision endpoint.
    fn systemone(&mut self, body: &[u8], options: &Options) -> (u16, Value) {
        let request: Value = match serde_json::from_slice(body) {
            Ok(value) => value,
            Err(error) => {
                return (
                    400,
                    json!({"error": {"message": format!("invalid JSON: {error}"), "type": "invalid_request_error"}}),
                );
            }
        };
        let Some(questions) = request.get("questions").and_then(Value::as_object) else {
            return (
                400,
                json!({"error": {"message": "questions must be an object", "type": "invalid_request_error"}}),
            );
        };
        if questions.is_empty() {
            return (
                400,
                json!({"error": {"message": "questions must not be empty", "type": "invalid_request_error"}}),
            );
        }
        let served_model = match request.get("model").and_then(Value::as_str) {
            Some(name) => match self.ensure_adapter(name) {
                Ok(served) => served,
                Err((status, value)) => return (status, value),
            },
            None => {
                if self.current_adapter.is_some() {
                    if let Some(model) = self.model.as_mut() {
                        model.detach_adapter();
                    }
                    self.current_adapter = None;
                }
                self.model_name.clone()
            }
        };
        // Canonical /v1/systemone prompt, rendered by the shared
        // `jev::render_prompt_parts` so the served prompt stays byte-identical
        // to SYSTEMONE_TEMPLATE in kaggle/inkling-lora/train_lora.py, which
        // is what the jev LoRA is trained on. See
        // kaggle/inkling-lora/systemone_template.txt.
        let state = request.get("state").cloned().unwrap_or(Value::Null);
        let state_text = match &state {
            Value::String(s) => s.clone(),
            other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
        };
        let question_map: BTreeMap<String, jev::Question> = match
            serde_json::from_value::<BTreeMap<String, jev::Question>>(Value::Object(
                questions.clone(),
            )) {
            Ok(map) => map,
            Err(error) => {
                return (
                    400,
                    json!({"error": {"message": format!("invalid questions: {error}"), "type": "invalid_request_error"}}),
                );
            }
        };
        let prompt = jev::render_prompt_parts(&state_text, &question_map);
        let (Some(model), Some(text)) = (self.model.as_mut(), self.text.as_ref()) else {
            let detail = self
                .load_error
                .clone()
                .unwrap_or_else(|| "model is unavailable".to_string());
            return (
                503,
                json!({"error": {"message": detail, "type": "model_unavailable"}}),
            );
        };
        let prompt_tokens = match text.encode(&prompt) {
            Ok(ids) => ids,
            Err(error) => {
                return (
                    500,
                    json!({"error": {"message": error.to_string(), "type": "tokenization_error"}}),
                );
            }
        };
        if prompt_tokens.is_empty() {
            return (
                400,
                json!({"error": {"message": "prompt produced no tokens", "type": "invalid_request_error"}}),
            );
        }
        let max_tokens = options.max_tokens.unwrap_or(64);
        // Each HTTP request is an independent conversation.
        model.position = 0;
        for state in &mut model.state {
            *state = VisitState {
                kv: LayerKv::new(model.dims.kv_dim()),
                conv: Default::default(),
            };
        }
        let mut logits = Vec::new();
        for token in &prompt_tokens {
            logits = model.forward_token(*token);
        }
        // Greedy decode.
        let cfg = SamplingConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = Rng::new(cfg.seed);
        let mut generated = Vec::new();
        let mut content = String::new();
        for _ in 0..max_tokens {
            let next = sample(&logits, &cfg, &mut rng) as u32;
            if text.eos_id == Some(next) {
                break;
            }
            generated.push(next);
            match text.decode_one(next) {
                Ok(decoded) => content.push_str(&decoded),
                Err(error) => {
                    return (
                        500,
                        json!({"error": {"message": error.to_string(), "type": "decode_error"}}),
                    );
                }
            }
            logits = model.forward_token(next);
        }
        let answers = parse_systemone_answers(&content, questions);
        (
            200,
            json!({
                "model": served_model,
                "answers": answers,
                "usage": {
                    "input_tokens": prompt_tokens.len(),
                    "output_tokens": generated.len(),
                }
            }),
        )
    }
}

/// Parse the generated JSON object and map answers onto the jev schema.
/// Unknown question names are dropped; questions absent from the output are
/// omitted entirely.
fn parse_systemone_answers(content: &str, questions: &serde_json::Map<String, Value>) -> Value {
    let stripped = content
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let start = match stripped.find('{') {
        Some(i) => i,
        None => return json!({}),
    };
    let end = match stripped.rfind('}') {
        Some(i) if i >= start => i + 1,
        _ => return json!({}),
    };
    let parsed: Value = match serde_json::from_str(&stripped[start..end]) {
        Ok(value) => value,
        Err(_) => return json!({}),
    };
    let Some(obj) = parsed.as_object() else {
        return json!({});
    };
    let mut answers = serde_json::Map::new();
    for (name, question) in questions {
        let Some(answer) = obj.get(name) else {
            continue;
        };
        let qtype = question.get("type").and_then(Value::as_str).unwrap_or("noul");
        let mapped = match qtype {
            "choice" => {
                let choice = answer.get("choice").and_then(Value::as_str).or_else(|| answer.as_str());
                let Some(choice) = choice else { continue };
                let probabilities = answer
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_else(|| {
                        let mut m = serde_json::Map::new();
                        m.insert(choice.to_string(), json!(1.0));
                        m
                    });
                let confidence = probabilities
                    .get(choice)
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                json!({"type": "choice", "choice": choice, "confidence": confidence, "probabilities": Value::Object(probabilities)})
            }
            "score" => {
                let score = answer.get("score").and_then(Value::as_f64).or_else(|| answer.as_f64());
                match score {
                    Some(score) => json!({"type": "score", "score": score}),
                    None => {
                        // Accept an index into criteria.
                        let criteria = question.get("criteria").and_then(Value::as_array);
                        let idx = answer.get("score").and_then(Value::as_u64).or_else(|| answer.as_u64());
                        match (criteria, idx) {
                            (Some(criteria), Some(i)) if (i as usize) < criteria.len() => {
                                json!({"type": "score", "score": criteria[i as usize].clone()})
                            }
                            _ => continue,
                        }
                    }
                }
            }
            _ => {
                // noul: accept bool or 0-1 number.
                let p = match answer.get("noul").unwrap_or(answer) {
                    Value::Bool(b) => if *b { 1.0 } else { 0.0 },
                    v => match v.as_f64() {
                        Some(n) => n,
                        None => continue,
                    },
                };
                json!({"type": "noul", "noul": p})
            }
        };
        answers.insert(name.clone(), mapped);
    }
    Value::Object(answers)
}

fn model_name(artifact_dir: &Path) -> String {
    let source_model = std::fs::read_to_string(artifact_dir.join("manifest.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| {
            value
                .get("source_model")
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    source_model.unwrap_or_else(|| {
        std::fs::read_to_string(artifact_dir.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| {
                value
                    .get("model_type")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "gochi".to_string())
    })
}

fn read_request(stream: &mut TcpStream) -> std::io::Result<Option<(String, Vec<u8>)>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let mut headers = HashMap::new();
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 {
            break;
        }
        if header == "\r\n" || header == "\n" {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let length = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    Ok(Some((format!("{method} {path}"), body)))
}

fn write_response(stream: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
    let body = serde_json::to_vec(value)
        .unwrap_or_else(|_| b"{\"error\":{\"message\":\"serialization error\"}}".to_vec());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)
}

fn handle(
    server: &mut Server<'_>,
    stream: &mut TcpStream,
    options: &Options,
) -> std::io::Result<()> {
    let Some((request_line, body)) = read_request(stream)? else {
        return Ok(());
    };
    let mut pieces = request_line.split_whitespace();
    let method = pieces.next().unwrap_or_default();
    let path = pieces
        .next()
        .unwrap_or_default()
        .split('?')
        .next()
        .unwrap_or_default();
    let (status, response) = match (method, path) {
        ("GET", "/healthz") => server.health(),
        ("GET", "/v1/models") => server.models(),
        ("POST", "/v1/chat/completions") => server.chat(&body, options),
        ("POST", "/v1/systemone") => server.systemone(&body, options),
        _ => (
            404,
            json!({"error": {"message": "not found", "type": "not_found"}}),
        ),
    };
    write_response(stream, status, &response)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = match parse_options() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    let listener = TcpListener::bind((options.host.as_str(), options.port))?;
    eprintln!("gochi serving on http://{}:{}", options.host, options.port);
    // The artifact owns the mmap-backed weights that the model borrows. Both
    // live in this scope, so the borrow stays valid and the artifact is freed
    // normally when the server exits.
    let artifact = match HybridArtifact::open(&options.artifact) {
        Ok(artifact) => artifact,
        Err(error) => {
            eprintln!("model unavailable: {error}");
            run_without_model(listener, &options, error.to_string())?;
            return Ok(());
        }
    };
    let mut server = match build_server(&artifact, &options) {
        Ok(server) => server,
        Err(error) => {
            eprintln!("model unavailable: {error}");
            run_without_model(listener, &options, error)?;
            return Ok(());
        }
    };
    for incoming in listener.incoming() {
        let mut stream = incoming?;
        if let Err(error) = handle(&mut server, &mut stream, &options) {
            eprintln!("request error: {error}");
        }
    }
    Ok(())
}

fn build_server<'a>(artifact: &'a HybridArtifact, options: &Options) -> Result<Server<'a>, String> {
    let mut model = load_artifact(artifact).map_err(|e| e.to_string())?;
    let text = Text::open(&options.artifact).map_err(|e| e.to_string())?;
    let name = model_name(&options.artifact);
    let registry = scan_registry(options)?;
    let mut current_adapter = None;
    if let Some(dir) = &options.adapter {
        let loaded = lora::load(dir).map_err(|e| e.to_string())?;
        model.attach_adapter(&loaded).map_err(|e| e.to_string())?;
        current_adapter = Some(
            dir.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string(),
        );
    }
    let mut server = Server::new(Some(model), Some(text), name, None, registry);
    server.current_adapter = current_adapter;
    Ok(server)
}

/// Scan `--adapter-dir` once at startup; absent means an empty registry.
fn scan_registry(options: &Options) -> Result<AdapterRegistry, String> {
    match &options.adapter_dir {
        Some(dir) => AdapterRegistry::scan(dir).map_err(|e| e.to_string()),
        None => Ok(AdapterRegistry::default()),
    }
}

fn run_without_model(
    listener: TcpListener,
    options: &Options,
    error: String,
) -> std::io::Result<()> {
    let registry = scan_registry(options).unwrap_or_default();
    let mut server = Server::new(None, None, "gochi".to_string(), Some(error), registry);
    for incoming in listener.incoming() {
        let mut stream = incoming?;
        if let Err(error) = handle(&mut server, &mut stream, options) {
            eprintln!("request error: {error}");
        }
    }
    Ok(())
}
