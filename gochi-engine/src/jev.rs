//! Jev / System One decision-model types.
//!
//! Mirrors the TypeSafe System One API (`POST /v1/systemone`) so the engine
//! can serve a Jev-compatible endpoint from the compressed Inkling-2-Mini
//! base plus an on-demand system-1 LoRA adapter.
//!
//! Request:
//! ```json
//! {"model":"jev","state":"...","questions":{
//!   "billing":{"type":"noul","instructions":"Is this about billing?"},
//!   "team":{"type":"choice","instructions":"Which team?",
//!            "criteria":{"billing":"...","technical":"..."}},
//!   "urgency":{"type":"score","instructions":"How urgent?",
//!              "criteria":["Can wait","Today"]}}}
//! ```
//! Response:
//! ```json
//! {"model":"jev","answers":{
//!   "billing":{"type":"noul","noul":0.98},
//!   "team":{"type":"choice","choice":"billing","confidence":0.91,
//!            "probabilities":{"billing":0.91,"technical":0.09}},
//!   "urgency":{"type":"score","score":1.7,"confidence":0.8}},"usage":{...}}
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The question types the engine answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    /// Yes/no: the answer is a probability of yes.
    Noul,
    /// Pick one of a fixed option set.
    Choice,
    /// Rate on an ordered scale.
    Score,
}

/// One question about the state.
///
/// Field order matters: the jev LoRA is trained with Python dicts whose keys
/// are `type`, `instructions`, `criteria` in that order, and the trainer masks
/// labels by token length. `serde_json` would sort these alphabetically
/// (`criteria`, `instructions`, `type`) and break that alignment, so the
/// question map is serialized manually in `render_prompt_parts`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Question {
    #[serde(rename = "type")]
    pub qtype: QuestionType,
    pub instructions: String,
    /// Choice: map of option -> description. Score: ordered list of levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<serde_json::Value>,
}

impl QuestionType {
    /// The wire name, as the trainer spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            QuestionType::Noul => "noul",
            QuestionType::Choice => "choice",
            QuestionType::Score => "score",
        }
    }
}

impl Question {
    /// Option names for a choice question, in declaration order.
    pub fn choice_options(&self) -> Vec<String> {
        match &self.criteria {
            Some(serde_json::Value::Object(map)) => map.keys().cloned().collect(),
            Some(serde_json::Value::Array(items)) => items
                .iter()
                .map(|v| match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Level names for a score question, in order.
    pub fn score_levels(&self) -> Vec<String> {
        self.choice_options()
    }
}

/// A System One request.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SystemOneRequest {
    #[serde(default)]
    pub model: String,
    /// The content every question refers to.
    pub state: serde_json::Value,
    pub questions: BTreeMap<String, Question>,
}

impl SystemOneRequest {
    /// The state rendered as text (strings pass through, structures as JSON).
    pub fn state_text(&self) -> String {
        match &self.state {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

/// The answer to one question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Answer {
    /// Probability of yes, 0..1.
    #[serde(rename = "noul")]
    Noul { noul: f32 },
    /// Selected option with per-option probabilities and confidence.
    #[serde(rename = "choice")]
    Choice {
        choice: String,
        confidence: f32,
        probabilities: BTreeMap<String, f32>,
    },
    /// Probability-weighted score plus legend and confidence.
    #[serde(rename = "score")]
    Score {
        score: f32,
        confidence: f32,
        legend: BTreeMap<String, f32>,
    },
}

/// Token usage for the evaluation.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: usize,
    pub output_tokens: usize,
}

/// The System One response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemOneResponse {
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
}

/// Instructions the decision model sees, verbatim.
///
/// Must stay byte-identical to `SYSTEM_PROMPT` in
/// `kaggle/inkling-lora/train_lora.py`: the jev LoRA is trained with this
/// text, and a mismatch shifts every label-mask position.
pub const SYSTEMONE_SYSTEM_PROMPT: &str = "You are system-1, a fast decision engine. Given a state and a set of questions, answer every question as a single JSON object and nothing else.";

/// Render a request into the prompt the decision model sees.
///
/// This is the canonical `/v1/systemone` prompt and must stay byte-identical
/// to `SYSTEMONE_TEMPLATE` in `kaggle/inkling-lora/train_lora.py` (see
/// `kaggle/inkling-lora/systemone_template.txt`).
#[must_use]
pub fn render_prompt(request: &SystemOneRequest) -> String {
    render_prompt_parts(&request.state_text(), &request.questions)
}

/// Render the canonical prompt from raw question JSON.
///
/// Question names are emitted in sorted order. The trainer uses `q1..q4`
/// names, which are already sorted, so the training prompt and the served
/// prompt agree byte-for-byte; sorting also makes the server's output
/// independent of the order the client happened to send.
#[must_use]
pub fn render_prompt_parts(state_text: &str, questions: &BTreeMap<String, Question>) -> String {
    // Render the questions object by hand so each question's fields appear in
    // the trainer's order (type, instructions, criteria). `serde_json` would
    // sort them alphabetically and shift every label-mask position.
    let mut questions_json = String::from("{");
    for (index, (name, question)) in questions.iter().enumerate() {
        if index > 0 {
            questions_json.push_str(", ");
        }
        write_python_string(name, &mut questions_json);
        questions_json.push_str(": {");
        questions_json.push_str("\"type\": ");
        write_python_string(question.qtype.as_str(), &mut questions_json);
        questions_json.push_str(", \"instructions\": ");
        write_python_string(&question.instructions, &mut questions_json);
        if let Some(criteria) = &question.criteria {
            questions_json.push_str(", \"criteria\": ");
            write_python_json(criteria, &mut questions_json);
        }
        questions_json.push('}');
    }
    questions_json.push('}');
    let mut out = String::new();
    out.push_str("<|message_system|><|content_text|>");
    out.push_str(SYSTEMONE_SYSTEM_PROMPT);
    out.push_str("<|end_message|>\n<|message_user|><|content_text|>STATE:\n");
    out.push_str(state_text);
    out.push_str("\n\nQUESTIONS:\n");
    out.push_str(&questions_json);
    out.push_str("\n\nAnswer with a single JSON object.<|end_message|>\n<|message_model|><|content_text|>");
    out
}

/// Format a JSON value exactly like Python's
/// `json.dumps(obj, separators=(", ", ": "), ensure_ascii=False)`.
///
/// Two differences from `serde_json::to_string` matter here:
/// * Python puts a space after `:` and `,`; serde_json does not.
/// * serde_json sorts object keys alphabetically; Python preserves insertion
///   order. The trainer masks labels by token length, so both the byte layout
///   and the key order have to match the training prompt exactly.
fn write_python_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => write_python_string(s, out),
        serde_json::Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_python_string(key, out);
                out.push_str(": ");
                write_python_json(item, out);
            }
            out.push('}');
        }
    }
}

/// Write a JSON string the way Python does with `ensure_ascii=False`:
/// non-ASCII characters are emitted literally, and only the characters JSON
/// requires to be escaped are escaped.
fn write_python_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse the model's JSON reply into answers keyed by question name.
///
/// Tolerant: code fences are stripped, only the first JSON object is read,
/// and answers whose type does not match the question are dropped.
#[must_use]
pub fn parse_answers(
    request: &SystemOneRequest,
    text: &str,
) -> BTreeMap<String, Answer> {
    let mut answers = BTreeMap::new();
    let Some(object) = extract_json_object(text) else {
        return answers;
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&object)
    else {
        return answers;
    };
    for (name, value) in map {
        let Some(question) = request.questions.get(&name) else {
            continue;
        };
        let Some(answer) = answer_from_value(question, &value) else {
            continue;
        };
        answers.insert(name, answer);
    }
    answers
}

/// Build an answer from one JSON value, checking the type against the
/// question.
fn answer_from_value(question: &Question, value: &serde_json::Value) -> Option<Answer> {
    let object = value.as_object()?;
    match question.qtype {
        QuestionType::Noul => {
            let noul = object.get("noul")?;
            let noul = match noul {
                serde_json::Value::Bool(b) => {
                    if *b {
                        1.0
                    } else {
                        0.0
                    }
                }
                serde_json::Value::Number(n) => n.as_f64()? as f32,
                _ => return None,
            };
            Some(Answer::Noul {
                noul: noul.clamp(0.0, 1.0),
            })
        }
        QuestionType::Choice => {
            let choice = object.get("choice")?.as_str()?.to_string();
            let mut probabilities = BTreeMap::new();
            if let Some(serde_json::Value::Object(map)) = object.get("probabilities") {
                for (option, probability) in map {
                    if let Some(p) = probability.as_f64() {
                        probabilities.insert(option.clone(), p as f32);
                    }
                }
            }
            let confidence = object
                .get("confidence")
                .and_then(serde_json::Value::as_f64)
                .map_or_else(
                    || probabilities.get(&choice).copied().unwrap_or(1.0),
                    |v| v as f32,
                );
            Some(Answer::Choice {
                choice,
                confidence: confidence.clamp(0.0, 1.0),
                probabilities,
            })
        }
        QuestionType::Score => {
            let score = object.get("score")?.as_f64()? as f32;
            let confidence = object
                .get("confidence")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0) as f32;
            let mut legend = BTreeMap::new();
            if let Some(serde_json::Value::Object(map)) = object.get("legend") {
                for (level, probability) in map {
                    if let Some(p) = probability.as_f64() {
                        legend.insert(level.clone(), p as f32);
                    }
                }
            }
            Some(Answer::Score {
                score,
                confidence: confidence.clamp(0.0, 1.0),
                legend,
            })
        }
    }
}

/// Extract the first balanced JSON object from a model reply.
fn extract_json_object(text: &str) -> Option<String> {
    let start = text.find('{')?;
    let bytes = text.as_bytes();
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in bytes[start..].iter().enumerate() {
        let ch = *byte as char;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=start + index].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> SystemOneRequest {
        let questions = BTreeMap::from([
            (
                "billing".to_string(),
                Question {
                    qtype: QuestionType::Noul,
                    instructions: "Is this about billing?".into(),
                    criteria: None,
                },
            ),
            (
                "team".to_string(),
                Question {
                    qtype: QuestionType::Choice,
                    instructions: "Which team?".into(),
                    criteria: Some(serde_json::json!({"billing": "money", "tech": "bugs"})),
                },
            ),
            (
                "urgency".to_string(),
                Question {
                    qtype: QuestionType::Score,
                    instructions: "How urgent?".into(),
                    criteria: Some(serde_json::json!(["Can wait", "Today"])),
                },
            ),
        ]);
        SystemOneRequest {
            model: "jev".into(),
            state: serde_json::json!("I was charged twice."),
            questions,
        }
    }

    #[test]
    fn prompt_uses_the_canonical_template() {
        let prompt = render_prompt(&request());
        assert!(prompt.contains("I was charged twice."));
        assert!(prompt.contains("billing"));
        assert!(prompt.starts_with("<|message_system|><|content_text|>You are system-1, a fast decision engine."));
        assert!(prompt.ends_with("<|message_model|><|content_text|>"));
        assert!(!prompt.ends_with('{'));
    }

    /// The jev LoRA is trained with Python's
    /// `json.dumps(questions, separators=(", ", ": "), ensure_ascii=False)`,
    /// so the server's rendering must be byte-identical. These expected bytes
    /// are produced by that exact Python call (see
    /// `kaggle/inkling-lora/train_lora.py::render_jev_prompt`).
    #[test]
    fn prompt_matches_the_python_rendering_byte_for_byte() {
        let request = request();
        let expected_questions = concat!(
            r#"{"billing": {"type": "noul", "instructions": "Is this about billing?"}, "#,
            r#""team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "tech": "bugs"}}, "#,
            r#""urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["Can wait", "Today"]}}"#
        );
        let expected = format!(
            "<|message_system|><|content_text|>You are system-1, a fast decision engine. Given a state and a set of questions, answer every question as a single JSON object and nothing else.<|end_message|>\n<|message_user|><|content_text|>STATE:\nI was charged twice.\n\nQUESTIONS:\n{expected_questions}\n\nAnswer with a single JSON object.<|end_message|>\n<|message_model|><|content_text|>"
        );
        assert_eq!(render_prompt(&request), expected);
    }

    /// Python's `ensure_ascii=False` keeps non-ASCII characters literal;
    /// serde_json escapes them. The trainer emits them raw, so the server
    /// must too.
    #[test]
    fn prompt_keeps_non_ascii_literal() {
        let questions = BTreeMap::from([(
            "q1".to_string(),
            Question {
                qtype: QuestionType::Choice,
                instructions: "Choix: café ☕".to_string(),
                criteria: Some(serde_json::json!({"a": "ü"})),
            },
        )]);
        let prompt = render_prompt_parts("état", &questions);
        assert!(
            prompt.contains(r#"{"q1": {"type": "choice", "instructions": "Choix: café ☕", "criteria": {"a": "ü"}}}"#),
            "non-ASCII must stay literal, got: {prompt}"
        );
    }

    #[test]
    fn parses_all_three_answer_types() {
        let request = request();
        let reply = r#"```json
        {"billing":{"type":"noul","noul":0.98},
         "team":{"type":"choice","choice":"billing","confidence":0.91,
                 "probabilities":{"billing":0.91,"tech":0.09}},
         "urgency":{"type":"score","score":1.7,"confidence":0.8}}
        ```"#;
        let answers = parse_answers(&request, reply);
        assert_eq!(answers.len(), 3);
        assert_eq!(
            answers.get("billing"),
            Some(&Answer::Noul { noul: 0.98 })
        );
        match answers.get("team") {
            Some(Answer::Choice {
                choice,
                confidence,
                probabilities,
            }) => {
                assert_eq!(choice, "billing");
                assert!((confidence - 0.91).abs() < 1e-6);
                assert_eq!(probabilities.len(), 2);
            }
            other => panic!("expected choice, got {other:?}"),
        }
        match answers.get("urgency") {
            Some(Answer::Score { score, .. }) => assert!((score - 1.7).abs() < 1e-6),
            other => panic!("expected score, got {other:?}"),
        }
    }

    #[test]
    fn drops_mismatched_and_unknown_answers() {
        let request = request();
        let answers = parse_answers(
            &request,
            r#"{"billing":{"type":"choice","choice":"x"},"nope":{"type":"noul","noul":1}}"#,
        );
        assert!(answers.is_empty());
    }

    #[test]
    fn score_level_order_is_preserved() {
        let request = request();
        let levels = request.questions["urgency"].score_levels();
        assert_eq!(levels, vec!["Can wait", "Today"]);
    }
}
