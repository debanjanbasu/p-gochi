//! Print the canonical `/v1/systemone` prompt for a fixed request.
//!
//! Used to diff the server's rendering against the LoRA trainer's
//! `render_jev_prompt` (Python). The two must be byte-identical: the trainer
//! masks labels by prompt token length, so any drift shifts every supervised
//! position.
//!
//! ```sh
//! cargo run --example jev_prompt > /tmp/rs_prompt.txt
//! ```

use std::collections::BTreeMap;

use gochi_engine::jev::{self, Question, QuestionType};

fn main() {
    let mut questions: BTreeMap<String, Question> = BTreeMap::new();
    questions.insert(
        "billing".to_string(),
        Question {
            qtype: QuestionType::Noul,
            instructions: "Is this about billing?".to_string(),
            criteria: None,
        },
    );
    questions.insert(
        "team".to_string(),
        Question {
            qtype: QuestionType::Choice,
            instructions: "Which team?".to_string(),
            criteria: Some(serde_json::json!({"billing": "money", "tech": "bugs"})),
        },
    );
    questions.insert(
        "urgency".to_string(),
        Question {
            qtype: QuestionType::Score,
            instructions: "How urgent?".to_string(),
            criteria: Some(serde_json::json!(["Can wait", "Today"])),
        },
    );
    print!("{}", jev::render_prompt_parts("I was charged twice.", &questions));
}
