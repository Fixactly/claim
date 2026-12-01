//! # CLAIM Model
//!
//! The model interface that the CLAIM Runtime talks to. Real model backends
//! (a native Rust transformer, a LoRA-adapted checkpoint, a remote endpoint)
//! implement [`Model`]. [`ScriptedModel`] is a deterministic stand-in for
//! tests and demos.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::Mutex;

#[derive(Debug, Clone, PartialEq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// Description of a tool the model may call.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct ModelRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
}

/// What the model decides to do next.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    ToolCall {
        tool: String,
        args: HashMap<String, String>,
    },
    Final {
        answer: String,
    },
}

#[derive(Debug, Clone)]
pub struct ModelResponse {
    /// The model's reasoning for this step.
    pub reasoning: String,
    pub action: Action,
}

#[derive(Debug)]
pub enum ModelError {
    Backend(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Backend(msg) => write!(f, "model backend error: {msg}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// The core abstraction: anything that can decide the next agent action.
pub trait Model {
    /// Stable identifier, recorded in every trajectory (e.g. `claim-0.1.0+lora-7`).
    fn id(&self) -> String;
    fn generate(&self, request: &ModelRequest) -> Result<ModelResponse, ModelError>;
}

/// Deterministic model that replays a fixed list of responses.
pub struct ScriptedModel {
    id: String,
    script: Mutex<VecDeque<ModelResponse>>,
}

impl ScriptedModel {
    pub fn new(id: impl Into<String>, script: Vec<ModelResponse>) -> Self {
        Self {
            id: id.into(),
            script: Mutex::new(script.into()),
        }
    }
}

impl Model for ScriptedModel {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn generate(&self, _request: &ModelRequest) -> Result<ModelResponse, ModelError> {
        self.script
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| ModelError::Backend("script exhausted".into()))
    }
}
