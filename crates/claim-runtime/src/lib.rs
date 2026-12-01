//! # CLAIM Runtime
//!
//! Runs the agent loop: ask the model for an action, execute tools, feed
//! observations (including errors) back, and record a full [`Trajectory`]
//! that the Learning Engine can later verify and learn from.

use std::collections::HashMap;

use claim_model::{Action, Message, Model, ModelRequest, Role, ToolSpec};

/// A capability the agent can invoke.
pub trait Tool {
    fn spec(&self) -> ToolSpec;
    fn call(&self, args: &HashMap<String, String>) -> Result<String, String>;
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Box<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, tool: Box<dyn Tool>) {
        self.tools.insert(tool.spec().name, tool);
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools.get(name).map(|t| t.as_ref())
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self.tools.values().map(|t| t.spec()).collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }
}

#[derive(Debug, Clone)]
pub struct Step {
    pub reasoning: String,
    pub action: Action,
    pub observation: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    Completed,
    MaxStepsReached,
    ModelError(String),
}

/// Complete record of one agent run: the raw material for learning.
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub task: String,
    pub model_id: String,
    pub steps: Vec<Step>,
    pub final_answer: Option<String>,
    pub status: Status,
}

pub struct Agent {
    model: Box<dyn Model>,
    tools: ToolRegistry,
    max_steps: usize,
}

impl Agent {
    pub fn new(model: Box<dyn Model>, tools: ToolRegistry) -> Self {
        Self {
            model,
            tools,
            max_steps: 16,
        }
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn model_id(&self) -> String {
        self.model.id()
    }

    pub fn run(&self, task: &str) -> Trajectory {
        let specs = self.tools.specs();
        let mut messages = vec![Message {
            role: Role::User,
            content: task.to_string(),
        }];
        let mut steps: Vec<Step> = Vec::new();

        for _ in 0..self.max_steps {
            let request = ModelRequest {
                messages: messages.clone(),
                tools: specs.clone(),
            };
            let response = match self.model.generate(&request) {
                Ok(r) => r,
                Err(e) => {
                    return self.finish(task, steps, None, Status::ModelError(e.to_string()));
                }
            };

            match response.action.clone() {
                Action::Final { answer } => {
                    steps.push(Step {
                        reasoning: response.reasoning,
                        action: response.action,
                        observation: None,
                        error: None,
                    });
                    return self.finish(task, steps, Some(answer), Status::Completed);
                }
                Action::ToolCall { tool, args } => {
                    let result = match self.tools.get(&tool) {
                        Some(t) => t.call(&args),
                        None => Err(format!("unknown tool: {tool}")),
                    };
                    let (observation, error) = match result {
                        Ok(o) => (Some(o), None),
                        Err(e) => (None, Some(e)),
                    };
                    let feedback = match (&observation, &error) {
                        (Some(o), _) => o.clone(),
                        (None, Some(e)) => format!("ERROR: {e}"),
                        (None, None) => String::new(),
                    };
                    messages.push(Message {
                        role: Role::Assistant,
                        content: response.reasoning.clone(),
                    });
                    messages.push(Message {
                        role: Role::Tool,
                        content: feedback,
                    });
                    steps.push(Step {
                        reasoning: response.reasoning,
                        action: response.action,
                        observation,
                        error,
                    });
                }
            }
        }

        self.finish(task, steps, None, Status::MaxStepsReached)
    }

    fn finish(
        &self,
        task: &str,
        steps: Vec<Step>,
        final_answer: Option<String>,
        status: Status,
    ) -> Trajectory {
        Trajectory {
            task: task.to_string(),
            model_id: self.model.id(),
            steps,
            final_answer,
            status,
        }
    }
}
