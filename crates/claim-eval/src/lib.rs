//! # CLAIM Evaluation and Model Registry
//!
//! Benchmarks a model, versions it, and refuses to promote a candidate that
//! regresses against the active model.

use std::fmt;

use claim_runtime::{Agent, Status};

#[derive(Debug, Clone)]
pub struct BenchmarkTask {
    pub name: String,
    pub prompt: String,
    /// The final answer must contain this text to pass.
    pub expected: String,
}

#[derive(Debug, Clone)]
pub struct EvalReport {
    pub model_id: String,
    pub passed: usize,
    pub total: usize,
}

impl EvalReport {
    pub fn score(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            self.passed as f32 / self.total as f32
        }
    }
}

/// Run every task with a fresh agent and count passes.
pub fn run_benchmark(make_agent: impl Fn() -> Agent, tasks: &[BenchmarkTask]) -> EvalReport {
    let mut passed = 0;
    let mut model_id = String::new();
    for task in tasks {
        let agent = make_agent();
        model_id = agent.model_id();
        let t = agent.run(&task.prompt);
        let ok = t.status == Status::Completed
            && t.final_answer
                .as_deref()
                .map(|a| a.contains(&task.expected))
                .unwrap_or(false);
        if ok {
            passed += 1;
        }
    }
    EvalReport {
        model_id,
        passed,
        total: tasks.len(),
    }
}

#[derive(Debug, Clone)]
pub struct ModelVersion {
    pub model_id: String,
    pub version: u32,
    pub score: f32,
}

#[derive(Debug)]
pub enum PromoteError {
    NotFound(u32),
    Regression { active: f32, candidate: f32 },
}

impl fmt::Display for PromoteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PromoteError::NotFound(v) => write!(f, "version {v} not found"),
            PromoteError::Regression { active, candidate } => write!(
                f,
                "regression: candidate scored {candidate:.2}, active scored {active:.2}"
            ),
        }
    }
}

impl std::error::Error for PromoteError {}

pub struct ModelRegistry {
    versions: Vec<ModelVersion>,
    active: Option<usize>,
    tolerance: f32,
}

impl ModelRegistry {
    pub fn new(tolerance: f32) -> Self {
        Self {
            versions: Vec::new(),
            active: None,
            tolerance,
        }
    }

    /// Register a benchmarked model and return its version number.
    pub fn register(&mut self, report: &EvalReport) -> u32 {
        let version = self.versions.len() as u32 + 1;
        self.versions.push(ModelVersion {
            model_id: report.model_id.clone(),
            version,
            score: report.score(),
        });
        version
    }

    /// Make a version the active model unless it regresses.
    pub fn promote(&mut self, version: u32) -> Result<(), PromoteError> {
        let idx = self
            .versions
            .iter()
            .position(|v| v.version == version)
            .ok_or(PromoteError::NotFound(version))?;
        if let Some(a) = self.active {
            let active = self.versions[a].score;
            let candidate = self.versions[idx].score;
            if candidate + self.tolerance < active {
                return Err(PromoteError::Regression { active, candidate });
            }
        }
        self.active = Some(idx);
        Ok(())
    }

    pub fn active(&self) -> Option<&ModelVersion> {
        self.active.map(|i| &self.versions[i])
    }
}
