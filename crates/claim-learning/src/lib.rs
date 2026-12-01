//! # CLAIM Learning Engine
//!
//! Turns raw trajectories into training signal:
//!
//! 1. **Experience monitoring**: every [`Trajectory`] is recorded.
//! 2. **Verification**: a [`Verifier`] decides whether the run actually succeeded.
//! 3. **Dataset generation**: verified runs become [`TrainingExample`]s.
//! 4. **Distillation / LoRA**: [`Distiller`] and [`LoraTrainer`] are the extension
//!    points where real training backends plug in.

use claim_model::Action;
use claim_runtime::{Status, Trajectory};

#[derive(Debug, Clone)]
pub struct Verdict {
    pub passed: bool,
    pub score: f32,
    pub reason: String,
}

/// Decides whether a trajectory is trustworthy enough to learn from.
pub trait Verifier {
    fn verify(&self, trajectory: &Trajectory) -> Verdict;
}

/// Baseline verifier: the run must complete with a non-empty answer.
/// Real deployments should add task-specific verifiers (tests, checkers, graders).
pub struct CompletionVerifier;

impl Verifier for CompletionVerifier {
    fn verify(&self, t: &Trajectory) -> Verdict {
        let answered = t
            .final_answer
            .as_deref()
            .map(|a| !a.trim().is_empty())
            .unwrap_or(false);
        if t.status == Status::Completed && answered {
            Verdict {
                passed: true,
                score: 1.0,
                reason: "completed with an answer".into(),
            }
        } else {
            Verdict {
                passed: false,
                score: 0.0,
                reason: format!("status {:?}, answered: {answered}", t.status),
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Experience {
    pub trajectory: Trajectory,
    pub verdict: Verdict,
}

#[derive(Default)]
pub struct ExperienceStore {
    experiences: Vec<Experience>,
}

impl ExperienceStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Verify a trajectory and store it with its verdict.
    pub fn record(&mut self, trajectory: Trajectory, verifier: &dyn Verifier) -> &Experience {
        let verdict = verifier.verify(&trajectory);
        self.experiences.push(Experience {
            trajectory,
            verdict,
        });
        self.experiences.last().unwrap()
    }

    pub fn len(&self) -> usize {
        self.experiences.len()
    }

    pub fn is_empty(&self) -> bool {
        self.experiences.is_empty()
    }

    pub fn verified(&self, min_score: f32) -> Vec<&Experience> {
        self.experiences
            .iter()
            .filter(|e| e.verdict.passed && e.verdict.score >= min_score)
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct TrainingExample {
    pub prompt: String,
    pub completion: String,
}

fn render_action(action: &Action) -> String {
    match action {
        Action::ToolCall { tool, args } => {
            let mut pairs: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
            pairs.sort();
            format!("{tool}({})", pairs.join(", "))
        }
        Action::Final { answer } => format!("final({answer:?})"),
    }
}

/// Convert verified experiences into supervised fine-tuning examples.
pub fn build_sft_dataset(store: &ExperienceStore, min_score: f32) -> Vec<TrainingExample> {
    store
        .verified(min_score)
        .into_iter()
        .map(|e| {
            let mut completion = String::new();
            for step in &e.trajectory.steps {
                completion.push_str(&format!("Thought: {}\n", step.reasoning));
                completion.push_str(&format!("Action: {}\n", render_action(&step.action)));
                if let Some(o) = &step.observation {
                    completion.push_str(&format!("Observation: {o}\n"));
                }
                if let Some(err) = &step.error {
                    completion.push_str(&format!("Error: {err}\n"));
                }
            }
            TrainingExample {
                prompt: e.trajectory.task.clone(),
                completion,
            }
        })
        .collect()
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Serialize a dataset as JSON Lines (one example per line).
pub fn to_jsonl(examples: &[TrainingExample]) -> String {
    examples
        .iter()
        .map(|e| {
            format!(
                "{{\"prompt\":\"{}\",\"completion\":\"{}\"}}\n",
                json_escape(&e.prompt),
                json_escape(&e.completion)
            )
        })
        .collect()
}

/// A trained LoRA adapter on disk.
#[derive(Debug, Clone)]
pub struct AdapterArtifact {
    pub path: String,
    pub base_model_id: String,
}

/// Extension point: train a LoRA adapter from a dataset.
pub trait LoraTrainer {
    fn train(
        &self,
        base_model_id: &str,
        data: &[TrainingExample],
    ) -> Result<AdapterArtifact, String>;
}

/// Extension point: distill a larger teacher's behaviour into a smaller model.
pub trait Distiller {
    fn distill(&self, teacher_id: &str, data: &[TrainingExample]) -> Result<String, String>;
}
