//! `claim`: demo of the full continuous-improvement loop with a scripted model.

use std::collections::HashMap;

use claim_eval::{run_benchmark, BenchmarkTask, ModelRegistry};
use claim_learning::{build_sft_dataset, to_jsonl, CompletionVerifier, ExperienceStore};
use claim_model::{Action, ModelResponse, ScriptedModel, ToolSpec};
use claim_runtime::{Agent, Tool, ToolRegistry};

struct UpperTool;

impl Tool for UpperTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "upper".into(),
            description: "Uppercase the `text` argument".into(),
        }
    }

    fn call(&self, args: &HashMap<String, String>) -> Result<String, String> {
        args.get("text")
            .map(|t| t.to_uppercase())
            .ok_or_else(|| "missing `text` argument".to_string())
    }
}

fn args(text: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    m.insert("text".to_string(), text.to_string());
    m
}

fn make_agent() -> Agent {
    let script = vec![
        // First attempt picks a tool that does not exist (error recovery).
        ModelResponse {
            reasoning: "Try the shout tool.".into(),
            action: Action::ToolCall {
                tool: "shout".into(),
                args: args("hello"),
            },
        },
        ModelResponse {
            reasoning: "shout failed; upper is available.".into(),
            action: Action::ToolCall {
                tool: "upper".into(),
                args: args("hello"),
            },
        },
        ModelResponse {
            reasoning: "Tool returned the result.".into(),
            action: Action::Final {
                answer: "HELLO".into(),
            },
        },
    ];
    let mut tools = ToolRegistry::new();
    tools.register(Box::new(UpperTool));
    Agent::new(Box::new(ScriptedModel::new("claim-scripted-0.1", script)), tools)
}

fn main() {
    // 1. Run the agent and record the trajectory.
    let agent = make_agent();
    let trajectory = agent.run("Shout the word hello");
    println!("status: {:?}, answer: {:?}", trajectory.status, trajectory.final_answer);

    // 2. Verify and store the experience.
    let mut store = ExperienceStore::new();
    let verdict = store.record(trajectory, &CompletionVerifier).verdict.clone();
    println!("verdict: passed={} ({})", verdict.passed, verdict.reason);

    // 3. Generate a dataset from verified experiences.
    let dataset = build_sft_dataset(&store, 1.0);
    print!("dataset:\n{}", to_jsonl(&dataset));

    // 4. Benchmark and register the model, blocking regressions.
    let tasks = vec![BenchmarkTask {
        name: "shout".into(),
        prompt: "Shout the word hello".into(),
        expected: "HELLO".into(),
    }];
    let report = run_benchmark(make_agent, &tasks);
    let mut registry = ModelRegistry::new(0.0);
    let v = registry.register(&report);
    match registry.promote(v) {
        Ok(()) => println!("promoted {} v{} (score {:.2})", report.model_id, v, report.score()),
        Err(e) => println!("promotion blocked: {e}"),
    }
}
