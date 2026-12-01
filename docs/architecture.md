# CLAIM Architecture

## Data flow

1. **Runtime** executes a task with a `Model` and a `ToolRegistry`, producing a `Trajectory`
   (task, model id, steps with reasoning/action/observation/error, final answer, status).
2. **Learning Engine** verifies the trajectory (`Verifier`), stores it as an `Experience`,
   and turns verified experiences into `TrainingExample`s.
3. A `LoraTrainer` / `Distiller` produces a candidate model (adapter) from the dataset.
4. **Evaluation** benchmarks the candidate; the **Registry** versions it and only promotes it if it
   does not regress against the active model.
5. The promoted model is served by the Runtime and the cycle repeats.

## Design rules

- Only verified experiences become training data.
- Errors and recoveries are first-class: failed tool calls are recorded and fed back to the model.
- Every trajectory records the exact model id that produced it.
- No promotion without a benchmark run.
