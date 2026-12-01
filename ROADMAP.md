# Roadmap

## v0.1: Skeleton (this repo)
- [x] Workspace with one crate per CLAIM layer
- [x] Agent loop with tool calling and error feedback
- [x] Verifier + experience store + JSONL dataset export
- [x] Benchmark runner and regression-blocked registry

## v0.2: Real backends
- [ ] Local inference backend for the model (e.g. Candle or llama.cpp bindings)
- [ ] Structured tool-call parsing and JSON-schema tool specs
- [ ] Persistent experience store (SQLite / Parquet)

## v0.3: Learning
- [ ] Task-specific verifiers (unit tests, checkers, graders)
- [ ] LoRA training pipeline and adapter loading
- [ ] Distillation from a teacher model
- [ ] Failure-aware datasets (error and recovery pairs)

## v0.4: Evaluation and registry
- [ ] Benchmark suites for planning, tool use, error recovery
- [ ] Registry persistence, signed artifacts, rollback
- [ ] Automated retrain, evaluate, promote pipeline

## v1.0
- [ ] Stable APIs, docs site, reproducible training recipes
