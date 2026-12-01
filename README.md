# CLAIM

**Continual Learning Agent Intelligence Model** — a product by Fixactly.

An open-source, Rust-based AI model built to power AI agents and to keep improving them through **verified execution experiences**.

## Vision

CLAIM aims to progressively improve an agent's:

- Reasoning and decision-making
- Multi-step planning
- Tool selection and utilization
- Task execution
- Error recovery
- Learning from previous execution experiences

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│ CLAIM Model            the actual AI intelligence model │
├─────────────────────────────────────────────────────────┤
│ CLAIM Runtime          agent execution · tool calling · │
│                        orchestration                    │
├─────────────────────────────────────────────────────────┤
│ CLAIM Learning Engine  experience monitoring ·          │
│                        verification · dataset generation│
│                        · distillation · LoRA            │
├─────────────────────────────────────────────────────────┤
│ CLAIM Evaluation &     benchmarking · versioning ·      │
│ Model Registry         regression prevention            │
└─────────────────────────────────────────────────────────┘
```

### The continuous improvement cycle

```
  run agent ─► record trajectory ─► verify ─► build dataset
      ▲                                            │
      │                                            ▼
  promote model ◄─ benchmark / no regression ◄─ distill + LoRA
```

| Layer | Crate | Status |
|-------|-------|--------|
| Model | `claim-model` | `Model` trait + scripted model |
| Runtime | `claim-runtime` | Agent loop, tool registry, trajectories, error feedback |
| Learning Engine | `claim-learning` | Verifier, experience store, SFT dataset (JSONL), LoRA/distill traits |
| Evaluation & Registry | `claim-eval` | Benchmark runner, versioned registry, regression-blocked promotion |
| CLI | `claim-cli` | End-to-end demo of the loop |

## Quick start

```bash
cargo run -p claim-cli     # runs the full loop with a scripted model
cargo test --workspace
```

## Repository layout

```
crates/      Rust workspace (one crate per layer)
docs/        Architecture and design notes
benchmarks/  Benchmark task definitions
datasets/    Generated training data (git-ignored)
```

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
