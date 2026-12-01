# Contributing to CLAIM

1. Fork and create a feature branch.
2. `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` must pass.
3. Keep each change inside the layer it belongs to (model / runtime / learning / eval).
4. Open a pull request describing the behaviour change and how you tested it.

Training data only ever comes from **verified** experiences. Changes that weaken verification need a clear justification.
