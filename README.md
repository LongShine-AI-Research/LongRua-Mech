# LongRua-Mech (`longmech`)

**LongRua-Mech** is an independent, **Contract-Governed Robot-Use Agent (RUA 2.0)** runtime for general-purpose robotic manipulation.

## Core Idea

Existing Code-as-Policy / RUA 1.0 agents delegate both high-level orchestration and physical verification to an LLM's free-form code and context. LongRua-Mech separates **Policy Agency** from **Physical Accountability** through a 5-layer task-agnostic runtime + verifiable evaluation control plane:

- **L0–L1 `longmech.protocol`**: Whitelisted observation envelope and typed device backend (calibrated multi-view measurement, kinematics, sight).
- **L2 `longmech.evidence`**: First-class typed judge algebra (`Calibration`, `Sighting`, `Gate`, `Verdict`, `Outcome`, `EpisodeMemory`) and calibration verification.
- **L3 `longmech.mechanisms`**: Built-in task-agnostic manipulation spine (`pick_and_place` / `acquire` / `transfer`), benchmark-agnostic contact contract (`contact`), and contact-gated servo primitives (`serve`). Zero task constants.
- **L4 `longmech.runtime`**: Contract-governed execution engine, AST sandbox, non-overridable host guards, budgeted recovery, and static compliance gate.
- **L5 `longmech.agent`**: Unified single-source-of-truth configuration, zero-leak prompt assembly (official Detail Description only), and model wire adapters.
- **`longmech.ctl` (`mechctl`)**: Ledger-verified distributed evaluation control plane enforcing invariants `I1–I8`.

## Quick Verification (Zero-GPU)

```bash
ruff check src tests
python tools/check_boundary.py
pytest -q
```

## License & Provenance

Licensed under Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [PROVENANCE.md](PROVENANCE.md).
