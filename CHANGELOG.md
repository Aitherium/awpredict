# Changelog

## [0.3.0] - 2026-12-16

### Added

- **World Models v2 architectures**: Hierarchical JEPA (`awpredict.core.hierarchical_jepa`),
  Latent-Variable Stochastic JEPA with CVaR / minimax risk aggregation
  (`awpredict.core.stochastic_jepa`), Slot-JEPA object-centric dynamics
  (`awpredict.core.slot_jepa`), Continuous JEPA (`awpredict.core.continuous_jepa`),
  and Causal Active-VoI Hypothesis Planner (`awpredict.core.hypothesis_planner`).
- **Evaluation & export**: open-loop rollout evaluation (`awpredict.eval_openloop`),
  violation-of-expectation metrics (`awpredict.voe`), Platonic SVD alignment
  (`awpredict.platonic_svd`), gauntlet bundle runner (`awpredict.gauntlet_bundle`),
  and `"AWWM"` v2 cartridge export (`awpredict.export`).
- **Adapters**: ARC bridge (`arc_bridge`), PushT (`pusht`), and WorldEngine (`worldengine`).

## [0.1.6] - 2026-11-22

### Added

- `awpredict.adapters.routing_env.RoutingEnv`: mixture-of-experts routing as an
  EnvironmentAdapter - observe the last ubatch's per-layer experts, act with a
  candidate warm set, reward = the next ubatch's recall. Reads AXRL routing logs
  (`read_axrl`, with rotation), dependency-free.

### Fixed

- The wheel and sdist now carry `authors` and a `[project.urls]` Homepage, so the
  PyPI project is recognisably Aitherium's. Without them the publish lane's
  ownership test read an empty owner string off PyPI's record for 0.1.0-0.1.5 and
  refused every run (2026-11-22, run 44972396926) - a project of ours that could
  never publish again.

## [0.1.5] - 2026-11-06

### Added

- **motion**: animation as bone rotations and expression weights (ba1086e155)
- **world-stream**: a generative world-model contract for engines that keep the truth (55a82498f0)

## 0.1.4 — 2026-10-20

- `awpredict.viz`: a dream visualizer for any WorldModel engine — open-loop
  imagination and one-step predictions scored against the copy-last baseline,
  a 2D PCA of the latent trajectory, and a decoded filmstrip (LeWorldModel) or
  latent heatmap, rendered to one self-contained HTML page.
- `awpredict viz --engine lewm|mlp|concept --demo`: trains on a synthetic world
  and writes the page. Exit 0 written, 1 no rollout, 2 could not run.
- `MLPWorldModel.predict_latent(z, action)`: the vector-space step `predict`
  (which answers in state hashes) could not provide.

## 0.1.1 — 2026-10-04

- The Problem contract: `ProblemSpec`, a `Scorer` that can refuse, and one record
  shape per role (`Attempt` among them) — what awgym 0.1.1 imports.
- A command-line interface.
- The doctor's own measured NO now reaches its exit code.

## 0.1.0 — 2026-08-18

Initial public release.

- Extracted `world_model.core.lewm.LeWorldModel` (LeWM-style JEPA, value head
  included), `world_model.core.mlp.MLPWorldModel`, `world_model.contracts`,
- Extracted `awpredict.core.lewm.LeWorldModel` (LeWM-style JEPA, value head
  included), `awpredict.core.mlp.MLPWorldModel`, `awpredict.contracts`,
  the `code_world` example adapter, and the optional homeostatic online-LR
  controller, boundary-scrubbed of internal identifiers.
- Added `tests/test_value_head.py` — the value head shipped with zero test
  coverage; this asserts it's structurally inert when off and actually fits
  a target when on, not just plumbing-correct.
- `RESULTS.md`: two negative findings from running this against ARC-AGI-3
  (a two-line lookup beats the trained model on 98.9% of rows; an
  aggregate-accuracy ranking picked the worst individual predictor as
  champion), plus the current ARC-AGI-3 solve rate.
