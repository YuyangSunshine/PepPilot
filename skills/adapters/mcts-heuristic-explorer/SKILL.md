---
name: mcts-heuristic-explorer
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Physics-Rollout & Multi-Objective Pareto-Hypervolume (EHVI) MCTS macrocycle & bicycle optimizer with RDKit 3D conformer, dual-solvent chameleonic 3D-PSA, SPPS/cyclization feasibility, pocket docking, CPMP permeability, Tobit-EI GP uncertainty, and deterministic batched parallel evaluation.
---

# `mcts-heuristic-explorer` (`Tier 2: Physics-Rollout & Pareto-EHVI MCTS Macrocycle Optimizer`)

> **Capabilities**: Supports scalar Physics-Rollout MCTS (`optimization_mode="scalar"`: `heuristic`, `rdkit_3d`, `chameleonic_3d`, `pocket_docking`, `cpmp`, `gp_surrogate`, `hybrid` with PUCT/UCB1) and true **Multi-Objective Pareto-Hypervolume / Expected Hypervolume Improvement (EHVI) MCTS** (`optimization_mode="pareto_ehvi"` with `pareto_selection_policy="ehvi"|"pareto_ucb"`) jointly optimizing **binding score + dual-solvent chameleonic 3D-PSA (#17) + SPPS/cyclization feasibility** with exact 2D/3D dominated hypervolume, independent censoring-aware Tobit-GP surrogates, virtual loss, and bit-exact batched parallel evaluation. Core implementation lives in [`src/peppilot/design/pareto_ehvi.py`](../../../src/peppilot/design/pareto_ehvi.py), [`src/peppilot/design/mcts_physics.py`](../../../src/peppilot/design/mcts_physics.py), and [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py).

# Multi-Step Physics-Rollout & Pareto-EHVI MCTS Macrocycle Optimizer (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`:
- Scalar mode: `{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "rollout_mode": "rdkit_3d", "selection_policy": "puct", "max_depth": 3, "iterations": 24, "batch_size": 2, "max_workers": 2, "top_k": 5}`
- Pareto-EHVI mode: `{"notation": "cyclo(A-F-R-L-G-V)", "optimization_mode": "pareto_ehvi", "pareto_selection_policy": "ehvi", "permeability_mode": "chameleonic_3d", "max_depth": 3, "iterations": 24, "batch_size": 2, "max_workers": 2, "top_k": 8}`
