#!/usr/bin/env python3
"""Heavy-CLI entrypoint for Physics-Rollout & Pareto-EHVI MCTS Macrocycle Optimizer (Track #2)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "src"
if ROOT.is_dir() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from peppilot.design.mcts_physics import (
    SUPPORTED_OPTIMIZATION_MODES,
    SUPPORTED_PARETO_SELECTION_POLICIES,
    SUPPORTED_PERMEABILITY_MODES,
    SUPPORTED_ROLLOUT_MODES,
    SUPPORTED_SELECTION_POLICIES,
)
from peppilot.ecosystem import run_mcts_macrocycle_optimization


def main() -> None:
    ap = argparse.ArgumentParser(description="Physics-Rollout & Pareto-EHVI MCTS Macrocycle Optimizer")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--input", default=None)
    args = ap.parse_args()
    if args.describe:
        print(
            json.dumps(
                {
                    "skill": "mcts-macrocycle-optimizer",
                    "version": "2.0.0",
                    "rollout_modes": list(SUPPORTED_ROLLOUT_MODES),
                    "selection_policies": list(SUPPORTED_SELECTION_POLICIES),
                    "optimization_modes": list(SUPPORTED_OPTIMIZATION_MODES),
                    "pareto_selection_policies": list(SUPPORTED_PARETO_SELECTION_POLICIES),
                    "permeability_modes": list(SUPPORTED_PERMEABILITY_MODES),
                    "inputs": [
                        "notation",
                        "max_depth",
                        "iterations",
                        "top_k",
                        "rollout_mode",
                        "selection_policy",
                        "optimization_mode",
                        "pareto_selection_policy",
                        "permeability_mode",
                        "reference_point",
                        "ehvi_weight",
                        "batch_size",
                        "max_workers",
                        "num_conformers",
                        "receptor_path",
                        "target_interactions_json",
                        "pocket_docking_optimize_pose",
                        "cpmp_root",
                        "history_records",
                        "objectives",
                        "gp_uncertainty_weight",
                        "fixed_positions",
                        "seed",
                    ],
                }
            )
        )
        return
    payload = json.loads(Path(args.input).read_text(encoding="utf-8")) if args.input else json.loads(sys.stdin.read() or "{}")
    out = run_mcts_macrocycle_optimization(
        payload["notation"],
        max_depth=int(payload.get("max_depth", 3)),
        iterations=int(payload.get("iterations", 45)),
        top_k=int(payload.get("top_k", 5)),
        pH=float(payload.get("pH", 7.4)),
        fixed_positions=payload.get("fixed_positions"),
        seed=int(payload.get("seed", 42)),
        rollout_mode=str(payload.get("rollout_mode", "heuristic")),
        selection_policy=str(payload.get("selection_policy", "ucb1")),
        optimization_mode=str(payload.get("optimization_mode", "scalar")),
        pareto_selection_policy=str(payload.get("pareto_selection_policy", "ehvi")),
        permeability_mode=str(payload.get("permeability_mode", "chameleonic_3d")),
        reference_point=payload.get("reference_point"),
        ehvi_weight=float(payload.get("ehvi_weight", 0.65)),
        exploration_c=float(payload.get("exploration_c", 1.2)),
        batch_size=int(payload.get("batch_size", 1)),
        max_workers=int(payload.get("max_workers", 1)),
        num_conformers=int(payload.get("num_conformers", 4)),
        receptor_path=payload.get("receptor_path"),
        target_interactions_json=payload.get("target_interactions_json"),
        pocket_docking_optimize_pose=bool(payload.get("pocket_docking_optimize_pose", True)),
        cpmp_root=str(payload.get("cpmp_root", "")),
        history_records=payload.get("history_records"),
        objectives=payload.get("objectives"),
        gp_uncertainty_weight=float(payload.get("gp_uncertainty_weight", 0.15)),
        max_mw=float(payload["max_mw"]) if payload.get("max_mw") is not None else None,
        max_abs_charge=int(payload["max_abs_charge"]) if payload.get("max_abs_charge") is not None else None,
    )
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
