#!/usr/bin/env python3
"""Local GI (SGF/SIF) & serum proteolysis and chemical degradation kinetics skill."""

import argparse
import json
import sys
from pathlib import Path

MAX_INPUT_BYTES = 2_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()

    if args.describe:
        print(
            json.dumps(
                {
                    "skill": "peptide-stability-kinetics",
                    "tier": "native-engine",
                    "actions": ["predict", "compare", "benchmark"],
                    "required": ["notation (predict) | parent_notation+variant_notations (compare) | records (benchmark)"],
                    "optional": {
                        "action": "predict",
                        "compartments": ["sgf", "sif", "serum"],
                        "compartment": "sif",
                        "sgf_ph": 1.2,
                        "formulation_ph": 7.4,
                        "verify_rdkit": False,
                        "identity_threshold": 0.4,
                        "stable_threshold_seconds": 1800.0,
                        "n_folds": 5,
                    },
                    "outputs": [
                        "proteolysis (sgf/sif/serum per-bond hazards, stability_index, bottleneck_stability_index, top_hotspots)",
                        "shielding_vs_linear_parent",
                        "chemical_degradation (aspartimide, deamidation, dkp, met_cys_oxidation, pyroglutamate)",
                        "summary",
                        "recommendations",
                        "epistemic_note",
                    ],
                },
                sort_keys=True,
            )
        )
        return

    try:
        if args.input is not None:
            if args.input.stat().st_size > MAX_INPUT_BYTES:
                raise ValueError("Input exceeds 2 MB")
            text = args.input.read_text(encoding="utf-8")
        else:
            text = sys.stdin.read(MAX_INPUT_BYTES + 1)
            if len(text.encode("utf-8")) > MAX_INPUT_BYTES:
                raise ValueError("Input exceeds 2 MB")

        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise TypeError("Input payload must be a JSON object")

        action = str(payload.pop("action", "predict")).strip().lower()
        if action not in {"predict", "compare", "benchmark"}:
            raise ValueError(f"Unsupported action {action!r}; choose 'predict', 'compare', or 'benchmark'")

        root = Path(__file__).resolve().parents[4] / "src"
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))

        from peppilot.chemistry.proteolysis_degradation import (
            benchmark_stability_dataset,
            compare_stability_variants,
            predict_stability_kinetics,
        )

        if action == "predict":
            allowed = {"notation", "compartments", "sgf_ph", "formulation_ph", "verify_rdkit"}
            if "notation" not in payload or set(payload) - allowed:
                raise ValueError("Invalid input fields for action='predict'")
            out = predict_stability_kinetics(**payload)
        elif action == "compare":
            allowed = {
                "parent_notation",
                "variant_notations",
                "compartment",
                "sgf_ph",
                "formulation_ph",
                "verify_rdkit",
            }
            if (
                "parent_notation" not in payload
                or "variant_notations" not in payload
                or set(payload) - allowed
            ):
                raise ValueError("Invalid input fields for action='compare'")
            out = compare_stability_variants(**payload)
        else:
            allowed = {
                "records",
                "compartment",
                "stable_threshold_seconds",
                "identity_threshold",
                "n_folds",
                "sgf_ph",
                "verify_rdkit",
            }
            if "records" not in payload or set(payload) - allowed:
                raise ValueError("Invalid input fields for action='benchmark'")
            out = benchmark_stability_dataset(**payload)

        print(json.dumps(out, sort_keys=True, allow_nan=False))
    except ImportError as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error": f"Optional dependency unavailable: {exc}",
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    except (ValueError, TypeError, OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
