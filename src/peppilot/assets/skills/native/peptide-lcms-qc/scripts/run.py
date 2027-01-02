#!/usr/bin/env python3
"""Local peptide LC-MS evidence matching, JSON stdin / file."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.describe:
        print(
            json.dumps(
                {
                    "skill": "peptide-lcms-qc",
                    "required": ["notation"],
                    "optional": {
                        "peaks": [],
                        "peak_csv": None,
                        "ppm_tolerance": 10.0,
                        "max_charge": 4,
                        "isotope_bins": 5,
                        "pH": 7.4,
                        "spectrum_type": "ms1",
                        "precursor_mz": None,
                        "precursor_charge": None,
                    },
                    "peak_schema": {
                        "mz": "positive number",
                        "intensity": "nonnegative number",
                        "optional_charge": "integer 1..12 (independently assigned)",
                    },
                    "outputs": [
                        "target",
                        "formula_hypotheses",
                        "intact_ms1_matches or ms2_fragment_matches",
                        "warnings",
                    ],
                },
                sort_keys=True,
            )
        )
        return
    try:
        if args.input and args.input.stat().st_size > 2_000_000:
            raise ValueError("Input exceeds 2 MB")
        text = args.input.read_text() if args.input else sys.stdin.read(2_000_001)
        if len(text) > 2_000_000:
            raise ValueError("Input exceeds 2 MB")
        payload = json.loads(text)
        allowed = {
            "notation",
            "peaks",
            "peak_csv",
            "ppm_tolerance",
            "max_charge",
            "isotope_bins",
            "pH",
            "spectrum_type",
            "precursor_mz",
            "precursor_charge",
        }
        if (
            not isinstance(payload, dict)
            or "notation" not in payload
            or set(payload) - allowed
        ):
            raise ValueError("Invalid input fields")
        if "peaks" in payload and "peak_csv" in payload:
            raise ValueError("Pass peaks or peak_csv, not both")
        root = Path(__file__).resolve().parents[4] / "src"
        if root.is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from peppilot.chemistry.lcms_qc import analyze, load_peak_csv

        if "peak_csv" in payload:
            payload["peaks"] = load_peak_csv(payload.pop("peak_csv"))
        out = analyze(**payload)
        print(json.dumps(out, sort_keys=True, allow_nan=False))
    except ImportError as exc:
        print(
            json.dumps(
                {"status": "error", "error": "Execution requires peppilot[lcms]"}
            ),
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
