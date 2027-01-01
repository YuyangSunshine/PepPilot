"""Command line entry: python -m peppilot.experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .analysis import summarize
from .contracts import RunBlocked, public_json
from .manifest import write_manifest
from .runner import preflight_manifest, run_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze, preflight, run, and summarize PepPilot experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Freeze the actual task files and current implementation; no model calls.")
    plan.add_argument("--config", required=True)
    plan.add_argument("--out", required=True)
    preflight = commands.add_parser("preflight", help="Check dependencies and backend configuration; no experiments.")
    preflight.add_argument("--manifest", required=True)
    preflight.add_argument("--backend", default="peppilot.experiments.backend")
    run = commands.add_parser("run", help="Execute selected runs through a real backend.")
    run.add_argument("--manifest", required=True)
    run.add_argument("--out", "--output-root", dest="out", required=True)
    run.add_argument("--backend", default="peppilot.experiments.backend")
    run.add_argument("--method", action="append")
    run.add_argument("--task-id", action="append")
    run.add_argument("--run-id", action="append")
    scope = run.add_mutually_exclusive_group()
    scope.add_argument("--max-runs", type=int, default=1)
    scope.add_argument("--all", action="store_true", help="Run all selected unfinished entries.")
    run.add_argument("--resume", action="store_true", help="Continue checkpoints while retaining all previous costs.")
    run.add_argument("--dry-run", action="store_true", help="Preflight only; do not call backend.run.")
    summary = commands.add_parser("summary", help="Report all manifest entries, including blocked and missing runs.")
    summary.add_argument("--manifest", required=True)
    summary.add_argument("--runs", required=True)
    summary.add_argument("--out", required=True)
    summary.add_argument("--include-fixture", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            manifest = write_manifest(args.config, args.out)
            output = {"manifest": str(Path(args.out).resolve()), "experiment_id": manifest["experiment_id"],
                      "mode": manifest["mode"], "expected_runs": manifest["expected_runs"]}
            code = 0
        elif args.command == "preflight" or (args.command == "run" and args.dry_run):
            output = preflight_manifest(args.manifest, backend=args.backend)
            code = 0 if output["ready"] else 2
        elif args.command == "run":
            results = run_manifest(
                args.manifest, args.out, backend=args.backend, resume=args.resume,
                methods=args.method, task_ids=args.task_id, run_ids=args.run_id,
                max_runs=None if args.all else args.max_runs,
            )
            output = {"selected_runs": len(results), "runs": [
                {key: row.get(key) for key in ("run_id", "method", "status", "code", "verified_success", "resume_required")}
                for row in results
            ]}
            code = 0 if all(row.get("status") == "completed" for row in results) else 2
        else:
            output = summarize(args.manifest, args.runs, args.out, include_fixture=args.include_fixture)
            code = 0
        print(json.dumps(public_json(output), ensure_ascii=False, indent=2))
        return code
    except RunBlocked as exc:
        print(json.dumps({"status": "blocked", "code": exc.code, "reason": exc.reason}, ensure_ascii=False))
        return 2
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(json.dumps({"status": "invalid_configuration", "exception_type": type(exc).__name__, "reason": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main())
