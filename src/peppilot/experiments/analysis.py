"""Manifest-complete summaries that keep execution and verification separate."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import math
import os
from pathlib import Path
import random
import statistics
import tempfile
from typing import Any, Iterable

from .contracts import BUDGET_KINDS, RunSpec, atomic_json, read_json, utc_now
from .manifest import load_manifest


def _number(value: Any) -> float | None:
    if isinstance(value, (bool, int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def collect_runs(manifest_path: str | Path, output_root: str | Path) -> list[dict[str, Any]]:
    manifest = load_manifest(manifest_path)
    rows = []
    for value in manifest["runs"]:
        spec = RunSpec.from_dict(value)
        run_dir = Path(output_root) / spec.run_id
        result_path = run_dir / "result.json"
        result = read_json(result_path) if result_path.exists() else {}
        if result and (result.get("run_id") != spec.run_id or result.get("protocol_digest") != spec.protocol_digest):
            raise ValueError("A result does not match its frozen manifest.")
        report = result.get("report") or {}
        budget = result.get("budget") or {}
        row = {
            "run_id": spec.run_id, "task_id": spec.task_id, "family_id": spec.family_id,
            "split": spec.split, "mode": spec.mode, "method": spec.method,
            "model_profile": spec.model_profile, "repeat": spec.repeat, "seed": spec.seed,
            "protocol_digest": spec.protocol_digest,
            "status": result.get("status", "pending"), "attempted": bool(result.get("attempted", False)),
            "code": result.get("code", (result.get("preflight") or {}).get("code")),
            "report_status": report.get("status"),
            "execution_status": report.get("execution_status", result.get("execution_status")),
            "executor_attempts": report.get("executor_attempts", result.get("executor_attempts")),
            "executor_failures": report.get("executor_failures", result.get("executor_failures")),
            "planner_error_count": report.get("planner_error_count", result.get("planner_error_count")),
            "computational_success": report.get("computational_success") if isinstance(report.get("computational_success"), bool) else None,
            "delivery_status": report.get("delivery_status"),
            "verified_success": None, "evaluation_status": "not_evaluated",
            "elapsed_seconds": result.get("elapsed_seconds"),
            "elapsed_seconds_complete": result.get("elapsed_seconds_complete"),
            "accounting_complete": budget.get("accounting_complete"),
        }
        for kind in BUDGET_KINDS:
            row[kind] = budget.get("used", {}).get(kind)
            row[f"reserved_{kind}"] = budget.get("reserved", {}).get(kind)
        for key, value in (report.get("metrics") or {}).items():
            if _number(value) is not None:
                row[f"metric.{key}"] = value
        evaluation_path = run_dir / "evaluation.json"
        if evaluation_path.exists():
            evaluation = read_json(evaluation_path)
            if evaluation.get("run_id") != spec.run_id or evaluation.get("protocol_digest") != spec.protocol_digest:
                raise ValueError("Independent evaluation belongs to a different submission or protocol.")
            row["evaluation_status"] = str(evaluation.get("status", "unknown"))
            reviewed = (
                spec.mode == "test"
                and evaluation.get("independent") is True
                and evaluation.get("status") == "completed"
                and isinstance(evaluation.get("verified_success"), bool)
            )
            if reviewed:
                row["verified_success"] = evaluation["verified_success"]
            elif spec.mode != "test":
                row["evaluation_status"] = "development_only"
            for key, value in (evaluation.get("metrics") or {}).items():
                if _number(value) is not None:
                    row[f"evaluation.{key}"] = value
        rows.append(row)
    return rows


def _family_macro_mean(rows: Iterable[dict[str, Any]], metric: str) -> float | None:
    families: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        value = _number(row.get(metric))
        if value is not None:
            families[row["family_id"]][row["task_id"]].append(value)
    family_values = [
        statistics.mean(statistics.mean(values) for values in tasks.values())
        for tasks in families.values()
    ]
    return statistics.mean(family_values) if family_values else None


def method_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["model_profile"], row["protocol_digest"], row["mode"])].append(row)
    output = []
    for (method, model, protocol, mode), group in groups.items():
        reviewed = [row for row in group if row["verified_success"] is not None]
        complete = len(reviewed) == len(group)
        summary = {
            "method": method, "model_profile": model, "protocol_digest": protocol, "mode": mode,
            "scheduled_runs": len(group), "attempted_runs": sum(row["attempted"] for row in group),
            "families": len({row["family_id"] for row in group}),
            "tasks": len({row["task_id"] for row in group}),
            "status_counts": dict(Counter(row["status"] for row in group)),
            "execution_status_counts": dict(Counter(row.get("execution_status") or "unreported" for row in group)),
            "executor_attempts": sum(row.get("executor_attempts") or 0 for row in group),
            "executor_failures": sum(row.get("executor_failures") or 0 for row in group),
            "planner_error_count": sum(row.get("planner_error_count") or 0 for row in group),
            "independently_evaluated_runs": len(reviewed),
            "verified_successes": sum(bool(row["verified_success"]) for row in reviewed),
            "verified_success_rate": _family_macro_mean(group, "verified_success") if complete else None,
            "verification_complete": complete,
            "computational_success_rate_observed": _family_macro_mean(group, "computational_success"),
            "accounting_complete_runs": sum(row["accounting_complete"] is True for row in group),
        }
        for metric in (*BUDGET_KINDS, "elapsed_seconds"):
            values = [_number(row.get(metric)) for row in group]
            observed = [value for value in values if value is not None]
            summary[f"mean_{metric}_observed"] = statistics.mean(observed) if observed else None
        output.append(summary)
    return output


def _quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired_family_comparison(
    rows: list[dict[str, Any]], baseline: str, *, focal: str = "peppilot",
    model_profile: str | None = None, metric: str = "verified_success",
    bootstrap_samples: int = 2000, seed: int = 0,
) -> dict[str, Any]:
    """Paired, equally weighted family effects; candidates are never replicates."""
    selected = [row for row in rows if row["model_profile"] == model_profile and row["method"] in {focal, baseline}]
    protocols = {row["protocol_digest"] for row in selected}
    if len(protocols) > 1:
        raise ValueError("Do not combine different protocols or resource budgets in a comparison.")
    pairs: dict[tuple[Any, ...], dict[str, float | None]] = defaultdict(dict)
    for row in selected:
        key = (row["family_id"], row["task_id"], row["repeat"])
        if row["method"] in pairs[key]:
            raise ValueError("Duplicate method result for a task/repeat pair.")
        pairs[key][row["method"]] = _number(row.get(metric))
    missing = [key for key, pair in pairs.items() if pair.get(focal) is None or pair.get(baseline) is None]
    result: dict[str, Any] = {
        "focal": focal, "baseline": baseline, "model_profile": model_profile,
        "metric": metric, "expected_pairs": len(pairs), "missing_pairs": len(missing),
        "complete": bool(pairs) and not missing,
        "independent_unit": "family", "mean_difference": None, "ci95": None,
    }
    if not result["complete"]:
        return result
    families: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (family, task, _repeat), pair in pairs.items():
        families[family][task].append(pair[focal] - pair[baseline])  # type: ignore[operator]
    effects = {
        family: statistics.mean(statistics.mean(values) for values in tasks.values())
        for family, tasks in families.items()
    }
    values = list(effects.values())
    result.update(families=len(values), family_differences=effects, mean_difference=statistics.mean(values))
    if len(values) < 5:
        result["uncertainty_note"] = "Fewer than five independent families; report individual effects, not a population confidence interval."
        return result
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive.")
    rng = random.Random(seed)
    samples = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(bootstrap_samples)]
    result.update(ci95=[_quantile(samples, 0.025), _quantile(samples, 0.975)],
                  bootstrap_samples=bootstrap_samples, bootstrap_seed=seed,
                  uncertainty_note="Paired family-cluster bootstrap; repeat seeds and related task variants do not increase the number of independent families.")
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def summarize(
    manifest_path: str | Path, output_root: str | Path, destination: str | Path,
    *, include_fixture: bool = False,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    rows = collect_runs(manifest_path, output_root)
    if not include_fixture:
        rows = [row for row in rows if row["mode"] != "fixture"]
    destination = Path(destination)
    comparisons = []
    for model in dict.fromkeys(row["model_profile"] for row in rows):
        for baseline in ("react", "fixed_strategy"):
            comparisons.append(paired_family_comparison(rows, baseline, model_profile=model))
    summary = {
        "schema_version": 1, "created_at": utc_now(),
        "experiment_id": manifest["experiment_id"], "mode": manifest["mode"],
        "manifest_digest": manifest["manifest_digest"],
        "scheduled_runs": len(rows), "methods": method_summary(rows),
        "verified_comparisons": comparisons,
        "notes": [
            "Pending, blocked, failed, and unverified runs remain visible.",
            "Execution completion and development computational scores are not independently verified success.",
            "A verified success rate is withheld until all scheduled runs in that method group have independent final outcomes.",
            "Final evaluators must record failed/no-submission outcomes explicitly; missing evaluations are not silently converted to zero.",
        ],
    }
    _write_csv(destination / "runs.csv", rows)
    _write_csv(destination / "methods.csv", summary["methods"])
    atomic_json(destination / "summary.json", summary)
    return summary
