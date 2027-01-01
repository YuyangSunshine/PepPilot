"""Run one fixed manifest through a real, explicitly selected backend."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import copy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import traceback
from typing import Any, Mapping

from .budget import BudgetExceeded, BudgetLedger
from .contracts import RunBlocked, RunSpec, atomic_json, canonical_json, public_json, read_json, utc_now
from .manifest import load_manifest, source_record


@dataclass
class RunContext:
    spec: RunSpec
    ledger: BudgetLedger
    run_dir: Path
    public_task: dict[str, Any]
    _event_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def task_dir(self) -> Path:
        return Path(self.spec.task_source).parent if self.spec.task_source else self.run_dir

    def checkpoint(self, state: Mapping[str, Any]) -> None:
        atomic_json(self.run_dir / "checkpoint.json", {
            "run_id": self.spec.run_id,
            "protocol_digest": self.spec.protocol_digest,
            "updated_at": utc_now(),
            "ledger_events": self.ledger.snapshot()["events"],
            "state": dict(state),
        })

    def load_checkpoint(self) -> dict[str, Any] | None:
        path = self.run_dir / "checkpoint.json"
        if not path.exists():
            return None
        value = read_json(path)
        if value.get("run_id") != self.spec.run_id or value.get("protocol_digest") != self.spec.protocol_digest:
            raise ValueError("Checkpoint belongs to a different run or protocol.")
        if value.get("ledger_events", 0) > self.ledger.snapshot()["events"]:
            raise ValueError("Checkpoint is newer than its budget ledger.")
        return value["state"]

    def event(self, kind: str, payload: Mapping[str, Any] | None = None) -> None:
        event = public_json({"kind": kind, "timestamp": utc_now(), "payload": dict(payload or {})})
        with self._event_lock:
            with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(canonical_json(event) + "\n")
                handle.flush()
                os.fsync(handle.fileno())


@contextmanager
def _run_lock(run_dir: Path):
    try:
        import fcntl
    except ImportError as exc:
        raise RunBlocked("locking_unavailable", "This runner currently requires POSIX file locking.") from exc
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".run.lock").open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunBlocked("run_locked", "Another worker owns this run.") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(canonical_json({"pid": os.getpid(), "host": socket.gethostname(), "started_at": utc_now()}))
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_backend(name: str | Any = "peppilot.experiments.backend") -> Any:
    return importlib.import_module(name) if isinstance(name, str) else name


def _backend_preflight(backend: Any, spec: RunSpec) -> dict[str, Any]:
    if not hasattr(backend, "run") or not callable(backend.run):
        return {"ready": False, "code": "backend_contract", "reason": "Backend has no run(ctx) function."}
    if not hasattr(backend, "preflight"):
        return {"ready": False, "code": "backend_contract", "reason": "Backend has no preflight(spec, public_task) function."}
    try:
        output = backend.preflight(spec, copy.deepcopy(spec.public_task))
    except RunBlocked as exc:
        return {"ready": False, "code": exc.code, "reason": exc.reason}
    except Exception as exc:
        return {"ready": False, "code": "preflight_exception", "exception_type": type(exc).__name__}
    if not isinstance(output, dict):
        return {"ready": False, "code": "backend_contract", "reason": "Backend preflight must return a JSON object."}
    output = public_json(output)
    ready = output.get("ready", output.get("ok", output.get("status") in {"ready", "ok"}))
    return dict(output, ready=ready is True)


def _environment_preflight(manifest: Mapping[str, Any]) -> dict[str, Any]:
    blockers = []
    if sys.version_info < (3, 11):
        blockers.append("python_below_3_11")
    for module in manifest.get("required_modules", []):
        try:
            present = importlib.util.find_spec(module) is not None
        except (ValueError, ImportError, AttributeError):
            present = False
        if not present:
            blockers.append(f"missing_module:{module}")
    expected = manifest.get("source", {}).get("code_digest")
    actual = source_record()["code_digest"]
    if expected is not None and expected != actual:
        blockers.append("code_changed_since_manifest")
    return {"ready": not blockers, "blockers": blockers, "python": sys.version.split()[0]}


def preflight_manifest(
    manifest_path: str | Path, *, backend: str | Any = "peppilot.experiments.backend"
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    environment = _environment_preflight(manifest)
    if not environment["ready"]:
        return {"ready": False, "environment": environment, "runs": []}
    try:
        backend = load_backend(backend)
    except ImportError as exc:
        return {"ready": False, "environment": environment, "code": "backend_unavailable", "exception_type": type(exc).__name__, "runs": []}
    results = []
    for value in manifest["runs"]:
        spec = RunSpec.from_dict(value)
        results.append({"run_id": spec.run_id, "method": spec.method, **_backend_preflight(backend, spec)})
    return {"ready": all(row["ready"] for row in results), "environment": environment, "runs": results}


def _result_base(spec: RunSpec) -> dict[str, Any]:
    return {
        "schema_version": 1, "run_id": spec.run_id,
        "experiment_id": spec.experiment_id, "protocol_digest": spec.protocol_digest,
        "task_id": spec.task_id, "family_id": spec.family_id, "split": spec.split,
        "method": spec.method, "repeat": spec.repeat, "seed": spec.seed,
        "model_profile": spec.model_profile, "mode": spec.mode,
        "verified_success": None,
    }


def run_one(
    spec: RunSpec, output_root: str | Path, *, backend: str | Any = "peppilot.experiments.backend",
    resume: bool = False,
) -> dict[str, Any]:
    run_dir = Path(output_root) / spec.run_id
    with _run_lock(run_dir):
        spec_path = run_dir / "run.json"
        if spec_path.exists() and read_json(spec_path) != spec.to_dict():
            raise ValueError("Run directory contains a different task, protocol, or method.")
        if not spec_path.exists():
            atomic_json(spec_path, spec.to_dict())
        result_path = run_dir / "result.json"
        previous = read_json(result_path) if result_path.exists() else None
        if previous and previous.get("status") == "completed":
            return dict(previous, skipped_existing=True)
        if previous and previous.get("attempted") and not resume:
            return dict(previous, skipped_existing=True, resume_required=True)
        if (run_dir / "budget.jsonl").exists() and not resume:
            recovered = BudgetLedger(spec.limits, path=run_dir / "budget.jsonl")
            if recovered.snapshot()["events"] > 1:
                return {**_result_base(spec), "status": "interrupted", "attempted": True, "resume_required": True}
        try:
            backend = load_backend(backend)
        except ImportError as exc:
            result = {**_result_base(spec), "status": "blocked", "attempted": False,
                      "code": "backend_unavailable", "exception_type": type(exc).__name__, "finished_at": utc_now()}
            atomic_json(result_path, result)
            return result
        checks = _backend_preflight(backend, spec)
        atomic_json(run_dir / "preflight.json", checks)
        if not checks["ready"]:
            result = {**_result_base(spec), "status": "blocked", "attempted": bool(previous and previous.get("attempted")),
                      "preflight": checks, "finished_at": utc_now()}
            if (run_dir / "budget.jsonl").exists():
                result["budget"] = BudgetLedger(spec.limits, path=run_dir / "budget.jsonl").snapshot()
            atomic_json(result_path, result)
            return result
        ledger = BudgetLedger(spec.limits, path=run_dir / "budget.jsonl")
        ctx = RunContext(spec, ledger, run_dir, copy.deepcopy(spec.public_task))
        if not ledger.snapshot()["accounting_complete"]:
            reconcile = getattr(backend, "reconcile", None)
            if callable(reconcile):
                reconcile(ctx)
            accounting = ledger.snapshot()
            if not accounting["accounting_complete"]:
                if accounting["pending"]:
                    code = "unresolved_operations"
                    reason = "Confirm outcomes of pending operations before resuming; reserved costs are retained."
                elif accounting["unknown_usage"]:
                    code = "unknown_usage_reconciliation_required"
                    reason = "Reconcile unknown billed usage before resuming; estimated costs are retained."
                else:
                    code = "budget_violation"
                    reason = "The recorded resource usage exceeds the frozen budget; this run cannot resume."
                result = {**_result_base(spec), "status": "blocked", "attempted": True,
                          "code": code, "budget": accounting, "reason": reason,
                          "elapsed_seconds": (previous or {}).get("elapsed_seconds"),
                          "elapsed_seconds_complete": (previous or {}).get("elapsed_seconds_complete"),
                          "finished_at": utc_now()}
                atomic_json(result_path, result)
                return result
        start = time.monotonic()
        previous_elapsed = float((previous or {}).get("elapsed_seconds") or 0.0)
        previous_timing_complete = (previous or {}).get("elapsed_seconds_complete", True)
        if previous and previous.get("status") == "running":
            previous_timing_complete = False
        result = {**_result_base(spec), "status": "running", "attempted": True, "started_at": utc_now(),
                  "elapsed_seconds": previous_elapsed, "elapsed_seconds_complete": previous_timing_complete}
        atomic_json(result_path, result)
        ctx.event("run_started", {"resume": resume})
        try:
            report = backend.run(ctx)
            if not isinstance(report, Mapping):
                raise TypeError("Backend run must return a JSON object.")
            report = public_json(report)
            result.update(status="completed", report=report)
            for key in ("execution_status", "executor_attempts", "executor_failures", "planner_error_count"):
                if key in report:
                    result[key] = report[key]
            result["report_status"] = report.get("status")
            if report.get("status") in {"planner_failed", "executor_failed"}:
                result.update(status="failed", code=report["status"])
            elif report.get("execution_status") == "failed":
                result.update(status="failed", code="executor_failed")
            if "submission" in report:
                atomic_json(run_dir / "submission.json", {
                    "run_id": spec.run_id, "protocol_digest": spec.protocol_digest,
                    "submitted_at": utc_now(), "submission": report["submission"],
                })
        except RunBlocked as exc:
            result.update(status="blocked", code=exc.code, reason=exc.reason)
        except BudgetExceeded as exc:
            result.update(status="budget_exhausted", code="budget_exhausted", budget_kind=exc.kind)
        except KeyboardInterrupt:
            result.update(status="interrupted", code="keyboard_interrupt")
        except Exception as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            result.update(status="failed", code="backend_exception", exception_type=type(exc).__name__,
                          traceback=[{"file": frame.filename, "line": frame.lineno, "function": frame.name} for frame in frames])
        segment_elapsed = time.monotonic() - start
        result.update(finished_at=utc_now(), attempt_elapsed_seconds=segment_elapsed,
                      elapsed_seconds=previous_elapsed + segment_elapsed, budget=ledger.snapshot())
        if result["status"] == "completed" and not result["budget"]["accounting_complete"]:
            accounting = result["budget"]
            if accounting["violations"]:
                result.update(status="budget_exhausted", code="budget_violation")
            else:
                result.update(status="blocked", code=(
                    "unresolved_operations" if accounting["pending"] else "unknown_usage_reconciliation_required"
                ))
        # Successful execution and development scores do not establish paper success.
        result["verified_success"] = None
        atomic_json(result_path, result)
        ctx.event("run_finished", {"status": result["status"], "verified_success": None})
        return result


def run_manifest(
    manifest_path: str | Path, output_root: str | Path, *,
    backend: str | Any = "peppilot.experiments.backend", resume: bool = False,
    methods: list[str] | None = None, task_ids: list[str] | None = None,
    run_ids: list[str] | None = None, max_runs: int | None = 1,
) -> list[dict[str, Any]]:
    manifest = load_manifest(manifest_path)
    checks = _environment_preflight(manifest)
    if not checks["ready"]:
        raise RunBlocked("environment_preflight", ", ".join(checks["blockers"]))
    if max_runs is not None and max_runs < 1:
        raise ValueError("max_runs must be positive or null for all selected runs.")
    results = []
    selected = 0
    for value in manifest["runs"]:
        spec = RunSpec.from_dict(value)
        if methods and spec.method not in methods:
            continue
        if task_ids and spec.task_id not in task_ids:
            continue
        if run_ids and spec.run_id not in run_ids:
            continue
        previous_path = Path(output_root) / spec.run_id / "result.json"
        if previous_path.exists() and read_json(previous_path).get("status") == "completed":
            continue
        if max_runs is not None and selected >= max_runs:
            break
        result = run_one(spec, output_root, backend=backend, resume=resume)
        results.append(result)
        selected += 1
        if result.get("status") == "interrupted":
            break
    return results
