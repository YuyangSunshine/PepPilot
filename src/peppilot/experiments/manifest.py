"""Expand actual task files into a fixed, portable experiment manifest."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from .budget import BudgetLedger
from .contracts import (
    DEFAULT_LIMITS, METHODS, SCHEMA_VERSION, RunSpec, atomic_json,
    digest, read_json, require_public_json, utc_now,
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def source_record(root: Path | None = None) -> dict[str, Any]:
    root = Path(root) if root is not None else project_root()
    hasher = hashlib.sha256()
    paths = sorted((root / "src" / "peppilot").rglob("*.py"))
    for relative in ("pyproject.toml", "AGENTS.md", "src/peppilot/assets/AGENTS.md"):
        if (root / relative).exists():
            paths.append(root / relative)
    for path in paths:
        hasher.update(str(path.relative_to(root)).encode("utf-8") + b"\0")
        hasher.update(path.read_bytes() + b"\0")
    commit = None
    dirty = None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=False, timeout=5,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, check=False, timeout=5,
        )
        if status.returncode == 0:
            dirty = bool(status.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"git_commit": commit, "tracked_files_dirty": dirty, "code_digest": hasher.hexdigest()}


def _task_entry(entry: str | Mapping[str, Any], base: Path, mode: str) -> dict[str, Any]:
    entry = {"path": entry} if isinstance(entry, str) else dict(entry)
    source = None
    if "path" in entry:
        path = Path(entry["path"])
        path = path if path.is_absolute() else base / path
        source = str(path.resolve())
        task = read_json(path)
    else:
        task = entry.get("task")
    if not isinstance(task, dict):
        raise ValueError("Each task needs a JSON-object task file or an inline task object.")
    require_public_json(task)
    task_id = str(entry.get("task_id") or task.get("task_id") or task.get("id") or "")
    if not task_id:
        raise ValueError("Every task must have a real task_id.")
    family_id = entry.get("family_id") or task.get("family_id")
    if not family_id and mode == "test":
        raise ValueError(f"Test task {task_id} has no audited family_id.")
    split = str(entry.get("split") or task.get("split") or mode)
    if mode == "test" and split != "test":
        raise ValueError("A test manifest may contain only test-split tasks.")
    return {
        "task_id": task_id,
        "family_id": str(family_id or f"development:{task_id}"),
        "split": split, "public_task": task, "task_source": source,
    }


def make_manifest(
    config: Mapping[str, Any], *, base_dir: Path | None = None,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = require_public_json(dict(config))
    base = Path(base_dir or ".").resolve()
    experiment_id = str(config.get("experiment_id") or "")
    if not experiment_id:
        raise ValueError("experiment_id is required.")
    mode = str(config.get("mode", "development"))
    if mode not in {"development", "test", "fixture"}:
        raise ValueError("mode must be development, test, or fixture.")
    protocol = dict(config.get("protocol") or {})
    if not protocol.get("id"):
        raise ValueError("protocol.id is required.")
    settings = dict(config.get("settings") or {})
    if mode == "test":
        if protocol.get("frozen") is not True:
            raise ValueError("Test runs require a frozen protocol.")
        if protocol.get("scoring_profile_status") != "paper_frozen" or not protocol.get("calibration_id"):
            raise ValueError("Test runs require a calibrated paper_frozen scoring profile.")
        if not settings.get("scoring_profile") or "development" in str(settings["scoring_profile"]).lower():
            raise ValueError("A development scoring profile cannot produce test results.")
    methods = list(config.get("methods", METHODS))
    if not methods or len(methods) != len(set(methods)) or set(methods) - set(METHODS):
        raise ValueError("methods must contain distinct, supported method identifiers.")
    repeats = list(config.get("repeats", [0, 1, 2]))
    repeat_records: list[tuple[int, int | None]] = []
    for repeat in repeats:
        number = repeat.get("repeat") if isinstance(repeat, dict) else repeat
        seed = repeat.get("seed", number) if isinstance(repeat, dict) else number
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise ValueError("Repeat numbers must be nonnegative integers.")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("A seed must be an integer or null.")
        repeat_records.append((number, seed))
    if not repeat_records or len({row[0] for row in repeat_records}) != len(repeat_records):
        raise ValueError("Repeat identifiers must be distinct and nonempty.")
    model_profiles = list(config.get("model_profiles", [None]))
    if not model_profiles or any(value is not None and not isinstance(value, str) for value in model_profiles):
        raise ValueError("model_profiles must contain names or null, never credential objects.")
    if len(set(model_profiles)) != len(model_profiles):
        raise ValueError("model_profiles must be distinct.")
    limits = dict(DEFAULT_LIMITS, **dict(config.get("limits") or {}))
    BudgetLedger(limits)  # validate without writing a file
    entries = config.get("tasks") or []
    if not entries:
        raise ValueError("No audited tasks were supplied; an empty template is not an experiment.")
    tasks = [_task_entry(entry, base, mode) for entry in entries]
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate task_id in the experiment.")
    source = source if source is not None else source_record()
    frozen = {
        "experiment_id": experiment_id, "mode": mode, "protocol": protocol,
        "settings": settings, "limits": limits, "methods": methods,
        "repeats": repeat_records, "model_profiles": model_profiles,
        "tasks": tasks, "source": source,
        "required_modules": list(config.get("required_modules", [])),
    }
    configuration_digest = digest(frozen)
    runs = []
    for task in tasks:
        for model_profile in model_profiles:
            for method in methods:
                for repeat, seed in repeat_records:
                    run_identity = [configuration_digest, task["task_id"], model_profile, method, repeat, seed]
                    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", task["task_id"])[:40]
                    run_id = f"{prefix}__{method}__r{repeat}__{digest(run_identity)[:12]}"
                    runs.append(RunSpec(
                        run_id=run_id, experiment_id=experiment_id, method=method,
                        repeat=repeat, seed=seed, model_profile=model_profile,
                        protocol_id=str(protocol["id"]), protocol_digest=configuration_digest,
                        limits=dict(limits), settings=dict(settings), mode=mode,
                        source=dict(source), **task,
                    ).to_dict())
    manifest = {
        "schema_version": SCHEMA_VERSION, "created_at": utc_now(),
        "experiment_id": experiment_id, "mode": mode, "protocol": protocol,
        "source": source, "required_modules": frozen["required_modules"],
        "configuration_digest": configuration_digest,
        "expected_runs": len(runs), "runs": runs,
    }
    manifest["manifest_digest"] = digest(manifest)
    return manifest


def write_manifest(config_path: str | Path, output: str | Path) -> dict[str, Any]:
    config_path, output = Path(config_path), Path(output)
    manifest = make_manifest(read_json(config_path), base_dir=config_path.resolve().parent)
    if output.exists():
        previous = load_manifest(output)
        if previous["configuration_digest"] != manifest["configuration_digest"]:
            raise ValueError("This manifest is already frozen to different inputs or code; use a new output path.")
        return previous
    atomic_json(output, manifest)
    return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = read_json(path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema.")
    payload = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    if manifest.get("manifest_digest") != digest(payload):
        raise ValueError("Manifest content changed after it was written.")
    for value in manifest.get("runs", []):
        RunSpec.from_dict(value)
    if manifest.get("expected_runs") != len(manifest.get("runs", [])):
        raise ValueError("Manifest run count is inconsistent.")
    return manifest
