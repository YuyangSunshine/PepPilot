"""Small JSON contracts shared by experiment runners and real backends."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

SCHEMA_VERSION = 1
METHODS = ("best_of_n", "fixed_strategy", "react", "mcts", "peppilot")
BUDGET_KINDS = (
    "candidate_evaluations", "validation_calls", "proposal_attempts", "llm_tokens"
)
DEFAULT_LIMITS = {
    "candidate_evaluations": 32,
    "validation_calls": 4,
    "proposal_attempts": 64,
    "llm_tokens": 80000,
}
_PRIVATE_KEYS = {
    "api_key", "apikey", "authorization", "password", "access_token",
    "refresh_token", "client_secret", "credentials", "secret",
    "reasoning_content", "chain_of_thought", "raw_response",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def public_json(value: Any) -> Any:
    """Keep JSON data; omit credential and private model-reasoning fields."""
    if isinstance(value, Mapping):
        return {
            str(key): public_json(item)
            for key, item in value.items()
            if str(key).lower() not in _PRIVATE_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [public_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError("Experiment records must contain finite JSON values.")


def require_public_json(value: Any) -> Any:
    clean = public_json(value)
    if clean != value:
        raise ValueError("Experiment configuration contains a private or non-JSON field.")
    return clean


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(public_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class RunBlocked(RuntimeError):
    """A real backend cannot run with the available data or configuration."""

    def __init__(self, code: str, reason: str):
        self.code = str(code)
        self.reason = str(reason)
        super().__init__(self.reason)


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    experiment_id: str
    task_id: str
    family_id: str
    split: str
    method: str
    repeat: int
    seed: int | None
    model_profile: str | None
    protocol_id: str
    protocol_digest: str
    limits: dict[str, int | float | None]
    settings: dict[str, Any]
    public_task: dict[str, Any]
    mode: str = "development"
    task_source: str | None = None
    source: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return public_json(asdict(self))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RunSpec":
        result = cls(**dict(value))
        if result.method not in METHODS:
            raise ValueError(f"Unknown method: {result.method}")
        if not result.run_id or Path(result.run_id).name != result.run_id:
            raise ValueError("run_id must be a single directory name.")
        return result
