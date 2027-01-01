"""Task-local state for feedback-driven peptide design.

The state stores observations and executable decisions, not private model reasoning.
Internal checks describe eligibility for submission; independent experimental or
held-out success is deliberately left unset.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(_plain(value), ensure_ascii=False, allow_nan=False))


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_status(value: Any) -> str:
    if value is True or value in ("passed", "pass", "ok"):
        return "passed"
    if value is False or value in ("failed", "fail"):
        return "failed"
    if value in (None, "not_run", "pending", "unknown"):
        return "not_run"
    if value in ("insufficient", "insufficient_evidence", "inconclusive"):
        return "insufficient_evidence"
    raise ValueError(f"Unknown check status: {value!r}")


@dataclass(frozen=True)
class DesignTask:
    task_id: str
    parent_notation: str
    receptor_path: str | None = None
    objectives: tuple[Mapping[str, Any], ...] = ()
    fixed_positions: tuple[int, ...] = ()
    allowed_edit_types: tuple[str, ...] = ("canonical", "d_inversion", "n_methyl", "nnaa")
    max_edit_depth: int = 3
    require_noncanonical_edit: bool = True
    required_checks: tuple[str, ...] = ("chemical_identity", "task_constraints")
    batch_size: int = 8
    max_search_batches: int = 4
    max_steps: int = 12
    top_k: int = 3
    context: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id is required")
        if not isinstance(self.parent_notation, str) or not self.parent_notation.strip():
            raise ValueError("parent_notation is required")
        for name in ("max_edit_depth", "batch_size", "max_search_batches", "max_steps", "top_k"):
            _positive_int(getattr(self, name), name)
        positions = tuple(sorted(set(self.fixed_positions)))
        for position in positions:
            _positive_int(position, "fixed_positions")
        object.__setattr__(self, "fixed_positions", positions)
        edits = tuple(dict.fromkeys(self.allowed_edit_types))
        if not edits or not set(edits) <= {"canonical", "d_inversion", "n_methyl", "nnaa"}:
            raise ValueError("allowed_edit_types contains an unsupported edit")
        object.__setattr__(self, "allowed_edit_types", edits)
        checks = tuple(dict.fromkeys(self.required_checks))
        if not checks or any(not isinstance(x, str) or not x for x in checks):
            raise ValueError("required_checks must name at least one explicit check")
        object.__setattr__(self, "required_checks", checks)
        normalized = []
        for item in self.objectives:
            obj = _copy(item)
            metric = obj.get("metric") or obj.get("name")
            if not isinstance(metric, str) or not metric:
                raise ValueError("Each objective requires metric or name")
            obj["metric"] = metric
            obj.setdefault("direction", "maximize")
            if obj["direction"] not in {"maximize", "minimize"}:
                raise ValueError("Objective direction must be maximize or minimize")
            normalized.append(_freeze(obj))
        if len({x["metric"] for x in normalized}) != len(normalized):
            raise ValueError("Duplicate objective metrics")
        object.__setattr__(self, "objectives", tuple(normalized))
        object.__setattr__(self, "context", _freeze(_copy(self.context)))
        object.__setattr__(self, "metadata", _freeze(_copy(self.metadata)))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DesignTask":
        data = _copy(raw)
        known = {f.name for f in fields(cls)}
        metadata = dict(data.get("metadata") or {})
        # Manifest bookkeeping is retained but never silently shown to a planner.
        metadata.update({k: v for k, v in data.items() if k not in known})
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs["metadata"] = metadata
        return cls(**kwargs)

    def to_dict(self, *, public: bool = False) -> dict[str, Any]:
        return {f.name: _copy(getattr(self, f.name)) for f in fields(self)
                if not (public and f.name == "metadata")}


@dataclass(frozen=True)
class DesignAction:
    kind: str
    parent_id: str | None = None
    candidate_ids: tuple[str, ...] = ()
    strategy: str = "mcts"
    batch_size: int = 8
    parameters: Mapping[str, Any] = field(default_factory=dict)
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in {"search", "validate", "repair", "finish"}:
            raise ValueError(f"Unknown design action: {self.kind}")
        _positive_int(self.batch_size, "batch_size")
        object.__setattr__(self, "candidate_ids", tuple(self.candidate_ids))
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))
        if any(not isinstance(x, str) or not x for x in (*self.candidate_ids, *self.evidence_ids)):
            raise ValueError("Candidate and evidence IDs must be non-empty strings")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("Duplicate candidate IDs in action")
        object.__setattr__(self, "parameters", _freeze(_copy(self.parameters)))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DesignAction":
        data = _copy(raw)
        extra = set(data) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"Unsupported action fields: {sorted(extra)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _copy(getattr(self, f.name)) for f in fields(self)}


@dataclass
class CandidateRecord:
    candidate_id: str
    notation: str
    parent_id: str | None = None
    edits: list[Any] = field(default_factory=list)
    objectives: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, str] = field(default_factory=dict)
    artifacts: list[Any] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CandidateRecord":
        data = _copy(raw)
        cid = data.get("candidate_id") or data.get("chemical_hash")
        notation = data.get("notation") or data.get("canonical_biln")
        if not isinstance(cid, str) or not cid or not isinstance(notation, str) or not notation:
            raise ValueError("Candidate requires candidate_id and notation")
        known = {f.name for f in fields(cls)}
        metadata = dict(data.get("metadata") or {})
        metadata.update({k: v for k, v in data.items() if k not in known})
        return cls(
            candidate_id=cid, notation=notation, parent_id=data.get("parent_id"),
            edits=list(data.get("edits") or []), objectives=dict(data.get("objectives") or {}),
            checks={k: _check_status(v) for k, v in (data.get("checks") or {}).items()},
            artifacts=list(data.get("artifacts") or []),
            observations=list(data.get("observations") or []), metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _copy(getattr(self, f.name)) for f in fields(self)}

    def eligible(self, task: DesignTask) -> bool:
        if self.metadata.get("is_parent") or self.notation == task.parent_notation:
            return False
        if any(v == "failed" for v in self.checks.values()):
            return False
        return all(self.checks.get(k) == "passed" for k in task.required_checks)


@dataclass(frozen=True)
class ScientificFeedback:
    category: str
    code: str
    candidate_id: str | None = None
    detail: str = ""
    observations: tuple[Mapping[str, Any], ...] = ()
    checks: Mapping[str, Any] = field(default_factory=dict)
    evidence_id: str | None = None

    def __post_init__(self) -> None:
        if self.category not in {"observation", "constraint_failure", "insufficient_evidence", "tool_failure"}:
            raise ValueError(f"Unknown feedback category: {self.category}")
        if not self.code:
            raise ValueError("Feedback requires a code")
        object.__setattr__(self, "observations", _freeze(_copy(self.observations)))
        object.__setattr__(self, "checks", _freeze({k: _check_status(v) for k, v in self.checks.items()}))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ScientificFeedback":
        known = {f.name for f in fields(cls)}
        return cls(**{k: _copy(v) for k, v in raw.items() if k in known})

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _copy(getattr(self, f.name)) for f in fields(self)}


@dataclass
class DesignState:
    task: DesignTask
    candidates: dict[str, CandidateRecord] = field(default_factory=dict)
    feedback: list[ScientificFeedback] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    usage: list[dict[str, Any]] = field(default_factory=list)
    budget: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    search_batches: int = 0
    status: str = "running"
    stop_reason: str | None = None
    submitted_ids: list[str] = field(default_factory=list)

    @classmethod
    def initialize(cls, task: DesignTask) -> "DesignState":
        return cls(task=task, candidates={"lead": CandidateRecord(
            "lead", task.parent_notation, metadata={"is_parent": True},
        )})

    def add_candidates(self, rows: list[Mapping[str, Any]]) -> None:
        for row in rows:
            incoming = CandidateRecord.from_dict(row)
            previous = self.candidates.get(incoming.candidate_id)
            if previous is None:
                self.candidates[incoming.candidate_id] = incoming
                continue
            if previous.notation != incoming.notation:
                raise ValueError(f"Candidate identity changed: {incoming.candidate_id}")
            previous.objectives.update(incoming.objectives)
            previous.checks.update(incoming.checks)
            previous.metadata.update(incoming.metadata)
            if incoming.parent_id is not None:
                previous.parent_id = incoming.parent_id
            if incoming.edits:
                previous.edits = incoming.edits
            for artifact in incoming.artifacts:
                if artifact not in previous.artifacts:
                    previous.artifacts.append(artifact)
            for observation in incoming.observations:
                if observation not in previous.observations:
                    previous.observations.append(observation)

    def add_feedback(self, rows: list[Mapping[str, Any]]) -> None:
        for row in rows:
            feedback = ScientificFeedback.from_dict(row)
            if feedback.evidence_id and any(x.evidence_id == feedback.evidence_id for x in self.feedback):
                continue
            self.feedback.append(feedback)
            candidate = self.candidates.get(feedback.candidate_id or "")
            if candidate is not None:
                # A crashed tool is not evidence that the molecule violates a constraint.
                if feedback.category != "tool_failure":
                    candidate.checks.update(_plain(feedback.checks))
                    if feedback.category == "constraint_failure" and not feedback.checks:
                        candidate.checks[feedback.code] = "failed"
                    for observation in _copy(feedback.observations):
                        if observation not in candidate.observations:
                            candidate.observations.append(observation)

    def ranked_candidates(self, *, eligible_only: bool = False) -> list[CandidateRecord]:
        """Deterministic fallback ranking using the task's declared objective order.

        A planner may explicitly submit its own shortlist. This fallback invents
        neither missing measurements nor an undeclared weighted objective.
        """
        candidates = [x for x in self.candidates.values() if not eligible_only or x.eligible(self.task)]

        def key(candidate: CandidateRecord) -> tuple[Any, ...]:
            values = []
            for objective in self.task.objectives:
                raw = candidate.objectives.get(objective["metric"])
                if isinstance(raw, Mapping):
                    raw = raw.get("value")
                if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                    values.append(float("inf"))
                else:
                    values.append(-float(raw) if objective["direction"] == "maximize" else float(raw))
            return (any(v == "failed" for v in candidate.checks.values()), *values, candidate.candidate_id)

        return sorted(candidates, key=key)

    def planner_view(self) -> dict[str, Any]:
        budget = {k: _copy(v) for k, v in self.budget.items() if k not in {"events", "pending"}}
        return {
            "task": self.task.to_dict(public=True), "step": self.step,
            "search_batches": self.search_batches, "budget": budget,
            "candidate_records": [x.to_dict() for x in self.candidates.values()],
            "feedback": [x.to_dict() for x in self.feedback],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "peppilot-design-state/1.0", "task": self.task.to_dict(),
            "candidate_records": [x.to_dict() for x in self.candidates.values()],
            "feedback": [x.to_dict() for x in self.feedback], "events": _copy(self.events),
            "usage": _copy(self.usage), "budget": _copy(self.budget),
            "step": self.step, "search_batches": self.search_batches, "status": self.status,
            "stop_reason": self.stop_reason, "submitted_ids": list(self.submitted_ids),
            "verified_success": None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DesignState":
        if data.get("schema_version") != "peppilot-design-state/1.0":
            raise ValueError("Unsupported design state schema")
        state = cls(task=DesignTask.from_dict(data["task"]))
        state.add_candidates(list(data.get("candidate_records") or []))
        # Checks/observations are already serialized; do not apply feedback twice.
        state.feedback = [ScientificFeedback.from_dict(x) for x in data.get("feedback", [])]
        for name in ("events", "usage", "budget", "step", "search_batches", "status", "stop_reason", "submitted_ids"):
            if name in data:
                setattr(state, name, _copy(data[name]))
        return state

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "DesignState":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
