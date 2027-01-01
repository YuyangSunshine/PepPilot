"""A bounded design loop around existing peptide search and scientific tools.

Executors own scientific computation and shared budget accounting. Planners see
public observations only. The controller never changes task objectives or treats
successful process execution as independently verified scientific success.
"""
from __future__ import annotations

import json
from pathlib import Path
import traceback
from typing import Any, Callable, Mapping, Protocol

from .design_state import DesignAction, DesignState, DesignTask, _copy


class DesignPlanner(Protocol):
    def next_action(self, state: DesignState, allowed_actions: list[str]) -> DesignAction: ...


class DesignExecutor(Protocol):
    def execute(self, action: DesignAction, state: DesignState) -> dict[str, Any]: ...


class ReadableBudget(Protocol):
    def snapshot(self) -> dict[str, Any]: ...
    def remaining(self, kind: str) -> float | None: ...


class InvalidDesignAction(ValueError):
    pass


class InvalidPlannerResponse(ValueError):
    pass


_ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "design_action",
        "description": (
            "Choose one executable design action. All strategies use the same frozen task, "
            "toolbox and resource ledger. Search creates/evaluates candidates; validate uses "
            "the fixed in-loop verification quota; repair addresses a recorded failure; "
            "finish submits an ordered shortlist of known eligible candidate IDs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["search", "validate", "repair", "finish"]},
                "parent_id": {"type": ["string", "null"]},
                "candidate_ids": {"type": "array", "items": {"type": "string"}},
                "strategy": {"type": "string", "enum": ["mcts", "direct"]},
                "batch_size": {"type": "integer", "minimum": 1},
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mutable_positions": {"type": "array", "items": {"type": "integer", "minimum": 1}},
                        "edit_types": {"type": "array", "items": {"type": "string"}},
                        "max_depth": {"type": "integer", "minimum": 1},
                        "notations": {"type": "array", "items": {"type": "string"}},
                    },
                    "additionalProperties": False,
                },
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["kind"],
            "additionalProperties": False,
        },
    },
}

_COMMON_PROMPT = """You operate a peptide design task with a fixed target and fixed scientific goals.
Choose exactly one design_action from the currently allowed actions. Use only the
supplied observations and documented tools. Never change task constraints, target,
objective definitions, thresholds, compute settings or random seed. A search's
batch_size is a cap on real candidate evaluations, including internal search calls.
Use BILN or HELM for any directly proposed peptide, never invented raw SMILES.
Scientific feedback can justify changing parents, editable positions, editing
strategies or validation candidates. A failed tool is not a negative assay result.
The current repair action retries a failed computation; it does not alter a
molecule or repair a pose. Use search to address chemical or structural failures.
Missing measurements are unknown. Calculated proxies are not experimental affinity
or permeability. Internal checks only qualify a candidate for submission; an
independent final evaluator determines scientific success after the run.
The same action toolbox, scientific instructions and observations are available
to both structured-state and history-based planners. Do not output private reasoning.
Return executable parameters and, optionally, IDs of observations used in the decision.
"""


def _default_domain_instructions() -> str:
    for path in (
        Path(__file__).resolve().parents[3] / "AGENTS.md",
        Path(__file__).resolve().parents[1] / "assets" / "AGENTS.md",
    ):
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return ""


class LLMDesignPlanner:
    """Use an explicitly supplied (optionally metered) LLM client.

    This class does not create clients, choose providers, or substitute a heuristic
    for an unavailable model. ``react`` presents the same facts as a chronological
    tool history; ``peppilot`` additionally organizes them as current design state.
    ``best_of`` generates independent batches without design feedback and delegates
    final fixed-quota validation/ranking to the common deterministic policy.
    """

    def __init__(self, llm_client: Any, *, mode: str = "peppilot", domain_instructions: str = "") -> None:
        if llm_client is None or not callable(getattr(llm_client, "complete", None)):
            raise ValueError("An explicitly configured LLM client is required")
        if mode not in {"peppilot", "react", "best_of"}:
            raise ValueError(f"Unsupported planner mode: {mode}")
        self.llm_client = llm_client
        self.mode = mode
        self.domain_instructions = domain_instructions or _default_domain_instructions()
        self.last_metadata: dict[str, Any] = {}
        self._fixed_completion = FixedPlanner()

    def _messages(self, state: DesignState, allowed: list[str]) -> list[dict[str, Any]]:
        messages = [{"role": "system", "content": _COMMON_PROMPT + "\n" + self.domain_instructions}]
        view = state.planner_view()
        if self.mode == "best_of":
            messages.append({"role": "user", "content": json.dumps({
                "task": view["task"], "budget": view["budget"],
                "batch_index": state.search_batches,
                "instruction": (
                    "Independently propose one batch of peptide modifications from the original "
                    "lead. Use kind=search, strategy=direct, parent_id=lead and "
                    "parameters.notations. No previous design scores or diagnoses are supplied."
                ),
                "allowed_actions": ["search"],
            }, ensure_ascii=False)})
        elif self.mode == "react":
            messages.append({"role": "user", "content": json.dumps({
                "task": view["task"],
                "initial_candidate": {"candidate_id": "lead", "notation": state.task.parent_notation},
            }, ensure_ascii=False)})
            for event in state.events:
                # Executed actions and observations only, no hidden evaluator data.
                messages.append({"role": "user", "content": "Observed step:\n" + json.dumps(event, ensure_ascii=False)})
            messages.append({"role": "user", "content": json.dumps({
                "step": state.step, "search_batches": state.search_batches,
                "budget": view["budget"], "allowed_actions": allowed,
                "instruction": "Choose the next action using the observed history.",
            }, ensure_ascii=False)})
        else:
            messages.append({"role": "user", "content": json.dumps({
                "design_state": view, "allowed_actions": allowed,
            }, ensure_ascii=False)})
        return messages

    def next_action(self, state: DesignState, allowed_actions: list[str]) -> DesignAction:
        self.last_metadata = {}
        if self.mode == "best_of" and "search" not in allowed_actions:
            self.last_metadata = {"mode": "best_of", "stage": "fixed_validation_and_submission"}
            return self._fixed_completion.next_action(state, allowed_actions)
        response = self.llm_client.complete(
            self._messages(state, allowed_actions), tools=[_copy(_ACTION_TOOL)],
            tool_choice={"type": "function", "function": {"name": "design_action"}},
        )
        self.last_metadata = {
            "mode": self.mode, "provider": response.get("provider"), "model": response.get("model"),
            "usage": _copy(response.get("usage") or {}), "usage_reported": bool(response.get("usage")),
        }
        calls = list(response.get("tool_calls") or [])
        if calls:
            if len(calls) != 1 or calls[0].get("name") != "design_action":
                raise InvalidPlannerResponse("Expected exactly one design_action call")
            args = calls[0].get("arguments")
            if args is None:
                args = calls[0].get("arguments_raw", "")
        else:
            # Some compatible endpoints return the required JSON directly.
            args = response.get("content", "")
        try:
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, Mapping):
                raise ValueError("Action arguments must be an object")
            action = DesignAction.from_dict(args)
        except (TypeError, ValueError, KeyError) as exc:
            raise InvalidPlannerResponse("Model returned an invalid design action") from exc
        if self.mode == "best_of" and (
            action.kind != "search" or action.strategy != "direct" or action.parent_id not in (None, "lead")
        ):
            raise InvalidPlannerResponse("Independent generation must use direct edits of the original lead")
        return action


class FixedPlanner:
    """A common, fixed batch schedule with score-based parent/validation selection."""

    def __init__(self, *, strategy: str = "mcts", validate_per_batch: int = 1) -> None:
        self.strategy = strategy
        if isinstance(validate_per_batch, bool) or not isinstance(validate_per_batch, int) or validate_per_batch < 0:
            raise ValueError("validate_per_batch must be a nonnegative integer")
        self.validate_per_batch = validate_per_batch

    def next_action(self, state: DesignState, allowed_actions: list[str]) -> DesignAction:
        validated = {
            cid for event in state.events if event.get("action", {}).get("kind") == "validate"
            for cid in event["action"].get("candidate_ids", [])
        }
        candidates = [c for c in state.ranked_candidates()
                      if not c.metadata.get("is_parent") and c.notation != state.task.parent_notation
                      and not any(v == "failed" for v in c.checks.values())]
        available = [c for c in candidates if c.candidate_id not in validated]
        validate_now = "search" not in allowed_actions or len(validated) < state.search_batches * self.validate_per_batch
        if "validate" in allowed_actions and available and validate_now:
            return DesignAction("validate", candidate_ids=(available[0].candidate_id,))
        if "search" in allowed_actions:
            parent = candidates[0].candidate_id if candidates else "lead"
            remaining = state.budget.get("remaining", {}).get("candidate_evaluations")
            size = state.task.batch_size if remaining is None else min(state.task.batch_size, int(remaining))
            return DesignAction("search", parent_id=parent, strategy=self.strategy, batch_size=max(1, size))
        return DesignAction("finish", candidate_ids=tuple(
            c.candidate_id for c in state.ranked_candidates(eligible_only=True)[:state.task.top_k]
        ))


def build_design_report(state: DesignState) -> dict[str, Any]:
    attempts = [event for event in state.events
                if event.get("action", {}).get("kind") in {"search", "validate", "repair"}]
    failures = 0
    successes = 0
    for event in attempts:
        result = event.get("result") or {}
        status = result.get("execution_status", result.get("status", ""))
        failed = (event.get("event") == "executor_error"
                  or str(status).startswith("failed")
                  or any(f.get("category") == "tool_failure" for f in result.get("feedback", [])))
        failures += int(failed)
        successes += int(not failed or bool(result.get("candidate_records")))
    execution_status = (
        "not_run" if not attempts else
        "failed" if failures and not successes else
        "partial_success" if failures else "completed"
    )
    return {
        "task_id": state.task.task_id, "status": state.status,
        "delivery_status": "submitted" if state.submitted_ids else "insufficient_evidence",
        "stop_reason": state.stop_reason,
        "submitted_candidates": [state.candidates[cid].to_dict() for cid in state.submitted_ids],
        "submission_scope": "passed_configured_in_loop_checks_only",
        "verified_success": None,
        "execution_status": execution_status,
        "executor_attempts": len(attempts), "executor_failures": failures,
        "planner_error_count": sum(event.get("event") == "planner_error" for event in state.events),
        "steps": state.step, "search_batches": state.search_batches,
        "budget": _copy(state.budget), "usage": _copy(state.usage), "state": state.to_dict(),
    }


class DesignController:
    def __init__(
        self, planner: DesignPlanner, executor: DesignExecutor, ledger: ReadableBudget, *,
        state_path: str | Path | None = None,
        checkpoint: Callable[[DesignState], None] | None = None,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.ledger = ledger
        self.state_path = Path(state_path) if state_path is not None else None
        self.checkpoint = checkpoint
        self.state: DesignState | None = None

    def _has_budget(self, kind: str) -> bool:
        remaining = self.ledger.remaining(kind)
        return remaining is None or remaining >= 1

    def allowed_actions(self, state: DesignState) -> list[str]:
        actions = []
        if (state.search_batches < state.task.max_search_batches
                and self._has_budget("candidate_evaluations") and self._has_budget("proposal_attempts")):
            actions.append("search")
        has_candidates = any(not c.metadata.get("is_parent") for c in state.candidates.values())
        if has_candidates and self._has_budget("validation_calls"):
            actions.append("validate")
        needs_repair = any(f.category in {"constraint_failure", "insufficient_evidence", "tool_failure"}
                           and f.candidate_id in state.candidates for f in state.feedback)
        if needs_repair and (self._has_budget("candidate_evaluations") or self._has_budget("validation_calls")):
            actions.append("repair")
        return [*actions, "finish"]

    def validate_action(self, action: DesignAction, state: DesignState, allowed: list[str]) -> None:
        if action.kind not in allowed:
            raise InvalidDesignAction(f"Action {action.kind} is unavailable under the current limits")
        if action.parent_id is not None and action.parent_id not in state.candidates:
            raise InvalidDesignAction("Unknown parent candidate")
        if any(cid not in state.candidates for cid in action.candidate_ids):
            raise InvalidDesignAction("Unknown candidate in action")
        if action.kind in {"validate", "repair"} and not action.candidate_ids:
            raise InvalidDesignAction("Validation and repair require candidate IDs")
        if action.kind == "search":
            if action.batch_size > state.task.batch_size:
                raise InvalidDesignAction("Search batch exceeds the frozen per-batch limit")
            if action.strategy not in {"mcts", "direct"}:
                raise InvalidDesignAction("Unsupported search strategy")
        allowed_parameters = set(_ACTION_TOOL["function"]["parameters"]["properties"]["parameters"]["properties"])
        if set(action.parameters) - allowed_parameters:
            raise InvalidDesignAction("An action cannot override task, objective, evaluator or budget settings")
        if "mutable_positions" in action.parameters:
            positions = action.parameters["mutable_positions"]
            if not isinstance(positions, (list, tuple)) or not positions or any(
                isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in positions
            ) or set(state.task.fixed_positions) & set(positions):
                raise InvalidDesignAction("Task-locked positions cannot be requested as mutable")
        if "edit_types" in action.parameters:
            edits = action.parameters["edit_types"]
            if not isinstance(edits, (list, tuple)) or not edits or not set(edits) <= set(state.task.allowed_edit_types):
                raise InvalidDesignAction("Requested edit types are outside the task")
        depth = action.parameters.get("max_depth", state.task.max_edit_depth)
        if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= state.task.max_edit_depth:
            raise InvalidDesignAction("Requested edit depth exceeds the task")
        if "notations" in action.parameters:
            notations = action.parameters["notations"]
            if (action.kind != "search" or action.strategy != "direct" or not isinstance(notations, (list, tuple))
                    or not notations or len(notations) > action.batch_size
                    or any(not isinstance(x, str) or not x.strip() for x in notations)):
                raise InvalidDesignAction("Direct proposals require a bounded nonempty notation list")
        elif action.kind == "search" and action.strategy == "direct":
            raise InvalidDesignAction("Direct generation requires notations")
        if action.kind == "finish":
            if len(action.candidate_ids) > state.task.top_k:
                raise InvalidDesignAction("Submission exceeds top_k")
            if any(not state.candidates[cid].eligible(state.task) for cid in action.candidate_ids):
                raise InvalidDesignAction("Cannot submit a candidate without the required in-loop checks")

    def _checkpoint(self, state: DesignState) -> None:
        state.budget = _copy(self.ledger.snapshot())
        self.state = state
        if self.state_path is not None:
            state.save(self.state_path)
        if self.checkpoint is not None:
            self.checkpoint(state)

    def _finish(self, state: DesignState, reason: str, ids: tuple[str, ...] | None = None) -> dict[str, Any]:
        state.submitted_ids = list(ids) if ids is not None else [
            c.candidate_id for c in state.ranked_candidates(eligible_only=True)[:state.task.top_k]
        ]
        state.status = "completed" if reason == "planner_finished" else reason
        state.stop_reason = reason
        self._checkpoint(state)
        return build_design_report(state)

    def run(self, task: DesignTask | Mapping[str, Any], *, state: DesignState | None = None) -> dict[str, Any]:
        if not isinstance(task, DesignTask):
            task = DesignTask.from_dict(task)
        if state is not None and state.task.to_dict() != task.to_dict():
            raise ValueError("A checkpoint cannot be resumed under a different task")
        state = state or DesignState.initialize(task)
        if state.status != "running":
            self.state = state
            return build_design_report(state)
        self._checkpoint(state)
        consecutive_planner_errors = 0
        while state.step < task.max_steps:
            state.budget = _copy(self.ledger.snapshot())
            allowed = self.allowed_actions(state)
            if allowed == ["finish"]:
                return self._finish(state, "resources_exhausted")
            if isinstance(self.planner, LLMDesignPlanner) and not self._has_budget("llm_tokens"):
                return self._finish(state, "llm_budget_exhausted")
            state.step += 1
            try:
                action = self.planner.next_action(state, allowed)
                if not isinstance(action, DesignAction):
                    action = DesignAction.from_dict(action)
                self.validate_action(action, state, allowed)
            except Exception as exc:
                consecutive_planner_errors += 1
                # Unexpected provider errors can contain request details: retain their type only.
                detail = str(exc) if isinstance(exc, (InvalidDesignAction, InvalidPlannerResponse)) else type(exc).__name__
                state.events.append({"step": state.step, "event": "planner_error", "detail": detail})
                state.add_feedback([{"category": "tool_failure", "code": "planner_action_failed", "detail": detail}])
                metadata = _copy(getattr(self.planner, "last_metadata", {}) or {})
                if metadata:
                    state.usage.append({"stage": "planner", "step": state.step, **metadata})
                self._checkpoint(state)
                # A missing configuration, exhausted reservation, or unknown bill
                # must not trigger another paid request or a heuristic fallback.
                if (type(exc).__name__ in {"RunBlocked", "BudgetExceeded"}
                        or state.budget.get("accounting_complete") is False):
                    raise
                if consecutive_planner_errors >= 2:
                    return self._finish(state, "planner_failed")
                continue
            consecutive_planner_errors = 0
            metadata = _copy(getattr(self.planner, "last_metadata", {}) or {})
            if metadata:
                state.usage.append({"stage": "planner", "step": state.step, **metadata})
            if action.kind == "finish":
                state.events.append({"step": state.step, "action": action.to_dict(), "status": "completed"})
                return self._finish(state, "planner_finished", action.candidate_ids)
            if action.kind == "search":
                state.search_batches += 1
            try:
                result = self.executor.execute(action, state)
                if not isinstance(result, Mapping):
                    raise ValueError("Executor result must be an object")
                # Apply a result atomically, preserving all candidates, not only a final front.
                next_state = DesignState.from_dict(state.to_dict())
                next_state.add_candidates(list(result.get("candidate_records") or []))
                next_state.add_feedback(list(result.get("feedback") or []))
                usage = _copy(result.get("usage") or {})
                if usage:
                    next_state.usage.append({"stage": "executor", "step": state.step, "reported_usage": usage})
                event = {"step": state.step, "action": action.to_dict(), "result": _copy(result)}
                next_state.events.append(event)
                state = next_state
            except Exception as exc:
                feedback = {"category": "tool_failure", "code": "executor_failed", "detail": type(exc).__name__}
                state.add_feedback([feedback])
                state.events.append({
                    "step": state.step, "event": "executor_error", "action": action.to_dict(),
                    "feedback": feedback,
                    "traceback": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                                  for f in traceback.extract_tb(exc.__traceback__)],
                })
                self._checkpoint(state)
                if type(exc).__name__ in {"RunBlocked", "BudgetExceeded"} or state.budget.get("accounting_complete") is False:
                    raise
                # Expected/recoverable tool failures should be returned as typed
                # feedback. Uncaught adapter errors must not look like completed runs.
                return self._finish(state, "executor_failed")
            self._checkpoint(state)
        return self._finish(state, "max_steps_reached")
