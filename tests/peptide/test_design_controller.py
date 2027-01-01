"""Controller contract tests with explicit test doubles, not experimental results.

Real search/scoring and real model experiments are exercised by their separate
integration runners. No network request or paid model call is made here.
"""
from __future__ import annotations

import json

import pytest

from peppilot.agent.design_controller import (
    DesignController,
    FixedPlanner,
    InvalidDesignAction,
    LLMDesignPlanner,
)
from peppilot.agent.design_state import DesignAction, DesignState, DesignTask
from peppilot.experiments.budget import BudgetLedger


def task(**kwargs):
    return DesignTask(
        task_id="test-only", parent_notation="cyclo(A-F-G-L)",
        objectives=({"metric": "score", "direction": "maximize"},),
        **kwargs,
    )


def budget(evaluations=2, validations=1):
    return BudgetLedger({
        "candidate_evaluations": evaluations, "validation_calls": validations,
        "proposal_attempts": 64, "llm_tokens": None,
    })


def charge(ledger, kind):
    reservation = ledger.reserve(kind)
    ledger.settle(reservation)


def candidate(cid="c1", score=0.5, checks=None):
    return {
        "candidate_id": cid, "notation": f"cyclo(dA-F-G-L)-{cid}",
        "parent_id": "lead", "edits": ["A1->dA"], "objectives": {"score": score},
        "checks": checks if checks is not None else {"chemical_identity": True, "task_constraints": True},
    }


class TestExecutor:
    __test__ = False

    def __init__(self, ledger, *, checked=True):
        self.ledger = ledger
        self.checked = checked
        self.calls = []

    def execute(self, action, state):
        self.calls.append(action)
        if action.kind == "search":
            charge(self.ledger, "candidate_evaluations")
            charge(self.ledger, "proposal_attempts")
            cid = f"c{len([a for a in self.calls if a.kind == 'search'])}"
            record = candidate(cid, score=0.5 + state.search_batches / 10,
                               checks=None if self.checked else {})
            return {"status": "completed", "candidate_records": [record], "usage": {"candidate_evaluations": 1}}
        charge(self.ledger, "validation_calls")
        return {"feedback": [{
            "category": "observation", "code": "local_structure_checked",
            "candidate_id": action.candidate_ids[0], "checks": {"local_structure": True},
        }], "usage": {"validation_calls": 1}}


def test_feedback_changes_next_action_and_preserves_full_archive(tmp_path):
    ledger = budget()
    seen = []

    class FeedbackPolicy:
        def next_action(self, state, allowed_actions):
            seen.append(state.planner_view())
            if state.search_batches == 0:
                return DesignAction("search", parent_id="lead", batch_size=1)
            if not state.feedback:
                return DesignAction("validate", candidate_ids=("bad",))
            assert state.feedback[-1].code == "contact_loss"
            return DesignAction("search", parent_id="lead", batch_size=1,
                                parameters={"mutable_positions": [3, 4]})

    class FeedbackExecutor(TestExecutor):
        def execute(self, action, state):
            self.calls.append(action)
            if action.kind == "validate":
                charge(self.ledger, "validation_calls")
                return {"feedback": [{
                    "category": "constraint_failure", "code": "contact_loss", "candidate_id": "bad",
                    "detail": "The test fixture reports a lost contact at position 2.",
                    "checks": {"interface": False},
                }]}
            charge(self.ledger, "candidate_evaluations")
            cid = "bad" if state.search_batches == 1 else "good"
            return {"candidate_records": [candidate(cid)]}

    executor = FeedbackExecutor(ledger)
    callbacks = []
    controller = DesignController(
        FeedbackPolicy(), executor, ledger, state_path=tmp_path / "state.json",
        checkpoint=lambda state: callbacks.append((state.step, len(state.candidates))),
    )
    result = controller.run(task(batch_size=1, fixed_positions=(1,), max_search_batches=2))
    assert [a.kind for a in executor.calls] == ["search", "validate", "search"]
    assert executor.calls[-1].parameters["mutable_positions"] == (3, 4)
    assert {x["candidate_id"] for x in result["state"]["candidate_records"]} == {"lead", "bad", "good"}
    assert [x["candidate_id"] for x in result["submitted_candidates"]] == ["good"]
    assert result["verified_success"] is None
    assert result["budget"]["used"]["candidate_evaluations"] == 2
    assert result["budget"]["used"]["validation_calls"] == 1
    restored = DesignState.load(tmp_path / "state.json")
    assert restored.to_dict() == result["state"]
    assert callbacks and seen[-1]["feedback"][0]["code"] == "contact_loss"


def test_execution_success_does_not_pass_scientific_checks():
    ledger = budget(1, 0)
    result = DesignController(FixedPlanner(), TestExecutor(ledger, checked=False), ledger).run(task())
    assert result["delivery_status"] == "insufficient_evidence"
    assert result["submitted_candidates"] == []
    assert result["verified_success"] is None
    assert len(result["state"]["candidate_records"]) == 2


def test_validation_remains_available_after_search_budget_is_spent():
    ledger = budget(1, 1)
    executor = TestExecutor(ledger)
    result = DesignController(FixedPlanner(), executor, ledger).run(task())
    assert [a.kind for a in executor.calls] == ["search", "validate"]
    assert result["budget"]["used"]["candidate_evaluations"] == 1
    # Reported executor usage is not charged a second time by the controller.
    assert result["budget"]["used"]["validation_calls"] == 1


@pytest.mark.parametrize("parameters", [
    {"receptor_path": "different-target.pdb"},
    {"objectives": [{"metric": "new_goal"}]},
    {"fixed_positions": []},
    {"mutable_positions": [1, 2]},
    {"max_depth": 4},
    {"edit_types": ["unregistered_edit"]},
])
def test_task_cannot_be_changed_by_actions(parameters):
    state = DesignState.initialize(task(fixed_positions=(1,)))
    controller = DesignController(FixedPlanner(), TestExecutor(budget()), budget())
    with pytest.raises(InvalidDesignAction):
        controller.validate_action(DesignAction("search", parameters=parameters), state, ["search", "finish"])
    with pytest.raises(TypeError):
        state.task.objectives[0]["metric"] = "new_goal"


def test_resume_does_not_repeat_completed_search_and_retains_feedback(tmp_path):
    ledger = budget(1, 1)
    executor = TestExecutor(ledger)
    state_path = tmp_path / "state.json"

    def interrupt_after_search(state):
        if state.search_batches == 1:
            raise InterruptedError("test interruption after a persisted result")

    with pytest.raises(InterruptedError):
        DesignController(FixedPlanner(), executor, ledger, state_path=state_path,
                         checkpoint=interrupt_after_search).run(task())
    state = DesignState.load(state_path)
    assert ledger.snapshot()["used"]["candidate_evaluations"] == 1
    result = DesignController(FixedPlanner(), executor, ledger).run(state.task, state=state)
    assert [a.kind for a in executor.calls] == ["search", "validate"]
    assert result["budget"]["used"]["candidate_evaluations"] == 1
    assert result["state"]["feedback"][0]["code"] == "local_structure_checked"


class RecordingModel:
    """An explicit protocol-test double; never used by the experiment runner."""

    def __init__(self, action):
        self.action = action
        self.requests = []

    def complete(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        return {"tool_calls": [{"name": "design_action", "arguments": self.action}],
                "provider": "unit_test_only", "model": "unit_test_only", "usage": {"total_tokens": 11}}


def test_planner_modes_keep_toolbox_domain_instructions_and_public_facts_equal():
    state = DesignState.initialize(task(metadata={"hidden_measurement": "DO_NOT_EXPOSE"}))
    state.add_candidates([candidate()])
    feedback = {"category": "insufficient_evidence", "code": "observed_contact_loss", "candidate_id": "c1"}
    state.add_feedback([feedback])
    state.events.append({"action": {"kind": "validate"}, "result": {"candidate_records": [candidate()], "feedback": [feedback]}})
    clients = [RecordingModel({"kind": "finish"}) for _ in range(2)]
    for mode, client in zip(("peppilot", "react"), clients):
        planner = LLMDesignPlanner(client, mode=mode, domain_instructions="SAME_DOMAIN_KNOWLEDGE")
        planner.next_action(state, ["finish"])
        messages, kwargs = client.requests[0]
        text = json.dumps(messages)
        assert "SAME_DOMAIN_KNOWLEDGE" in text
        assert "observed_contact_loss" in text and "cyclo(dA-F-G-L)-c1" in text
        assert "DO_NOT_EXPOSE" not in text
        assert planner.last_metadata["usage"]["total_tokens"] == 11
    assert clients[0].requests[0][1] == clients[1].requests[0][1]


def test_independent_generation_never_receives_design_feedback_or_scores():
    state = DesignState.initialize(task())
    state.add_candidates([candidate("previous", score=0.987654321)])
    state.add_feedback([{"category": "observation", "code": "SECRET_PREVIOUS_DIAGNOSIS"}])
    state.events.append({"diagnosis": "SECRET_PREVIOUS_DIAGNOSIS"})
    client = RecordingModel({"kind": "search", "strategy": "direct", "parent_id": "lead",
                             "batch_size": 1, "parameters": {"notations": ["cyclo(dA-F-G-L)"]}})
    action = LLMDesignPlanner(client, mode="best_of").next_action(state, ["search", "finish"])
    text = json.dumps(client.requests[0][0])
    assert "SECRET_PREVIOUS_DIAGNOSIS" not in text and "0.987654321" not in text
    assert action.strategy == "direct" and action.parent_id == "lead"


def test_no_client_or_model_failure_never_becomes_heuristic_experiment():
    with pytest.raises(ValueError, match="configured LLM"):
        LLMDesignPlanner(None)

    class FailingModel:
        def complete(self, *args, **kwargs):
            raise ConnectionError("test fixture connection failure")

    ledger = budget()
    executor = TestExecutor(ledger)
    result = DesignController(LLMDesignPlanner(FailingModel()), executor, ledger).run(task())
    assert result["status"] == "planner_failed"
    assert executor.calls == []
    assert result["delivery_status"] == "insufficient_evidence"


def test_tool_failure_does_not_become_molecular_failure_and_abstention_is_preserved():
    state = DesignState.initialize(task())
    state.add_candidates([candidate()])
    state.add_feedback([{"category": "tool_failure", "code": "worker_crashed", "candidate_id": "c1",
                         "checks": {"chemical_identity": False}}])
    assert state.candidates["c1"].eligible(state.task)

    class Abstain:
        def next_action(self, state, allowed_actions):
            return DesignAction("finish", candidate_ids=())

    result = DesignController(Abstain(), TestExecutor(budget()), budget()).run(state.task, state=state)
    assert result["submitted_candidates"] == []
    assert result["delivery_status"] == "insufficient_evidence"


def test_inconsistent_candidate_identity_cannot_partially_change_archive():
    state = DesignState.initialize(task(batch_size=1, max_search_batches=1))
    state.add_candidates([candidate("existing", score=0.25)])
    ledger = budget(1, 0)

    class InvalidExecutor:
        def execute(self, action, state):
            charge(ledger, "candidate_evaluations")
            wrong = candidate("existing", score=1.0)
            wrong["notation"] = "different-chemical-identity"
            return {"candidate_records": [candidate("uncommitted"), wrong]}

    controller = DesignController(FixedPlanner(), InvalidExecutor(), ledger)
    result = controller.run(state.task, state=state)
    assert "uncommitted" not in controller.state.candidates
    assert controller.state.candidates["existing"].objectives["score"] == 0.25
    assert result["state"]["feedback"][-1]["category"] == "tool_failure"
    assert result["status"] == "executor_failed"
    assert result["execution_status"] == "failed"
    assert result["executor_failures"] == 1
    assert result["state"]["events"][-1]["traceback"]


def test_unknown_llm_accounting_prevents_a_second_request():
    ledger = budget()

    class UnknownBill:
        calls = 0

        def complete(self, *args, **kwargs):
            self.calls += 1
            reservation = ledger.reserve("llm_tokens", 10)
            ledger.settle(reservation, status="unknown")
            raise ConnectionError("test fixture unknown billing")

    model = UnknownBill()
    controller = DesignController(LLMDesignPlanner(model), TestExecutor(ledger), ledger)
    with pytest.raises(ConnectionError):
        controller.run(task())
    assert model.calls == 1
    assert controller.state.budget["accounting_complete"] is False
