"""Execution infrastructure tests; fixture outputs are not scientific results."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from peppilot.experiments.analysis import collect_runs, method_summary, paired_family_comparison
from peppilot.experiments.budget import BudgetExceeded, BudgetLedger, DuplicateEvent
from peppilot.experiments.contracts import RunSpec, atomic_json
from peppilot.experiments.manifest import make_manifest, load_manifest, source_record
from peppilot.experiments.runner import run_one


def fixture_manifest(methods=None, **extra):
    config = {
        "experiment_id": "test-only-fixture", "mode": "fixture",
        "protocol": {"id": "fixture-v1", "frozen": False},
        "methods": methods or ["mcts"], "repeats": [0],
        "limits": {"candidate_evaluations": 3, "validation_calls": 1, "proposal_attempts": 4, "llm_tokens": 0},
        "tasks": [{"task": {"task_id": "fixture-task", "family_id": "fixture-family"}}],
    }
    config.update(extra)
    return make_manifest(config, source={"test_fixture": True})


def test_budget_counts_failed_calls_and_caps_before_dispatch(tmp_path):
    ledger = BudgetLedger({"candidate_evaluations": 2}, path=tmp_path / "ledger.jsonl")
    first = ledger.reserve("candidate_evaluations", 1, "first")
    ledger.settle(first, status="failed")
    second = ledger.reserve("candidate_evaluations", 1, "second")
    with pytest.raises(BudgetExceeded):
        ledger.reserve("candidate_evaluations", 1, "never-started")
    ledger.settle(second)
    assert ledger.snapshot()["used"]["candidate_evaluations"] == 2
    assert ledger.snapshot()["accounting_complete"] is True
    with pytest.raises(DuplicateEvent):
        ledger.reserve("candidate_evaluations", 1, "first")


def test_pending_and_unknown_costs_survive_restart(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger({"llm_tokens": 100}, path=path)
    ticket = ledger.reserve("llm_tokens", 80, "external-request-1")
    restored = BudgetLedger({"llm_tokens": 100}, path=path)
    assert restored.remaining("llm_tokens") == 20
    assert not restored.snapshot()["accounting_complete"]
    restored.settle(ticket, status="unknown")
    again = BudgetLedger({"llm_tokens": 100}, path=path)
    assert again.remaining("llm_tokens") == 20
    assert again.snapshot()["used"]["llm_tokens"] == 80
    assert not again.snapshot()["accounting_complete"]
    with pytest.raises(ValueError, match="different limits"):
        BudgetLedger({"llm_tokens": 101}, path=path)


def test_usage_above_reservation_is_recorded_not_clipped(tmp_path):
    ledger = BudgetLedger({"llm_tokens": 10}, path=tmp_path / "budget.jsonl")
    ticket = ledger.reserve("llm_tokens", 8)
    with pytest.raises(BudgetExceeded):
        ledger.settle(ticket, actual=12)
    assert ledger.snapshot()["used"]["llm_tokens"] == 12
    assert not ledger.snapshot()["accounting_complete"]
    assert ledger.snapshot()["violations"]


def test_threaded_score_reservations_cannot_exceed_cap(tmp_path):
    ledger = BudgetLedger({"candidate_evaluations": 4}, path=tmp_path / "budget.jsonl")

    def attempt(number):
        try:
            ticket = ledger.reserve("candidate_evaluations", 1, f"call-{number}")
        except BudgetExceeded:
            return False
        ledger.settle(ticket)
        return True

    with ThreadPoolExecutor(max_workers=8) as executor:
        successes = list(executor.map(attempt, range(16)))
    assert sum(successes) == 4
    assert ledger.snapshot()["used"]["candidate_evaluations"] == 4


class FixtureBackend:
    def __init__(self):
        self.calls = 0

    def preflight(self, spec, public_task):
        return {"ready": True}

    def run(self, ctx):
        self.calls += 1
        ticket = ctx.ledger.reserve("candidate_evaluations", 1, "fixture-score")
        ctx.ledger.settle(ticket)
        ctx.checkpoint({"done": True})
        ctx.event("public_test", {"reasoning_content": "PRIVATE_PLACEHOLDER", "api_key": "SECRET_PLACEHOLDER", "usage": 0})
        return {"computational_success": True, "verified_success": True,
                "submission": {"candidate_id": "fixture-only"}}


def test_completed_run_skips_without_calls_and_never_claims_verified_success(tmp_path):
    spec = RunSpec.from_dict(fixture_manifest()["runs"][0])
    backend = FixtureBackend()
    first = run_one(spec, tmp_path, backend=backend)
    second = run_one(spec, tmp_path, backend=backend)
    assert first["status"] == "completed"
    assert first["verified_success"] is None
    assert second["skipped_existing"] is True
    assert backend.calls == 1
    events = (tmp_path / spec.run_id / "events.jsonl").read_text()
    assert "PRIVATE_PLACEHOLDER" not in events and "SECRET_PLACEHOLDER" not in events
    assert (tmp_path / spec.run_id / "submission.json").exists()


def test_unresolved_interruption_does_not_repeat_external_work(tmp_path):
    class InterruptedBackend(FixtureBackend):
        def run(self, ctx):
            self.calls += 1
            ctx.ledger.reserve("candidate_evaluations", 1, "started-before-interrupt")
            raise KeyboardInterrupt

    backend = InterruptedBackend()
    spec = RunSpec.from_dict(fixture_manifest()["runs"][0])
    first = run_one(spec, tmp_path, backend=backend)
    second = run_one(spec, tmp_path, backend=backend, resume=True)
    assert first["status"] == "interrupted"
    assert second["status"] == "blocked" and second["code"] == "unresolved_operations"
    assert backend.calls == 1
    assert second["budget"]["reserved"]["candidate_evaluations"] == 1


def test_unknown_billing_blocks_completion_and_resume(tmp_path):
    class UnknownUsageBackend(FixtureBackend):
        def run(self, ctx):
            self.calls += 1
            ticket = ctx.ledger.reserve("llm_tokens", 20)
            ctx.ledger.settle(ticket, status="unknown")
            return {"computational_success": True}

    manifest = fixture_manifest(limits={"candidate_evaluations": 3, "validation_calls": 1,
                                       "proposal_attempts": 4, "llm_tokens": 100})
    spec = RunSpec.from_dict(manifest["runs"][0])
    backend = UnknownUsageBackend()
    first = run_one(spec, tmp_path, backend=backend)
    second = run_one(spec, tmp_path, backend=backend, resume=True)
    assert first["status"] == "blocked"
    assert second["status"] == "blocked" and second["code"] == "unknown_usage_reconciliation_required"
    assert backend.calls == 1
    assert second["budget"]["used"]["llm_tokens"] == 20
    assert second["elapsed_seconds"] == first["elapsed_seconds"]


@pytest.mark.parametrize("report_status,execution_status,planner_errors", [
    ("executor_failed", "failed", 0), ("planner_failed", "not_run", 2),
])
def test_reported_tool_or_planner_failure_is_not_completed(tmp_path, report_status, execution_status, planner_errors):
    class ReportFailureBackend(FixtureBackend):
        def run(self, ctx):
            return {"status": report_status, "execution_status": execution_status,
                    "executor_attempts": int(execution_status == "failed"),
                    "executor_failures": int(execution_status == "failed"),
                    "planner_error_count": planner_errors, "delivery_status": "insufficient_evidence"}

    manifest = fixture_manifest()
    path = tmp_path / "manifest.json"
    atomic_json(path, manifest)
    spec = RunSpec.from_dict(manifest["runs"][0])
    result = run_one(spec, tmp_path / "runs", backend=ReportFailureBackend())
    assert result["status"] == "failed" and result["code"] == report_status
    rows = collect_runs(path, tmp_path / "runs")
    summary = method_summary(rows)[0]
    assert rows[0]["execution_status"] == execution_status
    assert summary["execution_status_counts"] == {execution_status: 1}
    assert summary["planner_error_count"] == planner_errors
    assert summary["verified_success_rate"] is None


def test_resume_preserves_completed_work_and_usage(tmp_path):
    class ResumeBackend(FixtureBackend):
        def run(self, ctx):
            done = (ctx.load_checkpoint() or {}).get("done", 0)
            ticket = ctx.ledger.reserve("candidate_evaluations", 1, f"step-{done + 1}")
            ctx.ledger.settle(ticket)
            ctx.checkpoint({"done": done + 1})
            if done == 0:
                raise RuntimeError("Fixture interruption after a committed checkpoint")
            return {"computational_success": True}

    backend = ResumeBackend()
    spec = RunSpec.from_dict(fixture_manifest()["runs"][0])
    first = run_one(spec, tmp_path, backend=backend)
    second = run_one(spec, tmp_path, backend=backend, resume=True)
    assert first["status"] == "failed"
    assert second["status"] == "completed"
    assert second["budget"]["used"]["candidate_evaluations"] == 2
    assert second["elapsed_seconds"] >= first["elapsed_seconds"]


def test_blocked_model_is_visible_without_fake_run_or_budget(tmp_path):
    class BlockedBackend(FixtureBackend):
        def preflight(self, spec, public_task):
            return {"ready": False, "code": "model_unconfigured"}

    manifest = fixture_manifest(methods=["mcts", "peppilot"])
    manifest_path = tmp_path / "manifest.json"
    atomic_json(manifest_path, manifest)
    backend = BlockedBackend()
    spec = RunSpec.from_dict(manifest["runs"][1])
    result = run_one(spec, tmp_path / "runs", backend=backend)
    assert result["status"] == "blocked" and result["attempted"] is False
    assert backend.calls == 0
    assert not (tmp_path / "runs" / spec.run_id / "budget.jsonl").exists()
    rows = collect_runs(manifest_path, tmp_path / "runs")
    assert {row["status"] for row in rows} == {"pending", "blocked"}
    assert all(row["verified_success"] is None for row in rows)
    assert all(row["verified_success_rate"] is None for row in method_summary(rows))


def test_manifest_mutation_and_unfrozen_test_protocol_are_rejected(tmp_path):
    manifest = fixture_manifest()
    manifest["runs"][0]["limits"]["candidate_evaluations"] = 999
    path = tmp_path / "changed.json"
    atomic_json(path, manifest)
    with pytest.raises(ValueError, match="changed"):
        load_manifest(path)
    with pytest.raises(ValueError, match="frozen protocol"):
        fixture_manifest(mode="test")


def test_scientific_prompt_changes_invalidate_the_frozen_source(tmp_path):
    prompt = tmp_path / "AGENTS.md"
    prompt.write_text("First scientific instructions.")
    original = source_record(tmp_path)["code_digest"]
    prompt.write_text("Changed scientific instructions.")
    assert source_record(tmp_path)["code_digest"] != original


def test_family_weighting_does_not_treat_more_tasks_as_independent_families():
    rows = []
    for family, tasks, effect in (("a", 3, 0.1), ("b", 1, 0.9)):
        for task in range(tasks):
            for repeat in range(3):
                for method, score in (("peppilot", effect), ("react", 0.0)):
                    rows.append({"family_id": family, "task_id": f"{family}-{task}", "repeat": repeat,
                                 "method": method, "model_profile": "fixed", "protocol_digest": "same",
                                 "metric.score": score})
    result = paired_family_comparison(rows, "react", model_profile="fixed", metric="metric.score")
    assert result["families"] == 2
    assert result["mean_difference"] == pytest.approx(0.5)
    assert result["ci95"] is None
    rows[0]["metric.score"] = None
    assert not paired_family_comparison(rows, "react", model_profile="fixed", metric="metric.score")["complete"]
