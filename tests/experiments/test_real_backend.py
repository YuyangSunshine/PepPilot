"""Budget/identity regressions. Test doubles are fixtures, never research runs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")

from peppilot.agent.design_state import DesignAction, DesignState, DesignTask
from peppilot.chemistry.notation import parse_notation
from peppilot.design.generators import score_macrocycle_developability
from peppilot.design.mcts_physics import SearchBudgetExhausted, run_physics_mcts_macrocycle_optimization
from peppilot.experiments.backend import DesignExecutor, preflight
from peppilot.experiments.budget import BudgetLedger
from peppilot.experiments.contracts import RunBlocked
from peppilot.experiments.physics import DevelopmentEvaluator, graph_check


def _cheap_fixture(comp):
    return {"reward": 0.5, "gp_uncertainty": 0.0,
            "developability": score_macrocycle_developability(comp), "physics_metrics": {}}


def test_mcts_counts_root_and_never_exceeds_a_partial_parallel_wave():
    seen = []
    def evaluator(comp):
        seen.append(comp.chemical_hash)
        return _cheap_fixture(comp)
    result = run_physics_mcts_macrocycle_optimization(
        "cyclo(A-F-R-L-G-V)", iterations=40, max_evaluations=3,
        batch_size=6, max_workers=3, evaluation_fn=evaluator,
    )
    assert len(seen) == result["total_evaluations"] == 3
    assert len(result["evaluation_records"]) == 3
    assert result["evaluation_records"][0]["is_search_root"] is True
    assert result["stop_reason"] == "evaluation_limit"


def test_mcts_retains_completed_observations_on_external_budget_stop():
    seen = []
    def evaluator(comp):
        if len(seen) == 2:
            raise SearchBudgetExhausted("fixture external cap")
        seen.append(comp.chemical_hash)
        return _cheap_fixture(comp)
    result = run_physics_mcts_macrocycle_optimization(
        "cyclo(A-F-R-L-G-V)", iterations=30, batch_size=5, evaluation_fn=evaluator,
    )
    assert result["total_evaluations"] == len(seen) == 2
    assert {r["chemical_hash"] for r in result["evaluation_records"]} == set(seen)
    assert result["stop_reason"] == "external_budget_limit"


def test_mcts_reuses_root_without_spending_a_second_evaluation():
    cache = {}
    first = run_physics_mcts_macrocycle_optimization(
        "cyclo(A-F-R-L-G-V)", max_evaluations=1, evaluation_cache=cache,
    )
    second = run_physics_mcts_macrocycle_optimization(
        "cyclo(A-F-R-L-G-V)", max_evaluations=0, evaluation_cache=cache,
    )
    assert first["total_evaluations"] == 1
    assert second["total_evaluations"] == 0
    assert second["cache_hits"] == 1
    assert len(second["evaluation_records"]) == 1


def _context(tmp_path):
    ledger = BudgetLedger({"candidate_evaluations": 4, "validation_calls": 1,
                           "proposal_attempts": 16, "llm_tokens": 80000})
    return SimpleNamespace(ledger=ledger, run_dir=tmp_path,
                           spec=SimpleNamespace(seed=0, settings={"scoring_profile": "rdkit_3d_development"}),
                           event=lambda *args: None)


def test_direct_proposals_cannot_change_locked_sites_or_topology(tmp_path):
    task = DesignTask("fixture", "cyclo(A-F-R-L-G-V)", fixed_positions=(2,),
                      allowed_edit_types=("n_methyl",))
    executor = DesignExecutor(task, _context(tmp_path))
    locked = parse_notation("cyclo(A-meF-R-L-G-V)", verify_rdkit=True)
    linear = parse_notation("A-F-R-L-G-V", verify_rdkit=True)
    permitted = parse_notation("cyclo(A-F-meR-L-G-V)", verify_rdkit=True)
    assert not executor._constraint_result(locked)[0]
    assert not executor._constraint_result(linear)[0]
    assert executor._constraint_result(permitted)[0]
    assert executor._constraint_result(permitted)[3]


def test_evaluator_persists_real_canonical_graph_without_changing_topology(tmp_path):
    task = DesignTask("fixture", "cyclo(A-F-R-L-G-V)")
    compiled = parse_notation(task.parent_notation, verify_rdkit=True)
    evaluator = DevelopmentEvaluator(task, {"num_conformers": 1}, seed=0, output_dir=tmp_path)
    result = evaluator.evaluate(compiled)
    path = Path(result["physics_metrics"]["sdf_path"])
    assert path.is_file()
    assert graph_check(path, compiled.isomeric_smiles)["passed"]
    assert result["physics_metrics"]["terminal_validation_status"] == "not_run"


def test_development_backend_rejects_paper_test_and_missing_llm(monkeypatch):
    task = {"task_id": "fixture", "parent_notation": "cyclo(A-F-R-L-G-V)",
            "objectives": [{"metric": "proxy_reward", "direction": "maximize"}]}
    spec = SimpleNamespace(mode="test", method="mcts", settings={}, seed=0, task_source=None)
    with pytest.raises(RunBlocked, match="frozen paper-test"):
        preflight(spec, task)
    spec.mode, spec.method = "development", "peppilot"
    for name in ("PEPPILOT_LLM_MODEL", "PEPPILOT_LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RunBlocked, match="no default provider"):
        preflight(spec, task)


def test_completed_batch_is_recovered_after_checkpoint_interruption(tmp_path, monkeypatch):
    from peppilot.experiments.contracts import RunSpec
    from peppilot.experiments.manifest import make_manifest
    from peppilot.experiments.runner import run_one

    task = {"task_id": "interruption-fixture", "family_id": "fixture-only",
            "parent_notation": "cyclo(A-F-R-L-G-V)", "allowed_edit_types": ["n_methyl"],
            "objectives": [{"metric": "proxy_reward", "direction": "maximize"}]}
    config = {"experiment_id": "unit-fixture-not-research", "mode": "development",
              "protocol": {"id": "fixture-v1"}, "methods": ["mcts"], "repeats": [0],
              "limits": {"candidate_evaluations": 3, "validation_calls": 1, "proposal_attempts": 64, "llm_tokens": 0},
              "settings": {"scoring_profile": "rdkit_3d_development"}, "tasks": [{"task": task}]}
    spec = RunSpec.from_dict(make_manifest(config, source={"test_fixture": True})["runs"][0])
    calls = []
    def cheap(self, comp, *, validation=False):
        calls.append((comp.chemical_hash, validation))
        result = _cheap_fixture(comp)
        result["physics_metrics"] = {"geometry_valid": True, "graph_check": {"passed": True}, "artifacts": {}}
        return result
    monkeypatch.setattr(DevelopmentEvaluator, "evaluate", cheap)
    execute = DesignExecutor.execute
    def interrupted(self, action, state):
        execute(self, action, state)
        raise KeyboardInterrupt
    monkeypatch.setattr(DesignExecutor, "execute", interrupted)
    first = run_one(spec, tmp_path)
    assert first["status"] == "interrupted"
    assert first["budget"]["used"]["candidate_evaluations"] == 3
    monkeypatch.setattr(DesignExecutor, "execute", execute)
    second = run_one(spec, tmp_path, resume=True)
    assert second["status"] == "completed"
    assert second["budget"]["used"]["candidate_evaluations"] == 3
    assert len([item for item in calls if not item[1]]) == 3
    assert second["budget"]["used"]["validation_calls"] == 1
    state = second["report"]["state"]
    assert len(state["candidate_records"]) == 4  # Three evaluated graphs plus the initial lead alias.
    assert any(event.get("event") == "recovered_interrupted_execution" for event in state["events"])
    assert second["report"]["submitted_candidates"]
    assert second["verified_success"] is None


def test_cache_cannot_be_reused_with_a_different_evaluator_profile(tmp_path):
    task = DesignTask("fixture", "cyclo(A-F-R-L-G-V)")
    ctx = _context(tmp_path)
    first = DesignExecutor(task, ctx)
    first._persist()
    ctx.spec.settings["num_conformers"] = 2
    with pytest.raises(RunBlocked, match="different or unidentified"):
        DesignExecutor(task, ctx)
