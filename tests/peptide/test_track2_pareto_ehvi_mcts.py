"""Track #2 Phase 2 verification suite: Multi-Objective Pareto-Hypervolume (EHVI) MCTS."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from peppilot.chemistry.notation import CompiledPeptide, parse_notation
from peppilot.design.generators import score_macrocycle_developability
from peppilot.design.mcts_physics import (
    DEFAULT_PARETO_OBJECTIVES,
    SUPPORTED_OPTIMIZATION_MODES,
    SUPPORTED_PARETO_SELECTION_POLICIES,
    _embed_for_mo_gp,
    _MultiObjectiveTobitGP,
    benchmark_pareto_mcts_vs_baselines,
    evaluate_multi_objective_macrocycle,
    evaluate_spps_cyclization_feasibility,
    run_pareto_mcts_macrocycle_optimization,
    run_physics_mcts_macrocycle_optimization,
)
from peppilot.design.pareto_ehvi import (
    crowding_distance,
    exact_hypervolume,
    exclusive_hypervolume_contributions,
    expected_hypervolume_improvement,
    hypervolume_improvement,
    is_dominated,
    non_dominated_box_decomposition,
    non_dominated_sort,
    pareto_front,
    pareto_knee_index,
    qmc_expected_hypervolume_improvement,
)
from peppilot.ecosystem import run_mcts_macrocycle_optimization
from peppilot.mcp.server import PepPilotMCPServer

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pareto_dominance_nondominated_sort_and_crowding_distance():
    pts = [
        (0.9, 0.2, 0.5),  # 0: rank 0
        (0.3, 0.9, 0.6),  # 1: rank 0
        (0.6, 0.6, 0.8),  # 2: rank 0
        (0.5, 0.5, 0.5),  # 3: dominated by 2 -> rank 1
        (0.4, 0.4, 0.4),  # 4: dominated by 2 and 3 -> rank 2
    ]
    assert is_dominated(pts[3], pts) is True
    assert is_dominated(pts[2], pts) is False
    assert is_dominated(pts[0], [pts[0]]) is False

    fronts = non_dominated_sort(pts)
    assert [sorted(f) for f in fronts] == [[0, 1, 2], [3], [4]]
    assert len(pareto_front(pts)) == 3

    # 2D crowding distance with 4 non-dominated points: boundaries inf, interior finite & positive
    pts2d = [(0.1, 0.9), (0.3, 0.7), (0.6, 0.4), (0.9, 0.1)]
    cd = crowding_distance(pts2d)
    assert math.isinf(cd[0]) and math.isinf(cd[3])
    assert 0.0 < cd[1] < float("inf")
    assert 0.0 < cd[2] < float("inf")

    with pytest.raises(ValueError, match="non-finite"):
        is_dominated((float("nan"), 0.5), [(0.5, 0.5)])


def test_exact_hypervolume_1d_2d_3d_4d_and_exclusive_contributions():
    # 1D
    assert exact_hypervolume([(0.3,), (0.8,), (0.5,)], (0.1,)) == pytest.approx(0.7, abs=1e-12)

    # 2D exact sweep: [0,0.3]x[0,0.7] + [0.3,0.8]x[0,0.2] = 0.21 + 0.10 = 0.31
    pts2 = [(0.3, 0.7), (0.8, 0.2), (0.2, 0.1), (-0.5, 0.9)]
    assert exact_hypervolume(pts2, (0.0, 0.0)) == pytest.approx(0.31, abs=1e-12)
    assert hypervolume_improvement((0.8, 0.7), pts2, (0.0, 0.0)) == pytest.approx(0.56 - 0.31, abs=1e-12)
    assert hypervolume_improvement((0.2, 0.2), pts2, (0.0, 0.0)) == pytest.approx(0.0, abs=1e-12)

    # 3D exact inclusion-exclusion: 3 symmetric boxes of vol 0.25, pairwise overlap 0.125, triple 0.125 -> 0.5
    pts3 = [(1.0, 0.5, 0.5), (0.5, 1.0, 0.5), (0.5, 0.5, 1.0)]
    assert exact_hypervolume(pts3, (0.0, 0.0, 0.0)) == pytest.approx(0.5, abs=1e-12)
    assert hypervolume_improvement((1.0, 1.0, 1.0), pts3, (0.0, 0.0, 0.0)) == pytest.approx(0.5, abs=1e-12)
    ex3 = exclusive_hypervolume_contributions(pts3, (0.0, 0.0, 0.0))
    assert ex3 == pytest.approx([0.125, 0.125, 0.125], abs=1e-12)

    # 4D exact HSO: union of [0,0.8]x[0,0.4]x[0,0.6]x[0,0.5] and [0,0.5]x[0,0.9]x[0,0.4]x[0,0.7]
    a = (0.8, 0.4, 0.6, 0.5)
    b = (0.5, 0.9, 0.4, 0.7)
    vol_a = 0.8 * 0.4 * 0.6 * 0.5
    vol_b = 0.5 * 0.9 * 0.4 * 0.7
    vol_ab = 0.5 * 0.4 * 0.4 * 0.5
    assert exact_hypervolume([a, b], (0.0, 0.0, 0.0, 0.0)) == pytest.approx(vol_a + vol_b - vol_ab, abs=1e-12)

    # Knee selection
    assert pareto_knee_index([(0.95, 0.1, 0.1), (0.75, 0.75, 0.75), (0.1, 0.95, 0.1)], utopia=(1.0, 1.0, 1.0)) == 1

    with pytest.raises(ValueError, match="dimension"):
        exact_hypervolume([(0.5, 0.5)], (0.0, 0.0, 0.0))


def test_exact_box_decomposition_ehvi_matches_qmc_and_monotonicity():
    # 2D analytical EHVI vs 8192-sample Halton QMC
    front2 = [(0.3, 0.7), (0.8, 0.2)]
    ref2 = (0.0, 0.0)
    ehvi2 = expected_hypervolume_improvement((0.65, 0.65), (0.18, 0.22), front2, ref2)
    qmc2 = qmc_expected_hypervolume_improvement((0.65, 0.65), (0.18, 0.22), front2, ref2, n_samples=8192)
    assert ehvi2 == pytest.approx(qmc2, abs=2.5e-3)

    # 3D analytical EHVI vs 8192-sample Halton QMC
    front3 = [(0.8, 0.3, 0.7), (0.4, 0.85, 0.6), (0.5, 0.5, 0.9), (0.7, 0.65, 0.4)]
    ref3 = (0.0, 0.0, 0.0)
    boxes3 = non_dominated_box_decomposition(front3, ref3)
    ehvi3 = expected_hypervolume_improvement((0.72, 0.70, 0.75), (0.15, 0.18, 0.12), front3, ref3, boxes=boxes3)
    qmc3 = qmc_expected_hypervolume_improvement((0.72, 0.70, 0.75), (0.15, 0.18, 0.12), front3, ref3, n_samples=8192)
    assert ehvi3 == pytest.approx(qmc3, abs=2.5e-3)

    # Deterministic limit sigma = 0 equals exact HVI
    assert expected_hypervolume_improvement((0.9, 0.75, 0.8), (0.0, 0.0, 0.0), front3, ref3) == pytest.approx(
        hypervolume_improvement((0.9, 0.75, 0.8), front3, ref3), abs=1e-12
    )
    # Strictly dominated point: 0 when deterministic, > 0 under epistemic uncertainty
    dom_pt = (0.3, 0.3, 0.3)
    assert expected_hypervolume_improvement(dom_pt, (0.0, 0.0, 0.0), front3, ref3) == 0.0
    assert expected_hypervolume_improvement(dom_pt, (0.25, 0.25, 0.25), front3, ref3) > 0.0

    # Strict monotonicity in every coordinate mean mu_k when sigma > 0
    base_mu = [0.6, 0.6, 0.6]
    sig = (0.15, 0.15, 0.15)
    base_e = expected_hypervolume_improvement(base_mu, sig, front3, ref3, boxes=boxes3)
    for k in range(3):
        bumped = list(base_mu)
        bumped[k] += 0.12
        assert expected_hypervolume_improvement(bumped, sig, front3, ref3, boxes=boxes3) > base_e

    # Empty front analytical product check
    empty_e = expected_hypervolume_improvement((0.5, 0.6, 0.7), (0.0, 0.0, 0.0), [], ref3)
    assert empty_e == pytest.approx(0.5 * 0.6 * 0.7, abs=1e-12)

    # 4D QMC fallback determinism
    e4_a = expected_hypervolume_improvement((0.7, 0.7, 0.7, 0.7), (0.1, 0.1, 0.1, 0.1), [(0.5, 0.5, 0.5, 0.5)], (0.0,) * 4)
    e4_b = expected_hypervolume_improvement((0.7, 0.7, 0.7, 0.7), (0.1, 0.1, 0.1, 0.1), [(0.5, 0.5, 0.5, 0.5)], (0.0,) * 4)
    assert e4_a == e4_b and e4_a > 0.0


def test_multi_objective_tobit_gp_censoring_and_ehvi_shift():
    obj_names = ("binding_score", "chameleonic_3d_permeability_score")
    p1 = "cyclo(A-F-R-L-G-V)"
    p2 = "cyclo(meA-F-R-L-G-V)"
    p3 = "cyclo(meA-dF-R-L-meG-V)"
    query_c = parse_notation(p2, verify_rdkit=True)
    q_vec = _embed_for_mo_gp(query_c, score_macrocycle_developability(query_c), evaluate_spps_cyclization_feasibility(query_c))

    hist_uncens = [
        {"notation": p1, "metrics": {"binding_score": 0.45, "chameleonic_3d_permeability_score": 0.40}},
        {"notation": p2, "metrics": {"binding_score": 0.75, "chameleonic_3d_permeability_score": 0.65}},
        {"notation": p3, "metrics": {"binding_score": 0.55, "chameleonic_3d_permeability_score": 0.80}},
        # QC-failed outlier must be excluded
        {"notation": "cyclo(A-A-A-A-A-A)", "metrics": {"binding_score": 9.9, "chameleonic_3d_permeability_score": 9.9}, "qc_status": "failed"},
    ]
    hist_cens = [
        hist_uncens[0],
        {"notation": p2, "metrics": {"binding_score": ">0.75", "chameleonic_3d_permeability_score": ">0.65"}},
        hist_uncens[2],
        hist_uncens[3],
    ]

    gp_u = _MultiObjectiveTobitGP(obj_names)
    gp_u.ingest_history(hist_uncens)
    gp_u.fit_all()

    gp_c = _MultiObjectiveTobitGP(obj_names)
    gp_c.ingest_history(hist_cens)
    gp_c.fit_all()

    assert gp_u.history_count == 3 and gp_u.censored_count == 0
    assert gp_c.history_count == 3 and gp_c.censored_count == 2

    mu_u, sd_u = gp_u.predict_vector(q_vec)
    mu_c, sd_c = gp_c.predict_vector(q_vec)
    assert mu_c[0] > mu_u[0] and mu_c[1] > mu_u[1]
    assert sd_c[0] > sd_u[0] and sd_c[1] > sd_u[1]

    front = [(0.75, 0.65), (0.55, 0.80)]
    ehvi_u, _, _ = gp_u.predict_ehvi(q_vec, front, (0.0, 0.0))
    ehvi_c, _, _ = gp_c.predict_ehvi(q_vec, front, (0.0, 0.0))
    assert ehvi_c > ehvi_u


def test_spps_cyclization_feasibility_chemistry_diagnostics():
    clean = evaluate_spps_cyclization_feasibility(parse_notation("cyclo(A-F-L-G-V-dL)", verify_rdkit=True))
    consec_nme = evaluate_spps_cyclization_feasibility(parse_notation("cyclo(meA-meF-meL-G-V-L)", verify_rdkit=True))
    no_turn_all_l = evaluate_spps_cyclization_feasibility(parse_notation("cyclo(A-F-L-V-L)", verify_rdkit=True))
    aspartimide = evaluate_spps_cyclization_feasibility(parse_notation("cyclo(D-G-F-L-V-A)", verify_rdkit=True))
    tbmb = evaluate_spps_cyclization_feasibility(parse_notation("ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", verify_rdkit=True))

    assert clean["spps_feasibility_score"] > consec_nme["spps_feasibility_score"]
    assert consec_nme["consecutive_hindered_couplings"] >= 2
    assert clean["cyclization_efficiency_score"] > no_turn_all_l["cyclization_efficiency_score"]
    assert aspartimide["aspartimide_motifs"] == 1
    assert aspartimide["sidechain_cleanliness_score"] < clean["sidechain_cleanliness_score"]
    # Anchor-locked Met residues in TBMB must NOT be counted as free oxidation sites
    assert tbmb["free_oxidation_sites"] == 0


def test_multi_objective_evaluator_chameleonic_3d_tradeoff_and_custom_objectives():
    polar_binder = parse_notation("cyclo(W-F-R-K-Y-G)", verify_rdkit=True)
    nme_hydro = parse_notation("cyclo(meL-dF-meA-meL-G-V)", verify_rdkit=True)

    ev_bind = evaluate_multi_objective_macrocycle(polar_binder, seed=7, num_conformers=2, permeability_mode="chameleonic_3d")
    ev_perm = evaluate_multi_objective_macrocycle(nme_hydro, seed=7, num_conformers=2, permeability_mode="chameleonic_3d")

    assert tuple(ev_bind["objective_names"]) == DEFAULT_PARETO_OBJECTIVES
    assert ev_bind["permeability_source"] == "chameleonic_3d_psa"
    assert "3d_psa_open_A2" in ev_bind["physics_metrics"]
    assert "3d_psa_closed_A2" in ev_bind["physics_metrics"]
    assert "delta_3d_psa_A2" in ev_bind["physics_metrics"]

    # Classic affinity-vs-permeability & SPPS trade-off:
    # polar aromatic scaffold has higher binding score, heavily N-Me hydrophobic has higher 3D-PSA permeability & lower SPPS
    assert ev_bind["objectives"]["binding_score"] > ev_perm["objectives"]["binding_score"]
    assert ev_perm["objectives"]["chameleonic_3d_permeability_score"] > ev_bind["objectives"]["chameleonic_3d_permeability_score"]
    assert ev_bind["objectives"]["spps_cyclization_feasibility"] > ev_perm["objectives"]["spps_cyclization_feasibility"]

    # Custom 2-objective callable override
    custom = evaluate_multi_objective_macrocycle(
        polar_binder,
        objective_evaluators={
            "custom_affinity": lambda c: 0.72,
            "custom_solubility": lambda c: (0.64, {"charge": c.total_charge}),
        },
    )
    assert custom["objective_names"] == ["custom_affinity", "custom_solubility"]
    assert custom["objective_vector"] == [0.72, 0.64]

    # Custom pocket docking evaluator plugs directly into binding_score
    dock_ev = evaluate_multi_objective_macrocycle(
        polar_binder,
        permeability_mode="heuristic",
        pocket_docking_evaluator=lambda **kw: {
            "estimated_local_static_score_max40": 34.0,
            "prolif_interaction_recall": 0.85,
            "vdw_clashing_pairs_charged": 0,
            "cis_amides": 0,
            "intramolecular_geometry_ok": True,
            "mae_path": "mock.mae",
            "sdf_path": "mock.sdf",
        },
    )
    assert dock_ev["binding_source"] == "pocket_docking"
    assert dock_ev["objectives"]["binding_score"] > 0.75


def test_pareto_mcts_ehvi_and_pareto_ucb_anchor_locks_and_monotonic_hv():
    parent = "cyclo(A-F-R-L-G-V)"
    history = [
        {"notation": "cyclo(A-F-R-L-G-V)", "metrics": {"binding_score": 0.65, "chameleonic_3d_permeability_score": 0.45, "spps_cyclization_feasibility": 0.85}},
        {"notation": "cyclo(meA-F-R-L-G-V)", "metrics": {"binding_score": 0.60, "chameleonic_3d_permeability_score": ">0.62", "spps_cyclization_feasibility": 0.80}},
    ]
    for policy in SUPPORTED_PARETO_SELECTION_POLICIES:
        res = run_pareto_mcts_macrocycle_optimization(
            parent,
            max_depth=2,
            iterations=10,
            top_k=6,
            seed=17,
            pareto_selection_policy=policy,
            permeability_mode="heuristic",
            history_records=history,
        )
        assert res["optimization_mode"] == "pareto_ehvi"
        assert res["pareto_selection_policy"] == policy
        assert res["gp_diagnostics"]["censored_observations"] == 1
        assert res["gp_diagnostics"]["ehvi_method"] == "exact_box_decomposition"
        traj = res["hypervolume_trajectory"]
        assert len(traj) == res["total_evaluations"]
        assert all(traj[i + 1] >= traj[i] - 1e-12 for i in range(len(traj) - 1))
        assert traj[-1] == pytest.approx(res["hypervolume"], abs=1e-6)
        assert res["pareto_front_size"] >= 1
        pf_vecs = [tuple(c["objective_vector"]) for c in res["pareto_front"]]
        for v in pf_vecs:
            assert not is_dominated(v, pf_vecs)
            assert all(c["pareto_rank"] == 0 for c in res["pareto_front"])

    # Anchor locks on TBMB bicycle and RCM stapled peptide
    tbmb_res = run_pareto_mcts_macrocycle_optimization(
        "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)",
        max_depth=1,
        iterations=6,
        seed=5,
        permeability_mode="heuristic",
    )
    assert tbmb_res["locked_anchors"] == [2, 5, 8]
    assert all("TBMB" in c["canonical_biln"] for c in tbmb_res["pareto_front"])

    rcm_res = run_pareto_mcts_macrocycle_optimization(
        "ac-A-S5-A-R-F-S5-A-nh2@RCM(2,6)",
        max_depth=1,
        iterations=6,
        seed=5,
        permeability_mode="heuristic",
    )
    assert rcm_res["locked_anchors"] == [2, 6]
    assert all("S5(1,3)" in c["canonical_biln"] for c in rcm_res["pareto_front"])


def test_pareto_mcts_bit_exact_serial_vs_parallel_determinism():
    """max_workers=1 and max_workers=4 MUST yield bit-for-bit identical Pareto fronts & HV trajectories."""
    parent = "cyclo(A-F-R-L-G-V)"
    common = {
        "max_depth": 2,
        "iterations": 9,
        "top_k": 8,
        "seed": 23,
        "pareto_selection_policy": "ehvi",
        "permeability_mode": "chameleonic_3d",
        "num_conformers": 2,
        "batch_size": 3,
    }
    serial = run_pareto_mcts_macrocycle_optimization(parent, max_workers=1, **common)
    parallel = run_pareto_mcts_macrocycle_optimization(parent, max_workers=4, **common)

    assert serial["parent_objective_vector"] == parallel["parent_objective_vector"]
    assert serial["hypervolume"] == parallel["hypervolume"]
    assert serial["hypervolume_trajectory"] == parallel["hypervolume_trajectory"]
    assert serial["total_evaluations"] == parallel["total_evaluations"]
    assert serial["cache_hits"] == parallel["cache_hits"]
    assert serial["pruned_invalid_count"] == parallel["pruned_invalid_count"]
    assert [c["chemical_hash"] for c in serial["pareto_front"]] == [
        c["chemical_hash"] for c in parallel["pareto_front"]
    ]
    assert [c["objective_vector"] for c in serial["pareto_front"]] == [
        c["objective_vector"] for c in parallel["pareto_front"]
    ]
    assert [c["chemical_hash"] for c in serial["top_combinatorial_candidates"]] == [
        c["chemical_hash"] for c in parallel["top_combinatorial_candidates"]
    ]


def test_matched_budget_pareto_benchmark_unbiased_full_pool():
    # Fast CI chameleonic_3d multi-objective matched-budget benchmark
    bench = benchmark_pareto_mcts_vs_baselines(
        "cyclo(A-F-R-L-G-V)",
        eval_budget=10,
        max_depth=2,
        seed=42,
        num_conformers=2,
        batch_size=2,
        max_workers=2,
        permeability_mode="chameleonic_3d",
    )
    assert set(bench["methods"]) == {
        "pareto_ehvi_mcts",
        "scalarized_mcts_puct",
        "random_search",
        "greedy_hill_climb",
    }
    assert bench["matched_candidate_eval_budget"] >= 1
    assert bench["n_objectives"] == 3
    for m_stats in bench["methods"].values():
        assert m_stats["unique_evaluated"] >= 1
        assert m_stats["hypervolume"] >= bench["parent_hypervolume"] - 1e-9
        assert m_stats["pareto_front_size"] >= 1
        assert 0.0 <= m_stats["valid_3d_pass_rate"] <= 1.0
        assert set(m_stats["objective_ranges_on_front"]) == set(DEFAULT_PARETO_OBJECTIVES)

    # Synthetic sharp affinity-vs-permeability Pareto conflict benchmark (fast, pure Python/RDKit 2D)
    def _synth_bind(c: CompiledPeptide) -> float:
        polar_arom = sum(1 for m in c.monomers if m.base_aa in {"R", "K", "W", "Y", "F"} and not m.n_methyl)
        return min(1.0, 0.25 + 0.16 * polar_arom)

    def _synth_perm(c: CompiledPeptide) -> float:
        shield = sum(1 for m in c.monomers if m.n_methyl or m.stereo == "D" or m.nnaa_code in {"Cha", "Aib"})
        return min(1.0, 0.20 + 0.22 * shield)

    bench_fast = benchmark_pareto_mcts_vs_baselines(
        "cyclo(A-F-R-L-G-V)",
        eval_budget=20,
        max_depth=3,
        seed=42,
        batch_size=2,
        max_workers=1,
        permeability_mode="heuristic",
        objective_evaluators={"binding_score": _synth_bind, "chameleonic_3d_permeability_score": _synth_perm},
    )
    assert bench_fast["methods"]["pareto_ehvi_mcts"]["hypervolume"] > bench_fast["parent_hypervolume"]
    assert bench_fast["methods"]["pareto_ehvi_mcts"]["pareto_front_size"] >= 2


def test_zero_rdkit_fail_closed_and_heuristic_fallback_subprocess():
    """Verify zero-RDKit / zero-NumPy isolation: explicit 3D fails closed, auto falls back cleanly, --describe works."""
    script = """
import importlib.abc, json, subprocess, sys
from pathlib import Path

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'rdkit', 'numpy', 'scipy', 'prolif', 'openmm'}:
            raise ModuleNotFoundError(f'Blocked optional dependency: {fullname}')
        return None

sys.meta_path.insert(0, BlockOptional())

from peppilot.design.mcts_physics import run_pareto_mcts_macrocycle_optimization

# 1. Explicit chameleonic_3d MUST fail closed without RDKit
failed_closed = False
try:
    run_pareto_mcts_macrocycle_optimization('cyclo(A-F-R-L-G-V)', iterations=5, permeability_mode='chameleonic_3d')
except RuntimeError as exc:
    assert 'rdkit' in str(exc).lower()
    failed_closed = True
assert failed_closed, 'Expected RuntimeError when chameleonic_3d requested without RDKit'

# 2. permeability_mode='auto' falls back cleanly without fabricating 3D-PSA values
res = run_pareto_mcts_macrocycle_optimization(
    'cyclo(A-F-R-L-G-V)',
    max_depth=2,
    iterations=8,
    seed=42,
    permeability_mode='auto',
)
assert res['rdkit_available'] is False
assert res['permeability_fallback_used'] is True
assert res['permeability_source'] == 'heuristic_2d_fallback'
assert res['parent_physics_metrics']['3d_psa_open_A2'] is None
assert res['parent_physics_metrics']['delta_3d_psa_A2'] is None
assert res['pareto_front_size'] >= 1
assert res['hypervolume'] > 0.0
print('ZERO_RDKIT_PARETO_EHVI_OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Zero-RDKit Pareto-EHVI test failed: {proc.stderr}"
    assert "ZERO_RDKIT_PARETO_EHVI_OK" in proc.stdout

    # Also verify skill --describe works with RDKit blocked
    desc_script = """
import importlib.abc, runpy, sys
class BlockRDKit(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'rdkit', 'numpy', 'scipy'}:
            raise ModuleNotFoundError(f'Blocked: {fullname}')
        return None
sys.meta_path.insert(0, BlockRDKit())
sys.argv = ['run.py', '--describe']
runpy.run_path('skills/adapters/mcts-heuristic-explorer/scripts/run.py', run_name='__main__')
"""
    desc_proc = subprocess.run(
        [sys.executable, "-c", desc_script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert desc_proc.returncode == 0, desc_proc.stderr
    meta = json.loads(desc_proc.stdout)
    assert meta["version"] == "2.0.0"
    assert set(meta["optimization_modes"]) == set(SUPPORTED_OPTIMIZATION_MODES)
    assert set(meta["pareto_selection_policies"]) == set(SUPPORTED_PARETO_SELECTION_POLICIES)


def test_mcp_cli_skill_ecosystem_and_fail_closed_validation(tmp_path: Path):
    # 1. Ecosystem wrapper delegation
    eco_res = run_mcts_macrocycle_optimization(
        "cyclo(A-F-R-L-G-V)",
        max_depth=2,
        iterations=8,
        top_k=4,
        seed=7,
        optimization_mode="pareto_ehvi",
        pareto_selection_policy="ehvi",
        permeability_mode="heuristic",
    )
    assert eco_res["optimization_mode"] == "pareto_ehvi"
    assert eco_res["pareto_front_size"] >= 1
    assert len(eco_res["top_combinatorial_candidates"]) >= 1

    # 2. MCP server strict 29-tool invariant + pareto_ehvi call
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "mcp_ws")
    tools_resp = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert len(tools_resp["result"]["tools"]) == 29

    mcp_call = srv.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "peppilot_mcts_optimize",
                "arguments": {
                    "parent_notation": "cyclo(A-F-R-L-G-V)",
                    "optimization_mode": "pareto_ehvi",
                    "pareto_selection_policy": "ehvi",
                    "permeability_mode": "heuristic",
                    "max_depth": 2,
                    "iterations": 8,
                    "top_k": 4,
                    "seed": 7,
                },
            },
        }
    )
    assert mcp_call["result"]["isError"] is False
    mcp_payload = json.loads(mcp_call["result"]["content"][0]["text"])
    assert mcp_payload["optimization_mode"] == "pareto_ehvi"
    assert mcp_payload["hypervolume"] == eco_res["hypervolume"]

    # 3. Heavy-CLI skill execution in pareto_ehvi mode
    skill_script = REPO_ROOT / "skills" / "adapters" / "mcts-heuristic-explorer" / "scripts" / "run.py"
    skill_proc = subprocess.run(
        [sys.executable, str(skill_script)],
        input=json.dumps(
            {
                "notation": "cyclo(A-F-R-L-G-V)",
                "optimization_mode": "pareto_ehvi",
                "pareto_selection_policy": "pareto_ucb",
                "permeability_mode": "heuristic",
                "max_depth": 2,
                "iterations": 8,
                "top_k": 4,
                "seed": 7,
            }
        ),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    skill_out = json.loads(skill_proc.stdout)
    assert skill_out["optimization_mode"] == "pareto_ehvi"
    assert skill_out["pareto_selection_policy"] == "pareto_ucb"

    # 4. CLI `peppilot mcts --optimization-mode pareto_ehvi`
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "peppilot.cli",
            "mcts",
            "cyclo(A-F-R-L-G-V)",
            "--optimization-mode",
            "pareto_ehvi",
            "--permeability-mode",
            "heuristic",
            "--depth",
            "2",
            "--iterations",
            "8",
            "--seed",
            "7",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    cli_out = json.loads(cli_proc.stdout)
    assert cli_out["optimization_mode"] == "pareto_ehvi"
    assert cli_out["hypervolume"] == eco_res["hypervolume"]

    # 5. Fail-closed validation checks
    with pytest.raises(ValueError, match="Unsupported optimization_mode"):
        run_physics_mcts_macrocycle_optimization("cyclo(A-F-R-L-G-V)", optimization_mode="unknown_mode")
    with pytest.raises(ValueError, match="Unsupported pareto_selection_policy"):
        run_pareto_mcts_macrocycle_optimization("cyclo(A-F-R-L-G-V)", pareto_selection_policy="bad_policy")
    with pytest.raises(ValueError, match="Unsupported permeability_mode"):
        run_pareto_mcts_macrocycle_optimization("cyclo(A-F-R-L-G-V)", permeability_mode="magic")
    with pytest.raises(ValueError, match="reference_point length"):
        run_pareto_mcts_macrocycle_optimization("cyclo(A-F-R-L-G-V)", reference_point=[0.0, 0.0])
    with pytest.raises(ValueError, match="ehvi_weight must be >= 0"):
        run_pareto_mcts_macrocycle_optimization("cyclo(A-F-R-L-G-V)", ehvi_weight=-0.1)
    with pytest.raises(ValueError, match="No mutable non-anchor positions"):
        run_pareto_mcts_macrocycle_optimization("cyclo(A-F-L-G)", fixed_positions=[1, 2, 3, 4], permeability_mode="heuristic")
