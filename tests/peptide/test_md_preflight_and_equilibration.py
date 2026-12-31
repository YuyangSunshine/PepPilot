"""Deterministic tests for MD preflight checks and Chodera equilibration diagnostics."""
from __future__ import annotations

import ast
import csv
import math
import os
import random
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from peppilot.chemistry import (
    audit_all_provisional_bundles,
    audit_formal_charge_conservation,
    audit_pdb_disulfides,
    audit_terminal_caps,
    evaluate_forcefield_compatibility,
)
from peppilot.engines.errors import GUARDRAIL_CODES, ToolError, get_guardrail_action
from peppilot.jobs.contracts import artifact_reference, normalize
from peppilot.validators.suite import (
    VALIDATOR_REGISTRY,
    detect_timeseries_equilibration,
    md_stability_validator,
    md_topology_preflight_validator,
    resolve_validator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _atom(serial: int, name: str, res: str, ch: str, seq: int | str, xyz: tuple[float, float, float], elem: str, rec: str = "ATOM", icode: str = " ") -> str:
    af = f"{name:4s}" if len(name) == 4 else f" {name:<3s}"
    rf = f"{res:<4s}" if len(res) == 4 else f"{res:>3s} "
    sf = f"{seq:4d}" if isinstance(seq, int) else f"{seq:>4s}"
    return f"{rec:<6s}{serial:5d} {af} {rf}{ch:1s}{sf}{icode:1s}   {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{0.0:6.2f}          {elem:>2s}"


def _ssbond(serial: int, r1: str, c1: str, s1: int | str, r2: str, c2: str, s2: int | str) -> str:
    f1 = f"{s1:4d}" if isinstance(s1, int) else f"{s1:>4s}"
    f2 = f"{s2:4d}" if isinstance(s2, int) else f"{s2:>4s}"
    return f"SSBOND {serial:3d} {r1:>3s} {c1:1s} {f1}    {r2:>3s} {c2:1s} {f2} "


def _pdb(*lines: str) -> str:
    return "\n".join((*lines, "END"))


# ---------------------------------------------------------------------------
# 1. GUARDRAIL_CODES AST completeness (0 missing, 0 unused) & ToolError
# ---------------------------------------------------------------------------

def _extract_emitted_codes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    codes: set[str] = set()

    def _collect(expr: ast.AST | None) -> None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            codes.add(expr.value)
        elif isinstance(expr, ast.IfExp):
            _collect(expr.body)
            _collect(expr.orelse)
        elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "str":
            for arg in expr.args:
                if isinstance(arg, ast.BoolOp) and isinstance(arg.op, ast.Or):
                    for value in arg.values:
                        _collect(value)

    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "code":
            _collect(node.value)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "code":
                    _collect(v)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
            if node.func.id in {"_issue", "get_guardrail_action"}:
                _collect(node.args[0])
            elif node.func.id == "_record_failure" and len(node.args) >= 3:
                _collect(node.args[2])
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "code":
                    _collect(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "code":
            _collect(node.value)
    return codes


def test_guardrail_codes_ast_completeness_and_tool_error_envelope():
    files = [
        REPO_ROOT / "src/peppilot/chemistry/md_preflight.py",
        REPO_ROOT / "src/peppilot/validators/suite.py",
        REPO_ROOT / "src/peppilot/engines/errors.py",
    ]
    all_emitted: set[str] = set()
    for path in files:
        emitted = _extract_emitted_codes(path)
        all_emitted |= emitted
        missing = sorted(c for c in emitted if c not in GUARDRAIL_CODES)
        assert not missing, f"{path.name} emits unregistered guardrail codes: {missing}"

    unused = sorted(c for c in GUARDRAIL_CODES if c not in all_emitted)
    assert not unused, f"GUARDRAIL_CODES has unused entries: {unused}"
    assert get_guardrail_action("ok") == GUARDRAIL_CODES["ok"]
    assert get_guardrail_action("nonexistent_code", "fallback") == "fallback"

    legacy = ToolError("boom", error_type="timeout", retriable=True, backend="HTTP", retry_after_seconds=2.5)
    assert legacy.code == "" and legacy.next_action == ""
    assert legacy.to_envelope() == {
        "ok": False, "error_type": "timeout", "code": "", "message": "boom",
        "next_action": "", "retriable": True, "backend": "HTTP", "retry_after_seconds": 2.5,
    }

    guarded = ToolError("bad ff", error_type="invalid_input", retriable=False, backend="Preflight", code="ff_water_incompatible", next_action=get_guardrail_action("ff_water_incompatible"))
    env = guarded.to_envelope()
    assert env["ok"] is False and env["code"] == "ff_water_incompatible" and env["next_action"] == GUARDRAIL_CODES["ff_water_incompatible"]


# ---------------------------------------------------------------------------
# 2. Force-field / water / phospho / implicit / vacuum matrix
# ---------------------------------------------------------------------------

def test_forcefield_compatibility_matrix():
    assert evaluate_forcefield_compatibility("unknown_ff", water_model="opc")["code"] == "ff_unknown"
    assert evaluate_forcefield_compatibility("ff19SB", water_model="unknown_w")["code"] == "ff_water_unknown"
    assert evaluate_forcefield_compatibility("ff14SB", implicit_solvent="gb99")["code"] == "ff_implicit_model_unsupported"

    for water in ("tip3p", "spce"):
        r = evaluate_forcefield_compatibility("ff19SB", water_model=water)
        assert r["ok"] is False and r["verdict"] == "blocked" and r["code"] == "ff_water_incompatible" and r["openmm_xml"] == []

    r_opc = evaluate_forcefield_compatibility("ff19SB", water_model="opc")
    assert r_opc["ok"] is True and r_opc["verdict"] == "recommended" and r_opc["openmm_xml"] == ["amber/protein.ff19SB.xml", "amber/opc_standard.xml"]
    assert evaluate_forcefield_compatibility("ff19SB", water_model="tip4p-ew")["code"] == "ff_pairing_acceptable"

    r_p14 = evaluate_forcefield_compatibility("ff14SB", water_model="tip3p", has_phospho_ptm=True)
    assert r_p14["ok"] is False and r_p14["code"] == "ff_phospho_xml_incompatible" and "ff19SB" in r_p14["next_action"]
    r_p19 = evaluate_forcefield_compatibility("ff19SB", water_model="opc", has_phospho_ptm=True)
    assert r_p19["ok"] is True and "amber/phosaa19SB.xml" in r_p19["openmm_xml"]

    r_gb14 = evaluate_forcefield_compatibility("ff14SB", implicit_solvent="gbn2")
    assert r_gb14["ok"] is True and r_gb14["code"] == "ff_implicit_recommended_variant" and "ff14SBonlysc" in r_gb14["next_action"]
    r_onlysc = evaluate_forcefield_compatibility("ff14SBonlysc", implicit_solvent="gbneck2")
    assert r_onlysc["ok"] is True and r_onlysc["verdict"] == "recommended" and r_onlysc["openmm_xml"] == ["amber/protein.ff14SBonlysc.xml", "implicit/gbn2.xml"]

    for obs in ("ff99", "oldff/ff99", "ff96", "ff94"):
        assert evaluate_forcefield_compatibility(obs, water_model="tip3p")["code"] == "ff_obsolete"
    assert evaluate_forcefield_compatibility("ff19SB", water_model="opc", implicit_solvent="gbn2")["code"] == "ff_implicit_conflict"
    assert evaluate_forcefield_compatibility("ff19SB", for_production=True)["code"] == "vacuum_production_disallowed"
    assert evaluate_forcefield_compatibility("ff19SB", for_production=False)["ok"] is True


# ---------------------------------------------------------------------------
# 3. Disulfide preflight audit
# ---------------------------------------------------------------------------

def test_disulfide_preflight_rules_and_codex_p2_fixes():
    # Valid SSBOND (including hybrid-36 resseq)
    res_ok = audit_pdb_disulfides(_pdb(
        _ssbond(1, "CYX", "A", "A000", "CYX", "A", "A001"),
        _atom(1, "SG", "CYX", "A", "A000", (0, 0, 0), "S"),
        _atom(2, "SG", "CYX", "A", "A001", (2.03, 0, 0), "S"),
    ))
    assert res_ok["ok"] is True and res_ok["ssbond_pairs"][0]["distance_angstrom"] == pytest.approx(2.03, abs=1e-3)

    # Native SSBOND missing SG fails even with declared_pairs=None; form_bond=False overrides cleanly
    missing_sg = _pdb(_ssbond(1, "CYS", "A", 1, "CYS", "A", 2), _atom(1, "CA", "CYS", "A", 1, (0, 0, 0), "C"), _atom(2, "SG", "CYS", "A", 2, (2.0, 0, 0), "S"))
    r_msg = audit_pdb_disulfides(missing_sg)
    assert r_msg["ok"] is False and r_msg["code"] == "disulfide_sulfur_chemistry_error" and any("missing SG" in m for m in r_msg["chemistry_errors"])
    assert audit_pdb_disulfides(missing_sg, declared_pairs=[{"cys1": {"chain": "A", "resnum": 1}, "cys2": {"chain": "A", "resnum": 2}, "form_bond": False}])["ok"] is True

    # Native SSBOND missing residue / self-bond / conflicting partners
    assert audit_pdb_disulfides(_pdb(_ssbond(1, "CYX", "A", 1, "CYX", "A", 99), _atom(1, "SG", "CYX", "A", 1, (0, 0, 0), "S")))["code"] == "disulfide_site_not_found"
    assert audit_pdb_disulfides(_pdb(_ssbond(1, "CYX", "A", 1, "CYX", "A", 1), _atom(1, "SG", "CYX", "A", 1, (0, 0, 0), "S")))["code"] == "disulfide_plan_conflict"
    assert audit_pdb_disulfides(_pdb(
        _ssbond(1, "CYX", "A", 1, "CYX", "A", 2), _ssbond(2, "CYX", "A", 1, "CYX", "A", 3),
        _atom(1, "SG", "CYX", "A", 1, (0, 0, 0), "S"), _atom(2, "SG", "CYX", "A", 2, (2.03, 0, 0), "S"), _atom(3, "SG", "CYX", "A", 3, (0, 5, 0), "S"),
    ))["code"] == "disulfide_plan_conflict"

    # Unbonded < 2.5 A rejected; form_bond=False overrides cleanly
    close_pdb = _pdb(_atom(1, "SG", "CYS", "A", 1, (0, 0, 0), "S"), _atom(2, "SG", "CYS", "A", 2, (2.05, 0, 0), "S"))
    assert audit_pdb_disulfides(close_pdb)["code"] == "unbonded_disulfide_geometry"
    assert audit_pdb_disulfides(close_pdb, declared_pairs=[{"cys1": {"chain": "A", "resnum": 1}, "cys2": {"chain": "A", "resnum": 2}, "form_bond": False}])["ok"] is True

    # Suppressed native SSBOND rejected
    sup_pdb = _pdb(
        _ssbond(1, "CYX", "A", 1, "CYX", "A", 2),
        _atom(1, "SG", "CYX", "A", 1, (0, 0, 0), "S"), _atom(2, "SG", "CYX", "A", 2, (2.03, 0, 0), "S"),
        _atom(3, "SG", "CYS", "A", 5, (10, 0, 0), "S"), _atom(4, "SG", "CYS", "A", 8, (12.03, 0, 0), "S"),
    )
    r_sup = audit_pdb_disulfides(sup_pdb, declared_pairs=[{"cys1": {"chain": "A", "resnum": 5}, "cys2": {"chain": "A", "resnum": 8}, "form_bond": True}])
    assert r_sup["ok"] is False and any(e["code"] == "detected_disulfides_suppressed" for e in r_sup["errors"])

    # CYX with HG rejected; bonded CYM emits exactly ONE deduplicated error
    assert audit_pdb_disulfides(_pdb(_ssbond(1, "CYX", "A", 1, "CYX", "A", 2), _atom(1, "SG", "CYX", "A", 1, (0, 0, 0), "S"), _atom(2, "HG", "CYX", "A", 1, (0.9, 0.9, 0), "H"), _atom(3, "SG", "CYX", "A", 2, (2.03, 0, 0), "S")))["code"] == "disulfide_sulfur_chemistry_error"
    r_cym = audit_pdb_disulfides(
        _pdb(_atom(1, "SG", "CYM", "A", 1, (0, 0, 0), "S"), _atom(2, "SG", "CYX", "A", 2, (2.03, 0, 0), "S")),
        declared_pairs=[{"cys1": {"chain": "A", "resnum": 1}, "cys2": {"chain": "A", "resnum": 2}, "form_bond": True}],
    )
    assert r_cym["ok"] is False and len([e for e in r_cym["errors"] if e["code"] == "disulfide_sulfur_chemistry_error"]) == 1

    # Metal-bridged SG-SG pair excluded; missing str paths fail closed with FileNotFoundError
    r_zn = audit_pdb_disulfides(_pdb(_atom(1, "SG", "CYS", "A", 1, (0, 0, 0), "S"), _atom(2, "SG", "CYS", "A", 2, (2.2, 0, 0), "S"), _atom(3, "ZN", "ZN", "B", 101, (1.1, 2.0, 0), "ZN", rec="HETATM")))
    assert r_zn["ok"] is True and r_zn["close_unbonded_pairs"] == []
    with pytest.raises(FileNotFoundError):
        audit_pdb_disulfides("missing_structure.pdb")
    with pytest.raises(FileNotFoundError):
        audit_terminal_caps("HEADER_missing.pdb")


# ---------------------------------------------------------------------------
# 4. Terminal caps & formal charge conservation
# ---------------------------------------------------------------------------

def test_terminal_caps_and_charge_conservation():
    capped = _pdb(
        _atom(1, "CH3", "ACE", "A", 1, (0, 0, 0), "C"), _atom(2, "C", "ACE", "A", 1, (1.5, 0, 0), "C"), _atom(3, "O", "ACE", "A", 1, (2.0, 1.2, 0), "O"),
        _atom(4, "CA", "ALA", "A", 2, (3.0, 0, 0), "C"), _atom(5, "N", "NME", "A", 3, (4.5, 0, 0), "N"), _atom(6, "CH3", "NME", "A", 3, (5.9, 0, 0), "C"),
        _atom(7, "O", "TIP3", "A", 4, (9.0, 0, 0), "O", rec="HETATM"),
    )
    r_ok = audit_terminal_caps(capped, native_termini={"A": {"n_native": False, "c_native": False}})
    assert r_ok["ok"] is True and len(r_ok["caps_found"]) == 2
    r_nat = audit_terminal_caps(capped, native_termini={"A": {"n_native": True, "c_native": True}})
    assert r_nat["ok"] is False and len([e for e in r_nat["errors"] if e["code"] == "terminal_cap_on_native_terminus"]) == 2
    r_miss = audit_terminal_caps(_pdb(_atom(1, "C", "ACE", "A", 1, (0, 0, 0), "C"), _atom(2, "O", "ACE", "A", 1, (1.2, 0, 0), "O"), _atom(3, "CA", "ALA", "A", 2, (2.5, 0, 0), "C"), _atom(4, "N", "NME", "A", 3, (4.0, 0, 0), "N")))
    assert r_miss["ok"] is False and r_miss["code"] == "terminal_cap_missing_atoms" and len(r_miss["errors"]) == 2

    assert audit_formal_charge_conservation([0.5, -0.5, 0.00005], 0.0)["ok"] is True
    assert audit_formal_charge_conservation([0.5, -0.5, 0.0005], 0.0)["code"] == "charge_conservation_failed"
    for bad_q, bad_e in [([], 0.0), ([math.nan], 0.0), ([math.inf], 0.0), ([True], 1.0), ("0.0", 0.0), ([0.0], True)]:
        assert audit_formal_charge_conservation(bad_q, bad_e)["code"] == "charge_array_invalid"  # type: ignore[arg-type]

    bundles = audit_all_provisional_bundles()
    assert bundles["ok"] is True and bundles["bundle_count"] == 10 and len(bundles["passed_bundles"]) == 10


# ---------------------------------------------------------------------------
# 5. Chodera equilibration, md_stability & md_topology_preflight/1.0
# ---------------------------------------------------------------------------

def test_chodera_equilibration_and_1600_point_timing(monkeypatch: pytest.MonkeyPatch):
    for bad in ([], [1.0], [1.0, math.nan], [1.0, math.inf], "123"):
        with pytest.raises(ValueError):
            detect_timeseries_equilibration(bad, prefer_pymbar=False)  # type: ignore[arg-type]
    for bad_nskip in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            detect_timeseries_equilibration([1.0, 2.0, 3.0], nskip=bad_nskip, prefer_pymbar=False)  # type: ignore[arg-type]

    rng = random.Random(7)
    burn = [10.0 * math.exp(-i / 12.0) + rng.gauss(0.0, 0.08) for i in range(60)]
    stat = [rng.gauss(0.0, 0.08) for _ in range(180)]
    eq_burn = detect_timeseries_equilibration(burn + stat, prefer_pymbar=False)
    assert eq_burn["method"] == "chodera2016_ips_fallback" and eq_burn["t0_index"] > 0 and abs(eq_burn["equilibrated_mean"]) < 0.1

    rng_ar, x, ar = random.Random(42), 0.0, []
    for _ in range(250):
        x = 0.85 * x + rng_ar.gauss(0.0, 1.0)
        ar.append(x)
    eq_ar = detect_timeseries_equilibration(ar, prefer_pymbar=False)
    assert eq_ar["statistical_inefficiency_g"] > 1.5 and eq_ar["n_eff"] < len(ar)
    assert detect_timeseries_equilibration([(-1.0) ** i for i in range(120)], prefer_pymbar=False)["statistical_inefficiency_g"] == pytest.approx(1.0)
    assert 1.0 <= detect_timeseries_equilibration([random.Random(123).gauss(0, 1) for _ in range(200)], prefer_pymbar=False)["statistical_inefficiency_g"] < 1.6

    monotonic = [float(i) for i in range(1600)]
    t0 = time.perf_counter()
    r_np = detect_timeseries_equilibration(monotonic, prefer_pymbar=False)
    assert (time.perf_counter() - t0) < 1.0 and r_np["statistical_inefficiency_g"] >= 1.0 and r_np["n_eff"] > 0.0

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "numpy", None)
        t1 = time.perf_counter()
        r_py = detect_timeseries_equilibration(monotonic, prefer_pymbar=False)
        assert (time.perf_counter() - t1) < 1.0 and r_py["statistical_inefficiency_g"] >= 1.0 and r_py["n_eff"] > 0.0

    # Mocked pymbar raising ParameterError/RuntimeError or returning non-finite falls back cleanly on constant series
    fake_pymbar = ModuleType("pymbar")
    fake_pymbar.timeseries = SimpleNamespace(detect_equilibration=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sigma_AB^2 = 0")))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymbar", fake_pymbar)
    r_const = detect_timeseries_equilibration([1.5, 1.5, 1.5, 1.5], prefer_pymbar=True)
    assert r_const["method"] == "chodera2016_ips_fallback" and r_const["statistical_inefficiency_g"] == 1.0 and r_const["n_eff"] == 4.0
    fake_pymbar.timeseries = SimpleNamespace(detect_equilibration=lambda *a, **k: (0, math.nan, 0.0))  # type: ignore[attr-defined]
    r_nan_fb = detect_timeseries_equilibration([1.5, 1.5, 1.5, 1.5], prefer_pymbar=True)
    assert r_nan_fb["method"] == "chodera2016_ips_fallback" and r_nan_fb["n_eff"] == 4.0


def test_md_stability_validator_backward_compat_and_neff_gate(tmp_path: Path):
    rng = random.Random(99)
    fields = ["time_ns", "temperature_k", "potential_energy_kj_mol", "receptor_rmsd_angstrom", "ligand_pose_rmsd_angstrom"]
    for rep_idx in (1, 2):
        v = 1.5 + 0.05 * rep_idx
        with (tmp_path / f"rep{rep_idx}.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for idx in range(60):
                v = max(0.5, min(3.0, 0.92 * (v - 1.5) + 1.5 + rng.gauss(0.0, 0.08)))
                w.writerow({"time_ns": f"{idx * 0.1:.2f}", "temperature_k": "300.0", "potential_energy_kj_mol": f"{-10000.0 - idx * 0.1:.2f}", "receptor_rmsd_angstrom": "1.2", "ligand_pose_rmsd_angstrom": f"{v:.4f}"})

    ident = {"stage": "md_stability_test"}
    refs = [artifact_reference(tmp_path, f"rep{i}.csv", job_id="j1", identity=ident) for i in (1, 2)]
    base = {"candidates": {"c1": {"replica_summaries": ["rep1.csv", "rep2.csv"]}}, "min_passing_replicas": 2, "min_duration_ns": 1.0}

    res_legacy = md_stability_validator(base)(tmp_path, refs, ident)
    assert res_legacy["passed_candidates"] == ["c1"]
    rep0 = res_legacy["metrics"]["c1"]["replicas"][0]
    assert {"t0_index", "statistical_inefficiency_g", "n_eff", "equilibrated_mean_ligand_rmsd_A", "equilibrated_stderr_ligand_rmsd_A"}.issubset(rep0)
    assert "equilibration_passed" not in rep0
    res_strict = md_stability_validator({**base, "min_effective_samples": 100.0})(tmp_path, refs, ident)
    assert res_strict["passed_candidates"] == [] and len(res_strict["failed_candidates"]) == 1


def test_md_topology_preflight_validator_and_empty_check_rejection(tmp_path: Path):
    assert "md_topology_preflight/1.0" in VALIDATOR_REGISTRY
    pdb_text = _pdb(
        _ssbond(1, "CYX", "A", 1, "CYX", "A", 2),
        _atom(1, "CH3", "ACE", "A", 0, (-2, 0, 0), "C"), _atom(2, "C", "ACE", "A", 0, (-1, 0, 0), "C"), _atom(3, "O", "ACE", "A", 0, (-0.5, 1, 0), "O"),
        _atom(4, "SG", "CYX", "A", 1, (0, 0, 0), "S"), _atom(5, "SG", "CYX", "A", 2, (2.03, 0, 0), "S"),
    )
    (tmp_path / "complex.pdb").write_text(pdb_text, encoding="utf-8")
    ident = {"stage": "preflight_test"}
    refs = [artifact_reference(tmp_path, "complex.pdb", job_id="j_pre", identity=ident)]

    validator = resolve_validator({
        "name": "md_topology_preflight/1.0",
        "candidates": {
            "good": {
                "forcefield": {"protein_ff": "ff14SBonlysc", "implicit_solvent": "gbn2"},
                "pdb": "complex.pdb", "check_terminal_caps": True, "native_termini": {"A": {"n_native": False, "c_native": False}},
                "partial_charges": [0.25, -0.25, 0.5, -0.5], "expected_formal_charge": 0.0,
            },
            "bad": {"forcefield": {"protein_ff": "ff19SB", "water_model": "tip3p"}, "partial_charges": [0.1, 0.1], "expected_formal_charge": 0.0},
            "bad_ff_str": {"forcefield": "ff99", "partial_charges": [0.0], "expected_formal_charge": 0.0},
            "bad_ff_blank": {"forcefield": {"protein_ff": ""}, "partial_charges": [0.0], "expected_formal_charge": 0.0},
            "caps_no_pdb": {"check_terminal_caps": True, "partial_charges": [0.0], "expected_formal_charge": 0.0},
            "empty_pdb": {"pdb": "", "partial_charges": [0.0], "expected_formal_charge": 0.0},
            "bad_cutoff_type": {"pdb": "complex.pdb", "unbonded_cutoff_angstrom": None},
            "empty": {},
        },
    })
    assert validator is not None
    res = validator(tmp_path, refs, ident)
    assert res["validator_version"] == "md-topology-preflight/1.0" and res["passed_candidates"] == ["good"]
    assert res["metrics"]["good"]["checks_run"] == ["forcefield", "disulfides", "terminal_caps", "formal_charge"]
    failed = {e["candidate_id"]: e for e in res["failed_candidates"]}
    assert failed["bad"]["code"] == "ff_water_incompatible" and len(failed["bad"]["failures"]) == 2
    assert failed["bad_ff_str"]["code"] == "md_preflight_failed"
    assert failed["bad_ff_blank"]["code"] == "ff_unknown"
    assert failed["caps_no_pdb"]["reason"] == "terminal_caps_requires_pdb"
    assert failed["empty_pdb"]["code"] == "md_preflight_failed"
    assert failed["bad_cutoff_type"]["code"] == "md_preflight_failed"
    assert failed["empty"]["code"] == "md_preflight_failed" and failed["empty"]["reason"] == "no_preflight_checks_configured"

    norm = normalize(
        {"status": "ok"}, tool="md_preflight", task_id="t1", job_id="j_pre", identity=ident,
        method_version="1.0", root=tmp_path, artifacts=refs, candidates=["empty"],
        validator=md_topology_preflight_validator({"candidates": {"empty": {}}}),
    )
    assert norm["scientific_validation_status"] == "failed" and norm["deliverable"] is False and norm["successful_candidates"] == []

    # Tampered artifact SHA-256 fails closed
    (tmp_path / "complex.pdb").write_text(pdb_text + "\nREMARK tampered\n", encoding="utf-8")
    tampered = md_topology_preflight_validator({"candidates": {"good": {"pdb": "complex.pdb"}}})(tmp_path, refs, ident)
    assert tampered["passed_candidates"] == [] and tampered["failed_candidates"][0]["code"] == "md_preflight_failed"


# ---------------------------------------------------------------------------
# 6. Zero-RDKit / OpenMM / PyMBAR import isolation & skill --describe
# ---------------------------------------------------------------------------

def test_zero_optional_deps_import_and_skill_describe_isolation():
    script = textwrap.dedent("""
        import io, json, runpy, sys
        from contextlib import redirect_stdout
        from pathlib import Path

        BLOCKED = ("numpy", "rdkit", "openmm", "pymbar")
        class _Blocker:
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dependency: {fullname}")
                return None

        sys.meta_path.insert(0, _Blocker())
        import peppilot.chemistry
        import peppilot.chemistry.md_preflight
        import peppilot.engines.errors
        import peppilot.validators.suite

        run_py = Path(sys.argv[1])
        buf = io.StringIO()
        sys.argv = [str(run_py), "--describe"]
        with redirect_stdout(buf):
            runpy.run_path(str(run_py), run_name="__main__")
        payload = json.loads(buf.getvalue())
        assert payload["skill"] == "four-stage-physics-validator" and "md_topology_preflight/1.0" in payload["validators"]
        assert all(not any(k == b or k.startswith(b + ".") for k in sys.modules) for b in BLOCKED)
        print("ISOLATION_OK")
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script, str(REPO_ROOT / "skills/native/four-stage-physics-validator/scripts/run.py")],
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")},
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Isolation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ISOLATION_OK" in proc.stdout
