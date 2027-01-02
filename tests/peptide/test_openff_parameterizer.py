"""Unit & real-physics integration tests for Track #7 OpenFF/Interchange & QM/RESP sign-off."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.openff_parameterizer import (
    CHARGE_CONSERVATION_TOLERANCE_E,
    DEFAULT_OPENFF_FORCEFIELD,
    QM_RESP_BUNDLE_MODELS,
    detect_peptide_input_format,
    fit_multiconformer_two_stage_resp,
    minimize_openff_openmm_system,
    parameterize_peptide_with_openff,
    probe_openff_stack,
    promote_qm_resp_signoff_manifest,
    run_multiconformer_qm_resp_signoff,
    validate_qm_resp_signoff_manifest,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 1. Dependency-free / zero-RDKit fail-closed unit tests (always run in CI)
# ---------------------------------------------------------------------------
def test_probe_openff_stack_returns_booleans_and_versions():
    stack = probe_openff_stack()
    for key in (
        "rdkit",
        "numpy",
        "openff_toolkit",
        "openff_interchange",
        "openff_nagl",
        "openmm",
        "psi4",
        "antechamber",
        "resp",
    ):
        assert isinstance(stack[key], bool)
    assert isinstance(stack["versions"], dict)


def test_detect_peptide_input_format_distinguishes_smiles_vs_biln_helm():
    assert detect_peptide_input_format("ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)") == "notation"
    assert detect_peptide_input_format("cyclo(Nphe-Nleu-Sar-A-V-F)") == "notation"
    assert detect_peptide_input_format("PEPTIDE1{A.C.G.C.A}$PEPTIDE1,PEPTIDE1,2:R3-4:R3$$$") == "notation"
    assert detect_peptide_input_format("ac-G-C-A-R-A-C-G-nh2@BTA(2,6)") == "notation"
    # Chiral SMILES with hyphens or stereo brackets must NOT be misclassified as BILN
    assert detect_peptide_input_format("CC(=O)N[C@@H](C)C(=O)N") == "smiles"
    assert detect_peptide_input_format("C[C@H](N)C(=O)O") == "smiles"
    assert detect_peptide_input_format("CSCSC") == "smiles"


def test_parameterize_fails_closed_when_openff_absent_without_creating_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "peppilot.engines.openff_parameterizer.probe_openff_stack",
        lambda: {
            "rdkit": False,
            "numpy": False,
            "openff_toolkit": False,
            "openff_interchange": False,
            "openff_nagl": False,
            "openmm": False,
            "openmmforcefields": False,
            "psi4": False,
            "psi4_python": False,
            "antechamber": False,
            "resp": False,
            "parmchk2": False,
            "versions": {},
        },
    )
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ToolError) as exc_info:
        parameterize_peptide_with_openff("CSCSC", output_dir=out_dir)
    assert exc_info.value.error_type == "unavailable"
    assert getattr(exc_info.value, "code", "") == "openff_backend_unavailable"
    assert not out_dir.exists()


def test_parameterize_rejects_allow_provisional_false_and_invalid_args(tmp_path: Path):
    with pytest.raises(ToolError) as exc_info:
        parameterize_peptide_with_openff("CSCSC", output_dir=tmp_path, allow_provisional=False)
    assert getattr(exc_info.value, "code", "") == "qm_resp_signoff_incomplete"

    with pytest.raises(ToolError):
        parameterize_peptide_with_openff("", output_dir=tmp_path)
    with pytest.raises(ToolError):
        parameterize_peptide_with_openff("CSCSC", output_dir=tmp_path, charge_method="unsupported")
    with pytest.raises(ToolError):
        parameterize_peptide_with_openff("CSCSC", output_dir=tmp_path, export_formats=("invalid",))
    with pytest.raises(ToolError):
        parameterize_peptide_with_openff("CSCSC", output_dir=tmp_path, pH=float("nan"))


def test_minimize_fails_closed_when_openmm_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "peppilot.engines.openff_parameterizer.probe_openff_stack",
        lambda: {"openmm": False, "rdkit": False, "numpy": False},
    )
    with pytest.raises(ToolError) as exc_info:
        minimize_openff_openmm_system(tmp_path)
    assert exc_info.value.error_type == "unavailable"
    assert getattr(exc_info.value, "code", "") == "openff_backend_unavailable"


def test_qm_resp_signoff_fails_closed_when_psi4_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "peppilot.engines.qm_resp_signoff.probe_openff_stack",
        lambda: {"rdkit": True, "numpy": True, "psi4": False, "psi4_python": False},
    )
    out_dir = tmp_path / "qm_absent"
    with pytest.raises(ToolError) as exc_info:
        run_multiconformer_qm_resp_signoff("BTA_CYS2", output_dir=out_dir)
    assert exc_info.value.error_type == "unavailable"
    assert getattr(exc_info.value, "code", "") == "qm_resp_backend_unavailable"
    assert not out_dir.exists()


def test_qm_resp_signoff_rejects_single_conformer_or_unknown_bundle(tmp_path: Path):
    with pytest.raises(ToolError) as exc_info:
        run_multiconformer_qm_resp_signoff("BTA_CYS2", output_dir=tmp_path, conformer_count=1)
    assert getattr(exc_info.value, "code", "") == "qm_resp_signoff_incomplete"

    with pytest.raises(ToolError):
        run_multiconformer_qm_resp_signoff("UNKNOWN_BUNDLE", output_dir=tmp_path)


def test_all_eight_pr4_bundles_registered_in_qm_resp_models():
    from peppilot.chemistry.parameter_bundles import CROSSLINKER_PARAMETER_BUNDLES

    expected = {
        "RCM_S5_S5",
        "RCM_R8_S5",
        "DCA_CYS2",
        "BTA_CYS2",
        "HFB_CYS2",
        "DFB_CYS2",
        "BETA_BACKBONE",
        "PEPTOID_BACKBONE",
        "LACTAM_BRIDGE",
        "CUAAC_TRIAZOLE",
    }
    assert set(QM_RESP_BUNDLE_MODELS.keys()) == expected == set(CROSSLINKER_PARAMETER_BUNDLES.keys())


def test_validate_and_promote_qm_resp_signoff_manifest_strict_gates(tmp_path: Path):
    resp_file = tmp_path / "resp.json"
    scan_file = tmp_path / "scan.json"
    resp_bytes = b'{"charges": [0.2, -0.2]}\n'
    scan_bytes = b'{"barrier_kcal_mol": 2.4}\n'
    resp_file.write_bytes(resp_bytes)
    scan_file.write_bytes(scan_bytes)

    good_candidate = {
        "approved": False,
        "qm_method": "HF/6-31G*",
        "conformer_count": 2,
        "torsion_scan_verified": True,
        "partial_charge_sum_e": 0.00001,
        "expected_formal_charge_e": 0.0,
        "artifacts": {
            "resp.json": _sha256_bytes(resp_bytes),
            "scan.json": _sha256_bytes(scan_bytes),
        },
    }
    verdict = validate_qm_resp_signoff_manifest(good_candidate, root_dir=tmp_path)
    assert verdict["ok"] is True
    assert verdict["eligible_for_approval"] is True
    assert all(verdict["checks"].values())

    promoted = promote_qm_resp_signoff_manifest(good_candidate, root_dir=tmp_path, reviewer="unit-test")
    assert promoted["approved"] is True
    assert promoted["reviewed_by"] == "unit-test"
    assert validate_qm_resp_signoff_manifest(promoted, root_dir=tmp_path)["ok"] is True

    # Reject approved=True when conformer_count < 2
    bad_conf = dict(good_candidate, approved=True, conformer_count=1)
    bad_res = validate_qm_resp_signoff_manifest(bad_conf, root_dir=tmp_path)
    assert bad_res["ok"] is False
    assert bad_res["eligible_for_approval"] is False
    assert bad_res["code"] == "qm_resp_signoff_incomplete"

    # Reject promotion when charge conservation fails (> 1e-4 e)
    bad_charge = dict(good_candidate, partial_charge_sum_e=0.002)
    with pytest.raises(ToolError) as exc_q:
        promote_qm_resp_signoff_manifest(bad_charge, root_dir=tmp_path)
    assert getattr(exc_q.value, "code", "") == "qm_resp_signoff_incomplete"

    # Reject path traversal outside root_dir
    traversal = dict(good_candidate, artifacts={"../escape.json": _sha256_bytes(resp_bytes)})
    trav_res = validate_qm_resp_signoff_manifest(traversal, root_dir=tmp_path)
    assert trav_res["ok"] is False
    assert trav_res["code"] == "qm_resp_artifact_missing"

    # Reject tampered file (SHA-256 mismatch)
    resp_file.write_bytes(b'{"charges": [0.99, -0.99]}\n')
    tamper_res = validate_qm_resp_signoff_manifest(good_candidate, root_dir=tmp_path)
    assert tamper_res["ok"] is False
    assert tamper_res["code"] == "qm_resp_artifact_hash_mismatch"
    with pytest.raises(ToolError) as exc_t:
        promote_qm_resp_signoff_manifest(good_candidate, root_dir=tmp_path)
    assert getattr(exc_t.value, "code", "") == "qm_resp_artifact_hash_mismatch"


def test_multiconformer_two_stage_resp_recovers_exact_synthetic_charges():
    np = pytest.importorskip("numpy")

    # 3-atom synthetic symmetric model (A-B-A) with known ground-truth charges (+0.3, -0.6, +0.3)
    true_q = np.array([0.30, -0.60, 0.30], dtype=np.float64)
    atomic_nums = [1, 8, 1]
    coords_c1 = np.array([[-1.4, 1.1, 0.0], [0.0, 0.0, 0.0], [1.4, 1.1, 0.0]], dtype=np.float64)
    coords_c2 = np.array([[-1.3, 1.2, 0.1], [0.0, 0.0, 0.0], [1.3, 1.2, -0.1]], dtype=np.float64)

    rng = np.random.default_rng(42)
    grids = []
    esps = []
    for coords in (coords_c1, coords_c2):
        # Sample shell points >= 3.0 Bohr from all nuclei
        pts = rng.normal(size=(240, 3))
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 5.0
        dists = np.linalg.norm(pts[:, None, :] - coords[None, :, :], axis=2)
        v_exact = (1.0 / dists) @ true_q
        grids.append(pts)
        esps.append(v_exact)

    fit = fit_multiconformer_two_stage_resp(
        [coords_c1, coords_c2],
        grids,
        esps,
        atomic_nums,
        total_charge=0.0,
        equivalence_groups=[[0, 2]],
        restraint_stage1=1e-6,
        restraint_stage2=1e-6,
    )
    assert fit["charge_conservation_delta_e"] <= CHARGE_CONSERVATION_TOLERANCE_E
    assert fit["esp_rrms"] < 1e-3
    assert math.isclose(fit["charges_e"][0], fit["charges_e"][2], abs_tol=1e-6)
    assert abs(fit["charges_e"][1] - (-0.60)) < 0.01


def test_parameterize_charge_from_molecules_contract_via_lightweight_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify NAGL -> AM1-BCC fallback and charge_from_molecules wiring even without OpenFF installed."""
    pytest.importorskip("rdkit")

    recorded: dict[str, Any] = {}

    class FakeOffMol:
        def __init__(self, n_atoms: int):
            self.n_atoms = n_atoms
            self.total_charge = 0.0
            self.partial_charges = None
            self.n_conformers = 1
            self.conformers = [[(0.0, 0.0, float(i)) for i in range(n_atoms)]]

        @classmethod
        def from_rdkit(cls, rdmol: Any, allow_undefined_stereo: bool = False):
            return cls(rdmol.GetNumAtoms())

        def assign_partial_charges(self, partial_charge_method: str, **kwargs: Any):
            if "nagl" in partial_charge_method or partial_charge_method.endswith(".pt"):
                raise RuntimeError("simulated NAGL failure")
            vals = [0.1] * (self.n_atoms - 1)
            vals.append(-0.1 * (self.n_atoms - 1))
            self.partial_charges = vals

        def to_topology(self):
            return self

    class FakeInterchange:
        def __init__(self, charges: list[float]):
            self.collections = {"Electrostatics": types.SimpleNamespace(charges=charges)}
            self.positions = [(0.0, 0.0, float(i)) for i in range(len(charges))]

        @classmethod
        def from_smirnoff(cls, ff: Any, top: Any, charge_from_molecules: Any = None):
            recorded["charge_from_molecules"] = charge_from_molecules
            mol = charge_from_molecules[0]
            return cls(list(mol.partial_charges))

        def to_gro(self, path: Path):
            Path(path).write_text("stub gro\n", encoding="utf-8")

        def to_top(self, path: Path):
            Path(path).write_text("stub top\n", encoding="utf-8")

    fake_toolkit = types.ModuleType("openff.toolkit")
    fake_toolkit.ForceField = lambda name: name  # type: ignore[attr-defined]
    fake_toolkit.Molecule = FakeOffMol  # type: ignore[attr-defined]
    fake_nagl_mod = types.ModuleType("openff.toolkit.utils.nagl_wrapper")
    fake_nagl_mod.NAGLToolkitWrapper = lambda: object()  # type: ignore[attr-defined]
    fake_interchange = types.ModuleType("openff.interchange")
    fake_interchange.Interchange = FakeInterchange  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "openff", types.ModuleType("openff"))
    monkeypatch.setitem(sys.modules, "openff.toolkit", fake_toolkit)
    monkeypatch.setitem(sys.modules, "openff.toolkit.utils", types.ModuleType("openff.toolkit.utils"))
    monkeypatch.setitem(sys.modules, "openff.toolkit.utils.nagl_wrapper", fake_nagl_mod)
    monkeypatch.setitem(sys.modules, "openff.interchange", fake_interchange)
    monkeypatch.setattr(
        "peppilot.engines.openff_parameterizer.probe_openff_stack",
        lambda: {
            "rdkit": True,
            "numpy": False,
            "openff_toolkit": True,
            "openff_interchange": True,
            "openff_nagl": True,
            "openmm": False,
            "openmmforcefields": False,
            "psi4": False,
            "psi4_python": False,
            "antechamber": False,
            "resp": False,
            "parmchk2": False,
            "versions": {},
        },
    )

    res = parameterize_peptide_with_openff(
        "CSCSC",
        output_dir=tmp_path / "stub_out",
        charge_method="nagl",
        export_formats=("gromacs",),
    )
    assert res["approved"] is False
    assert res["charge_method_used"] == "am1bcc_fallback"
    assert abs(res["partial_charge_sum_e"]) <= CHARGE_CONSERVATION_TOLERANCE_E
    assert recorded["charge_from_molecules"] is not None
    assert len(recorded["charge_from_molecules"]) == 1
    assert "ligand.gro" in res["artifacts"]
    assert "ligand.top" in res["artifacts"]


def test_qm_resp_signoff_direct_import_has_no_circular_import():
    """Fresh Python process importing qm_resp_signoff directly must not hit circular ImportError."""
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from peppilot.engines.qm_resp_signoff import QM_RESP_BUNDLE_MODELS, run_multiconformer_qm_resp_signoff; "
            "assert len(QM_RESP_BUNDLE_MODELS) == 10",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_all_eight_qm_resp_bundle_models_resolve_rotatable_torsions_and_set_dihedral():
    Chem = pytest.importorskip("rdkit.Chem")
    AllChem = pytest.importorskip("rdkit.Chem.AllChem")
    rdMolTransforms = pytest.importorskip("rdkit.Chem.rdMolTransforms")
    from peppilot.engines.qm_resp_signoff import _find_torsion_quad

    for bundle_id, model in QM_RESP_BUNDLE_MODELS.items():
        base = Chem.MolFromSmiles(model["smiles"])
        assert base is not None, bundle_id
        mol_h = Chem.AddHs(base)
        quad = _find_torsion_quad(mol_h, model["torsion_smarts"])
        a, b, c, d = quad
        central_bond = mol_h.GetBondBetweenAtoms(b, c)
        assert central_bond is not None and not central_bond.IsInRing(), f"{bundle_id} central bond in ring"
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        assert AllChem.EmbedMolecule(mol_h, params) >= 0, bundle_id
        rdMolTransforms.SetDihedralDeg(mol_h.GetConformer(0), a, b, c, d, 60.0)
        measured = rdMolTransforms.GetDihedralDeg(mol_h.GetConformer(0), a, b, c, d)
        diff = abs(((measured - 60.0) + 180.0) % 360.0 - 180.0)
        assert diff < 1e-3, f"{bundle_id} SetDihedralDeg failed: {measured}"


def test_mks_connolly_esp_grid_enforces_per_shell_exclusion():
    np = pytest.importorskip("numpy")
    from peppilot.engines.qm_resp_signoff import (
        BOHR_PER_ANGSTROM,
        _BONDI_VDW_ANGSTROM,
        _generate_mks_esp_grid_bohr,
    )

    coords = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]], dtype=np.float64)
    atomic_nums = [6, 16]
    vdw = np.array([_BONDI_VDW_ANGSTROM[6], _BONDI_VDW_ANGSTROM[16]], dtype=np.float64)
    for scale in (1.4, 1.6, 1.8, 2.0):
        grid_a = _generate_mks_esp_grid_bohr(coords, atomic_nums, shells=(scale,)) / BOHR_PER_ANGSTROM
        dists = np.linalg.norm(grid_a[:, None, :] - coords[None, :, :], axis=2)
        assert np.all(dists >= scale * vdw[None, :] - 1e-4), f"buried interior point found on {scale}x shell"


def test_two_stage_resp_preserves_symmetry_for_non_ch2_ch3_hydrogens():
    """Vinylic =CH- hydrogens frozen in Stage 2 must stay symmetry-equivalent (RCM_S5_S5 regression)."""
    np = pytest.importorskip("numpy")
    Chem = pytest.importorskip("rdkit.Chem")
    AllChem = pytest.importorskip("rdkit.Chem.AllChem")
    from peppilot.engines.qm_resp_signoff import (
        BOHR_PER_ANGSTROM,
        _generate_mks_esp_grid_bohr,
        _identify_stage2_ch2_ch3_indices,
        _symmetry_equivalence_groups,
    )

    mol_h = Chem.AddHs(Chem.MolFromSmiles("CC/C=C/CC"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=2, params=params))
    assert len(cids) == 2

    atomic_nums = [int(a.GetAtomicNum()) for a in mol_h.GetAtoms()]
    eq_groups = _symmetry_equivalence_groups(mol_h)
    stage2_free = _identify_stage2_ch2_ch3_indices(mol_h)
    # Identify the two symmetric vinylic =CH- hydrogens (attached to sp2 C=C carbons, not in stage2_free)
    vinylic_h_groups = [
        g for g in eq_groups if atomic_nums[g[0]] == 1 and all(i not in stage2_free for i in g)
    ]
    assert vinylic_h_groups, "Expected symmetric vinylic =CH- hydrogen group in (E)-hex-3-ene"

    rng = np.random.default_rng(7)
    coords_list, grids_list, esps_list = [], [], []
    # Synthetic asymmetric ESP noise so Stage 1 would diverge unless equivalence is enforced
    base_q = np.zeros(len(atomic_nums), dtype=np.float64)
    for i, z in enumerate(atomic_nums):
        base_q[i] = -0.15 if z == 6 else 0.075
    base_q -= np.mean(base_q)
    for cid in cids:
        conf = mol_h.GetConformer(cid)
        c_a = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
                        for i in range(mol_h.GetNumAtoms())], dtype=np.float64)
        g_b = _generate_mks_esp_grid_bohr(c_a, atomic_nums, shells=(1.6,))
        c_b = c_a * BOHR_PER_ANGSTROM
        a_mat = 1.0 / np.linalg.norm(g_b[:, None, :] - c_b[None, :, :], axis=2)
        v = a_mat @ base_q + rng.normal(0.0, 0.002, size=g_b.shape[0])
        coords_list.append(c_b)
        grids_list.append(g_b)
        esps_list.append(v)

    fit = fit_multiconformer_two_stage_resp(
        coords_list,
        grids_list,
        esps_list,
        atomic_nums,
        total_charge=0.0,
        equivalence_groups=eq_groups,
        stage2_free_indices=stage2_free,
    )
    for grp in vinylic_h_groups:
        q_vals = [fit["charges_exact_e"][idx] for idx in grp]
        assert max(q_vals) - min(q_vals) < 1e-8, f"Vinylic H symmetry broken: {q_vals}"


def test_manifest_security_and_minimize_fail_closed_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. Windows drive-relative path and explicit charges_verified=False must fail closed
    f = tmp_path / "ok.json"
    f.write_bytes(b"{}\n")
    digest = _sha256_bytes(b"{}\n")
    base_manifest = {
        "approved": True,
        "qm_method": "HF/6-31G*",
        "conformer_count": 2,
        "torsion_scan_verified": True,
        "partial_charge_sum_e": 0.0,
        "expected_formal_charge_e": 0.0,
        "artifacts": {"ok.json": digest},
    }
    drive_res = validate_qm_resp_signoff_manifest(
        dict(base_manifest, artifacts={"C:ok.json": digest}), root_dir=tmp_path
    )
    assert drive_res["ok"] is False and drive_res["code"] == "qm_resp_artifact_missing"

    offline_bad = validate_qm_resp_signoff_manifest(
        dict(base_manifest, artifacts={"../escape.json": "not-hex"}), root_dir=None
    )
    assert offline_bad["ok"] is False

    explicit_false_q = validate_qm_resp_signoff_manifest(
        dict(base_manifest, charges_verified=False), root_dir=tmp_path
    )
    assert explicit_false_q["ok"] is False
    assert explicit_false_q["checks"]["charge_conservation_verified"] is False

    # 2. Symlink inside root_dir must be rejected when OS supports symlinks
    link_path = tmp_path / "link.json"
    try:
        link_path.symlink_to(f)
    except OSError:
        link_path = None
    if link_path is not None:
        sym_res = validate_qm_resp_signoff_manifest(
            dict(base_manifest, artifacts={"link.json": digest}), root_dir=tmp_path
        )
        assert sym_res["ok"] is False and sym_res["code"] == "qm_resp_artifact_missing"

    # 3. minimize_openff_openmm_system must fail closed when manifest omits SHA-256 hashes
    min_dir = tmp_path / "missing_hashes"
    min_dir.mkdir()
    for name in ("system.xml", "topology.pdb", "state.xml"):
        (min_dir / name).write_text("dummy", encoding="utf-8")
    (min_dir / "parameterization_manifest.json").write_text(
        json.dumps({"artifacts": {}}), encoding="utf-8"
    )
    monkeypatch.setattr(
        "peppilot.engines.openff_parameterizer.probe_openff_stack",
        lambda: {"openmm": True, "rdkit": False, "numpy": False},
    )
    with pytest.raises(ToolError) as exc_m:
        minimize_openff_openmm_system(min_dir, run_stage2_validator=False)
    assert getattr(exc_m.value, "code", "") == "qm_resp_artifact_missing"

    # 4. Degenerate torsion_grid_deg (duplicate angles mod 360) must be rejected before QM
    monkeypatch.setattr(
        "peppilot.engines.qm_resp_signoff.probe_openff_stack",
        lambda: {"rdkit": True, "numpy": True, "psi4": True, "psi4_python": True},
    )
    if probe_openff_stack()["rdkit"]:
        with pytest.raises(ToolError) as exc_g:
            run_multiconformer_qm_resp_signoff(
                "BTA_CYS2", output_dir=tmp_path / "bad_grid", torsion_grid_deg=[0.0, 360.0, 720.0, 0.0]
            )
        assert getattr(exc_g.value, "code", "") == "openff_invalid_input"


# ---------------------------------------------------------------------------
# 2. Real Linux OpenFF + OpenMM + Psi4 integration tests (auto-skipped if absent)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("label", "notation", "expected_bundle"),
    [
        ("rcm_s5_s5_stapled", "ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)", "RCM_S5_S5"),
        ("peptoid_macrocycle", "cyclo(Nphe-Nleu-Sar-A-V-F)", "PEPTOID_BACKBONE"),
    ],
)
def test_real_openff_interchange_and_openmm_minimization_noncanonical_peptides(
    tmp_path: Path,
    label: str,
    notation: str,
    expected_bundle: str,
):
    pytest.importorskip("rdkit")
    pytest.importorskip("openff.toolkit")
    pytest.importorskip("openff.interchange")
    pytest.importorskip("openmm")

    out_dir = tmp_path / label
    param = parameterize_peptide_with_openff(
        notation,
        output_dir=out_dir,
        forcefield=DEFAULT_OPENFF_FORCEFIELD,
        charge_method="nagl",
        export_formats=("openmm_xml", "gromacs"),
    )
    assert param["ok"] is True
    assert param["approved"] is False
    assert expected_bundle in param["inferred_parameter_bundles"]
    assert abs(param["partial_charge_sum_e"] - param["expected_formal_charge_e"]) <= CHARGE_CONSERVATION_TOLERANCE_E
    for fname in ("system.xml", "topology.pdb", "state.xml", "initial_conformer.sdf", "ligand.gro", "ligand.top"):
        assert (out_dir / fname).is_file()
        assert fname in param["artifacts"]

    minim = minimize_openff_openmm_system(out_dir, max_iterations=500, run_stage2_validator=True)
    assert minim["ok"] is True
    assert minim["nan_coordinate_count"] == 0
    assert minim["delta_energy_kj_mol"] < 0.0
    assert minim["stage2_conformer_geometry"]["passed"] is True


def test_real_psi4_multiconformer_qm_resp_signoff_bta_cys2(tmp_path: Path):
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    pytest.importorskip("psi4")

    out_dir = tmp_path / "bta_cys2_signoff"
    res = run_multiconformer_qm_resp_signoff(
        "BTA_CYS2",
        output_dir=out_dir,
        qm_method="HF/6-31G*",
        conformer_count=2,
        torsion_grid_deg=[0.0, 60.0, 120.0, 180.0, 240.0, 300.0],
        num_threads=2,
        promote_approved=False,
    )
    assert res["ok"] is True
    assert res["approved"] is False
    assert res["conformer_count"] == 2
    assert res["torsion_scan_verified"] is True
    assert res["charge_conservation_delta_e"] <= CHARGE_CONSERVATION_TOLERANCE_E
    assert res["signoff_validation"]["ok"] is True
    assert res["signoff_validation"]["eligible_for_approval"] is True
    assert res["signoff_validation"]["checks"]["artifacts_verified"] is True

    promoted = promote_qm_resp_signoff_manifest(res, root_dir=out_dir, reviewer="track7-ci")
    assert promoted["approved"] is True
    assert validate_qm_resp_signoff_manifest(promoted, root_dir=out_dir)["ok"] is True
