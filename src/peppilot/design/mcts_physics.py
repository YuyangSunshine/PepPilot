"""Physics-Rollout & Multi-Objective Pareto-Hypervolume (EHVI) MCTS for Macrocycle Optimization.

Implements Open Research Track #2 Phase 1 (PR #5) and Phase 2 (Multi-Objective Pareto-EHVI MCTS):
1. Pluggable scalar rollout evaluators (`optimization_mode="scalar"`, default):
   - `"heuristic"`      : fast bRo5 / N-Me / protease developability proxy (backward-compatible default)
   - `"rdkit_3d"`       : ETKDGv3 + MMFF94s 3D conformer strain, covalent/steric clash gate,
                          non-proline cis-amide omega torsion check & 3D intramolecular H-bond (IMHB) shielding
   - `"chameleonic_3d"` : dual-solvent water/CHCl3 3D-PSA chameleonicity & IMHB switching (PR #17)
   - `"pocket_docking"` : native `build_and_dock_pocket_macrocycle` pocket pose & ProLIF contact recall
   - `"cpmp"`           : native `predict_cyclic_peptide_permeability` (or custom callable), fail-closed if unconfigured
   - `"gp_surrogate"`   : censoring-aware Tobit-EI Gaussian Process (`_ScalarGP`) posterior mean & epistemic uncertainty
   - `"hybrid"`         : combines `rdkit_3d` with any configured `pocket_docking`, `cpmp`, and `gp_surrogate` channels
2. Multi-Objective Pareto-Hypervolume / EHVI MCTS (`optimization_mode="pareto_ehvi"` or
   `run_pareto_mcts_macrocycle_optimization`):
   - Jointly optimizes `(binding_score, chameleonic_3d_permeability_score, spps_cyclization_feasibility)`
     (or user-supplied custom objective callables) without collapsing trade-offs into a single weighted sum.
   - Fits independent per-objective censoring-aware `_ScalarGP` surrogates over historical + online
     evaluations and drives tree selection/expansion/backpropagation via exact analytical box-decomposition
     Expected Hypervolume Improvement (EHVI) and exact dominated hypervolume contribution.
3. Deterministic chemistry validity pruning (anchor lock, Pro/Hyp/peptoid N-Me guard, optional MW/charge bounds)
   and `chemical_hash` transposition caching.
4. Batched parallel child evaluation (`batch_size`, `max_workers`) with virtual loss and hash-derived
   deterministic conformer seeds so `max_workers=1` and `max_workers>1` produce bit-for-bit identical
   trees, Pareto fronts, and hypervolume trajectories.
5. Matched-budget benchmarks (`benchmark_mcts_vs_baselines` and `benchmark_pareto_mcts_vs_baselines`)
   comparing Pareto-EHVI MCTS, Scalarized MCTS, Random Search, and Greedy Hill-Climbing over identical
   unique candidate evaluation budgets.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..chemistry.notation import (
    BETA_AA_MONOMERS,
    PEPTOID_MONOMERS,
    CompiledPeptide,
    parse_notation,
)
from ..infra.world_model.base import ObjectiveSpec, ParameterSpec
from ..infra.world_model.gaussian_process import (
    _encode_candidate,
    _expected_improvement,
    _ScalarGP,
)
from .generators import (
    _rebuild_biln_with_replacement,
    detect_crosslink_anchors,
    score_macrocycle_developability,
)
from .pareto_ehvi import (
    crowding_distance,
    exact_hypervolume,
    exclusive_hypervolume_contributions,
    expected_hypervolume_improvement,
    hypervolume_improvement,
    is_dominated,
    non_dominated_box_decomposition,
    non_dominated_sort,
    pareto_front,
    pareto_front_indices,
    pareto_knee_index,
    qmc_expected_hypervolume_improvement,
)

SUPPORTED_ROLLOUT_MODES = ("heuristic", "rdkit_3d", "chameleonic_3d", "pocket_docking", "cpmp", "gp_surrogate", "hybrid")
SUPPORTED_SELECTION_POLICIES = ("puct", "ucb1")
SUPPORTED_OPTIMIZATION_MODES = ("scalar", "pareto_ehvi")
SUPPORTED_PARETO_SELECTION_POLICIES = ("ehvi", "pareto_ucb")
SUPPORTED_PERMEABILITY_MODES = ("chameleonic_3d", "rdkit_3d", "cpmp", "heuristic", "auto")
DEFAULT_PARETO_OBJECTIVES = (
    "binding_score",
    "chameleonic_3d_permeability_score",
    "spps_cyclization_feasibility",
)
DEFAULT_PARETO_REF_POINT = (0.0, 0.0, 0.0)


def _has_rdkit() -> bool:
    try:
        return importlib.util.find_spec("rdkit") is not None
    except ModuleNotFoundError:
        return False


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _deterministic_seed(base_seed: int, chemical_hash: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{chemical_hash}".encode()).hexdigest()
    return max(1, int(digest[:8], 16) % (2**31 - 1))


def _heuristic_reward(comp: CompiledPeptide) -> tuple[float, dict[str, Any]]:
    dev = score_macrocycle_developability(comp)
    reward = (
        0.55 * dev["macrocycle_permeability_index"]
        + 0.40 * dev["proteolytic_stability_index"]
        + 0.05 * max(0.0, 1.0 - abs(comp.total_charge) * 0.15)
    )
    return float(reward), dev


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _angle_deg(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    v1 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    v2 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
    n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _dihedral_deg(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    b0 = (p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2])
    b1 = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
    b2 = (p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2])
    b1_norm = math.sqrt(b1[0] ** 2 + b1[1] ** 2 + b1[2] ** 2)
    if b1_norm < 1e-8:
        return 180.0
    u1 = (b1[0] / b1_norm, b1[1] / b1_norm, b1[2] / b1_norm)
    dot01 = b0[0] * u1[0] + b0[1] * u1[1] + b0[2] * u1[2]
    dot21 = b2[0] * u1[0] + b2[1] * u1[1] + b2[2] * u1[2]
    v = (b0[0] - dot01 * u1[0], b0[1] - dot01 * u1[1], b0[2] - dot01 * u1[2])
    w = (b2[0] - dot21 * u1[0], b2[1] - dot21 * u1[1], b2[2] - dot21 * u1[2])
    x = v[0] * w[0] + v[1] * w[1] + v[2] * w[2]
    cross_u1_v = (
        u1[1] * v[2] - u1[2] * v[1],
        u1[2] * v[0] - u1[0] * v[2],
        u1[0] * v[1] - u1[1] * v[0],
    )
    y = cross_u1_v[0] * w[0] + cross_u1_v[1] * w[1] + cross_u1_v[2] * w[2]
    return math.degrees(math.atan2(y, x))


# ---------------------------------------------------------------------------
# 1. RDKit 3D Conformer Physics Evaluator (ETKDGv3 + MMFF94s + IMHB + Clash)
# ---------------------------------------------------------------------------
def evaluate_rdkit_3d_physics(
    compiled: CompiledPeptide,
    *,
    seed: int = 42,
    num_conformers: int = 4,
    max_iters: int = 250,
) -> dict[str, Any]:
    """Run ETKDGv3 + MMFF94s 3D conformer physics evaluation with IMHB, clash & omega checks."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdmolops

    dev_r, dev = _heuristic_reward(compiled)
    if not compiled.isomeric_smiles:
        raise ValueError("rdkit_3d rollout requires compiled isomeric_smiles (verify_rdkit=True).")

    mol = Chem.MolFromSmiles(compiled.isomeric_smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES for {compiled.canonical_biln}")

    mol_h = Chem.AddHs(mol)
    det_seed = _deterministic_seed(seed, compiled.chemical_hash)
    params = AllChem.ETKDGv3()
    params.randomSeed = det_seed
    params.useMacrocycleTorsions = True
    params.maxIterations = 350
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_conformers)), params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_conformers)), params=params))
    if not cids:
        return {
            "physics_reward": round(0.15 * dev_r, 5),
            "geometry_valid": False,
            "forcefield": "none",
            "energy_kcal_mol": None,
            "energy_per_heavy_kcal_mol": None,
            "min_nonbonded_heavy_angstrom": 0.0,
            "nonproline_cis_amides": 0,
            "imhb_count": 0,
            "imhb_shielding_ratio": 0.0,
            "radius_of_gyration_angstrom": None,
            "developability": dev,
            "failure_reason": "etkdg_embedding_failed",
        }

    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    ff_used = "MMFF94s"
    conf_energies: list[tuple[float, int]] = []
    for cid in cids:
        e_val = float("inf")
        if mmff_props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=int(max_iters))
                e_val = float(ff.CalcEnergy())
        if not math.isfinite(e_val):
            ff_used = "UFF"
            uff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if uff is not None:
                uff.Minimize(maxIts=int(max_iters))
                e_val = float(uff.CalcEnergy())
        conf_energies.append((e_val if math.isfinite(e_val) else 1e6, cid))

    conf_energies.sort(key=lambda item: item[0])
    heavy_indices = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    heavy_set = set(heavy_indices)

    # Precompute 1-2 and 1-3 heavy-atom exclusions once
    bonded_12_13: set[tuple[int, int]] = set()
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in heavy_set and j in heavy_set:
            bonded_12_13.add((min(i, j), max(i, j)))
    for idx in heavy_indices:
        nbrs = [nb.GetIdx() for nb in mol_h.GetAtomWithIdx(idx).GetNeighbors() if nb.GetIdx() in heavy_set]
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                bonded_12_13.add((min(nbrs[a_i], nbrs[b_i]), max(nbrs[a_i], nbrs[b_i])))

    amide_pat = Chem.MolFromSmarts("[#6:1]-[CX3:2](=[OX1])-[NX3;H1:3]-[#6:4]")
    amide_matches = list(mol_h.GetSubstructMatches(amide_pat)) if amide_pat is not None else []
    dist_mat = rdmolops.GetDistanceMatrix(mol_h)

    # Identify H-bond donors (N-H, O-H) and acceptors (O, N) for 3D IMHB shielding
    donors: list[tuple[int, int]] = []
    acceptors: list[int] = []
    for atom in mol_h.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum in {7, 8}:
            acceptors.append(atom.GetIdx())
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() == 1:
                    donors.append((atom.GetIdx(), nb.GetIdx()))

    def _inspect_conformer(cid: int, energy: float) -> dict[str, Any]:
        conf = mol_h.GetConformer(cid)
        pts = {i: (float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z)) for i in range(mol_h.GetNumAtoms())}

        min_bond, max_bond = 999.0, 0.0
        bad_bonds = 0
        for bond in mol_h.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if i in heavy_set and j in heavy_set:
                d = _dist3(pts[i], pts[j])
                min_bond = min(min_bond, d)
                max_bond = max(max_bond, d)
                if d < 0.90 or d > 2.35:
                    bad_bonds += 1

        min_nb = 999.0
        clashes = 0
        for a_i in range(len(heavy_indices)):
            u = heavy_indices[a_i]
            for b_i in range(a_i + 1, len(heavy_indices)):
                v = heavy_indices[b_i]
                if (min(u, v), max(u, v)) in bonded_12_13:
                    continue
                d = _dist3(pts[u], pts[v])
                min_nb = min(min_nb, d)
                if d < 1.85:
                    clashes += 1

        nonpro_cis = 0
        for ca1, c_idx, _o_idx, n_idx, ca2 in amide_matches:
            if mol_h.GetAtomWithIdx(n_idx).IsInRingSize(5):
                continue
            omega = abs(_dihedral_deg(pts[ca1], pts[c_idx], pts[n_idx], pts[ca2]))
            if omega < 90.0:
                nonpro_cis += 1

        # Count 3D intramolecular H-bonds (D-H...A with topological separation >= 3 bonds)
        shielded_donors: set[int] = set()
        imhb_pairs: set[tuple[int, int]] = set()
        for d_idx, h_idx in donors:
            for a_idx in acceptors:
                if a_idx == d_idx or dist_mat[d_idx][a_idx] < 3.0:
                    continue
                d_da = _dist3(pts[d_idx], pts[a_idx])
                if d_da > 3.30:
                    continue
                d_ha = _dist3(pts[h_idx], pts[a_idx])
                if d_ha > 2.50:
                    continue
                if _angle_deg(pts[d_idx], pts[h_idx], pts[a_idx]) >= 120.0:
                    shielded_donors.add(d_idx)
                    imhb_pairs.add((d_idx, a_idx))

        # Heavy-atom radius of gyration
        cx = sum(pts[i][0] for i in heavy_indices) / max(1, len(heavy_indices))
        cy = sum(pts[i][1] for i in heavy_indices) / max(1, len(heavy_indices))
        cz = sum(pts[i][2] for i in heavy_indices) / max(1, len(heavy_indices))
        rg = math.sqrt(
            sum((pts[i][0] - cx) ** 2 + (pts[i][1] - cy) ** 2 + (pts[i][2] - cz) ** 2 for i in heavy_indices)
            / max(1, len(heavy_indices))
        )

        geom_ok = (bad_bonds == 0) and (clashes == 0)
        e_per_heavy = energy / max(1, len(heavy_indices))
        strain_score = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, (e_per_heavy - 3.5) / 2.5))))
        cis_score = math.exp(-0.45 * nonpro_cis)
        unique_donor_atoms = {d for d, _ in donors}
        imhb_ratio = len(shielded_donors) / max(1, len(unique_donor_atoms))
        imhb_score = 0.55 * imhb_ratio + 0.45 * min(1.0, len(imhb_pairs) / 3.0)
        geom_score = 1.0 if geom_ok else max(0.0, 0.25 - 0.15 * (bad_bonds + clashes))

        raw_reward = (
            0.38 * dev_r
            + 0.24 * imhb_score
            + 0.16 * strain_score
            + 0.12 * cis_score
            + 0.10 * geom_score
        )
        if not geom_ok:
            raw_reward *= 0.35

        return {
            "physics_reward": round(_clamp01(raw_reward), 5),
            "geometry_valid": geom_ok,
            "forcefield": ff_used,
            "energy_kcal_mol": round(energy, 3),
            "energy_per_heavy_kcal_mol": round(e_per_heavy, 4),
            "min_covalent_bond_angstrom": round(min_bond, 4),
            "max_covalent_bond_angstrom": round(max_bond, 4),
            "min_nonbonded_heavy_angstrom": round(min_nb, 4),
            "steric_clashes": clashes,
            "nonproline_cis_amides": nonpro_cis,
            "imhb_count": len(imhb_pairs),
            "imhb_shielding_ratio": round(imhb_ratio, 4),
            "radius_of_gyration_angstrom": round(rg, 3),
            "developability": dev,
        }

    # Pick lowest-energy geometry-valid conformer if one exists, else lowest-energy conformer
    best_valid: dict[str, Any] | None = None
    best_any: dict[str, Any] | None = None
    for energy, cid in conf_energies:
        inspected = _inspect_conformer(cid, energy)
        if best_any is None:
            best_any = inspected
        if inspected["geometry_valid"]:
            best_valid = inspected
            break
    assert best_any is not None
    return best_valid or best_any


# ---------------------------------------------------------------------------
# 1b. Dual-Solvent 3D-PSA Chameleonicity Evaluator (Open Research Track #6)
# ---------------------------------------------------------------------------
def evaluate_chameleonic_3d_physics(
    compiled: CompiledPeptide,
    *,
    seed: int = 42,
    num_conformers: int = 4,
    energy_window_kcal: float = 5.0,
    backend: str = "rdkit_mmff_dielectric",
    apolar_solvent: str = "chcl3",
    include_hexane: bool = False,
    internal_threads: int = 1,
) -> dict[str, Any]:
    """Evaluate dual-solvent 3D-PSA chameleonicity (water vs CHCl3) + developability for a compiled peptide."""
    from ..chemistry.chameleonicity import compute_macrocycle_chameleonicity

    dev_r, dev = _heuristic_reward(compiled)
    if not compiled.isomeric_smiles:
        raise ValueError("chameleonic_3d rollout requires compiled isomeric_smiles (verify_rdkit=True).")

    det_seed = _deterministic_seed(seed, compiled.chemical_hash)
    n_conf = max(2, int(num_conformers))
    cham = compute_macrocycle_chameleonicity(
        compiled.isomeric_smiles,
        num_conformers=n_conf,
        energy_window_kcal=energy_window_kcal,
        random_seed=det_seed,
        backend=backend,
        apolar_solvent=apolar_solvent,
        include_hexane=include_hexane,
        _internal_threads=max(1, int(internal_threads)),
    )
    proxy = float(cham["physics_score"]["chameleonicity_proxy_score"])
    delta_psa = float(cham["delta_3d_psa_A2"])
    closed_psa = float(cham["3d_psa_closed_A2"])
    polar_frac_closed = float(cham.get("polar_sasa_fraction_closed", 0.25))
    amide_shielded = float(cham.get("effective_total_amide_shielded_fraction_closed", 0.5))
    f_delta = _clamp01(0.5 + 0.5 * math.tanh((delta_psa - 15.0) / 12.0))
    f_closed = _clamp01(0.5 + 0.5 * math.tanh((180.0 - closed_psa) / 45.0))
    f_pfrac = _clamp01(0.5 + 0.5 * math.tanh((0.24 - polar_frac_closed) / 0.06))
    chameleonic_reward = _clamp01(
        0.35 * proxy + 0.25 * f_pfrac + 0.15 * f_closed + 0.10 * f_delta + 0.05 * amide_shielded + 0.10 * dev_r
    )
    return {
        "chameleonic_reward": round(chameleonic_reward, 5),
        "chameleonicity_proxy_score": round(proxy, 5),
        "3d_psa_open_A2": cham["3d_psa_open_A2"],
        "3d_psa_closed_A2": cham["3d_psa_closed_A2"],
        "3d_psa_min_A2": cham["3d_psa_min_A2"],
        "psa_3d_span_A2": cham["psa_3d_span_A2"],
        "delta_3d_psa_A2": cham["delta_3d_psa_A2"],
        "polar_sasa_fraction_closed": cham["polar_sasa_fraction_closed"],
        "imhb_switch_count": cham["imhb_switch_count"],
        "imhb_switch_ratio": cham["imhb_switch_ratio"],
        "delta_imhb_mean": cham["delta_imhb_mean"],
        "exposed_amide_nh_closed_mean": cham["exposed_amide_nh_closed_mean"],
        "effective_total_amide_shielded_fraction_closed": cham["effective_total_amide_shielded_fraction_closed"],
        "radius_of_gyration_open_A": cham["radius_of_gyration_open_A"],
        "radius_of_gyration_closed_A": cham["radius_of_gyration_closed_A"],
        "hexane_3d_psa_A2": cham.get("hexane_3d_psa_A2"),
        "solvation_backend": cham["backend"],
        "num_conformers": n_conf,
        "developability": dev,
    }


# ---------------------------------------------------------------------------
# 2. Censoring-Aware Tobit-EI GP Surrogate Evaluator (`_ScalarGP`)
# ---------------------------------------------------------------------------
_GP_PARAM_SPECS = [
    ParameterSpec(name="charge", kind="continuous", low=-10.0, high=15.0),
    ParameterSpec(name="mean_hydro", kind="continuous", low=-4.5, high=4.5),
    ParameterSpec(name="perm_idx", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="stab_idx", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="tpsa_norm", kind="continuous", low=0.1, high=2.5),
    ParameterSpec(name="clogp", kind="continuous", low=-8.0, high=8.0),
]


def _embed_for_gp(compiled: CompiledPeptide, dev: dict[str, Any]) -> list[float]:
    rd = dev.get("rdkit_descriptors") or {}
    raw = {
        "charge": float(compiled.total_charge),
        "mean_hydro": float(dev.get("mean_hydropathy", 0.0)),
        "perm_idx": float(dev.get("macrocycle_permeability_index", 0.5)),
        "stab_idx": float(dev.get("proteolytic_stability_index", 0.5)),
        "tpsa_norm": float(rd.get("tpsa_A2", 250.0)) / 400.0,
        "clogp": float(rd.get("clogp", 0.0)),
    }
    return _encode_candidate(raw, _GP_PARAM_SPECS)


def _parse_metric_and_censor(raw_val: Any, explicit_flag: str | None) -> tuple[float, str | None]:
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if s.startswith(">="):
            return float(s[2:].strip()), explicit_flag or "right"
        if s.startswith(">"):
            return float(s[1:].strip()), explicit_flag or "right"
        if s.startswith("<="):
            return float(s[2:].strip()), explicit_flag or "left"
        if s.startswith("<"):
            return float(s[1:].strip()), explicit_flag or "left"
        return float(s), explicit_flag
    return float(raw_val), explicit_flag


class _TobitGPSurrogate:
    """Fits per-objective heteroscedastic censoring-aware `_ScalarGP` over historical assays."""

    def __init__(
        self,
        history_records: list[dict[str, Any]],
        objectives: list[dict[str, Any]] | None,
        *,
        pH: float = 7.4,
    ) -> None:
        if not history_records:
            raise ValueError("gp_surrogate rollout requires non-empty history_records.")

        valid_hist: list[dict[str, Any]] = []
        inferred_metrics: list[str] = []
        for row in history_records:
            if str(row.get("qc_status", "valid")) != "valid":
                continue
            not_str = row.get("notation")
            if not not_str:
                continue
            comp_h = parse_notation(str(not_str), pH=pH, verify_rdkit=True)
            dev_h = score_macrocycle_developability(comp_h)
            raw_metrics = row.get("objectives") or row.get("metrics") or {}
            censor_map = dict(row.get("censoring") or {})
            parsed_m: dict[str, float] = {}
            parsed_c: dict[str, str | None] = {}
            for k, v in raw_metrics.items():
                mk = str(k)
                val_f, c_flag = _parse_metric_and_censor(v, censor_map.get(mk))
                parsed_m[mk] = val_f
                if c_flag:
                    parsed_c[mk] = c_flag
                if mk not in inferred_metrics:
                    inferred_metrics.append(mk)
            valid_hist.append({"vec": _embed_for_gp(comp_h, dev_h), "metrics": parsed_m, "censoring": parsed_c})

        if not valid_hist:
            raise ValueError("gp_surrogate rollout found zero valid history_records after QC filtering.")

        if objectives:
            self.obj_specs = [
                ObjectiveSpec(
                    metric=str(o.get("metric") or o["name"]),
                    direction=str(o.get("direction", "maximize")),
                    weight=float(o.get("weight", 1.0)),
                )
                for o in objectives
            ]
        else:
            self.obj_specs = [ObjectiveSpec(metric=m, direction="maximize", weight=1.0) for m in inferred_metrics]

        if not self.obj_specs:
            raise ValueError("gp_surrogate rollout could not infer any objective metrics from history_records.")

        self.models: dict[str, tuple[_ScalarGP, float, float, float]] = {}
        self.censored_count = 0
        for obj in self.obj_specs:
            xs: list[list[float]] = []
            ys: list[float] = []
            extra_vars: list[float] = []
            sign = 1.0 if obj.direction == "maximize" else -1.0
            raw_vals = [h["metrics"][obj.metric] for h in valid_hist if obj.metric in h["metrics"]]
            if not raw_vals:
                continue
            spread = max(0.5, (max(raw_vals) - min(raw_vals)) if len(raw_vals) >= 2 else 1.0)
            for h in valid_hist:
                if obj.metric not in h["metrics"]:
                    continue
                y_val = sign * h["metrics"][obj.metric]
                c_flag = h["censoring"].get(obj.metric)
                if c_flag == "right":
                    y_val += 0.35 * spread if obj.direction == "maximize" else -0.35 * spread
                    extra_vars.append(0.20)
                    self.censored_count += 1
                elif c_flag == "left":
                    y_val += -0.35 * spread if obj.direction == "maximize" else 0.35 * spread
                    extra_vars.append(0.20)
                    self.censored_count += 1
                else:
                    extra_vars.append(0.0)
                xs.append(h["vec"])
                ys.append(y_val)
            if xs:
                sgp = _ScalarGP(lengthscale=0.45, noise=0.04)
                sgp.fit(xs, ys, extra_vars=extra_vars)
                self.models[obj.metric] = (sgp, max(ys), sgp.y_mean, max(sgp.y_std, 1e-6))

        if not self.models:
            raise ValueError("gp_surrogate rollout failed to fit any GP objective model.")
        self.history_count = len(valid_hist)

    def predict(self, compiled: CompiledPeptide, dev: dict[str, Any], *, beta_ucb: float = 0.25) -> dict[str, Any]:
        vec = _embed_for_gp(compiled, dev)
        total_w = sum(max(1e-6, o.weight) for o in self.obj_specs if o.metric in self.models)
        mean_norm_sum = 0.0
        std_norm_sum = 0.0
        ei_norm_sum = 0.0
        per_obj: dict[str, Any] = {}

        for o in self.obj_specs:
            if o.metric not in self.models:
                continue
            sgp, best_signed_y, y_mean, y_std = self.models[o.metric]
            mu_signed, std = sgp.predict(vec)
            sign = 1.0 if o.direction == "maximize" else -1.0
            ei = _expected_improvement(mu_signed, std, best_signed_y, xi=0.01)
            z_mu = (mu_signed - y_mean) / y_std
            z_std = std / y_std
            z_ei = ei / y_std
            w_norm = max(1e-6, o.weight) / total_w
            mean_norm_sum += w_norm * (1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z_mu)))))
            std_norm_sum += w_norm * min(1.0, z_std)
            ei_norm_sum += w_norm * min(1.0, z_ei)
            per_obj[o.metric] = {
                "posterior_mean": round(sign * mu_signed, 4),
                "posterior_std": round(std, 4),
                "expected_improvement": round(ei, 5),
            }

        gp_reward = _clamp01(0.65 * mean_norm_sum + 0.20 * ei_norm_sum + beta_ucb * std_norm_sum)
        return {
            "gp_reward": round(gp_reward, 5),
            "gp_mean_norm": round(mean_norm_sum, 5),
            "gp_uncertainty_norm": round(std_norm_sum, 5),
            "gp_ei_norm": round(ei_norm_sum, 5),
            "per_objective": per_obj,
        }


# ---------------------------------------------------------------------------
# 3. Pocket Docking & CPMP Rollout Adapters
# ---------------------------------------------------------------------------
def _evaluate_pocket_docking(
    compiled: CompiledPeptide,
    *,
    receptor_path: str | Path,
    target_interactions_json: str | Path | None,
    output_dir: Path,
    optimize_pose: bool,
    seed: int,
    pocket_docking_evaluator: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from . import pocket_docking as pd_mod

    dev_r, dev = _heuristic_reward(compiled)
    cand_dir = output_dir / compiled.chemical_hash[:12]
    det_seed = _deterministic_seed(seed, compiled.chemical_hash)
    dock_fn = pocket_docking_evaluator or pd_mod.build_and_dock_pocket_macrocycle
    try:
        dock = dock_fn(
            notation_or_sequence=compiled.canonical_biln,
            receptor_path=receptor_path,
            output_dir=cand_dir,
            target_interactions_json=target_interactions_json,
            candidate_name=f"cand_{compiled.chemical_hash[:10]}",
            optimize_pose=optimize_pose,
            seed=det_seed,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"rollout_mode='pocket_docking' requires optional dependency `{exc.name}` "
            "(install with `pip install 'peppilot[peptide]'`)."
        ) from exc
    static_norm = _clamp01(float(dock["estimated_local_static_score_max40"]) / 40.0)
    clashes = int(dock["vdw_clashing_pairs_charged"])
    clash_norm = 1.0 if clashes == 0 else max(0.0, 1.0 - 0.25 * clashes)
    geom_ok = bool(dock["intramolecular_geometry_ok"])
    reward = 0.55 * static_norm + 0.25 * clash_norm + 0.20 * dev_r
    if not geom_ok:
        reward *= 0.45
    return {
        "docking_reward": round(_clamp01(reward), 5),
        "estimated_local_static_score_max40": dock["estimated_local_static_score_max40"],
        "prolif_interaction_recall": dock["prolif_interaction_recall"],
        "vdw_clashing_pairs_charged": clashes,
        "cis_amides": dock["cis_amides"],
        "intramolecular_geometry_ok": geom_ok,
        "mae_path": dock["mae_path"],
        "sdf_path": dock["sdf_path"],
        "developability": dev,
    }


def _parse_cpmp_log_papp(payload: dict[str, Any]) -> float:
    for key in ("log_papp", "PAMPA", "pampa", "Caco2", "caco2", "RRCK", "rrck", "MDCK", "mdck"):
        if key in payload and payload[key] not in (None, ""):
            return float(payload[key])
    # Fallback: first numeric value in row
    for val in payload.values():
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    raise ValueError(f"CPMP response contained no numeric permeability value: {payload}")


def _evaluate_cpmp(
    compiled: CompiledPeptide,
    *,
    cpmp_root: str,
    output_dir: Path,
    cpmp_evaluator: Callable[[str], float | dict[str, Any]] | None,
) -> dict[str, Any]:
    dev_r, dev = _heuristic_reward(compiled)
    if not compiled.isomeric_smiles:
        raise ValueError("cpmp rollout requires RDKit isomeric_smiles (verify_rdkit=True).")

    if cpmp_evaluator is not None:
        raw_out = cpmp_evaluator(compiled.isomeric_smiles)
        log_papp = float(raw_out) if isinstance(raw_out, (int, float)) else _parse_cpmp_log_papp(dict(raw_out))
        source = "custom_cpmp_evaluator"
    else:
        from ..engines.peptide_permeability import predict_cyclic_peptide_permeability

        cand_dir = output_dir / compiled.chemical_hash[:12]
        raw_json = predict_cyclic_peptide_permeability(
            [compiled.isomeric_smiles],
            output_dir=str(cand_dir),
            cpmp_root=cpmp_root,
        )
        parsed = json.loads(raw_json)
        preds = parsed.get("predictions") or []
        if not preds:
            raise RuntimeError("CPMP returned empty predictions list.")
        log_papp = _parse_cpmp_log_papp(preds[0])
        source = "peppilot.engines.peptide_permeability.CPMP"

    # Typical cyclic-peptide log P_app spans -8.0 (impermeable) to -4.0 (high passive permeability)
    cpmp_norm = _clamp01((log_papp + 8.0) / 4.0)
    reward = _clamp01(0.65 * cpmp_norm + 0.35 * dev_r)
    return {
        "cpmp_reward": round(reward, 5),
        "predicted_log_papp": round(log_papp, 4),
        "cpmp_permeability_norm": round(cpmp_norm, 5),
        "cpmp_source": source,
        "developability": dev,
    }


# ---------------------------------------------------------------------------
# 4. MCTS Tree Node & Candidate Proposal / Chemistry Validity Pruning
# ---------------------------------------------------------------------------
@dataclass
class _PhysicsMCTSNode:
    biln: str
    chemical_hash: str
    depth: int
    edits: tuple[str, ...] = ()
    parent: _PhysicsMCTSNode | None = None
    prior: float = 1.0
    gp_uncertainty: float = 0.0
    visits: int = 0
    total_reward: float = 0.0
    virtual_visits: int = 0
    virtual_loss_sum: float = 0.0
    children: list[_PhysicsMCTSNode] = field(default_factory=list)
    expanded: bool = False

    def score(
        self,
        *,
        policy: str = "puct",
        exploration_c: float = 1.2,
        gp_uncertainty_weight: float = 0.15,
    ) -> float:
        eff_visits = self.visits + self.virtual_visits
        p_visits = max(1, (self.parent.visits + self.parent.virtual_visits) if self.parent else 1)
        if policy == "puct":
            if eff_visits > 0:
                q_val = (self.total_reward - self.virtual_loss_sum) / eff_visits
            else:
                # Parent-anchored First-Play Urgency (FPU) prevents starving unvisited siblings at high reward
                p_q = (self.parent.total_reward / self.parent.visits) if (self.parent and self.parent.visits > 0) else 0.5
                q_val = max(0.0, p_q - 0.02)
            u_val = exploration_c * self.prior * (math.sqrt(p_visits) / (1.0 + eff_visits))
            return q_val + u_val + gp_uncertainty_weight * self.gp_uncertainty
        # Classic UCB1 with virtual-loss & GP-uncertainty awareness
        if eff_visits == 0:
            return float("inf")
        q_val = (self.total_reward - self.virtual_loss_sum) / eff_visits
        u_val = exploration_c * math.sqrt(math.log(max(2, p_visits)) / eff_visits)
        return q_val + u_val + gp_uncertainty_weight * self.gp_uncertainty

    def is_exhausted(self, max_depth: int) -> bool:
        if self.depth >= max_depth:
            return (self.visits + self.virtual_visits) > 0
        if not self.expanded:
            return False
        if not self.children:
            return True
        return all(c.is_exhausted(max_depth) for c in self.children)


def _propose_valid_neighbors(
    comp: CompiledPeptide,
    *,
    mutable_pos: list[int],
    rng: random.Random,
    k_branch: int,
    pH: float,
    max_mw: float | None,
    max_abs_charge: int | None,
) -> tuple[list[tuple[CompiledPeptide, str]], int]:
    """Deterministically propose anchor-protected, chemistry-validated single-step mutations."""
    positions = list(mutable_pos)
    rng.shuffle(positions)
    proposals: list[tuple[CompiledPeptide, str]] = []
    seen_hashes: set[str] = {comp.chemical_hash}
    pruned = 0

    for pos in positions:
        if len(proposals) >= k_branch:
            break
        m = comp.monomers[pos - 1]
        choices: list[str] = []
        # Deterministic guard: never propose N-Me on Pro/Hyp/already N-Me
        if not m.n_methyl and m.base_aa != "P" and m.nnaa_code != "Hyp" and m.nnaa_code not in PEPTOID_MONOMERS:
            choices.append("me" + m.raw)
        if m.stereo == "L" and m.base_aa != "G" and m.nnaa_code is None:
            choices.append(("me" if m.n_methyl else "") + "d" + m.base_aa)
        if m.base_aa in {"A", "G", "S"} and m.nnaa_code is None:
            choices.append("Aib")
        elif m.base_aa == "F" and m.nnaa_code is None:
            choices.append("Cha")
        elif m.base_aa == "W" and m.nnaa_code is None:
            choices.append("Nal")
        elif m.base_aa == "K" and m.nnaa_code is None:
            choices.append("Orn")
        elif m.base_aa == "M" and m.nnaa_code is None:
            choices.append("Nle")
        else:
            choices.append(rng.choice(["L", "V", "F", "A", "Y"]))

        if not choices:
            pruned += 1
            continue
        chosen_tok = rng.choice(choices)
        if chosen_tok == m.raw:
            pruned += 1
            continue
        try:
            new_biln = _rebuild_biln_with_replacement(comp, {pos: chosen_tok})
            c_try = parse_notation(new_biln, pH=pH, verify_rdkit=True)
        except ValueError:
            pruned += 1
            continue

        if c_try.chemical_hash in seen_hashes:
            pruned += 1
            continue
        if max_mw is not None and c_try.exact_mass is not None and c_try.exact_mass > max_mw:
            pruned += 1
            continue
        if max_abs_charge is not None and abs(c_try.total_charge) > max_abs_charge:
            pruned += 1
            continue

        seen_hashes.add(c_try.chemical_hash)
        proposals.append((c_try, f"{m.raw}{pos}->{chosen_tok}"))

    return proposals, pruned


def _compute_sibling_priors(
    siblings: list[CompiledPeptide],
    *,
    gp_surrogate: _TobitGPSurrogate | None,
    gp_uncertainty_weight: float,
) -> list[tuple[float, float]]:
    """Compute softmax PUCT priors & GP uncertainty estimates for newly expanded siblings."""
    if not siblings:
        return []
    logits: list[float] = []
    uncertainties: list[float] = []
    for comp in siblings:
        h_r, dev = _heuristic_reward(comp)
        u_val = 0.0
        if gp_surrogate is not None:
            gp_out = gp_surrogate.predict(comp, dev, beta_ucb=gp_uncertainty_weight)
            logit = 0.45 * h_r + 0.55 * (gp_out["gp_mean_norm"] + 0.5 * gp_out["gp_ei_norm"])
            u_val = gp_out["gp_uncertainty_norm"]
        else:
            logit = h_r
        logits.append(logit * 4.0)
        uncertainties.append(u_val)

    max_l = max(logits)
    exps = [math.exp(v - max_l) for v in logits]
    denom = sum(exps) or 1.0
    return [(e / denom, u) for e, u in zip(exps, uncertainties)]


# ---------------------------------------------------------------------------
# 5. Main Physics-Rollout MCTS Engine
# ---------------------------------------------------------------------------
def run_physics_mcts_macrocycle_optimization(
    parent_notation: str,
    *,
    max_depth: int = 3,
    iterations: int = 45,
    top_k: int = 8,
    pH: float = 7.4,
    fixed_positions: list[int] | None = None,
    seed: int = 42,
    rollout_mode: str = "heuristic",
    selection_policy: str = "ucb1",
    optimization_mode: str = "scalar",
    pareto_selection_policy: str = "ehvi",
    permeability_mode: str = "chameleonic_3d",
    reference_point: Sequence[float] | None = None,
    ehvi_weight: float = 0.65,
    objective_evaluators: dict[str, Callable[..., Any]] | None = None,
    exploration_c: float = 1.2,
    branch_factor: int = 5,
    batch_size: int = 1,
    max_workers: int = 1,
    virtual_loss: float = 0.25,
    num_conformers: int = 4,
    receptor_path: str | Path | None = None,
    target_interactions_json: str | Path | None = None,
    pocket_docking_optimize_pose: bool = True,
    pocket_docking_output_dir: str | Path | None = None,
    pocket_docking_evaluator: Callable[..., dict[str, Any]] | None = None,
    cpmp_root: str = "",
    cpmp_evaluator: Callable[[str], float | dict[str, Any]] | None = None,
    history_records: list[dict[str, Any]] | None = None,
    objectives: list[dict[str, Any]] | None = None,
    gp_uncertainty_weight: float = 0.15,
    max_mw: float | None = None,
    max_abs_charge: int | None = None,
) -> dict[str, Any]:
    """Run PUCT/UCB1 Physics-Rollout MCTS or Multi-Objective Pareto-Hypervolume (EHVI) MCTS."""
    opt_mode = optimization_mode.strip().lower()
    if opt_mode not in SUPPORTED_OPTIMIZATION_MODES:
        raise ValueError(
            f"Unsupported optimization_mode {optimization_mode!r}. Supported: {SUPPORTED_OPTIMIZATION_MODES}"
        )
    if opt_mode == "pareto_ehvi":
        return run_pareto_mcts_macrocycle_optimization(
            parent_notation,
            max_depth=max_depth,
            iterations=iterations,
            top_k=top_k,
            pH=pH,
            fixed_positions=fixed_positions,
            seed=seed,
            pareto_selection_policy=pareto_selection_policy,
            permeability_mode=permeability_mode,
            reference_point=reference_point,
            ehvi_weight=ehvi_weight,
            objective_evaluators=objective_evaluators,
            exploration_c=exploration_c,
            branch_factor=branch_factor,
            batch_size=batch_size,
            max_workers=max_workers,
            virtual_loss=virtual_loss,
            num_conformers=num_conformers,
            receptor_path=receptor_path,
            target_interactions_json=target_interactions_json,
            pocket_docking_optimize_pose=pocket_docking_optimize_pose,
            pocket_docking_output_dir=pocket_docking_output_dir,
            pocket_docking_evaluator=pocket_docking_evaluator,
            cpmp_root=cpmp_root,
            cpmp_evaluator=cpmp_evaluator,
            history_records=history_records,
            objectives=objectives,
            max_mw=max_mw,
            max_abs_charge=max_abs_charge,
        )

    mode = rollout_mode.strip().lower()
    if mode not in SUPPORTED_ROLLOUT_MODES:
        raise ValueError(f"Unsupported rollout_mode {rollout_mode!r}. Supported: {SUPPORTED_ROLLOUT_MODES}")
    policy = selection_policy.strip().lower()
    if policy not in SUPPORTED_SELECTION_POLICIES:
        raise ValueError(f"Unsupported selection_policy {selection_policy!r}. Supported: {SUPPORTED_SELECTION_POLICIES}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1.")

    if mode == "pocket_docking" and not receptor_path:
        raise ValueError("rollout_mode='pocket_docking' requires receptor_path.")

    gp_surrogate: _TobitGPSurrogate | None = None
    if mode == "gp_surrogate" or (mode == "hybrid" and history_records):
        gp_surrogate = _TobitGPSurrogate(history_records or [], objectives, pH=pH)

    active_evaluators: list[str] = []
    if mode == "heuristic":
        active_evaluators = ["heuristic_developability"]
    elif mode == "rdkit_3d":
        active_evaluators = ["rdkit_3d_etkdg_mmff94s"]
    elif mode == "chameleonic_3d":
        active_evaluators = ["chameleonic_3d_psa"]
    elif mode == "pocket_docking":
        active_evaluators = ["pocket_docking"]
    elif mode == "cpmp":
        active_evaluators = ["cpmp_permeability"]
    elif mode == "gp_surrogate":
        active_evaluators = ["tobit_ei_gp"]
    elif mode == "hybrid":
        active_evaluators = ["rdkit_3d_etkdg_mmff94s"]
        if receptor_path:
            active_evaluators.append("pocket_docking")
        if cpmp_evaluator is not None or cpmp_root:
            active_evaluators.append("cpmp_permeability")
        if gp_surrogate is not None:
            active_evaluators.append("tobit_ei_gp")

    rng = random.Random(seed)
    root_comp = parse_notation(parent_notation, pH=pH, verify_rdkit=True)
    locked = set(detect_crosslink_anchors(root_comp)) | set(fixed_positions or [])
    mutable_pos = [m.index for m in root_comp.monomers if m.index not in locked]
    if not mutable_pos:
        raise ValueError("No mutable non-anchor positions available for MCTS search.")

    temp_ctx = tempfile.TemporaryDirectory(prefix="peppilot_mcts_") if pocket_docking_output_dir is None else None
    work_dir = Path(pocket_docking_output_dir).expanduser().resolve() if pocket_docking_output_dir else Path(temp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    def _evaluate_compiled(comp: CompiledPeptide) -> dict[str, Any]:
        if mode == "heuristic":
            rew, dev = _heuristic_reward(comp)
            return {"reward": rew, "gp_uncertainty": 0.0, "developability": dev, "physics_metrics": {}}

        if mode == "rdkit_3d":
            p3d = evaluate_rdkit_3d_physics(comp, seed=seed, num_conformers=num_conformers)
            dev = p3d.pop("developability")
            return {"reward": p3d["physics_reward"], "gp_uncertainty": 0.0, "developability": dev, "physics_metrics": p3d}

        if mode == "chameleonic_3d":
            cham_out = evaluate_chameleonic_3d_physics(
                comp,
                seed=seed,
                num_conformers=num_conformers,
            )
            dev = cham_out.pop("developability")
            return {
                "reward": cham_out["chameleonic_reward"],
                "gp_uncertainty": 0.0,
                "developability": dev,
                "physics_metrics": cham_out,
            }

        if mode == "pocket_docking":
            assert receptor_path is not None
            dock = _evaluate_pocket_docking(
                comp,
                receptor_path=receptor_path,
                target_interactions_json=target_interactions_json,
                output_dir=work_dir / "docking",
                optimize_pose=pocket_docking_optimize_pose,
                seed=seed,
                pocket_docking_evaluator=pocket_docking_evaluator,
            )
            dev = dock.pop("developability")
            return {"reward": dock["docking_reward"], "gp_uncertainty": 0.0, "developability": dev, "physics_metrics": dock}

        if mode == "cpmp":
            cp = _evaluate_cpmp(
                comp,
                cpmp_root=cpmp_root,
                output_dir=work_dir / "cpmp",
                cpmp_evaluator=cpmp_evaluator,
            )
            dev = cp.pop("developability")
            return {"reward": cp["cpmp_reward"], "gp_uncertainty": 0.0, "developability": dev, "physics_metrics": cp}

        if mode == "gp_surrogate":
            assert gp_surrogate is not None
            dev_r, dev = _heuristic_reward(comp)
            gp_out = gp_surrogate.predict(comp, dev, beta_ucb=gp_uncertainty_weight)
            blended = _clamp01(0.75 * gp_out["gp_reward"] + 0.25 * dev_r)
            return {
                "reward": round(blended, 5),
                "gp_uncertainty": gp_out["gp_uncertainty_norm"],
                "developability": dev,
                "physics_metrics": gp_out,
            }

        # Hybrid mode: always run RDKit 3D + blend any configured docking / CPMP / GP channels
        p3d = evaluate_rdkit_3d_physics(comp, seed=seed, num_conformers=num_conformers)
        dev = p3d.pop("developability")
        channels: list[tuple[float, float]] = [(0.45, p3d["physics_reward"])]
        metrics: dict[str, Any] = {"rdkit_3d": p3d}
        gp_unc = 0.0
        if receptor_path:
            dock = _evaluate_pocket_docking(
                comp,
                receptor_path=receptor_path,
                target_interactions_json=target_interactions_json,
                output_dir=work_dir / "docking",
                optimize_pose=pocket_docking_optimize_pose,
                seed=seed,
                pocket_docking_evaluator=pocket_docking_evaluator,
            )
            dock.pop("developability", None)
            channels.append((0.30, dock["docking_reward"]))
            metrics["pocket_docking"] = dock
        if cpmp_evaluator is not None or cpmp_root:
            cp = _evaluate_cpmp(
                comp,
                cpmp_root=cpmp_root,
                output_dir=work_dir / "cpmp",
                cpmp_evaluator=cpmp_evaluator,
            )
            cp.pop("developability", None)
            channels.append((0.20, cp["cpmp_reward"]))
            metrics["cpmp"] = cp
        if gp_surrogate is not None:
            gp_out = gp_surrogate.predict(comp, dev, beta_ucb=gp_uncertainty_weight)
            channels.append((0.25, gp_out["gp_reward"]))
            gp_unc = gp_out["gp_uncertainty_norm"]
            metrics["gp_surrogate"] = gp_out
        w_sum = sum(w for w, _ in channels) or 1.0
        total_r = sum(w * v for w, v in channels) / w_sum
        return {"reward": round(_clamp01(total_r), 5), "gp_uncertainty": gp_unc, "developability": dev, "physics_metrics": metrics}

    try:
        t0 = time.perf_counter()
        eval_cache: dict[str, dict[str, Any]] = {}
        compiled_cache: dict[str, CompiledPeptide] = {root_comp.chemical_hash: root_comp}
        cache_hits = 0
        pruned_invalid_count = 0
        total_evaluations = 0

        root_eval = _evaluate_compiled(root_comp)
        eval_cache[root_comp.chemical_hash] = root_eval
        total_evaluations += 1
        root_r = float(root_eval["reward"])

        root = _PhysicsMCTSNode(
            biln=root_comp.canonical_biln,
            chemical_hash=root_comp.chemical_hash,
            depth=0,
            gp_uncertainty=float(root_eval["gp_uncertainty"]),
        )
        best_archive: dict[str, dict[str, Any]] = {}

        def _apply_virtual_loss(leaf: _PhysicsMCTSNode, sign: int) -> None:
            cur: _PhysicsMCTSNode | None = leaf
            while cur is not None:
                cur.virtual_visits += sign
                cur.virtual_loss_sum += sign * virtual_loss
                cur = cur.parent

        def _pick_child(children: list[_PhysicsMCTSNode]) -> _PhysicsMCTSNode:
            active = [c for c in children if not c.is_exhausted(max_depth)]
            pool = active if active else children
            return max(
                pool,
                key=lambda c: c.score(
                    policy=policy,
                    exploration_c=exploration_c,
                    gp_uncertainty_weight=gp_uncertainty_weight,
                ),
            )

        def _select_and_expand_one() -> _PhysicsMCTSNode:
            nonlocal pruned_invalid_count
            node = root
            while node.children and node.depth < max_depth:
                node = _pick_child(node.children)
            if node.depth < max_depth and not node.expanded:
                node.expanded = True
                parent_comp = compiled_cache[node.chemical_hash]
                proposals, n_pruned = _propose_valid_neighbors(
                    parent_comp,
                    mutable_pos=mutable_pos,
                    rng=rng,
                    k_branch=max(2, int(branch_factor)),
                    pH=pH,
                    max_mw=max_mw,
                    max_abs_charge=max_abs_charge,
                )
                pruned_invalid_count += n_pruned
                priors = _compute_sibling_priors(
                    [c for c, _ in proposals],
                    gp_surrogate=gp_surrogate,
                    gp_uncertainty_weight=gp_uncertainty_weight,
                )
                for (c_try, edit_tag), (prior_p, gp_u) in zip(proposals, priors):
                    compiled_cache[c_try.chemical_hash] = c_try
                    node.children.append(
                        _PhysicsMCTSNode(
                            biln=c_try.canonical_biln,
                            chemical_hash=c_try.chemical_hash,
                            depth=node.depth + 1,
                            edits=node.edits + (edit_tag,),
                            parent=node,
                            prior=prior_p,
                            gp_uncertainty=gp_u,
                        )
                    )
                if node.children:
                    node = _pick_child(node.children)
            return node

        budget_iters = max(5, int(iterations))
        completed_iters = 0
        executor = ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
        try:
            while completed_iters < budget_iters:
                wave_n = min(batch_size, budget_iters - completed_iters)
                wave_nodes: list[_PhysicsMCTSNode] = []
                for _ in range(wave_n):
                    leaf = _select_and_expand_one()
                    if wave_n > 1:
                        _apply_virtual_loss(leaf, +1)
                    wave_nodes.append(leaf)

                # Deduplicate uncached leaves within the wave for parallel evaluation
                to_eval_hashes: list[str] = []
                to_eval_set: set[str] = set()
                for leaf in wave_nodes:
                    if leaf.chemical_hash in eval_cache:
                        cache_hits += 1
                    elif leaf.chemical_hash not in to_eval_set:
                        to_eval_set.add(leaf.chemical_hash)
                        to_eval_hashes.append(leaf.chemical_hash)

                if to_eval_hashes:
                    if executor is not None and len(to_eval_hashes) > 1:
                        futs = [executor.submit(_evaluate_compiled, compiled_cache[h]) for h in to_eval_hashes]
                        wave_results = [f.result() for f in futs]
                    else:
                        wave_results = [_evaluate_compiled(compiled_cache[h]) for h in to_eval_hashes]
                    for chash, res in zip(to_eval_hashes, wave_results):
                        eval_cache[chash] = res
                        total_evaluations += 1

                # Remove virtual loss and backpropagate in deterministic wave order
                for leaf in wave_nodes:
                    if wave_n > 1:
                        _apply_virtual_loss(leaf, -1)
                    res = eval_cache[leaf.chemical_hash]
                    rew = float(res["reward"])
                    leaf.gp_uncertainty = float(res["gp_uncertainty"])
                    comp_eval = compiled_cache[leaf.chemical_hash]
                    dev = res["developability"]

                    if comp_eval.chemical_hash != root_comp.chemical_hash:
                        entry = {
                            "canonical_biln": comp_eval.canonical_biln,
                            "canonical_helm": comp_eval.canonical_helm,
                            "chemical_hash": comp_eval.chemical_hash,
                            "combinatorial_depth": leaf.depth,
                            "edits": list(leaf.edits),
                            "mcts_reward": round(rew, 5),
                            "delta_reward_vs_parent": round(rew - root_r, 5),
                            "macrocycle_permeability_index": dev["macrocycle_permeability_index"],
                            "proteolytic_stability_index": dev["proteolytic_stability_index"],
                            "rdkit_descriptors": dev["rdkit_descriptors"],
                            "physics_metrics": res["physics_metrics"],
                        }
                        prev = best_archive.get(comp_eval.chemical_hash)
                        if prev is None or entry["mcts_reward"] > prev["mcts_reward"]:
                            best_archive[comp_eval.chemical_hash] = entry

                    cur: _PhysicsMCTSNode | None = leaf
                    while cur is not None:
                        cur.visits += 1
                        cur.total_reward += rew
                        cur = cur.parent

                completed_iters += wave_n
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        elapsed_sec = round(time.perf_counter() - t0, 4)
        ranked = sorted(best_archive.values(), key=lambda x: (-x["mcts_reward"], x["chemical_hash"]))[: max(1, int(top_k))]

        return {
            "source": "PepPilot Physics-Rollout MCTS Engine (PUCT/UCB1 + RDKit 3D / Pocket Docking / CPMP / Tobit-EI GP)",
            "parent_biln": root_comp.canonical_biln,
            "parent_reward": round(root_r, 5),
            "parent_physics_metrics": root_eval["physics_metrics"],
            "locked_anchors": sorted(locked),
            "rollout_mode": mode,
            "selection_policy": policy,
            "active_evaluators": active_evaluators,
            "mcts_iterations": budget_iters,
            "max_combinatorial_depth": max_depth,
            "batch_size": batch_size,
            "max_workers": max_workers,
            "total_evaluations": total_evaluations,
            "cache_hits": cache_hits,
            "pruned_invalid_count": pruned_invalid_count,
            "wall_time_sec": elapsed_sec,
            "unique_valid_states_explored": len(best_archive),
            "top_combinatorial_candidates": ranked,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


# ---------------------------------------------------------------------------
# 6. Matched-Budget Benchmark: Physics-Rollout MCTS vs Random vs Greedy
# ---------------------------------------------------------------------------
def benchmark_mcts_vs_baselines(
    parent_notation: str,
    *,
    eval_budget: int = 24,
    max_depth: int = 3,
    pH: float = 7.4,
    fixed_positions: list[int] | None = None,
    seed: int = 42,
    num_conformers: int = 4,
    batch_size: int = 2,
    max_workers: int = 2,
    rollout_mode: str = "rdkit_3d",
) -> dict[str, Any]:
    """Compare Physics-Rollout MCTS (`puct` + `rdkit_3d` or `chameleonic_3d`) vs Random Search & Greedy under a matched budget."""
    mode = rollout_mode.strip().lower()
    if mode not in ("rdkit_3d", "chameleonic_3d"):
        raise ValueError(f"benchmark_mcts_vs_baselines supports 'rdkit_3d' or 'chameleonic_3d', got {rollout_mode!r}.")
    budget = max(8, int(eval_budget))
    root_comp = parse_notation(parent_notation, pH=pH, verify_rdkit=True)
    locked = set(detect_crosslink_anchors(root_comp)) | set(fixed_positions or [])
    mutable_pos = [m.index for m in root_comp.monomers if m.index not in locked]
    if not mutable_pos:
        raise ValueError("No mutable non-anchor positions available for benchmark.")

    def _eval_phys(comp_obj: CompiledPeptide) -> tuple[float, dict[str, Any]]:
        if mode == "chameleonic_3d":
            ev = evaluate_chameleonic_3d_physics(comp_obj, seed=seed, num_conformers=num_conformers)
            return float(ev["chameleonic_reward"]), ev
        ev = evaluate_rdkit_3d_physics(comp_obj, seed=seed, num_conformers=num_conformers)
        return float(ev["physics_reward"]), ev

    parent_r, _root_phys = _eval_phys(root_comp)

    # 1. Physics-Rollout MCTS (PUCT + batched parallel evaluation)
    t_mcts = time.perf_counter()
    mcts_res = run_physics_mcts_macrocycle_optimization(
        parent_notation,
        max_depth=max_depth,
        iterations=budget,
        top_k=max(budget, 50),
        pH=pH,
        fixed_positions=fixed_positions,
        seed=seed,
        rollout_mode=mode,
        selection_policy="puct",
        batch_size=batch_size,
        max_workers=max_workers,
        num_conformers=num_conformers,
    )
    mcts_time = round(time.perf_counter() - t_mcts, 4)

    # 2. Random Multi-Step Search (matched evaluation count = mcts_res['total_evaluations'] - 1)
    target_evals = max(1, int(mcts_res["total_evaluations"]) - 1)
    rng_rand = random.Random(seed + 101)
    t_rand = time.perf_counter()
    rand_archive: dict[str, dict[str, Any]] = {}
    attempts = 0
    while len(rand_archive) < target_evals and attempts < target_evals * 8:
        attempts += 1
        cur_c = root_comp
        steps = rng_rand.randint(1, max_depth)
        edits: list[str] = []
        for _ in range(steps):
            nbs, _ = _propose_valid_neighbors(
                cur_c,
                mutable_pos=mutable_pos,
                rng=rng_rand,
                k_branch=1,
                pH=pH,
                max_mw=None,
                max_abs_charge=None,
            )
            if not nbs:
                break
            cur_c, tag = nbs[0]
            edits.append(tag)
        if cur_c.chemical_hash == root_comp.chemical_hash or cur_c.chemical_hash in rand_archive:
            continue
        cand_r, p3d = _eval_phys(cur_c)
        rand_archive[cur_c.chemical_hash] = {
            "canonical_biln": cur_c.canonical_biln,
            "mcts_reward": cand_r,
            "geometry_valid": bool(p3d.get("geometry_valid", True)),
            "imhb_count": p3d.get("imhb_count", p3d.get("imhb_switch_count", 0)),
            "nonproline_cis_amides": p3d.get("nonproline_cis_amides", 0),
            "physics_metrics": p3d,
            "edits": edits,
        }
    rand_time = round(time.perf_counter() - t_rand, 4)

    # 3. Greedy Hill-Climbing (matched evaluation budget)
    rng_greedy = random.Random(seed + 202)
    t_greedy = time.perf_counter()
    greedy_archive: dict[str, dict[str, Any]] = {}
    cur_best_c = root_comp
    cur_best_r = parent_r
    cur_best_edits: list[str] = []
    cur_depth = 0
    while len(greedy_archive) < target_evals and cur_depth < max_depth:
        rem = target_evals - len(greedy_archive)
        step_k = min(rem, max(3, target_evals // max(1, max_depth)))
        nbs, _ = _propose_valid_neighbors(
            cur_best_c,
            mutable_pos=mutable_pos,
            rng=rng_greedy,
            k_branch=step_k,
            pH=pH,
            max_mw=None,
            max_abs_charge=None,
        )
        if not nbs:
            break
        improved_c: CompiledPeptide | None = None
        improved_r = cur_best_r
        improved_edits = cur_best_edits
        for cand_c, tag in nbs:
            if len(greedy_archive) >= target_evals:
                break
            if cand_c.chemical_hash in greedy_archive:
                continue
            cand_r, p3d = _eval_phys(cand_c)
            step_edits = [*cur_best_edits, tag]
            greedy_archive[cand_c.chemical_hash] = {
                "canonical_biln": cand_c.canonical_biln,
                "mcts_reward": cand_r,
                "geometry_valid": bool(p3d.get("geometry_valid", True)),
                "imhb_count": p3d.get("imhb_count", p3d.get("imhb_switch_count", 0)),
                "nonproline_cis_amides": p3d.get("nonproline_cis_amides", 0),
                "physics_metrics": p3d,
                "edits": step_edits,
            }
            if cand_r > improved_r:
                improved_r = cand_r
                improved_c = cand_c
                improved_edits = step_edits
        if improved_c is None:
            break
        cur_best_c = improved_c
        cur_best_r = improved_r
        cur_best_edits = improved_edits
        cur_depth += 1
    greedy_time = round(time.perf_counter() - t_greedy, 4)

    def _summarize(cands: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
        if not cands:
            return {
                "unique_evaluated": 0,
                "best_reward": round(parent_r, 5),
                "delta_vs_parent": 0.0,
                "mean_top3_reward": round(parent_r, 5),
                "valid_3d_pass_rate": 0.0,
                "best_candidate_biln": root_comp.canonical_biln,
                "wall_time_sec": elapsed,
            }
        ordered = sorted(cands, key=lambda x: x["mcts_reward"], reverse=True)
        top3 = ordered[:3]
        valid_cnt = sum(
            1
            for c in ordered
            if bool(c.get("geometry_valid", (c.get("physics_metrics") or {}).get("geometry_valid", True)))
        )
        best = ordered[0]
        return {
            "unique_evaluated": len(ordered),
            "best_reward": round(float(best["mcts_reward"]), 5),
            "delta_vs_parent": round(float(best["mcts_reward"]) - parent_r, 5),
            "mean_top3_reward": round(sum(float(x["mcts_reward"]) for x in top3) / len(top3), 5),
            "valid_3d_pass_rate": round(valid_cnt / len(ordered), 4),
            "best_candidate_biln": best["canonical_biln"],
            "wall_time_sec": elapsed,
        }

    mcts_sum = _summarize(mcts_res["top_combinatorial_candidates"], mcts_time)
    mcts_sum["unique_evaluated"] = mcts_res["unique_valid_states_explored"]
    rand_sum = _summarize(list(rand_archive.values()), rand_time)
    greedy_sum = _summarize(list(greedy_archive.values()), greedy_time)

    return {
        "parent_biln": root_comp.canonical_biln,
        "parent_physics_reward": round(parent_r, 5),
        "matched_candidate_eval_budget": target_evals,
        "methods": {
            "physics_mcts_puct": mcts_sum,
            "random_search": rand_sum,
            "greedy_hill_climb": greedy_sum,
        },
        "mcts_gain_vs_random": round(mcts_sum["best_reward"] - rand_sum["best_reward"], 5),
        "mcts_gain_vs_greedy": round(mcts_sum["best_reward"] - greedy_sum["best_reward"], 5),
    }


# ---------------------------------------------------------------------------
# 7. Track #2 Phase 2: SPPS/Cyclization Feasibility & 3-Objective Evaluator
# ---------------------------------------------------------------------------
_HYDROPHOBIC_SPPS_AAS = frozenset({"V", "I", "L", "F", "W", "M", "A"})
_HYDROPHOBIC_NNAAS = frozenset({"Cha", "Nal", "Nle"})
_AROMATIC_BINDING_AAS = frozenset({"F", "W", "Y"})
_AROMATIC_BINDING_NNAAS = frozenset({"Nal", "Cha"})
_POLAR_RECOGNITION_AAS = frozenset({"R", "K", "H", "D", "E", "N", "Q", "S", "T", "Y", "W"})
_IONIC_RECOGNITION_AAS = frozenset({"R", "K", "H", "D", "E"})


def evaluate_spps_cyclization_feasibility(compiled: CompiledPeptide) -> dict[str, Any]:
    """Deterministic zero-RDKit Fmoc-SPPS & macrocyclization feasibility scorer in [0, 1].

    Quantifies four synthetic chemistry axes:
    1. Sterically hindered amide couplings (N-Me, Aib, peptoid, beta-AA, consecutive hindered pairs).
    2. On-resin beta-sheet aggregation risk (contiguous H-bonding hydrophobic stretches & beta-branched load).
    3. Ring-size / turn-inducer macrocyclization kinetics and crosslink chemoselectivity.
    4. Side-chain deprotection & chemical stability (free Met/Cys oxidation, Asp-Gly/Ser/Asn aspartimide, Arg(Pbf)).
    """
    mons = compiled.monomers
    n = max(1, compiled.length)
    anchors = set(detect_crosslink_anchors(compiled))
    is_ht_ring = compiled.topology_class == "head_to_tail_cyclic"

    def _is_hindered(m: Any) -> bool:
        return bool(m.n_methyl or m.nnaa_code in {"Aib", "Hyp"} or m.nnaa_code in PEPTOID_MONOMERS)

    def _is_beta_branched(m: Any) -> bool:
        return m.base_aa in {"V", "I", "T"} and m.nnaa_code is None

    n_me_cnt = sum(1 for m in mons if m.n_methyl)
    aib_cnt = sum(1 for m in mons if m.nnaa_code == "Aib")
    beta_aa_cnt = sum(1 for m in mons if m.nnaa_code in BETA_AA_MONOMERS)
    peptoid_cnt = sum(1 for m in mons if m.nnaa_code in PEPTOID_MONOMERS)

    pair_count = n if (is_ht_ring and n > 1) else max(0, n - 1)
    consec_hindered = 0
    aspartimide_cnt = 0
    for idx in range(pair_count):
        m_prev = mons[idx]
        m_next = mons[(idx + 1) % n]
        if _is_hindered(m_next) and (_is_hindered(m_prev) or _is_beta_branched(m_prev) or m_prev.base_aa == "P"):
            consec_hindered += 1
        if (
            m_prev.base_aa == "D"
            and m_prev.nnaa_code is None
            and m_next.base_aa in {"G", "S", "N", "A"}
            and not m_next.n_methyl
        ):
            aspartimide_cnt += 1

    coupling_pen = (
        0.09 * n_me_cnt
        + 0.14 * aib_cnt
        + 0.08 * beta_aa_cnt
        + 0.06 * peptoid_cnt
        + 0.18 * consec_hindered
    )
    coupling_score = math.exp(-coupling_pen)

    # On-resin beta-sheet aggregation (N-Me / Pro / D-AA interrupt inter-chain H-bonding)
    cur_run = 0
    max_hydro_stretch = 0
    for m in mons:
        is_hydro = (m.base_aa in _HYDROPHOBIC_SPPS_AAS and m.nnaa_code is None) or (
            m.nnaa_code in _HYDROPHOBIC_NNAAS
        )
        breaks_sheet = bool(m.n_methyl or m.base_aa == "P" or m.stereo == "D")
        if is_hydro and not breaks_sheet:
            cur_run += 1
            max_hydro_stretch = max(max_hydro_stretch, cur_run)
        else:
            cur_run = 0
    beta_branched_cnt = sum(1 for m in mons if _is_beta_branched(m))
    beta_branched_frac = beta_branched_cnt / n
    agg_pen = max(0, max_hydro_stretch - 2) * 0.14 + max(0.0, beta_branched_frac - 0.30) * 0.80
    aggregation_score = math.exp(-agg_pen)

    # Macrocyclization / crosslinking efficiency
    turn_count = sum(
        1
        for m in mons
        if m.base_aa in {"P", "G"} or m.stereo == "D" or m.n_methyl or m.nnaa_code in {"Sar", "Hyp", "Aib"}
    )
    free_cys = sum(1 for m in mons if m.base_aa == "C" and m.index not in anchors and m.nnaa_code is None)
    free_met = sum(1 for m in mons if m.base_aa == "M" and m.index not in anchors and m.nnaa_code is None)
    topo = compiled.topology_class
    if topo == "head_to_tail_cyclic":
        if n <= 4:
            cyc_base = 0.42
        elif n <= 10:
            cyc_base = 0.82
        elif n <= 14:
            cyc_base = 0.72
        else:
            cyc_base = max(0.45, 0.72 - 0.04 * (n - 14))
        if turn_count >= 1:
            cyc_base += 0.13
        elif n <= 7:
            cyc_base -= 0.16
        if _is_beta_branched(mons[-1]) and turn_count == 0:
            cyc_base -= 0.06
        cyclization_score = _clamp01(cyc_base)
    elif topo == "linear":
        cyclization_score = 0.95
    elif topo in {"thioether_cyclic", "thioether_lariat_cyclic"}:
        cyclization_score = _clamp01(0.90 - 0.20 * free_cys)
    elif topo == "disulfide_cyclic":
        cyclization_score = _clamp01(0.88 - 0.22 * free_cys)
    elif topo == "crosslinked_bicyclic":
        cyclization_score = _clamp01(0.80 - 0.18 * (free_cys + free_met))
    elif topo in {"hydrocarbon_stapled_cyclic", "multi_stapled_bicyclic"}:
        cyclization_score = _clamp01(0.74 - 0.18 * (free_cys + free_met))
    elif topo in {
        "dichloroacetone_stapled_cyclic",
        "thioacetal_stapled_cyclic",
        "perfluoroaryl_stapled_cyclic",
    }:
        cyclization_score = _clamp01(0.82 - 0.20 * free_cys)
    else:
        cyclization_score = _clamp01(0.78 - 0.15 * free_cys)

    arg_cnt = sum(1 for m in mons if m.base_aa == "R" and m.nnaa_code is None)
    sidechain_pen = 0.14 * (free_cys + free_met) + 0.18 * aspartimide_cnt + 0.08 * max(0, arg_cnt - 2)
    sidechain_score = math.exp(-sidechain_pen)

    feasibility = _clamp01(
        0.36 * coupling_score
        + 0.22 * aggregation_score
        + 0.28 * cyclization_score
        + 0.14 * sidechain_score
    )

    liabilities: list[str] = []
    if consec_hindered > 0:
        liabilities.append(f"{consec_hindered} consecutive sterically hindered amide coupling(s)")
    if n_me_cnt >= 3 or aib_cnt >= 2:
        liabilities.append(f"high hindered monomer load ({n_me_cnt} N-Me, {aib_cnt} Aib)")
    if max_hydro_stretch >= 4:
        liabilities.append(f"on-resin hydrophobic aggregation stretch (length={max_hydro_stretch})")
    if is_ht_ring and turn_count == 0 and n <= 7:
        liabilities.append("all-L small head-to-tail ring without turn inducer (cyclodimerization risk)")
    if aspartimide_cnt > 0:
        liabilities.append(f"{aspartimide_cnt} aspartimide-prone Asp-X motif(s)")
    if free_cys + free_met > 0:
        liabilities.append(f"{free_cys + free_met} unprotected Cys/Met oxidation or chemoselectivity site(s)")

    return {
        "spps_feasibility_score": round(feasibility, 5),
        "coupling_difficulty_score": round(coupling_score, 5),
        "aggregation_safety_score": round(aggregation_score, 5),
        "cyclization_efficiency_score": round(cyclization_score, 5),
        "sidechain_cleanliness_score": round(sidechain_score, 5),
        "n_methyl_count": n_me_cnt,
        "aib_count": aib_cnt,
        "consecutive_hindered_couplings": consec_hindered,
        "max_hydrophobic_stretch": max_hydro_stretch,
        "turn_inducer_count": turn_count,
        "has_turn_inducer": turn_count > 0,
        "aspartimide_motifs": aspartimide_cnt,
        "free_oxidation_sites": free_cys + free_met,
        "identified_liabilities": liabilities,
    }


def _evaluate_binding_proxy(
    compiled: CompiledPeptide,
    dev: dict[str, Any],
    *,
    open_3d_psa: float | None = None,
    geometry_valid: bool = True,
    strain_score: float | None = None,
    cis_score: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Transparent ligand-centric PPI binding-readiness / aqueous pharmacophore proxy in [0, 1].

    Captures the authentic affinity-vs-permeability trade-off in macrocycles: aromatic/ring
    hotspot anchors, polar/ionic H-bond recognition capacity, aqueous open-state polar surface
    presentation, and cyclic conformational pre-organization. Never reported as experimental Kd.
    """
    mons = compiled.monomers
    n = max(1, compiled.length)
    n_me_frac = sum(1 for m in mons if m.n_methyl) / n
    arom_cnt = sum(
        1
        for m in mons
        if (m.base_aa in _AROMATIC_BINDING_AAS and m.nnaa_code is None)
        or (m.nnaa_code in _AROMATIC_BINDING_NNAAS)
    )
    polar_cnt = sum(
        1
        for m in mons
        if (m.base_aa in _POLAR_RECOGNITION_AAS and m.nnaa_code is None) or m.nnaa_code == "Orn"
    )
    ionic_cnt = sum(
        1
        for m in mons
        if (m.base_aa in _IONIC_RECOGNITION_AAS and m.nnaa_code is None) or m.nnaa_code == "Orn"
    )

    f_arom = min(1.0, arom_cnt / max(2.0, 0.30 * n))
    f_polar = _clamp01(
        0.45 * min(1.0, polar_cnt / max(2.0, 0.35 * n))
        + 0.30 * min(1.0, ionic_cnt / max(1.0, 0.20 * n))
        + 0.25 * (1.0 - n_me_frac)
    )
    if open_3d_psa is not None:
        f_open = _clamp01(0.5 + 0.5 * math.tanh((open_3d_psa - 145.0) / 55.0))
    else:
        tpsa_est = float((dev.get("rdkit_descriptors") or {}).get("tpsa_A2", n * 42.0))
        f_open = _clamp01(0.5 + 0.5 * math.tanh((tpsa_est - 210.0) / 75.0))

    if compiled.topology_class in {"crosslinked_bicyclic", "multi_stapled_bicyclic"}:
        topo_preorg = 1.0
    elif compiled.topology_class != "linear":
        topo_preorg = 0.85
    else:
        topo_preorg = 0.45
    stab = float(dev.get("proteolytic_stability_index", 0.7))
    if strain_score is not None and cis_score is not None:
        f_preorg = _clamp01(0.45 * topo_preorg + 0.25 * stab + 0.15 * strain_score + 0.15 * cis_score)
    else:
        f_preorg = _clamp01(0.65 * topo_preorg + 0.35 * stab)

    score = _clamp01(0.32 * f_arom + 0.38 * f_polar + 0.18 * f_open + 0.12 * f_preorg)
    if not geometry_valid:
        score *= 0.40
    return round(score, 5), {
        "binding_proxy_score": round(score, 5),
        "aromatic_hotspot_score": round(f_arom, 4),
        "polar_recognition_score": round(f_polar, 4),
        "aqueous_open_presentation_score": round(f_open, 4),
        "preorganization_score": round(f_preorg, 4),
        "scope_disclaimer": "Ligand-centric pharmacophore/open-state binding proxy; provide receptor_path or binding_evaluator for target-specific scoring.",
    }


def _extract_custom_score(raw: Any, name: str) -> tuple[float, dict[str, Any]]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Custom objective evaluator {name!r} returned non-finite value {raw!r}.")
        return val, {"score": val}
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        val = float(raw[0])
        if not math.isfinite(val):
            raise ValueError(f"Custom objective evaluator {name!r} returned non-finite value {raw[0]!r}.")
        return val, dict(raw[1])
    if isinstance(raw, dict):
        for key in ("score", name, "reward", "value"):
            if key in raw and raw[key] is not None:
                val = float(raw[key])
                if not math.isfinite(val):
                    raise ValueError(f"Custom objective evaluator {name!r} returned non-finite value {raw[key]!r}.")
                return val, dict(raw)
    raise ValueError(f"Custom objective evaluator {name!r} returned unsupported payload: {raw!r}")


def evaluate_multi_objective_macrocycle(
    compiled: CompiledPeptide,
    *,
    seed: int = 42,
    num_conformers: int = 4,
    permeability_mode: str = "chameleonic_3d",
    chameleonic_backend: str = "rdkit_mmff_dielectric",
    receptor_path: str | Path | None = None,
    target_interactions_json: str | Path | None = None,
    pocket_docking_optimize_pose: bool = True,
    pocket_docking_output_dir: str | Path | None = None,
    pocket_docking_evaluator: Callable[..., dict[str, Any]] | None = None,
    cpmp_root: str = "",
    cpmp_evaluator: Callable[[str], float | dict[str, Any]] | None = None,
    objective_evaluators: dict[str, Callable[[CompiledPeptide], Any]] | None = None,
    objective_names: Sequence[str] | None = None,
    internal_threads: int = 1,
) -> dict[str, Any]:
    """Evaluate a compiled macrocycle on the 3-objective vector (or custom multi-objective config).

    Default 3-objective vector:
      `(binding_score, chameleonic_3d_permeability_score, spps_cyclization_feasibility)`
    Reuses PR #17's `chameleonic_3d` dual-solvent 3D-PSA engine for permeability, fails closed when
    explicit 3D modes are requested without RDKit, and provides a documented heuristic fallback in
    `permeability_mode="auto"` or `"heuristic"` without ever fabricating 3D-PSA values.
    """
    pmode = permeability_mode.strip().lower()
    if pmode not in SUPPORTED_PERMEABILITY_MODES:
        raise ValueError(
            f"Unsupported permeability_mode {permeability_mode!r}. Supported: {SUPPORTED_PERMEABILITY_MODES}"
        )

    custom_map = dict(objective_evaluators or {})
    if objective_names is not None:
        resolved_names = tuple(str(x) for x in objective_names)
        if not resolved_names:
            raise ValueError("objective_names must be non-empty when provided.")
    elif custom_map:
        if set(custom_map) <= set(DEFAULT_PARETO_OBJECTIVES):
            resolved_names = DEFAULT_PARETO_OBJECTIVES
        else:
            resolved_names = tuple(custom_map.keys())
    else:
        resolved_names = DEFAULT_PARETO_OBJECTIVES

    dev = score_macrocycle_developability(compiled)
    spps = evaluate_spps_cyclization_feasibility(compiled)

    need_default_perm = "chameleonic_3d_permeability_score" in resolved_names and "chameleonic_3d_permeability_score" not in custom_map
    need_default_bind = "binding_score" in resolved_names and "binding_score" not in custom_map

    rdkit_ok = _has_rdkit()
    effective_pmode = pmode
    perm_fallback_used = False
    if need_default_perm:
        if pmode in ("chameleonic_3d", "rdkit_3d") and not rdkit_ok:
            raise RuntimeError(
                f"permeability_mode={pmode!r} requires optional dependency 'rdkit' "
                "(install with `pip install 'peppilot[peptide]'`, or pass permeability_mode='auto'/'heuristic')."
            )
        if pmode == "auto":
            if rdkit_ok and compiled.isomeric_smiles:
                effective_pmode = "chameleonic_3d"
            else:
                effective_pmode = "heuristic"
                perm_fallback_used = True

    perm_score = float(dev["macrocycle_permeability_index"])
    perm_source = "custom"
    perm_metrics: dict[str, Any] = {}
    open_3d_psa: float | None = None
    geom_valid = True
    strain_sc: float | None = None
    cis_sc: float | None = None

    if need_default_perm:
        if effective_pmode == "chameleonic_3d":
            cham_out = evaluate_chameleonic_3d_physics(
                compiled,
                seed=seed,
                num_conformers=num_conformers,
                backend=chameleonic_backend,
                internal_threads=internal_threads,
            )
            cham_out.pop("developability", None)
            perm_score = float(cham_out["chameleonic_reward"])
            perm_source = "chameleonic_3d_psa"
            perm_metrics = cham_out
            open_3d_psa = float(cham_out["3d_psa_open_A2"])
        elif effective_pmode == "rdkit_3d":
            p3d = evaluate_rdkit_3d_physics(compiled, seed=seed, num_conformers=num_conformers)
            p3d.pop("developability", None)
            geom_valid = bool(p3d["geometry_valid"])
            imhb_sc = 0.55 * float(p3d["imhb_shielding_ratio"]) + 0.45 * min(1.0, float(p3d["imhb_count"]) / 3.0)
            perm_score = _clamp01(0.50 * float(dev["macrocycle_permeability_index"]) + 0.50 * imhb_sc)
            if not geom_valid:
                perm_score *= 0.35
            e_ph = p3d.get("energy_per_heavy_kcal_mol")
            if e_ph is not None:
                strain_sc = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, (float(e_ph) - 3.5) / 2.5))))
            cis_sc = math.exp(-0.45 * int(p3d.get("nonproline_cis_amides", 0)))
            perm_source = "rdkit_3d_imhb"
            perm_metrics = p3d
        elif effective_pmode == "cpmp":
            out_dir = Path(pocket_docking_output_dir) if pocket_docking_output_dir else Path.cwd()
            cp = _evaluate_cpmp(
                compiled,
                cpmp_root=cpmp_root,
                output_dir=out_dir / "cpmp",
                cpmp_evaluator=cpmp_evaluator,
            )
            cp.pop("developability", None)
            perm_score = float(cp["cpmp_reward"])
            perm_source = str(cp["cpmp_source"])
            perm_metrics = cp
        else:
            perm_score = float(dev["macrocycle_permeability_index"])
            perm_source = "heuristic_2d_fallback" if perm_fallback_used else "heuristic_2d"
            perm_metrics = {
                "3d_psa_open_A2": None,
                "3d_psa_closed_A2": None,
                "delta_3d_psa_A2": None,
                "fallback_reason": "rdkit_unavailable" if perm_fallback_used else "heuristic_mode_selected",
            }

    binding_score = 0.0
    binding_source = "custom"
    binding_metrics: dict[str, Any] = {}
    if need_default_bind:
        if receptor_path is not None or pocket_docking_evaluator is not None:
            out_dir = Path(pocket_docking_output_dir) if pocket_docking_output_dir else Path.cwd()
            dock = _evaluate_pocket_docking(
                compiled,
                receptor_path=receptor_path or "",
                target_interactions_json=target_interactions_json,
                output_dir=out_dir / "docking",
                optimize_pose=pocket_docking_optimize_pose,
                seed=seed,
                pocket_docking_evaluator=pocket_docking_evaluator,
            )
            dock.pop("developability", None)
            binding_score = float(dock["docking_reward"])
            geom_valid = geom_valid and bool(dock["intramolecular_geometry_ok"])
            binding_source = "pocket_docking"
            binding_metrics = dock
        else:
            binding_score, binding_metrics = _evaluate_binding_proxy(
                compiled,
                dev,
                open_3d_psa=open_3d_psa,
                geometry_valid=geom_valid,
                strain_score=strain_sc,
                cis_score=cis_sc,
            )
            binding_source = "pharmacophore_open_state_proxy"

    obj_values: list[float] = []
    custom_details: dict[str, Any] = {}
    for name in resolved_names:
        if name in custom_map:
            val, det = _extract_custom_score(custom_map[name](compiled), name)
            obj_values.append(val)
            custom_details[name] = det
        elif name == "binding_score":
            obj_values.append(binding_score)
        elif name == "chameleonic_3d_permeability_score":
            obj_values.append(perm_score)
        elif name == "spps_cyclization_feasibility":
            obj_values.append(float(spps["spps_feasibility_score"]))
        else:
            raise ValueError(
                f"Unknown objective {name!r}; supply it in objective_evaluators or use {DEFAULT_PARETO_OBJECTIVES}."
            )

    physics_metrics: dict[str, Any] = {
        "binding": binding_metrics,
        "permeability": perm_metrics,
        "spps": spps,
    }
    if custom_details:
        physics_metrics["custom"] = custom_details
    # Promote key PR #17 chameleonic observables to top-level physics_metrics for quick inspection
    for key in (
        "3d_psa_open_A2",
        "3d_psa_closed_A2",
        "delta_3d_psa_A2",
        "polar_sasa_fraction_closed",
        "imhb_switch_count",
        "chameleonicity_proxy_score",
        "effective_total_amide_shielded_fraction_closed",
    ):
        if key in perm_metrics:
            physics_metrics[key] = perm_metrics[key]
    physics_metrics["geometry_valid"] = geom_valid

    return {
        "objective_names": list(resolved_names),
        "objective_vector": [round(float(v), 5) for v in obj_values],
        "objectives": {k: round(float(v), 5) for k, v in zip(resolved_names, obj_values)},
        "binding_source": binding_source,
        "permeability_source": perm_source,
        "permeability_fallback_used": perm_fallback_used,
        "rdkit_available": rdkit_ok,
        "geometry_valid": geom_valid,
        "developability": dev,
        "spps_metrics": spps,
        "physics_metrics": physics_metrics,
    }


# ---------------------------------------------------------------------------
# 8. Multi-Objective Censoring-Aware Tobit GP & Exact EHVI Surrogate
# ---------------------------------------------------------------------------
_MO_GP_PARAM_SPECS = [
    ParameterSpec(name="charge", kind="continuous", low=-10.0, high=15.0),
    ParameterSpec(name="mean_hydro", kind="continuous", low=-4.5, high=4.5),
    ParameterSpec(name="perm_idx", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="stab_idx", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="tpsa_norm", kind="continuous", low=0.1, high=2.5),
    ParameterSpec(name="clogp", kind="continuous", low=-8.0, high=8.0),
    ParameterSpec(name="n_me_frac", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="d_aa_frac", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="arom_frac", kind="continuous", low=0.0, high=1.0),
    ParameterSpec(name="spps_score", kind="continuous", low=0.0, high=1.0),
]


def _embed_for_mo_gp(compiled: CompiledPeptide, dev: dict[str, Any], spps: dict[str, Any]) -> list[float]:
    rd = dev.get("rdkit_descriptors") or {}
    n = max(1, compiled.length)
    arom_cnt = sum(
        1
        for m in compiled.monomers
        if (m.base_aa in _AROMATIC_BINDING_AAS and m.nnaa_code is None)
        or (m.nnaa_code in _AROMATIC_BINDING_NNAAS)
    )
    raw = {
        "charge": float(compiled.total_charge),
        "mean_hydro": float(dev.get("mean_hydropathy", 0.0)),
        "perm_idx": float(dev.get("macrocycle_permeability_index", 0.5)),
        "stab_idx": float(dev.get("proteolytic_stability_index", 0.5)),
        "tpsa_norm": float(rd.get("tpsa_A2", compiled.length * 42.0)) / 400.0,
        "clogp": float(rd.get("clogp", float(dev.get("mean_hydropathy", 0.0)))),
        "n_me_frac": float(dev.get("n_methyl_count", 0)) / n,
        "d_aa_frac": float(dev.get("d_aa_count", 0)) / n,
        "arom_frac": arom_cnt / n,
        "spps_score": float(spps.get("spps_feasibility_score", 0.7)),
    }
    return _encode_candidate(raw, _MO_GP_PARAM_SPECS)


class _MultiObjectiveTobitGP:
    """Independent per-objective censoring-aware `_ScalarGP` ensemble with exact EHVI scoring."""

    def __init__(
        self,
        objective_names: Sequence[str],
        *,
        objective_directions: dict[str, str] | None = None,
        lengthscale: float = 0.45,
        noise: float = 0.04,
    ) -> None:
        self.objective_names = tuple(objective_names)
        self.directions = {
            name: str((objective_directions or {}).get(name, "maximize")).strip().lower()
            for name in self.objective_names
        }
        self.lengthscale = lengthscale
        self.noise = noise
        self._xs: dict[str, list[list[float]]] = {name: [] for name in self.objective_names}
        self._ys: dict[str, list[float]] = {name: [] for name in self.objective_names}
        self._extra_vars: dict[str, list[float]] = {name: [] for name in self.objective_names}
        self._models: dict[str, _ScalarGP] = {}
        self.censored_count: int = 0
        self.history_count: int = 0
        self.online_count: int = 0

    def ingest_history(
        self,
        history_records: Sequence[dict[str, Any]],
        *,
        pH: float = 7.4,
        verify_rdkit: bool = True,
    ) -> int:
        """Ingest historical assay rows with QC filtering and Tobit `<`/`>`/`left`/`right` censoring."""
        parsed_rows: list[tuple[list[float], dict[str, float], dict[str, str | None]]] = []
        for row in history_records:
            if str(row.get("qc_status", "valid")) != "valid":
                continue
            not_str = row.get("notation")
            if not not_str:
                continue
            comp_h = parse_notation(str(not_str), pH=pH, verify_rdkit=verify_rdkit)
            dev_h = score_macrocycle_developability(comp_h)
            spps_h = evaluate_spps_cyclization_feasibility(comp_h)
            vec_h = _embed_for_mo_gp(comp_h, dev_h, spps_h)
            raw_metrics = row.get("objectives") or row.get("metrics") or {}
            censor_map = dict(row.get("censoring") or {})
            parsed_m: dict[str, float] = {}
            parsed_c: dict[str, str | None] = {}
            for name in self.objective_names:
                if name in raw_metrics and raw_metrics[name] is not None:
                    val_f, c_flag = _parse_metric_and_censor(raw_metrics[name], censor_map.get(name))
                    parsed_m[name] = val_f
                    parsed_c[name] = c_flag
            if parsed_m:
                parsed_rows.append((vec_h, parsed_m, parsed_c))

        if not parsed_rows:
            return 0

        for name in self.objective_names:
            raw_vals = [m[name] for _, m, _ in parsed_rows if name in m]
            if not raw_vals:
                continue
            direction = self.directions[name]
            sign = 1.0 if direction == "maximize" else -1.0
            spread = max(0.15, (max(raw_vals) - min(raw_vals)) if len(raw_vals) >= 2 else 0.25)
            for vec_h, m_map, c_map in parsed_rows:
                if name not in m_map:
                    continue
                y_val = sign * m_map[name]
                c_flag = c_map.get(name)
                if c_flag == "right":
                    y_val += 0.65 * spread if direction == "maximize" else -0.65 * spread
                    e_var = 0.08
                    self.censored_count += 1
                elif c_flag == "left":
                    y_val += -0.65 * spread if direction == "maximize" else 0.65 * spread
                    e_var = 0.08
                    self.censored_count += 1
                else:
                    e_var = 0.0
                self._xs[name].append(vec_h)
                self._ys[name].append(y_val)
                self._extra_vars[name].append(e_var)

        self.history_count += len(parsed_rows)
        return len(parsed_rows)

    def add_online_observation(self, vec: list[float], obj_vector: Sequence[float]) -> None:
        for name, val in zip(self.objective_names, obj_vector):
            sign = 1.0 if self.directions[name] == "maximize" else -1.0
            self._xs[name].append(vec)
            self._ys[name].append(sign * float(val))
            self._extra_vars[name].append(0.0)
        self.online_count += 1

    def fit_all(self) -> bool:
        fitted_any = True
        for name in self.objective_names:
            xs = self._xs[name]
            if len(xs) < 2:
                fitted_any = False
                continue
            sgp = _ScalarGP(lengthscale=self.lengthscale, noise=self.noise)
            sgp.fit(xs, self._ys[name], extra_vars=self._extra_vars[name])
            self._models[name] = sgp
        return fitted_any and len(self._models) == len(self.objective_names)

    @property
    def is_ready(self) -> bool:
        return len(self._models) == len(self.objective_names)

    def predict_vector(self, vec: list[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
        means: list[float] = []
        stds: list[float] = []
        for name in self.objective_names:
            sgp = self._models.get(name)
            if sgp is None:
                means.append(0.5)
                stds.append(0.25)
            else:
                mu, sd = sgp.predict(vec)
                means.append(float(mu))
                stds.append(max(1e-4, float(sd)))
        return tuple(means), tuple(stds)

    def predict_ehvi(
        self,
        vec: list[float],
        front: Sequence[Sequence[float]],
        ref_point: Sequence[float],
        *,
        boxes: Sequence[tuple[tuple[float, ...], tuple[float, ...]]] | None = None,
    ) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
        means, stds = self.predict_vector(vec)
        ehvi = expected_hypervolume_improvement(means, stds, front, ref_point, boxes=boxes)
        return ehvi, means, stds


# ---------------------------------------------------------------------------
# 9. Multi-Objective Pareto-Hypervolume / EHVI MCTS Tree & Engine
# ---------------------------------------------------------------------------
@dataclass
class _ParetoMCTSNode:
    biln: str
    chemical_hash: str
    depth: int
    n_objectives: int
    edits: tuple[str, ...] = ()
    parent: _ParetoMCTSNode | None = None
    prior: float = 1.0
    ehvi_score: float = 0.0
    visits: int = 0
    vec_sum: list[float] = field(default_factory=list)
    hv_gain_sum: float = 0.0
    subtree_front: list[tuple[float, ...]] = field(default_factory=list)
    virtual_visits: int = 0
    virtual_loss_sum: float = 0.0
    children: list[_ParetoMCTSNode] = field(default_factory=list)
    expanded: bool = False

    def __post_init__(self) -> None:
        if not self.vec_sum:
            self.vec_sum = [0.0] * self.n_objectives

    def is_exhausted(self, max_depth: int) -> bool:
        if self.depth >= max_depth:
            return (self.visits + self.virtual_visits) > 0
        if not self.expanded:
            return False
        if not self.children:
            return True
        return all(c.is_exhausted(max_depth) for c in self.children)


def _propose_pareto_neighbors(
    comp: CompiledPeptide,
    *,
    mutable_pos: list[int],
    rng: random.Random,
    k_branch: int,
    pH: float,
    verify_rdkit: bool,
    max_mw: float | None,
    max_abs_charge: int | None,
) -> tuple[list[tuple[CompiledPeptide, str]], int]:
    """Deterministically propose anchor-protected mutations spanning binding, permeability & SPPS."""
    positions = list(mutable_pos)
    rng.shuffle(positions)
    proposals: list[tuple[CompiledPeptide, str]] = []
    seen_hashes: set[str] = {comp.chemical_hash}
    pruned = 0

    # Round-robin across three complementary med-chem move families so expansions cover the trade-off
    move_families = ("permeability", "binding", "balanced")
    family_idx = 0
    max_passes = max(2, math.ceil(k_branch / max(1, len(positions))) + 1)

    for _pass in range(max_passes):
        if len(proposals) >= k_branch:
            break
        for pos in positions:
            if len(proposals) >= k_branch:
                break
            m = comp.monomers[pos - 1]
            fam = move_families[family_idx % len(move_families)]
            family_idx += 1

            perm_choices: list[str] = []
            if (
                not m.n_methyl
                and m.base_aa != "P"
                and m.nnaa_code != "Hyp"
                and m.nnaa_code not in PEPTOID_MONOMERS
            ):
                perm_choices.append("me" + m.raw)
            if m.stereo == "L" and m.base_aa != "G" and m.nnaa_code is None:
                perm_choices.append(("me" if m.n_methyl else "") + "d" + m.base_aa)
            if m.base_aa == "F" and m.nnaa_code is None:
                perm_choices.append("Cha")
            elif m.base_aa in {"A", "G", "S"} and m.nnaa_code is None:
                perm_choices.append("Aib")
            elif m.base_aa in {"R", "K", "D", "E", "N", "Q"} and m.nnaa_code is None:
                perm_choices.extend(["L", "V", "F"])

            bind_choices: list[str] = []
            if m.base_aa == "W" and m.nnaa_code is None:
                bind_choices.append("Nal")
            elif m.base_aa == "K" and m.nnaa_code is None:
                bind_choices.append("Orn")
            elif m.base_aa == "M" and m.nnaa_code is None:
                bind_choices.append("Nle")
            if m.base_aa not in {"F", "W", "Y"} and m.nnaa_code is None:
                bind_choices.extend(["Y", "W", "F"])
            if m.base_aa not in {"R", "K"} and m.nnaa_code is None:
                bind_choices.extend(["R", "K"])

            bal_choices: list[str] = []
            if m.stereo == "L" and m.base_aa != "G" and m.nnaa_code is None:
                bal_choices.append("d" + m.base_aa)
            if m.base_aa == "M" and m.nnaa_code is None:
                bal_choices.append("Nle")
            bal_choices.extend(["P", "G", "L", "Y", "A", "V"])

            if fam == "permeability":
                choices = perm_choices or bal_choices
            elif fam == "binding":
                choices = bind_choices or bal_choices
            else:
                choices = bal_choices or perm_choices

            choices = [c for c in choices if c != m.raw]
            if not choices:
                pruned += 1
                continue

            chosen_tok = rng.choice(choices)
            try:
                new_biln = _rebuild_biln_with_replacement(comp, {pos: chosen_tok})
                c_try = parse_notation(new_biln, pH=pH, verify_rdkit=verify_rdkit)
            except ValueError:
                pruned += 1
                continue

            if c_try.chemical_hash in seen_hashes:
                pruned += 1
                continue
            if max_mw is not None and c_try.exact_mass is not None and c_try.exact_mass > max_mw:
                pruned += 1
                continue
            if max_abs_charge is not None and abs(c_try.total_charge) > max_abs_charge:
                pruned += 1
                continue

            seen_hashes.add(c_try.chemical_hash)
            proposals.append((c_try, f"{m.raw}{pos}->{chosen_tok}"))

    return proposals, pruned


def _summarize_pareto_pool(
    candidates: list[dict[str, Any]],
    *,
    objective_names: Sequence[str],
    ref_point: tuple[float, ...],
    parent_vec: tuple[float, ...],
    parent_biln: str,
    wall_time_sec: float,
) -> dict[str, Any]:
    """Build unbiased full-pool multi-objective Pareto & trade-off summary metrics."""
    d = len(objective_names)
    parent_hv = exact_hypervolume([parent_vec], ref_point)
    cand_vecs = [tuple(float(v) for v in c["objective_vector"]) for c in candidates]
    all_vecs = [parent_vec, *cand_vecs]
    total_hv = exact_hypervolume(all_vecs, ref_point)

    fronts = non_dominated_sort(cand_vecs) if cand_vecs else []
    nd_idxs = fronts[0] if fronts else []
    nd_cands = [candidates[i] for i in nd_idxs]
    nd_vecs = [cand_vecs[i] for i in nd_idxs]

    valid_cnt = sum(1 for c in candidates if bool(c.get("geometry_valid", True)))

    obj_ranges: dict[str, dict[str, float]] = {}
    for k, name in enumerate(objective_names):
        if nd_vecs:
            vals = [v[k] for v in nd_vecs]
            obj_ranges[name] = {
                "min": round(min(vals), 5),
                "max": round(max(vals), 5),
                "span": round(max(vals) - min(vals), 5),
            }
        else:
            obj_ranges[name] = {
                "min": round(parent_vec[k], 5),
                "max": round(parent_vec[k], 5),
                "span": 0.0,
            }

    hv_2d = (
        exact_hypervolume([(v[0], v[1]) for v in all_vecs], (ref_point[0], ref_point[1]))
        if d >= 2
        else total_hv
    )

    utopia = tuple(1.0 for _ in range(d))
    knee_idx = pareto_knee_index(nd_vecs, utopia=utopia)
    if knee_idx is not None:
        knee_cand = nd_cands[knee_idx]
        knee_vec = nd_vecs[knee_idx]
        knee_dist = math.sqrt(sum((utopia[k] - knee_vec[k]) ** 2 for k in range(d)))
        knee_biln = knee_cand["canonical_biln"]
    else:
        knee_dist = math.sqrt(sum((utopia[k] - parent_vec[k]) ** 2 for k in range(d)))
        knee_biln = parent_biln

    cd_map = crowding_distance(cand_vecs, nd_idxs) if nd_idxs else {}
    finite_cd = [v for v in cd_map.values() if math.isfinite(v)]
    mean_cd = round(sum(finite_cd) / len(finite_cd), 5) if finite_cd else 0.0

    return {
        "unique_evaluated": len(candidates),
        "hypervolume": round(total_hv, 6),
        "delta_hv_vs_parent": round(max(0.0, total_hv - parent_hv), 6),
        "pareto_front_size": len(nd_cands),
        "affinity_permeability_2d_hv": round(hv_2d, 6),
        "objective_ranges_on_front": obj_ranges,
        "mean_crowding_distance": mean_cd,
        "knee_distance_to_utopia": round(knee_dist, 5),
        "knee_candidate_biln": knee_biln,
        "valid_3d_pass_rate": round(valid_cnt / len(candidates), 4) if candidates else 0.0,
        "wall_time_sec": wall_time_sec,
    }


def run_pareto_mcts_macrocycle_optimization(
    parent_notation: str,
    *,
    max_depth: int = 3,
    iterations: int = 30,
    top_k: int = 8,
    pH: float = 7.4,
    fixed_positions: list[int] | None = None,
    seed: int = 42,
    pareto_selection_policy: str = "ehvi",
    permeability_mode: str = "chameleonic_3d",
    chameleonic_backend: str = "rdkit_mmff_dielectric",
    reference_point: Sequence[float] | None = None,
    ehvi_weight: float = 0.65,
    exploration_c: float = 1.15,
    branch_factor: int = 6,
    batch_size: int = 1,
    max_workers: int = 1,
    virtual_loss: float = 0.25,
    num_conformers: int = 4,
    receptor_path: str | Path | None = None,
    target_interactions_json: str | Path | None = None,
    pocket_docking_optimize_pose: bool = True,
    pocket_docking_output_dir: str | Path | None = None,
    pocket_docking_evaluator: Callable[..., dict[str, Any]] | None = None,
    cpmp_root: str = "",
    cpmp_evaluator: Callable[[str], float | dict[str, Any]] | None = None,
    history_records: list[dict[str, Any]] | None = None,
    objectives: list[dict[str, Any]] | None = None,
    objective_evaluators: dict[str, Callable[[CompiledPeptide], Any]] | None = None,
    objective_names: Sequence[str] | None = None,
    max_mw: float | None = None,
    max_abs_charge: int | None = None,
) -> dict[str, Any]:
    """Run true Multi-Objective Pareto-Hypervolume / EHVI MCTS over macrocycle modifications.

    Jointly optimizes `(binding_score, chameleonic_3d_permeability_score, spps_cyclization_feasibility)`
    (or custom objective callables) using independent per-objective censoring-aware `_ScalarGP`
    surrogates, exact analytical box-decomposition EHVI, subtree Pareto front propagation, and
    deterministic virtual-loss batched parallel evaluation (`max_workers=1` == `max_workers=4`).
    """
    policy = pareto_selection_policy.strip().lower()
    if policy not in SUPPORTED_PARETO_SELECTION_POLICIES:
        raise ValueError(
            f"Unsupported pareto_selection_policy {pareto_selection_policy!r}. "
            f"Supported: {SUPPORTED_PARETO_SELECTION_POLICIES}"
        )
    pmode = permeability_mode.strip().lower()
    if pmode not in SUPPORTED_PERMEABILITY_MODES:
        raise ValueError(
            f"Unsupported permeability_mode {permeability_mode!r}. Supported: {SUPPORTED_PERMEABILITY_MODES}"
        )
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1.")
    if ehvi_weight < 0.0:
        raise ValueError("ehvi_weight must be >= 0.0.")

    rdkit_ok = _has_rdkit()
    if pmode in ("chameleonic_3d", "rdkit_3d") and not rdkit_ok and (
        objective_evaluators is None or "chameleonic_3d_permeability_score" not in objective_evaluators
    ):
        raise RuntimeError(
            f"permeability_mode={pmode!r} requires optional dependency 'rdkit' "
            "(install with `pip install 'peppilot[peptide]'`, or pass permeability_mode='auto'/'heuristic')."
        )

    custom_map = dict(objective_evaluators or {})
    if objective_names is not None:
        resolved_obj_names = tuple(str(x) for x in objective_names)
        if not resolved_obj_names:
            raise ValueError("objective_names must be non-empty when provided.")
    elif custom_map:
        if set(custom_map) <= set(DEFAULT_PARETO_OBJECTIVES):
            resolved_obj_names = DEFAULT_PARETO_OBJECTIVES
        else:
            resolved_obj_names = tuple(custom_map.keys())
    else:
        resolved_obj_names = DEFAULT_PARETO_OBJECTIVES

    n_obj = len(resolved_obj_names)
    if reference_point is not None:
        ref_pt = tuple(float(v) for v in reference_point)
        if len(ref_pt) != n_obj:
            raise ValueError(f"reference_point length {len(ref_pt)} must match {n_obj} objectives.")
        if not all(math.isfinite(v) for v in ref_pt):
            raise ValueError(f"reference_point contains non-finite values: {ref_pt}")
    else:
        ref_pt = tuple(0.0 for _ in range(n_obj))

    verify_rd = rdkit_ok
    rng = random.Random(seed)
    root_comp = parse_notation(parent_notation, pH=pH, verify_rdkit=verify_rd)
    locked = set(detect_crosslink_anchors(root_comp)) | set(fixed_positions or [])
    mutable_pos = [m.index for m in root_comp.monomers if m.index not in locked]
    if not mutable_pos:
        raise ValueError("No mutable non-anchor positions available for Pareto MCTS search.")

    needs_workdir = bool(receptor_path is not None or (pmode == "cpmp" and cpmp_evaluator is None))
    temp_ctx = (
        tempfile.TemporaryDirectory(prefix="peppilot_pareto_mcts_")
        if (needs_workdir and pocket_docking_output_dir is None)
        else None
    )
    work_dir: Path | None = (
        Path(pocket_docking_output_dir).expanduser().resolve()
        if pocket_docking_output_dir is not None
        else (Path(temp_ctx.name) if temp_ctx is not None else None)
    )
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)

    obj_directions = {
        str(o.get("metric") or o["name"]): str(o.get("direction", "maximize"))
        for o in (objectives or [])
        if isinstance(o, dict) and (o.get("metric") or o.get("name"))
    }
    mo_gp = _MultiObjectiveTobitGP(resolved_obj_names, objective_directions=obj_directions)
    if history_records:
        mo_gp.ingest_history(history_records, pH=pH, verify_rdkit=verify_rd)

    def _eval_compiled(comp: CompiledPeptide) -> dict[str, Any]:
        return evaluate_multi_objective_macrocycle(
            comp,
            seed=seed,
            num_conformers=num_conformers,
            permeability_mode=pmode,
            chameleonic_backend=chameleonic_backend,
            receptor_path=receptor_path,
            target_interactions_json=target_interactions_json,
            pocket_docking_optimize_pose=pocket_docking_optimize_pose,
            pocket_docking_output_dir=work_dir,
            pocket_docking_evaluator=pocket_docking_evaluator,
            cpmp_root=cpmp_root,
            cpmp_evaluator=cpmp_evaluator,
            objective_evaluators=custom_map or None,
            objective_names=resolved_obj_names,
            internal_threads=1,
        )

    try:
        t0 = time.perf_counter()
        eval_cache: dict[str, dict[str, Any]] = {}
        compiled_cache: dict[str, CompiledPeptide] = {root_comp.chemical_hash: root_comp}
        feat_cache: dict[str, list[float]] = {}
        cache_hits = 0
        pruned_invalid_count = 0
        total_evaluations = 0

        def _get_feat(comp: CompiledPeptide) -> list[float]:
            cached = feat_cache.get(comp.chemical_hash)
            if cached is not None:
                return cached
            dev_c = score_macrocycle_developability(comp)
            spps_c = evaluate_spps_cyclization_feasibility(comp)
            vec_c = _embed_for_mo_gp(comp, dev_c, spps_c)
            feat_cache[comp.chemical_hash] = vec_c
            return vec_c

        root_eval = _eval_compiled(root_comp)
        eval_cache[root_comp.chemical_hash] = root_eval
        total_evaluations += 1
        root_vec = tuple(float(v) for v in root_eval["objective_vector"])
        root_hv = exact_hypervolume([root_vec], ref_pt)

        mo_gp.add_online_observation(_get_feat(root_comp), root_vec)
        mo_gp.fit_all()

        global_front: list[tuple[float, ...]] = [root_vec]
        global_hv: float = root_hv
        cached_boxes = non_dominated_box_decomposition(global_front, ref_pt) if n_obj <= 3 else None
        hv_trajectory: list[float] = [round(global_hv, 6)]

        root = _ParetoMCTSNode(
            biln=root_comp.canonical_biln,
            chemical_hash=root_comp.chemical_hash,
            depth=0,
            n_objectives=n_obj,
            subtree_front=[root_vec],
        )
        evaluated_archive: dict[str, dict[str, Any]] = {}
        ehvi_at_selection: dict[str, float] = {}

        def _apply_virtual_loss(leaf: _ParetoMCTSNode, sign: int) -> None:
            cur: _ParetoMCTSNode | None = leaf
            while cur is not None:
                cur.virtual_visits += sign
                cur.virtual_loss_sum += sign * virtual_loss
                cur = cur.parent

        root_dev = root_eval["developability"]
        root_spps = root_eval["spps_metrics"]
        root_b_proxy, _ = _evaluate_binding_proxy(root_comp, root_dev)
        root_raw_proxy = (
            root_b_proxy,
            float(root_dev["macrocycle_permeability_index"]),
            float(root_spps["spps_feasibility_score"]),
        )

        def _cold_vec(comp_c: CompiledPeptide) -> tuple[float, ...]:
            dev_c = score_macrocycle_developability(comp_c)
            spps_c = evaluate_spps_cyclization_feasibility(comp_c)
            b_p, _ = _evaluate_binding_proxy(comp_c, dev_c)
            p_p = float(dev_c["macrocycle_permeability_index"])
            s_p = float(spps_c["spps_feasibility_score"])
            raw_p = (b_p, p_p, s_p)
            # Anchor 2D proxy deltas directly onto root's true evaluated objective scale (zero scale mismatch)
            calibrated = [
                _clamp01(root_vec[k] + 1.8 * (raw_p[k] - root_raw_proxy[k])) if k < 3 else root_vec[k]
                for k in range(n_obj)
            ]
            return tuple(calibrated)

        def _predict_obj_ucb(comp_c: CompiledPeptide) -> tuple[float, ...]:
            if mo_gp.is_ready and (custom_map or (mo_gp.online_count + mo_gp.history_count) >= 4):
                mu_v, sd_v = mo_gp.predict_vector(_get_feat(comp_c))
                return tuple(mu_v[k] + 0.5 * sd_v[k] for k in range(n_obj))
            if custom_map:
                return tuple(0.5 for _ in range(n_obj))
            return _cold_vec(comp_c)

        def _score_candidate_ehvi(comp_c: CompiledPeptide) -> float:
            n_obs = mo_gp.online_count + mo_gp.history_count
            if mo_gp.is_ready:
                gp_ehvi, _, _ = mo_gp.predict_ehvi(
                    _get_feat(comp_c), global_front, ref_pt, boxes=cached_boxes
                )
                if custom_map or n_obs >= 6:
                    return gp_ehvi
                prior_ehvi = expected_hypervolume_improvement(
                    _cold_vec(comp_c), (0.14,) * n_obj, global_front, ref_pt, boxes=cached_boxes
                )
                alpha = max(0.0, min(1.0, (n_obs - 1) / 5.0))
                return alpha * gp_ehvi + (1.0 - alpha) * prior_ehvi
            if custom_map:
                return 1.0
            return expected_hypervolume_improvement(
                _cold_vec(comp_c), (0.15,) * n_obj, global_front, ref_pt, boxes=cached_boxes
            )

        def _node_live_ehvi(ch: _ParetoMCTSNode) -> float:
            # 1. Exhausted terminal leaf
            if ch.is_exhausted(max_depth):
                return 0.0
            # 2. Unvisited candidate: exact analytical GP-EHVI
            if ch.chemical_hash not in eval_cache:
                return _score_candidate_ehvi(compiled_cache[ch.chemical_hash])
            # 3. Already-expanded internal node: mildly discounted max live EHVI across active descendants
            if ch.expanded and ch.children:
                active_gc = [gc for gc in ch.children if not gc.is_exhausted(max_depth)]
                if not active_gc:
                    return 0.0
                return 0.85 * max(_node_live_ehvi(gc) for gc in active_gc)
            # 4. Evaluated, unexpanded internal node (depth < max_depth):
            # Exact analytical EHVI of a 1-step mutation centered at its observed objective vector
            if ch.depth < max_depth:
                obs_vec = tuple(float(v) for v in eval_cache[ch.chemical_hash]["objective_vector"])
                return expected_hypervolume_improvement(
                    obs_vec, (0.12,) * n_obj, global_front, ref_pt, boxes=cached_boxes
                )
            return 0.0

        def _child_selection_score(child: _ParetoMCTSNode, max_sib_ehvi: float) -> float:
            eff_n = child.visits + child.virtual_visits
            p_n = max(1, (child.parent.visits + child.parent.virtual_visits) if child.parent else 1)
            hv_scale = max(global_hv, 0.05)

            if policy == "pareto_ucb":
                if eff_n == 0:
                    live_e = (child.ehvi_score / max_sib_ehvi) if max_sib_ehvi > 1e-12 else child.prior
                    return 1e6 + live_e
                ucb_bonus = exploration_c * math.sqrt(math.log(max(2, p_n)) / eff_n)
                vloss_pen = child.virtual_loss_sum / eff_n
                ucb_vec = tuple(
                    (child.vec_sum[k] / eff_n) + ucb_bonus - vloss_pen for k in range(n_obj)
                )
                ucb_hvi = hypervolume_improvement(ucb_vec, global_front, ref_pt) / hv_scale
                sub_hv = exact_hypervolume(child.subtree_front, ref_pt) / hv_scale
                mean_gain = (child.hv_gain_sum - child.virtual_loss_sum) / eff_n
                return 0.40 * sub_hv + 0.35 * mean_gain + 0.85 * ucb_hvi + 0.25 * ucb_bonus

            # Default "ehvi": exact analytical EHVI lookahead + subtree HV coverage + PUCT exploration
            if eff_n > 0:
                sub_hv = exact_hypervolume(child.subtree_front, ref_pt) / hv_scale
                mean_gain = (child.hv_gain_sum - child.virtual_loss_sum) / eff_n
                q_val = 0.55 * sub_hv + 0.45 * mean_gain
            else:
                if child.parent and child.parent.visits > 0:
                    p_sub = exact_hypervolume(child.parent.subtree_front, ref_pt) / hv_scale
                    p_gain = child.parent.hv_gain_sum / child.parent.visits
                    q_val = max(0.0, 0.55 * p_sub + 0.45 * p_gain - 0.03)
                else:
                    q_val = 0.40
            norm_ehvi = (child.ehvi_score / max_sib_ehvi) if max_sib_ehvi > 1e-12 else 0.0
            u_val = exploration_c * child.prior * (math.sqrt(p_n) / (1.0 + eff_n))
            return q_val + ehvi_weight * norm_ehvi + u_val

        def _refresh_children_ehvi(children: list[_ParetoMCTSNode]) -> float:
            max_e = 0.0
            for ch in children:
                ch.ehvi_score = _node_live_ehvi(ch)
                max_e = max(max_e, ch.ehvi_score)
            return max_e

        def _pick_child(children: list[_ParetoMCTSNode]) -> _ParetoMCTSNode:
            active = [c for c in children if not c.is_exhausted(max_depth)]
            pool = active if active else children
            max_e = _refresh_children_ehvi(pool)
            return max(
                enumerate(pool),
                key=lambda pair: (_child_selection_score(pair[1], max_e), -pair[0]),
            )[1]

        def _select_and_expand_one() -> _ParetoMCTSNode:
            nonlocal pruned_invalid_count
            node = root
            while node.children and node.depth < max_depth:
                node = _pick_child(node.children)
            if node.depth < max_depth and not node.expanded:
                node.expanded = True
                parent_comp = compiled_cache[node.chemical_hash]
                k_req = max(2, int(branch_factor))
                pool_k = max(k_req * 3, 18)
                pool_proposals, n_pruned = _propose_pareto_neighbors(
                    parent_comp,
                    mutable_pos=mutable_pos,
                    rng=rng,
                    k_branch=pool_k,
                    pH=pH,
                    verify_rdkit=verify_rd,
                    max_mw=max_mw,
                    max_abs_charge=max_abs_charge,
                )
                pruned_invalid_count += n_pruned
                # Prefer unseen structures first, then screen the legal pool by exact analytical EHVI
                fresh_props = [p for p in pool_proposals if p[0].chemical_hash not in eval_cache]
                cand_pool = fresh_props if len(fresh_props) >= k_req else pool_proposals
                scored_pool: list[tuple[float, int, CompiledPeptide, str, tuple[float, ...]]] = []
                for idx_p, (c_try, edit_tag) in enumerate(cand_pool):
                    compiled_cache[c_try.chemical_hash] = c_try
                    ev_i = _score_candidate_ehvi(c_try)
                    ucb_i = _predict_obj_ucb(c_try)
                    scored_pool.append((ev_i, idx_p, c_try, edit_tag, ucb_i))
                scored_pool.sort(key=lambda item: (-item[0], item[1]))

                # Take top exact-EHVI candidates plus per-objective frontier specialists for trade-off coverage
                n_spec = min(n_obj, max(1, k_req // 2)) if len(scored_pool) > k_req else 0
                n_ehvi_slots = max(1, k_req - n_spec)
                selected_pool: list[tuple[float, int, CompiledPeptide, str]] = [
                    (it[0], it[1], it[2], it[3]) for it in scored_pool[:n_ehvi_slots]
                ]
                chosen_hashes = {it[2].chemical_hash for it in selected_pool}
                if n_spec > 0:
                    for obj_k in range(n_obj):
                        if len(selected_pool) >= k_req:
                            break
                        rem = [it for it in scored_pool if it[2].chemical_hash not in chosen_hashes]
                        if not rem:
                            break
                        best_spec = max(rem, key=lambda it: (it[4][obj_k], it[0], -it[1]))
                        selected_pool.append((best_spec[0], best_spec[1], best_spec[2], best_spec[3]))
                        chosen_hashes.add(best_spec[2].chemical_hash)
                for it in scored_pool:
                    if len(selected_pool) >= k_req:
                        break
                    if it[2].chemical_hash not in chosen_hashes:
                        selected_pool.append((it[0], it[1], it[2], it[3]))
                        chosen_hashes.add(it[2].chemical_hash)
                raw_ehvis = [item[0] for item in selected_pool]

                if raw_ehvis:
                    scale_e = max(max(raw_ehvis), 1e-6)
                    logits = [(v / scale_e) * 3.0 for v in raw_ehvis]
                    max_l = max(logits)
                    exps = [math.exp(v - max_l) for v in logits]
                    denom = sum(exps) or 1.0
                    priors = [e / denom for e in exps]
                else:
                    priors = []

                for (ehvi_p, _idx_p, c_try, edit_tag), prior_p in zip(selected_pool, priors):
                    node.children.append(
                        _ParetoMCTSNode(
                            biln=c_try.canonical_biln,
                            chemical_hash=c_try.chemical_hash,
                            depth=node.depth + 1,
                            n_objectives=n_obj,
                            edits=node.edits + (edit_tag,),
                            parent=node,
                            prior=prior_p,
                            ehvi_score=ehvi_p,
                        )
                    )
                if node.children:
                    node = _pick_child(node.children)
            return node

        budget_iters = max(5, int(iterations))
        completed_iters = 0
        executor = ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
        try:
            while completed_iters < budget_iters:
                wave_n = min(batch_size, budget_iters - completed_iters)
                wave_nodes: list[_ParetoMCTSNode] = []
                for _ in range(wave_n):
                    leaf = _select_and_expand_one()
                    if leaf.chemical_hash not in ehvi_at_selection:
                        ehvi_at_selection[leaf.chemical_hash] = round(float(leaf.ehvi_score), 6)
                    if wave_n > 1:
                        _apply_virtual_loss(leaf, +1)
                    wave_nodes.append(leaf)

                to_eval_hashes: list[str] = []
                to_eval_set: set[str] = set()
                for leaf in wave_nodes:
                    if leaf.chemical_hash in eval_cache:
                        cache_hits += 1
                    elif leaf.chemical_hash not in to_eval_set:
                        to_eval_set.add(leaf.chemical_hash)
                        to_eval_hashes.append(leaf.chemical_hash)

                if to_eval_hashes:
                    if executor is not None and len(to_eval_hashes) > 1:
                        futs = [executor.submit(_eval_compiled, compiled_cache[h]) for h in to_eval_hashes]
                        wave_results = [f.result() for f in futs]
                    else:
                        wave_results = [_eval_compiled(compiled_cache[h]) for h in to_eval_hashes]
                    for chash, res in zip(to_eval_hashes, wave_results):
                        eval_cache[chash] = res
                        total_evaluations += 1
                        vec_new = tuple(float(v) for v in res["objective_vector"])
                        mo_gp.add_online_observation(_get_feat(compiled_cache[chash]), vec_new)
                        hvi_step = hypervolume_improvement(vec_new, global_front, ref_pt)
                        if hvi_step > 0.0:
                            global_front = pareto_front([*global_front, vec_new])
                            global_hv = exact_hypervolume(global_front, ref_pt)
                        hv_trajectory.append(round(global_hv, 6))

                # Synchronously update GP and cached box decomposition once per wave (bit-exact across workers)
                if to_eval_hashes:
                    mo_gp.fit_all()
                    if n_obj <= 3:
                        cached_boxes = non_dominated_box_decomposition(global_front, ref_pt)

                for leaf in wave_nodes:
                    if wave_n > 1:
                        _apply_virtual_loss(leaf, -1)
                    res = eval_cache[leaf.chemical_hash]
                    obj_vec = tuple(float(v) for v in res["objective_vector"])
                    comp_eval = compiled_cache[leaf.chemical_hash]
                    dev = res["developability"]

                    box_vol = 1.0
                    for k in range(n_obj):
                        box_vol *= max(0.0, obj_vec[k] - ref_pt[k])
                    on_front = not is_dominated(obj_vec, global_front)
                    norm_hv_reward = _clamp01(
                        0.55 * (box_vol ** (1.0 / max(1, n_obj)))
                        + 0.30 * (sum(obj_vec) / n_obj)
                        + (0.15 if on_front else 0.0)
                    )

                    if comp_eval.chemical_hash != root_comp.chemical_hash:
                        entry = {
                            "canonical_biln": comp_eval.canonical_biln,
                            "canonical_helm": comp_eval.canonical_helm,
                            "chemical_hash": comp_eval.chemical_hash,
                            "combinatorial_depth": leaf.depth,
                            "edits": list(leaf.edits),
                            "objective_vector": list(res["objective_vector"]),
                            "objectives": dict(res["objectives"]),
                            "ehvi_at_selection": ehvi_at_selection.get(comp_eval.chemical_hash, 0.0),
                            "mcts_reward": round(norm_hv_reward, 5),
                            "delta_reward_vs_parent": round(
                                (sum(obj_vec) - sum(root_vec)) / n_obj, 5
                            ),
                            "geometry_valid": bool(res["geometry_valid"]),
                            "macrocycle_permeability_index": dev["macrocycle_permeability_index"],
                            "proteolytic_stability_index": dev["proteolytic_stability_index"],
                            "rdkit_descriptors": dev["rdkit_descriptors"],
                            "spps_metrics": res["spps_metrics"],
                            "physics_metrics": res["physics_metrics"],
                        }
                        if comp_eval.chemical_hash not in evaluated_archive:
                            evaluated_archive[comp_eval.chemical_hash] = entry

                    cur: _ParetoMCTSNode | None = leaf
                    while cur is not None:
                        cur.visits += 1
                        for k in range(n_obj):
                            cur.vec_sum[k] += obj_vec[k]
                        cur.hv_gain_sum += norm_hv_reward
                        cur.subtree_front = pareto_front([*cur.subtree_front, obj_vec])
                        cur = cur.parent

                completed_iters += wave_n
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        elapsed_sec = round(time.perf_counter() - t0, 4)

        # Final exact NSGA-II non-dominated sorting, crowding distance & exclusive HV contributions
        archive_list = sorted(evaluated_archive.values(), key=lambda x: x["chemical_hash"])
        archive_vecs = [tuple(float(v) for v in c["objective_vector"]) for c in archive_list]
        fronts = non_dominated_sort(archive_vecs) if archive_vecs else []

        rank_map: dict[int, int] = {}
        cd_all: dict[int, float] = {}
        for r_idx, front_idxs in enumerate(fronts):
            for i in front_idxs:
                rank_map[i] = r_idx
            cd_all.update(crowding_distance(archive_vecs, front_idxs))

        front0_idxs = fronts[0] if fronts else []
        front0_vecs = [archive_vecs[i] for i in front0_idxs]
        ex_hv_list = exclusive_hypervolume_contributions(front0_vecs, ref_pt) if front0_vecs else []
        ex_hv_map = {idx: contrib for idx, contrib in zip(front0_idxs, ex_hv_list)}

        for i, entry in enumerate(archive_list):
            entry["pareto_rank"] = int(rank_map.get(i, 0))
            cd_v = cd_all.get(i, 0.0)
            entry["crowding_distance"] = "inf" if math.isinf(cd_v) else round(cd_v, 5)
            entry["exclusive_hv_contribution"] = round(float(ex_hv_map.get(i, 0.0)), 6)

        def _rank_key(item: dict[str, Any]) -> tuple[Any, ...]:
            cd_raw = item["crowding_distance"]
            cd_num = 1e9 if cd_raw == "inf" else float(cd_raw)
            mean_o = sum(float(v) for v in item["objective_vector"]) / n_obj
            return (
                int(item["pareto_rank"]),
                -float(item["exclusive_hv_contribution"]),
                -cd_num,
                -mean_o,
                item["chemical_hash"],
            )

        pareto_entries = sorted(
            [archive_list[i] for i in front0_idxs],
            key=_rank_key,
        )
        ranked_top = sorted(archive_list, key=_rank_key)[: max(1, int(top_k))]

        summary = _summarize_pareto_pool(
            archive_list,
            objective_names=resolved_obj_names,
            ref_point=ref_pt,
            parent_vec=root_vec,
            parent_biln=root_comp.canonical_biln,
            wall_time_sec=elapsed_sec,
        )

        return {
            "source": "PepPilot Multi-Objective Pareto-Hypervolume (EHVI) MCTS Engine",
            "optimization_mode": "pareto_ehvi",
            "pareto_selection_policy": policy,
            "permeability_mode": pmode,
            "binding_source": root_eval["binding_source"],
            "permeability_source": root_eval["permeability_source"],
            "permeability_fallback_used": root_eval["permeability_fallback_used"],
            "rdkit_available": rdkit_ok,
            "parent_biln": root_comp.canonical_biln,
            "parent_objective_vector": list(root_eval["objective_vector"]),
            "parent_objectives": dict(root_eval["objectives"]),
            "parent_hypervolume": round(root_hv, 6),
            "parent_physics_metrics": root_eval["physics_metrics"],
            "objective_names": list(resolved_obj_names),
            "reference_point": list(ref_pt),
            "locked_anchors": sorted(locked),
            "mcts_iterations": budget_iters,
            "max_combinatorial_depth": max_depth,
            "batch_size": batch_size,
            "max_workers": max_workers,
            "total_evaluations": total_evaluations,
            "cache_hits": cache_hits,
            "pruned_invalid_count": pruned_invalid_count,
            "wall_time_sec": elapsed_sec,
            "unique_valid_states_explored": len(archive_list),
            "hypervolume": summary["hypervolume"],
            "delta_hypervolume_vs_parent": summary["delta_hv_vs_parent"],
            "hypervolume_trajectory": hv_trajectory,
            "pareto_front_size": len(pareto_entries),
            "pareto_front": pareto_entries,
            "tradeoff_summary": {
                "affinity_permeability_2d_hv": summary["affinity_permeability_2d_hv"],
                "objective_ranges_on_front": summary["objective_ranges_on_front"],
                "mean_crowding_distance": summary["mean_crowding_distance"],
                "knee_distance_to_utopia": summary["knee_distance_to_utopia"],
                "knee_candidate_biln": summary["knee_candidate_biln"],
                "valid_3d_pass_rate": summary["valid_3d_pass_rate"],
            },
            "gp_diagnostics": {
                "history_observations": mo_gp.history_count,
                "online_observations": mo_gp.online_count,
                "censored_observations": mo_gp.censored_count,
                "gp_ready": mo_gp.is_ready,
                "ehvi_method": "exact_box_decomposition" if n_obj <= 3 else "halton_qmc",
            },
            "top_combinatorial_candidates": ranked_top,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


# ---------------------------------------------------------------------------
# 10. Matched-Budget Multi-Objective Benchmark: Pareto-EHVI vs Baselines
# ---------------------------------------------------------------------------
def benchmark_pareto_mcts_vs_baselines(
    parent_notation: str,
    *,
    eval_budget: int = 24,
    max_depth: int = 3,
    pH: float = 7.4,
    fixed_positions: list[int] | None = None,
    seed: int = 42,
    num_conformers: int = 2,
    batch_size: int = 2,
    max_workers: int = 2,
    permeability_mode: str = "chameleonic_3d",
    reference_point: Sequence[float] | None = None,
    objective_evaluators: dict[str, Callable[[CompiledPeptide], Any]] | None = None,
    objective_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare Pareto-EHVI MCTS vs Scalarized PUCT MCTS, Random Search & Greedy on matched unique budgets.

    All four methods share the exact same multi-objective evaluator and chemistry proposal operator,
    and are summarized over their full unique evaluated candidate pools (unbiased full-pool metrics).
    """
    budget = max(8, int(eval_budget))
    rdkit_ok = _has_rdkit()
    pmode = permeability_mode.strip().lower()
    if pmode in ("chameleonic_3d", "rdkit_3d") and not rdkit_ok and (
        objective_evaluators is None or "chameleonic_3d_permeability_score" not in objective_evaluators
    ):
        raise RuntimeError(
            f"permeability_mode={pmode!r} requires optional dependency 'rdkit' "
            "(install with `pip install 'peppilot[peptide]'`, or pass permeability_mode='auto'/'heuristic')."
        )

    root_comp = parse_notation(parent_notation, pH=pH, verify_rdkit=rdkit_ok)
    locked = set(detect_crosslink_anchors(root_comp)) | set(fixed_positions or [])
    mutable_pos = [m.index for m in root_comp.monomers if m.index not in locked]
    if not mutable_pos:
        raise ValueError("No mutable non-anchor positions available for Pareto benchmark.")

    # 1. Pareto-EHVI MCTS (full unbiased candidate pool via top_k=max(budget, 100))
    t_ehvi = time.perf_counter()
    ehvi_res = run_pareto_mcts_macrocycle_optimization(
        parent_notation,
        max_depth=max_depth,
        iterations=budget,
        top_k=max(budget, 100),
        pH=pH,
        fixed_positions=fixed_positions,
        seed=seed,
        pareto_selection_policy="ehvi",
        permeability_mode=pmode,
        reference_point=reference_point,
        batch_size=batch_size,
        max_workers=max_workers,
        num_conformers=num_conformers,
        objective_evaluators=objective_evaluators,
        objective_names=objective_names,
    )
    ehvi_time = round(time.perf_counter() - t_ehvi, 4)

    resolved_names = tuple(ehvi_res["objective_names"])
    ref_pt = tuple(float(v) for v in ehvi_res["reference_point"])
    parent_vec = tuple(float(v) for v in ehvi_res["parent_objective_vector"])
    n_obj = len(resolved_names)
    target_evals = max(1, int(ehvi_res["unique_valid_states_explored"]))

    def _eval_mo(comp_obj: CompiledPeptide) -> dict[str, Any]:
        return evaluate_multi_objective_macrocycle(
            comp_obj,
            seed=seed,
            num_conformers=num_conformers,
            permeability_mode=pmode,
            objective_evaluators=objective_evaluators,
            objective_names=resolved_names,
            internal_threads=1,
        )

    def _scalar_of(vec: Sequence[float]) -> float:
        return sum(float(v) for v in vec) / max(1, len(vec))

    # 2. Scalarized Equal-Weight PUCT MCTS on the exact same evaluator & matched unique budget
    t_scal = time.perf_counter()
    rng_scal = random.Random(seed)
    scal_root = _PhysicsMCTSNode(biln=root_comp.canonical_biln, chemical_hash=root_comp.chemical_hash, depth=0)
    scal_compiled: dict[str, CompiledPeptide] = {root_comp.chemical_hash: root_comp}
    scal_evals: dict[str, dict[str, Any]] = {
        root_comp.chemical_hash: {
            "objective_vector": list(parent_vec),
            "geometry_valid": True,
        }
    }
    scal_archive: dict[str, dict[str, Any]] = {}
    scal_iters = 0
    max_scal_iters = max(budget * 3, target_evals * 3)
    while len(scal_archive) < target_evals and scal_iters < max_scal_iters:
        scal_iters += 1
        node = scal_root
        while node.children and node.depth < max_depth:
            active = [c for c in node.children if not c.is_exhausted(max_depth)]
            pool = active if active else node.children
            node = max(pool, key=lambda c: c.score(policy="puct", exploration_c=1.15, gp_uncertainty_weight=0.0))
        if node.depth < max_depth and not node.expanded:
            node.expanded = True
            nbs, _ = _propose_pareto_neighbors(
                scal_compiled[node.chemical_hash],
                mutable_pos=mutable_pos,
                rng=rng_scal,
                k_branch=6,
                pH=pH,
                verify_rdkit=rdkit_ok,
                max_mw=None,
                max_abs_charge=None,
            )
            if nbs:
                priors = [1.0 / len(nbs)] * len(nbs)
                for (c_try, tag), pr in zip(nbs, priors):
                    scal_compiled[c_try.chemical_hash] = c_try
                    node.children.append(
                        _PhysicsMCTSNode(
                            biln=c_try.canonical_biln,
                            chemical_hash=c_try.chemical_hash,
                            depth=node.depth + 1,
                            edits=node.edits + (tag,),
                            parent=node,
                            prior=pr,
                        )
                    )
                node = max(node.children, key=lambda c: c.score(policy="puct", exploration_c=1.15, gp_uncertainty_weight=0.0))
        chash = node.chemical_hash
        if chash not in scal_evals:
            ev = _eval_mo(scal_compiled[chash])
            scal_evals[chash] = ev
            if chash != root_comp.chemical_hash:
                scal_archive[chash] = {
                    "canonical_biln": scal_compiled[chash].canonical_biln,
                    "chemical_hash": chash,
                    "objective_vector": list(ev["objective_vector"]),
                    "geometry_valid": bool(ev["geometry_valid"]),
                    "edits": list(node.edits),
                }
        rew = _scalar_of(scal_evals[chash]["objective_vector"])
        cur_s: _PhysicsMCTSNode | None = node
        while cur_s is not None:
            cur_s.visits += 1
            cur_s.total_reward += rew
            cur_s = cur_s.parent
    scal_time = round(time.perf_counter() - t_scal, 4)

    # 3. Random Multi-Step Search (matched unique evaluation budget)
    rng_rand = random.Random(seed + 101)
    t_rand = time.perf_counter()
    rand_archive: dict[str, dict[str, Any]] = {}
    attempts = 0
    while len(rand_archive) < target_evals and attempts < target_evals * 10:
        attempts += 1
        cur_c = root_comp
        steps = rng_rand.randint(1, max_depth)
        edits: list[str] = []
        for _ in range(steps):
            nbs, _ = _propose_pareto_neighbors(
                cur_c,
                mutable_pos=mutable_pos,
                rng=rng_rand,
                k_branch=1,
                pH=pH,
                verify_rdkit=rdkit_ok,
                max_mw=None,
                max_abs_charge=None,
            )
            if not nbs:
                break
            cur_c, tag = nbs[0]
            edits.append(tag)
        if cur_c.chemical_hash == root_comp.chemical_hash or cur_c.chemical_hash in rand_archive:
            continue
        ev = _eval_mo(cur_c)
        rand_archive[cur_c.chemical_hash] = {
            "canonical_biln": cur_c.canonical_biln,
            "chemical_hash": cur_c.chemical_hash,
            "objective_vector": list(ev["objective_vector"]),
            "geometry_valid": bool(ev["geometry_valid"]),
            "edits": edits,
        }
    rand_time = round(time.perf_counter() - t_rand, 4)

    # 4. Scalarized Greedy Hill-Climbing (matched unique evaluation budget)
    rng_greedy = random.Random(seed + 202)
    t_greedy = time.perf_counter()
    greedy_archive: dict[str, dict[str, Any]] = {}
    cur_best_c = root_comp
    cur_best_s = _scalar_of(parent_vec)
    cur_best_edits: list[str] = []
    cur_depth = 0
    while len(greedy_archive) < target_evals and cur_depth < max_depth:
        rem = target_evals - len(greedy_archive)
        step_k = min(rem, max(3, target_evals // max(1, max_depth)))
        nbs, _ = _propose_pareto_neighbors(
            cur_best_c,
            mutable_pos=mutable_pos,
            rng=rng_greedy,
            k_branch=step_k,
            pH=pH,
            verify_rdkit=rdkit_ok,
            max_mw=None,
            max_abs_charge=None,
        )
        if not nbs:
            break
        improved_c: CompiledPeptide | None = None
        improved_s = cur_best_s
        improved_edits = cur_best_edits
        for cand_c, tag in nbs:
            if len(greedy_archive) >= target_evals:
                break
            if cand_c.chemical_hash in greedy_archive:
                continue
            ev = _eval_mo(cand_c)
            step_edits = [*cur_best_edits, tag]
            greedy_archive[cand_c.chemical_hash] = {
                "canonical_biln": cand_c.canonical_biln,
                "chemical_hash": cand_c.chemical_hash,
                "objective_vector": list(ev["objective_vector"]),
                "geometry_valid": bool(ev["geometry_valid"]),
                "edits": step_edits,
            }
            sc = _scalar_of(ev["objective_vector"])
            if sc > improved_s:
                improved_s = sc
                improved_c = cand_c
                improved_edits = step_edits
        if improved_c is None:
            break
        cur_best_c = improved_c
        cur_best_s = improved_s
        cur_best_edits = improved_edits
        cur_depth += 1
    greedy_time = round(time.perf_counter() - t_greedy, 4)

    ehvi_sum = _summarize_pareto_pool(
        ehvi_res["top_combinatorial_candidates"],
        objective_names=resolved_names,
        ref_point=ref_pt,
        parent_vec=parent_vec,
        parent_biln=root_comp.canonical_biln,
        wall_time_sec=ehvi_time,
    )
    scal_sum = _summarize_pareto_pool(
        list(scal_archive.values()),
        objective_names=resolved_names,
        ref_point=ref_pt,
        parent_vec=parent_vec,
        parent_biln=root_comp.canonical_biln,
        wall_time_sec=scal_time,
    )
    rand_sum = _summarize_pareto_pool(
        list(rand_archive.values()),
        objective_names=resolved_names,
        ref_point=ref_pt,
        parent_vec=parent_vec,
        parent_biln=root_comp.canonical_biln,
        wall_time_sec=rand_time,
    )
    greedy_sum = _summarize_pareto_pool(
        list(greedy_archive.values()),
        objective_names=resolved_names,
        ref_point=ref_pt,
        parent_vec=parent_vec,
        parent_biln=root_comp.canonical_biln,
        wall_time_sec=greedy_time,
    )

    return {
        "parent_biln": root_comp.canonical_biln,
        "objective_names": list(resolved_names),
        "reference_point": list(ref_pt),
        "parent_objective_vector": list(parent_vec),
        "parent_hypervolume": round(exact_hypervolume([parent_vec], ref_pt), 6),
        "permeability_mode": pmode,
        "matched_candidate_eval_budget": target_evals,
        "n_objectives": n_obj,
        "methods": {
            "pareto_ehvi_mcts": ehvi_sum,
            "scalarized_mcts_puct": scal_sum,
            "random_search": rand_sum,
            "greedy_hill_climb": greedy_sum,
        },
        "ehvi_hv_gain_vs_scalarized": round(ehvi_sum["hypervolume"] - scal_sum["hypervolume"], 6),
        "ehvi_hv_gain_vs_random": round(ehvi_sum["hypervolume"] - rand_sum["hypervolume"], 6),
        "ehvi_hv_gain_vs_greedy": round(ehvi_sum["hypervolume"] - greedy_sum["hypervolume"], 6),
    }


__all__ = [
    "DEFAULT_PARETO_OBJECTIVES",
    "DEFAULT_PARETO_REF_POINT",
    "SUPPORTED_OPTIMIZATION_MODES",
    "SUPPORTED_PARETO_SELECTION_POLICIES",
    "SUPPORTED_PERMEABILITY_MODES",
    "SUPPORTED_ROLLOUT_MODES",
    "SUPPORTED_SELECTION_POLICIES",
    "benchmark_mcts_vs_baselines",
    "benchmark_pareto_mcts_vs_baselines",
    "crowding_distance",
    "evaluate_chameleonic_3d_physics",
    "evaluate_multi_objective_macrocycle",
    "evaluate_rdkit_3d_physics",
    "evaluate_spps_cyclization_feasibility",
    "exact_hypervolume",
    "exclusive_hypervolume_contributions",
    "expected_hypervolume_improvement",
    "hypervolume_improvement",
    "is_dominated",
    "non_dominated_box_decomposition",
    "non_dominated_sort",
    "pareto_front",
    "pareto_front_indices",
    "pareto_knee_index",
    "qmc_expected_hypervolume_improvement",
    "run_pareto_mcts_macrocycle_optimization",
    "run_physics_mcts_macrocycle_optimization",
]
