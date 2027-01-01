"""Physics-Rollout Monte Carlo Tree Search (PUCT/UCB1) for Macrocycle & Bicycle Optimization.

Implements Bounty #2 (`CONTRIBUTING.md`): upgrades PepPilot's MCTS macrocycle optimizer from
heuristic-only proxies to pluggable physics, permeability, and surrogate rollouts with:
1. Pluggable rollout evaluators:
   - `"heuristic"`      : fast bRo5 / N-Me / protease developability proxy (backward-compatible default)
   - `"rdkit_3d"`       : ETKDGv3 + MMFF94s 3D conformer strain, covalent/steric clash gate,
                          non-proline cis-amide omega torsion check & 3D intramolecular H-bond (IMHB) shielding
   - `"pocket_docking"` : native `build_and_dock_pocket_macrocycle` pocket pose & ProLIF contact recall
   - `"cpmp"`           : native `predict_cyclic_peptide_permeability` (or custom callable), fail-closed if unconfigured
   - `"gp_surrogate"`   : censoring-aware Tobit-EI Gaussian Process (`_ScalarGP`) posterior mean & epistemic uncertainty
   - `"hybrid"`         : combines `rdkit_3d` with any configured `pocket_docking`, `cpmp`, and `gp_surrogate` channels
2. Selection policies:
   - `"puct"` : prior-guided PUCT (`Q + c * P * sqrt(N_parent) / (1 + N) + beta_gp * sigma_GP`)
   - `"ucb1"` : classic UCT (`Q + c * sqrt(ln(N_parent) / N) + beta_gp * sigma_GP`)
3. Deterministic chemistry validity pruning (anchor lock, Pro/Hyp N-Me guard, optional MW/charge bounds)
   and `chemical_hash` transposition caching.
4. Batched parallel child evaluation (`batch_size`, `max_workers`) with virtual loss and hash-derived
   deterministic conformer seeds so `max_workers=1` and `max_workers>1` produce identical trees & scores.
5. Matched-budget benchmark (`benchmark_mcts_vs_baselines`) comparing Physics-Rollout MCTS vs Random
   Search vs Greedy Hill-Climbing under the exact same 3D physics evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..chemistry.notation import PEPTOID_MONOMERS, CompiledPeptide, parse_notation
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

SUPPORTED_ROLLOUT_MODES = ("heuristic", "rdkit_3d", "chameleonic_3d", "pocket_docking", "cpmp", "gp_surrogate", "hybrid")
SUPPORTED_SELECTION_POLICIES = ("puct", "ucb1")


class SearchBudgetExhausted(RuntimeError):
    """An external evaluator or proposer has no remaining execution budget."""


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
    sdf_path: str | Path | None = None,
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
    selected_cid = conf_energies[0][1]
    for energy, cid in conf_energies:
        inspected = _inspect_conformer(cid, energy)
        if best_any is None:
            best_any = inspected
        if inspected["geometry_valid"]:
            best_valid = inspected
            selected_cid = cid
            break
    assert best_any is not None
    result = best_valid or best_any
    if sdf_path is not None:
        destination = Path(sdf_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        writer = Chem.SDWriter(str(destination))
        try:
            writer.write(mol_h, confId=selected_cid)
        finally:
            writer.close()
        result = {**result, "sdf_path": str(destination), "sampled_conformers": len(cids)}
    return result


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
    max_evaluations: int | None = None,
    evaluation_cache: dict[str, dict[str, Any]] | None = None,
    evaluation_fn: Callable[[CompiledPeptide], dict[str, Any]] | None = None,
    proposal_fn: Callable[..., tuple[list[tuple[CompiledPeptide, str]], int]] | None = None,
) -> dict[str, Any]:
    """Run PUCT/UCB1 search, optionally bounded at the actual evaluation entry.

    ``max_evaluations`` includes an uncached root. Reused observations cost no
    additional evaluations. A supplied cache must belong to one fixed evaluator,
    receptor, objective profile and random seed; the caller owns that scope.
    ``evaluation_fn`` has the same result contract as the native evaluator:
    reward, gp_uncertainty, developability and physics_metrics. Callbacks may
    raise SearchBudgetExhausted to return already evaluated observations.
    """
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
    if max_evaluations is not None and (type(max_evaluations) is not int or max_evaluations < 0):
        raise ValueError("max_evaluations must be a non-negative integer or None.")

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
        if evaluation_fn is not None:
            result = evaluation_fn(comp)
            for key in ("reward", "gp_uncertainty", "developability", "physics_metrics"):
                if key not in result:
                    raise ValueError(f"External evaluator omitted {key}")
            if not math.isfinite(float(result["reward"])):
                raise ValueError("External evaluator returned a non-finite reward")
            return result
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
        eval_cache: dict[str, dict[str, Any]] = evaluation_cache if evaluation_cache is not None else {}
        compiled_cache: dict[str, CompiledPeptide] = {root_comp.chemical_hash: root_comp}
        cache_hits = 0
        pruned_invalid_count = 0
        total_evaluations = 0

        observed_hashes: list[str] = [root_comp.chemical_hash]
        stop_reason = "iteration_limit"
        if root_comp.chemical_hash in eval_cache:
            root_eval = eval_cache[root_comp.chemical_hash]
            cache_hits += 1
        else:
            if max_evaluations == 0:
                raise SearchBudgetExhausted("No evaluation budget remains for the uncached root")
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
                propose = proposal_fn or _propose_valid_neighbors
                proposals, n_pruned = propose(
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
                if max_evaluations is not None and total_evaluations >= max_evaluations:
                    stop_reason = "evaluation_limit"
                    break
                wave_n = min(batch_size, budget_iters - completed_iters)
                wave_nodes: list[_PhysicsMCTSNode] = []
                for _ in range(wave_n):
                    try:
                        leaf = _select_and_expand_one()
                    except SearchBudgetExhausted:
                        stop_reason = "external_budget_limit"
                        break
                    if wave_n > 1:
                        _apply_virtual_loss(leaf, +1)
                    wave_nodes.append(leaf)
                if not wave_nodes:
                    break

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
                    if max_evaluations is not None:
                        to_eval_hashes = to_eval_hashes[:max(0, max_evaluations - total_evaluations)]
                    if executor is not None and len(to_eval_hashes) > 1 and evaluation_fn is None:
                        futs = [executor.submit(_evaluate_compiled, compiled_cache[h]) for h in to_eval_hashes]
                        wave_results = [f.result() for f in futs]
                    else:
                        wave_results = []
                        for chash in to_eval_hashes:
                            try:
                                wave_results.append(_evaluate_compiled(compiled_cache[chash]))
                            except SearchBudgetExhausted:
                                stop_reason = "external_budget_limit"
                                break
                    for chash, res in zip(to_eval_hashes, wave_results):
                        eval_cache[chash] = res
                        total_evaluations += 1

                # Remove virtual loss and backpropagate in deterministic wave order
                for leaf in wave_nodes:
                    if wave_n > 1:
                        _apply_virtual_loss(leaf, -1)
                    if leaf.chemical_hash not in eval_cache:
                        continue
                    if leaf.chemical_hash not in observed_hashes:
                        observed_hashes.append(leaf.chemical_hash)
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

                completed_iters += len(wave_nodes)
                if stop_reason == "external_budget_limit":
                    break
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
            "completed_iterations": completed_iters,
            "stop_reason": stop_reason,
            "max_evaluations": max_evaluations,
            "max_combinatorial_depth": max_depth,
            "batch_size": batch_size,
            "max_workers": max_workers,
            "total_evaluations": total_evaluations,
            "cache_hits": cache_hits,
            "pruned_invalid_count": pruned_invalid_count,
            "wall_time_sec": elapsed_sec,
            "unique_valid_states_explored": len(best_archive),
            "top_combinatorial_candidates": ranked,
            "evaluation_records": [
                {
                    "canonical_biln": compiled_cache[h].canonical_biln,
                    "chemical_hash": h,
                    "is_search_root": h == root_comp.chemical_hash,
                    **eval_cache[h],
                }
                for h in observed_hashes
            ],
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


__all__ = [
    "SUPPORTED_ROLLOUT_MODES",
    "SUPPORTED_SELECTION_POLICIES",
    "benchmark_mcts_vs_baselines",
    "evaluate_chameleonic_3d_physics",
    "evaluate_rdkit_3d_physics",
    "run_physics_mcts_macrocycle_optimization",
]
