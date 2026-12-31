"""Reproducible multi-conformer QM/RESP & 1D torsion-scan sign-off pipeline for Track #7.

Audits PR #4's provisional (``approved: False``) non-canonical peptide parameter
bundles using:
1. Diverse multi-conformer (``conformer_count >= 2``) capped local model generation,
2. Merz-Kollman-Singh (MKS) multi-shell Connolly molecular surface ESP grids,
3. Real quantum-mechanical HF/6-31G* electrostatic potentials via Psi4,
4. Multi-conformer 2-stage RESP fitting (Bayly et al., J. Phys. Chem. 1993) with
   symmetry equivalence and exact formal-charge Lagrange constraints
   (|sum(q) - Q| <= 1e-4 e),
5. 1D QM dihedral torsion scan with Fourier barrier decomposition,
6. SHA-256-indexed sign-off manifest checked by ``validate_qm_resp_signoff_manifest()``.

Provenance invariant: ``run_multiconformer_qm_resp_signoff()`` leaves
``approved: False`` by default (setting ``eligible_for_approval: True`` once all
checks pass) and requires explicit promotion via ``promote_qm_resp_signoff_manifest()``
or ``promote_approved=True`` after all artifacts are hashed and verified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .openff_parameterizer import (
    CHARGE_CONSERVATION_TOLERANCE_E,
    _is_finite_real,
    _make_tool_error,
    probe_openff_stack,
    promote_qm_resp_signoff_manifest,
    validate_qm_resp_signoff_manifest,
)

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
KCAL_MOL_PER_HARTREE = 627.5094740631

# Bondi van der Waals radii (Angstroms) for standard organic/peptide elements (MKS ESP shells).
_BONDI_VDW_ANGSTROM: dict[int, float] = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
}

# Authoritative capped local model fragments for PR #4's 8 provisional parameter bundles.
QM_RESP_BUNDLE_MODELS: dict[str, dict[str, Any]] = {
    "BTA_CYS2": {
        "bundle_id": "BTA_CYS2",
        "model_name": "bis(methylthio)methane",
        "smiles": "CSCSC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "thioacetal_anomeric_c_s_c_s",
        "torsion_smarts": "[CH3]-[SX2]-[CH2]-[SX2]",
        "description": "Capped CB-SG-CM-SG-CB methylene bis-thioacetal model (Cys-S-CH2-S-Cys).",
        "conformer_seed_dihedrals_deg": [65.0, 180.0, -65.0],
    },
    "RCM_S5_S5": {
        "bundle_id": "RCM_S5_S5",
        "model_name": "(E)-hex-3-ene",
        "smiles": "CC/C=C/CC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "rcm_allylic_c_c_c_c",
        "torsion_smarts": "[CH3]-[CH2]-[CH]=[CH]",
        "description": "Capped internal olefin core model for i,i+4 RCM (S5,S5) hydrocarbon staple.",
        "conformer_seed_dihedrals_deg": [120.0, 0.0, -120.0],
    },
    "RCM_R8_S5": {
        "bundle_id": "RCM_R8_S5",
        "model_name": "(E)-hept-3-ene",
        "smiles": "CCC/C=C/CC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "rcm_tether_c_c_c_c",
        "torsion_smarts": "[CH3]-[CH2]-[CH2]-[CH]",
        "description": "Capped asymmetric olefin tether model for i,i+7 RCM (R8,S5) staple.",
        "conformer_seed_dihedrals_deg": [180.0, 60.0, -60.0],
    },
    "DCA_CYS2": {
        "bundle_id": "DCA_CYS2",
        "model_name": "1,3-bis(methylthio)propan-2-one",
        "smiles": "CSCC(=O)CSC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "dca_s_ch2_c_o",
        "torsion_smarts": "[SX2]-[CH2]-[CX3](=[OX1])-[CH2]",
        "description": "Capped CB-SG-CH2-C(=O)-CH2-SG-CB 1,3-dichloroacetone bis-thioether model.",
        "conformer_seed_dihedrals_deg": [180.0, 60.0, -60.0],
    },
    "HFB_CYS2": {
        "bundle_id": "HFB_CYS2",
        "model_name": "1,4-bis(methylthio)-2,3,5,6-tetrafluorobenzene",
        "smiles": "CSc1c(F)c(F)c(SC)c(F)c1F",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "hfb_aryl_c_c_s_c",
        "torsion_smarts": "c:c-[SX2]-[CH3]",
        "description": "Capped 1,4-tetrafluorophenylene perfluoroaryl Cys staple model.",
        "conformer_seed_dihedrals_deg": [90.0, 0.0, 45.0],
    },
    "DFB_CYS2": {
        "bundle_id": "DFB_CYS2",
        "model_name": "4,4'-bis(methylthio)-octafluorobiphenyl",
        "smiles": "Fc1c(F)c(SC)c(F)c(F)c1-c1c(F)c(F)c(SC)c(F)c1F",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "dfb_biaryl_c_c_c_c",
        "torsion_smarts": "c:c-c:c",
        "description": "Capped 4,4'-octafluorobiphenylene perfluoroaryl Cys staple model.",
        "conformer_seed_dihedrals_deg": [60.0, 90.0, 120.0],
    },
    "BETA_BACKBONE": {
        "bundle_id": "BETA_BACKBONE",
        "model_name": "Ac-bAla-NHMe",
        "smiles": "CC(=O)NCCC(=O)NC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "beta_backbone_mu_n_c_c_c",
        "torsion_smarts": "[NX3]-[CH2]-[CH2]-[CX3](=[OX1])",
        "description": "Ace-beta-Ala-NMe capped model for beta-amino acid backbone mu torsion.",
        "conformer_seed_dihedrals_deg": [180.0, 60.0, -60.0],
    },
    "PEPTOID_BACKBONE": {
        "bundle_id": "PEPTOID_BACKBONE",
        "model_name": "Ac-Sar-NHMe",
        "smiles": "CC(=O)N(C)CC(=O)NC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "peptoid_tertiary_amide_omega",
        "torsion_smarts": "[CH3]-[CX3](=[OX1])-[NX3](-[CH3])-[CH2]",
        "description": "Ace-Sar-NMe capped model for peptoid tertiary-amide cis/trans omega torsion.",
        "conformer_seed_dihedrals_deg": [180.0, 0.0, 90.0],
    },
    "LACTAM_BRIDGE": {
        "bundle_id": "LACTAM_BRIDGE",
        "model_name": "N-ethylpropionamide",
        "smiles": "CCC(=O)NCC",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "lactam_amide_c_c_n_c",
        "torsion_smarts": "[CH2]-[CX3](=[OX1])-[NX3]-[CH2]",
        "description": "Capped CH2-C(=O)-NH-CH2 lactam amide bridge model for head/tail/sidechain macrolactams.",
        "conformer_seed_dihedrals_deg": [180.0, 0.0, 90.0],
    },
    "CUAAC_TRIAZOLE": {
        "bundle_id": "CUAAC_TRIAZOLE",
        "model_name": "1,4-diethyl-1H-1,2,3-triazole",
        "smiles": "CCn1nnc(CC)c1",
        "formal_charge": 0,
        "multiplicity": 1,
        "torsion_name": "triazole_n1_tether_c_c_n_n",
        "torsion_smarts": "[CH3]-[CH2]-[n]1:[n]:[n]:[c]:[c]:1",
        "description": "Capped 1,4-disubstituted 1,2,3-triazole CuAAC click bridge model.",
        "conformer_seed_dihedrals_deg": [90.0, 180.0, 0.0],
    },
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fibonacci_sphere_unit_vectors(n_points: int) -> Any:
    import numpy as np

    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_points))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


def _generate_mks_esp_grid_bohr(
    coords_angstrom: Any,
    atomic_numbers: list[int],
    *,
    shells: tuple[float, ...] = (1.4, 1.6, 1.8, 2.0),
    density_per_angstrom2: float = 1.0,
) -> Any:
    """Build a Merz-Kollman-Singh multi-shell Connolly union-of-spheres ESP grid in Bohr."""
    import numpy as np

    coords = np.asarray(coords_angstrom, dtype=np.float64)
    vdw = np.array([_BONDI_VDW_ANGSTROM.get(z, 1.70) for z in atomic_numbers], dtype=np.float64)

    grid_chunks: list[Any] = []
    for scale in shells:
        # Per Besler-Merz-Kollman (1990), each shell s excludes points inside s * R_vdW of any other atom.
        shell_excl_sq = (scale * vdw) ** 2
        for atom_idx in range(len(atomic_numbers)):
            radius = scale * vdw[atom_idx]
            n_pts = max(24, int(round(4.0 * math.pi * radius * radius * density_per_angstrom2)))
            pts = coords[atom_idx] + radius * _fibonacci_sphere_unit_vectors(n_pts)
            diffs = pts[:, None, :] - coords[None, :, :]
            dist_sq = np.sum(diffs * diffs, axis=2)
            dist_sq[:, atom_idx] = shell_excl_sq[atom_idx] + 1e-6
            valid = np.all(dist_sq >= (shell_excl_sq[None, :] - 1e-6), axis=1)
            if np.any(valid):
                grid_chunks.append(pts[valid])

    if not grid_chunks:
        raise RuntimeError("Generated empty MKS ESP grid.")
    grid_angstrom = np.vstack(grid_chunks)
    return grid_angstrom * BOHR_PER_ANGSTROM


def _solve_resp_stage_irls(
    ata: Any,
    atv: Any,
    *,
    total_charge: float,
    restraint_a: float,
    restraint_b: float,
    restrained_mask: Any,
    equivalence_groups: list[list[int]],
    frozen_charges: dict[int, float] | None = None,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> Any:
    """Solve one hyperbolic RESP stage via exact Lagrange-multiplier IRLS."""
    import numpy as np

    n_atoms = ata.shape[0]
    constraints: list[tuple[Any, float]] = []

    # 1. Exact total formal charge conservation: sum_i q_i = Q
    c_total = np.ones(n_atoms, dtype=np.float64)
    constraints.append((c_total, float(total_charge)))

    # 2. Frozen atoms (Stage 2 keeps non-CH2/CH3 atoms fixed at Stage 1 charges)
    frozen_set = set(frozen_charges.keys()) if frozen_charges else set()
    if frozen_charges:
        for atom_idx in sorted(frozen_charges):
            row = np.zeros(n_atoms, dtype=np.float64)
            row[atom_idx] = 1.0
            constraints.append((row, float(frozen_charges[atom_idx])))

    # 3. Chemical symmetry equivalence constraints: q_j - q_anchor = 0
    for grp in equivalence_groups:
        free_members = [idx for idx in grp if idx not in frozen_set]
        if len(free_members) < 2:
            continue
        anchor = free_members[0]
        for other in free_members[1:]:
            row = np.zeros(n_atoms, dtype=np.float64)
            row[anchor] = 1.0
            row[other] = -1.0
            constraints.append((row, 0.0))

    c_full = np.vstack([row for row, _ in constraints])
    d_full = np.array([rhs for _, rhs in constraints], dtype=np.float64)
    c_mat = c_full
    d_vec = d_full
    # Remove any linearly dependent constraint rows while checking consistency post-solve.
    _, s_c, _ = np.linalg.svd(c_mat, full_matrices=False)
    rank = int(np.sum(s_c > 1e-12))
    if rank < c_mat.shape[0]:
        kept_rows: list[Any] = []
        kept_rhs: list[float] = []
        for row, rhs in constraints:
            trial = np.vstack(kept_rows + [row]) if kept_rows else row[None, :]
            if np.linalg.matrix_rank(trial, tol=1e-12) > len(kept_rows):
                kept_rows.append(row)
                kept_rhs.append(rhs)
        c_mat = np.vstack(kept_rows)
        d_vec = np.array(kept_rhs, dtype=np.float64)

    n_cons = c_mat.shape[0]
    q = np.zeros(n_atoms, dtype=np.float64)
    if frozen_charges:
        for idx, val in frozen_charges.items():
            q[idx] = val

    rhs_kkt = np.concatenate([atv, d_vec])
    zeros_block = np.zeros((n_cons, n_cons), dtype=np.float64)
    mask = np.asarray(restrained_mask, dtype=np.float64)

    converged = False
    for _ in range(max_iter):
        # AmberTools resp.F / psiresp convention (Bayly 1993, Alenaizan et al. JCIM 2020):
        # hyperbolic diagonal restraint weight a / sqrt(q_i^2 + b^2) added directly to (A^T A)_{ii}.
        weights = restraint_a * mask / np.sqrt(q * q + restraint_b * restraint_b)
        hess = ata + np.diag(weights)
        kkt = np.block([[hess, c_mat.T], [c_mat, zeros_block]])
        try:
            sol = np.linalg.solve(kkt, rhs_kkt)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(kkt, rhs_kkt, rcond=None)
        q_next = sol[:n_atoms]
        if not np.all(np.isfinite(q_next)):
            raise _make_tool_error(
                "RESP IRLS solver produced non-finite partial charges.",
                error_type="internal",
                retriable=False,
                code="qm_resp_execution_failed",
                backend="QM-RESP",
            )
        if float(np.max(np.abs(q_next - q))) < tol:
            q = q_next
            converged = True
            break
        q = q_next

    if not converged:
        raise _make_tool_error(
            f"RESP IRLS solver did not converge within {max_iter} iterations.",
            error_type="internal",
            retriable=False,
            code="qm_resp_execution_failed",
            backend="QM-RESP",
        )
    if not np.allclose(c_full @ q, d_full, atol=1e-7):
        raise _make_tool_error(
            "RESP linear constraints are inconsistent and could not be simultaneously satisfied.",
            error_type="invalid_input",
            retriable=False,
            code="qm_resp_execution_failed",
            backend="QM-RESP",
        )
    return q


def fit_multiconformer_two_stage_resp(
    conformer_coords_bohr: list[Any],
    conformer_grids_bohr: list[Any],
    conformer_esp_au: list[Any],
    atomic_numbers: list[int],
    *,
    total_charge: float = 0.0,
    equivalence_groups: list[list[int]] | None = None,
    stage2_free_indices: list[int] | None = None,
    restraint_stage1: float = 0.0005,
    restraint_stage2: float = 0.001,
    restraint_b: float = 0.1,
) -> dict[str, Any]:
    """Fit multi-conformer 2-stage RESP charges (Bayly et al., J. Phys. Chem. 1993).

    All coordinates and grid points must be in Bohr and ESP values in Hartree/e.
    """
    import numpy as np

    n_conf = len(conformer_coords_bohr)
    if n_conf < 2:
        raise ValueError(f"Multi-conformer RESP requires >= 2 conformers, got {n_conf}")
    if not (len(conformer_grids_bohr) == n_conf and len(conformer_esp_au) == n_conf):
        raise ValueError("Conformer coordinates, grids, and ESP arrays must have identical length.")

    n_atoms = len(atomic_numbers)
    ata = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    atv = np.zeros(n_atoms, dtype=np.float64)
    design_matrices: list[Any] = []
    esp_vectors: list[Any] = []

    for coords, grid, esp in zip(conformer_coords_bohr, conformer_grids_bohr, conformer_esp_au):
        c_arr = np.asarray(coords, dtype=np.float64)
        g_arr = np.asarray(grid, dtype=np.float64)
        v_arr = np.asarray(esp, dtype=np.float64).reshape(-1)
        if c_arr.shape != (n_atoms, 3):
            raise ValueError(f"Expected conformer coords shape ({n_atoms}, 3), got {c_arr.shape}")
        if g_arr.ndim != 2 or g_arr.shape[1] != 3 or g_arr.shape[0] != v_arr.shape[0]:
            raise ValueError("Grid shape and ESP vector length mismatch.")
        diffs = g_arr[:, None, :] - c_arr[None, :, :]
        dists = np.linalg.norm(diffs, axis=2)
        if np.any(dists <= 1e-6):
            raise ValueError("ESP grid point coincides with an atomic center.")
        a_mat = 1.0 / dists
        # Equal per-conformer weighting: 1 / K
        weight = 1.0 / float(n_conf)
        ata += weight * (a_mat.T @ a_mat)
        atv += weight * (a_mat.T @ v_arr)
        design_matrices.append(a_mat)
        esp_vectors.append(v_arr)

    groups = equivalence_groups or []
    # Stage 1: restrain all heavy atoms (ihfree=1) and enforce symmetry equivalence on all heavy atoms
    # plus any hydrogens that will be frozen in Stage 2 (only Stage-2 free CH2/CH3 H are relaxed in Stage 2).
    heavy_mask = np.array([1.0 if z > 1 else 0.0 for z in atomic_numbers], dtype=np.float64)
    stage2_free_h = {i for i in (stage2_free_indices or []) if 0 <= i < n_atoms and atomic_numbers[i] == 1}
    stage1_groups = [
        [i for i in g if i not in stage2_free_h]
        for g in groups
    ]
    stage1_groups = [g for g in stage1_groups if len(g) >= 2]
    q_stage1 = _solve_resp_stage_irls(
        ata,
        atv,
        total_charge=total_charge,
        restraint_a=restraint_stage1,
        restraint_b=restraint_b,
        restrained_mask=heavy_mask,
        equivalence_groups=stage1_groups,
        frozen_charges=None,
    )

    # Stage 2: freeze non-methyl/non-methylene atoms; refit sp3 CH2/CH3 groups with stronger restraint + H equivalence.
    if stage2_free_indices:
        free_set = set(stage2_free_indices)
        frozen = {i: float(q_stage1[i]) for i in range(n_atoms) if i not in free_set}
        stage2_mask = np.array([1.0 if (i in free_set and atomic_numbers[i] > 1) else 0.0 for i in range(n_atoms)], dtype=np.float64)
        q_stage2 = _solve_resp_stage_irls(
            ata,
            atv,
            total_charge=total_charge,
            restraint_a=restraint_stage2,
            restraint_b=restraint_b,
            restrained_mask=stage2_mask,
            equivalence_groups=groups,
            frozen_charges=frozen,
        )
    else:
        q_stage2 = _solve_resp_stage_irls(
            ata,
            atv,
            total_charge=total_charge,
            restraint_a=restraint_stage2,
            restraint_b=restraint_b,
            restrained_mask=heavy_mask,
            equivalence_groups=groups,
            frozen_charges=None,
        )

    # Evaluate multi-conformer ESP RRMS & RMSE
    sq_err = 0.0
    sq_ref = 0.0
    total_pts = 0
    per_conf_rrms: list[float] = []
    for a_mat, v_arr in zip(design_matrices, esp_vectors):
        pred = a_mat @ q_stage2
        resid = pred - v_arr
        c_err = float(np.sum(resid * resid))
        c_ref = float(np.sum(v_arr * v_arr))
        sq_err += c_err
        sq_ref += c_ref
        total_pts += int(v_arr.shape[0])
        per_conf_rrms.append(round(math.sqrt(c_err / max(c_ref, 1e-18)), 6))

    rrms = math.sqrt(sq_err / max(sq_ref, 1e-18))
    rmse_au = math.sqrt(sq_err / max(total_pts, 1))
    rmse_kcal_mol_e = rmse_au * KCAL_MOL_PER_HARTREE

    q_list = [float(x) for x in q_stage2]
    q_sum = math.fsum(q_list)
    return {
        "stage1_charges_e": [round(float(x), 6) for x in q_stage1],
        "charges_e": [round(x, 6) for x in q_list],
        "charges_exact_e": q_list,
        "partial_charge_sum_e": q_sum,
        "expected_formal_charge_e": float(total_charge),
        "charge_conservation_delta_e": abs(q_sum - float(total_charge)),
        "esp_rrms": round(rrms, 6),
        "esp_rmse_kcal_mol_e": round(rmse_kcal_mol_e, 4),
        "per_conformer_rrms": per_conf_rrms,
        "total_grid_points": total_pts,
        "conformer_count": n_conf,
        "resp_parameters": {
            "stage1_restraint_a": restraint_stage1,
            "stage2_restraint_a": restraint_stage2,
            "hyperbolic_b": restraint_b,
            "stage2_free_indices": sorted(stage2_free_indices or []),
            "equivalence_groups": groups,
        },
    }


def _find_torsion_quad(mol_h: Any, smarts: str) -> tuple[int, int, int, int]:
    from rdkit import Chem

    pat = Chem.MolFromSmarts(smarts)
    if pat is None:
        raise ValueError(f"Invalid torsion SMARTS: {smarts!r}")
    matches = mol_h.GetSubstructMatches(pat)
    if not matches:
        raise ValueError(f"Torsion SMARTS {smarts!r} did not match model molecule.")
    # Prefer an explicit bonded 1-2-3-4 chain whose central bond (b, c) is rotatable (non-ring).
    for m in matches:
        if len(m) < 4:
            continue
        a, b, c, d = int(m[0]), int(m[1]), int(m[2]), int(m[3])
        b_ab = mol_h.GetBondBetweenAtoms(a, b)
        b_bc = mol_h.GetBondBetweenAtoms(b, c)
        b_cd = mol_h.GetBondBetweenAtoms(c, d)
        if b_ab is not None and b_bc is not None and b_cd is not None and not b_bc.IsInRing():
            return (a, b, c, d)
    # Fallback: find a 4-atom connected chain with a non-ring central bond inside the matched subgraph.
    for match in matches:
        m0 = list(match)
        for b_idx in m0:
            b_atom = mol_h.GetAtomWithIdx(b_idx)
            for c_nb in b_atom.GetNeighbors():
                c_idx = c_nb.GetIdx()
                if c_idx not in m0 or c_idx <= b_idx:
                    continue
                b_bc = mol_h.GetBondBetweenAtoms(b_idx, c_idx)
                if b_bc is None or b_bc.IsInRing():
                    continue
                a_cands = [n.GetIdx() for n in b_atom.GetNeighbors() if n.GetIdx() != c_idx and n.GetAtomicNum() > 1]
                d_cands = [n.GetIdx() for n in c_nb.GetNeighbors() if n.GetIdx() != b_idx and n.GetAtomicNum() > 1]
                if a_cands and d_cands:
                    return (a_cands[0], b_idx, c_idx, d_cands[0])
    raise ValueError(f"Could not resolve a rotatable non-ring 4-atom torsion chain from SMARTS {smarts!r}")


def _identify_stage2_ch2_ch3_indices(mol_h: Any) -> list[int]:
    """Identify sp3 -CH2- and -CH3 carbons and their bonded hydrogens for RESP Stage 2."""
    indices: set[int] = set()
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetDegree() != 4:
            continue
        h_nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1]
        if len(h_nbrs) in (2, 3):
            indices.add(atom.GetIdx())
            indices.update(h_nbrs)
    return sorted(indices)


def _symmetry_equivalence_groups(mol_h: Any) -> list[list[int]]:
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(mol_h, breakTies=False))
    buckets: dict[int, list[int]] = {}
    for idx, rank in enumerate(ranks):
        buckets.setdefault(int(rank), []).append(idx)
    return [sorted(idxs) for idxs in buckets.values() if len(idxs) > 1]


def _mol_xyz_text(mol_h: Any, conf_id: int = 0, comment: str = "") -> str:
    conf = mol_h.GetConformer(conf_id)
    lines = [str(mol_h.GetNumAtoms()), comment]
    for atom in mol_h.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol():<2s} {p.x:14.8f} {p.y:14.8f} {p.z:14.8f}")
    return "\n".join(lines) + "\n"


def _run_psi4_esp_singlepoint(
    mol_h: Any,
    conf_id: int,
    *,
    formal_charge: int,
    multiplicity: int,
    qm_method: str,
    memory: str,
    num_threads: int,
    grid_bohr: Any | None = None,
) -> dict[str, Any]:
    import numpy as np
    import psi4

    psi4.core.clean()
    psi4.set_memory(memory)
    psi4.set_num_threads(int(num_threads))
    psi4.core.be_quiet()
    psi4.set_options({
        "scf_type": "df",
        "e_convergence": 1e-8,
        "d_convergence": 1e-7,
    })

    conf = mol_h.GetConformer(conf_id)
    # Psi4 ESPPropCalc interprets grid coordinates in the molecule's declared unit system.
    # Supply both molecular geometry and ESP grid explicitly in Bohr so Coulomb A = 1/|r - R|
    # and ESP V_QM (Hartree/e) share exact atomic units.
    geom_lines = [f"{int(formal_charge)} {int(multiplicity)}"]
    coords_a: list[tuple[float, float, float]] = []
    atomic_nums: list[int] = []
    for atom in mol_h.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        xa, ya, za = float(p.x), float(p.y), float(p.z)
        coords_a.append((xa, ya, za))
        atomic_nums.append(int(atom.GetAtomicNum()))
        geom_lines.append(
            f"{atom.GetSymbol()} {xa * BOHR_PER_ANGSTROM:.10f} "
            f"{ya * BOHR_PER_ANGSTROM:.10f} {za * BOHR_PER_ANGSTROM:.10f}"
        )
    geom_lines.extend(["units bohr", "symmetry c1", "no_reorient", "no_com"])

    psi_mol = psi4.geometry("\n".join(geom_lines))
    energy_ha, wfn = psi4.energy(qm_method, molecule=psi_mol, return_wfn=True)
    energy_f = float(energy_ha)
    if not math.isfinite(energy_f):
        raise RuntimeError(f"Psi4 returned non-finite SCF energy: {energy_ha!r}")

    esp_au: Any | None = None
    if grid_bohr is not None:
        grid_arr = np.asarray(grid_bohr, dtype=np.float64)
        grid_mat = psi4.core.Matrix.from_array(grid_arr)
        esp_calc = psi4.core.ESPPropCalc(wfn)
        esp_vec = esp_calc.compute_esp_over_grid_in_memory(grid_mat)
        esp_au = np.asarray(esp_vec, dtype=np.float64).reshape(-1)
        if esp_au.shape[0] != grid_arr.shape[0] or not np.all(np.isfinite(esp_au)):
            raise RuntimeError("Psi4 ESPPropCalc returned invalid or non-finite ESP values.")

    return {
        "energy_hartree": energy_f,
        "coords_angstrom": coords_a,
        "atomic_numbers": atomic_nums,
        "esp_au": esp_au,
        "psi4_version": str(getattr(psi4, "__version__", "unknown")),
    }


def _fit_torsion_fourier(angles_deg: list[float], rel_energies_kcal: list[float]) -> dict[str, Any]:
    """Fit 1-3 fold periodic cosine series V(phi) = mean + sum_{n=1..N} 0.5*Vn*cos(n*phi - gn)."""
    import numpy as np

    rad = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    y = np.asarray(rel_energies_kcal, dtype=np.float64)
    # Use full cos+sin Fourier basis when >= 9 points sample the circle; otherwise cosine-only.
    use_sin = len(angles_deg) >= 9 and (max(angles_deg) - min(angles_deg)) > 180.0
    max_n = 3 if len(angles_deg) >= (8 if use_sin else 5) else 2
    cols = [np.ones_like(rad)]
    for n in range(1, max_n + 1):
        cols.append(np.cos(n * rad))
        if use_sin:
            cols.append(np.sin(n * rad))
    design = np.column_stack(cols)
    coeffs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coeffs
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    terms: list[dict[str, float | int]] = []
    col_idx = 1
    for n in range(1, max_n + 1):
        a_n = float(coeffs[col_idx])
        col_idx += 1
        b_n = float(coeffs[col_idx]) if use_sin else 0.0
        if use_sin:
            col_idx += 1
        amp = math.hypot(a_n, b_n)
        phase_deg = math.degrees(math.atan2(b_n, a_n)) % 360.0 if amp > 1e-12 else 0.0
        terms.append({
            "periodicity": n,
            "v_n_kcal_mol": round(2.0 * amp, 4),
            "phase_deg": round(phase_deg, 2),
        })
    return {
        "offset_kcal_mol": round(float(coeffs[0]), 4),
        "basis": "cos_sin" if use_sin else "cos_only",
        "terms": terms,
        "fit_rmse_kcal_mol": round(rmse, 4),
    }


def run_multiconformer_qm_resp_signoff(
    bundle_id: str,
    *,
    output_dir: str | Path,
    qm_method: str = "HF/6-31G*",
    conformer_count: int = 2,
    torsion_grid_deg: tuple[float, ...] | list[float] | None = None,
    memory: str = "2 GB",
    num_threads: int = 2,
    seed: int = 42,
    promote_approved: bool = False,
    reviewer: str = "",
) -> dict[str, Any]:
    """Run real multi-conformer Psi4 QM/RESP + 1D torsion-scan sign-off for a PR #4 bundle.

    Produces SHA-256-verified artifacts and validates the resulting manifest
    through ``validate_qm_resp_signoff_manifest()``. Leaves ``approved: False``
    unless ``promote_approved=True`` is explicitly requested and every gate passes.
    """
    if not isinstance(bundle_id, str) or bundle_id.strip().upper() not in QM_RESP_BUNDLE_MODELS:
        raise _make_tool_error(
            f"Unknown Track #7 bundle_id {bundle_id!r}; expected one of {sorted(QM_RESP_BUNDLE_MODELS)}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
            backend="QM-RESP",
        )
    if not isinstance(qm_method, str) or not qm_method.strip():
        raise _make_tool_error(
            "qm_method must be a non-empty string (e.g. 'HF/6-31G*').",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
            backend="QM-RESP",
        )
    if isinstance(conformer_count, bool) or not isinstance(conformer_count, int) or conformer_count < 2:
        raise _make_tool_error(
            f"Multi-conformer QM/RESP requires conformer_count >= 2, got {conformer_count!r}.",
            error_type="invalid_input",
            retriable=False,
            code="qm_resp_signoff_incomplete",
            backend="QM-RESP",
        )
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise _make_tool_error(
            f"num_threads must be a positive integer, got {num_threads!r}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
            backend="QM-RESP",
        )

    stack = probe_openff_stack()
    missing = [
        dep
        for dep, present in (
            ("rdkit", stack["rdkit"]),
            ("numpy", stack["numpy"]),
            ("psi4", stack["psi4_python"]),
        )
        if not present
    ]
    if missing:
        raise _make_tool_error(
            f"Multi-conformer QM/RESP pipeline unavailable; missing optional dependencies: {', '.join(missing)}.",
            error_type="unavailable",
            retriable=False,
            code="qm_resp_backend_unavailable",
            backend="QM-RESP",
        )

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    model = QM_RESP_BUNDLE_MODELS[bundle_id.strip().upper()]
    smiles = model["smiles"]
    formal_charge = int(model["formal_charge"])
    multiplicity = int(model["multiplicity"])

    base = Chem.MolFromSmiles(smiles)
    if base is None:
        raise _make_tool_error(
            f"Model SMILES for {bundle_id} failed RDKit parsing: {smiles!r}",
            error_type="internal",
            retriable=False,
            code="qm_resp_execution_failed",
            backend="QM-RESP",
        )
    mol_h = Chem.AddHs(base)
    try:
        torsion_quad = _find_torsion_quad(mol_h, model["torsion_smarts"])
    except Exception as exc:
        raise _make_tool_error(
            f"Failed to resolve rotatable torsion for {model['bundle_id']}: {exc}",
            error_type="internal",
            retriable=False,
            code="qm_resp_execution_failed",
            backend="QM-RESP",
        ) from exc
    eq_groups = _symmetry_equivalence_groups(mol_h)
    stage2_free = _identify_stage2_ch2_ch3_indices(mol_h)

    # Validate torsion grid before running any heavy QM calculations
    grid_angles = (
        [float(a) for a in torsion_grid_deg]
        if torsion_grid_deg is not None
        else [float(d) for d in range(0, 360, 30)]
    )
    if (
        len(grid_angles) < 4
        or any(not _is_finite_real(a) for a in grid_angles)
        or len({round(a % 360.0, 4) for a in grid_angles}) < 4
    ):
        raise _make_tool_error(
            "torsion_grid_deg must contain at least 4 distinct finite angles modulo 360 degrees.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
            backend="QM-RESP",
        )

    def _angle_diff_deg(a: float, b: float) -> float:
        return abs(((a - b) + 180.0) % 360.0 - 180.0)

    def _constrain_and_relax(cmol: Any, target_deg: float, *, half_window: float, force_const: float) -> float:
        conf = cmol.GetConformer(0)
        try:
            rdMolTransforms.SetDihedralDeg(conf, a_i, b_i, c_i, d_i, target_deg)
        except Exception as exc:
            raise _make_tool_error(
                f"Failed to set dihedral {torsion_quad} to {target_deg} deg: {exc}",
                error_type="internal",
                retriable=False,
                code="qm_resp_execution_failed",
                backend="QM-RESP",
            ) from exc
        ff = (
            AllChem.MMFFGetMoleculeForceField(cmol, mmff_props, confId=0)
            if mmff_props is not None
            else AllChem.UFFGetMoleculeForceField(cmol, confId=0)
        )
        if ff is not None:
            if hasattr(ff, "MMFFAddTorsionConstraint"):
                ff.MMFFAddTorsionConstraint(
                    a_i, b_i, c_i, d_i, False, target_deg - half_window, target_deg + half_window, force_const
                )
            elif hasattr(ff, "UFFAddTorsionConstraint"):
                ff.UFFAddTorsionConstraint(
                    a_i, b_i, c_i, d_i, False, target_deg - half_window, target_deg + half_window, force_const
                )
            ff.Minimize(maxIts=300)
        measured = float(rdMolTransforms.GetDihedralDeg(cmol.GetConformer(0), a_i, b_i, c_i, d_i))
        if _angle_diff_deg(measured, target_deg) > max(15.0, half_window * 4.0):
            raise _make_tool_error(
                f"Constrained relaxation drifted away from target dihedral {target_deg:.1f} deg (got {measured:.1f} deg).",
                error_type="internal",
                retriable=False,
                code="qm_resp_execution_failed",
                backend="QM-RESP",
            )
        return measured

    # Generate diverse starting conformers seeded at distinct staggered dihedral angles
    seed_angles = list(model.get("conformer_seed_dihedrals_deg", [60.0, 180.0, -60.0]))
    while len(seed_angles) < conformer_count:
        seed_angles.append(float((len(seed_angles) * 120 + 30) % 360 - 180))

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = True
    cid0 = AllChem.EmbedMolecule(mol_h, params)
    if cid0 < 0:
        raise _make_tool_error(
            f"RDKit 3D embedding failed for QM model {model['model_name']}.",
            error_type="internal",
            retriable=False,
            code="qm_resp_execution_failed",
            backend="QM-RESP",
        )

    conformer_mols: list[Any] = []
    conformer_dihedrals: list[float] = []
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    a_i, b_i, c_i, d_i = torsion_quad
    for idx in range(conformer_count):
        cmol = Chem.Mol(mol_h)
        target_deg = float(seed_angles[idx])
        actual_deg = _constrain_and_relax(cmol, target_deg, half_window=2.0, force_const=200.0)
        conformer_mols.append(cmol)
        conformer_dihedrals.append(round(actual_deg, 2))

    # Output directory layout (only created once all preconditions & conformer setup succeed)
    out_dir = Path(output_dir).resolve()
    (out_dir / "conformers").mkdir(parents=True, exist_ok=True)
    (out_dir / "qm").mkdir(parents=True, exist_ok=True)
    (out_dir / "resp").mkdir(parents=True, exist_ok=True)
    (out_dir / "torsion_scan").mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, str] = {}
    conf_coords_bohr: list[Any] = []
    conf_grids_bohr: list[Any] = []
    conf_esps_au: list[Any] = []
    conf_summaries: list[dict[str, Any]] = []
    psi4_version = "unknown"
    atomic_numbers = [int(a.GetAtomicNum()) for a in mol_h.GetAtoms()]

    for k, (cmol, dih_deg) in enumerate(zip(conformer_mols, conformer_dihedrals), start=1):
        conf = cmol.GetConformer(0)
        coords_a = np.array(
            [[float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z)]
             for i in range(cmol.GetNumAtoms())],
            dtype=np.float64,
        )
        grid_bohr = _generate_mks_esp_grid_bohr(coords_a, atomic_numbers)
        try:
            qm_res = _run_psi4_esp_singlepoint(
                cmol,
                0,
                formal_charge=formal_charge,
                multiplicity=multiplicity,
                qm_method=qm_method,
                memory=memory,
                num_threads=num_threads,
                grid_bohr=grid_bohr,
            )
        except Exception as exc:
            raise _make_tool_error(
                f"Psi4 ESP calculation failed on conformer {k} ({type(exc).__name__}: {exc}).",
                error_type="internal",
                retriable=False,
                code="qm_resp_execution_failed",
                backend="Psi4",
            ) from exc

        psi4_version = qm_res["psi4_version"]
        esp_au = qm_res["esp_au"]
        conf_coords_bohr.append(coords_a * BOHR_PER_ANGSTROM)
        conf_grids_bohr.append(grid_bohr)
        conf_esps_au.append(esp_au)

        xyz_rel = f"conformers/conf_{k:02d}.xyz"
        xyz_path = out_dir / xyz_rel
        xyz_path.write_text(
            _mol_xyz_text(cmol, 0, f"{model['bundle_id']} conf {k} dihedral={dih_deg} deg"),
            encoding="utf-8",
        )
        artifacts[xyz_rel] = _sha256_file(xyz_path)

        esp_rel = f"qm/conf_{k:02d}_esp_grid.dat"
        esp_path = out_dir / esp_rel
        with esp_path.open("w", encoding="utf-8") as fh:
            fh.write("# x_bohr y_bohr z_bohr esp_hartree_per_e\n")
            for (gx, gy, gz), ev in zip(grid_bohr, esp_au):
                fh.write(f"{gx:14.8f} {gy:14.8f} {gz:14.8f} {ev:16.10f}\n")
        artifacts[esp_rel] = _sha256_file(esp_path)

        scf_rel = f"qm/conf_{k:02d}_scf.json"
        scf_path = out_dir / scf_rel
        scf_payload = {
            "conformer_index": k,
            "torsion_dihedral_deg": dih_deg,
            "qm_method": qm_method,
            "psi4_version": psi4_version,
            "energy_hartree": round(qm_res["energy_hartree"], 8),
            "esp_grid_points": int(grid_bohr.shape[0]),
            "esp_min_au": round(float(np.min(esp_au)), 6),
            "esp_max_au": round(float(np.max(esp_au)), 6),
        }
        scf_path.write_text(json.dumps(scf_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        artifacts[scf_rel] = _sha256_file(scf_path)
        conf_summaries.append(scf_payload)

    # Multi-conformer 2-stage RESP fit
    resp_fit = fit_multiconformer_two_stage_resp(
        conf_coords_bohr,
        conf_grids_bohr,
        conf_esps_au,
        atomic_numbers,
        total_charge=float(formal_charge),
        equivalence_groups=eq_groups,
        stage2_free_indices=stage2_free,
    )
    if resp_fit["charge_conservation_delta_e"] > CHARGE_CONSERVATION_TOLERANCE_E:
        raise _make_tool_error(
            f"Multi-conformer RESP charge sum failed conservation: delta={resp_fit['charge_conservation_delta_e']:.6g} e",
            error_type="internal",
            retriable=False,
            code="openff_charge_assignment_failed",
            backend="QM-RESP",
        )

    atom_charge_rows = [
        {
            "atom_index": i,
            "element": mol_h.GetAtomWithIdx(i).GetSymbol(),
            "atomic_number": atomic_numbers[i],
            "stage1_charge_e": resp_fit["stage1_charges_e"][i],
            "resp_charge_e": resp_fit["charges_e"][i],
        }
        for i in range(mol_h.GetNumAtoms())
    ]
    resp_rel = "resp/resp_charges.json"
    resp_path = out_dir / resp_rel
    resp_payload = {
        "bundle_id": model["bundle_id"],
        "model_name": model["model_name"],
        "smiles": smiles,
        "qm_method": qm_method,
        "psi4_version": psi4_version,
        "conformer_count": conformer_count,
        "expected_formal_charge_e": float(formal_charge),
        "partial_charge_sum_e": resp_fit["partial_charge_sum_e"],
        "charge_conservation_delta_e": resp_fit["charge_conservation_delta_e"],
        "esp_rrms": resp_fit["esp_rrms"],
        "esp_rmse_kcal_mol_e": resp_fit["esp_rmse_kcal_mol_e"],
        "per_conformer_rrms": resp_fit["per_conformer_rrms"],
        "total_grid_points": resp_fit["total_grid_points"],
        "resp_parameters": resp_fit["resp_parameters"],
        "atoms": atom_charge_rows,
    }
    resp_path.write_text(json.dumps(resp_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    artifacts[resp_rel] = _sha256_file(resp_path)

    # 1D QM dihedral torsion scan (default: full 360-deg circle in 30-deg steps)
    scan_rows: list[dict[str, Any]] = []
    for angle in grid_angles:
        smol = Chem.Mol(mol_h)
        measured_angle = _constrain_and_relax(smol, angle, half_window=0.5, force_const=1000.0)
        try:
            sp = _run_psi4_esp_singlepoint(
                smol,
                0,
                formal_charge=formal_charge,
                multiplicity=multiplicity,
                qm_method=qm_method,
                memory=memory,
                num_threads=num_threads,
                grid_bohr=None,
            )
        except Exception as exc:
            raise _make_tool_error(
                f"Psi4 torsion scan failed at {angle:.1f} deg ({type(exc).__name__}: {exc}).",
                error_type="internal",
                retriable=False,
                code="qm_resp_execution_failed",
                backend="Psi4",
            ) from exc
        scan_rows.append({
            "target_angle_deg": round(angle, 2),
            "measured_angle_deg": round(measured_angle, 2),
            "energy_hartree": round(sp["energy_hartree"], 8),
        })

    min_ha = min(r["energy_hartree"] for r in scan_rows)
    for row in scan_rows:
        row["relative_energy_kcal_mol"] = round((row["energy_hartree"] - min_ha) * KCAL_MOL_PER_HARTREE, 4)
    barrier_kcal = max(r["relative_energy_kcal_mol"] for r in scan_rows)
    fourier = _fit_torsion_fourier(
        [r["measured_angle_deg"] for r in scan_rows],
        [r["relative_energy_kcal_mol"] for r in scan_rows],
    )

    scan_json_rel = "torsion_scan/torsion_profile.json"
    scan_json_path = out_dir / scan_json_rel
    scan_payload = {
        "bundle_id": model["bundle_id"],
        "torsion_name": model["torsion_name"],
        "torsion_atom_indices": list(torsion_quad),
        "qm_method": qm_method,
        "psi4_version": psi4_version,
        "scan_point_count": len(scan_rows),
        "barrier_height_kcal_mol": round(barrier_kcal, 4),
        "fourier_fit": fourier,
        "points": scan_rows,
    }
    scan_json_path.write_text(json.dumps(scan_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    artifacts[scan_json_rel] = _sha256_file(scan_json_path)

    scan_csv_rel = "torsion_scan/torsion_profile.csv"
    scan_csv_path = out_dir / scan_csv_rel
    with scan_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["target_angle_deg", "measured_angle_deg", "energy_hartree", "relative_energy_kcal_mol"],
        )
        writer.writeheader()
        writer.writerows(scan_rows)
    artifacts[scan_csv_rel] = _sha256_file(scan_csv_path)

    manifest: dict[str, Any] = {
        "ok": True,
        "code": "ok",
        "bundle_id": model["bundle_id"],
        "model_name": model["model_name"],
        "smiles": smiles,
        "approved": False,
        "review_status": "qm_resp_candidate_ready_for_signoff",
        "qm_method": qm_method,
        "psi4_version": psi4_version,
        "conformer_count": conformer_count,
        "conformer_summaries": conf_summaries,
        "torsion_scan_verified": True,
        "torsion_barrier_kcal_mol": round(barrier_kcal, 4),
        "torsion_fourier_fit": fourier,
        "expected_formal_charge_e": float(formal_charge),
        "partial_charge_sum_e": resp_fit["partial_charge_sum_e"],
        "charge_conservation_delta_e": resp_fit["charge_conservation_delta_e"],
        "charges_verified": True,
        "resp_esp_rrms": resp_fit["esp_rrms"],
        "resp_esp_rmse_kcal_mol_e": resp_fit["esp_rmse_kcal_mol_e"],
        "resp_atoms": atom_charge_rows,
        "output_dir": str(out_dir),
        "artifacts": artifacts,
    }

    validation = validate_qm_resp_signoff_manifest(manifest, root_dir=out_dir)
    if not validation["ok"] or not validation["eligible_for_approval"]:
        raise _make_tool_error(
            f"Generated QM/RESP sign-off manifest failed self-audit: {validation}",
            error_type="internal",
            retriable=False,
            code="qm_resp_signoff_incomplete",
            backend="QM-RESP",
        )

    if promote_approved:
        manifest = promote_qm_resp_signoff_manifest(manifest, root_dir=out_dir, reviewer=reviewer)
        validation = validate_qm_resp_signoff_manifest(manifest, root_dir=out_dir)

    manifest["signoff_validation"] = validation
    manifest_path = out_dir / "qm_resp_signoff_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


__all__ = [
    "QM_RESP_BUNDLE_MODELS",
    "fit_multiconformer_two_stage_resp",
    "run_multiconformer_qm_resp_signoff",
]
