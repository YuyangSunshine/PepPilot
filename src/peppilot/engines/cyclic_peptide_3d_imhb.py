"""Deterministic, leakage-free RDKit + GFN-FF ALPB implicit-solvent 3D conformer-ensemble,
water-vs-chloroform/hexane transfer free-energy, chameleonic 3D-PSA, and IMHB analysis for cyclic peptides.

Features (v2.1.0):
  1. Fixed-seed C++ ETKDGv3 macrocycle conformer embedding (useMacrocycleTorsions=True).
  2. C++ UFF steric/bonded relaxation (zero vacuum electrostatics — no artificial bare-NH collapse).
  3. GFN-FF ALPB implicit-solvent single-point free energies in CHCl3, Water, and Hexane via local xTB
     (pinned OMP_NUM_THREADS=1; graceful dual-dielectric MMFF94 fallback if xtb is absent), yielding:
       - Water -> CHCl3 and Water -> Hexane Boltzmann transfer free energies (kcal/mol)
       - hexane_3d_psa_A2 and delta_3d_psa_water_minus_hexane_A2 (direct chameleonic design checks)
       - Membrane-phase (ALPB-CHCl3) Boltzmann IMHB, exposed amide NH, and 3D polar SASA
       - Unified effective_total_amide_shielded_fraction = (N_subst + IMHB_NH) / N_amide
       - Size-normalized polar_sasa_fraction and ensemble chameleonic 3D-PSA span
  4. Thread-safe canonical-SMILES in-memory cache + Semaphore(3) concurrency cap to prevent CPU
     oversubscription and BioMA task lease timeouts during parallel multi-candidate tool calls.

Pure local physics calculation: zero ML weights, zero training-data overlap.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError

VERSION = "2.1.0"
DEFAULT_NUM_CONFORMERS = 16
DEFAULT_ENERGY_WINDOW_KCAL = 5.0
DEFAULT_RANDOM_SEED = 20260401
DEFAULT_THREADS = 8
MAX_CONCURRENT_3D_EXECUTIONS = 3
MAX_CACHE_ENTRIES = 512
DIELECTRIC_CHCL3 = 4.8
DIELECTRIC_WATER = 78.4
DIELECTRIC_HEXANE = 1.9
EH_TO_KCAL = 627.509474
RT_KCAL_MOL_298K = 0.0019872041 * 298.15  # 0.592485 kcal/mol

# Geometric intramolecular hydrogen bond thresholds
IMHB_MAX_HA_DIST_A = 2.5
IMHB_MAX_DA_DIST_A = 3.5
IMHB_MIN_DHA_ANGLE_DEG = 120.0
IMHB_MIN_GRAPH_BONDS = 3
SASA_EXPOSED_H_THRESHOLD_A2 = 1.0

_XTB_ETOT_RE = re.compile(r"TOTAL ENERGY\s+([-0-9.]+)\s+Eh")
_XTB_GSOLV_RE = re.compile(r"Gsolv\s+([-0-9.]+)\s+Eh")

_CONCURRENCY_SEM = threading.Semaphore(MAX_CONCURRENT_3D_EXECUTIONS)
_CACHE_LOCK = threading.Lock()
_RESULT_CACHE: OrderedDict[tuple[str, int, float, int, bool], dict[str, Any]] = OrderedDict()


def _resolve_smiles_arg(smiles: str | None = None, isomeric_smiles: str | None = None) -> str:
    if isinstance(smiles, str) and smiles.strip():
        return smiles.strip()
    if isinstance(isomeric_smiles, str) and isomeric_smiles.strip():
        return isomeric_smiles.strip()
    return ""


class CyclicPeptide3DIMHBInput(ToolInput):
    smiles: str = Field(
        default="",
        max_length=20000,
        description="One explicit isomeric SMILES for a cyclic/macrocyclic peptide (no tags or labels).",
    )
    isomeric_smiles: str = Field(
        default="",
        max_length=20000,
        description="Optional alias for smiles (explicit isomeric SMILES for a cyclic/macrocyclic peptide).",
    )
    num_conformers: int = Field(
        default=DEFAULT_NUM_CONFORMERS,
        ge=8,
        le=32,
        description="Number of ETKDGv3 macrocycle conformers to embed, UFF-relax, and ALPB-score (default 16, max 32).",
    )
    energy_window_kcal: float = Field(
        default=DEFAULT_ENERGY_WINDOW_KCAL,
        ge=0.5,
        le=20.0,
        description="Low-energy Boltzmann window above phase minimum in kcal/mol (default 5.0).",
    )
    random_seed: int = Field(
        default=DEFAULT_RANDOM_SEED,
        ge=1,
        le=2147483647,
        description="Fixed RDKit ETKDGv3 random seed for deterministic reproducibility.",
    )
    include_hexane: bool = Field(
        default=True,
        description="Also evaluate ALPB-Hexane to output hexane_3d_psa_A2 and delta_3d_psa_water_minus_hexane_A2 (default True).",
    )

    @model_validator(mode="after")
    def _require_any_smiles(self):
        if not _resolve_smiles_arg(self.smiles, self.isomeric_smiles):
            raise ValueError("Provide a non-empty cyclic peptide SMILES via 'smiles' (or 'isomeric_smiles').")
        return self


def _identify_amide_chemistry(mol: Any) -> tuple[set[int], set[int], set[int]]:
    """Return (amide_N_indices, n_substituted_amide_N_indices, n_methyl_amide_N_indices)."""
    from rdkit import Chem

    amide_n: set[int] = set()
    carbonyl_c: set[int] = set()
    for carbon in mol.GetAtoms():
        if carbon.GetAtomicNum() != 6:
            continue
        has_carbonyl_o = any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(carbon).GetAtomicNum() == 8
            for b in carbon.GetBonds()
        )
        if not has_carbonyl_o:
            continue
        for bond in carbon.GetBonds():
            neighbor = bond.GetOtherAtom(carbon)
            if neighbor.GetAtomicNum() == 7 and bond.GetBondType() == Chem.BondType.SINGLE:
                amide_n.add(neighbor.GetIdx())
                carbonyl_c.add(carbon.GetIdx())

    n_subst: set[int] = set()
    n_me: set[int] = set()
    for idx in amide_n:
        nitrogen = mol.GetAtomWithIdx(idx)
        heavy_nbs = [nb for nb in nitrogen.GetNeighbors() if nb.GetAtomicNum() > 1]
        h_nbs = [nb for nb in nitrogen.GetNeighbors() if nb.GetAtomicNum() == 1]
        if len(h_nbs) == 0 and len(heavy_nbs) >= 3:
            n_subst.add(idx)
        for nb in heavy_nbs:
            if nb.GetAtomicNum() != 6 or nb.GetIdx() in carbonyl_c:
                continue
            bond = mol.GetBondBetweenAtoms(idx, nb.GetIdx())
            if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            c_heavy = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() > 1)
            c_h = sum(1 for x in nb.GetNeighbors() if x.GetAtomicNum() == 1)
            if c_heavy == 1 and c_h == 3:
                n_me.add(idx)
    return amide_n, n_subst, n_me


def _identify_donors_and_acceptors(mol: Any, amide_n: set[int]) -> tuple[list[tuple[int, int, bool]], list[int]]:
    """Return donor (D_idx, H_idx, is_amide_nh) pairs and acceptor heavy-atom indices."""
    donors: list[tuple[int, int, bool]] = []
    acceptors: list[int] = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        an = atom.GetAtomicNum()
        if an not in (7, 8):
            continue
        is_amide = idx in amide_n
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() == 1:
                donors.append((idx, nb.GetIdx(), is_amide))
        if (an == 8 and atom.GetFormalCharge() <= 0) or (
            an == 7 and atom.GetFormalCharge() <= 0 and atom.GetTotalDegree() <= 3
        ):
            acceptors.append(idx)
    return donors, acceptors


def _analyze_conformer(
    mol: Any,
    conf_id: int,
    donors: list[tuple[int, int, bool]],
    acceptors: list[int],
    dist_mat: Any,
    radii: list[float],
    sasa_opts: Any,
    polar_atom_indices: set[int],
    total_amide_n: int,
    n_subst_amide_count: int,
    total_amide_nh_h: int,
    tpsa_2d: float,
) -> dict[str, Any]:
    from rdkit.Chem import Descriptors3D, rdFreeSASA

    conf = mol.GetConformer(conf_id)
    coords = conf.GetPositions()

    imhb_pairs = 0
    shielded_donor_h: set[int] = set()
    shielded_amide_nh_h: set[int] = set()

    for d_idx, h_idx, is_amide in donors:
        p_d = coords[d_idx]
        p_h = coords[h_idx]
        u_x, u_y, u_z = p_d[0] - p_h[0], p_d[1] - p_h[1], p_d[2] - p_h[2]
        u_norm = math.sqrt(u_x * u_x + u_y * u_y + u_z * u_z)
        if u_norm < 1e-6:
            continue
        for a_idx in acceptors:
            if a_idx == d_idx or dist_mat[d_idx][a_idx] < IMHB_MIN_GRAPH_BONDS:
                continue
            p_a = coords[a_idx]
            vx, vy, vz = p_a[0] - p_h[0], p_a[1] - p_h[1], p_a[2] - p_h[2]
            ha_dist = math.sqrt(vx * vx + vy * vy + vz * vz)
            if ha_dist > IMHB_MAX_HA_DIST_A or ha_dist < 1e-6:
                continue
            dx, dy, dz = p_a[0] - p_d[0], p_a[1] - p_d[1], p_a[2] - p_d[2]
            da_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if da_dist > IMHB_MAX_DA_DIST_A:
                continue
            cos_ang = max(-1.0, min(1.0, (u_x * vx + u_y * vy + u_z * vz) / (u_norm * ha_dist)))
            if math.degrees(math.acos(cos_ang)) >= IMHB_MIN_DHA_ANGLE_DEG:
                imhb_pairs += 1
                shielded_donor_h.add(h_idx)
                if is_amide:
                    shielded_amide_nh_h.add(h_idx)

    total_sasa = float(rdFreeSASA.CalcSASA(mol, radii, confIdx=conf_id, opts=sasa_opts))
    polar_sasa = sum(float(mol.GetAtomWithIdx(idx).GetProp("SASA")) for idx in polar_atom_indices)
    apolar_sasa = max(0.0, total_sasa - polar_sasa)

    sasa_exposed_amide_nh = 0
    for _, h_idx, is_amide in donors:
        if not is_amide or h_idx in shielded_amide_nh_h:
            continue
        if float(mol.GetAtomWithIdx(h_idx).GetProp("SASA")) > SASA_EXPOSED_H_THRESHOLD_A2:
            sasa_exposed_amide_nh += 1

    amide_shielded_nh = len(shielded_amide_nh_h)
    exposed_amide_nh = max(0, total_amide_nh_h - amide_shielded_nh)
    nh_only_shielded_frac = (amide_shielded_nh / total_amide_nh_h) if total_amide_nh_h > 0 else 1.0
    eff_total_shielded_frac = (
        min(1.0, (n_subst_amide_count + amide_shielded_nh) / total_amide_n) if total_amide_n > 0 else 1.0
    )
    eff_exposed_amide_frac = (exposed_amide_nh / total_amide_n) if total_amide_n > 0 else 0.0
    psa_ratio = (polar_sasa / tpsa_2d) if tpsa_2d > 1e-6 else 0.0
    polar_frac = (polar_sasa / total_sasa) if total_sasa > 1e-6 else 0.0
    rg = float(Descriptors3D.RadiusOfGyration(mol, confId=conf_id))

    return {
        "imhb_count": imhb_pairs,
        "imhb_unique_donor_h": len(shielded_donor_h),
        "amide_nh_imhb_count": amide_shielded_nh,
        "nh_only_imhb_shielded_fraction": nh_only_shielded_frac,
        "effective_total_amide_shielded_fraction": eff_total_shielded_frac,
        "effective_exposed_amide_fraction": eff_exposed_amide_frac,
        "exposed_amide_nh_count": exposed_amide_nh,
        "sasa_exposed_amide_nh_count": sasa_exposed_amide_nh,
        "polar_sasa_A2": polar_sasa,
        "total_sasa_A2": total_sasa,
        "apolar_sasa_A2": apolar_sasa,
        "polar_sasa_fraction": polar_frac,
        "psa_3d_to_2d_tpsa_ratio": psa_ratio,
        "radius_of_gyration_A": rg,
    }


def _xtb_gfnff_alpb_single_point(
    xtb_bin: str, mol: Any, conf_id: int, charge: int, solvent: str
) -> tuple[float | None, float | None]:
    """Run deterministic single-point GFN-FF ALPB calculation in water, chcl3, or hexane."""
    conf = mol.GetConformer(conf_id)
    lines = [str(mol.GetNumAtoms()), "mol"]
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")
    xyz_text = "\n".join(lines) + "\n"

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    with tempfile.TemporaryDirectory(prefix="bioma_alpb_") as td:
        xyz_path = Path(td) / "mol.xyz"
        xyz_path.write_text(xyz_text, encoding="utf-8")
        proc = subprocess.run(
            [xtb_bin, str(xyz_path), "--chrg", str(charge), "--gfnff", "--alpb", solvent, "-P", "1"],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            return None, None
        m_tot = _XTB_ETOT_RE.search(proc.stdout)
        m_solv = _XTB_GSOLV_RE.search(proc.stdout)
        e_tot = float(m_tot.group(1)) * EH_TO_KCAL if m_tot else None
        g_solv = float(m_solv.group(1)) * EH_TO_KCAL if m_solv else None
        return e_tot, g_solv


def _mmff_dielectric_energies(mol: Any, conf_ids: list[int], dielectric: float) -> list[tuple[int, float]]:
    """Fallback single-point MMFF94(dielectric) scoring when xtb binary is unavailable."""
    from rdkit.Chem import AllChem

    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    if props is None:
        return []
    props.SetMMFFDielectricConstant(float(dielectric))
    out: list[tuple[int, float]] = []
    for cid in conf_ids:
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
        if ff is not None:
            e = float(ff.CalcEnergy())
            if math.isfinite(e):
                out.append((cid, e))
    return out


def _boltzmann_summary(
    entries: list[tuple[float, dict[str, Any]]],
    energy_window_kcal: float,
) -> tuple[dict[str, Any], int, float, float]:
    """Compute Boltzmann-weighted metrics over entries within energy_window_kcal of minimum."""
    entries_sorted = sorted(entries, key=lambda x: x[0])
    e_min = entries_sorted[0][0]
    in_win = [(e, m) for e, m in entries_sorted if (e - e_min) <= energy_window_kcal]
    raw_w = [math.exp(-(e - e_min) / RT_KCAL_MOL_298K) for e, _ in in_win]
    z = sum(raw_w)
    ws = [w / z for w in raw_w]

    def _bm(key: str, digits: int = 3) -> float:
        return round(sum(w * m[key] for (_, m), w in zip(in_win, ws)), digits)

    summary = {
        "imhb_count_mean": _bm("imhb_count", 3),
        "amide_nh_imhb_count_mean": _bm("amide_nh_imhb_count", 3),
        "effective_total_amide_shielded_fraction": _bm("effective_total_amide_shielded_fraction", 4),
        "effective_exposed_amide_fraction": _bm("effective_exposed_amide_fraction", 4),
        "nh_only_imhb_shielded_fraction": _bm("nh_only_imhb_shielded_fraction", 4),
        "exposed_amide_nh_count_mean": _bm("exposed_amide_nh_count", 3),
        "sasa_exposed_amide_nh_count_mean": _bm("sasa_exposed_amide_nh_count", 3),
        "polar_sasa_A2": _bm("polar_sasa_A2", 2),
        "total_sasa_A2": _bm("total_sasa_A2", 2),
        "apolar_sasa_A2": _bm("apolar_sasa_A2", 2),
        "polar_sasa_fraction": _bm("polar_sasa_fraction", 4),
        "psa_3d_to_2d_tpsa_ratio": _bm("psa_3d_to_2d_tpsa_ratio", 4),
        "radius_of_gyration_A": _bm("radius_of_gyration_A", 3),
    }
    return summary, len(in_win), e_min, in_win[-1][0]


def _effective_free_energy(energies: list[float]) -> float:
    e_min = min(energies)
    return e_min - RT_KCAL_MOL_298K * math.log(sum(math.exp(-(e - e_min) / RT_KCAL_MOL_298K) for e in energies))


def _calculate_uncached(
    mol_2d: Any,
    canonical: str,
    num_conformers: int,
    energy_window_kcal: float,
    random_seed: int,
    include_hexane: bool,
) -> dict[str, Any]:
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdFreeSASA, rdMolDescriptors

    tpsa_2d = float(rdMolDescriptors.CalcTPSA(mol_2d))
    rings = [list(r) for r in Chem.GetSymmSSSR(mol_2d)]
    largest_ring = max(map(len, rings), default=0)

    mol = Chem.AddHs(mol_2d)
    amide_n, n_subst_n, n_me_n = _identify_amide_chemistry(mol)
    donors, acceptors = _identify_donors_and_acceptors(mol, amide_n)
    total_amide_n = len(amide_n)
    n_subst_count = len(n_subst_n)
    n_me_count = len(n_me_n)
    total_amide_nh_h = sum(1 for _, _, is_amide in donors if is_amide)
    chem_nme_frac = (n_me_count / total_amide_n) if total_amide_n > 0 else 0.0
    chem_nsubst_frac = (n_subst_count / total_amide_n) if total_amide_n > 0 else 0.0
    dist_mat = Chem.GetDistanceMatrix(mol)

    params = AllChem.ETKDGv3()
    params.useMacrocycleTorsions = True
    params.useBasicKnowledge = True
    params.randomSeed = random_seed
    params.numThreads = DEFAULT_THREADS
    params.pruneRmsThresh = -1.0

    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    used_random_coords = False
    if not conf_ids:
        params.useRandomCoords = True
        used_random_coords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params))
    if not conf_ids:
        raise ValueError("RDKit ETKDGv3 failed to embed any 3D conformers for this molecule.")

    # Pure C++ UFF relaxation (steric/bonded only; zero vacuum electrostatic collapse of bare NHs)
    uff_res = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=DEFAULT_THREADS, maxIters=150)
    valid_cids = [
        int(cid)
        for cid, (not_conv, energy) in zip(conf_ids, uff_res)
        if not_conv != -1 and math.isfinite(float(energy))
    ]
    if not valid_cids:
        valid_cids = [int(cid) for cid in conf_ids]

    radii = list(rdFreeSASA.classifyAtoms(mol))
    sasa_opts = rdFreeSASA.SASAOpts(
        rdFreeSASA.SASAAlgorithm.ShrakeRupley, rdFreeSASA.SASAClassifier.Protor
    )
    polar_atom_indices: set[int] = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() in (7, 8)
        or (atom.GetAtomicNum() == 1 and any(nb.GetAtomicNum() in (7, 8) for nb in atom.GetNeighbors()))
    }

    conf_metrics = {
        cid: _analyze_conformer(
            mol, cid, donors, acceptors, dist_mat, radii, sasa_opts,
            polar_atom_indices, total_amide_n, n_subst_count, total_amide_nh_h, tpsa_2d,
        )
        for cid in valid_cids
    }

    # GFN-FF ALPB implicit-solvent single-point scoring across CHCl3, Water, and optionally Hexane
    xtb_bin = shutil.which("xtb")
    charge = Chem.GetFormalCharge(mol)
    solvents = ("chcl3", "water", "hexane") if include_hexane else ("chcl3", "water")
    n_solv = len(solvents)

    alpb_entries: dict[str, list[tuple[float, dict[str, Any]]]] = {s: [] for s in solvents}
    gsolv_diffs_chcl3: list[float] = []
    solvation_backend = "rdkit-mmff94-dielectric"

    if xtb_bin is not None:
        jobs = [(cid, solv) for cid in valid_cids for solv in solvents]
        with ThreadPoolExecutor(max_workers=min(DEFAULT_THREADS, len(jobs))) as pool:
            xtb_out = list(pool.map(lambda j: _xtb_gfnff_alpb_single_point(xtb_bin, mol, j[0], charge, j[1]), jobs))
        for idx, cid in enumerate(valid_cids):
            slice_out = xtb_out[n_solv * idx : n_solv * (idx + 1)]
            if all(e is not None for e, _ in slice_out):
                for s_idx, solv in enumerate(solvents):
                    e_val, _ = slice_out[s_idx]
                    alpb_entries[solv].append((float(e_val), conf_metrics[cid]))
                gsc, gsw = slice_out[0][1], slice_out[1][1]
                if gsc is not None and gsw is not None:
                    gsolv_diffs_chcl3.append(gsc - gsw)

    if alpb_entries["chcl3"] and alpb_entries["water"]:
        solvation_backend = "xtb-gfnff-alpb"
        ch_entries = alpb_entries["chcl3"]
        wa_entries = alpb_entries["water"]
        hx_entries = alpb_entries["hexane"] if include_hexane and alpb_entries.get("hexane") else []
    else:
        ch_mmff = _mmff_dielectric_energies(mol, valid_cids, DIELECTRIC_CHCL3)
        wa_mmff = _mmff_dielectric_energies(mol, valid_cids, DIELECTRIC_WATER)
        hx_mmff = _mmff_dielectric_energies(mol, valid_cids, DIELECTRIC_HEXANE) if include_hexane else []
        if ch_mmff and wa_mmff:
            ch_entries = [(e, conf_metrics[cid]) for cid, e in ch_mmff]
            wa_entries = [(e, conf_metrics[cid]) for cid, e in wa_mmff]
            hx_entries = [(e, conf_metrics[cid]) for cid, e in hx_mmff] if hx_mmff else []
        else:
            solvation_backend = "rdkit-uff-steric"
            ch_entries = [
                (float(energy), conf_metrics[cid])
                for cid, (_, energy) in zip(conf_ids, uff_res)
                if cid in conf_metrics
            ]
            wa_entries = ch_entries
            hx_entries = ch_entries if include_hexane else []

    membrane_boltz, n_win_ch, e_min_ch, e_max_ch = _boltzmann_summary(ch_entries, energy_window_kcal)
    water_boltz, n_win_wa, _, _ = _boltzmann_summary(wa_entries, energy_window_kcal)
    g_eff_chcl3 = _effective_free_energy([e for e, _ in ch_entries])
    g_eff_water = _effective_free_energy([e for e, _ in wa_entries])
    dg_transfer_chcl3 = g_eff_chcl3 - g_eff_water
    best_wa_idx = min(range(len(wa_entries)), key=lambda i: wa_entries[i][0])
    reorg_kcal = max(0.0, ch_entries[best_wa_idx][0] - e_min_ch)

    hexane_3d_psa = None
    delta_3d_psa_water_minus_hexane = None
    dg_transfer_hexane = None
    hexane_imhb_mean = None
    hexane_exposed_nh = None
    if hx_entries:
        hex_boltz, _, _, _ = _boltzmann_summary(hx_entries, energy_window_kcal)
        g_eff_hex = _effective_free_energy([e for e, _ in hx_entries])
        dg_transfer_hexane = round(g_eff_hex - g_eff_water, 3)
        hexane_3d_psa = hex_boltz["polar_sasa_A2"]
        delta_3d_psa_water_minus_hexane = round(water_boltz["polar_sasa_A2"] - hexane_3d_psa, 2)
        hexane_imhb_mean = hex_boltz["imhb_count_mean"]
        hexane_exposed_nh = hex_boltz["exposed_amide_nh_count_mean"]

    all_list = [conf_metrics[cid] for cid in valid_cids]
    min_pol = min(m["polar_sasa_A2"] for m in all_list)
    max_pol = max(m["polar_sasa_A2"] for m in all_list)
    chameleonic_span = round(max_pol - min_pol, 2)

    solvent_contrast = {
        "backend": solvation_backend,
        "dg_transfer_water_to_chcl3_kcal": round(dg_transfer_chcl3, 3),
        "dg_transfer_per_heavy_atom_kcal": round(dg_transfer_chcl3 / max(1, mol_2d.GetNumHeavyAtoms()), 4),
        "dg_transfer_water_to_hexane_kcal": dg_transfer_hexane,
        "min_gsolv_chcl3_minus_water_kcal": round(min(gsolv_diffs_chcl3), 3) if gsolv_diffs_chcl3 else None,
        "conformational_reorg_water_to_chcl3_kcal": round(reorg_kcal, 3),
        "water_phase_polar_sasa_A2": water_boltz["polar_sasa_A2"],
        "water_phase_imhb_count_mean": water_boltz["imhb_count_mean"],
        "membrane_phase_polar_sasa_A2": membrane_boltz["polar_sasa_A2"],
        "membrane_phase_imhb_count_mean": membrane_boltz["imhb_count_mean"],
        "chameleonic_polar_sasa_drop_water_to_chcl3_A2": round(
            water_boltz["polar_sasa_A2"] - membrane_boltz["polar_sasa_A2"], 2
        ),
        "hexane_3d_psa_A2": hexane_3d_psa,
        "delta_3d_psa_water_minus_hexane_A2": delta_3d_psa_water_minus_hexane,
        "hexane_imhb_count_mean": hexane_imhb_mean,
        "hexane_exposed_amide_nh_count_mean": hexane_exposed_nh,
        "chameleonic_max_minus_min_polar_sasa_A2": chameleonic_span,
        "pool_size_scored": len(ch_entries),
    }

    gmin_e, gmin_m = min(ch_entries, key=lambda x: x[0])
    global_min_conformer = {
        "energy_kcal": round(gmin_e, 3),
        "imhb_count": int(gmin_m["imhb_count"]),
        "amide_nh_imhb_count": int(gmin_m["amide_nh_imhb_count"]),
        "effective_total_amide_shielded_fraction": round(gmin_m["effective_total_amide_shielded_fraction"], 4),
        "nh_only_imhb_shielded_fraction": round(gmin_m["nh_only_imhb_shielded_fraction"], 4),
        "exposed_amide_nh_count": int(gmin_m["exposed_amide_nh_count"]),
        "polar_sasa_A2": round(gmin_m["polar_sasa_A2"], 2),
        "polar_sasa_fraction": round(gmin_m["polar_sasa_fraction"], 4),
        "radius_of_gyration_A": round(gmin_m["radius_of_gyration_A"], 3),
    }

    chameleonic_range_all_confs = {
        "min_polar_sasa_A2": round(min_pol, 2),
        "max_polar_sasa_A2": round(max_pol, 2),
        "delta_polar_sasa_A2": chameleonic_span,
        "max_imhb_count": int(max(m["imhb_count"] for m in all_list)),
        "max_effective_total_amide_shielded_fraction": round(
            max(m["effective_total_amide_shielded_fraction"] for m in all_list), 4
        ),
        "min_exposed_amide_nh_count": int(min(m["exposed_amide_nh_count"] for m in all_list)),
        "min_radius_of_gyration_A": round(min(m["radius_of_gyration_A"] for m in all_list), 3),
        "max_radius_of_gyration_A": round(max(m["radius_of_gyration_A"] for m in all_list), 3),
    }

    return {
        "status": "ok",
        "tool": "analyze_cyclic_peptide_3d_imhb",
        "version": VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "canonical_smiles": canonical,
        "amide_shielding_summary": {
            "chemical_n_me_amide_fraction": round(chem_nme_frac, 4),
            "chemical_n_substituted_amide_fraction": round(chem_nsubst_frac, 4),
            "effective_total_amide_shielded_fraction": membrane_boltz["effective_total_amide_shielded_fraction"],
            "effective_exposed_amide_fraction": membrane_boltz["effective_exposed_amide_fraction"],
            "membrane_polar_sasa_fraction": membrane_boltz["polar_sasa_fraction"],
            "dg_transfer_water_to_chcl3_kcal": solvent_contrast["dg_transfer_water_to_chcl3_kcal"],
            "hexane_3d_psa_A2": hexane_3d_psa,
            "delta_3d_psa_water_minus_hexane_A2": delta_3d_psa_water_minus_hexane,
            "chameleonic_max_minus_min_polar_sasa_A2": chameleonic_span,
        },
        "descriptors_2d_ref": {
            "TPSA_2D_A2": round(tpsa_2d, 2),
            "AmideNitrogenCount": total_amide_n,
            "NMeAmideCount": n_me_count,
            "NSubstitutedAmideCount": n_subst_count,
            "AmideNHHydrogenCount": total_amide_nh_h,
            "HeavyAtomCount": mol_2d.GetNumHeavyAtoms(),
            "LargestSymmSSSRRingSize": largest_ring,
        },
        "solvent_contrast": solvent_contrast,
        "boltzmann_membrane_chcl3": membrane_boltz,
        "global_min_conformer": global_min_conformer,
        "chameleonic_range_all_confs": chameleonic_range_all_confs,
        "ensemble": {
            "embedding": "ETKDGv3(useMacrocycleTorsions=True)",
            "relaxation": "UFF(steric-only, zero vacuum electrostatics)",
            "used_random_coords_fallback": used_random_coords,
            "solvation_backend": solvation_backend,
            "include_hexane": include_hexane,
            "random_seed": random_seed,
            "num_requested": num_conformers,
            "num_embedded": len(conf_ids),
            "num_valid": len(valid_cids),
            "energy_window_kcal": energy_window_kcal,
            "num_in_window_chcl3": n_win_ch,
            "num_in_window_water": n_win_wa,
            "e_min_chcl3_kcal": round(e_min_ch, 3),
            "e_max_window_chcl3_kcal": round(e_max_ch, 3),
        },
        "interpretation_hierarchy": [
            "1. Pure PAMPA / Passive Permeability: prioritize higher chemical_n_me_amide_fraction, higher effective_total_amide_shielded_fraction ((N_subst + IMHB_NH)/N_amide), more negative dg_transfer_water_to_chcl3_kcal, and lower size-normalized membrane_polar_sasa_fraction (especially for Caco-2).",
            "2. Chameleonic Design (bRo5): DO NOT over-N-methylate! Retain 3-4 strategic unmethylated NHs + D-Pro/D-Leu beta-turn inducers so hexane_3d_psa_A2 <= 120 A^2 while maximizing delta_3d_psa_water_minus_hexane_A2 and chameleonic_max_minus_min_polar_sasa_A2 (>= 18 A^2).",
            "3. Matched-NMe / Isomer Tie-Breaker: ONLY when two cyclic peptides have comparable chemical_n_me_amide_fraction (|delta| < 0.08) and similar size should nh_only_imhb_shielded_fraction or raw imhb_count_mean break ties.",
        ],
        "criteria": {
            "imhb_max_HA_distance_A": IMHB_MAX_HA_DIST_A,
            "imhb_max_DA_distance_A": IMHB_MAX_DA_DIST_A,
            "imhb_min_DHA_angle_deg": IMHB_MIN_DHA_ANGLE_DEG,
            "imhb_min_graph_separation_bonds": IMHB_MIN_GRAPH_BONDS,
            "boltzmann_temperature_K": 298.15,
            "sasa_algorithm": "rdFreeSASA ShrakeRupley (Protor radii)",
        },
        "limitations": [
            "Pure local continuum-solvent physics calculation (zero ML weights or training-set overlap); not a direct experimental PAMPA/Caco-2 readout.",
            "Implicit ALPB models capture thermodynamic water->CHCl3/Hexane transfer and membrane-phase IMHB, but not active efflux (P-gp), paracellular transport, or kinetic conformational barriers.",
        ],
    }


def _calculate(
    smiles: str,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    energy_window_kcal: float = DEFAULT_ENERGY_WINDOW_KCAL,
    random_seed: int = DEFAULT_RANDOM_SEED,
    include_hexane: bool = True,
) -> dict[str, Any]:
    from rdkit import Chem

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("smiles must be a nonempty string.")
    if not (8 <= int(num_conformers) <= 64):
        raise ValueError("num_conformers must be between 8 and 64.")
    if not (0.5 <= float(energy_window_kcal) <= 20.0):
        raise ValueError("energy_window_kcal must be between 0.5 and 20.0.")
    if not (1 <= int(random_seed) <= 2147483647):
        raise ValueError("random_seed must be a positive 32-bit integer.")

    num_conformers = int(num_conformers)
    energy_window_kcal = float(energy_window_kcal)
    random_seed = int(random_seed)
    include_hexane = bool(include_hexane)

    mol_raw = Chem.MolFromSmiles(smiles)
    if mol_raw is None:
        raise ValueError("Invalid molecular SMILES.")
    if mol_raw.GetNumHeavyAtoms() > 1500:
        raise ValueError("Molecule exceeds 1500 heavy atoms.")
    if len(Chem.GetMolFrags(mol_raw)) != 1:
        raise ValueError("Expected one connected molecular graph.")

    mol_2d = Chem.RemoveHs(mol_raw)
    canonical = Chem.MolToSmiles(mol_2d, canonical=True, isomericSmiles=True)
    cache_key = (canonical, num_conformers, round(energy_window_kcal, 4), random_seed, include_hexane)

    with _CACHE_LOCK:
        cached = _RESULT_CACHE.get(cache_key)
        if cached is not None:
            _RESULT_CACHE.move_to_end(cache_key)
            base_body = copy.deepcopy(cached)
        else:
            base_body = None

    if base_body is None:
        with _CONCURRENCY_SEM:
            # Double-check cache after acquiring semaphore in case another thread just computed it
            with _CACHE_LOCK:
                cached = _RESULT_CACHE.get(cache_key)
                if cached is not None:
                    _RESULT_CACHE.move_to_end(cache_key)
                    base_body = copy.deepcopy(cached)
            if base_body is None:
                computed = _calculate_uncached(
                    mol_2d=mol_2d,
                    canonical=canonical,
                    num_conformers=num_conformers,
                    energy_window_kcal=energy_window_kcal,
                    random_seed=random_seed,
                    include_hexane=include_hexane,
                )
                with _CACHE_LOCK:
                    _RESULT_CACHE[cache_key] = copy.deepcopy(computed)
                    _RESULT_CACHE.move_to_end(cache_key)
                    while len(_RESULT_CACHE) > MAX_CACHE_ENTRIES:
                        _RESULT_CACHE.popitem(last=False)
                base_body = computed

    base_body["source_smiles_sha256"] = hashlib.sha256(smiles.encode()).hexdigest()
    base_body["evidence_id"] = "calculation:sha256:" + hashlib.sha256(
        json.dumps(base_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return base_body


def validate_cyclic_peptide_3d_imhb(result: Any, arguments: dict) -> bool:
    """Fail-closed deterministic recomputation validator."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        if not isinstance(parsed, dict):
            return False
        smiles = _resolve_smiles_arg(arguments.get("smiles"), arguments.get("isomeric_smiles"))
        if not smiles:
            return False
        num_conformers = int(arguments.get("num_conformers", DEFAULT_NUM_CONFORMERS))
        energy_window_kcal = float(arguments.get("energy_window_kcal", DEFAULT_ENERGY_WINDOW_KCAL))
        random_seed = int(arguments.get("random_seed", DEFAULT_RANDOM_SEED))
        include_hexane = bool(arguments.get("include_hexane", True))
        return parsed == _calculate(
            smiles=smiles,
            num_conformers=num_conformers,
            energy_window_kcal=energy_window_kcal,
            random_seed=random_seed,
            include_hexane=include_hexane,
        )
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name="analyze_cyclic_peptide_3d_imhb",
    description=(
        "Deterministic local RDKit + GFN-FF ALPB implicit-solvent 3D conformer-ensemble physics analysis "
        "for cyclic/macrocyclic peptides (ETKDGv3 macrocycle torsions + UFF steric relaxation + "
        "GFN-FF ALPB water/CHCl3/hexane contrast, canonical-SMILES cached, zero training data): computes "
        "dG_transfer(water->CHCl3 & water->hexane), hexane_3d_psa_A2, delta_3d_psa_water_minus_hexane_A2, "
        "unified effective_total_amide_shielded_fraction, size-normalized polar_sasa_fraction, IMHB, and Rg."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=CyclicPeptide3DIMHBInput,
    tags=["rdkit", "xtb", "alpb", "hexane", "cyclic-peptide", "3d", "imhb", "sasa", "pampa", "chameleonic"],
    result_kind="calculation",
    result_validator=validate_cyclic_peptide_3d_imhb,
)
def analyze_cyclic_peptide_3d_imhb(
    smiles: str = "",
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    energy_window_kcal: float = DEFAULT_ENERGY_WINDOW_KCAL,
    random_seed: int = DEFAULT_RANDOM_SEED,
    include_hexane: bool = True,
    isomeric_smiles: str = "",
) -> str:
    try:
        resolved = _resolve_smiles_arg(smiles, isomeric_smiles)
        return json.dumps(
            _calculate(
                smiles=resolved,
                num_conformers=num_conformers,
                energy_window_kcal=energy_window_kcal,
                random_seed=random_seed,
                include_hexane=include_hexane,
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
    except ImportError as exc:
        raise ToolError(
            "RDKit unavailable in this interpreter; use the pinned PepPilot runtime.",
            error_type="unavailable",
            retriable=False,
            backend="RDKit",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="RDKit") from exc
