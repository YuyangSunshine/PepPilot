"""Local Amber ff14SB + OpenMM GBn2 implicit-solvent 3D folding/MD evaluation for linear peptides.

Builds an all-atom peptide structure with AmberTools ``tleap`` (supporting free or C-terminal
amidated ``-NH2`` termini and ideal alpha-helix or extended beta-strand starting geometry),
runs energy minimization and short Langevin MD in OpenMM GBn2 implicit solvent (0.15 M salt)
on CUDA (or CPU fallback), and extracts real 3D physical observables:
  - Potential energy (initial, minimized, post-MD, per-residue)
  - 3D Ramachandran secondary-structure fractions (helix / beta / coil) from actual (phi, psi)
  - 3D radius of gyration (Rg), end-to-end distance, and Shrake-Rupley polar/apolar SASA
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError

from .peptide_biophysics import _clean_sequence, _resolve_sequences_arg

VERSION = "1.0.0"

_AA3: dict[str, str] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIE", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

_POLAR_ELEMENTS = frozenset({"N", "O", "S"})
_MD_SEMAPHORE = threading.Semaphore(2)


def _find_tleap() -> str:
    env_bin = Path(sys.executable).resolve().parent / "tleap"
    if env_bin.is_file() and os.access(env_bin, os.X_OK):
        return str(env_bin)
    found = shutil.which("tleap")
    if found:
        return found
    raise ToolError(
        "AmberTools `tleap` executable not found in this Python environment or PATH.",
        error_type="unavailable",
        retriable=False,
        backend="OpenMM/AmberTools",
    )


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm_b1 = float(np.linalg.norm(b1))
    if norm_b1 < 1e-8:
        return 0.0
    b1 = b1 / norm_b1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.degrees(math.atan2(y, x))


def _compute_3d_metrics_from_pdb(pdb_path: Path, seq_len: int) -> dict[str, Any]:
    """Compute exact 3D Ramachandran secondary structure, Rg, end-to-end distance, and Shrake-Rupley SASA."""
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pep", str(pdb_path))
    model = next(structure.get_models())

    # Collect canonical amino-acid residues (exclude NHE cap)
    residues = [r for r in model.get_residues() if r.get_resname().strip() != "NHE"]
    n_res = len(residues)

    # Backbone (phi, psi) torsion classification
    n_helix = n_beta = n_coil = 0
    for i in range(1, n_res - 1):
        prev_r, cur_r, next_r = residues[i - 1], residues[i], residues[i + 1]
        if not all(k in cur_r for k in ("N", "CA", "C")) or "C" not in prev_r or "N" not in next_r:
            n_coil += 1
            continue
        phi = _dihedral_deg(
            prev_r["C"].get_coord(),
            cur_r["N"].get_coord(),
            cur_r["CA"].get_coord(),
            cur_r["C"].get_coord(),
        )
        psi = _dihedral_deg(
            cur_r["N"].get_coord(),
            cur_r["CA"].get_coord(),
            cur_r["C"].get_coord(),
            next_r["N"].get_coord(),
        )
        if -100.0 <= phi <= -30.0 and -75.0 <= psi <= -5.0:
            n_helix += 1
        elif -180.0 <= phi <= -60.0 and (90.0 <= psi <= 180.0 or -180.0 <= psi <= -150.0):
            n_beta += 1
        else:
            n_coil += 1

    interior = max(1, n_helix + n_beta + n_coil)
    helix_frac = round(n_helix / interior, 3)
    beta_frac = round(n_beta / interior, 3)
    coil_frac = round(max(0.0, 1.0 - helix_frac - beta_frac), 3)

    # Heavy-atom Rg and CA end-to-end distance
    heavy_coords = []
    ca_coords = []
    for r in residues:
        if "CA" in r:
            ca_coords.append(r["CA"].get_coord())
        for atom in r.get_atoms():
            elem = (atom.element or atom.get_name()[0]).strip().upper()
            if elem != "H":
                heavy_coords.append(atom.get_coord())
    pts = np.asarray(heavy_coords, dtype=float)
    centroid = pts.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((pts - centroid) ** 2, axis=1))))
    end_to_end = float(np.linalg.norm(ca_coords[-1] - ca_coords[0])) if len(ca_coords) >= 2 else 0.0

    # Shrake-Rupley SASA (A^2) split into polar (N/O/S) vs apolar (C/others)
    sr = ShrakeRupley(n_points=100)
    sr.compute(model, level="A")
    polar_sasa = 0.0
    apolar_sasa = 0.0
    for atom in model.get_atoms():
        sasa = float(getattr(atom, "sasa", 0.0) or 0.0)
        elem = (atom.element or atom.get_name()[0]).strip().upper()
        if elem == "H":
            # Attribute polar-H to polar SASA if named H/HN/HG/HH/HD2/HE2/HZ
            aname = atom.get_name().strip().upper()
            if aname.startswith(("H", "1H", "2H", "3H")) and not aname.startswith(("HA", "HB")):
                polar_sasa += sasa
            else:
                apolar_sasa += sasa
        elif elem in _POLAR_ELEMENTS:
            polar_sasa += sasa
        else:
            apolar_sasa += sasa
    total_sasa = polar_sasa + apolar_sasa

    return {
        "residues_modeled": n_res,
        "helix_fraction_3d": helix_frac,
        "beta_fraction_3d": beta_frac,
        "coil_fraction_3d": coil_frac,
        "rg_A": round(rg, 3),
        "end_to_end_A": round(end_to_end, 3),
        "total_sasa_A2": round(total_sasa, 2),
        "polar_sasa_A2": round(polar_sasa, 2),
        "apolar_sasa_A2": round(apolar_sasa, 2),
        "apolar_sasa_fraction": round(apolar_sasa / max(total_sasa, 1e-6), 3),
    }


def _select_openmm_platform():
    import openmm

    pref = os.environ.get("BIOMA_OPENMM_PLATFORM", "").strip()
    names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if pref and pref in names:
        return openmm.Platform.getPlatformByName(pref), pref
    for cand in ("CUDA", "OpenCL", "CPU", "Reference"):
        if cand in names:
            return openmm.Platform.getPlatformByName(cand), cand
    return openmm.Platform.getPlatformByName("Reference"), "Reference"


def _run_openmm_single(
    seq: str,
    *,
    c_terminus: str,
    initial_conformation: str,
    md_ps: float,
    temperature_k: float,
    seed: int,
    tleap_bin: str,
) -> dict[str, Any]:
    import openmm
    from openmm import app, unit

    n = len(seq)
    if not (4 <= n <= 50):
        raise ValueError(f"Peptide length {n} out of supported 3D MD window [4, 50].")

    res_tokens = [_AA3[c] for c in seq]
    if c_terminus == "amidated":
        res_tokens.append("NHE")

    if initial_conformation == "alpha_helix":
        phi_deg, psi_deg = -57.0, -47.0
    else:
        phi_deg, psi_deg = -135.0, 135.0

    with tempfile.TemporaryDirectory(prefix="bioma_openmm_") as tmp:
        td = Path(tmp)
        leap_in = (
            "source leaprc.protein.ff14SB\n"
            f"pep = sequence {{ {' '.join(res_tokens)} }}\n"
            f'impose pep {{ 1 {n} }} {{ {{ "N" "CA" "C" "N" {psi_deg:.1f} }} {{ "C" "N" "CA" "C" {phi_deg:.1f} }} }}\n'
            "set default PBradii mbondi3\n"
            f"saveamberparm pep {td}/pep.prmtop {td}/pep.inpcrd\n"
            "quit\n"
        )
        (td / "leap.in").write_text(leap_in, encoding="utf-8")
        proc = subprocess.run(
            [tleap_bin, "-f", str(td / "leap.in")],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        prmtop_path = td / "pep.prmtop"
        inpcrd_path = td / "pep.inpcrd"
        if proc.returncode != 0 or not prmtop_path.is_file() or not inpcrd_path.is_file():
            raise RuntimeError(f"tleap failed: {(proc.stderr or proc.stdout)[-400:]}")

        prmtop = app.AmberPrmtopFile(str(prmtop_path))
        inpcrd = app.AmberInpcrdFile(str(inpcrd_path))
        system = prmtop.createSystem(
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds,
            implicitSolvent=app.GBn2,
            implicitSolventSaltConc=0.15 * unit.molar,
        )
        integrator = openmm.LangevinMiddleIntegrator(
            float(temperature_k) * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picoseconds,
        )
        integrator.setRandomNumberSeed(int(seed))
        platform, plat_name = _select_openmm_platform()
        sim = app.Simulation(prmtop.topology, system, integrator, platform)
        sim.context.setPositions(inpcrd.positions)

        e_init = float(
            sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        )
        sim.minimizeEnergy(maxIterations=500)
        e_min = float(
            sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        )

        n_steps = max(0, round(float(md_ps) / 0.002))
        if n_steps > 0:
            sim.context.setVelocitiesToTemperature(float(temperature_k) * unit.kelvin, int(seed))
            sim.step(n_steps)
        final_state = sim.context.getState(getEnergy=True, getPositions=True)
        e_md = float(final_state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))

        out_pdb = td / "post_md.pdb"
        with out_pdb.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(prmtop.topology, final_state.getPositions(), fh)

        geom = _compute_3d_metrics_from_pdb(out_pdb, n)

    return {
        "sequence": seq,
        "length": n,
        "c_terminus": c_terminus,
        "initial_conformation": initial_conformation,
        "platform": plat_name,
        "md_ps": round(float(md_ps), 2),
        "e_init_kj_mol": round(e_init, 2),
        "e_minimized_kj_mol": round(e_min, 2),
        "e_post_md_kj_mol": round(e_md, 2),
        "e_per_res_kj_mol": round(e_md / n, 2),
        **geom,
    }


class PeptideOpenMMInput(ToolInput):
    sequences: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="1 to 4 canonical linear peptide sequences (4-50 aa) to simulate in OpenMM GBn2 implicit solvent.",
    )
    sequence: str = Field(
        default="",
        max_length=50,
        description="Optional single-sequence alias for sequences=[sequence].",
    )
    labels: list[str] = Field(default_factory=list, description="Optional labels matching sequences.")
    c_terminus: Literal["free", "amidated"] = Field(
        default="free",
        description="C-terminal state: 'free' (-COOH) or 'amidated' (-NH2 via Amber NHE cap).",
    )
    initial_conformation: Literal["alpha_helix", "beta_strand"] = Field(
        default="alpha_helix",
        description="Starting backbone conformation before minimization and MD ('alpha_helix' or 'beta_strand').",
    )
    md_ps: float = Field(
        default=10.0,
        ge=0.0,
        le=50.0,
        description="Short Langevin MD duration in picoseconds after energy minimization (default 10 ps; 0 = minimize only).",
    )
    temperature_k: float = Field(default=300.0, ge=250.0, le=400.0, description="Simulation temperature in Kelvin.")
    seed: int = Field(default=42, ge=1, le=999999, description="Deterministic Langevin thermostat random seed.")

    @model_validator(mode="after")
    def _require_any_sequence(self):
        resolved = _resolve_sequences_arg(self.sequences, self.sequence)
        if not (1 <= len(resolved) <= 4):
            raise ValueError("Provide 1 to 4 sequences via 'sequences' (or a single 'sequence').")
        return self


def validate_peptide_3d_openmm(result: Any, arguments: dict) -> bool:
    """Fail-closed physical invariant & sequence-correspondence validator for simulate_peptide_3d_openmm."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        if not isinstance(parsed, dict) or parsed.get("status") != "ok":
            return False
        if parsed.get("tool") != "simulate_peptide_3d_openmm":
            return False
        resolved = [_clean_sequence(s) for s in _resolve_sequences_arg(arguments.get("sequences"), arguments.get("sequence"))]
        items = parsed.get("items")
        if not isinstance(items, list) or len(items) != len(resolved):
            return False
        for seq, it in zip(resolved, items, strict=True):
            if not isinstance(it, dict) or it.get("sequence") != seq or it.get("length") != len(seq):
                return False
            for k in (
                "e_init_kj_mol",
                "e_minimized_kj_mol",
                "e_post_md_kj_mol",
                "rg_A",
                "total_sasa_A2",
                "polar_sasa_A2",
                "apolar_sasa_A2",
                "helix_fraction_3d",
                "beta_fraction_3d",
                "coil_fraction_3d",
            ):
                v = it.get(k)
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                    return False
            if float(it["e_minimized_kj_mol"]) > float(it["e_init_kj_mol"]) + 1.0:
                return False
            if float(it["rg_A"]) <= 0.0 or float(it["total_sasa_A2"]) <= 0.0:
                return False
            frac_sum = float(it["helix_fraction_3d"]) + float(it["beta_fraction_3d"]) + float(it["coil_fraction_3d"])
            if not (0.98 <= frac_sum <= 1.02):
                return False
        ev_id = str(parsed.get("evidence_id") or "")
        if not ev_id.startswith("prediction:sha256:"):
            return False
        check_body = {k: v for k, v in parsed.items() if k != "evidence_id"}
        expected_ev = "prediction:sha256:" + hashlib.sha256(
            json.dumps(check_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        return ev_id == expected_ev
    except (ValueError, TypeError, KeyError):
        return False


@peppilot_tool(
    name="simulate_peptide_3d_openmm",
    description=(
        "Run real local Amber ff14SB + OpenMM GBn2 implicit-solvent (0.15 M salt) energy minimization and short "
        "300 K Langevin MD (default 10 ps on CUDA/CPU) for 1-4 linear peptides (4-50 aa, free or C-amidated -NH2). "
        "Returns real 3D potential energies, actual 3D Ramachandran (phi, psi) helix/beta/coil retention fractions, "
        "3D radius of gyration (Rg), end-to-end distance, and Shrake-Rupley polar/apolar 3D SASA."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=PeptideOpenMMInput,
    tags=["peptide", "3d", "openmm", "amber", "md", "implicit-solvent", "helix", "sasa", "structure"],
    result_kind="computed_prediction",
    result_validator=validate_peptide_3d_openmm,
)
def simulate_peptide_3d_openmm(
    sequences: list[str] | None = None,
    labels: list[str] | None = None,
    c_terminus: Literal["free", "amidated"] = "free",
    initial_conformation: Literal["alpha_helix", "beta_strand"] = "alpha_helix",
    md_ps: float = 10.0,
    temperature_k: float = 300.0,
    seed: int = 42,
    sequence: str = "",
) -> str:
    try:
        raw_seqs = _resolve_sequences_arg(sequences, sequence)
        if not (1 <= len(raw_seqs) <= 4):
            raise ValueError("Provide 1 to 4 linear peptide sequences.")
        cleaned = [_clean_sequence(s) for s in raw_seqs]
        tleap_bin = _find_tleap()
    except ValueError as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="OpenMM/AmberTools") from exc

    resolved_labels = (
        [str(x) for x in labels[: len(cleaned)]] + [str(i + 1) for i in range(len(labels), len(cleaned))]
        if labels
        else [str(i + 1) for i in range(len(cleaned))]
    )

    items: list[dict[str, Any]] = []
    try:
        with _MD_SEMAPHORE:
            for idx, (lbl, seq) in enumerate(zip(resolved_labels, cleaned, strict=True), start=1):
                rec = _run_openmm_single(
                    seq,
                    c_terminus=c_terminus,
                    initial_conformation=initial_conformation,
                    md_ps=md_ps,
                    temperature_k=temperature_k,
                    seed=seed,
                    tleap_bin=tleap_bin,
                )
                rec["index"] = idx
                rec["label"] = lbl
                items.append(rec)
    except ToolError:
        raise
    except ImportError as exc:
        raise ToolError(
            f"OpenMM or BioPython unavailable in this environment: {exc}",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM/AmberTools",
        ) from exc
    except Exception as exc:
        raise ToolError(
            f"OpenMM implicit-solvent simulation failed: {exc}",
            error_type="execution_error",
            retriable=False,
            backend="OpenMM/AmberTools",
        ) from exc

    body: dict[str, Any] = {
        "status": "ok",
        "tool": "simulate_peptide_3d_openmm",
        "version": VERSION,
        "forcefield": "amber14SB+GBn2(0.15M_salt)",
        "c_terminus": c_terminus,
        "initial_conformation": initial_conformation,
        "md_ps": round(float(md_ps), 2),
        "count": len(items),
        "items": items,
        "evidence_scope": (
            "Short-timescale implicit-solvent atomistic MD (Amber ff14SB + GBn2, 300 K) measuring local 3D "
            "conformational stability, helix retention, and 3D polar/apolar SASA. Does not simulate explicit lipid bilayers."
        ),
    }
    body["evidence_id"] = "prediction:sha256:" + hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return json.dumps(body, ensure_ascii=False, sort_keys=True)
