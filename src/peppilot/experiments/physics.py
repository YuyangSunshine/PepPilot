"""Development evaluators that preserve the compiled molecular graph.

The reference-pose profile aligns a generated conformer to an experimental
lead. It is a cheap diagnostic, not docking, binding affinity or independent
terminal validation. Both profiles are deliberately ineligible for frozen
paper-test success claims until a separate protocol is calibrated.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..chemistry.notation import CompiledPeptide, parse_notation
from ..design.mcts_physics import evaluate_rdkit_3d_physics

DEVELOPMENT_PROFILES = {"rdkit_3d_development", "reference_pose_development"}


def _smiles_identity(mol: Any) -> str:
    from rdkit import Chem
    return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True, isomericSmiles=True)


def graph_check(sdf_path: str | Path, expected_smiles: str) -> dict[str, Any]:
    from rdkit import Chem

    molecules = list(Chem.SDMolSupplier(str(sdf_path), removeHs=False))
    if len(molecules) != 1 or molecules[0] is None:
        return {"passed": False, "reason": "unreadable_or_multiple_sdf_molecules"}
    mol = molecules[0]
    expected = Chem.MolFromSmiles(expected_smiles)
    same_graph = expected is not None and _smiles_identity(mol) == _smiles_identity(expected)
    geometry_copy = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(geometry_copy, replaceExistingTags=True)
    stereo_3d = expected is not None and _smiles_identity(geometry_copy) == _smiles_identity(expected)
    return {
        "passed": bool(same_graph and stereo_3d),
        "graph_and_stereo_tags_match": bool(same_graph),
        "stereochemistry_from_coordinates_matches": bool(stereo_3d),
    }


def _read_receptor(path: Path):
    import numpy as np
    from rdkit import Chem

    coords, radii, residues = [], [], []
    table = Chem.GetPeriodicTable()
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        if line[16:17] not in {" ", "A"}:
            continue
        element = line[76:78].strip().title() if len(line) >= 78 else ""
        if not element:
            element = line[12:16].strip().lstrip("0123456789")[:1].title()
        if element in {"H", "D"}:
            continue
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        radii.append(table.GetRvdw(table.GetAtomicNumber(element)))
        residues.append(f"{line[21:22]}:{line[22:26].strip()}{line[26:27].strip()}:{line[17:20].strip()}")
    if not coords:
        raise ValueError("Receptor PDB contains no usable heavy atoms")
    return np.asarray(coords), np.asarray(radii), residues


def reference_pose_diagnostics(
    sdf_path: Path,
    reference_sdf: Path,
    receptor_path: Path,
    aligned_path: Path,
) -> dict[str, Any]:
    """Rigid common-subgraph alignment followed by continuous pocket checks."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFMCS, rdMolAlign

    candidate = next(iter(Chem.SDMolSupplier(str(sdf_path), removeHs=True)), None)
    reference = next(iter(Chem.SDMolSupplier(str(reference_sdf), removeHs=True)), None)
    if candidate is None or reference is None:
        raise ValueError("Candidate or reference SDF is unreadable")
    common = rdFMCS.FindMCS(
        [candidate, reference], timeout=5, ringMatchesRingOnly=True,
        completeRingsOnly=False, bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        matchValences=False, matchChiralTag=False,
    )
    if common.canceled:
        return {"status": "not_evaluated", "reason": "common_subgraph_timeout"}
    query = Chem.MolFromSmarts(common.smartsString)
    if query is None or common.numAtoms < 6:
        return {"status": "not_evaluated", "reason": "insufficient_common_subgraph"}
    candidate_match = candidate.GetSubstructMatch(query)
    reference_match = reference.GetSubstructMatch(query)
    atom_map = list(zip(candidate_match, reference_match))
    # The deterministic first common match is recorded; symmetric mappings can
    # be ambiguous and must not be presented as a unique binding pose.
    rmsd = rdMolAlign.AlignMol(candidate, reference, atomMap=atom_map)
    aligned_path.parent.mkdir(parents=True, exist_ok=True)
    with Chem.SDWriter(str(aligned_path)) as writer:
        writer.write(candidate)
    rec_xyz, rec_radii, residues = _read_receptor(receptor_path)
    cand_xyz = np.asarray(candidate.GetConformer().GetPositions())
    ref_xyz = np.asarray(reference.GetConformer().GetPositions())
    distances = np.linalg.norm(cand_xyz[:, None, :] - rec_xyz[None, :, :], axis=2)
    ref_distances = np.linalg.norm(ref_xyz[:, None, :] - rec_xyz[None, :, :], axis=2)
    table = Chem.GetPeriodicTable()
    cand_radii = np.asarray([table.GetRvdw(atom.GetAtomicNum()) for atom in candidate.GetAtoms()])
    ratio = distances / (cand_radii[:, None] + rec_radii[None, :])
    ref_contacts = {residues[i] for i in np.where(ref_distances.min(axis=0) <= 4.5)[0]}
    cand_contacts = {residues[i] for i in np.where(distances.min(axis=0) <= 4.5)[0]}
    severe_clashes = int((ratio < 0.75).sum())
    recall = len(ref_contacts & cand_contacts) / len(ref_contacts) if ref_contacts else None
    return {
        "status": "ok", "method": "rigid_common_subgraph_alignment",
        "aligned_sdf_path": str(aligned_path), "mapped_atom_count": len(atom_map),
        "reference_atom_fraction": len(atom_map) / reference.GetNumAtoms(),
        "atom_map": atom_map, "mapping_policy": "deterministic_first_match",
        "alignment_rmsd_angstrom": float(rmsd),
        "reference_contact_residues": sorted(ref_contacts),
        "retained_contact_residues": sorted(ref_contacts & cand_contacts),
        "residue_contact_recall_4_5A": recall,
        "severe_clashing_atom_pairs": severe_clashes,
        "min_vdw_distance_ratio": float(ratio.min()),
        "interpretation": "development_pose_diagnostic_not_binding_prediction",
    }


class DevelopmentEvaluator:
    def __init__(self, task: Any, settings: dict[str, Any], *, seed: int, output_dir: Path):
        self.task = task
        self.profile = str(settings.get("scoring_profile", "rdkit_3d_development"))
        if self.profile not in DEVELOPMENT_PROFILES:
            raise ValueError(f"Unqualified scoring profile: {self.profile}")
        self.seed = seed
        self.output_dir = output_dir
        self.num_conformers = int(settings.get("num_conformers", 4))
        self.max_iters = int(settings.get("max_forcefield_iterations", 250))
        if not 1 <= self.num_conformers <= 16 or not 1 <= self.max_iters <= 1000:
            raise ValueError("Conformer/forcefield settings outside the supported development range")
        self.reference_sdf = task.context.get("reference_sdf")
        if self.profile == "reference_pose_development":
            if not task.receptor_path or not self.reference_sdf:
                raise ValueError("Reference-pose profile needs receptor_path and context.reference_sdf")
            for value in (task.receptor_path, self.reference_sdf):
                if not Path(value).is_file():
                    raise FileNotFoundError(value)

    def evaluate(self, compiled: CompiledPeptide, *, validation: bool = False) -> dict[str, Any]:
        dest = self.output_dir / ("validation" if validation else "search") / compiled.chemical_hash
        dest.mkdir(parents=True, exist_ok=True)
        # Validation uses an explicitly different seed, but remains an in-loop
        # conformer replicate. It is not the blinded terminal experiment.
        seed = self.seed + (1_000_003 if validation else 0)
        metrics = evaluate_rdkit_3d_physics(
            compiled, seed=seed, num_conformers=self.num_conformers,
            max_iters=self.max_iters, sdf_path=dest / "candidate.sdf",
        )
        dev = metrics.pop("developability")
        reward = float(metrics["physics_reward"])
        artifacts: dict[str, str] = {}
        identity = {"passed": False, "reason": "no_conformer_artifact"}
        if metrics.get("sdf_path"):
            artifacts["sdf_path"] = metrics["sdf_path"]
            identity = graph_check(metrics["sdf_path"], compiled.isomeric_smiles)
            if self.profile == "reference_pose_development":
                pocket = reference_pose_diagnostics(
                    Path(metrics["sdf_path"]), Path(self.reference_sdf),
                    Path(self.task.receptor_path), dest / "aligned_candidate.sdf",
                )
                metrics["reference_pose"] = pocket
                if pocket["status"] == "ok" and pocket["residue_contact_recall_4_5A"] is not None:
                    # Frozen development proxy only; weights are public and
                    # common across all methods, never fitted on test outcomes.
                    reward = (
                        0.40 * reward
                        + 0.40 * pocket["residue_contact_recall_4_5A"]
                        + 0.20 * math.exp(-0.1 * pocket["severe_clashing_atom_pairs"])
                    )
                    artifacts["aligned_sdf_path"] = pocket["aligned_sdf_path"]
                else:
                    # Do not quietly fall back to a target-free reward.
                    reward = 0.0
        if not identity["passed"]:
            reward = 0.0
        metrics["graph_check"] = identity
        metrics["scoring_profile"] = self.profile
        metrics["terminal_validation_status"] = "not_run"
        metrics["evaluation_role"] = "in_loop_conformer_replicate" if validation else "search_proxy"
        metrics["artifacts"] = artifacts
        return {
            "reward": float(reward), "gp_uncertainty": 0.0,
            "developability": dev, "physics_metrics": metrics,
        }
