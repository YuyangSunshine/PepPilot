#!/usr/bin/env python3
"""Prepare development materials from observed cyclic peptide complexes.

This script checks source identity and coordinates. It does not measure binding,
run a design method, or assign a blinded test split. Downloaded datasets and
derived coordinates live under data/raw and data/derived, both ignored by Git.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import ssl
import sys
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

CYCLIC_REPO = "novonordisk-research/CycPepBenchmark"
CYCLIC_COMMIT = "3191b55d5db571b207386f5239b168a869ba6dbc"
CYCLIC_SOURCE_SHA256 = {
    "README.md": "42fa6644fba91d2ede4a25fa167ed921036b2d2124643d9d17fa2d93205f0afb",
    "LICENSE": "1825dda83bc4cedc8fbd4a646941ab913b733b4831f97fba788a5f01150ca599",
    "Dataset/data.csv": "d56a2845beb03af6c2b9648121fc303fce3e91c7c5573ea35ccdb910ed7e1143",
    "Dataset/pdbs.zip": "af171ccbed06d138893e431dc16399a7e3f1c5037db2c7a6359f3a00b248c3f1",
}
PROPEDIA_COMMIT = "89145f31aa752cc18a867b4d7357719bc7f9d751"
PROPEDIA_METADATA_SHA256 = "c55fcb159691d4370f7894667ce69499a549d12c028dff05dec1511131794a86"
AA3 = dict(zip(
    ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
     "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"),
    "ARNDCQEGHILKMFPSTWYV",
))
WATER = {"HOH", "DOD", "WAT"}


class SourceAuditError(ValueError):
    """A source does not satisfy a declared development-material requirement."""


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def download_public(url: str, destination: Path) -> None:
    """Use normal certificate verification, including the managed proxy CA."""
    certificate = os.environ.get("CODEX_PROXY_CERT")
    context = ssl.create_default_context(cafile=certificate or None)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.download")
    with urllib.request.urlopen(url, context=context, timeout=60) as response:
        with temporary.open("wb") as output:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                output.write(chunk)
    temporary.replace(destination)


def fetch_cyclic_sources(directory: Path) -> None:
    for name in ("README.md", "LICENSE", "Dataset/data.csv", "Dataset/pdbs.zip"):
        destination = directory / name
        if not destination.exists():
            download_public(
                f"https://raw.githubusercontent.com/{CYCLIC_REPO}/{CYCLIC_COMMIT}/{name}",
                destination,
            )


def verify_cyclic_sources(directory: Path) -> None:
    for name, expected in CYCLIC_SOURCE_SHA256.items():
        path = directory / name
        if not path.is_file() or file_digest(path) != expected:
            raise SourceAuditError(f"Source file does not match pinned commit: {name}")


def read_index(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        required = {"name", "pdb", "sequence", "fasta", "smiles", "included_in_pdb",
                    "binder_chain", "target_chain", "target_sequence"}
        if not required <= set(reader.fieldnames or ()):
            raise SourceAuditError("Cyclic source index is missing required columns")
        rows = list(reader)
    names = [row["name"] for row in rows]
    if len(names) != len(set(names)):
        raise SourceAuditError("Duplicate source row names")
    return rows


def observed_complex_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Exclude monomers and analogs whose own structure was not observed."""
    return [row for row in rows if row["target_sequence"].strip()
            and row["included_in_pdb"].upper() == "TRUE"]


def source_index_audit(rows: list[dict[str, str]]) -> dict:
    observed = observed_complex_rows(rows)
    keys = {(r["pdb"], r["binder_chain"], r["target_chain"]) for r in observed}
    return {
        "total_index_rows": len(rows),
        "rows_without_target": sum(not r["target_sequence"].strip() for r in rows),
        "rows_with_target": sum(bool(r["target_sequence"].strip()) for r in rows),
        "target_rows_with_observed_own_pose": len(observed),
        "target_rows_without_observed_own_pose": sum(
            bool(r["target_sequence"].strip()) and r["included_in_pdb"].upper() != "TRUE"
            for r in rows
        ),
        "unique_observed_complexes_after_representation_deduplication": len(keys),
        "unique_exact_target_sequences_in_observed_complexes": len({
            row["target_sequence"] for row in observed
        }),
        "interpretation": (
            "FASTA and SMILES rows for the same pose are not independent tasks. "
            "Exact sequence counts are not independent protein-family counts. "
            "Rows without their own observed pose cannot supply experimental starting coordinates."
        ),
        "affinity_columns_used": False,
    }


def _xyz(line: str) -> tuple[float, float, float]:
    return tuple(float(line[start:start + 8]) for start in (30, 38, 46))


def select_atoms(lines: list[str], chains: set[str]) -> tuple[list[str], dict]:
    """Select heavy atoms, keeping altloc A (or blank) without mixing A/B."""
    atoms = []
    excluded_alternates = 0
    encountered = set()
    for line in lines:
        if not line.startswith(("ATOM  ", "HETATM")) or line[21:22] not in chains:
            continue
        if line[17:20].strip() in WATER or line[76:78].strip() in {"H", "D"}:
            continue
        if line[16:17] not in {" ", "A"}:
            excluded_alternates += 1
            continue
        identity = (line[21:22], line[22:27], line[12:16])
        if identity in encountered:
            raise SourceAuditError(f"Duplicate atom after altloc selection: {identity}")
        encountered.add(identity)
        atoms.append(line[:16] + " " + line[17:])
    if not atoms:
        raise SourceAuditError(f"No heavy atoms found for chains {sorted(chains)}")
    present = {line[21:22] for line in atoms}
    if present != chains:
        raise SourceAuditError(f"Missing requested chains: {sorted(chains - present)}")
    return atoms, {"altloc_policy": "blank or A; reject duplicate atom keys",
                   "discarded_altloc_atoms": excluded_alternates}


def pdb_block(lines: list[str], atoms: list[str]) -> str:
    atom_ids = {int(line[6:11]) for line in atoms}
    chains = {line[21:22] for line in atoms}
    links = [line for line in lines if line.startswith("LINK  ")
             and line[21:22] in chains and line[51:52] in chains]
    disulfides = [line for line in lines if line.startswith("SSBOND")
                  and line[15:16] in chains and line[29:30] in chains]
    connects = []
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        ids = [int(line[i:i + 5]) for i in range(6, len(line), 5) if line[i:i + 5].strip()]
        if ids and ids[0] in atom_ids:
            kept = [number for number in ids[1:] if number in atom_ids]
            if kept:
                connects.append("CONECT" + "".join(f"{number:5d}" for number in [ids[0], *kept]))
    return "\n".join([*disulfides, *links, *atoms, *connects, "END"]) + "\n"


def source_notation(row: dict, lines: list[str], atoms: list[str], has_author_smiles: bool) -> tuple[str, dict]:
    """Recover only canonical residues, explicit caps and audited closure types."""
    residues = list(dict.fromkeys((line[17:20].strip(), line[22:26].strip(), line[26:27])
                                 for line in atoms))
    codes = [name for name, _, _ in residues]
    if any(name not in {*AA3, "ACE", "NH2"} for name in codes):
        raise SourceAuditError("Unsupported source residue/covalent adduct: "
                               + ",".join(sorted(set(codes) - {*AA3, "ACE", "NH2"})))
    n_cap = codes[0] == "ACE"
    c_cap = codes[-1] == "NH2"
    core = residues[int(n_cap):len(residues) - int(c_cap) or None]
    if any(name not in AA3 for name, _, _ in core):
        raise SourceAuditError("Terminal cap found within peptide backbone")
    sequence = "".join(AA3[name] for name, _, _ in core)
    if row["fasta"].upper() != "TRUE" or sequence != row["sequence"]:
        raise SourceAuditError("Observed peptide residue sequence does not match a FASTA source row")
    positions = {(number, insertion): i + 1 for i, (_, number, insertion) in enumerate(core)}
    chain = row["binder_chain"]
    pairs = []
    for line in lines:
        if line.startswith("SSBOND") and line[15:16] == chain and line[29:30] == chain:
            left = (line[17:21].strip(), line[21:22])
            right = (line[31:35].strip(), line[35:36])
            if left not in positions or right not in positions:
                raise SourceAuditError("Disulfide endpoints are absent from observed peptide")
            pairs.append(tuple(sorted((positions[left], positions[right]))))
    pairs = sorted(set(pairs))
    first_n = next(line for line in atoms if line[22:26].strip() == core[0][1]
                   and line[26:27] == core[0][2] and line[12:16].strip() == "N")
    last_c = next(line for line in atoms if line[22:26].strip() == core[-1][1]
                  and line[26:27] == core[-1][2] and line[12:16].strip() == "C")
    closure_distance = math.dist(_xyz(first_n), _xyz(last_c))
    explicit_head_tail = False
    for line in lines:
        if not line.startswith("LINK  ") or line[21:22] != chain or line[51:52] != chain:
            continue
        endpoints = {(line[12:16].strip(), line[22:26].strip(), line[26:27]),
                     (line[42:46].strip(), line[52:56].strip(), line[56:57])}
        if endpoints == {("N", core[0][1], core[0][2]), ("C", core[-1][1], core[-1][2])}:
            explicit_head_tail = True
    head_tail = not n_cap and not c_cap and not pairs and (
        explicit_head_tail or (has_author_smiles and 1.15 <= closure_distance <= 1.60)
    )
    if head_tail and not 1.15 <= closure_distance <= 1.60:
        raise SourceAuditError("Head-to-tail LINK has an implausible observed bond length")
    tokens = list(sequence)
    for group, (left, right) in enumerate(pairs, 1):
        if tokens[left - 1] != "C" or tokens[right - 1] != "C":
            raise SourceAuditError("Declared disulfide endpoints are not cysteines")
        tokens[left - 1] += f"({group},3)"
        tokens[right - 1] += f"({group},3)"
    notation = "-".join(tokens)
    if head_tail:
        notation = f"cyclo({notation})"
    else:
        notation = ("ac-" if n_cap else "") + notation + ("-nh2" if c_cap else "")
    return notation, {
        "head_to_tail": head_tail, "explicit_head_to_tail_link": explicit_head_tail,
        "end_to_end_N_C_distance_angstrom": round(closure_distance, 4),
        "disulfide_positions": [list(pair) for pair in pairs],
        "fixed_positions": sorted({position for pair in pairs for position in pair}),
        "n_cap": "head_to_tail_amide" if head_tail else ("acetylated" if n_cap else "free"),
        "c_cap": "head_to_tail_amide" if head_tail else ("primary_amide" if c_cap else "free"),
        "source_residue_numbers": [number + insertion.strip() for _, number, insertion in core],
    }


def verify_coordinate_graph(notation: str, ligand_pdb: str, author_smiles: str | None):
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from peppilot.chemistry.notation import parse_notation

    compiled = parse_notation(notation, pH=7.4, verify_rdkit=True)
    template = Chem.MolFromSmiles(compiled.isomeric_smiles)
    reference = Chem.MolFromSmiles(author_smiles) if author_smiles else None
    if author_smiles and reference is None:
        raise SourceAuditError("Author-supplied reference SMILES does not parse")
    if reference is not None:
        uncharger = rdMolStandardize.Uncharger()
        if Chem.MolToSmiles(uncharger.uncharge(template), True) != Chem.MolToSmiles(uncharger.uncharge(reference), True):
            raise SourceAuditError("BILN and author SMILES differ after protonation-only normalization")
    source = Chem.MolFromPDBBlock(ligand_pdb, sanitize=False, removeHs=True, proximityBonding=True)
    if source is None:
        raise SourceAuditError("RDKit cannot read experimental ligand coordinates")
    # Never delete terminal OXT atoms or extra bonds merely to obtain a match.
    if (source.GetNumAtoms(), source.GetNumBonds()) != (template.GetNumAtoms(), template.GetNumBonds()):
        raise SourceAuditError(
            f"Source/template graph-size mismatch: atoms {source.GetNumAtoms()}/{template.GetNumAtoms()}, "
            f"bonds {source.GetNumBonds()}/{template.GetNumBonds()}"
        )
    try:
        with rdBase.BlockLogs():
            molecule = AllChem.AssignBondOrdersFromTemplate(template, source)
        Chem.AssignAtomChiralTagsFromStructure(molecule, confId=0, replaceExistingTags=True)
        Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    except Exception as error:
        raise SourceAuditError(f"Experimental connectivity cannot match template: {error}") from error
    if Chem.MolToSmiles(molecule, True) != Chem.MolToSmiles(template, True):
        raise SourceAuditError("Experimental-coordinate stereochemistry differs from the compiled peptide")
    atom_map = []
    for atom in molecule.GetAtoms():
        info = atom.GetPDBResidueInfo()
        atom_map.append({"index": atom.GetIdx(), "name": info.GetName().strip(),
                         "residue_name": info.GetResidueName().strip(),
                         "residue_number": info.GetResidueNumber(), "chain": info.GetChainId(),
                         "serial_number": info.GetSerialNumber()})
    return molecule, {
        "status": "source_graph_verified", "parent_notation": notation,
        "compiled_smiles": compiled.isomeric_smiles, "compiled_charge": Chem.GetFormalCharge(template),
        "source_smiles": author_smiles,
        "source_smiles_charge": Chem.GetFormalCharge(reference) if reference is not None else None,
        "neutral_parent_smiles_equal": True if reference is not None else None,
        "identity_normalization": "RDKit Uncharger only; chirality retained; no tautomer normalization",
        "source_coordinate_stereochemistry_matches_compiled": True,
        "pdb_heavy_atom_count": molecule.GetNumAtoms(), "pdb_bond_count": molecule.GetNumBonds(),
        "oxt_atoms_present": sum(atom["name"] == "OXT" for atom in atom_map),
        "atom_map": atom_map,
        "not_validated": ["binding affinity", "design improvement", "production MD admission"],
    }


def nearby_omitted_atoms(lines: list[str], ligand_atoms: list[str], retained_chains: set[str]) -> list[dict]:
    import numpy as np
    others = [line for line in lines if line.startswith(("ATOM  ", "HETATM"))
              and line[21:22] not in retained_chains and line[17:20].strip() not in WATER
              and line[16:17] in {" ", "A"} and line[76:78].strip() not in {"H", "D"}]
    if not others:
        return []
    ligand_xyz = np.asarray([_xyz(line) for line in ligand_atoms])
    other_xyz = np.asarray([_xyz(line) for line in others])
    distance = np.sqrt(((other_xyz[:, None, :] - ligand_xyz[None, :, :]) ** 2).sum(-1)).min(1)
    return [{"chain": line[21:22], "residue": line[17:20].strip(),
             "number": line[22:27].strip(), "atom": line[12:16].strip(),
             "distance_angstrom": round(float(value), 4)}
            for line, value in zip(others, distance) if value < 4.5]


def prepare_one(selection: dict, rows: list[dict], archive: zipfile.ZipFile,
                derived_dir: Path, manifest_dir: Path) -> tuple[dict, dict]:
    from rdkit import Chem
    name = selection["source_row"]
    row = next((candidate for candidate in rows if candidate["name"] == name), None)
    if row is None or row not in observed_complex_rows(rows):
        raise SourceAuditError("Requested row does not have its own observed target-bound pose")
    if not re.fullmatch(r"pdbs/[a-zA-Z0-9]{4}\.pdb", row["pdb"]):
        raise SourceAuditError("Only explicitly indexed public four-character PDB structures are eligible")
    if not re.fullmatch(r"[A-Za-z0-9]", row["binder_chain"]):
        raise SourceAuditError("A single explicit peptide chain is required")
    targets = set(row["target_chain"].split("+"))
    if any(not re.fullmatch(r"[A-Za-z0-9]", chain) for chain in targets):
        raise SourceAuditError("Unsupported receptor chain selector")
    lines = archive.read(row["pdb"]).decode("utf-8").splitlines()
    if sum(line.startswith("MODEL ") for line in lines) > 1:
        raise SourceAuditError("Multiple structural models require an explicit model-selection policy")
    ligand_atoms, altloc = select_atoms(lines, {row["binder_chain"]})
    receptor_atoms, receptor_altloc = select_atoms(lines, targets)
    author_rows = [candidate for candidate in rows if candidate["pdb"] == row["pdb"]
                   and candidate["binder_chain"] == row["binder_chain"]
                   and candidate["smiles"].upper() == "TRUE"
                   and candidate["included_in_pdb"].upper() == "TRUE"]
    if len(author_rows) > 1:
        raise SourceAuditError("Ambiguous author reference SMILES for the same source pose")
    author_smiles = author_rows[0]["sequence"] if author_rows else None
    notation, topology = source_notation(row, lines, ligand_atoms, author_smiles is not None)
    ligand_block = pdb_block(lines, ligand_atoms)
    molecule, chemistry = verify_coordinate_graph(notation, ligand_block, author_smiles)
    omitted = nearby_omitted_atoms(lines, ligand_atoms, targets | {row["binder_chain"]})
    if omitted:
        raise SourceAuditError(f"Unselected nonwater environment has {len(omitted)} atoms within 4.5 A; chain policy needs review")
    output_dir = derived_dir / name
    output_dir.mkdir(parents=True, exist_ok=True)
    write_text(output_dir / "complex.pdb", "\n".join(lines) + "\n")
    write_text(output_dir / "ligand.pdb", ligand_block)
    write_text(output_dir / "receptor.pdb", pdb_block(lines, receptor_atoms))
    molecule.SetProp("_Name", f"{name}: experimental ligand coordinates, verified bond orders")
    molecule.SetProp("source_pdb", Path(row["pdb"]).stem.upper())
    molecule.SetProp("source_chain", row["binder_chain"])
    molecule.SetProp("parent_notation", notation)
    molecule.SetProp("protonation_policy", "PepPilot pH 7.4; source identity checked without tautomer normalization")
    temporary_sdf = output_dir / ".reference.sdf.tmp"
    with Chem.SDWriter(str(temporary_sdf)) as writer:
        writer.write(molecule)
    # RDKit's writer header otherwise contains the wall-clock generation time.
    sdf_lines = temporary_sdf.read_text(encoding="utf-8").splitlines()
    sdf_lines[1] = "     RDKit          3D"
    temporary_sdf.write_text("\n".join(sdf_lines) + "\n", encoding="utf-8")
    temporary_sdf.replace(output_dir / "reference.sdf")
    chemistry.update(topology)
    chemistry.update(altloc)
    chemistry["receptor_altloc"] = receptor_altloc
    write_json(output_dir / "chemical_validation.json", chemistry)
    provenance = {
        "repository": CYCLIC_REPO, "commit": CYCLIC_COMMIT, "source_row": name,
        "source_smiles_row": author_rows[0]["name"] if author_rows else None,
        "indexed_reference_member": row["pdb"],
        "reference_coordinate_type": "observed experimental complex; not a predicted Results structure",
        "index_url": f"https://github.com/{CYCLIC_REPO}/blob/{CYCLIC_COMMIT}/Dataset/data.csv",
        "pdb_url": f"https://www.rcsb.org/structure/{Path(row['pdb']).stem.upper()}",
        "source_complex_sha256": file_digest(output_dir / "complex.pdb"),
        "affinity_values_used": False,
    }
    write_json(output_dir / "source.json", provenance)
    relative = lambda filename: Path(os.path.relpath(output_dir / filename, manifest_dir)).as_posix()
    task = {
        "task_id": f"cycpep-dev-{name}", "parent_notation": notation,
        "receptor_path": relative("receptor.pdb"),
        "objectives": [{"metric": "proxy_reward", "direction": "maximize", "unit": "arbitrary_proxy"}],
        "fixed_positions": topology["fixed_positions"],
        "allowed_edit_types": ["canonical", "d_inversion", "n_methyl", "nnaa"],
        "max_edit_depth": 3, "require_noncanonical_edit": True,
        "required_checks": ["chemical_identity", "task_constraints", "required_modification", "conformer_geometry"],
        "batch_size": 8, "max_search_batches": 4, "max_steps": 12, "top_k": 3,
        "context": {
            "reference_sdf": relative("reference.sdf"), "reference_complex_path": relative("complex.pdb"),
            "peptide_chain": row["binder_chain"], "target_chains": sorted(targets),
            "target_name": selection["target_name"], "source_pdb": Path(row["pdb"]).stem.upper(),
            "evaluation_profile": "reference_pose_development",
            "design_goal": "Introduce a supported noncanonical edit while preserving the source topology and plausible target contacts.",
            "evidence_scope": "Computational development task; no experimental activity label for generated candidates.",
        },
        "metadata": {
            "split": "development", "family_id": selection["family_id"],
            "path_base": "task_json_directory", "readiness": "development_geometry_ready",
            "search_backend_qualified": False,
            "requires_crosslink_aware_search": bool(topology["disulfide_positions"]),
            "production_md_ready": False, "provenance": provenance,
            "chemical_validation_path": relative("chemical_validation.json"),
            "input_sha256": {
                "receptor_path": file_digest(output_dir / "receptor.pdb"),
                "reference_sdf": file_digest(output_dir / "reference.sdf"),
            },
            "errors": [], "initial_noncanonical_requirement_met": False,
        },
    }
    audit = {"source_row": name, "status": "development_geometry_ready",
             "family_id": selection["family_id"], "parent_notation": notation,
             "peptide_heavy_atoms": len(ligand_atoms), "receptor_heavy_atoms": len(receptor_atoms),
             "disulfide_count": len(topology["disulfide_positions"]), "head_to_tail": topology["head_to_tail"],
             "observed_coordinate_stereochemistry_verified": True,
             "author_smiles_available": author_smiles is not None}
    return task, audit


def rebase_task_paths(task: dict, old_base: Path, new_base: Path) -> dict:
    """Write the same admitted task relative to a different task JSON folder."""
    rebased = copy.deepcopy(task)
    relative = lambda value: Path(os.path.relpath((old_base / value).resolve(), new_base)).as_posix()
    rebased["receptor_path"] = relative(task["receptor_path"])
    for name in ("reference_sdf", "reference_complex_path"):
        rebased["context"][name] = relative(task["context"][name])
    rebased["metadata"]["chemical_validation_path"] = relative(task["metadata"]["chemical_validation_path"])
    return rebased


def propedia_metadata_audit(path: Path) -> dict:
    if file_digest(path) != PROPEDIA_METADATA_SHA256:
        raise SourceAuditError("Propedia input differs from the pinned source snapshot")
    eligible = []
    total = 0
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter=";"):
            total += 1
            peptide, receptor = row["PEPTIDE_SEQ"], row["PROTEIN_SEQ"]
            try:
                resolution = float(row["RESOLUTION"])
            except (ValueError, TypeError):
                continue
            if (row["STRUCTURE_METHOD"] == "X-RAY DIFFRACTION"
                    and 0 < resolution <= 3.0 and 6 <= len(peptide) <= 20
                    and 50 < len(receptor) <= 700
                    and set(peptide + receptor) <= set(AA3.values())):
                eligible.append(row)
    return {
        "source_commit": PROPEDIA_COMMIT, "source_records": total,
        "metadata_quality_candidate_rows": len(eligible),
        "candidate_unique_pdb_ids": len({r["PDB_ID"] for r in eligible}),
        "candidate_unique_exact_receptor_sequences": len({r["PROTEIN_SEQ"] for r in eligible}),
        "candidate_unique_peptide_sequences": len({r["PEPTIDE_SEQ"] for r in eligible}),
        "filter": "X-ray <=3.0 A; peptide 6..20 aa; receptor 51..700 aa; canonical paired sequences",
        "final_test_tasks_prepared": 0,
        "remaining_work": ["family/connected-component separation including development sources",
                           "experimental coordinate and topology audit",
                           "terminal chemistry and missing-atom checks", "final test selection before method outcomes"],
        "experimental_affinity_labels_available_from_these_columns": False,
        "warning": "Predicted binding affinity and predicted dissociation constant columns are predictions, not experimental labels.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=REPO_ROOT / "examples/icml2027/data/raw/cycpepbenchmark")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "examples/icml2027/data")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Fetch only missing public CycPepBenchmark source files")
    parser.add_argument("--propedia-csv", type=Path)
    args = parser.parse_args()
    if args.fetch:
        fetch_cyclic_sources(args.source_dir)
    verify_cyclic_sources(args.source_dir)
    selection_path = args.selection or args.data_dir / "development_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))["development_candidates"]
    rows = read_index(args.source_dir / "Dataset/data.csv")
    tasks, records = [], []
    with zipfile.ZipFile(args.source_dir / "Dataset/pdbs.zip") as archive:
        for entry in selection:
            try:
                task, record = prepare_one(entry, rows, archive,
                                           args.data_dir / "derived/cycpepbenchmark", args.data_dir)
                tasks.append(task)
                records.append(record)
            except (SourceAuditError, ValueError, KeyError, StopIteration) as error:
                records.append({"source_row": entry["source_row"], "status": "blocked", "error": str(error)})
    manifest = {
        "schema_version": "peppilot-development-tasks/1.0", "path_base": "task_json_directory",
        "source_commit": CYCLIC_COMMIT, "split": "development", "tasks": tasks,
        "test_tasks": [], "test_status": "not_yet_curated_or_frozen",
    }
    audit = {
        "schema_version": "peppilot-source-audit/1.0", "cycpep_index": source_index_audit(rows),
        "development_tasks_requested": len(selection), "development_tasks_ready": len(tasks),
        "development_family_count": len({task["metadata"]["family_id"] for task in tasks}),
        "development_audit": records,
        "source_digests": {"cycpep_index_sha256": file_digest(args.source_dir / "Dataset/data.csv"),
                           "cycpep_archive_sha256": file_digest(args.source_dir / "Dataset/pdbs.zip")},
        "scope": "Source and chemical-identity audit only; not an agent performance result.",
    }
    if args.propedia_csv:
        audit["propedia_metadata"] = propedia_metadata_audit(args.propedia_csv)
    task_directory = args.data_dir / "tasks"
    runner_tasks = []
    for task in tasks:
        task_path = task_directory / f"{task['task_id']}.json"
        write_json(task_path, rebase_task_paths(task, args.data_dir, task_directory))
        runner_tasks.append({"path": Path(os.path.relpath(task_path, args.data_dir)).as_posix(),
                             "family_id": task["metadata"]["family_id"], "split": "development"})
    manifest["task_files"] = runner_tasks
    write_json(args.data_dir / "development_tasks.json", manifest)
    write_json(args.data_dir / "source_audit.json", audit)
    print(json.dumps({"ready": len(tasks), "requested": len(selection),
                      "families": audit["development_family_count"], "test_tasks": 0,
                      "manifest": str(args.data_dir / "development_tasks.json")}, indent=2))
    for record in records:
        if record["status"] == "blocked":
            print(f"BLOCKED {record['source_row']}: {record['error']}")
    return 0 if len(tasks) == len(selection) else 2


if __name__ == "__main__":
    raise SystemExit(main())
