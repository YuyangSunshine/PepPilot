"""Admission regressions using synthetic chemistry fixtures, not assay data."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from peppilot.chemistry.notation import parse_notation


_SCRIPT = Path(__file__).resolve().parents[2] / "examples/icml2027/prepare_tasks.py"
_SPEC = importlib.util.spec_from_file_location("icml_task_audit", _SCRIPT)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


@pytest.fixture
def synthetic_gly_ala():
    """A deterministic small conformer used only to test rejection conditions."""
    notation = "G-A"
    compiled = parse_notation(notation, pH=7.4, verify_rdkit=True)
    molecule = Chem.AddHs(Chem.MolFromSmiles(compiled.isomeric_smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1947) == 0
    return notation, Chem.RemoveHs(molecule)


def test_complete_control_passes_but_missing_terminal_oxygen_is_rejected(synthetic_gly_ala):
    notation, molecule = synthetic_gly_ala
    _, details = audit.verify_coordinate_graph(notation, Chem.MolToPDBBlock(molecule), None)
    assert details["source_coordinate_stereochemistry_matches_compiled"]

    oxygen = next(atom.GetIdx() for atom in molecule.GetAtoms()
                  if atom.GetAtomicNum() == 8 and atom.GetFormalCharge() == -1)
    incomplete = Chem.RWMol(molecule)
    incomplete.RemoveAtom(oxygen)
    with pytest.raises(audit.SourceAuditError, match="graph-size mismatch"):
        audit.verify_coordinate_graph(notation, Chem.MolToPDBBlock(incomplete.GetMol()), None)


def test_mirrored_experimental_coordinates_cannot_inherit_template_chirality(synthetic_gly_ala):
    notation, molecule = synthetic_gly_ala
    mirrored = Chem.Mol(molecule)
    conformer = mirrored.GetConformer()
    for index in range(mirrored.GetNumAtoms()):
        point = conformer.GetAtomPosition(index)
        conformer.SetAtomPosition(index, (-point.x, point.y, point.z))
    # Atom and bond counts match; the independent 3D stereo check must still fail.
    with pytest.raises(audit.SourceAuditError, match="stereochemistry differs"):
        audit.verify_coordinate_graph(notation, Chem.MolToPDBBlock(mirrored), None)


def test_related_analogs_and_duplicate_representations_do_not_become_independent_tasks():
    common = {"pdb": "pdbs/1abc.pdb", "binder_chain": "B", "target_chain": "A",
              "target_sequence": "ACDEFG", "included_in_pdb": "TRUE"}
    rows = [dict(common, name="observed_fasta"), dict(common, name="observed_smiles"),
            dict(common, name="related_analog", included_in_pdb="FALSE"),
            dict(common, name="monomer", target_sequence="")]
    result = audit.source_index_audit(rows)
    assert [row["name"] for row in audit.observed_complex_rows(rows)] == [
        "observed_fasta", "observed_smiles"]
    assert result["target_rows_without_observed_own_pose"] == 1
    assert result["rows_without_target"] == 1
    assert result["unique_observed_complexes_after_representation_deduplication"] == 1


def _atom_line(*, residue="ALA", altloc=" ", serial=1):
    fields = [" "] * 80
    for start, value in ((0, "ATOM  "), (6, f"{serial:5d}"), (12, " CA "),
                         (16, altloc), (17, residue), (21, "B"), (22, "   1"),
                         (30, "   1.000   2.000   3.000"), (76, " C")):
        fields[start:start + len(value)] = value
    return "".join(fields)


def test_duplicate_altloc_atom_identity_blocks_instead_of_mixing_conformers():
    blank = _atom_line()
    alternate_a = _atom_line(altloc="A", serial=2)
    with pytest.raises(audit.SourceAuditError, match="Duplicate atom"):
        audit.select_atoms([blank, alternate_a], {"B"})
    selected, report = audit.select_atoms([blank, _atom_line(altloc="B", serial=3)], {"B"})
    assert selected == [blank]
    assert report["discarded_altloc_atoms"] == 1


def test_covalent_noncanonical_adduct_cannot_be_replaced_by_canonical_fasta():
    atom = _atom_line(residue="MRZ")
    with pytest.raises(audit.SourceAuditError, match="Unsupported source residue/covalent adduct"):
        audit.source_notation({"fasta": "TRUE", "sequence": "A", "binder_chain": "B"},
                              [atom], [atom], has_author_smiles=False)


def test_rebasing_single_task_keeps_input_identity_and_resolves_same_files(tmp_path):
    old_base, new_base = tmp_path / "data", tmp_path / "data/tasks"
    task = {"receptor_path": "derived/receptor.pdb", "context": {
        "reference_sdf": "derived/reference.sdf", "reference_complex_path": "derived/complex.pdb"},
        "metadata": {"chemical_validation_path": "derived/check.json",
                     "input_sha256": {"receptor_path": "fixed receptor digest", "reference_sdf": "fixed SDF digest"}}}
    rebased = audit.rebase_task_paths(task, old_base, new_base)
    assert (old_base / task["receptor_path"]).resolve() == (new_base / rebased["receptor_path"]).resolve()
    for field in ("reference_sdf", "reference_complex_path"):
        assert (old_base / task["context"][field]).resolve() == (new_base / rebased["context"][field]).resolve()
    assert rebased["metadata"]["input_sha256"] == task["metadata"]["input_sha256"]
    assert task["receptor_path"] == "derived/receptor.pdb"
