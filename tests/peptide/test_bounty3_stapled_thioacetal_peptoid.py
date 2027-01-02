"""Bounty #3 verification suite: stapled peptides, thioacetals, perfluoroaryls, beta-AA & peptoids."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
Chem = pytest.importorskip("rdkit.Chem")

from peppilot.chemistry import (
    CROSSLINKER_PARAMETER_BUNDLES,
    audit_bundle_charge_conservation,
    compile_biln,
    compile_helm,
    export_amber_parameter_bundle,
    get_parameter_bundle,
    infer_parameter_bundles_for_peptide,
    list_parameter_bundles,
    parse_notation,
    render_amber_frcmod,
    verify_crosslinked_3d_geometry,
)
from peppilot.design.generators import score_macrocycle_developability
from peppilot.ecosystem import recommend_synthesis_and_assembly_conditions
from peppilot.validators.suite import conformer_geometry_validator


def test_bounty3_rcm_staple_cip_stereochemistry_and_ez_roundtrip():
    """Verify S5/R8 CIP assignments, E/Z olefin stereoisomers, and exact HELM v2 roundtrip."""
    for code, expected_cip in (("S5", "S"), ("R5", "R"), ("R8", "R"), ("S8", "S")):
        mono = parse_notation(f"ac-G-{code}-nh2", verify_rdkit=True)
        mol_m = Chem.MolFromSmiles(mono.isomeric_smiles)
        assert mol_m is not None
        assert [lab for _, lab in Chem.FindMolChiralCenters(mol_m, includeUnassigned=True)] == [expected_cip]

    s5_i4 = parse_notation("ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)", verify_rdkit=True)
    assert s5_i4.topology_class == "hydrocarbon_stapled_cyclic"
    assert s5_i4.molecular_formula == "C31H52N8O8"
    assert s5_i4.isomeric_smiles == compile_helm(s5_i4.canonical_helm, verify_rdkit=True).isomeric_smiles
    assert s5_i4.isomeric_smiles == compile_biln(s5_i4.canonical_biln, verify_rdkit=True).isomeric_smiles
    assert infer_parameter_bundles_for_peptide(s5_i4) == ["RCM_S5_S5"]

    # Confirm stapled quaternary stereocenters preserve (S,S) and (R,S) CIP configuration
    g_s5 = parse_notation("ac-G-S5-G-G-G-S5-G-nh2@RCM(2,6)", verify_rdkit=True)
    assert [lab for _, lab in Chem.FindMolChiralCenters(Chem.MolFromSmiles(g_s5.isomeric_smiles), includeUnassigned=True)] == ["S", "S"]
    g_r8_s5 = parse_notation("ac-G-R8-G-G-G-G-G-G-S5-G-nh2@RCM(2,9)", verify_rdkit=True)
    assert [lab for _, lab in Chem.FindMolChiralCenters(Chem.MolFromSmiles(g_r8_s5.isomeric_smiles), includeUnassigned=True)] == ["R", "S"]

    rcm_e = parse_notation("ac-A-S5-A-A-A-S5-A-nh2@RCM_E(2,6)", verify_rdkit=True)
    rcm_z = parse_notation("ac-A-S5-A-A-A-S5-A-nh2@RCM_Z(2,6)", verify_rdkit=True)
    assert rcm_e.isomeric_smiles != rcm_z.isomeric_smiles

    mol_e = Chem.MolFromSmiles(rcm_e.isomeric_smiles)
    mol_z = Chem.MolFromSmiles(rcm_z.isomeric_smiles)
    e_alkenes = [b.GetStereo() for b in mol_e.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE and b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6]
    z_alkenes = [b.GetStereo() for b in mol_z.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE and b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6]
    assert e_alkenes == [Chem.BondStereo.STEREOE]
    assert z_alkenes == [Chem.BondStereo.STEREOZ]

    # Exact HELM v2 Section-4 extended-annotation roundtrip preserves E/Z stereochemistry
    assert compile_helm(rcm_e.canonical_helm, verify_rdkit=True).isomeric_smiles == rcm_e.isomeric_smiles
    assert compile_helm(rcm_z.canonical_helm, verify_rdkit=True).isomeric_smiles == rcm_z.isomeric_smiles

    r8_s5_i7 = parse_notation("ac-A-R8-A-A-A-A-A-A-S5-A-nh2@RCM(2,9)", verify_rdkit=True)
    assert r8_s5_i7.topology_class == "hydrocarbon_stapled_cyclic"
    assert r8_s5_i7.molecular_formula == "C43H73N11O11"
    assert infer_parameter_bundles_for_peptide(r8_s5_i7) == ["RCM_R8_S5"]
    assert compile_helm(r8_s5_i7.canonical_helm, verify_rdkit=True).isomeric_smiles == r8_s5_i7.isomeric_smiles

    # Double-stapled (multi-stapled) explicit BILN connectivity
    double_staple = parse_notation("ac-A-S5(1,3)-A-A-A-S5(1,3)-A-S5(2,3)-A-A-A-S5(2,3)-A-nh2", verify_rdkit=True)
    assert double_staple.topology_class == "multi_stapled_bicyclic"
    assert compile_helm(double_staple.canonical_helm, verify_rdkit=True).isomeric_smiles == double_staple.isomeric_smiles


@pytest.mark.parametrize(
    ("notation", "expected_topo", "expected_formula", "expected_bundle"),
    [
        ("ac-G-C-A-R-A-C-G-nh2@DCA(2,6)", "dichloroacetone_stapled_cyclic", "C27H46N11O9S2+", "DCA_CYS2"),
        ("ac-G-C-A-R-A-C-G-nh2@BTA(2,6)", "thioacetal_stapled_cyclic", "C25H44N11O8S2+", "BTA_CYS2"),
        ("ac-G-C-A-R-A-C-G-nh2@THIOACETAL(2,6)", "thioacetal_stapled_cyclic", "C25H44N11O8S2+", "BTA_CYS2"),
        ("ac-G-C-A-A-A-C-G-nh2@HFB(2,6)", "perfluoroaryl_stapled_cyclic", "C27H34F4N8O8S2", "HFB_CYS2"),
        ("ac-G-C-A-A-A-A-A-C-G-nh2@DFB(2,8)", "perfluoroaryl_stapled_cyclic", "C39H44F8N10O10S2", "DFB_CYS2"),
    ],
)
def test_bounty3_cysteine_crosslinkers_compile_and_roundtrip(
    notation: str, expected_topo: str, expected_formula: str, expected_bundle: str
):
    comp = parse_notation(notation, verify_rdkit=True)
    assert comp.topology_class == expected_topo
    assert comp.molecular_formula == expected_formula
    assert infer_parameter_bundles_for_peptide(comp) == [expected_bundle]
    assert compile_helm(comp.canonical_helm, verify_rdkit=True).isomeric_smiles == comp.isomeric_smiles
    assert compile_biln(comp.canonical_biln, verify_rdkit=True).isomeric_smiles == comp.isomeric_smiles


def test_bounty3_thioacetal_alias_matches_bta_hash():
    bta = parse_notation("ac-G-C-A-R-A-C-G-nh2@BTA(2,6)", verify_rdkit=True)
    alias = parse_notation("ac-G-C-A-R-A-C-G-nh2@THIOACETAL(2,6)", verify_rdkit=True)
    assert bta.isomeric_smiles == alias.isomeric_smiles
    assert bta.chemical_hash == alias.chemical_hash
    assert bta.canonical_helm == alias.canonical_helm


def test_bounty3_beta_aa_and_peptoid_cip_ph_and_cyclic():
    # Beta-amino acids: all 4 b3h* stereocenters must have (S) CIP configuration
    beta = parse_notation("ac-bAla-b3hAla-b3hPhe-b3hLys-b3hGlu-nh2", pH=7.4, verify_rdkit=True)
    assert beta.total_charge == 0  # +1 (b3hLys) - 1 (b3hGlu)
    assert infer_parameter_bundles_for_peptide(beta) == ["BETA_BACKBONE"]
    mol_beta = Chem.MolFromSmiles(beta.isomeric_smiles)
    assert [lab for _, lab in Chem.FindMolChiralCenters(mol_beta, includeUnassigned=True)] == ["S", "S", "S", "S"]
    assert parse_notation("ac-bAla-b3hLys-b3hGlu-nh2", pH=2.0, verify_rdkit=True).total_charge == 1
    assert parse_notation("ac-bAla-b3hLys-b3hGlu-nh2", pH=12.0, verify_rdkit=True).total_charge == -1

    # Peptoids: linear, cyclic, free-terminal pH shift, and Nspe (S) chiral alpha-methylbenzyl center
    pep_lin = parse_notation("ac-Sar-Nphe-Nleu-Nlys-Nglu-Nspe-nh2", pH=7.4, verify_rdkit=True)
    assert pep_lin.total_charge == 0  # +1 (Nlys) - 1 (Nglu)
    assert infer_parameter_bundles_for_peptide(pep_lin) == ["PEPTOID_BACKBONE"]
    mol_pep = Chem.MolFromSmiles(pep_lin.isomeric_smiles)
    assert [lab for _, lab in Chem.FindMolChiralCenters(mol_pep, includeUnassigned=True)] == ["S"]
    assert compile_helm(pep_lin.canonical_helm, verify_rdkit=True).isomeric_smiles == pep_lin.isomeric_smiles

    pep_cyc = parse_notation("cyclo(Nphe-Nleu-Sar-A-V-F)", verify_rdkit=True)
    assert pep_cyc.topology_class == "head_to_tail_cyclic"
    assert compile_helm(pep_cyc.canonical_helm, verify_rdkit=True).isomeric_smiles == pep_cyc.isomeric_smiles

    pep_free_74 = parse_notation("Nphe-Sar-A", pH=7.4, verify_rdkit=True)
    pep_free_10 = parse_notation("Nphe-Sar-A", pH=10.0, verify_rdkit=True)
    assert pep_free_74.total_charge == 0  # +1 secondary amine N-terminus, -1 C-terminus
    assert pep_free_10.total_charge == -1  # neutral N-terminus, -1 C-terminus


def test_bounty3_clac_thioether_ring_closure_has_no_leaving_chlorine():
    """Regression check: clac-@thioether must close the C-S bond and remove Cl."""
    comp = parse_notation("clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)", verify_rdkit=True)
    assert "Cl" not in comp.molecular_formula
    assert "Cl" not in (comp.isomeric_smiles or "")
    mol = Chem.MolFromSmiles(comp.isomeric_smiles)
    macro_rings = [len(r) for r in mol.GetRingInfo().AtomRings() if len(r) >= 12]
    assert 24 in macro_rings


@pytest.mark.parametrize(
    ("bad_notation", "err_fragment"),
    [
        ("ac-meSar-A-nh2", "cannot be N-methylated"),
        ("ac-meNphe-A-nh2", "cannot be N-methylated"),
        ("ac-A-A-A-A-A-A-nh2@RCM(2,6)", "requires olefin stapling monomers"),
        ("ac-A-S5-S5-A-nh2@RCM(2,3)", "min spacing i, i+2"),
        ("ac-G-M-A-R-A-M-G-nh2@DCA(2,6)", "requires Cys (SG) anchor"),
        ("ac-G-A-A-R-A-C-G-nh2@BTA(2,6)", "requires Cys (SG) anchor"),
        ("ac-G-M-A-A-A-C-G-nh2@HFB(2,6)", "requires Cys (SG) anchor"),
        ("ac-G-C-A-A-A-A-A-M-G-nh2@DFB(2,8)", "requires Cys (SG) anchor"),
        ("ac-G-C-A-C-A-C-G-nh2@DCA(2,4,6)", "requires 2 distinct residue positions"),
    ],
)
def test_bounty3_fail_closed_invalid_topologies(bad_notation: str, err_fragment: str):
    escaped = err_fragment.replace("(", r"\(").replace(")", r"\)").replace("+", r"\+")
    with pytest.raises(ValueError, match=escaped):
        parse_notation(bad_notation, verify_rdkit=True)


def test_bounty3_charge_conservation_and_amber_bundle_export(tmp_path: Path):
    """Every registered bundle must satisfy |sum(q) - Q| <= 1e-4, export valid .frcmod & SHA-256 manifest, and stay unapproved."""
    listing = list_parameter_bundles()
    assert listing["bundle_count"] == len(CROSSLINKER_PARAMETER_BUNDLES) == 10
    assert {"RCM_S5_S5", "RCM_R8_S5", "DCA_CYS2", "BTA_CYS2", "HFB_CYS2", "DFB_CYS2", "BETA_BACKBONE", "PEPTOID_BACKBONE", "LACTAM_BRIDGE", "CUAAC_TRIAZOLE"} == set(CROSSLINKER_PARAMETER_BUNDLES)

    with pytest.raises(ValueError, match="Unknown parameter bundle"):
        get_parameter_bundle("DOES_NOT_EXIST")

    for entry in listing["bundles"]:
        bid = entry["bundle_id"]
        assert entry["approved"] is False
        audit = audit_bundle_charge_conservation(bid)
        assert audit["passed"] is True
        for res_info in audit["residues"].values():
            assert res_info["abs_residual_e"] <= 1e-4

        frcmod = render_amber_frcmod(bid)
        for section in ("MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON"):
            assert section in frcmod

        exported = export_amber_parameter_bundle(bid, tmp_path / bid.lower())
        assert exported["approved"] is False
        frcmod_p = Path(exported["frcmod_path"])
        charges_p = Path(exported["residue_charges_path"])
        manifest_p = Path(exported["source_manifest_path"])
        assert frcmod_p.is_file() and charges_p.is_file() and manifest_p.is_file()

        manifest = yaml.safe_load(manifest_p.read_text(encoding="utf-8"))
        assert manifest["approved"] is False
        assert manifest["charge_conservation_passed"] is True
        assert manifest["artifacts"]["frcmod"]["sha256"] == hashlib.sha256(frcmod_p.read_bytes()).hexdigest()
        assert manifest["artifacts"]["residue_charges"]["sha256"] == hashlib.sha256(charges_p.read_bytes()).hexdigest()

        charges_doc = json.loads(charges_p.read_text(encoding="utf-8"))
        assert charges_doc["approved"] is False


@pytest.mark.parametrize(
    ("label", "notation", "expected_bundle", "expected_min_macro_ring"),
    [
        ("rcm_s5_s5", "ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)", "RCM_S5_S5", 21),
        ("rcm_r8_s5", "ac-A-R8-A-A-A-A-A-A-S5-A-nh2@RCM(2,9)", "RCM_R8_S5", 33),
        ("dca_cys2", "ac-G-C-A-R-A-C-G-nh2@DCA(2,6)", "DCA_CYS2", 20),
        ("bta_cys2", "ac-G-C-A-R-A-C-G-nh2@BTA(2,6)", "BTA_CYS2", 18),
        ("hfb_cys2", "ac-G-C-A-A-A-C-G-nh2@HFB(2,6)", "HFB_CYS2", 21),
        ("dfb_cys2", "ac-G-C-A-A-A-A-A-C-G-nh2@DFB(2,8)", "DFB_CYS2", 31),
        ("beta_bb", "ac-bAla-b3hAla-b3hPhe-b3hLys-b3hGlu-nh2", "BETA_BACKBONE", None),
        ("peptoid_bb", "cyclo(Nphe-Nleu-Sar-A-V-F)", "PEPTOID_BACKBONE", 18),
    ],
)
def test_bounty3_rdkit_3d_geometry_and_stage2_validator(
    tmp_path: Path,
    label: str,
    notation: str,
    expected_bundle: str,
    expected_min_macro_ring: int | None,
):
    """Verify ETKDGv3+MMFF94s 3D conformers pass SMARTS, bond lengths, clash gates & Stage-2 validator."""
    comp = parse_notation(notation, verify_rdkit=True)
    geom = verify_crosslinked_3d_geometry(comp, num_confs=4, seed=42)
    assert geom["passed"] is True, geom["failures"]
    assert expected_bundle in geom["inferred_parameter_bundles"]
    assert geom["min_nonbonded_heavy_angstrom"] >= 1.85
    assert 0.90 <= geom["min_covalent_bond_angstrom"] <= geom["max_covalent_bond_angstrom"] <= 2.35
    assert all(chk["passed"] for chk in geom["smarts_checks"])
    assert all(b["passed"] for b in geom["monitored_bonds"])
    if expected_min_macro_ring is not None:
        assert expected_min_macro_ring in geom["macrocycle_ring_sizes"]

    # Feed exported 3D SDF into PepPilot's Stage-2 conformer_geometry_validator
    rel_sdf = f"{label}.sdf"
    sdf_path = tmp_path / rel_sdf
    sdf_bytes = (geom["conformer_mol_block"] + "\n$$$$\n").encode("utf-8")
    sdf_path.write_bytes(sdf_bytes)
    digest = hashlib.sha256(sdf_bytes).hexdigest()
    identity = {"run_id": "bounty3-test", "candidate_set": "unit"}
    ref = {
        "relative_path": rel_sdf,
        "sha256": digest,
        "size": len(sdf_bytes),
        "uri": sdf_path.as_uri(),
        "immutable_version": f"sha256:{digest}",
        "identity": identity,
    }
    validator = conformer_geometry_validator(
        {
            "max_nonproline_cis_bonds": 2 if expected_bundle == "PEPTOID_BACKBONE" else 0,
            "candidates": {label: {"artifact": rel_sdf, "smiles": comp.isomeric_smiles}},
        }
    )
    res = validator(tmp_path, [ref], identity)
    assert res["passed_candidates"] == [label], res["failed_candidates"]


def test_bounty3_developability_and_spps_synthesis_integration():
    dev_pep = score_macrocycle_developability(parse_notation("cyclo(Nphe-Nleu-Sar-A-V-F)", verify_rdkit=True))
    assert dev_pep["peptoid_count"] == 3
    assert dev_pep["beta_aa_count"] == 0
    assert "PEPTOID_BACKBONE" in dev_pep["recommended_parameter_bundles"]

    dev_beta = score_macrocycle_developability(parse_notation("ac-bAla-b3hAla-b3hPhe-nh2", verify_rdkit=True))
    assert dev_beta["beta_aa_count"] == 3
    assert "BETA_BACKBONE" in dev_beta["recommended_parameter_bundles"]

    synth_rcm = recommend_synthesis_and_assembly_conditions("ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)")
    assert "Grubbs" in synth_rcm["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]

    synth_bta = recommend_synthesis_and_assembly_conditions("ac-G-C-A-R-A-C-G-nh2@BTA(2,6)")
    assert "diiodomethane" in synth_bta["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]

    synth_dca = recommend_synthesis_and_assembly_conditions("ac-G-C-A-R-A-C-G-nh2@DCA(2,6)")
    assert "1,3-dichloroacetone" in synth_dca["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]

    synth_hfb = recommend_synthesis_and_assembly_conditions("ac-G-C-A-A-A-C-G-nh2@HFB(2,6)")
    assert "SNAr" in synth_hfb["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]

    synth_peptoid = recommend_synthesis_and_assembly_conditions("ac-Sar-Nphe-Nleu-nh2")
    risks_joined = " ".join(synth_peptoid["spps_synthesis_plan"]["identified_synthesis_liabilities"]).lower()
    assert "submonomer" in risks_joined
    assert "peptoid" in risks_joined
