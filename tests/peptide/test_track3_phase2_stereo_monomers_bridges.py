"""Tests for Track #3 Phase 2:
1. RCM alkene E/Z stereochemistry preservation through BILN, HELM, SMILES, and RDKit 3D.
2. Expanded BETA_BACKBONE (12 beta-AAs) and PEPTOID_BACKBONE (15 peptoids) monomers & templates.
3. High-frequency medicinal-chemistry macrocycle bridges:
   - Head-to-sidechain lactams, sidechain-to-tail lactams, and expanded sidechain-to-sidechain lactams.
   - CuAAC regioselective 1,4-disubstituted 1,2,3-triazole click bridges.
4. Track #7 (PR #23) OpenFF / Psi4 QM/RESP bundle parity and format-detection compatibility.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from peppilot.chemistry import (
    BETA_AA_MONOMERS,
    CLICK_ALKYNE_MONOMERS,
    CLICK_AZIDE_MONOMERS,
    CROSSLINKER_PARAMETER_BUNDLES,
    LACTAM_ACID_MONOMERS,
    LACTAM_AMINE_MONOMERS,
    NNAA_MONOMERS,
    PEPTOID_MONOMERS,
    audit_bundle_charge_conservation,
    export_amber_parameter_bundle,
    infer_parameter_bundles_for_peptide,
    parse_notation,
    verify_crosslinked_3d_geometry,
)
from peppilot.chemistry.lcms_qc import candidate_library, reference_species
from peppilot.chemistry.md_preflight import audit_all_provisional_bundles
from peppilot.design.generators import (
    _rebuild_biln_with_replacement,
    score_macrocycle_developability,
)
from peppilot.design.single_edit import generate as generate_single_edits
from peppilot.ecosystem import recommend_synthesis_and_assembly_conditions
from peppilot.engines.errors import ToolError
from peppilot.engines.openff_parameterizer import detect_peptide_input_format
from peppilot.engines.qm_resp_signoff import (
    QM_RESP_BUNDLE_MODELS,
    run_multiconformer_qm_resp_signoff,
)
from peppilot.jobs.contracts import artifact_reference
from peppilot.validators.suite import conformer_geometry_validator, graph_validator


def _double_bond_stereo_types(smiles: str) -> list[str]:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    out: list[str] = []
    for si in Chem.FindPotentialStereo(mol):
        if si.type == Chem.StereoType.Bond_Double:
            out.append(str(si.descriptor))
    return out


def _write_minimized_sdf(smiles: str, sdf_path: Path, *, seed: int = 42, num_confs: int = 4) -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useMacrocycleTorsions = True
    params.useRandomCoords = True
    params.maxIterations = 500
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params))
    assert cids, f"Failed to embed 3D conformers for {smiles}"
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    best_cid, best_e = cids[0], float("inf")
    for cid in cids:
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=400)
                e = float(ff.CalcEnergy())
                if e < best_e:
                    best_e, best_cid = e, cid
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol, confId=int(best_cid))
    writer.close()


# ---------------------------------------------------------------------------
# Pillar 1: RCM alkene E/Z stereochemistry preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "notation_e,notation_z,alt_e,alt_z,expected_bundle",
    [
        (
            "ac-A-S5-A-A-A-S5-A-nh2@RCM_E(2,6)",
            "ac-A-S5-A-A-A-S5-A-nh2@RCM_Z(2,6)",
            "ac-A-S5-A-A-A-S5-A-nh2@STAPLE_E(2,6)",
            "ac-A-S5-A-A-A-S5-A-nh2@STAPLE_Z(2,6)",
            "RCM_S5_S5",
        ),
        (
            "ac-A-R8-A-A-A-A-A-A-S5-A-nh2@RCM_E(2,9)",
            "ac-A-R8-A-A-A-A-A-A-S5-A-nh2@RCM_Z(2,9)",
            "ac-A-R8(1,3,E)-A-A-A-A-A-A-S5(1,3,E)-A-nh2",
            "ac-A-R8(1,3,Z)-A-A-A-A-A-A-S5(1,3,Z)-A-nh2",
            "RCM_R8_S5",
        ),
        (
            "ac-A-R5-A-A-S5-A-nh2@RCM_E(2,5)",
            "ac-A-R5-A-A-S5-A-nh2@RCM_Z(2,5)",
            "ac-A-R5(1,3,E)-A-A-S5(1,3,E)-A-nh2",
            "ac-A-R5(1,3,Z)-A-A-S5(1,3,Z)-A-nh2",
            "RCM_S5_S5",
        ),
    ],
)
def test_rcm_ez_biln_helm_roundtrip_and_rdkit_stereo(
    notation_e: str,
    notation_z: str,
    alt_e: str,
    alt_z: str,
    expected_bundle: str,
):
    ce = parse_notation(notation_e, verify_rdkit=True)
    cz = parse_notation(notation_z, verify_rdkit=True)
    ce_alt = parse_notation(alt_e, verify_rdkit=True)
    cz_alt = parse_notation(alt_z, verify_rdkit=True)

    assert ce.isomeric_smiles == ce_alt.isomeric_smiles
    assert ce.canonical_biln == ce_alt.canonical_biln
    assert ce.chemical_hash == ce_alt.chemical_hash
    assert cz.isomeric_smiles == cz_alt.isomeric_smiles
    assert cz.canonical_biln == cz_alt.canonical_biln
    assert cz.chemical_hash == cz_alt.chemical_hash

    assert "(1,3,E)" in ce.canonical_biln
    assert "(1,3,Z)" in cz.canonical_biln
    assert ce.molecular_formula == cz.molecular_formula
    assert ce.exact_mass == cz.exact_mass
    assert ce.isomeric_smiles != cz.isomeric_smiles
    assert ce.chemical_hash != cz.chemical_hash
    assert "/C=C/" in ce.isomeric_smiles or "\\C=C\\" in ce.isomeric_smiles
    assert "/C=C\\" in cz.isomeric_smiles or "\\C=C/" in cz.isomeric_smiles

    assert ce.chemical_spec["connections"][0]["olefin_geometry"] == "E"
    assert cz.chemical_spec["connections"][0]["olefin_geometry"] == "Z"
    assert infer_parameter_bundles_for_peptide(ce) == [expected_bundle]
    assert infer_parameter_bundles_for_peptide(cz) == [expected_bundle]

    assert "Bond_Trans" in _double_bond_stereo_types(ce.isomeric_smiles)
    assert "Bond_Cis" in _double_bond_stereo_types(cz.isomeric_smiles)

    # Exact canonical_biln and canonical_helm round-trips
    for comp in (ce, cz):
        rt_biln = parse_notation(comp.canonical_biln, verify_rdkit=True)
        rt_helm = parse_notation(comp.canonical_helm, verify_rdkit=True)
        assert rt_biln.isomeric_smiles == comp.isomeric_smiles
        assert rt_biln.canonical_biln == comp.canonical_biln
        assert rt_biln.chemical_hash == comp.chemical_hash
        assert rt_helm.isomeric_smiles == comp.isomeric_smiles
        assert rt_helm.canonical_biln == comp.canonical_biln
        assert rt_helm.chemical_hash == comp.chemical_hash


def test_rcm_legacy_unspecified_backward_compatibility():
    legacy = parse_notation("ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)", verify_rdkit=True)
    explicit = parse_notation("ac-A-S5(1,3)-A-A-A-S5(1,3)-A-nh2", verify_rdkit=True)
    assert legacy.canonical_biln == "ac-A-S5(1,3)-A-A-A-S5(1,3)-A-nh2"
    assert legacy.canonical_biln == explicit.canonical_biln
    assert legacy.isomeric_smiles == explicit.isomeric_smiles
    assert legacy.chemical_spec["connections"][0]["olefin_geometry"] == "unspecified"
    rt_helm = parse_notation(legacy.canonical_helm, verify_rdkit=True)
    assert rt_helm.canonical_biln == legacy.canonical_biln
    assert rt_helm.isomeric_smiles == legacy.isomeric_smiles


def test_rcm_double_staple_mixed_e_and_z_and_mcts_mutation_preservation():
    mixed = parse_notation(
        "ac-A-S5(1,3,E)-A-A-A-S5(1,3,E)-A-S5(2,3,Z)-A-A-A-S5(2,3,Z)-A-nh2",
        verify_rdkit=True,
    )
    assert mixed.topology_class == "multi_stapled_bicyclic"
    geoms = [c["olefin_geometry"] for c in mixed.chemical_spec["connections"]]
    assert geoms == ["E", "Z"]
    stereos = _double_bond_stereo_types(mixed.isomeric_smiles)
    assert "Bond_Trans" in stereos and "Bond_Cis" in stereos

    rt_biln = parse_notation(mixed.canonical_biln, verify_rdkit=True)
    rt_helm = parse_notation(mixed.canonical_helm, verify_rdkit=True)
    assert rt_biln.isomeric_smiles == mixed.isomeric_smiles
    assert rt_helm.isomeric_smiles == mixed.isomeric_smiles

    # MCTS / single-site mutation via _rebuild_biln_with_replacement must preserve (1,3,E) and (2,3,Z)
    mutated_biln = _rebuild_biln_with_replacement(mixed, {3: "L", 9: "F"})
    assert "(1,3,E)" in mutated_biln and "(2,3,Z)" in mutated_biln
    mut_comp = parse_notation(mutated_biln, verify_rdkit=True)
    assert [c["olefin_geometry"] for c in mut_comp.chemical_spec["connections"]] == ["E", "Z"]


@pytest.mark.parametrize(
    "notation,expected_geom",
    [
        ("ac-A-S5-A-A-A-S5-A-nh2@RCM_E(2,6)", "E"),
        ("ac-A-S5-A-A-A-S5-A-nh2@RCM_Z(2,6)", "Z"),
        ("ac-A-R8-A-A-A-A-A-A-S5-A-nh2@RCM_E(2,9)", "E"),
        ("ac-A-R8-A-A-A-A-A-A-S5-A-nh2@RCM_Z(2,9)", "Z"),
    ],
)
def test_rcm_ez_3d_conformer_retention_and_validators(notation: str, expected_geom: str, tmp_path: Path):
    comp = parse_notation(notation, verify_rdkit=True)
    v3d = verify_crosslinked_3d_geometry(comp, num_confs=6, seed=42)
    assert v3d["passed"] is True, v3d
    assert len(v3d["alkene_stereo_checks"]) == 1
    chk = v3d["alkene_stereo_checks"][0]
    assert chk["observed_geometry"] == expected_geom
    assert chk["geometry_consistent"] is True
    if expected_geom == "E":
        assert chk["abs_dihedral_deg"] >= 150.0
    else:
        assert chk["abs_dihedral_deg"] <= 30.0

    sdf = tmp_path / f"rcm_{expected_geom.lower()}.sdf"
    _write_minimized_sdf(comp.isomeric_smiles, sdf, seed=42, num_confs=4)
    identity = {"chemical_hash": comp.chemical_hash}
    ref = artifact_reference(tmp_path, sdf.name, job_id="t3p2-rcm", identity=identity)
    g_res = graph_validator(
        {"candidates": {"c1": {"artifact": sdf.name, "smiles": comp.isomeric_smiles, "charge": comp.total_charge}}}
    )(tmp_path, [ref], identity)
    assert "c1" in g_res["passed_candidates"], g_res

    geom_res = conformer_geometry_validator(
        {"candidates": {"c1": {"artifact": sdf.name}}, "max_nonproline_cis_bonds": 0}
    )(tmp_path, [ref], identity)
    assert "c1" in geom_res["passed_candidates"], geom_res


@pytest.mark.parametrize(
    "bad_notation,err_fragment",
    [
        ("ac-A-S5(1,3,E)-A-A-A-S5(1,3,Z)-A-nh2", "Conflicting RCM alkene stereochemistry"),
        ("ac-A-S5(1,3,X)-A-A-A-S5(1,3,X)-A-nh2", "Unsupported anchor stereochemistry tag"),
        ("ac-G-C(1,3,E)-A-A-C(1,3,E)-G-nh2", "only valid for RCM olefin staples"),
        ("ac-G-K(1,3,Z)-A-A-D(1,3,Z)-G-nh2", "only valid for RCM olefin staples"),
        ("ac-G-AzLys(1,3,E)-A-A-Pra(1,3,E)-G-nh2", "only valid for RCM olefin staples"),
        ("G(1,1,E)-A-V-F-A(1,2,E)", "only valid for RCM olefin staples"),
    ],
)
def test_rcm_ez_fail_closed_invalid_tags(bad_notation: str, err_fragment: str):
    with pytest.raises(ValueError, match=err_fragment):
        parse_notation(bad_notation, verify_rdkit=True)


# ---------------------------------------------------------------------------
# Pillar 2: Expanded BETA_BACKBONE (12) & PEPTOID_BACKBONE (15) monomers
# ---------------------------------------------------------------------------


def test_expanded_beta_amino_acids_registry_chirality_titration_and_templates():
    from rdkit import Chem

    expected_beta = {
        "bAla", "b3hAla", "b3hVal", "b3hLeu", "b3hPhe", "b3hLys", "b3hGlu",
        "b3hAsp", "b3hSer", "b3hTyr", "b3hTrp", "b3hArg",
    }
    assert expected_beta == set(BETA_AA_MONOMERS)
    assert expected_beta.issubset(NNAA_MONOMERS)

    # Check CIP stereochemistry for every chiral L-homologated beta3-AA
    # (b3hVal, b3hAsp, b3hSer have CIP (R) due to priority shift on -CH2-C(=O) vs sidechain)
    expected_cip = {
        "b3hAla": "S",
        "b3hVal": "R",
        "b3hLeu": "S",
        "b3hPhe": "S",
        "b3hLys": "S",
        "b3hGlu": "S",
        "b3hAsp": "R",
        "b3hSer": "R",
        "b3hTyr": "S",
        "b3hTrp": "S",
        "b3hArg": "S",
    }
    for code, cip in expected_cip.items():
        c = parse_notation(f"ac-G-{code}-G-nh2", pH=7.4, verify_rdkit=True)
        mol = Chem.MolFromSmiles(c.isomeric_smiles)
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        assert len(centers) == 1 and centers[0][1] == cip, f"{code}: expected {cip}, got {centers}"
        rt = parse_notation(c.canonical_biln, pH=7.4, verify_rdkit=True)
        assert rt.isomeric_smiles == c.isomeric_smiles

    # pH titration of ionizable new beta3-AAs
    assert parse_notation("ac-G-b3hAsp-G-nh2", pH=7.4).total_charge == -1
    assert parse_notation("ac-G-b3hAsp-G-nh2", pH=2.0).total_charge == 0
    assert parse_notation("ac-G-b3hArg-G-nh2", pH=7.4).total_charge == 1
    assert parse_notation("ac-G-b3hArg-G-nh2", pH=13.5).total_charge == 0
    assert parse_notation("ac-G-b3hTyr-G-nh2", pH=7.4).total_charge == 0
    assert parse_notation("ac-G-b3hTyr-G-nh2", pH=12.0).total_charge == -1

    # Expanded multi-residue beta-peptide + HELM round-trip
    beta_seq = parse_notation(
        "ac-b3hVal-b3hLeu-b3hAsp-b3hSer-b3hTyr-b3hTrp-b3hArg-nh2",
        pH=7.4,
        verify_rdkit=True,
    )
    assert beta_seq.total_charge == 0  # b3hAsp (-1) + b3hArg (+1)
    assert infer_parameter_bundles_for_peptide(beta_seq) == ["BETA_BACKBONE"]
    assert parse_notation(beta_seq.canonical_helm, pH=7.4).isomeric_smiles == beta_seq.isomeric_smiles

    # BETA_BACKBONE bundle must expand well beyond BAL to all 12 templates with exact charge conservation
    beta_bundle = CROSSLINKER_PARAMETER_BUNDLES["BETA_BACKBONE"]
    assert set(beta_bundle["residue_templates"]) == {
        "BAL", "B3A", "B3V", "B3L", "B3F", "B3K", "B3E", "B3D", "B3S", "B3Y", "B3W", "B3R"
    }
    audit = audit_bundle_charge_conservation("BETA_BACKBONE")
    assert audit["passed"] is True
    for rname, rinfo in audit["residues"].items():
        assert rinfo["abs_residual_e"] == 0.0, f"{rname}: {rinfo}"


def test_expanded_peptoids_registry_chirality_locking_lcms_and_templates():
    from rdkit import Chem

    expected_peptoids = {
        "Sar", "Nphe", "Nleu", "Nlys", "Nglu", "Nspe",
        "Nbu", "Nval", "Nmoe", "Nrpe", "Ntyr", "Nasp", "Ntrp", "Narg", "Ncha",
    }
    assert expected_peptoids == set(PEPTOID_MONOMERS)
    assert expected_peptoids.issubset(NNAA_MONOMERS)

    # Enantiomeric chiral peptoids Nspe (S) vs Nrpe (R)
    c_s = parse_notation("ac-G-Nspe-G-nh2", verify_rdkit=True)
    c_r = parse_notation("ac-G-Nrpe-G-nh2", verify_rdkit=True)
    assert c_s.molecular_formula == c_r.molecular_formula
    assert c_s.isomeric_smiles != c_r.isomeric_smiles
    assert Chem.FindMolChiralCenters(Chem.MolFromSmiles(c_s.isomeric_smiles), includeUnassigned=True)[0][1] == "S"
    assert Chem.FindMolChiralCenters(Chem.MolFromSmiles(c_r.isomeric_smiles), includeUnassigned=True)[0][1] == "R"

    # pH titration of ionizable new peptoids
    assert parse_notation("ac-G-Nasp-G-nh2", pH=7.4).total_charge == -1
    assert parse_notation("ac-G-Nasp-G-nh2", pH=2.0).total_charge == 0
    assert parse_notation("ac-G-Narg-G-nh2", pH=7.4).total_charge == 1
    assert parse_notation("ac-G-Narg-G-nh2", pH=13.5).total_charge == 0
    assert parse_notation("ac-G-Ntyr-G-nh2", pH=7.4).total_charge == 0
    assert parse_notation("ac-G-Ntyr-G-nh2", pH=12.0).total_charge == -1

    # Cyclic peptoid-peptide hybrid using new peptoids + BILN/HELM round-trip
    cyc_pep = parse_notation("cyclo(Nbu-Nmoe-Nrpe-Ncha-A-V)", verify_rdkit=True)
    assert cyc_pep.topology_class == "head_to_tail_cyclic"
    assert infer_parameter_bundles_for_peptide(cyc_pep) == ["PEPTOID_BACKBONE"]
    assert parse_notation(cyc_pep.canonical_biln).isomeric_smiles == cyc_pep.isomeric_smiles
    assert parse_notation(cyc_pep.canonical_helm).isomeric_smiles == cyc_pep.isomeric_smiles

    # Fail-closed guard: cannot N-methylate tertiary-amide peptoids
    for code in ("Nbu", "Nval", "Nmoe", "Nrpe", "Ntyr", "Nasp", "Ntrp", "Narg", "Ncha"):
        with pytest.raises(ValueError, match="peptoid monomer cannot be N-methylated"):
            parse_notation(f"ac-G-me{code}-G-nh2", verify_rdkit=True)

    # Single-edit generator must skip N-methylation on new peptoids cleanly
    edits, _ = generate_single_edits(
        cyc_pep,
        pH=7.4,
        fixed=None,
        limit=100,
        edit_types=["n_methyl"],
        canonical_subset=None,
        nnaa_subset=None,
        enabled={"n_methyl": True},
    )
    assert edits and all(set(e.sites) <= {5, 6} for e in edits)

    # LC-MS QC: new peptoids following Asp must suppress aspartimide hypothesis (no amide NH)
    comp_asp = parse_notation("ac-G-D-Nmoe-A-nh2", verify_rdkit=True)
    _, target_sp = reference_species("ac-G-D-Nmoe-A-nh2")
    hyps = [sp.label for sp in candidate_library(comp_asp, target_sp)]
    assert not any(h.startswith("aspartimide") for h in hyps)

    # PEPTOID_BACKBONE bundle must expand well beyond SAR to all 15 templates with exact charge conservation
    pep_bundle = CROSSLINKER_PARAMETER_BUNDLES["PEPTOID_BACKBONE"]
    assert set(pep_bundle["residue_templates"]) == {
        "SAR", "NPF", "NPL", "NPK", "NPE", "NSP",
        "NPB", "NPV", "NPM", "NRP", "NPY", "NPD", "NPW", "NPR", "NPC",
    }
    audit = audit_bundle_charge_conservation("PEPTOID_BACKBONE")
    assert audit["passed"] is True
    for rname, rinfo in audit["residues"].items():
        assert rinfo["abs_residual_e"] == 0.0, f"{rname}: {rinfo}"


def test_expanded_beta_and_peptoid_3d_geometry_and_validators(tmp_path: Path):
    for label, notation, max_cis in [
        ("beta_expanded", "ac-b3hVal-b3hLeu-b3hAsp-b3hSer-b3hArg-nh2", 0),
        ("peptoid_expanded", "cyclo(Nbu-Nmoe-Nrpe-Ncha-A-V)", 3),
    ]:
        comp = parse_notation(notation, verify_rdkit=True)
        v3d = verify_crosslinked_3d_geometry(comp, num_confs=6, seed=42)
        assert v3d["passed"] is True, f"{label}: {v3d}"
        sdf = tmp_path / f"{label}.sdf"
        _write_minimized_sdf(comp.isomeric_smiles, sdf, seed=42, num_confs=4)
        identity = {"chemical_hash": comp.chemical_hash}
        ref = artifact_reference(tmp_path, sdf.name, job_id=f"t3p2-{label}", identity=identity)
        g_res = graph_validator(
            {"candidates": {"c1": {"artifact": sdf.name, "smiles": comp.isomeric_smiles, "charge": comp.total_charge}}}
        )(tmp_path, [ref], identity)
        assert "c1" in g_res["passed_candidates"], g_res
        geom_res = conformer_geometry_validator(
            {"candidates": {"c1": {"artifact": sdf.name}}, "max_nonproline_cis_bonds": max_cis}
        )(tmp_path, [ref], identity)
        assert "c1" in geom_res["passed_candidates"], geom_res


# ---------------------------------------------------------------------------
# Pillar 3A: Medicinal-chemistry lactam bridges (head-to-SC, SC-to-tail, SC-to-SC)
# ---------------------------------------------------------------------------


def test_head_to_sidechain_lactam_aliases_helm_charges_and_lcms():
    variants = [
        "G-A-V-F-D-nh2@LACTAM_N(5)",
        "G-A-V-F-D-nh2@N_LACTAM(5)",
        "G-A-V-F-D-nh2@LACTAM_HEAD(5)",
        "G-A-V-F-D-nh2@LACTAM(N,5)",
        "G-A-V-F-D-nh2@LACTAM(1,5)",
        "G(1,1)-A-V-F-D(1,3)-nh2",
        "PEPTIDE1{G.A.V.F.D.[am]}$PEPTIDE1,PEPTIDE1,1:R1-5:R3$$$",
    ]
    compiled = [parse_notation(v, pH=7.4, verify_rdkit=True) for v in variants]
    ref = compiled[0]
    assert ref.topology_class == "head_to_sidechain_lactam_cyclic"
    assert ref.canonical_biln == "G(1,1)-A-V-F-D(1,3)-nh2"
    assert ref.total_charge == 0  # free N-term (+1) + Asp COO- (-1) condensed to neutral amide
    assert ref.chemical_spec["connections"][0]["lactam_mode"] == "head_to_sidechain"
    assert infer_parameter_bundles_for_peptide(ref) == ["LACTAM_BRIDGE"]
    for c in compiled[1:]:
        assert c.isomeric_smiles == ref.isomeric_smiles
        assert c.canonical_biln == ref.canonical_biln
        assert c.chemical_hash == ref.chemical_hash
    # Round-trip canonical HELM
    assert parse_notation(ref.canonical_helm, pH=7.4).isomeric_smiles == ref.isomeric_smiles

    # Exact -H2O condensation vs linear uncapped precursor
    lin = parse_notation("G-A-V-F-D-nh2", pH=7.4, verify_rdkit=True)
    assert abs((lin.exact_mass - ref.exact_mass) - 18.010565) < 0.001

    # Position 1 = Lys retains its +1 sidechain amine while its N-terminus closes the lactam;
    # Pro, peptoid Nphe, and beta3-acid partners (b3hAsp, b3hGlu) also work cleanly.
    k_head = parse_notation("K-A-V-F-E-nh2@LACTAM_N(5)", pH=7.4, verify_rdkit=True)
    assert k_head.total_charge == 1
    p_head = parse_notation("P-A-V-F-D-nh2@LACTAM_N(5)", pH=7.4, verify_rdkit=True)
    assert p_head.total_charge == 0
    peptoid_head = parse_notation("Nphe-A-V-F-D-nh2@LACTAM_N(5)", pH=7.4, verify_rdkit=True)
    assert peptoid_head.total_charge == 0
    b3_head = parse_notation("G-A-V-F-b3hAsp-nh2@LACTAM_N(5)", pH=7.4, verify_rdkit=True)
    assert b3_head.total_charge == 0
    assert sorted(infer_parameter_bundles_for_peptide(b3_head)) == ["BETA_BACKBONE", "LACTAM_BRIDGE"]

    # LC-MS QC emits open-ring +H2O hydrolysis hypothesis
    _, target_sp = reference_species(ref.canonical_biln)
    hyps = [sp.label for sp in candidate_library(ref, target_sp)]
    assert "open_lactam_head_to_sidechain_1_5" in hyps


def test_sidechain_to_tail_lactam_aliases_helm_series_and_lcms():
    variants = [
        "ac-G-K-A-V-F-A@LACTAM_C(2)",
        "ac-G-K-A-V-F-A@C_LACTAM(2)",
        "ac-G-K-A-V-F-A@LACTAM_TAIL(2)",
        "ac-G-K-A-V-F-A@LACTAM(2,C)",
        "ac-G-K(1,3)-A-V-F-A(1,2)",
        # In HELM v2, [ac] occupies polymer position 1, so K is 3 and C-terminal A is 7.
        "PEPTIDE1{[ac].G.K.A.V.F.A}$PEPTIDE1,PEPTIDE1,3:R3-7:R2$$$",
    ]
    compiled = [parse_notation(v, pH=7.4, verify_rdkit=True) for v in variants]
    ref = compiled[0]
    assert ref.topology_class == "sidechain_to_tail_lactam_cyclic"
    assert ref.canonical_biln == "ac-G-K(1,3)-A-V-F-A(1,2)"
    assert ref.total_charge == 0  # Lys NH3+ (+1) + C-term COO- (-1) condensed to neutral amide
    assert ref.chemical_spec["connections"][0]["lactam_mode"] == "sidechain_to_tail"
    assert infer_parameter_bundles_for_peptide(ref) == ["LACTAM_BRIDGE"]
    for c in compiled[1:]:
        assert c.isomeric_smiles == ref.isomeric_smiles
        assert c.canonical_biln == ref.canonical_biln
        assert c.chemical_hash == ref.chemical_hash
    assert parse_notation(ref.canonical_helm, pH=7.4).isomeric_smiles == ref.isomeric_smiles

    # Exact -H2O condensation vs linear precursor
    lin = parse_notation("ac-G-K-A-V-F-A", pH=7.4, verify_rdkit=True)
    assert abs((lin.exact_mass - ref.exact_mass) - 18.010565) < 0.001

    # Exact -CH2 homologous series: b3hLys > K > Orn > Dab > Dap
    series = [
        parse_notation(f"ac-G-{res}-A-V-F-A@LACTAM_C(2)", pH=7.4, verify_rdkit=True)
        for res in ("b3hLys", "K", "Orn", "Dab", "Dap")
    ]
    for hi, lo in itertools.pairwise(series):
        assert abs((hi.exact_mass - lo.exact_mass) - 14.01565) < 0.001

    _, target_sp = reference_species(ref.canonical_biln)
    hyps = [sp.label for sp in candidate_library(ref, target_sp)]
    assert "open_lactam_sidechain_to_tail_2_6" in hyps


def test_expanded_sidechain_to_sidechain_and_bicyclic_double_lactam():
    assert {"K", "Orn", "Dab", "Dap", "b3hLys"} == set(LACTAM_AMINE_MONOMERS)
    assert {"D", "E", "b3hAsp", "b3hGlu"} == set(LACTAM_ACID_MONOMERS)

    for amine in ("K", "Orn", "Dab", "Dap", "b3hLys", "dK"):
        for acid in ("D", "E", "b3hAsp", "b3hGlu", "dD"):
            comp = parse_notation(f"ac-G-{amine}-A-V-F-{acid}-G-nh2@LACTAM(2,6)", pH=7.4, verify_rdkit=True)
            assert comp.topology_class == "lactam_cyclic"
            assert comp.total_charge == 0
            assert "LACTAM_BRIDGE" in infer_parameter_bundles_for_peptide(comp)
            assert parse_notation(comp.canonical_biln, pH=7.4).isomeric_smiles == comp.isomeric_smiles
            assert parse_notation(comp.canonical_helm, pH=7.4).isomeric_smiles == comp.isomeric_smiles

    # Bicyclic double lactam combining head-to-sidechain + sidechain-to-tail
    bicyc = parse_notation("G(1,1)-K(2,3)-A-V-D(1,3)-F-A(2,2)", pH=7.4, verify_rdkit=True)
    assert bicyc.topology_class == "multi_bridge_bicyclic"
    assert bicyc.total_charge == 0
    assert len(bicyc.chemical_spec["connections"]) == 2
    lin = parse_notation("G-K-A-V-D-F-A", pH=7.4, verify_rdkit=True)
    assert abs((lin.exact_mass - bicyc.exact_mass) - 2 * 18.010565) < 0.001
    assert parse_notation(bicyc.canonical_biln, pH=7.4).isomeric_smiles == bicyc.isomeric_smiles
    assert parse_notation(bicyc.canonical_helm, pH=7.4).isomeric_smiles == bicyc.isomeric_smiles


@pytest.mark.parametrize(
    "bad_notation,err_fragment",
    [
        ("ac-G-A-V-F-D-nh2@LACTAM_N(5)", "requires a free N-terminus"),
        ("clac-G(1,1)-A-V-F-D(1,3)-nh2", "requires a free N-terminus"),
        ("G-A-V-F-A-nh2@LACTAM_N(5)", "requires a sidechain carboxylate"),
        ("ac-G-K-A-V-F-A-nh2@LACTAM_C(2)", "requires a free C-terminus"),
        ("ac-G-A-A-V-F-A@LACTAM_C(2)", "requires a sidechain amine"),
        ("G(1,1)-A-V-D(1,3)-A(2,2)", "Anchor group 2 must connect exact 2 endpoints"),
        ("G(1,1)-G(2,1)-A-D(1,3)-A(2,2)", "Unsupported peptide-peptide BILN R-group pairing"),
        ("G(1,1)-K(2,3)-A-V-D(1,3)-D(2,3)-A-nh2@LACTAM(2,5)", "Duplicate covalent attachment"),
    ],
)
def test_lactam_fail_closed_guards(bad_notation: str, err_fragment: str):
    with pytest.raises(ValueError, match=err_fragment):
        parse_notation(bad_notation, verify_rdkit=True)


@pytest.mark.parametrize(
    "label,notation",
    [
        ("lactam_head_sc", "G-A-V-F-D-nh2@LACTAM_N(5)"),
        ("lactam_sc_tail", "ac-G-K-A-V-F-A@LACTAM_C(2)"),
        ("lactam_dap_asp", "ac-G-Dap-A-V-F-D-G-nh2@LACTAM(2,6)"),
    ],
)
def test_lactam_3d_geometry_validators_bundle_and_spps(label: str, notation: str, tmp_path: Path):
    comp = parse_notation(notation, verify_rdkit=True)
    assert "LACTAM_BRIDGE" in infer_parameter_bundles_for_peptide(comp)
    v3d = verify_crosslinked_3d_geometry(comp, num_confs=6, seed=42)
    assert v3d["passed"] is True, f"{label}: {v3d}"

    sdf = tmp_path / f"{label}.sdf"
    _write_minimized_sdf(comp.isomeric_smiles, sdf, seed=42, num_confs=4)
    identity = {"chemical_hash": comp.chemical_hash}
    ref = artifact_reference(tmp_path, sdf.name, job_id=f"t3p2-{label}", identity=identity)
    g_res = graph_validator(
        {"candidates": {"c1": {"artifact": sdf.name, "smiles": comp.isomeric_smiles, "charge": comp.total_charge}}}
    )(tmp_path, [ref], identity)
    assert "c1" in g_res["passed_candidates"], g_res

    geom_res = conformer_geometry_validator(
        {"candidates": {"c1": {"artifact": sdf.name}}, "max_nonproline_cis_bonds": 0}
    )(tmp_path, [ref], identity)
    assert "c1" in geom_res["passed_candidates"], geom_res

    dev = score_macrocycle_developability(comp)
    assert "LACTAM_BRIDGE" in dev["recommended_parameter_bundles"]
    spps = recommend_synthesis_and_assembly_conditions(notation)
    route = spps["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]
    assert "lactam" in route.lower()


# ---------------------------------------------------------------------------
# Pillar 3B: CuAAC 1,4-disubstituted 1,2,3-triazole click bridges
# ---------------------------------------------------------------------------


def test_cuaac_triazole_aliases_helm_atom_economy_and_regiochemistry():
    from rdkit import Chem

    assert {"AzAla", "Aha", "AzOrn", "AzLys"} == set(CLICK_AZIDE_MONOMERS)
    assert {"Pra", "Hpg"} == set(CLICK_ALKYNE_MONOMERS)

    variants = [
        "ac-G-AzLys-A-V-F-Pra-G-nh2@CUAAC(2,6)",
        "ac-G-AzLys-A-V-F-Pra-G-nh2@TRIAZOLE(2,6)",
        "ac-G-AzLys-A-V-F-Pra-G-nh2@CLICK(2,6)",
        "ac-G-AzLys(1,3)-A-V-F-Pra(1,3)-G-nh2",
        # In HELM v2, [ac] occupies polymer position 1, so AzLys is 3 and Pra is 7.
        "PEPTIDE1{[ac].G.[AzLys].A.V.F.[Pra].G.[am]}$PEPTIDE1,PEPTIDE1,3:R3-7:R3$$$",
    ]
    compiled = [parse_notation(v, pH=7.4, verify_rdkit=True) for v in variants]
    ref = compiled[0]
    assert ref.topology_class == "triazole_click_cyclic"
    assert ref.canonical_biln == "ac-G-AzLys(1,3)-A-V-F-Pra(1,3)-G-nh2"
    assert ref.total_charge == 0
    conn = ref.chemical_spec["connections"][0]
    assert conn["regiochemistry"] == "1,4-disubstituted-1,2,3-triazole"
    assert conn["azide_residue"] == 2 and conn["alkyne_residue"] == 6
    assert infer_parameter_bundles_for_peptide(ref) == ["CUAAC_TRIAZOLE"]
    for c in compiled[1:]:
        assert c.isomeric_smiles == ref.isomeric_smiles
        assert c.canonical_biln == ref.canonical_biln
        assert c.chemical_hash == ref.chemical_hash
    assert parse_notation(ref.canonical_helm, pH=7.4).isomeric_smiles == ref.isomeric_smiles

    # Exact 100% atom economy vs unclicked linear azido-alkyne precursor
    lin = parse_notation("ac-G-AzLys-A-V-F-Pra-G-nh2", pH=7.4, verify_rdkit=True)
    assert ref.molecular_formula == lin.molecular_formula
    assert abs(ref.exact_mass - lin.exact_mass) < 1e-5
    assert ref.isomeric_smiles != lin.isomeric_smiles

    # Verify regioselective 1,4-disubstituted aromatic 1,2,3-triazole (and NOT 1,5-isomer)
    q_14 = Chem.MolFromSmarts("[#6]n1nnc([#6])[cH]1")
    q_15 = Chem.MolFromSmarts("[#6]n1nn[cH]c1[#6]")
    for az in ("AzAla", "Aha", "AzOrn", "AzLys"):
        for alk in ("Pra", "Hpg"):
            for seq in (
                f"ac-G-{az}-A-V-F-{alk}-G-nh2@CUAAC(2,6)",
                f"ac-G-{alk}-A-V-F-{az}-G-nh2@CUAAC(2,6)",
            ):
                comp = parse_notation(seq, verify_rdkit=True)
                mol = Chem.MolFromSmiles(comp.isomeric_smiles)
                assert mol.HasSubstructMatch(q_14), f"Missing 1,4-triazole in {seq}"
                assert not mol.HasSubstructMatch(q_15), f"Unexpected 1,5-triazole in {seq}"
                assert parse_notation(comp.canonical_biln).isomeric_smiles == comp.isomeric_smiles
                assert parse_notation(comp.canonical_helm).isomeric_smiles == comp.isomeric_smiles

    # Double-click bicyclic peptide
    dbl = parse_notation("ac-G-AzLys(1,3)-A-Pra(2,3)-V-Pra(1,3)-A-Aha(2,3)-G-nh2", verify_rdkit=True)
    assert dbl.topology_class == "multi_bridge_bicyclic"
    mol_dbl = Chem.MolFromSmiles(dbl.isomeric_smiles)
    assert len(mol_dbl.GetSubstructMatches(q_14)) == 2
    assert parse_notation(dbl.canonical_biln).isomeric_smiles == dbl.isomeric_smiles
    assert parse_notation(dbl.canonical_helm).isomeric_smiles == dbl.isomeric_smiles


@pytest.mark.parametrize(
    "bad_notation,err_fragment",
    [
        ("ac-G-AzLys-A-V-F-Aha-G-nh2@CUAAC(2,6)", "requires one azide monomer"),
        ("ac-G-Pra-A-V-F-Hpg-G-nh2@CUAAC(2,6)", "requires one azide monomer"),
        ("ac-G-AzLys-Pra-A-G-nh2@CUAAC(2,3)", "cannot bridge adjacent"),
        ("ac-G-AzLys-A-Pra-G-nh2@CUAAC(2,4,5)", "requires 2 distinct click residue positions"),
    ],
)
def test_cuaac_fail_closed_guards(bad_notation: str, err_fragment: str):
    with pytest.raises(ValueError, match=err_fragment):
        parse_notation(bad_notation, verify_rdkit=True)


@pytest.mark.parametrize(
    "label,notation",
    [
        ("cuaac_azlys_pra", "ac-G-AzLys-A-V-F-Pra-G-nh2@CUAAC(2,6)"),
        ("cuaac_pra_aha_rev", "ac-G-Pra-A-V-F-Aha-G-nh2@CUAAC(2,6)"),
    ],
)
def test_cuaac_3d_geometry_validators_bundle_and_spps(label: str, notation: str, tmp_path: Path):
    comp = parse_notation(notation, verify_rdkit=True)
    assert infer_parameter_bundles_for_peptide(comp) == ["CUAAC_TRIAZOLE"]
    v3d = verify_crosslinked_3d_geometry(comp, num_confs=6, seed=42)
    assert v3d["passed"] is True, f"{label}: {v3d}"

    sdf = tmp_path / f"{label}.sdf"
    _write_minimized_sdf(comp.isomeric_smiles, sdf, seed=42, num_confs=4)
    identity = {"chemical_hash": comp.chemical_hash}
    ref = artifact_reference(tmp_path, sdf.name, job_id=f"t3p2-{label}", identity=identity)
    g_res = graph_validator(
        {"candidates": {"c1": {"artifact": sdf.name, "smiles": comp.isomeric_smiles, "charge": comp.total_charge}}}
    )(tmp_path, [ref], identity)
    assert "c1" in g_res["passed_candidates"], g_res

    geom_res = conformer_geometry_validator(
        {"candidates": {"c1": {"artifact": sdf.name}}, "max_nonproline_cis_bonds": 0}
    )(tmp_path, [ref], identity)
    assert "c1" in geom_res["passed_candidates"], geom_res

    dev = score_macrocycle_developability(comp)
    assert "CUAAC_TRIAZOLE" in dev["recommended_parameter_bundles"]
    spps = recommend_synthesis_and_assembly_conditions(notation)
    route = spps["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]
    assert "CuAAC" in route or "CuSO4" in route
    liabilities = " ".join(spps["spps_synthesis_plan"]["identified_synthesis_liabilities"])
    assert "azido" in liabilities.lower() or "azide" in liabilities.lower()


# ---------------------------------------------------------------------------
# PR #23 Track #7 OpenFF / Psi4 QM/RESP Compatibility & Format Detection
# ---------------------------------------------------------------------------


def test_track7_qm_resp_bundle_parity_export_and_format_detection(tmp_path: Path):
    assert set(QM_RESP_BUNDLE_MODELS) == set(CROSSLINKER_PARAMETER_BUNDLES)
    assert len(CROSSLINKER_PARAMETER_BUNDLES) == 10
    assert audit_all_provisional_bundles()["ok"] is True

    for bid in ("LACTAM_BRIDGE", "CUAAC_TRIAZOLE"):
        exported = export_amber_parameter_bundle(bid, tmp_path / bid.lower())
        assert exported["approved"] is False
        assert exported["charge_audit"]["passed"] is True

        # Track #7 signoff entry recognizes the bundle and enforces conformer_count >= 2 gate
        with pytest.raises(ToolError) as exc_info:
            run_multiconformer_qm_resp_signoff(bid, output_dir=tmp_path / f"qm_{bid.lower()}", conformer_count=1)
        assert getattr(exc_info.value, "code", "") == "qm_resp_signoff_incomplete"

    # OpenFF parameterizer format detector classifies all Phase 2 notations as "notation"
    for sample in (
        "ac-A-S5-A-A-A-S5-A-nh2@RCM_E(2,6)",
        "ac-A-S5-A-A-A-S5-A-nh2@RCM_Z(2,6)",
        "ac-A-S5-A-A-A-S5-A-nh2@STAPLE_E(2,6)",
        "ac-A-S5(1,3,E)-A-A-A-S5(1,3,E)-A-nh2",
        "G-A-V-F-D-nh2@LACTAM_N(5)",
        "ac-G-K-A-V-F-A@LACTAM_C(2)",
        "ac-G-AzLys-A-V-F-Pra-G-nh2@CUAAC(2,6)",
        "ac-G-AzLys-A-V-F-Pra-G-nh2@TRIAZOLE(2,6)",
        "ac-G-AzLys-A-V-F-Pra-G-nh2@CLICK(2,6)",
    ):
        assert detect_peptide_input_format(sample) == "notation", sample
