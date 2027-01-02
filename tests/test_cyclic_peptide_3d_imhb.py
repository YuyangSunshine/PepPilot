"""Offline unit tests for deterministic RDKit + GFN-FF ALPB (water/CHCl3/hexane) 3D cyclic-peptide tool."""
import json
import shutil
import time

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.cyclic_peptide_3d_imhb import (
    analyze_cyclic_peptide_3d_imhb,
    validate_cyclic_peptide_3d_imhb,
)

# Real cyclic hexapeptide (cyclo[Ala-Ala-Ala-Ala-Ala-Ala]) and per-N-methylated analog
CYCLO_HEXAPEPTIDE = "C[C@@H]1NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC(=O)[C@H](C)NC1=O"
CYCLO_NME_HEXAPEPTIDE = "C[C@@H]1N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C(=O)[C@H](C)N(C)C1=O"


def test_analyze_cyclic_peptide_3d_imhb_hexane_cache_and_determinism():
    raw1 = analyze_cyclic_peptide_3d_imhb(smiles=CYCLO_HEXAPEPTIDE, num_conformers=8, energy_window_kcal=5.0)
    t0 = time.perf_counter()
    raw2 = analyze_cyclic_peptide_3d_imhb(smiles=CYCLO_HEXAPEPTIDE, num_conformers=8, energy_window_kcal=5.0)
    dt_cached = time.perf_counter() - t0
    assert raw1 == raw2  # exact bit-for-bit determinism
    assert dt_cached < 0.25  # canonical-SMILES cache hit is near-instant

    data = json.loads(raw1)
    assert data["status"] == "ok"
    assert data["tool"] == "analyze_cyclic_peptide_3d_imhb"
    assert data["version"] == "2.1.0"
    assert data["descriptors_2d_ref"]["AmideNHHydrogenCount"] == 6
    assert data["descriptors_2d_ref"]["NMeAmideCount"] == 0

    expected_backend = "xtb-gfnff-alpb" if shutil.which("xtb") else "rdkit-mmff94-dielectric"
    assert data["solvent_contrast"]["backend"] == expected_backend
    assert isinstance(data["solvent_contrast"]["dg_transfer_water_to_chcl3_kcal"], float)
    assert isinstance(data["solvent_contrast"]["hexane_3d_psa_A2"], float)
    assert isinstance(data["solvent_contrast"]["delta_3d_psa_water_minus_hexane_A2"], float)
    assert data["solvent_contrast"]["hexane_3d_psa_A2"] > 0.0
    assert data["amide_shielding_summary"]["hexane_3d_psa_A2"] == data["solvent_contrast"]["hexane_3d_psa_A2"]

    bm = data["boltzmann_membrane_chcl3"]
    assert 0.0 <= bm["effective_total_amide_shielded_fraction"] <= 1.0
    assert 0.0 <= bm["nh_only_imhb_shielded_fraction"] <= 1.0
    assert 0.0 <= bm["exposed_amide_nh_count_mean"] <= 6.0
    assert bm["polar_sasa_A2"] > 0.0
    assert bm["total_sasa_A2"] > bm["polar_sasa_A2"]
    assert 0.0 < bm["polar_sasa_fraction"] < 1.0
    assert bm["radius_of_gyration_A"] > 2.0

    # Validator passes on valid output and fails closed on tampering or arg mismatch
    assert validate_cyclic_peptide_3d_imhb(
        raw1, {"smiles": CYCLO_HEXAPEPTIDE, "num_conformers": 8, "energy_window_kcal": 5.0}
    ) is True
    tampered = dict(data)
    tampered["boltzmann_membrane_chcl3"] = dict(bm, imhb_count_mean=99.0)
    assert validate_cyclic_peptide_3d_imhb(
        tampered, {"smiles": CYCLO_HEXAPEPTIDE, "num_conformers": 8, "energy_window_kcal": 5.0}
    ) is False
    assert validate_cyclic_peptide_3d_imhb(raw1, {"smiles": CYCLO_NME_HEXAPEPTIDE, "num_conformers": 8}) is False


def test_permethylated_cyclic_peptide_beats_unmethylated_on_effective_shielding_and_transfer():
    d_nh = json.loads(analyze_cyclic_peptide_3d_imhb(smiles=CYCLO_HEXAPEPTIDE, num_conformers=8))
    d_nme = json.loads(analyze_cyclic_peptide_3d_imhb(smiles=CYCLO_NME_HEXAPEPTIDE, num_conformers=8))

    assert d_nme["amide_shielding_summary"]["chemical_n_me_amide_fraction"] == 1.0
    assert d_nme["amide_shielding_summary"]["effective_total_amide_shielded_fraction"] == 1.0
    assert d_nme["amide_shielding_summary"]["effective_total_amide_shielded_fraction"] >= (
        d_nh["amide_shielding_summary"]["effective_total_amide_shielded_fraction"]
    )
    assert d_nme["boltzmann_membrane_chcl3"]["exposed_amide_nh_count_mean"] == 0.0
    assert d_nme["boltzmann_membrane_chcl3"]["polar_sasa_fraction"] < (
        d_nh["boltzmann_membrane_chcl3"]["polar_sasa_fraction"]
    )
    if shutil.which("xtb"):
        assert d_nme["solvent_contrast"]["dg_transfer_water_to_chcl3_kcal"] < (
            d_nh["solvent_contrast"]["dg_transfer_water_to_chcl3_kcal"]
        )


def test_invalid_inputs_raise_tool_error():
    with pytest.raises(ToolError, match="Invalid molecular SMILES"):
        analyze_cyclic_peptide_3d_imhb(smiles="NOT_A_SMILES")
    with pytest.raises(ToolError, match="connected molecular graph"):
        analyze_cyclic_peptide_3d_imhb(smiles="CC(=O)N.CC(=O)N")


def test_isomeric_smiles_alias_and_grant_schema():
    args = {"isomeric_smiles": CYCLO_HEXAPEPTIDE, "num_conformers": 8, "energy_window_kcal": 5.0}
    tool = analyze_cyclic_peptide_3d_imhb._peppilot_tool
    schema = tool.parameters_schema()
    assert schema.get("type") == "object"
    tool.args_schema.model_validate(args)

    raw_alias = analyze_cyclic_peptide_3d_imhb(**args)
    raw_primary = analyze_cyclic_peptide_3d_imhb(smiles=CYCLO_HEXAPEPTIDE, num_conformers=8, energy_window_kcal=5.0)
    assert raw_alias == raw_primary
    assert validate_cyclic_peptide_3d_imhb(raw_alias, args) is True
    assert validate_cyclic_peptide_3d_imhb(raw_alias, {"isomeric_smiles": CYCLO_NME_HEXAPEPTIDE, "num_conformers": 8}) is False
