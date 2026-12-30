import json
import time

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.macrocycle_edits import (
    enumerate_macrocycle_edits,
    macrocycle_edits_result_validator,
)

# Real 7-mer cyclic peptide scaffold from public macrocycle chemistry (0 N-Me, 4 NH, 2 Pro, 1 Bn-Gly)
RESCUE_PARENT = (
    "CC(C)C[C@H]1NC(=O)[C@@H]2CCCN2C(=O)CN(Cc2ccccc2)C(=O)"
    "[C@@H](CC(C)C)NC(=O)[C@@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccccc2)NC1=O"
)

# Real 7-mer partially N-methylated cyclic peptide scaffold (2 N-Me, 2 NH)
LEAD_PARENT = (
    "CC(C)C[C@H]1NC(=O)[C@@H](C)N(C)C(=O)[C@@H]2CCCN2C(=O)"
    "[C@H](Cc2ccccc2)NC(=O)[C@H](CC(C)C)N(C)C(=O)[C@H]2CCCN2C(=O)CN(Cc2ccccc2)C1=O"
)


def test_enumerate_pampa_opt_synergistic_edits_and_validator():
    t0 = time.monotonic()
    raw = enumerate_macrocycle_edits(
        parent_smiles=RESCUE_PARENT,
        mode="pampa_opt",
        max_candidates=6,
        min_tanimoto=0.62,
        max_tanimoto=0.78,
        mw_min=300.0,
        mw_max=1600.0,
        clogp_min=0.0,
        clogp_max=6.0,
        tpsa_max=350.0,
        num_conformers=8,
    )
    elapsed_first = time.monotonic() - t0
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["tool"] == "enumerate_macrocycle_edits"
    assert data["evidence_id"].startswith("calculation:sha256:")
    cands = data["candidates"]
    assert len(cands) >= 3
    # Every candidate must be distinct, non-identical to parent, valid macrocycle, within bounds, Tanimoto >= 0.60
    seen = set()
    for c in cands:
        assert c["smiles"] != data["parent"]["canonical_smiles"]
        assert c["smiles"] not in seen
        seen.add(c["smiles"])
        assert c["MaxRing"] >= 12
        assert 300.0 <= c["MW"] <= 1600.0
        assert 0.0 <= c["LogP"] <= 6.0
        assert c["TPSA"] <= 350.0
        assert c["tanimoto"] >= 0.60
        assert c.get("eff_shielded_frac") is not None
        assert c.get("dg_transfer_w2c_kcal") is not None

    # Top candidate should improve shielding over unmethylated parent
    assert cands[0]["eff_shielded_frac"] >= data["parent"]["eff_shielded_frac"]

    # Deterministic validator recheck should pass quickly (using 3D cache)
    t1 = time.monotonic()
    ok = macrocycle_edits_result_validator(
        data,
        {
            "parent_smiles": RESCUE_PARENT,
            "mode": "pampa_opt",
            "max_candidates": 6,
            "min_tanimoto": 0.62,
            "max_tanimoto": 0.78,
            "mw_min": 300.0,
            "mw_max": 1600.0,
            "clogp_min": 0.0,
            "clogp_max": 6.0,
            "tpsa_max": 350.0,
            "num_conformers": 8,
        },
    )
    elapsed_val = time.monotonic() - t1
    assert ok is True
    assert elapsed_val < max(2.0, elapsed_first * 0.5)

    # Tampering must fail validation
    data["candidates"][0]["tanimoto"] = 0.9999
    assert not macrocycle_edits_result_validator(
        data, {"parent_smiles": RESCUE_PARENT, "mode": "pampa_opt", "max_candidates": 6, "num_conformers": 8}
    )


def test_enumerate_chameleonic_preserves_strategic_nh_and_computes_hexane():
    raw = enumerate_macrocycle_edits(
        parent_smiles=LEAD_PARENT,
        mode="chameleonic",
        max_candidates=5,
        min_tanimoto=0.55,
        max_tanimoto=0.92,
        mw_min=500.0,
        mw_max=1400.0,
        clogp_min=0.0,
        clogp_max=6.0,
        tpsa_max=350.0,
        hexane_3d_psa_max=120.0,
        num_conformers=8,
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["mode"] == "chameleonic"
    assert data["parent"]["hexane_3d_psa_A2"] is not None
    cands = data["candidates"]
    assert len(cands) >= 2
    for c in cands:
        assert c["AmideNH"] >= 2
        assert c.get("hexane_3d_psa_A2") is not None
        assert c.get("delta_3d_psa_w_minus_hex_A2") is not None


def test_enumerate_d_only_and_invalid_inputs():
    raw = enumerate_macrocycle_edits(
        parent_smiles=RESCUE_PARENT,
        mode="pampa_opt",
        max_candidates=4,
        allow_n_methylation=False,
        allow_d_inversion=True,
        allow_sidechain_edits=True,
        num_conformers=8,
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert len(data["candidates"]) >= 2
    for c in data["candidates"]:
        assert all(not e.startswith("NMe@") for e in c["edits"])

    with pytest.raises(ToolError):
        enumerate_macrocycle_edits(parent_smiles="NOT_A_SMILES")
    with pytest.raises(ToolError):
        enumerate_macrocycle_edits(parent_smiles="CC(=O)NC")  # not a macrocycle
