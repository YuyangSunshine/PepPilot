"""Unit and live-OpenMM tests for simulate_peptide_3d_openmm."""

from __future__ import annotations

import json

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.peptide_openmm_md import (
    simulate_peptide_3d_openmm,
    validate_peptide_3d_openmm,
)


def test_simulate_peptide_3d_openmm_live_helix_and_validator():
    pytest.importorskip("openmm")
    # Compare strong helical parent vs Gly/Ser-interrupted variant with 2 ps fast MD for unit-test speed
    seqs = ["FALALKKALKALKKAL", "ILKKVGSKIAKTVGSIAK"]
    raw = simulate_peptide_3d_openmm(
        sequences=seqs,
        labels=["Parent", "GlySer"],
        c_terminus="amidated",
        initial_conformation="alpha_helix",
        md_ps=2.0,
        seed=42,
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["count"] == 2
    assert data["c_terminus"] == "amidated"
    assert data["evidence_id"].startswith("prediction:sha256:")

    p0, p1 = data["items"]
    assert p0["sequence"] == "FALALKKALKALKKAL"
    assert p0["e_minimized_kj_mol"] < p0["e_init_kj_mol"]
    assert p0["total_sasa_A2"] > 500.0
    assert 0.0 <= p0["helix_fraction_3d"] <= 1.0
    assert p0["rg_A"] > 3.0
    assert p1["sequence"] == "ILKKVGSKIAKTVGSIAK"

    args = {
        "sequences": seqs,
        "labels": ["Parent", "GlySer"],
        "c_terminus": "amidated",
        "initial_conformation": "alpha_helix",
        "md_ps": 2.0,
        "seed": 42,
    }
    assert validate_peptide_3d_openmm(raw, args) is True
    # Tampering fails closed
    tampered = dict(data, count=99)
    assert validate_peptide_3d_openmm(tampered, args) is False
    assert validate_peptide_3d_openmm(raw, {"sequence": "KLAKLAK"}) is False


def test_simulate_peptide_3d_openmm_schema_and_input_errors():
    tool = simulate_peptide_3d_openmm._peppilot_tool
    schema = tool.parameters_schema()
    assert schema.get("type") == "object"
    tool.args_schema.model_validate({"sequence": "FALALKKALKALKKAL", "c_terminus": "amidated"})
    assert callable(tool.result_validator)

    with pytest.raises(ToolError, match="non-canonical"):
        simulate_peptide_3d_openmm(sequence="FALAXKKAL")
