"""Offline unit tests for peptide membrane partitioning, structure propensity, and novelty tools."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines import peptide_membrane_structure as pms
from peppilot.engines.peptide_membrane_structure import (
    analyze_peptide_membrane_and_structure,
    check_peptide_sequence_novelty,
    validate_membrane_and_structure,
    validate_peptide_novelty,
)


def test_membrane_and_structure_distinguishes_parent_vs_over_glycinated_and_his_ph():
    seqs = [
        "FALALKKALKALKKAL",     # parent FLAK 17 AM: strong helix + stronger membrane affinity
        "ILKKVGSKIAKTVGSIAK",   # over-glycinated/serinated: weaker helix & weaker membrane partitioning
        "GIKSIAKHVAKTVSSIAK",   # His-containing: larger pH 6.5 vs 7.4 charge shift
        "KLVFFAKLVFFA",         # amyloidogenic beta-sheet core (Abeta KLVFF repeat)
    ]
    raw = analyze_peptide_membrane_and_structure(
        sequences=seqs,
        labels=["Parent", "C2_GlySer", "C3_His", "Amyloid"],
        c_terminus="amidated",
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["c_terminus"] == "amidated"
    assert data["count"] == 4
    assert data["evidence_id"].startswith("calculation:sha256:")

    by_lbl = {it["label"]: it for it in data["items"]}
    # C-terminal amidation raises pH 7.4 net charge by ~+1.0 relative to free termini
    assert by_lbl["Parent"]["charge_ph74"] > 5.0
    # Parent has more favorable bilayer interface partitioning (more negative dg_wif) & stronger helix than C2
    assert by_lbl["Parent"]["dg_wif_kcal_mol"] < by_lbl["C2_GlySer"]["dg_wif_kcal_mol"]
    assert by_lbl["Parent"]["pace_scholtz_helix_ddg_mean"] < by_lbl["C2_GlySer"]["pace_scholtz_helix_ddg_mean"]
    assert by_lbl["Parent"]["chou_fasman_p_alpha"] > by_lbl["C2_GlySer"]["chou_fasman_p_alpha"]
    # His-containing peptide shows positive pH 6.5 - pH 7.4 charge shift (> +0.2)
    assert by_lbl["C3_His"]["delta_charge_tumor_ph65_minus_74"] > by_lbl["C2_GlySer"]["delta_charge_tumor_ph65_minus_74"]
    # Amyloid KLVFFA repeat has strong beta propensity & clearly elevated 6-mer aggregation hotspot
    assert by_lbl["Amyloid"]["chou_fasman_p_beta"] > 1.15
    assert by_lbl["Amyloid"]["max_6mer_beta_agg_score"] > 0.8
    assert by_lbl["Amyloid"]["max_6mer_beta_agg_score"] > by_lbl["C2_GlySer"]["max_6mer_beta_agg_score"]

    # Fail-closed recomputing validator
    args = {"sequences": seqs, "labels": ["Parent", "C2_GlySer", "C3_His", "Amyloid"], "c_terminus": "amidated"}
    assert validate_membrane_and_structure(raw, args) is True
    tampered = dict(data, count=99)
    assert validate_membrane_and_structure(tampered, args) is False
    assert validate_membrane_and_structure(None, {}) is False


def test_membrane_and_structure_single_alias_and_errors():
    raw = analyze_peptide_membrane_and_structure(sequence="KLAKLAKKLAKLAK", c_terminus="-NH2")
    data = json.loads(raw)
    assert data["count"] == 1
    assert data["c_terminus"] == "amidated"
    assert validate_membrane_and_structure(raw, {"sequence": "KLAKLAKKLAKLAK", "c_terminus": "-NH2"}) is True

    with pytest.raises(ToolError, match="non-canonical"):
        analyze_peptide_membrane_and_structure(sequence="KLAKXKLAK")
    with pytest.raises(ToolError, match="c_terminus"):
        analyze_peptide_membrane_and_structure(sequence="KLAKLAK", c_terminus="methylated")


def test_check_peptide_sequence_novelty_offline_mocked(monkeypatch):
    def fake_get(url, params=None, timeout=15):
        q = (params or {}).get("query", "")
        if "uniparc" in url:
            if "DC55B3A0" in q:  # MD5 prefix of FALALKKALKALKKAL
                payload = {
                    "results": [
                        {
                            "uniParcId": "UPI0000123456",
                            "uniParcCrossReferences": [{"database": "PATENTS", "id": "US6875744B2"}],
                        }
                    ]
                }
            else:
                payload = {"results": []}
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)
        if "europepmc" in url:
            if "FALALKKALKALKKAL" in q:
                payload = {"hitCount": 2, "resultList": {"result": [{"pmid": "12345", "pubYear": "2005", "title": "FLAK peptide"}]}}
            else:
                payload = {"hitCount": 0, "resultList": {"result": []}}
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: payload)
        raise AssertionError(f"Unexpected URL: {url}")

    def fake_post(url, json=None, timeout=15):
        val = json["query"]["parameters"]["value"]
        if val == "FALALKKALKALKKAL":
            return SimpleNamespace(status_code=204, text="", raise_for_status=lambda: None)
        return SimpleNamespace(
            status_code=200,
            text='{"total_count": 0}',
            raise_for_status=lambda: None,
            json=lambda: {"total_count": 0, "result_set": []},
        )

    monkeypatch.setattr(pms.requests, "get", fake_get)
    monkeypatch.setattr(pms.requests, "post", fake_post)

    seqs = ["FALALKKALKALKKAL", "KWKSLVKGVAKIVKSAAK"]
    raw = check_peptide_sequence_novelty(sequences=seqs, include_pdb=True)
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["count"] == 2
    assert data["items"][0]["novelty_status"] == "known_in_public_archives"
    assert data["items"][0]["uniparc"]["exact_hit_count"] == 1
    assert data["items"][0]["europe_pmc"]["hit_count"] == 2
    assert data["items"][1]["novelty_status"] == "novel_in_queried_public_archives"
    assert data["items"][1]["rcsb_pdb"]["entity_hit_count"] == 0

    assert validate_peptide_novelty(raw, {"sequences": seqs, "include_pdb": True}) is True
    assert validate_peptide_novelty(raw, {"sequences": ["KWKSLVKGVAKIVKSAAK"], "include_pdb": True}) is False


def test_new_tools_grant_schemas_valid_draft202012():
    for fn, args in [
        (analyze_peptide_membrane_and_structure, {"sequences": ["FALALKKALKALKKAL"], "c_terminus": "amidated"}),
        (check_peptide_sequence_novelty, {"sequence": "KWKSLVKGVAKIVKSAAK", "include_pdb": False}),
    ]:
        tool = fn._peppilot_tool
        schema = tool.parameters_schema()
        assert schema.get("type") == "object"
        tool.args_schema.model_validate(args)


def test_membrane_and_structure_all_polar_and_all_hydrophobic_edge_cases():
    # Previously raised KeyError('hydrophobic_face_purity') on all-polar ('PP') or all-hydrophobic ('YVW', 'YVY') peptides
    seqs = ["PP", "YVW", "YVY", "CAYQWQRPVDRIR", "WRM"]
    raw = analyze_peptide_membrane_and_structure(sequences=seqs, labels=["PP", "YVW", "YVY", "CAY", "WRM"])
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["count"] == 5
    by_lbl = {it["label"]: it for it in data["items"]}
    assert by_lbl["PP"]["hydrophobic_arc_deg"] == 0.0
    assert by_lbl["PP"]["hydrophobic_face_purity"] == 0.0
    assert by_lbl["YVW"]["hydrophobic_arc_deg"] == 360.0
    assert by_lbl["YVW"]["hydrophobic_face_purity"] == 1.0
    assert by_lbl["YVY"]["hydrophobic_face_purity"] == 1.0
    assert validate_membrane_and_structure(raw, {"sequences": seqs, "labels": ["PP", "YVW", "YVY", "CAY", "WRM"]}) is True


def test_check_peptide_sequence_novelty_retries_transient_503(monkeypatch):
    calls = {"epmc": 0}
    monkeypatch.setattr(pms, "sleep", lambda _s: None)

    def fake_get(url, params=None, timeout=25):
        if "uniparc" in url:
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"results": []})
        if "europepmc" in url:
            calls["epmc"] += 1
            if calls["epmc"] <= 3:
                return SimpleNamespace(status_code=503, raise_for_status=lambda: (_ for _ in ()).throw(RuntimeError("503")))
            return SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {"hitCount": 0, "resultList": {"result": []}},
            )
        raise AssertionError(url)

    monkeypatch.setattr(pms.requests, "get", fake_get)
    raw = check_peptide_sequence_novelty(sequence="KWKSLVKGVAKIVKSAAK", include_pdb=False)
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert calls["epmc"] == 4
    assert validate_peptide_novelty(raw, {"sequence": "KWKSLVKGVAKIVKSAAK", "include_pdb": False}) is True
