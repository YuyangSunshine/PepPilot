"""Offline unit tests for deterministic peptide biophysics and comparison tools."""
import json

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.peptide_biophysics import (
    analyze_peptide_properties,
    compare_peptide_sequences,
    screen_linear_peptide_panel,
    validate_linear_peptide_panel,
    validate_peptide_comparison,
    validate_peptide_properties,
)


def test_analyze_peptide_properties_batch_and_validator():
    seqs = ["KKKKKKKKKK", "RRRRRRRRRR", "DIADLLDGKD"]
    raw = analyze_peptide_properties(sequences=seqs, ph=7.4)
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["count"] == 3
    p_k, p_r, p_neg = data["peptides"]
    assert p_k["length"] == 10 and p_k["basic_kr_count"] == 10
    assert p_k["arg_to_kr_ratio"] == 0.0 and p_r["arg_to_kr_ratio"] == 1.0
    assert p_k["max_poly_basic_run"] == 10
    assert p_neg["net_charge_at_ph"] < -2.0
    assert p_neg["formal_sidechain_charge"] == -3
    assert p_r["boman_index"] > p_k["boman_index"]
    assert validate_peptide_properties(raw, {"sequences": seqs, "ph": 7.4}) is True
    assert validate_peptide_properties(raw, {"sequences": seqs}) is True
    # Tampering fails closed
    tampered = dict(data, count=99)
    assert validate_peptide_properties(tampered, {"sequences": seqs, "ph": 7.4}) is False
    assert validate_peptide_properties(None, {}) is False


def test_analyze_peptide_properties_hydrophobic_moment_and_errors():
    # Ideal amphipathic alpha-helix: alternating hydrophobic/cationic periodicity
    amp = "KLAKLAKKLAKLAK"
    data = json.loads(analyze_peptide_properties(sequences=[amp], ph=7.4, angle_deg=100.0))
    m = data["peptides"][0]
    assert m["hydrophobic_moment_alpha"] > 0.5
    assert m["hydrophobic_moment_at_angle"] == m["hydrophobic_moment_alpha"]
    assert m["net_charge_at_ph"] > 5.0

    with pytest.raises(ToolError, match="non-canonical"):
        analyze_peptide_properties(sequences=["ACDXEF"])
    with pytest.raises(ToolError, match="sequences must be a list"):
        analyze_peptide_properties(sequences=[])


def test_compare_peptide_sequences_truncation_and_substitutions():
    seq_a = "LSRTRAAAPNSRIFTRRRRRRRRRC"
    seq_b = "LSRTRAAAPNSRIFTRC"
    raw = compare_peptide_sequences(sequence_a=seq_a, sequence_b=seq_b, ph=7.4)
    data = json.loads(raw)
    assert data["status"] == "ok"
    aln = data["alignment"]
    assert aln["deletions_in_b"] == 8
    assert aln["insertions_in_b"] == 0
    assert data["deltas_b_minus_a"]["arg_count"] == -8
    assert data["deltas_b_minus_a"]["max_poly_basic_run"] < 0
    assert validate_peptide_comparison(raw, {"sequence_a": seq_a, "sequence_b": seq_b}) is True
    assert validate_peptide_comparison(raw, {"sequence_a": seq_b, "sequence_b": seq_a}) is False

    # Point mutations
    raw2 = compare_peptide_sequences(sequence_a="TSFAEYWALLSP", sequence_b="ASFAEYWNLLSP", angle_deg=160.0)
    d2 = json.loads(raw2)
    assert d2["angle_deg"] == 160.0
    assert d2["alignment"]["substitutions"] == ["T1A", "A8N"]
    assert d2["alignment"]["substitution_count"] == 2
    assert validate_peptide_comparison(
        raw2, {"sequence_a": "TSFAEYWALLSP", "sequence_b": "ASFAEYWNLLSP", "angle_deg": 160.0}
    ) is True


def test_screen_linear_peptide_panel_cpp_and_hormone_modes():
    seqs = ["KIKKILSKIKKLLK", "RRRRRRRRRRKK", "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT", "BAD123"]
    raw = screen_linear_peptide_panel(
        sequences=seqs,
        labels=["C1", "PolyR", "Glucagon", "Invalid"],
        mode="cpp",
        reference_sequence="KIKKILSKIKKLLK",
        min_length=10,
        max_length=25,
        max_net_charge=10.0,
        max_homopolymer_run=4,
        max_identity_to_ref=0.80,
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["valid_count"] == 3
    assert data["evidence_id"].startswith("calculation:sha256:")
    by_lbl = {it["label"]: it for it in data["items"]}
    assert by_lbl["C1"]["passes_constraints"] is False  # identity_to_ref == 1.0 > 0.80
    assert by_lbl["PolyR"]["max_R_run"] == 10
    assert by_lbl["PolyR"]["passes_constraints"] is False
    assert by_lbl["Glucagon"]["passes_constraints"] is False  # len 29 > 25
    assert by_lbl["Invalid"]["valid"] is False
    assert validate_linear_peptide_panel(
        raw,
        {
            "sequences": seqs,
            "labels": ["C1", "PolyR", "Glucagon", "Invalid"],
            "mode": "cpp",
            "reference_sequence": "KIKKILSKIKKLLK",
            "min_length": 10,
            "max_length": 25,
            "max_net_charge": 10.0,
            "max_homopolymer_run": 4,
            "max_identity_to_ref": 0.80,
        },
    ) is True

    # Hormone mode checks GLP-1 / GCGR identity and pos1_2_3
    h_raw = screen_linear_peptide_panel(
        sequences=["HAEGTFTSDVSSYLEGQAAKEFIAWLVKGR", "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT"],
        mode="hormone",
    )
    h_data = json.loads(h_raw)
    assert h_data["items"][0]["id_to_hGLP1"] == 1.0
    assert h_data["items"][1]["id_to_hGCGR"] == 1.0
    assert h_data["items"][0]["pos1_2_3"] == "HAE"
    assert h_data["items"][1]["pos1_2_3"] == "HSQ"


def test_aliases_and_relaxed_bounds_with_grant_schemas():
    from peppilot.engines.cyclic_peptide_descriptors import (
        batch_compute_cyclic_peptide_descriptors,
    )
    from peppilot.engines.macrocycle_edits import enumerate_macrocycle_edits
    from peppilot.chemistry.small_molecule import predict_admet_properties

    # 1. analyze_peptide_properties singular sequence alias + stapled strip_non_canonical
    raw_single = analyze_peptide_properties(sequence="KLAKLAKKLAKLAK")
    d_single = json.loads(raw_single)
    assert d_single["count"] == 1
    assert validate_peptide_properties(raw_single, {"sequence": "KLAKLAKKLAKLAK"}) is True

    raw_stapled = analyze_peptide_properties(
        sequences=["DISGINASVVS5IQKS5IDRLNEVAKNLNESLIDLQEL", "IKLSKKTKKNLKKVLKGSXIKGSXIAVAKMV"],
        strip_non_canonical=True,
    )
    d_stapled = json.loads(raw_stapled)
    assert d_stapled["count"] == 2
    assert validate_peptide_properties(
        raw_stapled,
        {
            "sequences": ["DISGINASVVS5IQKS5IDRLNEVAKNLNESLIDLQEL", "IKLSKKTKKNLKKVLKGSXIKGSXIAVAKMV"],
            "strip_non_canonical": True,
        },
    ) is True

    # 2. compare_peptide_sequences seq1/seq2 aliases
    raw_cmp = compare_peptide_sequences(seq1="TSFAEYWALLSP", seq2="ASFAEYWNLLSP")
    assert validate_peptide_comparison(raw_cmp, {"seq1": "TSFAEYWALLSP", "seq2": "ASFAEYWNLLSP"}) is True

    # 3. screen_linear_peptide_panel min_net_charge, max_charge, sequence, references='none', mismatched labels
    raw_panel = screen_linear_peptide_panel(
        sequences=["FP", "FF"],
        labels=["FP", "FF", "F", "extra"],
        mode="amp",
        min_net_charge=2.0,
        max_charge=11.0,
        references="none",
    )
    d_panel = json.loads(raw_panel)
    assert d_panel["count"] == 2
    assert d_panel["items"][0]["passes_constraints"] is False  # charge < 2.0
    assert validate_linear_peptide_panel(
        raw_panel,
        {
            "sequences": ["FP", "FF"],
            "labels": ["FP", "FF", "F", "extra"],
            "mode": "amp",
            "min_net_charge": 2.0,
            "max_charge": 11.0,
            "references": "none",
        },
    ) is True

    raw_panel_single = screen_linear_peptide_panel(sequence="SWLRDIWDWIEEVLSDFK", mode="amp")
    assert json.loads(raw_panel_single)["count"] == 1
    assert validate_linear_peptide_panel(raw_panel_single, {"sequence": "SWLRDIWDWIEEVLSDFK", "mode": "amp"}) is True

    # 4. PepPilot small-molecule ADMET screening accepts a SMILES batch
    admet = predict_admet_properties(["CCO"])
    assert admet["total"] == 1

    # 5. Grant schema checks for all updated tools (pydantic-backed)
    for fn, args in [
        (analyze_peptide_properties, {"sequence": "KLAKLAKKLAKLAK"}),
        (compare_peptide_sequences, {"seq1": "KLAK", "seq2": "KLRK"}),
        (screen_linear_peptide_panel, {"sequence": "KLAK", "min_net_charge": 2, "max_charge": 10, "references": "none"}),
        (enumerate_macrocycle_edits, {"parent_smiles": "CC(=O)NC", "mw_min": 0, "max_tanimoto": 1.0}),
        (batch_compute_cyclic_peptide_descriptors, {"smiles_list": ["CC(=O)NC"], "include_ranking": True}),
    ]:
        tool = fn._peppilot_tool
        schema = tool.parameters_schema()
        assert schema.get("type") == "object"
        tool.args_schema.model_validate(args)


def test_screen_linear_peptide_panel_v12_helicity_liabilities_and_diversity():
    # Compare strong helical amphipathic peptide vs over-glycinated/serinated variant + liability motif
    seqs = [
        "FALALKKALKALKKAL",     # strong helix
        "ILKKVGSKIAKTVGSIAK",   # GP/ST interrupted
        "GIKSIAKHVAKTVSSIAK",   # near-similar to #2
        "DGNGDPMCKKKK",         # chemical liabilities: DG, NG, DP, M, unpaired C
    ]
    raw = screen_linear_peptide_panel(
        sequences=seqs,
        labels=["Parent", "C2", "C3", "Liab"],
        mode="acp",
        max_pairwise_identity=0.45,
    )
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["mode"] == "amp"
    assert data["panel_passes_diversity"] is False
    assert data["most_similar_pair"] is not None
    assert set(data["most_similar_pair"]["pair"]) == {"C2", "C3"}
    assert data["most_similar_pair"]["identity"] >= 0.5

    by_lbl = {it["label"]: it for it in data["items"]}
    assert by_lbl["Parent"]["helix_Pa"] > by_lbl["C2"]["helix_Pa"]
    assert by_lbl["Parent"]["helix_ddG"] < by_lbl["C2"]["helix_ddG"]
    assert by_lbl["C2"]["muH_a_eff"] < by_lbl["C2"]["muH_a"]
    assert by_lbl["Parent"]["aromatic_wfy"] == 1
    assert by_lbl["C2"]["aromatic_wfy"] == 0
    assert by_lbl["Parent"]["unique_aa"] == 4
    assert by_lbl["Parent"]["entropy"] > 1.5
    liab_flags = set(by_lbl["Liab"]["chem_liabilities"])
    assert {"asp_isomerization_motif", "asn_deamidation_motif", "dp_acid_cleavage", "met_oxidation", "unpaired_cys"} <= liab_flags

    assert validate_linear_peptide_panel(
        raw,
        {"sequences": seqs, "labels": ["Parent", "C2", "C3", "Liab"], "mode": "acp", "max_pairwise_identity": 0.45},
    ) is True


def test_screen_linear_peptide_panel_high_max_homopolymer_and_protease_mode():
    seqs = ["CAYQWQRPVDRIR", "WRM", "PP", "VGINYWLAHK"]
    args = {
        "labels": ["1", "2", "3", "4"],
        "max_homopolymer_run": 100,
        "mode": "protease",
        "sequences": seqs,
    }
    tool = screen_linear_peptide_panel._peppilot_tool
    schema = tool.parameters_schema()
    assert schema.get("type") == "object"
    tool.args_schema.model_validate(args)
    raw = screen_linear_peptide_panel(**args)
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["valid_count"] == 4
    assert validate_linear_peptide_panel(raw, args) is True

