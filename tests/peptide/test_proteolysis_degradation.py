"""Deterministic unit and regression tests for Track #13 (GI/serum proteolysis & chemical degradation)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from peppilot.chemistry.proteolysis_degradation import (
    ASN_DEAMIDATION_REF_T12_DAYS,
    ASP_ASPARTIMIDE_REF,
    benchmark_stability_dataset,
    binary_roc_auc,
    cluster_sequence_families,
    compare_stability_variants,
    predict_stability_kinetics,
    spearman_rho,
)
from peppilot.mcp.server import PepPilotMCPServer

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPT = REPO_ROOT / "skills" / "native" / "peptide-stability-kinetics" / "scripts" / "run.py"
WHEEL_SKILL_SCRIPT = (
    REPO_ROOT / "src" / "peppilot" / "assets" / "skills" / "native" / "peptide-stability-kinetics" / "scripts" / "run.py"
)


# ---------------------------------------------------------------------------
# 1. ExPASy / Keil (1992) Protease Cleavage Rules & Exceptions
# ---------------------------------------------------------------------------
def test_expasy_keil_trypsin_rules_and_proline_exceptions():
    # Standard K/R cleavage vs Pro at P1' blocking (Keil 1992; Rodriguez 2008)
    clean_r = predict_stability_kinetics("ac-A-R-A-nh2", compartments=("sif",))
    blocked_rp = predict_stability_kinetics("ac-A-R-P-A-nh2", compartments=("sif",))
    exc_mrp = predict_stability_kinetics("ac-M-R-P-A-nh2", compartments=("sif",))
    exc_wkp = predict_stability_kinetics("ac-W-K-P-A-nh2", compartments=("sif",))
    orn = predict_stability_kinetics("ac-A-Orn-A-nh2", compartments=("sif",))

    h_r = clean_r["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]
    h_rp = blocked_rp["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]
    h_mrp = exc_mrp["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]
    h_wkp = exc_wkp["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]
    h_orn = orn["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]

    assert h_r == pytest.approx(1.0)
    assert h_rp == pytest.approx(0.03)
    assert h_mrp == pytest.approx(0.25)
    assert h_wkp == pytest.approx(0.85 * 0.25)
    assert h_orn == pytest.approx(0.15)
    assert h_rp < h_mrp < h_r

    # Acidic neighborhood & Keil DKD attenuation
    dkd = predict_stability_kinetics("ac-D-K-D-nh2", compartments=("sif",))
    aka = predict_stability_kinetics("ac-A-K-A-nh2", compartments=("sif",))
    h_dkd = dkd["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]
    h_aka = aka["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["trypsin"]
    assert h_dkd < 0.4 * h_aka


def test_expasy_keil_pepsin_ph_and_blocking_rules():
    # Pepsin at pH 1.2 strongly cleaves F-W / F-L; blocked by P at P2 or K/R/H at P3 or R at P1
    ff = predict_stability_kinetics("ac-A-A-F-L-A-nh2", compartments=("sgf",), sgf_ph=1.2)
    p2_pro = predict_stability_kinetics("ac-A-P-F-L-A-nh2", compartments=("sgf",), sgf_ph=1.2)
    p3_arg = predict_stability_kinetics("ac-R-A-F-L-A-nh2", compartments=("sgf",), sgf_ph=1.2)
    p1_arg = predict_stability_kinetics("ac-A-A-R-F-A-nh2", compartments=("sgf",), sgf_ph=1.2)

    h_ff = ff["proteolysis"]["sgf"]["per_bond"][2]["enzyme_hazards"]["pepsin"]
    h_p2_pro = p2_pro["proteolysis"]["sgf"]["per_bond"][2]["enzyme_hazards"]["pepsin"]
    h_p3_arg = p3_arg["proteolysis"]["sgf"]["per_bond"][2]["enzyme_hazards"]["pepsin"]
    h_p1_arg = p1_arg["proteolysis"]["sgf"]["per_bond"][2]["enzyme_hazards"]["pepsin"]

    assert h_ff == pytest.approx(1.0)
    assert h_p2_pro == pytest.approx(0.05)
    assert h_p3_arg == pytest.approx(0.05)
    assert h_p1_arg < 0.02

    # Broadened specificity at pH > 2 for Y-A vs pH 1.2 (Keil 1992)
    ya_low = predict_stability_kinetics("ac-A-A-Y-A-A-nh2", compartments=("sgf",), sgf_ph=1.2)
    ya_high = predict_stability_kinetics("ac-A-A-Y-A-A-nh2", compartments=("sgf",), sgf_ph=2.5)
    assert (
        ya_high["proteolysis"]["sgf"]["per_bond"][2]["enzyme_hazards"]["pepsin"]
        > ya_low["proteolysis"]["sgf"]["per_bond"][2]["enzyme_hazards"]["pepsin"]
    )


def test_expasy_keil_chymotrypsin_elastase_and_exopeptidases():
    # Chymotrypsin W-M and F-P blocking
    wf = predict_stability_kinetics("ac-A-W-A-nh2", compartments=("sif",))
    wm = predict_stability_kinetics("ac-A-W-M-nh2", compartments=("sif",))
    fp = predict_stability_kinetics("ac-A-F-P-A-nh2", compartments=("sif",))
    assert (
        wm["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["chymotrypsin"]
        < 0.15 * wf["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["chymotrypsin"]
    )
    assert fp["proteolysis"]["sif"]["per_bond"][1]["enzyme_hazards"]["chymotrypsin"] < 0.05

    # DPP-4 (free N-term X-P / X-A at bond 2-3; Mentlein 1999) vs N-acetylated or cyclic
    glp_like = predict_stability_kinetics("H-A-E-G-T-F", compartments=("serum",))
    glp_capped = predict_stability_kinetics("ac-H-A-E-G-T-F-nh2", compartments=("serum",))
    glp_cyclic = predict_stability_kinetics("cyclo(H-A-E-G-T-F)", compartments=("serum",))
    assert "dpp4" in glp_like["proteolysis"]["serum"]["per_bond"][1]["enzyme_hazards"]
    assert "aminopeptidase" in glp_like["proteolysis"]["serum"]["per_bond"][0]["enzyme_hazards"]
    assert "carboxypeptidase" in glp_like["proteolysis"]["serum"]["per_bond"][-1]["enzyme_hazards"]
    assert "dpp4" not in glp_capped["proteolysis"]["serum"]["per_bond"][1]["enzyme_hazards"]
    assert "aminopeptidase" not in glp_capped["proteolysis"]["serum"]["per_bond"][0]["enzyme_hazards"]
    assert "carboxypeptidase" not in glp_capped["proteolysis"]["serum"]["per_bond"][-1]["enzyme_hazards"]
    assert all(
        "dpp4" not in b["enzyme_hazards"]
        and "aminopeptidase" not in b["enzyme_hazards"]
        and "carboxypeptidase" not in b["enzyme_hazards"]
        for b in glp_cyclic["proteolysis"]["serum"]["per_bond"]
    )


# ---------------------------------------------------------------------------
# 2. Kremsmayr et al. (2022) & Bottger et al. (2017) Mechanistic Ground Truth
# ---------------------------------------------------------------------------
def test_kremsmayr_2022_oxytocin_hotspot_and_shielding_shift():
    ot = predict_stability_kinetics("C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2", compartments=("sgf", "sif"))
    nme_ot = predict_stability_kinetics("C(1,3)-Y-I-Q-N-C(1,3)-P-L-meG-nh2", compartments=("sgf", "sif"))
    aib_ot = predict_stability_kinetics("C(1,3)-Y-I-Q-N-C(1,3)-P-Aib-G-nh2", compartments=("sgf", "sif"))
    b3_ot = predict_stability_kinetics("C(1,3)-Y-I-Q-N-C(1,3)-P-b3hAla-G-nh2", compartments=("sgf", "sif"))
    all_d_ri_ot = predict_stability_kinetics(
        "G-dL-dP-dC(1,3)-dN-dQ-dI-dY-dC(1,3)-nh2", compartments=("sgf", "sif")
    )
    c_ot = predict_stability_kinetics("cyclo(C(1,3)-Y-I-Q-N-C(1,3)-P-L-G)", compartments=("sif",))

    # OT is stable in SGF (>24 h) because Pro7 blocks pepsin at L8-G9 and Y2-I3 is in the 6-aa disulfide ring
    assert ot["proteolysis"]["sgf"]["risk_tier"] == "low_risk"
    # OT primary SIF cleavage is exocyclic Leu8-Gly9 (chymotrypsin)
    assert ot["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "8-9"
    assert ot["proteolysis"]["sif"]["top_hotspots"][0]["location"] == "exocyclic_or_linear"
    # Shielding L8-G9 via N-Me G9, C-alpha-Me (Aib), or beta3-AA shifts primary SIF cleavage to Y2-I3
    for mod in (nme_ot, aib_ot, b3_ot):
        assert mod["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "2-3"
        assert mod["proteolysis"]["sif"]["stability_index"] > ot["proteolysis"]["sif"]["stability_index"] + 0.20
    # Kremsmayr Table 2 entry 2 (all-D retro-inverso OT, >24 h) is near-completely shielded
    assert all_d_ri_ot["proteolysis"]["sif"]["stability_index"] > 0.95
    # Backbone cyclization alone (c(OT), exp 7 min) still retains active SIF cleavage sites
    assert c_ot["proteolysis"]["sif"]["labile_bond_count"] >= 2

    # HELM v2 input produces identical stability output to BILN
    helm_ot = predict_stability_kinetics(
        "PEPTIDE1{C.Y.I.Q.N.C.P.L.G.[am]}$PEPTIDE1,PEPTIDE1,1:R3-6:R3$$$V2.0",
        compartments=("sgf", "sif"),
    )
    assert helm_ot["chemical_hash"] == ot["chemical_hash"]
    assert helm_ot["proteolysis"]["sif"]["stability_index"] == ot["proteolysis"]["sif"]["stability_index"]


def test_kremsmayr_2022_somatostatin_vasopressin_plecanatide_pairs():
    somatostatin = predict_stability_kinetics("A-G-C(1,3)-K-N-F-F-W-K-T-F-T-S-C(1,3)", compartments=("sgf", "sif"))
    octreotide = predict_stability_kinetics("dF-C(1,3)-F-dW-K-T-C(1,3)-T-nh2", compartments=("sgf", "sif"))
    # Somatostatin SGF primary cleavage at Phe7-Trp8 (13 min) vs Octreotide (>24 h)
    assert somatostatin["proteolysis"]["sgf"]["top_hotspots"][0]["bond"] == "7-8"
    assert somatostatin["proteolysis"]["sgf"]["risk_tier"] == "very_high_risk"
    assert octreotide["proteolysis"]["sgf"]["risk_tier"] == "low_risk"
    assert octreotide["proteolysis"]["sif"]["stability_index"] > somatostatin["proteolysis"]["sif"]["stability_index"] + 0.50

    vp = predict_stability_kinetics("C(1,3)-Y-F-Q-N-C(1,3)-P-R-G-nh2", compartments=("sif",))
    desmo = predict_stability_kinetics("ac-C(1,3)-Y-F-Q-N-C(1,3)-P-dR-G-nh2", compartments=("sif",))
    assert vp["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "8-9"
    assert vp["proteolysis"]["sif"]["top_hotspots"][0]["dominant_enzyme"] == "trypsin"
    assert desmo["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "2-3"
    assert desmo["proteolysis"]["sif"]["stability_index"] > vp["proteolysis"]["sif"]["stability_index"] + 0.25

    pleca = predict_stability_kinetics("N-D-E-C(1,3)-E-L-C(2,3)-V-N-V-A-C(1,3)-T-G-C(2,3)-L", compartments=("sif",))
    dolca = predict_stability_kinetics("dN-D-E-C(1,3)-E-L-C(2,3)-V-N-V-A-C(1,3)-T-G-C(2,3)-dL", compartments=("sif",))
    assert pleca["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "15-16"
    assert pleca["proteolysis"]["sif"]["top_hotspots"][0]["dominant_enzyme"] == "carboxypeptidase"
    assert dolca["proteolysis"]["sif"]["stability_index"] > pleca["proteolysis"]["sif"]["stability_index"]


def test_bottger_2017_oncocin_serum_protection():
    comp = compare_stability_variants(
        "V-D-K-P-P-Y-L-P-R-P-R-P-P-R-R-I-Y-N-R-nh2",  # Onc18
        [
            "V-D-K-P-P-Y-L-P-R-P-R-P-P-R-Orn-I-Y-N-Orn-nh2",  # Onc72
            "V-D-K-P-P-Y-L-P-R-P-R-P-P-R-dR-I-Y-N-dR-nh2",  # Onc112
            "A-A-Y-R-V-D-K-P-P-Y-L-P-R-P-R-P-P-R-dR-I-Y-N-dR-nh2",  # AAYR-Onc112
        ],
        compartment="serum",
    )
    ranked_ids = [r["notation"] for r in comp["ranked_variants"]]
    # Onc112 (dR) > Onc72 (Orn) > AAYR-Onc112 (exposed N-terminal protease tail)
    assert ranked_ids[0].endswith("dR-nh2") and ranked_ids[0].startswith("V-D")
    assert ranked_ids[1].endswith("Orn-nh2")
    assert ranked_ids[2].startswith("A-A-Y-R")
    assert comp["ranked_variants"][0]["stability_index"] > comp["parent"]["stability_index"]


# ---------------------------------------------------------------------------
# 3. Chemical Degradation Kinetics (Geiger/Stephenson/Robinson/Gisin/Manning)
# ---------------------------------------------------------------------------
def test_chemical_degradation_aspartimide_deamidation_dkp_and_oxidation():
    # Reference half-life ordering from Geiger & Clarke (1987) & Stephenson & Clarke (1989)
    assert ASN_DEAMIDATION_REF_T12_DAYS["G"] == pytest.approx(1.4)
    assert ASN_DEAMIDATION_REF_T12_DAYS["G"] < ASN_DEAMIDATION_REF_T12_DAYS["S"] < ASN_DEAMIDATION_REF_T12_DAYS["A"]
    assert ASP_ASPARTIMIDE_REF["G"][0] < ASP_ASPARTIMIDE_REF["S"][0] < ASP_ASPARTIMIDE_REF["A"][0]

    # Unprotected linear peptide containing DKP (G-P), aspartimide (D-G), deamidation (N-G), free Cys & free Met
    labile = predict_stability_kinetics("G-P-D-G-N-G-C-M-W")
    chem = labile["chemical_degradation"]
    assert chem["flags"]["dkp"] is True
    assert chem["flags"]["aspartimide"] is True
    assert chem["flags"]["deamidation"] is True
    assert chem["flags"]["met_cys_oxidation"] is True
    assert chem["flags"]["trp_oxidation"] is True
    assert chem["liabilities"]["deamidation"][0]["unconstrained_ref_t12_days"] == pytest.approx(1.4)
    assert chem["liabilities"]["aspartimide"][0]["spps_piperidine_risk"] == "critical"

    # Backbone N-methylation at P1' blocks BOTH aspartimide and deamidation; ac- blocks DKP; Nle replaces Met
    protected = predict_stability_kinetics("ac-G-P-D-meG-N-meG-Nle-nh2")
    pchem = protected["chemical_degradation"]
    assert pchem["flags"]["dkp"] is False
    assert pchem["flags"]["aspartimide"] is False
    assert pchem["flags"]["deamidation"] is False
    assert pchem["flags"]["met_cys_oxidation"] is False
    blocked_types = {b["liability"] for b in pchem["blocked_or_protected_motifs"]}
    assert {"dkp", "aspartimide", "deamidation"} <= blocked_types

    # Bridged Cys (disulfide / thioether) and TBMB sulfonium Met are NOT flagged as free-thiol/free-Met oxidation
    disulfide = predict_stability_kinetics("ac-C(1,3)-A-V-C(1,3)-nh2")
    assert disulfide["chemical_degradation"]["flags"]["met_cys_oxidation"] is False
    assert any("disulfide" in note.lower() for note in disulfide["chemical_degradation"]["redox_notes"])

    tbmb = predict_stability_kinetics("ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)")
    assert tbmb["chemical_degradation"]["flags"]["met_cys_oxidation"] is False
    assert any("TBMB" in note for note in tbmb["chemical_degradation"]["redox_notes"])

    # Head-to-tail cyclic wrapping check: C-terminal D followed by N-terminal G forms D-G aspartimide!
    h2t_dg = predict_stability_kinetics("cyclo(G-A-V-L-D)")
    assert h2t_dg["chemical_degradation"]["flags"]["dkp"] is False
    assert h2t_dg["chemical_degradation"]["flags"]["aspartimide"] is True
    assert h2t_dg["chemical_degradation"]["liabilities"]["aspartimide"][0]["site"] == "5-1"

    # Free N-terminal Q triggers pyroglutamate flag; ac-Q blocks it
    q_free = predict_stability_kinetics("Q-A-V-L-nh2")
    q_cap = predict_stability_kinetics("ac-Q-A-V-L-nh2")
    assert q_free["chemical_degradation"]["flags"]["pyroglutamate"] is True
    assert q_cap["chemical_degradation"]["flags"]["pyroglutamate"] is False


# ---------------------------------------------------------------------------
# 4. Family-Disjoint Statistics Cross-Checked Against SciPy / Hand Calculation
# ---------------------------------------------------------------------------
def test_rank_statistics_and_family_disjoint_zero_leakage():
    scipy_stats = pytest.importorskip("scipy.stats")

    for x, y in (
        ([0.1, 0.2, 0.2, 0.7, 0.9, 0.5], [10.0, 20.0, 30.0, 30.0, 90.0, 50.0]),
        ([0.9, 0.7, 0.5, 0.2], [1.0, 2.0, 3.0, 4.0]),
    ):
        ref_rho = float(scipy_stats.spearmanr(x, y).statistic)
        assert spearman_rho(x, y) == pytest.approx(ref_rho, abs=1e-5)

    # Edge cases: empty, single item, constant array, non-finite inputs
    assert spearman_rho([], []) is None
    assert spearman_rho([1.0], [1.0]) is None
    assert spearman_rho([0.5, 0.5, 0.5], [1.0, 2.0, 3.0]) is None
    with pytest.raises(ValueError, match="finite real number"):
        spearman_rho([0.1, math.nan, 0.3], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite real number"):
        spearman_rho([0.1, math.inf, 0.3], [1.0, 2.0, 3.0])

    # Exact hand-checked & SciPy Mann-Whitney ROC AUC with tie:
    # scores [0.9, 0.5, 0.5, 0.1], labels [1, 1, 0, 0] -> pos beats neg in 3.5 / 4 = 0.875
    u_stat = float(scipy_stats.mannwhitneyu([0.9, 0.5], [0.5, 0.1], alternative="two-sided").statistic)
    assert binary_roc_auc([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0]) == pytest.approx(u_stat / 4.0, abs=1e-6)
    assert binary_roc_auc([], []) is None
    assert binary_roc_auc([0.1, 0.9], [1, 1]) is None
    with pytest.raises(ValueError, match="finite real number"):
        binary_roc_auc([0.1, math.nan], [0, 1])
    with pytest.raises(ValueError, match="binary 0 or 1"):
        binary_roc_auc([0.1, 0.9], [0, 2])

    # Family clustering keeps homologous analogues together and guarantees zero cross-fold leakage
    seqs = ["CYIQNCPLG", "CYFQNCPRG", "AGCKNFFWKTFTSC", "FCFWKTCT", "RRWQWR", "RRWQWR"]
    fams = cluster_sequence_families(seqs, identity_threshold=0.50)
    assert fams[0] == fams[1]  # OT and VP share 7/9 = 0.78 similarity -> same family
    assert fams[4] == fams[5]  # Exact duplicates -> same family
    assert fams[0] != fams[2]  # Unrelated scaffolds -> separate families

    bench = benchmark_stability_dataset(
        [
            {"id": "ot", "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2", "half_life_seconds": 480},
            {"id": "nme_ot", "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-meG-nh2", "half_life_seconds": 10440},
            {"id": "soma", "notation": "A-G-C(1,3)-K-N-F-F-W-K-T-F-T-S-C(1,3)", "half_life_seconds": 90},
            {"id": "oct", "notation": "dF-C(1,3)-F-dW-K-T-C(1,3)-T-nh2", "half_life_seconds": 29880},
            {"id": "all_d", "notation": "dC(1,3)-dY-dI-dQ-dN-dC(1,3)-dP-dL-G-nh2", "half_life_seconds": 86400},
        ],
        compartment="sif",
        stable_threshold_seconds=3600.0,
        identity_threshold=0.50,
        n_folds=3,
    )
    assert bench["cross_fold_leakage_pairs"] == 0
    assert bench["overall"]["spearman_rho"] > 0.85
    assert bench["overall"]["roc_auc"] == pytest.approx(1.0)
    assert bench["within_family_matched_pairs"]["concordance_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Fail-Closed Handling, Zero-RDKit Isolation, Skill CLI, Parity & MCP
# ---------------------------------------------------------------------------
def test_fail_closed_invalid_inputs():
    for bad in ("", "   ", "A", "NOT-A-VALID-MONOMER-XYZ", None, 123):
        with pytest.raises(ValueError):
            predict_stability_kinetics(bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported compartment"):
        predict_stability_kinetics("G-A-V-L", compartments=("brain_csf",))
    with pytest.raises(ValueError, match="sgf_ph"):
        predict_stability_kinetics("G-A-V-L", sgf_ph=9.5)
    with pytest.raises(ValueError, match="sgf_ph"):
        predict_stability_kinetics("G-A-V-L", sgf_ph=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="formulation_ph"):
        predict_stability_kinetics("G-A-V-L", formulation_ph=math.nan)
    with pytest.raises(ValueError, match="identity_threshold"):
        cluster_sequence_families(["GAVL", "GAVL"], identity_threshold=True)  # type: ignore[arg-type]


def test_zero_rdkit_lazy_import_and_cli_skill_contracts(tmp_path: Path):
    # 1. Exact 1:1 mirror between skills/ and packaged wheel assets
    assert SKILL_SCRIPT.read_bytes() == WHEEL_SKILL_SCRIPT.read_bytes()
    assert (SKILL_SCRIPT.parents[1] / "SKILL.md").read_bytes() == (
        WHEEL_SKILL_SCRIPT.parents[1] / "SKILL.md"
    ).read_bytes()

    # 2. Isolated subprocess confirms `--describe` and default `predict` never import RDKit
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['rdkit'] = None; "
                "from peppilot.chemistry.proteolysis_degradation import predict_stability_kinetics; "
                "out = predict_stability_kinetics('C(1,3)-Y-I-Q-N-C(1,3)-P-L-meG-nh2', verify_rdkit=False); "
                "assert out['status'] == 'ok' and out['rdkit_verified'] is False; "
                "print(out['proteolysis']['sif']['top_hotspots'][0]['bond'])"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "2-3"

    # 3. `--describe` runs under `python -S` (zero site-packages)
    desc = subprocess.run(
        [sys.executable, "-S", str(SKILL_SCRIPT), "--describe"],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert desc.returncode == 0, desc.stderr
    meta = json.loads(desc.stdout)
    assert meta["skill"] == "peptide-stability-kinetics"

    # 4. Valid stdin execution and fail-closed unknown field rejection
    ok_proc = subprocess.run(
        [sys.executable, str(SKILL_SCRIPT)],
        input=json.dumps({"notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2", "compartments": ["sif"]}),
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    parsed = json.loads(ok_proc.stdout)
    assert parsed["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "8-9"

    bad_proc = subprocess.run(
        [sys.executable, str(SKILL_SCRIPT)],
        input=json.dumps({"notation": "G-A-V-L", "unexpected_field": 1}),
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert bad_proc.returncode == 1
    assert json.loads(bad_proc.stderr)["status"] == "error"

    # 5. End-to-end execution through PepPilotMCPServer (preserving strict 29-tool invariant)
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path)
    mcp_res = srv.call_tool(
        "peppilot_run_skill",
        {
            "skill_id": "peptide-stability-kinetics",
            "stdin_json": {
                "notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)",
                "compartments": ["sgf", "sif", "serum"],
            },
        },
    )
    assert mcp_res["ok"] is True, mcp_res
    assert mcp_res["result"]["chemical_degradation"]["flags"]["met_cys_oxidation"] is False


def test_optional_rdkit_verification_and_fail_closed_when_absent():
    # Fail closed if caller explicitly demands verify_rdkit=True in a no-RDKit environment
    no_rdkit = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['rdkit'] = None; "
                "from peppilot.chemistry.proteolysis_degradation import predict_stability_kinetics; "
                "predict_stability_kinetics('C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2', verify_rdkit=True)"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert no_rdkit.returncode != 0

    pytest.importorskip("rdkit")
    verified = predict_stability_kinetics(
        "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2",
        compartments=("sgf", "sif"),
        verify_rdkit=True,
    )
    assert verified["rdkit_verified"] is True
    assert verified["proteolysis"]["sif"]["top_hotspots"][0]["bond"] == "8-9"

