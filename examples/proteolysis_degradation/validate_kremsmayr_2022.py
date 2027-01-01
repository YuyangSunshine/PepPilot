#!/usr/bin/env python3
"""Reproducible GI (SGF/SIF) & serum empirical validation against published primary tables.

Benchmarks `peppilot.chemistry.proteolysis_degradation` (zero fitted parameters) against:
1. Kremsmayr et al. (2022) J. Med. Chem. 65(8):6191-6206 (DOI: 10.1021/acs.jmedchem.2c00094,
   PMC9059125) — USP-SGF (pepsin, pH 1.2) & USP-SIF (pancreatin, pH 6.8) half-lives and
   LC-MS-verified primary cleavage sites across clinical neuropeptides, oral GC-C agonists,
   and site-modified oxytocin analogues (plus honest negative controls SFTI-1 & Kalata B1).
2. Bottger et al. (2017) PLoS ONE 12(6):e0178943 (DOI: 10.1371/journal.pone.0178943,
   PMC5456363) — murine (mouse) blood, serum, and plasma proteolysis of Oncocin analogues
   (`Onc18`, `Onc72`, `Onc112`, `AAYR-Onc112`, `LVPR-Onc112`).

Usage:
    python examples/proteolysis_degradation/validate_kremsmayr_2022.py \
        --out examples/proteolysis_degradation/kremsmayr_2022_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peppilot.chemistry.proteolysis_degradation import (
    benchmark_stability_dataset,
    predict_stability_kinetics,
)

# Published USP-SGF (pH 1.2) series from Kremsmayr et al. (2022) Table 1 & Results (PMC9059125).
# Censored values (>24 h) encoded at 86400 s; <3 min encoded at 90 s (midpoint of [0, 180 s]).
KREMSMAYR_SGF_SERIES = [
    {
        "id": "somatostatin",
        "notation": "A-G-C(1,3)-K-N-F-F-W-K-T-F-T-S-C(1,3)",
        "half_life_seconds": 13.0 * 60.0,
        "reported_t12": "13 +/- 2 min",
        "observed_primary_bond": "7-8",
        "note": "Primary pepsin ring opening between Phe7 and Trp8 (Kremsmayr Fig. S5).",
    },
    {
        "id": "rtd1",
        "notation": "cyclo(G-F-C(1,3)-R-C(2,3)-L-C(3,3)-R-R-G-V-C(3,3)-R-C(2,3)-I-C(1,3)-T-R)",
        "half_life_seconds": 2.2 * 3600.0,
        "reported_t12": "2.2 +/- 0.3 h",
        "observed_primary_bond": None,
        "note": "Theta-defensin cyclic cystine ladder.",
    },
    {
        "id": "octreotide",
        "notation": "dF-C(1,3)-F-dW-K-T-C(1,3)-T-nh2",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "C-terminal threonol modeled as capped C-term amide (-nh2); D-Phe1/D-Trp4 mask pepsin.",
    },
    {
        "id": "oxytocin",
        "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "Pro7 at P2 blocks pepsin at Leu8-Gly9; Tyr2-Ile3 enclosed in 6-aa disulfide ring.",
    },
    {
        "id": "vasopressin",
        "notation": "C(1,3)-Y-F-Q-N-C(1,3)-P-R-G-nh2",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "Arg8 blocks pepsin; Tyr2-Phe3 enclosed in 6-aa disulfide ring.",
    },
    {
        "id": "desmopressin",
        "notation": "ac-C(1,3)-Y-F-Q-N-C(1,3)-P-dR-G-nh2",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "Desamino-Cys1 N-terminus modeled as N-capped (ac-).",
    },
    {
        "id": "linaclotide",
        "notation": "C(1,3)-C(2,3)-E-Y-C(3,3)-C(1,3)-N-P-A-C(2,3)-T-G-C(3,3)-Y",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "3-disulfide GC-C agonist.",
    },
    {
        "id": "plecanatide",
        "notation": "N-D-E-C(1,3)-E-L-C(2,3)-V-N-V-A-C(1,3)-T-G-C(2,3)-L",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "2-disulfide GC-C agonist.",
    },
    {
        "id": "dolcanatide",
        "notation": "dN-D-E-C(1,3)-E-L-C(2,3)-V-N-V-A-C(1,3)-T-G-C(2,3)-dL",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "D-Asn1/D-Leu16 terminal-shielded plecanatide analogue.",
    },
]

# Published USP-SIF (pH 6.8 pancreatin) series from Kremsmayr et al. (2022) Tables 1-2 (PMC9059125).
KREMSMAYR_SIF_SERIES = [
    {
        "id": "somatostatin",
        "notation": "A-G-C(1,3)-K-N-F-F-W-K-T-F-T-S-C(1,3)",
        "half_life_seconds": 90.0,
        "reported_t12": "< 3 min",
        "observed_primary_bond": None,
    },
    {
        "id": "vasopressin",
        "notation": "C(1,3)-Y-F-Q-N-C(1,3)-P-R-G-nh2",
        "half_life_seconds": 90.0,
        "reported_t12": "< 3 min",
        "observed_primary_bond": "8-9",
    },
    {
        "id": "rtd1",
        "notation": "cyclo(G-F-C(1,3)-R-C(2,3)-L-C(3,3)-R-R-G-V-C(3,3)-R-C(2,3)-I-C(1,3)-T-R)",
        "half_life_seconds": 3.0 * 60.0,
        "reported_t12": "3 +/- 1 min",
        "observed_primary_bond": None,
    },
    {
        "id": "plecanatide",
        "notation": "N-D-E-C(1,3)-E-L-C(2,3)-V-N-V-A-C(1,3)-T-G-C(2,3)-L",
        "half_life_seconds": 5.0 * 60.0,
        "reported_t12": "5 +/- 1 min",
        "observed_primary_bond": "15-16",
    },
    {
        "id": "c_ot",
        "notation": "cyclo(C(1,3)-Y-I-Q-N-C(1,3)-P-L-G)",
        "half_life_seconds": 7.0 * 60.0,
        "reported_t12": "7 +/- 1 min",
        "observed_primary_bond": "2-3",
    },
    {
        "id": "oxytocin",
        "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2",
        "half_life_seconds": 8.0 * 60.0,
        "reported_t12": "8 +/- 1 min",
        "observed_primary_bond": "8-9",
    },
    {
        "id": "linaclotide",
        "notation": "C(1,3)-C(2,3)-E-Y-C(3,3)-C(1,3)-N-P-A-C(2,3)-T-G-C(3,3)-Y",
        "half_life_seconds": 54.0 * 60.0,
        "reported_t12": "54 +/- 3 min",
        "observed_primary_bond": "13-14",
    },
    {
        "id": "desmopressin",
        "notation": "ac-C(1,3)-Y-F-Q-N-C(1,3)-P-dR-G-nh2",
        "half_life_seconds": 2.8 * 3600.0,
        "reported_t12": "2.8 +/- 0.2 h",
        "observed_primary_bond": "2-3",
    },
    {
        "id": "nme_g9_ot",
        "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-meG-nh2",
        "half_life_seconds": 2.9 * 3600.0,
        "reported_t12": "2.9 +/- 0.1 h",
        "observed_primary_bond": "2-3",
    },
    {
        "id": "b3h_l8_ot_proxy",
        "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-b3hAla-G-nh2",
        "half_life_seconds": 3.6 * 3600.0,
        "reported_t12": "3.6 +/- 0.1 h",
        "observed_primary_bond": "2-3",
        "note": "Proxy using PepPilot registry monomer b3hAla for (beta3-homo)Leu8.",
    },
    {
        "id": "came_l8_ot_proxy",
        "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-Aib-G-nh2",
        "half_life_seconds": 4.4 * 3600.0,
        "reported_t12": "4.4 +/- 0.3 h",
        "observed_primary_bond": "2-3",
        "note": "Proxy using C-alpha-disubstituted Aib for (C-alpha-Me)Leu8.",
    },
    {
        "id": "octreotide",
        "notation": "dF-C(1,3)-F-dW-K-T-C(1,3)-T-nh2",
        "half_life_seconds": 8.3 * 3600.0,
        "reported_t12": "8.3 +/- 1.0 h",
        "observed_primary_bond": None,
    },
    {
        "id": "all_d_retroinverse_ot",
        "notation": "G-dL-dP-dC(1,3)-dN-dQ-dI-dY-dC(1,3)-nh2",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
        "note": "Kremsmayr Table 2 entry 2: all-D retro-inverso oxytocin (reversed all-D sequence).",
    },
    {
        "id": "dolcanatide",
        "notation": "dN-D-E-C(1,3)-E-L-C(2,3)-V-N-V-A-C(1,3)-T-G-C(2,3)-dL",
        "half_life_seconds": 24.0 * 3600.0,
        "reported_t12": "> 24 h",
        "observed_primary_bond": None,
    },
]

# Explicit mechanistic boundary controls (protease inhibitor & knotted 3D fold).
BOUNDARY_CONTROLS = [
    {
        "id": "sfti1_trypsin_inhibitor",
        "notation": "cyclo(G-R-C(1,3)-T-K-S-I-P-P-I-C(1,3)-F-P-D)",
        "reported_t12_sif": "16.3 +/- 2.7 h",
        "failure_mode": (
            "SFTI-1 is a nanomolar canonical trypsin active-site inhibitor (Lys5 binds S1 tightly "
            "without productive dissociation); a cleavage-site model flags Lys5-Ser6 and Arg2-Cys3 "
            "without 3D enzyme-inhibition kinetics."
        ),
    },
]

# Published murine (mouse) blood/serum/plasma Oncocin series from Bottger et al. (2017) PMC5456363
# Tables 1-3 and Results text (commercial mouse serum 1 h intact fractions and cited mouse serum t1/2).
BOTTGER_2017_SERUM = [
    {
        "id": "Onc18",
        "notation": "V-D-K-P-P-Y-L-P-R-P-R-P-P-R-R-I-Y-N-R-nh2",
        "reported_tier": "Medium (Table 3; mouse serum t1/2 20-25 min, <13% intact at 1 h in commercial serum)",
        "observed_cleavage_bonds": ["14-15", "15-16"],
    },
    {
        "id": "Onc72",
        "notation": "V-D-K-P-P-Y-L-P-R-P-R-P-P-R-Orn-I-Y-N-Orn-nh2",
        "reported_tier": "Medium (Table 3; mouse serum t1/2 3 h, 64 +/- 2% intact at 1 h in commercial serum)",
        "observed_cleavage_bonds": ["14-15"],
    },
    {
        "id": "Onc112",
        "notation": "V-D-K-P-P-Y-L-P-R-P-R-P-P-R-dR-I-Y-N-dR-nh2",
        "reported_tier": "High (Table 3; mouse serum t1/2 > 8 h, >98% intact at 1 h in commercial serum)",
        "observed_cleavage_bonds": [],
    },
    {
        "id": "AAYR-Onc112",
        "notation": "A-A-Y-R-V-D-K-P-P-Y-L-P-R-P-R-P-P-R-dR-I-Y-N-dR-nh2",
        "reported_tier": "Low (Table 3; 3-15% intact at 1 h; metabolites 3-23, 4-23, 5-23)",
        "observed_cleavage_bonds": ["2-3", "4-5"],
    },
    {
        "id": "LVPR-Onc112",
        "notation": "L-V-P-R-V-D-K-P-P-Y-L-P-R-P-R-P-P-R-dR-I-Y-N-dR-nh2",
        "reported_tier": "Low (Table 3; 8-31% intact at 1 h in serum/plasma; metabolites 4-23, 5-23)",
        "observed_cleavage_bonds": ["4-5"],
    },
]


def _audit_cleavage_sites(series: list[dict], compartment: str) -> dict:
    evaluated = []
    top1_hits = 0
    top2_hits = 0
    annotated = 0
    for item in series:
        res = predict_stability_kinetics(item["notation"], compartments=(compartment,))
        comp = res["proteolysis"][compartment]
        top_bonds = [h["bond"] for h in comp["top_hotspots"][:3]]
        obs = item.get("observed_primary_bond")
        hit_rank = None
        if obs is not None:
            annotated += 1
            if top_bonds[:1] == [obs]:
                top1_hits += 1
                top2_hits += 1
                hit_rank = 1
            elif obs in top_bonds[:2]:
                top2_hits += 1
                hit_rank = 2
        evaluated.append(
            {
                "id": item["id"],
                "reported_t12": item["reported_t12"],
                "observed_primary_bond": obs,
                "predicted_top3_bonds": top_bonds,
                "predicted_top_enzyme": comp["top_hotspots"][0]["dominant_enzyme"] if comp["top_hotspots"] else None,
                "total_hazard_rate": comp["total_hazard_rate"],
                "stability_index": comp["stability_index"],
                "risk_tier": comp["risk_tier"],
                "site_match_rank": hit_rank,
            }
        )
    return {
        "annotated_cleavage_sites": annotated,
        "top1_recall": round(top1_hits / annotated, 4) if annotated else None,
        "top2_recall": round(top2_hits / annotated, 4) if annotated else None,
        "top1_hits": top1_hits,
        "top2_hits": top2_hits,
        "records": evaluated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sgf_sites = _audit_cleavage_sites(KREMSMAYR_SGF_SERIES, "sgf")
    sgf_bench = benchmark_stability_dataset(
        KREMSMAYR_SGF_SERIES,
        compartment="sgf",
        stable_threshold_seconds=6.0 * 3600.0,
        identity_threshold=0.40,
        n_folds=3,
    )

    sif_sites = _audit_cleavage_sites(KREMSMAYR_SIF_SERIES, "sif")
    sif_bench = benchmark_stability_dataset(
        KREMSMAYR_SIF_SERIES,
        compartment="sif",
        stable_threshold_seconds=3600.0,
        identity_threshold=0.40,
        n_folds=4,
    )

    boundary_eval = []
    for ctrl in BOUNDARY_CONTROLS:
        res = predict_stability_kinetics(ctrl["notation"], compartments=("sgf", "sif"))
        boundary_eval.append(
            {
                "id": ctrl["id"],
                "reported_t12_sif": ctrl["reported_t12_sif"],
                "predicted_sgf_stability_index": res["proteolysis"]["sgf"]["stability_index"],
                "predicted_sif_stability_index": res["proteolysis"]["sif"]["stability_index"],
                "predicted_sif_top_hotspots": [h["bond"] for h in res["proteolysis"]["sif"]["top_hotspots"][:3]],
                "failure_mode": ctrl["failure_mode"],
            }
        )

    bottger_eval = []
    for item in BOTTGER_2017_SERUM:
        res = predict_stability_kinetics(item["notation"], compartments=("serum",))
        ser = res["proteolysis"]["serum"]
        top2 = [h["bond"] for h in ser["top_hotspots"][:2]]
        bottger_eval.append(
            {
                "id": item["id"],
                "reported_tier": item["reported_tier"],
                "observed_cleavage_bonds": item["observed_cleavage_bonds"],
                "predicted_top3_bonds": [h["bond"] for h in ser["top_hotspots"][:3]],
                "serum_hazard_rate": ser["total_hazard_rate"],
                "serum_stability_index": ser["stability_index"],
                "primary_observed_in_top2": (
                    all(b in top2 for b in item["observed_cleavage_bonds"])
                    if item["observed_cleavage_bonds"]
                    else None
                ),
            }
        )

    report = {
        "provenance": {
            "kremsmayr_2022": {
                "citation": "Kremsmayr et al., J. Med. Chem. 2022, 65(8), 6191-6206",
                "doi": "10.1021/acs.jmedchem.2c00094",
                "pmcid": "PMC9059125",
            },
            "bottger_2017": {
                "citation": "Bottger et al., PLoS ONE 2017, 12(6), e0178943",
                "doi": "10.1371/journal.pone.0178943",
                "pmcid": "PMC5456363",
            },
        },
        "kremsmayr_sgf": {
            "cleavage_site_audit": sgf_sites,
            "benchmark": {
                "overall": sgf_bench["overall"],
                "family_collapsed": sgf_bench["family_collapsed"],
                "all_metrics_summary": sgf_bench["all_metrics_summary"],
                "cross_fold_leakage_pairs": sgf_bench["cross_fold_leakage_pairs"],
            },
        },
        "kremsmayr_sif": {
            "cleavage_site_audit": sif_sites,
            "benchmark": {
                "overall": sif_bench["overall"],
                "family_collapsed": sif_bench["family_collapsed"],
                "all_metrics_summary": sif_bench["all_metrics_summary"],
                "within_family_matched_pairs": sif_bench["within_family_matched_pairs"],
                "cross_fold_leakage_pairs": sif_bench["cross_fold_leakage_pairs"],
            },
        },
        "honest_boundary_controls": boundary_eval,
        "bottger_2017_serum_oncocin": bottger_eval,
    }

    text = json.dumps(report, indent=2, sort_keys=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
