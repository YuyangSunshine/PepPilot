"""Phase 2 regression controls; synthetic numerical probes, not measured spectra."""

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from peppilot.chemistry.lcms_qc import (
    analyze,
    candidate_library,
    formula_counts,
    ion_mz,
    load_peak_csv,
    reference_mass,
    reference_species,
)


def library(notation):
    comp, target = reference_species(notation)
    return target, {s.label: s for s in candidate_library(comp, target)}


@pytest.mark.parametrize(
    "label,expected_delta,expected_mass",
    [
        ("cysteine_oxidation_O1_at_1", {"O": 1}, 15.99491462),
        ("cysteine_oxidation_O2_at_1", {"O": 2}, 31.98982924),
        ("cysteine_oxidation_O3_at_1", {"O": 3}, 47.98474386),
        ("methionine_dioxidation_at_2", {"O": 2}, 31.98982924),
        ("retained_trityl_formula_at_1", {"C": 19, "H": 14}, 242.10955045),
        ("retained_tert_butyl_formula_at_4", {"C": 4, "H": 8}, 56.06260026),
        ("retained_Boc_formula_at_3", {"C": 5, "H": 8, "O": 2}, 100.05242950),
        ("retained_N_Fmoc_formula", {"C": 15, "H": 10, "O": 2}, 222.06807956),
        ("retained_Pbf_formula_at_5", {"C": 13, "H": 16, "O": 3, "S": 1}, 252.08201570),
    ],
)
def test_signed_composition_and_independent_mass(label, expected_delta, expected_mass):
    target, lib = library("CMKDR")
    sp = lib[label]
    # Independent FASTA chemistry for unmodified parent; explicit elemental
    # delta and exact mass constants, not a roundtrip through production code.
    parent = Chem.MolFromFASTA("CMKDR")
    assert target.composition == formula_counts(rdMolDescriptors.CalcMolFormula(parent))
    assert {
        k: sp.composition.get(k, 0) - target.composition.get(k, 0)
        for k in set(sp.composition) | set(target.composition)
        if sp.composition.get(k, 0) != target.composition.get(k, 0)
    } == expected_delta
    assert reference_mass(sp)[0] - rdMolDescriptors.CalcExactMolWt(
        parent
    ) == pytest.approx(expected_mass, abs=3e-6)
    for z in (1, 2, 3):
        assert ion_mz(sp, z) - ion_mz(target, z) == pytest.approx(
            expected_mass / z, abs=3e-6
        )


def test_dimer_formula_and_charge_degeneracy():
    target, lib = library("cyclo(R-G-D-dF-K)")
    dimer = lib["cyclic_homodimer_formula"]
    linear = lib["linear_homodimer_formula"]
    assert dimer.composition == formula_counts("C54H82N18O14")
    assert linear.composition == formula_counts("C54H84N18O15")
    assert dimer.molecule_count == linear.molecule_count == 2
    # Independent repeated linear sequence graph minus two waters.
    raw = Chem.MolFromFASTA("RGDFKRGDFK")
    assert reference_mass(dimer)[0] == pytest.approx(
        rdMolDescriptors.CalcExactMolWt(raw) - 18.010564684, abs=3e-6
    )
    for z in (1, 2):
        assert ion_mz(target, z) == pytest.approx(ion_mz(dimer, 2 * z), abs=1e-10)
    mz = ion_mz(target, 1)
    ambiguous = analyze(
        "cyclo(R-G-D-dF-K)",
        peaks=[{"mz": mz, "intensity": 12}],
        max_charge=4,
        isotope_bins=1,
    )
    match = ambiguous["intact_ms1_matches"][0]
    assert match["ambiguous"] is True and match["identity_confirmed"] is False
    assert match["formula_ion_group_count"] >= 2
    assert {(h["label"], h["charge"]) for h in match["hits"]} >= {
        ("target", 1),
        ("cyclic_homodimer_formula", 2),
    }
    for charge, expected in [(1, "target"), (2, "cyclic_homodimer_formula")]:
        out = analyze(
            "cyclo(R-G-D-dF-K)",
            peaks=[{"mz": mz, "intensity": 12, "charge": charge}],
            max_charge=4,
            isotope_bins=1,
        )
        matched = out["intact_ms1_matches"][0]
        assert matched["ambiguous"] is False
        assert matched["hits"][0]["label"] == expected
        assert out["identity_confirmed"] is False and out["conversion_estimate"] is None


def test_oxidation_sites_formula_group_not_identity():
    _, lib = library("GCM")
    mz = ion_mz(lib["methionine_oxidation_at_3"], 2)
    result = analyze(
        "GCM", peaks=[{"mz": mz, "intensity": 10, "charge": 2}], isotope_bins=1
    )
    match = result["intact_ms1_matches"][0]
    assert match["ambiguous"] is True
    assert match["formula_ion_group_count"] == 1
    assert set(match["formula_ion_groups"][0]["labels"]) == {
        "methionine_oxidation_at_3",
        "cysteine_oxidation_O1_at_2",
    }
    hits = {x["label"]: x for x in result["formula_hypotheses"]}
    for label in match["formula_ion_groups"][0]["labels"]:
        assert hits[label]["ms1_evidence"] == {
            "unique_monoisotopic_peak_count": 0,
            "ambiguous_monoisotopic_peak_count": 1,
            "identity_confirmed": False,
        }
    assert result["target_evidence"] == "no_unique_positive_monoisotopic_target_peak"


def test_disulfide_dimer_and_blocked_sites():
    _, lib = library("GCG")
    dimer = lib["disulfide_homodimer_formula"]
    assert reference_mass(dimer)[0] == pytest.approx(
        2 * rdMolDescriptors.CalcExactMolWt(Chem.MolFromFASTA("GCG")) - 2.015650064,
        abs=3e-6,
    )
    _, crosslinked = library("C(1,3)-A-C(1,3)")
    assert "two_disulfide_homodimer_formula" in crosslinked
    assert "one_disulfide_homodimer_formula" in crosslinked
    assert not any(
        x.startswith(("cysteine_oxidation", "retained_trityl")) for x in crosslinked
    )
    _, permanent = library("ac-M-G-M-G-M-nh2@TBMB(1,3,5)")
    assert not any(
        "dimer" in x or "methionine_" in x or "retained_N_" in x for x in permanent
    )
    _, cyclic = library("cyclo(G-K-D)")
    assert not any(x.startswith("retained_N_") for x in cyclic)
    _, capped = library("ac-G-K-nh2")
    assert not any(x.startswith("retained_N_") for x in capped)


@pytest.mark.parametrize("charge", [0, -1, True, 2.5, 13, "2.5", None])
def test_invalid_charge(charge):
    with pytest.raises(ValueError, match="Peak charge"):
        analyze("GCM", peaks=[{"mz": 100, "intensity": 1, "charge": charge}])


def test_optional_charge_csv_and_ms2_boundary(tmp_path):
    path = tmp_path / "charged.csv"
    path.write_text("mz,intensity,charge\n100,5,2\n120,4,\n")
    assert load_peak_csv(path) == [
        {"mz": 100, "intensity": 5, "charge": 2},
        {"mz": 120, "intensity": 4},
    ]
    out = analyze(
        "GP",
        spectrum_type="ms2",
        peaks=[{"mz": 116.0708, "intensity": 100, "charge": 2}],
    )
    assert not out["ms2_fragment_matches"]
    assert all(x["ms1_evidence"] is None for x in out["formula_hypotheses"])


def test_no_positive_evidence_from_zero_intensity_or_isotopes():
    _, lib = library("GCM")
    mz = ion_mz(lib["cysteine_oxidation_O3_at_2"], 1)
    out = analyze(
        "GCM", peaks=[{"mz": mz, "intensity": 0, "charge": 1}], isotope_bins=1
    )
    record = next(
        r
        for r in out["formula_hypotheses"]
        if r["label"] == "cysteine_oxidation_O3_at_2"
    )
    assert record["ms1_evidence"] is None
    assert out["conversion_estimate"] is None


def test_fixed_published_observations():
    import runpy
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[2]
        / "examples/lcms_qc/validate_impurity_evidence.py"
    )
    report = runpy.run_path(str(script))["audit"]()
    nominal = report["nominal_cyclization"]
    assert nominal["pass_count"] == len(nominal["results"]) == 7
    common = [r for r in nominal["results"] if r["reported_mz"] in (604, 302)]
    for row in common:
        assert {"target", "cyclic_homodimer_formula"} <= {
            h["label"] for h in row["mass_only_candidate_ions_at_1da"]
        }
    oxidation = report["observed_oxidation"]
    assert oxidation["pass_count"] == len(oxidation["results"]) == 3
    assert not any(r["intact_identity_confirmed"] for r in oxidation["results"])


def test_precursor_charge_distinguishes_dimer_without_claiming_ms1():
    target, _ = library("cyclo(R-G-D-dF-K)")
    params = {"spectrum_type": "ms2", "precursor_mz": ion_mz(target, 1)}
    result = analyze("cyclo(R-G-D-dF-K)", **params)
    assert result["precursor_matches"][0]["ambiguous"]
    unique = analyze("cyclo(R-G-D-dF-K)", **params, precursor_charge=2)
    assert (
        unique["precursor_matches"][0]["hits"][0]["label"] == "cyclic_homodimer_formula"
    )
    assert not unique["precursor_matches"][0]["ambiguous"]
    assert not unique["identity_confirmed"] and unique["conversion_estimate"] is None
    for kwargs in [
        {"precursor_charge": 2},
        {"spectrum_type": "ms2", "precursor_charge": 2},
        {**params, "precursor_charge": True},
    ]:
        with pytest.raises(ValueError, match="precursor_charge"):
            analyze("GP", **kwargs)
