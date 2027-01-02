#!/usr/bin/env python3
"""Reproduce fixed published experimental m/z observations, without raw spectra.

Nominal values are not treated as high-resolution centroids. Source figures
provide the analyte and charge assignments, but not intensity or raw data.
"""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))

from peppilot.chemistry.lcms_qc import (
    analyze,
    candidate_library,
    ion_mz,
    reference_species,
)

# Gauna et al., J. Chil. Chem. Soc. 69 (2024), table 1 (sequence 1 and 2
# share formula). Deduplicate identical observations; retain reported charge
# and chromatographic retention time. The authors report integer m/z values;
# compare to nominal labels within 1 Da, not a fabricated ppm measurement.
NOMINAL = [
    ("open_head_to_tail_1_5", 1, 622, 4.6),
    ("open_head_to_tail_1_5", 2, 311, 4.6),
    ("target", 1, 604, 4.9),
    ("target", 2, 302, 4.9),
    ("cyclic_homodimer_formula", 2, 604, 5.1),
    ("cyclic_homodimer_formula", 3, 403, 5.1),
    ("cyclic_homodimer_formula", 4, 302, 5.1),
]
# Gu and Robinson, PLOS ONE (2015), Figure 3 a-c. These are observed
# proteolytic model-peptide MS2 precursors, not SPPS impurity standards.
OXIDIZED = [
    ("MQIFVKTLTGK", 641.36, 18.11),
    ("MQIFVK", 391.22, 21.27),
    ("MQIFVKTLTGKTITLE", 920.02, 26.58),
]


def audit():
    notation = "cyclo(R-G-D-dF-K)"
    comp, target = reference_species(notation)
    lib = {sp.label: sp for sp in candidate_library(comp, target)}
    nominal = []
    for label, z, observed, tr in NOMINAL:
        predicted = ion_mz(lib[label], z)
        possible = [
            {"label": sp.label, "charge": charge}
            for sp in lib.values()
            for charge in range(max(1, sp.fixed_charge), 5)
            if abs(ion_mz(sp, charge) - observed) < 1.0
        ]
        nominal.append(
            {
                "label": label,
                "charge": z,
                "reported_mz": observed,
                "reported_retention_min": tr,
                "predicted_mz": predicted,
                "difference_da": predicted - observed,
                "within_1da_nominal_label": abs(predicted - observed) < 1.0,
                "mass_only_candidate_ions_at_1da": possible,
            }
        )
    oxidation = []
    for seq, observed, tr in OXIDIZED:
        comp, target = reference_species(seq)
        lib = {sp.label: sp for sp in candidate_library(comp, target)}
        predicted = ion_mz(lib["methionine_oxidation_at_1"], 2)
        result = analyze(
            seq,
            spectrum_type="ms2",
            precursor_mz=observed,
            precursor_charge=2,
            ppm_tolerance=10,
            max_charge=4,
        )
        hits = [h for m in result["precursor_matches"] for h in m["hits"]]
        oxidation.append(
            {
                "notation": seq,
                "charge": 2,
                "reported_mz": observed,
                "reported_retention_min": tr,
                "predicted_mz": predicted,
                "difference_da": predicted - observed,
                "within_10ppm_of_reported_two_decimal_value": any(
                    h["label"] == "methionine_oxidation_at_1" and h["charge"] == 2
                    for h in hits
                ),
                "intact_identity_confirmed": result["identity_confirmed"],
            }
        )
    return {
        "scope": "Published experimental labels only, no raw spectra or intensities; agreement is not structural proof or conversion.",
        "nominal_cyclization": {
            "source": "https://doi.org/10.4067/s0717-97072024000106038",
            "locator": "Table 1, 7 distinct analyte/charge assignments",
            "notation": notation,
            "results": nominal,
            "pass_count": sum(row["within_1da_nominal_label"] for row in nominal),
        },
        "observed_oxidation": {
            "source": "https://doi.org/10.1371/journal.pone.0116606.g003",
            "locator": "Figure 3 a-c; panel b figure label +2H, caption typo +H",
            "results": oxidation,
            "pass_count": sum(
                row["within_10ppm_of_reported_two_decimal_value"] for row in oxidation
            ),
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
