---
name: peptide-lcms-qc
description: Local RDKit verified formula, exact mass, charge-aware nominal isotope envelopes and LC-MS peak evidence matching for existing peptides, with explicit ambiguity and separate MS2 fragment annotations.
tier: native-engine
entrypoint: scripts/run.py
risk_tier: sandbox_compute
backend: local_cpu
domain: analytical_qc
verification_tier: verified
---

# Peptide LC-MS/MS analytical QC

Use for comparing an **existing** peptide assignment with positive-ion centroid
data. The skill does not propose peptides, protocols, or experimental conditions.
It reports mass agreement, not structural confirmation or reaction conversion.

Execution requires `pip install 'peppilot[lcms]'` (RDKit). The `--describe`
entry point does not import scientific dependencies. Example:

```json
{"notation":"GP","spectrum_type":"ms2","precursor_mz":173.0926,"peaks":[{"mz":116.0708,"intensity":100}],"ppm_tolerance":10}
```

Input is JSON on stdin or via `--input`; alternatively pass `peak_csv` for a
local centroid file with `mz,intensity` and optional `charge` (empty means
unknown). JSON peaks may likewise include an integer charge from 1 to 12.
A supplied charge filters the modeled ions; the skill does not infer charge.
An independently assigned MS2 precursor charge can be supplied separately
as `precursor_charge` alongside `precursor_mz`.
Specify `spectrum_type`
explicitly. MS2 fragment annotation is limited to uncapped unmodified linear
canonical peptides. MS2 product ions never contribute to intact analyte
evidence. Mass estimates from permanent sulfonium ions preserve intrinsic charge.
Alternative formulas and isotopic overlaps are candidate matches only.
The finite Phase 2 library includes individual oxidation, retained-protection
composition and simple homodimer hypotheses, constrained by graph connectivity.
Formula/charge/isotope groups expose isobaric labels, and the evidence ledger
separates unique and ambiguous positive monoisotopic observations.
Monomer and dimer can have indistinguishable m/z at different charge states.
Neither group uniqueness nor charge establishes site identity or covalent topology.
The matched-signal fraction is descriptive, never a quantitative conversion.

See [the validation documentation](../../../examples/lcms_qc/README.md)
for assumptions, reference spectra and reproducible commands.
