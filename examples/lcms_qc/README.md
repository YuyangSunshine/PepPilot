# Charge-aware LC-MS/MS peptide evidence audit

Open Research Track #12 ([issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15)).
A local CPU skill for analytical quality control of existing peptide assignments.
It uses the verified BILN/HELM graph, not a sequence-only mass shortcut, and
reports candidate assignments with evidence boundaries. It is not an experimental
synthesis tool, structural identification, purity measurement, or conversion model.

## Method

* Normalize exchangeable protonation by correcting the graph hydrogen count
  from pH-dependent net charge to intrinsic positive charge; retain permanent
  charge and subtract the electron mass. Proton addition uses 1.007276466621 Da.
  Neutral masses and reference-ion masses are explicitly distinguished.
* Generate the positive proton-addition charge series and nominal isotope-bin
  centroids through probability/mass-moment convolution of natural abundances
  from RDKit. Truncated isotope envelopes preserve absolute probability.
* Match finite, positive centroid m/z values within the specified ppm tolerance.
  Report every candidate rather than assigning arbitrary nearest-hit identities.
  Formula alternatives include residue loss, selected existing bond-opening
  formulas, oxidation, dehydration and adduct hypotheses; these are not
  experimentally proven structures or an exhaustive side-product library.
* Separate MS1 intact-ion compatibility from MS2 precursor metadata and observed
  product ions. Annotate canonical uncapped linear singly charged b/y ions only.
  Cyclic and modified fragmentation is deliberately unsupported. A single mass
  match cannot distinguish isomers or establish chemical identity.
* Return a descriptive target-ion signal fraction among unique positive
  MS1 matches only, never purity or reaction conversion. Ionization response,
  chromatography and calibrated integration are necessary for quantitative inference.

## Reproduce

From the repository root:

```bash
pip install -e '.[lcms]'
python -m pytest -q tests/peptide/test_lcms_qc.py tests/test_skills_contract.py
python skills/native/peptide-lcms-qc/scripts/run.py --describe
printf '%s\n' '{"notation":"GP","spectrum_type":"ms2","precursor_mz":173.0926,"max_charge":1,"peaks":[{"mz":116.0708,"intensity":100}]}' | python skills/native/peptide-lcms-qc/scripts/run.py
```

### MoNA empirical reference audit

Use the public [MoNA Dipeptide_pos library](https://mona.fiehnlab.ucdavis.edu/spectra/browse?query=tags.text%3A%27Dipeptide_pos%27).
Download the source locally; neither the source spectra nor contributor metadata
are redistributed here. The snapshot hash is pinned in [mona-summary.json](mona-summary.json).
If the remote collection changes, report the new hash and counts rather than
claiming exact reproduction of this snapshot.

```bash
curl -fsSL "https://mona.fiehnlab.ucdavis.edu/rest/spectra/search?query=tags.text%3A'Dipeptide_pos'&size=1000&page=0" -o dipeptides.json
python examples/lcms_qc/validate_mona.py dipeptides.json --out mona-audit.json
```

Results (RDKit 2026.9.3; fixed 10 ppm window, no selection by agreement):

| Audit result | Count |
| --- | ---: |
| All source records | 521 |
| Canonical positive [M+H]+ MS2 records, distinct sequences | 295 |
| Excluded non-protonated/dehydrated precursor adducts | 226 |
| Independent FASTA graph mass/formula agreement | 295/295 |
| Compatible precursor metadata (not measured MS1 confirmation) | 295/295 |
| Source MOL structure parses and formula agrees | 252 |
| Source MOL structure cannot be sanitized | 43 |
| At least one observed b/y fragment match | 118/295 |
| Reversed sequence controls with more / fewer / equal fragment matches than true sequence | 24 / 82 / 175 |
| Residual precursor centroid within 10 ppm in product spectra | 0/295 |

The precursor metadata are highly consistent with computed masses (median
absolute error 0.000103 ppm); this does **not** demonstrate mass spectrometer
accuracy. The reverse controls are same-composition isomers, and the
ties/reversed wins demonstrate why sparse MS2 matches cannot confirm sequence.
The 43 failed MOL parses are reported separately, not counted as proof of
wrong chemistry. No selection was made based on observed fragment agreement.

### MassBank independent record audit

Eight fixed experimental MS2 records from [MassBank](https://github.com/MassBank/MassBank-data/tree/a35b0885ace0b48a497650695c31893d10a3b032),
including three records of the same cyclo(Pro-Leu) compound (not independent
structures), supply a second library check. The script downloads the exact
accessions at the pinned commit and records individual SHA-256 hashes.

```bash
python examples/lcms_qc/validate_massbank.py --cache ./massbank-local --out massbank-audit.json
```

[Results](massbank-audit.json) show formula/precursor metadata compatibility
for all eight records; observed product peaks are independently annotated
only for supported linear peptides. Three cyclic records report
`CH$EXACT_MASS=210.277`, matching average mass rather than the calculated
monoisotopic value 210.136827816 Da; the recorded protonated precursor is
compatible with 211.144104283 Da. The glycylleucine record has the same
average-versus-monoisotopic discrepancy. The explicit distinction prevents
false mismatch decisions driven by a metadata field label.

## Scope and validation limitations

Computational regression controls cover permanent charge, crosslinked molecular
formula balances, chlorine/bromine isotope distributions, pH invariance,
ambiguity, input integrity and CLI parity. These controls are **not** real
crosslinked-product spectra. The two real-spectra audits are MS2 reference
data, not quantitative LC-MS conversion experiments. The module currently
accepts centroid CSV/JSON, not vendor files or mzML; sodium/ammonium adducts,
negative ions, chromatographic integration and cyclic MS2 structural
interpretation remain outside this release.

## Phase 2 — finite impurity composition and charge ambiguity

This is a focused addition to Track #12 objective 2, not a complete experimental
SPPS byproduct detector. The existing Phase 1 input fields remain valid; the
optional per-peak integer `charge` (1–12), supplied independently by the user
or instrument, filters the candidate ion series. CSV accepts an optional
`charge` column (an empty cell is unknown). It does not infer charge from
unresolved peak spacing or from the closest candidate. Charge beyond the
modeled maximum cannot match. An independent MS2 precursor charge may be
provided via `precursor_charge` alongside `precursor_mz`; it filters
precursor metadata only. MS2 product ions remain separate.

New single-perturbation hypotheses use these signed *net elemental* changes:

| Candidate | Change | Applicability in this implementation |
|---|---|---|
| Met dioxide | +O₂ | Canonical unanchored Met |
| Cys oxidation | +O, +O₂, +O₃ | Canonical unanchored Cys |
| Retained tert-butyl | +C₄H₈ | Unanchored D/E/S/T/Y |
| Retained Boc | +C₅H₈O₂ | Unanchored Lys or free canonical N-terminus |
| Retained trityl | +C₁₉H₁₄ | Unanchored C/N/Q/H |
| Retained Fmoc | +C₁₅H₁₀O₂ | Free canonical N-terminus, excluding head-to-tail cycles |
| Retained Pbf | +C₁₃H₁₆O₃S | Unanchored Arg |
| Cyclic homodimer | 2 × target composition | Simple head-to-tail ring |
| Linear homodimer | 2 × target + H₂O | Simple head-to-tail ring |
| Disulfide homodimer | 2 × target − H₂ | Linear canonical peptide with exactly one Cys |
| Single-/double-disulfide homodimer | 2 × target + H₂ / 2 × target | Simple single-disulfide ring |

These are formula assignments, not inferred reaction pathways. The precursor
composition is from the verified graph, and the dimer count is recorded
explicitly; signed elemental and mass deltas are reported relative both to one
target and to the declared number of target copies. No arbitrary crosslink
dimers, combined modifications, heterodimers,
site-specific MS2, kinetic estimates, or synthesis conditions are proposed.
Intrinsically charged linked Met and anchored Cys are excluded from these
new oxidation and retained-group alternatives. The library is not exhaustive:
for example, an oxidized dimer or residue stereoisomer can remain unmodeled.
Protecting-group net changes are elemental bookkeeping (not evidence of
retained groups); see the reference mass changes for Boc/Fmoc/Trt in
[Carnegie Mellon mass reference table](https://www.chem.cmu.edu/groups/bier/procedure_files/BIER_LAB_RESOURCES/MOLECULAR_INFO_FOR_MS_ANALYSIS/PEPTIDES_PROTEINS/micromass_peptide_ref.pdf)
and the Pbf composition in [supplier compound record](https://www.sigmaaldrich.com/US/en/product/sial/09654)
(C₁₃H₁₇ClO₃S minus HCl).

The `formula_ion_groups` organize hits by formula, intrinsic charge, observed
net charge and isotope bin. Two candidate labels in one group cannot be
localized by mass. Two groups may also have exactly identical m/z: when a
neutral monomer carries charge z, a compositionally doubled dimer at charge
2z has exactly the same monoisotopic m/z. The algorithm retains both; it
never assumes that a charge assignment implies a particular covalent topology.
The `ms1_evidence` count on each hypothesis records only positive mono-bin
matches, separately for unique and ambiguous observations; null means no such
evidence. No isotope-only peak, zero signal, or MS2 product ion contributes.
Every identity flag remains false, even when one library entry is compatible.

### Published experimental observations (additional Phase 2 check)

Run the offline fixed transcription:

```bash
python examples/lcms_qc/validate_impurity_evidence.py
python -m pytest -q tests/peptide/test_lcms_impurities.py
```

[Gauna et al. (2024), Table 1](https://doi.org/10.4067/s0717-97072024000106038)
reported linear, cyclic and dimer assignments separated by chromatography.
The seven unique reported analyte/charge pairs (integer m/z labels, not
high-resolution centroid data) agree within 1 Da with theoretical values.
The study reports the monomer and dimer at the same nominal labels, 604
and 302, but at different retention times (4.9 and 5.1 min).
For example the predicted monomer +1 and dimer +2 are both 604.320171,
and monomer +2 and dimer +4 are both 302.663724; the latter reported
integer label is 302, so rounding conventions cannot be inferred from
this table. A dimer +3 candidate predicts 403.215873 versus reported 403.
No ppm accuracy claim is made for these data.

[Gu and Robinson (2015), Figure 3](https://doi.org/10.1371/journal.pone.0116606.g003)
published three observed methionine-oxidized ubiquitin peptide precursors at
641.36, 391.22 and 920.02 m/z. Predictions are 641.365399, 391.217475 and
920.018438, all compatible within 10 ppm of the *printed two-decimal values*.
These are proteolytic model-peptide measurements, not SPPS impurity standards;
the article's panel b figure gives +2H, while its caption omits the 2.
The audit finds precursor compatibility only, not an independently verified
oxidation site. No intensities are reconstructed and no raw spectra are
redistributed. See [fixed results](impurity-evidence-summary.json).
An independent peptide-pool study also observed oxidation and disulfide
dimers ([Separations 2025, 12, 36](https://doi.org/10.3390/separations12020036),
Figure 5), illustrating that these alternatives matter in real samples;
its assignments are not counted in the numerical check.

These checks do not establish quantitative sensitivity, specificity, impurity
purity, or crosslinked-product accuracy. Real impurity standards, retention
time, isotope-resolved measurements and modified/cyclic MS2 are still needed.
The new test fixtures are deliberately synthetic arithmetic and negative
controls, not instrument observations.

Development and literature cross-checking were AI-assisted. Numerical evidence
and source limitations are recorded explicitly for independent review.
