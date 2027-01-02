# GI (SGF/SIF) & Serum Proteolytic + Chemical Degradation Kinetics Audit

Open Research Track #13 ([issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25)).
A deterministic, pure-stdlib CPU stability engine (`peppilot.chemistry.proteolysis_degradation`)
and Tier-1 native skill (`peptide-stability-kinetics`) that evaluates per-bond proteolytic
cleavage susceptibility in simulated gastric fluid (SGF), simulated intestinal fluid (SIF),
and human serum, together with sequence- and topology-aware chemical degradation liabilities
(`aspartimide`, `deamidation`, `dkp`, `met_cys_oxidation`, and `pyroglutamate`).

## Method

- **Protease specificity and neighborhood rules**: Implements Schechter-Berger (`P4-P3'`)
  subsite rules from Keil (1992) and ExPASy PeptideCutter (Gasteiger et al. 2005) for
  pepsin (pH 1.2 vs pH > 2; Hamuro et al. 2008), trypsin (including `WKP`/`MRP` and
  acidic-neighborhood exceptions; Rodriguez et al. 2008), high/low-specificity chymotrypsin,
  pancreatic and neutrophil elastase (Bode, Meyer & Powers 1989), DPP-4 (Mentlein 1999), and
  N/C-terminal exopeptidases (Werle & Bernkop-Schnurch 2006).
- **Local steric and topological shielding**: Attenuates cleavage rates at bonds flanked by
  D-amino acids, backbone N-methylation or peptoid monomers (P1' amide NH removal),
  C-alpha-disubstituted residues (`Aib`, `S5`/`R5`/`R8`/`S8`), beta-amino acids,
  trypsin-resistant shortened basic chains (`Orn`, `Dab`), crosslink anchors, and intra-ring
  macrocyclic loops while leaving exocyclic tails unshielded (Kremsmayr et al. 2022;
  Nielsen et al. 2017; Bottger et al. 2017).
- **Parallel kinetics and length-normalized summaries**: Reports total compartment hazard
  (`total_hazard_rate`), rate-limiting weakest-link hazard (`max_bond_hazard_rate`),
  length-normalized hazard density (`mean_bond_hazard_rate`), dimensionless `[0, 1]`
  stability indices, and relative hazard reduction against the unmodified free linear parent.
- **Chemical degradation liabilities**: Flags `aspartimide` (Asp-Xaa; Geiger & Clarke 1987;
  Stephenson & Clarke 1989; Subiros-Funosas et al. 2011), `deamidation` (Asn-Xaa with
  unconstrained pH 7.4 / 37 C reference half-lives; Robinson & Robinson 2001), `dkp`
  (free N-terminus positions 1-2; Gisin & Merrifield 1972; Capasso et al. 1998),
  `met_cys_oxidation` (free Cys/Met/Trp excluding disulfide/thioether/crosslink-bound Cys,
  sulfonium-alkylated Met, and `Nle`; Manning et al. 2010; Ji et al. 2009), and free
  N-terminal `pyroglutamate`. Backbone N-methylation or Pro at `i+1` blocks cyclic
  succinimide formation; N-capping or head-to-tail cyclization blocks DKP.

## Reproduce

From the repository root:

```bash
pip install -e ".[peptide,dev]"
pytest tests/peptide/test_proteolysis_degradation.py tests/test_skills_contract.py -q
python -S skills/native/peptide-stability-kinetics/scripts/run.py --describe
printf '%s\n' '{"notation":"C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2","compartments":["sgf","sif"]}' | python skills/native/peptide-stability-kinetics/scripts/run.py
```

### 1. USP-SGF & USP-SIF Empirical Audit (Kremsmayr et al. 2022) and Murine Serum Oncocins (Bottger et al. 2017)

```bash
python examples/proteolysis_degradation/validate_kremsmayr_2022.py \
  --out examples/proteolysis_degradation/kremsmayr_2022_audit.json
```

Summary from [kremsmayr_2022_audit.json](kremsmayr_2022_audit.json) (zero fitted parameters):

| Benchmark | Records | Families | Cross-Fold Leaks | Top-1 / Top-2 Cleavage Recall | `stability_index` rho / AUC | `bottleneck_stability_index` rho / AUC | Family-Collapsed rho / AUC |
| --- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| Kremsmayr 2022 USP-SGF (pH 1.2) | 9 | 4 | 0 | 1/1 (100%) / 1/1 (100%) | +0.642 / 0.929 | +0.736 / 1.000 | +0.738 / 1.000 (`bottleneck`: +0.949 / 1.000) |
| Kremsmayr 2022 USP-SIF (pH 6.8) | 14 | 5 | 0 | 8/9 (88.9%) / 9/9 (100%) | +0.862 / 0.857 | +0.756 / 0.796 | +1.000 / 1.000 |

- Within-family matched-pair concordance on Kremsmayr SIF is 21/24 (87.5%, 1 tie; `all-d-retroinverse-OT` forms its own reversed-sequence homology family).
- Site-specific shielding shifts match LC-MS degradation pathways: blocking oxytocin Leu8-Gly9
  with `meG9`, `Aib8`, or `b3hAla8` shifts the top predicted SIF site to Tyr2-Ile3; replacing
  vasopressin Arg8 with `dR8` (desmopressin) shifts the top predicted site from Arg8-Gly9 to
  Tyr2-Phe3; `c(OT)` retains active internal SIF sites consistent with its observed 7 min half-life.
- On Bottger et al. (2017) murine blood/serum/plasma Oncocins (`Onc18`, `Onc72`, `Onc112`,
  `AAYR-Onc112`, `LVPR-Onc112`), 4/4 peptides with annotated cleavage bonds match within the top 2
  predicted bonds, and predicted serum stability ranks `Onc112 (0.5811) > Onc72 (0.3538) > Onc18 (0.2500)`
  (matching reported mouse serum t1/2 > 8 h, 3 h, and 20-25 min).

### 2. Family-Disjoint Blood/Serum Audit (PLifePred / PEPlife, Mathur et al. 2018)

No raw third-party dataset rows are redistributed. Download the public CC-BY-4.0 supplementary
file (`pone.0196829.s007.xlsx`, 261 natural and modified peptides) locally and run:

```bash
python examples/proteolysis_degradation/validate_plifepred_2018.py \
  --download-to /tmp/pone.0196829.s007.xlsx \
  --out examples/proteolysis_degradation/plifepred_2018_audit.json
```

Summary from [plifepred_2018_audit.json](plifepred_2018_audit.json)
(SHA-256 `b4725d20f88fedd9a0095eca79b0467ebc6027671e9b3abd252bac96e758c049`; 253/261 faithfully
mapped to PepPilot BILN, 8 out-of-scope or malformed rows skipped fail-closed; 86 homology-disjoint
families at edit similarity >= 0.50; 67 families at >= 0.40; 0 cross-fold leaks):

| Metric | Overall Spearman rho | Overall ROC AUC (>= 30 min) | Family-Collapsed rho (0.50 / 0.40) | Family-Collapsed AUC (0.50 / 0.40) |
| --- | ---: | ---: | :---: | :---: |
| `stability_index` (total hazard sum) | +0.011 | 0.547 | -0.110 / -0.013 | 0.456 / 0.518 |
| `bottleneck_stability_index` (max bond) | +0.267 | 0.663 | +0.089 / +0.097 | 0.609 / 0.606 |
| `mean_bond_stability_index` (mean/bond) | +0.242 | 0.616 | +0.137 / +0.098 | 0.565 / 0.540 |

Exact-sequence modification pairs within PLifePred show 28/47 (59.6%) concordance.

## Scope and Honest Limitations

- **Length confounding in heterogeneous blood PK**: In vivo blood half-lives in PLifePred
  (5 to 48 aa) reflect renal glomerular filtration, radiolabeling, and plasma protein binding
  alongside proteolysis. Longer peptides clear more slowly in vivo while carrying more background
  bonds, which confounds raw `total_hazard_rate`. Length-invariant `bottleneck_stability_index`
  and `mean_bond_stability_index` recover positive zero-shot signal across homology-disjoint
  families, whereas `total_hazard_rate` is most informative for controlled digestive assays
  (SGF/SIF) and matched-length lead series.
- **Protease-inhibitory loops and tertiary knots**: In `honest_boundary_controls`, sunflower
  trypsin inhibitor-1 (`SFTI-1`, experimental SIF t1/2 = 16.3 h) scores 0.465 in SIF because
  the engine flags Lys5-Ser6 without modeling tight active-site enzyme inhibition. Similarly,
  cystine-knot 3D folding (cyclotides such as kalata B1) provides steric protection beyond
  2D bridge connectivity.

## References

- Bode, W., Meyer, E., & Powers, J. C. (1989). Human leukocyte and porcine pancreatic elastase: X-ray crystal structures, mechanism, substrate specificity, and mechanism-based inhibitors. *Biochemistry*, 28(5), 1951-1963. https://doi.org/10.1021/bi00431a001
- Bottger, R., Hoffmann, R., & Knappe, D. (2017). Differential stability of therapeutic peptides with different proteolytic cleavage sites in blood, plasma and serum. *PLoS ONE*, 12(6), e0178943. https://doi.org/10.1371/journal.pone.0178943
- Capasso, S., Vergara, A., & Mazzarella, L. (1998). Mechanism of 2,5-dioxopiperazine formation. *Journal of the American Chemical Society*, 120(9), 1990-1995. https://doi.org/10.1021/ja972051a
- Gasteiger, E., Hoogland, C., Gattiker, A., Duvaud, S., Wilkins, M. R., Appel, R. D., & Bairoch, A. (2005). Protein identification and analysis tools on the ExPASy server. In *The Proteomics Protocols Handbook* (pp. 571-607). Humana Press. https://doi.org/10.1385/1-59259-890-0:571
- Geiger, T., & Clarke, S. (1987). Deamidation, isomerization, and racemization at asparaginyl and aspartyl residues in peptides. *Journal of Biological Chemistry*, 262(2), 785-794. https://doi.org/10.1016/S0021-9258(19)75855-4
- Gisin, B. F., & Merrifield, R. B. (1972). Carboxyl-catalyzed intramolecular aminolysis: a side reaction in solid-phase peptide synthesis. *Journal of the American Chemical Society*, 94(9), 3102-3106. https://doi.org/10.1021/ja00764a036
- Hamuro, Y., Coales, S. J., Molnar, K. S., Tuske, S. J., & Morrow, J. A. (2008). Specificity of immobilized porcine pepsin in H/D exchange compatible conditions. *Rapid Communications in Mass Spectrometry*, 22(7), 1041-1046. https://doi.org/10.1002/rcm.3467
- Ji, J. A., Zhang, B., Cheng, W., & Wang, Y. J. (2009). Methionine, tryptophan, and histidine oxidation in a model protein, PTH. *Journal of Pharmaceutical Sciences*, 98(12), 4485-4500. https://doi.org/10.1002/jps.21746
- Keil, B. (1992). *Specificity of Proteolysis*. Springer-Verlag. https://doi.org/10.1007/978-3-642-48380-6
- Kremsmayr, T., Aljnabi, A., Blanco-Canosa, J. B., Tran, H. N. T., Brik, A., & Muttenthaler, M. (2022). On the utility of chemical strategies to improve peptide gut stability. *Journal of Medicinal Chemistry*, 65(8), 6191-6206. https://doi.org/10.1021/acs.jmedchem.2c00094
- Manning, M. C., Chou, D. K., Murphy, B. M., Payne, R. W., & Katayama, D. S. (2010). Stability of protein pharmaceuticals: an update. *Pharmaceutical Research*, 27(4), 544-575. https://doi.org/10.1007/s11095-009-0045-6
- Mathur, D., Singh, S., Mehta, A., Agrawal, P., & Raghava, G. P. S. (2018). In silico approaches for predicting the half-life of natural and modified peptides in blood. *PLoS ONE*, 13(6), e0196829. https://doi.org/10.1371/journal.pone.0196829
- Mentlein, R. (1999). Dipeptidyl-peptidase IV (CD26): role in the inactivation of regulatory peptides. *Regulatory Peptides*, 85(1), 9-24. https://doi.org/10.1016/S0167-0115(99)00089-0
- Nielsen, D. S., Shepherd, N. E., Xu, W., Lucke, A. J., Stoermer, M. J., & Fairlie, D. P. (2017). Orally absorbed cyclic peptides. *Chemical Reviews*, 117(12), 8094-8128. https://doi.org/10.1021/acs.chemrev.6b00838
- Robinson, N. E., & Robinson, A. B. (2001). Molecular clocks. *Proceedings of the National Academy of Sciences*, 98(3), 944-949. https://doi.org/10.1073/pnas.98.3.944
- Robinson, N. E., & Robinson, A. B. (2001). Deamidation of human proteins. *Proceedings of the National Academy of Sciences*, 98(22), 12409-12413. https://doi.org/10.1073/pnas.221463198
- Rodriguez, J., Gupta, N., Smith, R. D., & Pevzner, P. A. (2008). Does trypsin cut before proline? *Journal of Proteome Research*, 7(1), 300-305. https://doi.org/10.1021/pr0705035
- Schechter, I., & Berger, A. (1967). On the size of the active site in proteases. I. Papain. *Biochemical and Biophysical Research Communications*, 27(2), 157-162. https://doi.org/10.1016/S0006-291X(67)80055-X
- Stephenson, R. C., & Clarke, S. (1989). Succinimide formation from aspartyl and asparaginyl peptides as a model for the spontaneous degradation of proteins. *Journal of Biological Chemistry*, 264(11), 6164-6170. https://doi.org/10.1016/S0021-9258(18)83327-0
- Subiros-Funosas, R., El-Faham, A., & Albericio, F. (2011). Aspartimide formation in peptide chemistry: occurrence, prevention strategies and the role of N-hydroxylamines. *Tetrahedron*, 67(45), 8595-8606. https://doi.org/10.1016/j.tet.2011.08.046
- Werle, M., & Bernkop-Schnurch, A. (2006). Strategies to improve plasma half life time of peptide and protein drugs. *Amino Acids*, 30(4), 351-367. https://doi.org/10.1007/s00726-005-0289-3
