---
name: peptide-stability-kinetics
description: Deterministic CPU GI (SGF pepsin, SIF trypsin/chymotrypsin/elastase) and serum proteolytic cleavage kinetics engine with local D-AA/N-Me/Aib/beta-AA/macrocycle shielding plus aspartimide, deamidation, DKP, and oxidation liability auditing.
tier: native-engine
entrypoint: scripts/run.py
risk_tier: read_only
backend: local_cpu
domain: adme_stability
source_origin: PepPilot Open Research Track #13
verification_tier: verified
---

# GI (SGF/SIF) & Serum Proteolytic + Chemical Degradation Kinetics

Deterministic, pure-stdlib CPU stability audit accepting PepPilot BILN, HELM v2,
or canonical sequences. Optional RDKit atomistic graph verification is opt-in
(`"verify_rdkit": true`) and lazily imported; `--describe` and default execution
require zero heavy dependencies.

## Actions (JSON via stdin or `--input path.json`)

- `predict` (default):
  ```json
  {"notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2", "compartments": ["sgf", "sif", "serum"], "sgf_ph": 1.2, "formulation_ph": 7.4, "verify_rdkit": false}
  ```
  Returns per-bond cleavage hazard rates, local steric/topological shielding
  factors, `total_hazard_rate`, length-invariant `max_bond_hazard_rate` and
  `mean_bond_hazard_rate`, dimensionless stability indices in `[0, 1]`, shielding
  fold-reduction vs the unmodified linear parent, and explicit chemical liability
  flags (`aspartimide`, `deamidation`, `dkp`, `met_cys_oxidation`, `pyroglutamate`).
- `compare`:
  ```json
  {"action": "compare", "parent_notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2", "variant_notations": ["C(1,3)-Y-I-Q-N-C(1,3)-P-L-meG-nh2", "C(1,3)-Y-I-Q-N-C(1,3)-P-Aib-G-nh2"], "compartment": "sif"}
  ```
- `benchmark`:
  ```json
  {"action": "benchmark", "records": [{"id": "OT", "notation": "C(1,3)-Y-I-Q-N-C(1,3)-P-L-G-nh2", "half_life_seconds": 480}], "compartment": "sif", "identity_threshold": 0.4}
  ```

## Epistemic Scope

Scores are mechanistic sequence- and topology-grounded cleavage/degradation risk
estimates derived from Keil (1992), Hamuro et al. (2008), Rodriguez et al. (2008),
Kremsmayr et al. (2022), Geiger & Clarke (1987), Stephenson & Clarke (1989), and
Robinson & Robinson (2001). They are never measured wet-lab half-lives and do not
model renal clearance, plasma protein binding, cystine-knot 3D folding, or
protease-inhibitory loops (e.g., SFTI-1). See
[examples/proteolysis_degradation/README.md](../../../examples/proteolysis_degradation/README.md)
for empirical validation on Kremsmayr et al. (2022) and PLifePred / PEPlife.
