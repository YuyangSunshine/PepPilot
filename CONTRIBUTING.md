# Contributing & Open Research Tracks (`PepPilot`)

`PepPilot` is built as a **pure, modular, single-namespace (`src/peppilot/`), zero-vendor-lock-in autonomous scientific agent** for linear, macrocyclic, lariat, stapled, and crosslinked bicyclic peptide design.

We welcome pull requests from computational chemists, structural biologists, ML/Agent researchers, and wet-lab peptide scientists. **Substantial merged contributions across the Open Research Tracks below are eligible for co-authorship on the upcoming `PepPilot` technical report.**

---

## 🏗️ Repository Layout (One Clean Standard)

```text
PepPilot/
├── src/peppilot/
│   ├── chemistry/         # BILN <-> HELM v2 compiler (canonical, RCM staples, DCA/BTA/HFB/DFB, beta-AA, peptoids),
│   │                      #   322 pyPept monomers, 8 AMBER/RESP provisional bundles & small-molecule cheminformatics
│   ├── protein/           # Macromolecule upstream bridge: Local AlphaFold2/ColabFold, ESMFold, OmegaFold,
│   │                      #   MMseqs2 MSA, OpenMM AMBER14 relaxation, EvoEF2, ESM-2 epistasis & PDB pocket geometry
│   ├── design/            # 3D pocket thioether/lariat macrocycle docking, Tobit-EI GP & 6-mode Physics-Rollout MCTS
│   ├── engines/           # 14 atomistic engines: RDKit, Boltz-2, GFN2-xTB, P2Rank, DiffDock, AmberTools TLEaP RESP,
│   │                      #   OpenMM ff14SB relaxation & segmented NPT MD, Vina, CPMP
│   ├── validators/        # 5-stage deterministic physics gates (chirality, trans-amide, clash, MD preflight, Chodera MD)
│   ├── datasets/          # 12 public peptide DB connectors with unit/censoring/phage-E4 guards & Propedia split
│   ├── ecosystem.py       # Reverse cyclic SMILES decomposition, MCTS entry, SPPS RAG, Rosetta/PepINVENT builders
│   ├── jobs/              # Two-tier persistent job broker & worker
│   ├── infra/             # Pure-stdlib journal, DAG lineage, causal 4-layer memory, epistemic engine & Tobit GP
│   ├── mcp/               # Zero-dependency MCP 2025-11-25 stdio server (29 structured `peppilot_*` tools)
│   ├── agent/             # Standalone pure-Python `PepPilotAgent` (100% swappable OpenAI-compatible LLMs)
│   └── assets/skills/     # 1:1 packaged mirror of `skills/` for zero-config wheel installs
├── skills/                # ONE unified skill specification with honest 3-tier maturity labeling (34 skills):
│   ├── native/            #   Tier 1 (19 skills): Native executable chemistry/physics/protein/ML/LC-MS/MD/stability engines
│   ├── adapters/          #   Tier 2 (5 skills): Validated protocol generators, Pareto-EHVI MCTS & corpus RAG adapters
│   └── community/         #   Tier 3 (10 skills): Upstream AdaptyvBio reference SOPs (MIT)
├── examples/              # Official AnewDesignBench evaluation, Track #1 CUDA MD, Track #7 OpenFF/Psi4, LC-MS & proteolysis audits
└── tests/                 # Deterministic pytest suite (370+ tests, `pytest tests/ -q`)
```

---

## 🗺️ Open Research Tracks (`Good First Issues` & Tech-Report Co-Authorship)

Rather than disguising lightweight protocol adapters as finished heavy engines, we maintain transparent maturity tiers and organize community collaboration around well-scoped **Open Research Tracks** (each tracked via a dedicated GitHub Issue with explicit acceptance criteria):

| Track | Research Topic | Stack / Hardware | Phase 1 Status | Phase 2 / Frontier Objective | GitHub Link |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **#1** | **GPU Induced-Fit Co-Folding (`Boltz-2`/`Chai-1`) & 10 ns OpenMM Stability Loop** | GPU · Structural Bio | ✅ Phase 1 ([PR #24](https://github.com/YuyangSunshine/PepPilot/pull/24) `@zhao030709`) | 🔵 Couple `Boltz-2`/`Chai-1` + 10-target 10 ns PASS + Skill/MCP | [Issue #6](https://github.com/YuyangSunshine/PepPilot/issues/6) |
| **#2** | **Physics-Rollout & Pareto-EHVI Multi-Objective MCTS Optimizer** | CPU/GPU · Search | ✅ Phase 1 & 2 ([PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5) & [PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30) `@yisuanwang`) | ✅ Exact Pareto-HV/EHVI MCTS landed | [PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30) |
| **#3** | **Stapled (`RCM E/Z`), Thioacetals, Perfluoroaryls, $\beta$-AA, Peptoids & Bridges** | CPU · Chemistry | ✅ Phase 1 & 2 ([PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4) & [PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29) `@yisuanwang`) | ✅ `RCM E/Z`, 12 $\beta$-AAs, 15 peptoids, lactam/CuAAC landed | [PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29) |
| **#4** | **New `Tier 1` Native Peptide Skills & Family-Disjoint Dataset Builders** | CPU · Good First Issue | ✅ Propedia ([PR #21](https://github.com/YuyangSunshine/PepPilot/pull/21) `@AnasBedr`) | 🔵 `CycPeptMPDB`/`DBAASP`/`GRAMPA`/`PepBDB` + graph-cut splits | [Issue #7](https://github.com/YuyangSunshine/PepPilot/issues/7) |
| **#5** | **`PepPilot-Reasoner` Trajectory Distillation (SFT / GRPO on Physics Traces)** | GPU · LLM / RL | 🟢 Open | Verified `journal.jsonl` SFT/GRPO distillation | [Issue #8](https://github.com/YuyangSunshine/PepPilot/issues/8) |
| **#6** | **Macrocycle Chameleonicity & Dual-Solvent 3D-PSA Permeability Engine** | CPU · Chemistry | ✅ Phase 1 ([PR #17](https://github.com/YuyangSunshine/PepPilot/pull/17) `@Linmj-Judy`) | 🔵 `ALPB` geometry opt, explicit MD flip kinetics & pH microstates | [Issue #9](https://github.com/YuyangSunshine/PepPilot/issues/9) |
| **#7** | **`OpenFF` (Sage / Interchange) & Automated Multi-Conformer QM/RESP Sign-Off** | CPU/HPC · Force Fields | ✅ Phase 1 ([PR #23](https://github.com/YuyangSunshine/PepPilot/pull/23) `@zhao030709`) | 🔵 Remaining 7/8 bundles Psi4 sign-off + QM−MM `.frcmod` + Skill/MCP | [Issue #10](https://github.com/YuyangSunshine/PepPilot/issues/10) |
| **#8** | **`CycPepBenchmark` & `CycPepNet` Matched-Budget Evaluation Adapters** | CPU · Good First Issue | 🟢 Open *(see [PR #20](https://github.com/YuyangSunshine/PepPilot/pull/20) `@JingxZ011`)* | Equal-budget multi-task benchmarks + 3D/PLM cross-scaffold kernels | [Issue #11](https://github.com/YuyangSunshine/PepPilot/issues/11) |
| **#9** | **Full-Atom Flow Matching & Latent Diffusion Adapters (`PepFlow`/`PepGLAD`)** | CPU/GPU · GenAI | 🟢 Open | 5-stage physics-gated generative adapters | [Issue #12](https://github.com/YuyangSunshine/PepPilot/issues/12) |
| **#10** | **Peptide-Drug Conjugate (PDC) & Covalent Warhead Linker Design Engine** | CPU · MedChem | 🟢 Open | Cleavable/non-cleavable linkers + payload conjugation | [Issue #13](https://github.com/YuyangSunshine/PepPilot/issues/13) |
| **#11** | **MHC-II Immunogenicity & Quantitative Hemolysis (HC<sub>50</sub>) Safety Gate** | CPU/GPU · Safety | 🟢 Open | HLA presentation + family-disjoint `DBAASP v3` HC<sub>50</sub> | [Issue #14](https://github.com/YuyangSunshine/PepPilot/issues/14) |
| **#12** | **SPPS Analytical Loop: LC-MS / MS2 Synthesis Product & Byproduct QC Skill** | CPU · Good First Issue | ✅ Phase 1 & 2a ([PR #22](https://github.com/YuyangSunshine/PepPilot/pull/22) & [PR #32](https://github.com/YuyangSunshine/PepPilot/pull/32) `@AnasBedr`) | 🔵 Cyclic ring-opening MS2 & `mzML` · 📚 [Long '26](https://doi.org/10.1021/jasms.6c00023), [CycloBranch 2](https://doi.org/10.1021/acs.analchem.0c00170) | [Issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15) |
| **#13** | **GI (SGF/SIF) & Serum Proteolytic + Chemical Degradation Kinetics** | CPU · Wet-Lab / ADME | ✅ Phase 1 ([PR #33](https://github.com/YuyangSunshine/PepPilot/pull/33) `@chenyangsu`) | 🔵 3D SASA shielding + ML-calibrated t<sub>1/2</sub> · 📚 [Kremsmayr '22](https://doi.org/10.1021/acs.jmedchem.2c00094), [Nielsen '17](https://doi.org/10.1021/acs.chemrev.6b00838) | [Issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25) |
| **#14** | **🆕 Active Efflux (P-gp / BCRP) & Endosomal Escape Intracellular Delivery Gate** | CPU/ML · ADME | 🟢 Open | Caco-2/MDCK-MDR1 efflux ratio + cytosolic endosomal escape · 📚 [Dougherty & Pei '19](https://doi.org/10.1021/acs.chemrev.9b00008), [CycPeptMPDB '23](https://doi.org/10.1021/acs.jcim.2c01573) | [Issue #26](https://github.com/YuyangSunshine/PepPilot/issues/26) |
| **#15** | **🆕 Macrocyclization Kinetics & SPPS Synthetic Yield / Oligomerization Predictor** | CPU · Chemistry | 🟢 Open | Effective molarity + ΔE<sub>strain</sub> vs. dimerization risk · 📚 [White & Yudin '11](https://doi.org/10.1038/nchem.1062), [Martí-Centelles '15](https://doi.org/10.1021/acs.chemrev.500055) | [Issue #27](https://github.com/YuyangSunshine/PepPilot/issues/27) |
| **#16** | **🆕 Non-Canonical Co-Folding Chirality & Strain Fidelity Audit Benchmark** | CPU/GPU · Benchmarks | 🟢 Open | Audit `Boltz-2`/`Chai-1`/`AF3` chirality & strain + repair · 📚 [PoseBusters '24](https://doi.org/10.1039/D3SC04185A), [Boltz-2 '25](https://doi.org/10.1101/2025.06.14.659707), [AF3 '24](https://doi.org/10.1038/s41586-024-07487-w) | [Issue #28](https://github.com/YuyangSunshine/PepPilot/issues/28) |

### Detailed Track Descriptions

- **Track #1 ([Issue #6](https://github.com/YuyangSunshine/PepPilot/issues/6))**: Couple `Boltz-2` / `Chai-1` flexible co-folding + `OpenMM AMBER ff14SB` pocket-restrained induced-fit relaxation + 10 ns MD persistence scoring across all 10 `AnewDesignBench` cyclic peptide tasks under matched evaluation budgets.
- **Track #4 ([Issue #7](https://github.com/YuyangSunshine/PepPilot/issues/7))**: Add new `Tier 1` executable skills (e.g., serum half-life / tissue protease cleavage predictors) or homolog/family-disjoint Parquet dataset builders across the 12 public peptide databases in `src/peppilot/datasets/hub.py`.
- **Track #5 ([Issue #8](https://github.com/YuyangSunshine/PepPilot/issues/8))**: Distill verified multi-turn *"physics error → structural revision → 4-stage validator pass"* trajectories from `journal.jsonl` via SFT/GRPO/DPO into open-weight 8B–32B peptide reasoning models.
- **Track #6 ([Issue #9](https://github.com/YuyangSunshine/PepPilot/issues/9))**: Model dual-solvent macrocycle chameleonicity (polar water open state vs. apolar chloroform/lipid closed IMHB-shielded state, $\Delta\text{3D-PSA}$ and $R_g$) with RDKit / `GFN2-xTB ALPB` and benchmark against `CycPeptMPDB` PAMPA $\log P_\text{app}$.
- **Track #7 ([Issue #10](https://github.com/YuyangSunshine/PepPilot/issues/10))**: Add general `OpenFF Sage / Interchange -> OpenMM/GROMACS` parameterization plus a reproducible `Psi4` / `AmberTools` multi-conformer QM/RESP & torsion-scan sign-off pipeline to audit and promote the 8 provisional bundles in `parameter_bundles.py`.
- **Track #8 ([Issue #11](https://github.com/YuyangSunshine/PepPilot/issues/11))**: Connect `novonordisk-research/CycPepBenchmark` (3D conformer RMSD/ranking) and `molML/CycPepNet` (multi-task permeability/half-life/affinity) with matched-budget fairness checks and offline table recomputation.
- **Track #9 ([Issue #12](https://github.com/YuyangSunshine/PepPilot/issues/12))**: Add Tier-2 protocol & execution adapters for `PepFlow`, `PepGLAD`, or `CycDiff-DPO`, gating every generated 3D structure through PepPilot's 4-stage physics validator.
- **Track #10 ([Issue #13](https://github.com/YuyangSunshine/PepPilot/issues/13))**: Extend `notation.py` + add a native PDC designer skill for canonical cleavable/non-cleavable linkers (`Val-Cit-PAB`, disulfide, Maleimide–Cys, CuAAC triazole) conjugated to small-molecule payload SMILES (`ConjuPepDB` / `PDCdb`).
- **Track #11 ([Issue #14](https://github.com/YuyangSunshine/PepPilot/issues/14))**: Add MHC-II / HLA epitope presentation risk screening and family-disjoint quantitative hemolytic toxicity ($\text{HC}_{50}$) prediction calibrated on `DBAASP v3`.
- **Track #12 ([Issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15))**: Phase 1 (`peptide-lcms-qc`, PR #22) completed; Phase 2 adds cyclic ring-opening MS2 fragmentation, SPPS byproduct deconvolution, and `mzML` loaders ([Long et al., *JASMS* 2026](https://doi.org/10.1021/jasms.6c00023); [Novák et al., *Anal. Chem.* 2020](https://doi.org/10.1021/acs.analchem.0c00170)).
- **Track #13 ([Issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25))**: Phase 1 (`peptide-stability-kinetics`, PR #33) completed; Phase 2 adds 3D SASA proteolytic shielding, ML-calibrated $t_{1/2}$ on family-disjoint splits, and renal/albumin clearance proxies ([Kremsmayr et al., *J. Med. Chem.* 2022](https://doi.org/10.1021/acs.jmedchem.2c00094); [Nielsen et al., *Chem. Rev.* 2017](https://doi.org/10.1021/acs.chemrev.6b00838)).
- **Track #14 ([Issue #26](https://github.com/YuyangSunshine/PepPilot/issues/26))**: Active efflux (P-gp / BCRP) & endosomal escape intracellular delivery gate beyond passive PAMPA ([Dougherty & Pei, *Chem. Rev.* 2019](https://doi.org/10.1021/acs.chemrev.9b00008); [Li et al., *J. Chem. Inf. Model.* 2023](https://doi.org/10.1021/acs.jcim.2c01573)).
- **Track #15 ([Issue #27](https://github.com/YuyangSunshine/PepPilot/issues/27))**: Macrocyclization kinetics, pre-organization effective molarity & ring-closure strain vs. intermolecular dimerization ([White & Yudin, *Nat. Chem.* 2011](https://doi.org/10.1038/nchem.1062); [Martí-Centelles et al., *Chem. Rev.* 2015](https://doi.org/10.1021/acs.chemrev.500055)).
- **Track #16 ([Issue #28](https://github.com/YuyangSunshine/PepPilot/issues/28))**: Non-canonical macrocycle co-folding chirality & strain fidelity audit benchmark across `Boltz-2` / `Chai-1` / `AF3` ([Buttenschoen et al., *Chem. Sci.* 2024](https://doi.org/10.1039/D3SC04185A); [Passaro et al., *bioRxiv* 2025](https://doi.org/10.1101/2025.06.14.659707); [Abramson et al., *Nature* 2024](https://doi.org/10.1038/s41586-024-07487-w)).

---

## ✅ Pull Request Checklist

1. Install in editable mode and run the full test suite:
   ```bash
   pip install -e ".[peptide,dev]"
   pytest tests/ -q
   peppilot doctor
   ```
2. Keep `skills/` and `src/peppilot/assets/skills/` 1:1 synchronized (`diff -rq skills src/peppilot/assets/skills` must report zero differences) so standalone wheel installs expose the exact same skills.
3. Keep optional heavy dependencies (`rdkit`, `torch`, `openmm`, `openff`, `prolif`) lazily imported so minimal wheel installs (`pip install .`) and `--describe` calls never break without them.
4. Add deterministic unit tests under `tests/peptide/` covering both valid inputs and fail-closed rejection of invalid chemistry or unconfigured optional backends (never fabricate placeholder scores).
