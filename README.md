<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="150" />

# 🧬 PepPilot

### **Autonomous Scientific Agent for Macrocyclic, Lariat & Crosslinked Bicyclic Peptide Design**

*Bridging **macromolecules** (AlphaFold2, Boltz-2, ESMFold, ESM-2, PDB pockets) and **small-molecule medicinal chemistry** (RDKit, SMARTS warheads, bRo5/PAINS, GFN2-xTB, OpenMM MD) into one physics-gated closed-loop peptide agent—powered by any local or cloud LLM.*

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#-quick-start)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP_Tools-29_Peptide_Tools-059669.svg)](#-complete-mcp-tool-suite-29-agent-tools)
[![Atomistic Engines](https://img.shields.io/badge/Atomistic_Engines-14_Physics_%26_Folding_Pipelines-D97706.svg)](#%EF%B8%8F-14-atomistic-folding-qm-docking--md-engines)
[![Skills](https://img.shields.io/badge/Peptide_Skills-34_Unified_Modules-7C3AED.svg)](#-34-plug-and-play-peptide-skills-3-tier-ecosystem)

[**🇨🇳 中文主页 (`README_zh.md`)**](README_zh.md) · [**📢 Latest News**](#-latest-news) · [**⚡ Core Capabilities**](#-full-stack-peptide-capabilities-at-a-glance) · [**⚛️ 14 Physics Engines**](#%EF%B8%8F-14-atomistic-folding-qm-docking--md-engines) · [**🧩 34 Skills**](#-34-plug-and-play-peptide-skills-3-tier-ecosystem) · [**🗄️ 12 Databases**](#%EF%B8%8F-12-harmonized-public-peptide-databases--benchmarks) · [**📊 Evaluation**](#-closed-loop-benchmark-evaluation) · [**🗺️ Open Research Tracks**](#%EF%B8%8F-open-research-tracks--collaboration) · [**🚀 Quick Start**](#-quick-start)

</div>

---

## 📢 Latest News

- **`[2027-01]`** 🔥 **4 Phase-2 & Frontier Community PRs Merged (`34` Unified Skills / `24` Executable Heavy-CLI / `7` Contributors)**:
  - **Track #3 Phase 2** ([PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29)) & **Track #2 Phase 2: Multi-Objective Pareto-Hypervolume (EHVI) MCTS** ([PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30)) by [`@yisuanwang`](https://github.com/yisuanwang) — end-to-end `RCM E/Z` stereochemistry, 12 $\beta$-AAs, 15 peptoids, lactam/CuAAC click bridges, and exact Pareto-EHVI MCTS coupling binding × chameleonic 3D-PSA × SPPS feasibility.
  - **Track #12 Phase 2: Charge-Constrained SPPS Impurity & Cyclic Monomer/Dimer $m/z$ Degeneracy Audit** ([PR #32](https://github.com/YuyangSunshine/PepPilot/pull/32)) by [`@AnasBedr`](https://github.com/AnasBedr).
  - **Track #13 Phase 1: GI (SGF/SIF) & Serum Proteolytic + Chemical Degradation Kinetics (`peptide-stability-kinetics`)** ([PR #33](https://github.com/YuyangSunshine/PepPilot/pull/33)) by new contributor [`@chenyangsu`](https://github.com/chenyangsu) — pure-stdlib engine audited on Kremsmayr 2022 (`8/9` SIF top-1 / `9/9` top-2 recall) and 253/261 PLifePred family-disjoint records.
- **`[2026-12]`** 🚀 **5 Major Physics, QM/RESP, CUDA MD & LC-MS PRs Merged (`33` Unified Skills / `23` Executable Heavy-CLI / `5` Physics Validators) + Phase 1 / Phase 2 Roadmap & 4 New Frontier Tracks (#13–#16)**:
  - **MD Preflight QC, 21 Guardrails & Chodera Equilibration Validator (`md_topology_preflight/1.0`)** ([PR #18](https://github.com/YuyangSunshine/PepPilot/pull/18)), **Pure-CPU MD Persistence Kernel + Offline Mol\* 5.13.0 Viewer Skill (`md-trajectory-persistence-viewer`)** ([PR #19](https://github.com/YuyangSunshine/PepPilot/pull/19)), **Track #7 Phase 1: Real Linux `OpenFF Sage/Interchange` + `OpenMM` Minimization + Multi-Conformer `Psi4` QM/RESP Sign-Off** ([PR #23](https://github.com/YuyangSunshine/PepPilot/pull/23)), and **Track #1 Phase 1: Real CUDA GPU `OpenMM` Complex Builder, Pocket Induced-Fit Relaxation & `3×2ns` `AnewDesignBench` MD** ([PR #24](https://github.com/YuyangSunshine/PepPilot/pull/24)) by [`@zhao030709`](https://github.com/zhao030709).
  - **Track #12 Phase 1: Charge-Aware LC-MS/MS Analytical QC Skill (`peptide-lcms-qc`, audited across 521 MoNA + 8 MassBank records)** ([PR #22](https://github.com/YuyangSunshine/PepPilot/pull/22)) by [`@AnasBedr`](https://github.com/AnasBedr).
  - Upgraded **Open Research Tracks** to a transparent **Phase 1 ✅ / Phase 2 🔵 Milestone View** and opened **4 new frontier tracks (#13–#16)**: GI/serum proteolysis & chemical degradation ([Issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25)), P-gp efflux & endosomal escape ([Issue #26](https://github.com/YuyangSunshine/PepPilot/issues/26)), macrocyclization kinetics & SPPS yield ([Issue #27](https://github.com/YuyangSunshine/PepPilot/issues/27)), and non-canonical co-folding chirality/strain audit ([Issue #28](https://github.com/YuyangSunshine/PepPilot/issues/28)).
- **`[2026-12]`** 🌟 **3 Community Research PRs Merged**: **Macrocycle Chameleonicity & Dual-Solvent 3D-PSA + `GFN2-xTB ALPB`** ([PR #17](https://github.com/YuyangSunshine/PepPilot/pull/17) by [`@Linmj-Judy`](https://github.com/Linmj-Judy), Track #6 Phase 1), **Site-Aware GP Single-Edit Ranking (`residue_pairs` / `morgan3`) + `(2S,4R)-Hyp` Fix** ([PR #20](https://github.com/YuyangSunshine/PepPilot/pull/20) by [`@JingxZ011`](https://github.com/JingxZ011)), and **Propedia 2026 v15 Family-Disjoint Leakage-Audited Split Builder** ([PR #21](https://github.com/YuyangSunshine/PepPilot/pull/21) by [`@AnasBedr`](https://github.com/AnasBedr), Track #4).
- **`[2026-12]`** 🎉 **Community Research Tracks #2 & #3 Merged ([PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4) & [PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5) by [`@yisuanwang`](https://github.com/yisuanwang))**: Added native **all-hydrocarbon RCM stapled peptides** (`S5/R5/R8/S8`, `E/Z` olefin stereochemistry), **Cys crosslinkers** (`DCA`, `BTA` thioacetal, `HFB`/`DFB` perfluoroaryls), **$\beta$-amino acids**, **$N$-substituted glycine peptoids**, and **8 charge-conserved AMBER/RESP provisional parameter bundles** (`approved: false`), plus upgraded MCTS into a **6-mode Physics-Rollout PUCT/UCB1 engine** (`rdkit_3d` + IMHB, `pocket_docking`, `cpmp`, `gp_surrogate`, `hybrid`, batched virtual-loss parallelism & matched-budget baseline benchmarking). Also opened **7 new community research tracks (#6–#12)** in [GitHub Issues](https://github.com/YuyangSunshine/PepPilot/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch-track)!
- **`[2026-12]`** 🔥 **Macromolecule-to-Small-Molecule Bridge Restored (`+4` Native Skills / `+4` MCP Tools → `29` Skills & `29` MCP Tools)**: Added clean, standalone **`protein-folding-and-energy`** (Local AlphaFold2/ColabFold, ESMFold, OmegaFold, MMseqs2 MSA, OpenMM AMBER14 relaxation, EvoEF2), **`protein-developability-predictors`** (ESM-2 mutation/epistasis matrix, contacts, embeddings, NetSolP, PPTStab, DeepTP, EpHod, SaProt), **`pdb-binding-site-analyzer`** (RCSB PDB, UniProt, chain/pocket residue geometry), and **`peptidomimetic-cheminformatics`** (RDKit Ro5/Veber/bRo5/QED, Tanimoto similarity, SMARTS warheads, PAINS/ADMET & protein-ligand interactions).
- **`[2026-12]`** 🚀 **Released [`v0.3.2 (Research Preview)`](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)**: Full 29-skill packaging in standalone wheels, unified local LLM privacy routing (`base_url` / `PEPPILOT_LLM_BASE_URL`), cross-session persistent epistemic & causal lab memory, and 3D `ETKDGv3 + MMFF94s` quickstart validation.
- **`[2026-12]`** 📊 **4-Model Closed-Loop Ablation on Public `AnewDesignBench` Thioether Tasks**: Evaluated `DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash` under the unmodified official static scorer (`5W-3T-0L` vs. Best-of-4; `82.8%` of gain concentrated on the shallow IL-1$\beta$ PPI interface).

---

<p align="center">
  <img src="docs/assets/peppilot_architecture_en.svg" alt="PepPilot Architecture: Physics-Gated Autonomous Agent for Macrocyclic & Bicyclic Peptide Design" width="100%" />
</p>

## 💡 Why PepPilot?

Peptides live uniquely at the **boundary between biologics (macromolecules) and small molecules**. Pure protein agents fail on non-natural monomers, covalent crosslinks, and `bRo5` permeability; pure small-molecule agents lack target-receptor folding, MSA, evolutionary language models (`ESM-2`), and protein pocket analysis.

**PepPilot** bridges **both worlds** inside one **physics-gated autonomous scientific agent** powered by **any swappable LLM** (local `vLLM`/`Ollama`, `DeepSeek`, `GLM`, `Kimi`, `Claude`, `GPT`, or **OpenAI Codex CLI / Claude Code** via MCP):

- **🛠️ 29 Native MCP Agent Tools**: Span target PDB/UniProt acquisition, macromolecule folding (`AlphaFold2`/`Boltz-2`/`ESMFold`/`OmegaFold`), `ESM-2` epistasis & developability, non-canonical `BILN ↔ HELM v2` chemistry, 3D pocket macrocycle docking, small-molecule linker/warhead cheminformatics, censoring-aware Pareto GP, MCTS, and Fmoc-SPPS synthesis.
- **⚛️ 14 Atomistic Folding, Quantum, Docking & MD Engines**: `RDKit ETKDGv3` · `Boltz-2` · `GFN2-xTB (ALPB)` · `P2Rank` · `DiffDock` · `AmberTools tleap (RESP)` · `OpenMM (ff14SB)` · `AutoDock Vina` · `CPMP` · `ProLIF` · `ESM-2`.
- **🧩 34 Unified Modular Skills** (`19` native executable engines + `5` open-source protocol adapters + `10` Adaptyv Bio community design SOPs), packaged identically in both source checkouts and standalone wheels.
- **🗄️ 12 Harmonized Public Peptide Databases** with assay-pooling, unit-conversion, and homolog-leakage guards (`CycPeptMPDB`, `DBAASP v3`, `GRAMPA`, `ChEMBL`, `PepBDB`, `Propedia v2.3`, `BioLiP2`, `BDB`, `CyclicPepedia`, `THPdb2`, `BIOPEP_UWM`, `RCSB/UniProt`).

---

## ⚡ Full-Stack Peptide Capabilities at a Glance

| Discovery Pillar | What PepPilot Can Do Out of the Box | Core Models, Software & Backends |
| :--- | :--- | :--- |
| **🧪 1. Non-Canonical & Crosslinked Chemistry** | Lossless bidirectional **`BILN ↔ HELM v2`** compilation, reverse cyclic SMILES graph decomposition, physiological pH 7.4 microstate ionization, and bRo5 permeability / protease-cleavage profiling across **head-to-tail lactams**, **disulfides**, **side-chain lactams**, **internal-Cys lariat thioethers (`clac-...@thioether(1,k)`)**, **RCM hydrocarbon staples (`S5/R5/R8/S8`, `E/Z`)**, **`DCA/BTA/HFB/DFB` Cys staples**, **$\beta$-AAs & peptoids**, and **`TBMB / TATA / DBMB` 3-arm bicycles** (+ 8 charge-conserved provisional AMBER/RESP bundles). | `RDKit`, `pyPept` (322-monomer library), `parameter_bundles`, `cyclicpeptide` graph decomposer |
| **🧬 2. Macromolecule & Peptide Folding + Energy** | Fold target proteins, minibinders, or long peptides via **Local AlphaFold2 (ColabFold)**, **Boltz-2**, **ESMFold**, **OmegaFold**, and **MMseqs2 MSA**; refine cyclic conformations with **RDKit `ETKDGv3`** and two-stage implicit-solvent **`GFN2-xTB` (`ALPB`)** QM; evaluate stability via local **OpenMM AMBER14** relaxation & **EvoEF2**. | `AlphaFold2 (ColabFold)`, `Boltz-2`, `ESMFold`, `OmegaFold`, `MMseqs2`, `GFN2-xTB`, `OpenMM`, `EvoEF2` |
| **🔬 3. Target Pockets, De Novo & 3D Docking** | Fetch RCSB PDB / UniProt entries, parse chains, identify ligand-adjacent or residue-centered binding sites, detect pockets via **`P2Rank`**, run **`DiffDock`** blind screening & **`AutoDock Vina`** refinement, generate **`BoltzGen` / `Rosetta GenKIC` / `BindCraft`** binder specs, and run native 128-pose **3D lariat/thioether pocket optimization** with **`ProLIF`** contact recall. | `RCSB/UniProt`, `BioPython`, `P2Rank`, `DiffDock`, `AutoDock Vina`, `BoltzGen`, `Rosetta GenKIC`, `BindCraft`, `ProLIF` |
| **💊 4. Linker, Warhead & Peptidomimetic Cheminformatics** | Profile non-natural monomer building blocks, covalent linkers/warheads, and macrocycle SMILES via **RDKit Ro5 / Veber / bRo5 / QED**, **Morgan/MACCS Tanimoto** similarity, **SMARTS** substructure search, **PAINS / ADMET** screening, 3D conformers, and protein-ligand heavy-atom contact profiling. | `RDKit` (`Descriptors`, `QED`, `PAINS`, `Morgan/MACCS`, `SMARTS`, `ETKDGv3`) |
| **📈 5. ESM-2 Epistasis, Developability & SAR Opt** | Score single/multi-mutant **ESM-2** masked-marginal epistasis, residue contacts & embeddings; predict solubility (**NetSolP**), $T_m$ (**PPTStab**, **DeepTP**), optimal pH (**EpHod**), and function (**SaProt**); optimize leads with anchor-locked **censoring-aware (`<`/`>`) GP**, **MCTS**, and 980-precedent **Fmoc-SPPS** synthesis planning. | Meta `ESM-2`, `NetSolP`, `PPTStab`, `DeepTP`, `EpHod`, `SaProt`, Censored GP, UCT-MCTS, `CPMP`, `PepINVENT` |
| **🛡️ 6. Fail-Closed Physics Gates & Lab Memory** | Gate every candidate across **5 independent physics validators** (chirality & crosslink graph → 3D bond/trans-amide $\omega$ → pocket clash & contacts → MD topology/FF/disulfide preflight → multi-replica Chodera-equilibrated MD stability), track claims via **anytime-valid Tobit sequential $e$-values**, and persist **4-layer causal memory** with **ATMS rollback** of contaminated rounds. | 5-Stage Validator Suite, `EpistemicEngine`, `CausalFourLayerMemory`, MCP `2025-11-25` |

---

## ⚛️ 14 Atomistic Folding, QM, Docking & MD Engines

Every physical engine in `src/peppilot/engines/` (`peppilot catalog`) enforces strict chemical identity—coordinates proposed by diffusion or docking models are always projected and checked against the authoritative stereochemical and covalent-crosslink graph:

| Pipeline Stage | Engine Name | Scientific Backend | Key Capability & Enforced Physical Invariant |
| :--- | :--- | :--- | :--- |
| **1. Covalent Topology** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | Authoritative atomistic graph, terminal caps (`Ac`/`NH2`), pH microstate charges (`+1` sulfonium anchors), C$\alpha$ chirality & `TBMB`/`TATA`/disulfide crosslinks |
| **2. 3D Folding & Conformers** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit `ETKDGv3`**<br/>**Boltz-2** | Macrocycle distance-geometry sampling + Boltz-2 diffusion 3D structure prediction projected back onto the verified covalent topology |
| **3. Quantum Opt & Clustering** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | Two-stage (`normal` → `tight`) implicit-solvent semiempirical QM relaxation, checkpoint restart & farthest-point RMSD clustering |
| **4. Receptor & Pocket Audit** | `prepare_receptor`<br/>`detect_pockets` | **BioPython**<br/>**P2Rank** | Chain & explicit-cofactor retention audit, missing-loop inventory, and binding-cavity centroid hypotheses |
| **5. Global & Local Docking** | `diffdock_screen`<br/>`vina_refine` | **DiffDock**<br/>**AutoDock Vina** | Global blind diffusion docking across detected pockets followed by local score-only / refined pose evaluation |
| **6. RESP Force Field & Relaxation** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** | Multi-conformer RESP parameter bundle (`MSU/NMU/CMU/TMB`), explicit `SD–CM` covalent bond assembly, and restrained OpenMM complex minimization |
| **7. Permeability & Production MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(admission-gated)* | **CPMP**<br/>**OpenMM (CUDA/CPU)** | Cyclic peptide passive permeability (`PAMPA`/`Caco-2`/`MDCK`/`RRCK`) + 3-replica segmented restartable NPT MD stability trajectories |

---

## 🧩 34 Plug-and-Play Peptide Skills (3-Tier Ecosystem)

PepPilot ships **34 unified `SKILL.md` modules** (`24` executable Heavy-CLI skills + `10` community design SOPs), identically bundled in both source checkouts and standalone wheels:

### 🟢 Tier 1 — 19 Native Executable Engines & Bridge Suites (`skills/native/`)

| Skill ID | Core Implementation | Real Local / Configured Computation |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) | 3-arm `TBMB/TATA/DBMB` AMBER RESP force-field sealing, pocket QC, `DiffDock/Vina` & `OpenMM` MD orchestration |
| **`crosslinked-peptide-structure`** | [`engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) | Crosslinked covalent topology + `RDKit ETKDGv3` conformer ensemble, chirality gates & `Boltz-2 / GFN2-xTB` pipelines |
| **`pocket-macrocycle-docking`** | [`design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) | 3D explicit-H thioether & internal-Cys lariat builder (`L/D`, `N-Me`, pH 7.4) + 128-pose clash clearing & `ProLIF` refinement |
| **`biln-helm-compiler`** | [`chemistry/notation.py`](src/peppilot/chemistry/notation.py) *(× [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept))* | Deterministic `BILN ↔ HELM v2` compiler (`L/D`, `N-Me`, 8 medicinal NNAAs, lariats, 3-arm bicycles) → RDKit graph & bRo5 |
| **`protein-folding-and-energy`** *(New)* | [`protein/__init__.py`](src/peppilot/protein/__init__.py) | Local **AlphaFold2 (ColabFold)**, **ESMFold**, **OmegaFold**, **MMseqs2 MSA**, local **OpenMM AMBER14** relaxation/energy & **EvoEF2** |
| **`protein-developability-predictors`** *(New)* | [`protein/__init__.py`](src/peppilot/protein/__init__.py) | **ESM-2** mutation/epistasis matrix, contacts & embeddings + **NetSolP**, **PPTStab ($T_m$)**, **DeepTP**, **EpHod (pH)** & **SaProt** |
| **`pdb-binding-site-analyzer`** *(New)* | [`protein/__init__.py`](src/peppilot/protein/__init__.py) | **RCSB PDB** / **UniProt** sequence & structure fetch, chain parsing, FASTA extraction & ligand/anchor binding-site geometry |
| **`peptidomimetic-cheminformatics`** *(New)* | [`chemistry/small_molecule.py`](src/peppilot/chemistry/small_molecule.py) | RDKit **Ro5/Veber/bRo5/QED**, **Morgan/MACCS Tanimoto**, **SMARTS** warhead matching, 3D conformers, **PAINS/ADMET** & protein-ligand contacts |
| **`four-stage-physics-validator`** | [`validators/suite.py`](src/peppilot/validators/suite.py) | Independent checks for chirality/crosslinks, 3D bond strain & trans-amide ($\omega$), pocket clash/contacts & multi-replica MD |
| **`pareto-lead-optimization`** | [`design/generators.py`](src/peppilot/design/generators.py) | Crosslink-anchor-locked analog enumeration + censoring-aware (`<`/`>`) heteroscedastic GP ranking *(pseudo-target shift & variance inflation)* |
| **`esm2-local-scorer`** | [`esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) | Local GPU/CPU Meta `ESM-2` pseudo-log-likelihood ($\Delta\text{LL}$) zero-shot peptide mutation scoring |
| **`peptide-biophysics-gate`** | [`peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) | Zero-dependency CPU net charge, Eisenberg hydrophobic moment, trypsin/chymotrypsin cleavage & hemolysis pre-screening |
| **`cyclicpeptide-graph-analyzer`** | [`ecosystem.py`](src/peppilot/ecosystem.py) *(× [`dfwlab/cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide))* | Reverse cyclic/branched SMILES → residue boundaries, `N`-methyl count, CIP stereocenters & macrocycle ring-size graph |
| **`public-peptide-db-retriever`** | [`datasets/hub.py`](src/peppilot/datasets/hub.py) | Assay- & censoring-guarded SAR retrieval across `CycPeptMPDB` (`PEPPILOT_CYCPEPTMPDB_CSV`), `DBAASP` (`PEPPILOT_DBAASP_DIR`), and live `ChEMBL` |
| **`macrocycle-chameleonicity`** *(New)* | [`chemistry/chameleonicity.py`](src/peppilot/chemistry/chameleonicity.py) | Dual-solvent (water vs CHCl3/hexane) `rdFreeSASA` 3D-PSA, paired IMHB switching & optional dual-pool `GFN2-xTB ALPB` solvation |
| **`propedia-family-split`** *(New)* | [`datasets/propedia_split.py`](src/peppilot/datasets/propedia_split.py) | Pinned Propedia 2026 v15 7-channel connected-component family-disjoint split, leakage audit & Parquet export (`[propedia]` + MMseqs2) |
| **`peptide-lcms-qc`** *(New)* | [`chemistry/lcms_qc.py`](src/peppilot/chemistry/lcms_qc.py) | Charge-aware exact mass, isotope centroids, positive LC-MS/MS evidence and ambiguity audit (`[lcms]`) |
| **`md-trajectory-persistence-viewer`** *(New)* | [`engines/md_trajectory_viewer.py`](src/peppilot/engines/md_trajectory_viewer.py) | Pure-CPU Kabsch SVD pose/contact persistence kernel (LE/BE `.dcd`, measured-observable gating) + self-contained offline Mol\* 5.13.0 HTML viewer |
| **`peptide-stability-kinetics`** *(New)* | [`chemistry/proteolysis_degradation.py`](src/peppilot/chemistry/proteolysis_degradation.py) | Pure-stdlib GI (SGF/SIF) & serum protease cleavage shielding + aspartimide/deamidation/DKP/oxidation kinetics audit |

### 🔵 Tier 2 — 5 Open-Source Ecosystem Protocol Adapters (`skills/adapters/`)

| Adapter ID | Upstream Ecosystem | What It Generates / Executes |
| :--- | :--- | :--- |
| **`boltzgen-macrocycle-adapter`** | MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) | Target hotspot-conditioned cyclic, disulfide & TBMB bicyclic `BoltzGen` YAML specs verified against RDKit topology |
| **`rosetta-bindcraft-adapter`** | `Rosetta GenKIC` & [`BindCraft`](https://github.com/martinpacesa/BindCraft) | RosettaScripts `GenKIC` / `PeptideCyclizeMover` closure XMLs and `BindCraft` cyclic-peptide binder configs |
| **`pepinvent-chuckles-adapter`** | AstraZeneca [`PepINVENT`](https://github.com/MolecularAI/PepINVENT) | Queries 322 `pyPept` monomers and formats masked slots (`?`) into `PepINVENT` CHUCKLES strings & RL specs |
| **`spps-synthesis-rag-adapter`** | MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent) | Fmoc-SPPS difficult-coupling, cleavage & cyclization route diagnosis + retrieval over 980 experimental literature precedents |
| **`mcts-heuristic-explorer`** | MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp) + PepPilot Physics MCTS | **6-mode Physics-Rollout PUCT/UCB1 MCTS** (`heuristic`, `rdkit_3d` + IMHB, `pocket_docking`, `cpmp`, `gp_surrogate`, `hybrid`) with virtual-loss batched parallelism & anchor locking |

### 🟣 Tier 3 — 10 Community Structural Design SOPs (`skills/community/adaptyvbio/`)

Integrates 10 MIT protocols from [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills): `protein-qc`, `binder-design`, `boltzgen`, `bindcraft`, `chai`, `ligandmpnn`, `proteinmpnn`, `rfdiffusion`, `ipsae`, and `cell-free-expression`.

> **Transparent Monomer Coverage**: The bundled `322`-monomer `pyPept` library supports catalog search and `PepINVENT` CHUCKLES masking, while full native RDKit atomistic compilation and pH microstate charge calculation cover all `20` canonical L/D amino acids, all backbone `N`-methyl variants (`meX`/`medX`), `23` medicinal & specialty non-canonical monomers (`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`, RCM olefins `S5/R5/R8/S8`, $\beta$-AAs `bAla/b3h*`, and peptoids `Sar/Nphe/Nleu/Nlys/Nglu/Nspe`), and `9` covalent cyclization/crosslinking chemistries (including `TBMB/TATA/DBMB`, `RCM E/Z`, `DCA`, `BTA` thioacetal, `HFB`/`DFB` perfluoroaryls, and `clac-@thioether`). Note: explicit RCM `E/Z` stereochemistry round-trips authoritatively via `canonical_helm` (HELM v2 Section-4 JSON).

---

## 🛠️ Complete MCP Tool Suite (29 Agent Tools)

All capabilities are exposed over pure-stdlib **MCP `2025-11-25`** (`peppilot-mcp`) for **OpenAI Codex CLI**, **Claude Code**, and **`PepPilotAgent`**:

| Capability Domain | MCP Tools (`peppilot_*`) |
| :--- | :--- |
| **🧪 Forward, Reverse & Small-Molecule Chemistry** | `peppilot_compile_notation` · `peppilot_reverse_decompose_smiles` · `peppilot_score_developability` · `peppilot_small_molecule_chem` |
| **🧬 Target PDB, Folding, Energy & Developability** | `peppilot_assess_target_pdb` · `peppilot_pdb_binding_site` · `peppilot_protein_fold_energy` · `peppilot_protein_properties` |
| **🔬 3D Macrocycle Design, Docking & Adapters** | `peppilot_prepare_boltzgen_spec` · `peppilot_build_pocket_macrocycle` · `peppilot_ecosystem_bridge` |
| **📈 SAR Optimization & Synthesis Planning** | `peppilot_enumerate_modifications` · `peppilot_propose_pareto_batch` · `peppilot_mcts_optimize` · `peppilot_synthesis_plan` |
| **🗄️ 12-DB Public Peptide Retrieval** | `peppilot_list_public_dbs` · `peppilot_query_public_db` |
| **🛡️ 4-Stage Physics Gates & Controlled Jobs** | `peppilot_validate_stage` · `peppilot_catalog_domain_tools` · `peppilot_job_profiles` · `peppilot_job_submit` · `peppilot_job_manage` |
| **🧩 Plug-and-Play Skills & Lab Memory** | `peppilot_search_skills` · `peppilot_read_skill` · `peppilot_run_skill` · `peppilot_epistemic_claim` · `peppilot_causal_memory` · `peppilot_fork_audit` · `peppilot_backtrack_lineage` |

---

## 🗄️ 12 Harmonized Public Peptide Databases & Benchmarks

`peppilot_list_public_dbs` enforces assay-pooling, unit-conversion, and split-leakage contracts across **12 public peptide resources** (`peppilot_query_public_db` provides unified live retrieval for `CycPeptMPDB` via `PEPPILOT_CYCPEPTMPDB_CSV`, `DBAASP` via `PEPPILOT_DBAASP_DIR`, and live `ChEMBL` bioactivities; unmounted local databases return explicit `status="unmounted"` with `0` hits by default):

| Database | Scale & Modality | Primary Endpoints | Enforced Scientific Guard |
| :--- | :--- | :--- | :--- |
| **`CycPeptMPDB`** | **8,466** N-Me / cyclic / depsipeptides | `PAMPA`, `Caco-2`, `MDCK`, `RRCK` | Never pool passive `PAMPA` with efflux-affected `Caco-2`/`MDCK` without stratification |
| **`DBAASP v3`** | **22,000+** linear, cyclic, D-AA & disulfide AMPs | `MIC`, `MBC`, `HC50` (Hemolysis) | Exact MW conversion ($\mu\text{g/mL}\to\mu\text{M}$); cellular MIC $\neq$ target $K_d$ |
| **`GRAMPA`** | **51,345** peptide–bacterium pairs | $\log_{10}(\text{MIC }\mu\text{M})$ | Cross-DB & cross-species negative-transfer scoping |
| **`ChEMBL_Peptide`** | **45,000+** therapeutic peptide bioactivities | $K_d$, $K_i$, $IC_{50}$, $EC_{50}$ | Live REST retrieval preserving `<` / `>` censoring bounds |
| **`PepBDB` · `Propedia v2.3` · `BioLiP2`** | **13k–40k+** 3D protein–peptide complexes | 3D Contacts, $\Delta\text{SASA}$, $K_d/K_i$ | Cluster/family-disjoint split checker (`peppilot.jobs.data.check_split`) prevents homolog leakage |
| **`BDB` (Biopanning DB)** | **3,200+** phage/mRNA display libraries | Panning Enrichment / NGS Reads | Tagged `E4_screening_enrichment`—never pooled as equilibrium $K_d$ (`E5`) |
| **`CyclicPepedia` · `THPdb2` · `BIOPEP` · `RCSB/UniProt`** | **1.2k–220k+** clinical & crystal records | PK Half-Life, Missing Loops | Preserves uncertain endpoints (`?`, `<`, `>`) without silent coercion |

---

## 📊 Closed-Loop Benchmark Evaluation

We evaluated **4 swappable LLM backbones** (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash`) on the **2 publicly released thioether (`C–S–C`) macrocycle tasks** in [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) (`O60885` BRD4 pocket & `P01584` IL-1$\beta$ shallow PPI interface) using AnewLabs' **unmodified official `tests/runtime/scorer.py::measure` offline static scorer** (`0–40` points; zero-dependency audit script: `python examples/recompute_ablation_table.py`).

<p align="center">
  <img src="docs/assets/peppilot_ablation_chart.svg" alt="PepPilot Multi-Model & Per-Target Ablation on Public AnewDesignBench Tasks" width="98%" />
</p>

| Swappable LLM Backbone | `Arm 1`: Bare Centroid<br/>*(No Pose Opt)* | `Arm 2`: 1-Shot +<br/>**Same 3D Pose Opt** | `Arm 3`: Best-of-4 +<br/>**Same 3D Pose Opt** *(4 builds/task)* | **`Arm 4`: `PepPilot` Closed-Loop Agent (/ 40)**<br/>*(BRD4 [builds] · IL-1$\beta$ [builds] · Contact Recall)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(Official)* | `0.00` | `10.67` *(`13.33` / `8.00`)* | `10.67` *(`13.33` / `8.00`)* | **`18.00`** *(BRD4 **`20.00`** [30b] · IL-1$\beta$ **`16.00`** [40b, Cys7 lariat] · **45.0%**)* |
| **`GLM-5.4`** *(Volcengine Ark)* | `0.00` | `10.33` *(`10.00` / `10.67`)* | `8.33` *(`16.67` / `0.00`)* | **`15.00`** *(BRD4 `16.67` [48b, Cys7 lariat] · IL-1$\beta$ `13.33` [32b] · **37.5%**)* |
| **`Kimi-K3.1-Pro`** *(Volcengine Ark)* | `0.00` | `12.00` *(`13.33` / `10.67`)* | `10.33` *(`20.00` / `0.67`)* | **`13.00`** *(BRD4 **`20.00`** [25b] · IL-1$\beta$ `6.00`* [19b, `-10` clash] · **45.0%**)* |
| **`DeepSeek-V4.1-Flash`** *(Ark)* | `0.00` | `14.33` *(`23.33` / `5.33`)* | `10.00` *(`16.67` / `3.33`)* | **`12.67`** *(BRD4 `16.67` [39b] · IL-1$\beta$ `8.67`* [42b, `-10` clash] · **44.2%**)* |
| **8-Pair Equal-Weight Mean** | **`0.00`** | **`11.83 / 40.0`** | **`9.83 / 40.0`** *(32 builds)* | **`14.67 / 40.0`** *(275 builds · **5W-3T-0L** vs Arm 3; **6W-0T-2L** vs Arm 2)* |

> **Scientific Findings & Scope Boundaries**:
> - **Where Feedback Matters Most**: On the regular BRD4 pocket (`O60885`), `Best-of-4` already scores `16.67` (`PepPilot`: `18.33`, `+1.67`). On the shallow IL-1$\beta$ PPI interface (`P01584`), unguided sampling collapses to `3.00`, whereas closed-loop missing-contact diagnostics lift mean score to `11.00` (`+8.00`, `4W-0T-0L`—**82.8% of total score gain**). All 16 selected `clac-...@thioether(1,k)` leads round-trip losslessly through `peppilot_compile_notation`.
> - **Compute Budget & Leaderboard Gap**: `Arm 4` executed `275` total 3D builds vs `32` in `Arm 3` (~8.6× evaluations; post-hoc first-4-build local proxy means: `14.33` vs `12.00`) within a prompt-documented `D`-AA/lariat grammar. Furthermore, AnewDesignBench's full 10-task pass threshold (`>= 85/100`) adds `60` cloud `AnewMD` 10 ns MD points on top of `40` static points—motivating strictly budget-matched multi-target evaluations and GPU `Boltz-2 + OpenMM` induced-fit refinement (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## 🚀 Quick Start

For linear peptides and simple head-to-tail rings, [enumerate single-residue edits and compare GP descriptors](docs/peptide/single-edit.md). Use `scan_mode="single_edit"` to list substitutions, L-to-D inversions, N-methylations or registered noncanonical replacements. Ranking with `residue_pairs` or `morgan3` requires comparable measurements.

For simple head-to-tail rings, try the opt-in [single N-methylation scan and site ranking](docs/peptide/cyclic-nme.md). Ranking requires comparable experimental history.

Both wheel (`pip install .`) and editable (`pip install -e .`) installs bundle all **32 skills** and **14 engine contracts**; offline chemistry and 3D conformer validation require **zero API keys**:

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. Run the 10-second end-to-end 3D pipeline (TBMB bicycle -> Censored GP -> 3D Lariat Conformer Gate)
python examples/quickstart_pipeline.py

# 2. Compile non-canonical macrocycles & 3-arm bicycles, run MCTS, and plan Fmoc-SPPS synthesis
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --pH 7.4 --developability
peppilot compile "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --pH 7.4 --developability
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 3. Inspect all 14 atomistic engines, 34 skills, and 12 public peptide databases
peppilot doctor
peppilot catalog
peppilot dbs
```

### 🤖 Run as an Autonomous Agent with Any Local or Cloud LLM

```bash
# Local on-premise vLLM / Ollama (100% private, zero silent cloud fallback unless --allow-cloud-fallback is passed)
peppilot agent "Compile ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8), run depth-3 MCTS optimization, and plan Fmoc-SPPS synthesis" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# Cloud reasoning models (DeepSeek Official / Volcengine Ark / OpenAI-compatible)
peppilot agent "Query live ChEMBL bioactivities for cyclosporin analogs and decompose top cyclic SMILES" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# Mount all 29 MCP tools & 34 skills directly into OpenAI Codex CLI or Claude Code
peppilot mcp --install-codex
codex
```

---

## 🗺️ Open Research Tracks & Collaboration (Phase 1 / Phase 2 Roadmap)

We welcome computational chemists, structural biologists, ML researchers, and wet-lab peptide scientists to co-build **PepPilot**! To stay scientifically honest about what is solved versus what remains open on the therapeutic peptide frontier, tracks follow a **Phase 1 ✅ / Phase 2 🔵 Milestone model** (**substantial merged contributions across Phase 1 or Phase 2 are eligible for co-authorship on the upcoming PepPilot technical report** — see [`CONTRIBUTING.md`](CONTRIBUTING.md)):

| Track | Research Topic | Stack / Hardware | Phase 1 Status | Phase 2 / Frontier Objective | Issue / PR |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **#1** | **GPU Induced-Fit Co-Folding (`Boltz-2`/`Chai-1`) & 10 ns OpenMM MD Loop** | GPU · Structural Bio | ✅ Phase 1 ([PR #24](https://github.com/YuyangSunshine/PepPilot/pull/24) `@zhao030709`) | 🔵 Couple `Boltz-2`/`Chai-1` co-folding + 10-target 10 ns `md_stability/1.0` PASS + Skill/MCP | [Issue #6](https://github.com/YuyangSunshine/PepPilot/issues/6) |
| **#2** | **Physics-Rollout & Pareto-EHVI Multi-Objective MCTS Optimizer** | CPU/GPU · Search | ✅ Phase 1 & 2 ([PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5) & [PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30) `@yisuanwang`) | ✅ Exact Pareto-HV/EHVI MCTS (binding × chameleonic 3D-PSA × SPPS) landed | [PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30) |
| **#3** | **Stapled (`RCM E/Z`), Thioacetals, Perfluoroaryls, $\beta$-AA, Peptoids & Lactam/CuAAC Bridges** | CPU · Chemistry | ✅ Phase 1 & 2 ([PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4) & [PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29) `@yisuanwang`) | ✅ `RCM E/Z`, 12 $\beta$-AAs, 15 peptoids, lactam & CuAAC bridges landed *(QM promotion → #7)* | [PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29) |
| **#4** | **New `Tier 1` Native Peptide Skills & Family-Disjoint Dataset Builders** | CPU · Good First Issue | ✅ Propedia ([PR #21](https://github.com/YuyangSunshine/PepPilot/pull/21) `@AnasBedr`) | 🔵 `CycPeptMPDB`/`DBAASP`/`GRAMPA`/`PepBDB` builders + anti-giant-component graph-cut splits | [Issue #7](https://github.com/YuyangSunshine/PepPilot/issues/7) |
| **#5** | **`PepPilot-Reasoner` Trajectory Distillation (SFT / GRPO on Physics Traces)** | GPU · LLM / RL | 🟢 Open | Verified `journal.jsonl` physics-revision distillation into 8B–32B open-weight reasoners | [Issue #8](https://github.com/YuyangSunshine/PepPilot/issues/8) |
| **#6** | **Macrocycle Chameleonicity & Dual-Solvent 3D-PSA Permeability Engine** | CPU · Chemistry | ✅ Phase 1 ([PR #17](https://github.com/YuyangSunshine/PepPilot/pull/17) `@Linmj-Judy`) | 🔵 `ALPB` geometry opt, explicit water/CHCl3 MD flip kinetics (ΔG<sup>‡</sup>), pH/pKa microstates & BILN CLI | [Issue #9](https://github.com/YuyangSunshine/PepPilot/issues/9) |
| **#7** | **`OpenFF` (Sage / Interchange) & Multi-Conformer QM/RESP Sign-Off Pipeline** | CPU/HPC · Force Fields | ✅ Phase 1 ([PR #23](https://github.com/YuyangSunshine/PepPilot/pull/23) `@zhao030709`) | 🔵 Sign off remaining 7/8 PR #4 bundles, QM−MM residual `.frcmod` fitting & Skill/MCP wrapper | [Issue #10](https://github.com/YuyangSunshine/PepPilot/issues/10) |
| **#8** | **`CycPepBenchmark` & `CycPepNet` Matched-Budget Evaluation Adapters** | CPU · Good First Issue | 🟢 Open *(see [PR #20](https://github.com/YuyangSunshine/PepPilot/pull/20) `@JingxZ011`)* | Equal-budget multi-task benchmarks + breaking `43.4%` cross-scaffold transfer via 3D/PLM kernels | [Issue #11](https://github.com/YuyangSunshine/PepPilot/issues/11) |
| **#9** | **Full-Atom Flow Matching & Diffusion Adapters (`PepFlow` / `PepGLAD` / `CycDiff-DPO`)** | CPU/GPU · GenAI | 🟢 Open | Tier-2 adapters gated by PepPilot's 5-stage physics validator | [Issue #12](https://github.com/YuyangSunshine/PepPilot/issues/12) |
| **#10** | **Peptide-Drug Conjugate (PDC) & Covalent Warhead Linker Design Engine** | CPU · MedChem | 🟢 Open | Cleavable/non-cleavable linkers (`Val-Cit-PAB`, Maleimide–Cys, CuAAC) + payload conjugation | [Issue #13](https://github.com/YuyangSunshine/PepPilot/issues/13) |
| **#11** | **MHC-II Immunogenicity & Quantitative Hemolysis (HC<sub>50</sub>) Safety Gate** | CPU/GPU · Safety | 🟢 Open | HLA presentation risk + family-disjoint `DBAASP v3` HC<sub>50</sub> calibration | [Issue #14](https://github.com/YuyangSunshine/PepPilot/issues/14) |
| **#12** | **SPPS Analytical Loop: LC-MS / MS2 Synthesis Product & Byproduct QC Skill** | CPU · Good First Issue | ✅ Phase 1 & 2a ([PR #22](https://github.com/YuyangSunshine/PepPilot/pull/22) & [PR #32](https://github.com/YuyangSunshine/PepPilot/pull/32) `@AnasBedr`) | 🔵 Cyclic MS2 ring-opening fragments & `mzML` loader *(SPPS impurity & dimer degeneracy landed)* · 📚 [Long *JASMS* '26](https://doi.org/10.1021/jasms.6c00023), [CycloBranch 2 *Anal. Chem.* '20](https://doi.org/10.1021/acs.analchem.0c00170) | [Issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15) |
| **#13** | **GI (SGF/SIF) & Serum Proteolytic + Chemical Degradation Kinetics** | CPU · Wet-Lab / ADME | ✅ Phase 1 ([PR #33](https://github.com/YuyangSunshine/PepPilot/pull/33) `@chenyangsu`) | 🔵 3D SASA proteolytic shielding, ML-calibrated t<sub>1/2</sub> & renal/albumin clearance · 📚 [Kremsmayr *J. Med. Chem.* '22](https://doi.org/10.1021/acs.jmedchem.2c00094), [Nielsen *Chem. Rev.* '17](https://doi.org/10.1021/acs.chemrev.6b00838) | [Issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25) |
| **#14** | **🆕 Active Efflux (P-gp / BCRP) & Endosomal Escape Intracellular Delivery Gate** | CPU/ML · ADME | 🟢 Open | Caco-2 / MDCK-MDR1 efflux ratio (ER) + cytosolic endosomal escape beyond PAMPA · 📚 [Dougherty & Pei *Chem. Rev.* '19](https://doi.org/10.1021/acs.chemrev.9b00008), [CycPeptMPDB *JCIM* '23](https://doi.org/10.1021/acs.jcim.2c01573) | [Issue #26](https://github.com/YuyangSunshine/PepPilot/issues/26) |
| **#15** | **🆕 Macrocyclization Kinetics & SPPS Synthetic Yield / Oligomerization Predictor** | CPU · Chemistry | 🟢 Open | Pre-organization effective molarity + ring strain ΔE<sub>strain</sub> vs. dimerization risk · 📚 [White & Yudin *Nat. Chem.* '11](https://doi.org/10.1038/nchem.1062), [Martí-Centelles *Chem. Rev.* '15](https://doi.org/10.1021/acs.chemrev.500055) | [Issue #27](https://github.com/YuyangSunshine/PepPilot/issues/27) |
| **#16** | **🆕 Non-Canonical Co-Folding Chirality & Strain Fidelity Audit Benchmark** | CPU/GPU · Benchmarks | 🟢 Open | Audit `Boltz-2`/`Chai-1`/`AF3` L/D inversions & crosslink strain + repair gate · 📚 [PoseBusters *Chem. Sci.* '24](https://doi.org/10.1039/D3SC04185A), [Boltz-2 '25](https://doi.org/10.1101/2025.06.14.659707), [AF3 *Nature* '24](https://doi.org/10.1038/s41586-024-07487-w) | [Issue #28](https://github.com/YuyangSunshine/PepPilot/issues/28) |

> **🔌 Drop-In Extensibility**: Add a new native skill in `skills/native/<name>/` (`SKILL.md` + `scripts/run.py`), register new monomers/crosslinkers in `src/peppilot/chemistry/notation.py`, or plug in custom GPU predictors via `SubprocessWorldModelAdapter`. Browse all open tracks on [GitHub Issues](https://github.com/YuyangSunshine/PepPilot/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch-track).

---

## ✨ Star History

<a href="https://www.star-history.com/#YuyangSunshine/PepPilot&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=YuyangSunshine/PepPilot&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=YuyangSunshine/PepPilot&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=YuyangSunshine/PepPilot&type=Date" width="100%" />
 </picture>
</a>

---

## 📝 Citing

If you find **PepPilot** useful in your research, please consider citing this repository (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{peppilot2026,
  title   = {PepPilot: Autonomous Scientific Agent for Macrocyclic, Lariat & Crosslinked Bicyclic Peptide Design},
  author  = {PepPilot Contributors},
  year    = {2026},
  version = {0.3.2},
  url     = {https://github.com/YuyangSunshine/PepPilot},
  license = {MIT}
}
```

---

## 👥 Community Contributors

Thank you to everyone contributing code, chemistry benchmarks, and physics protocols to **PepPilot**!

<a href="https://github.com/YuyangSunshine/PepPilot/graphs/contributors">
  <img src="docs/assets/contributors.svg" alt="PepPilot Community Contributors" />
</a>

<sub>Auto-generated from the GitHub <a href="https://github.com/YuyangSunshine/PepPilot/graphs/contributors">contributors graph</a> by <code>scripts/update_contributors.py</code>.</sub>

---

## 📄 License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for full terms.

Third-party open-source attributions and upstream dataset/protocol notices (including `Boehringer-Ingelheim/pyPept`, `dfwlab/cyclicpeptide`, `adaptyvbio/protein-design-skills`, `MolecularAI/PepINVENT`, `ndharms/peptide-agent`, `HannesStark/boltzgen`, `martinpacesa/BindCraft`, `MSDLLCpapers/PepThink-R1`, `houxuc-rgb/AgentPeptide`, `MacromNex`, `matsunagalab/mdclaw`, and `Mol* Viewer`) are documented in [`NOTICE`](NOTICE).

---

<p align="center">
  <sub><strong>PepPilot</strong> · Physics-gated autonomous scientific agent for peptide design · <a href="README_zh.md">简体中文</a> · <a href="CONTRIBUTING.md">Contributing</a> · <a href="LICENSE">MIT License</a></sub>
</p>
