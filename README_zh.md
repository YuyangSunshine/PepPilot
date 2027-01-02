<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="150" />

# 🧬 PepPilot（多肽领航员）

### **面向大环肽、套索肽与交联双环肽设计的物理门控自主科学智能体**

*贯通**生物大分子**（AlphaFold2、Boltz-2、ESMFold、ESM-2、靶点 PDB 口袋）与**小分子药物化学**（RDKit、SMARTS 弹头、bRo5/PAINS、GFN2-xTB、OpenMM MD）的物理门控闭环多肽智能体——支持自由切换任意本地或云端大模型。*

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/版本-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#-快速上手)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP_工具总线-29_个多肽工具-059669.svg)](#-29-个-mcp-智能体工具全景)
[![Atomistic Engines](https://img.shields.io/badge/原子级引擎-14_套物理与折叠流水线-D97706.svg)](#%EF%B8%8F-14-大原子级折叠量化对接与分子动力学引擎)
[![Skills](https://img.shields.io/badge/多肽技能库-34_个统一标准模块-7C3AED.svg)](#-34-个可插拔多肽技能库三级生态矩阵)

[**🇺🇸 English (`README.md`)**](README.md) · [**📢 最新动态**](#-最新动态-latest-news) · [**⚡ 全栈能力**](#-全栈多肽发现能力一览) · [**⚛️ 14 大物理引擎**](#%EF%B8%8F-14-大原子级折叠量化对接与分子动力学引擎) · [**🧩 34 个技能库**](#-34-个可插拔多肽技能库三级生态矩阵) · [**🗄️ 12 大数据库**](#%EF%B8%8F-12-大公开多肽数据库与基准对接) · [**📊 闭环评测**](#-闭环基准评测与消融分析) · [**🗺️ 开放科研课题**](#%EF%B8%8F-开放科研课题与共建计划) · [**🚀 快速上手**](#-快速上手)

</div>

---

## 📢 最新动态 (Latest News)

- **`[2027-01]`** 🔥 **4 项 Phase 2 与前沿新课题 PR 正式合入（升级至 `34` 个统一技能 / `24` 个可执行重技能 / `7` 位社区贡献者）**：
  - **课题 #3 Phase 2**（[PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29)）与 **课题 #2 Phase 2：多目标 Pareto-Hypervolume (EHVI) MCTS**（[PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30)），贡献者 [`@yisuanwang`](https://github.com/yisuanwang) — 打通端到端 `RCM E/Z` 构型、12 种 $\beta$-AA、15 种拟肽、内酰胺与 CuAAC 点击桥，并将 MCTS 升级为联合寻优结合 × 变色龙透膜 × SPPS 可行性的精确 Pareto-EHVI 引擎。
  - **课题 #12 Phase 2：电荷约束 SPPS 杂质假设与单环/二聚体同 $m/z$ 简并实测审计**（[PR #32](https://github.com/YuyangSunshine/PepPilot/pull/32)），贡献者 [`@AnasBedr`](https://github.com/AnasBedr)。
  - **课题 #13 Phase 1：胃肠道（SGF/SIF）与血清蛋白酶水解 + 化学降解动力学引擎（`peptide-stability-kinetics`）**（[PR #33](https://github.com/YuyangSunshine/PepPilot/pull/33)），欢迎第 7 位新贡献者 [`@chenyangsu`](https://github.com/chenyangsu) — 纯标准库实现，经 Kremsmayr 2022（SIF `8/9` top-1 / `9/9` top-2）与 253/261 条 PLifePred 家族防泄漏审计。
- **`[2026-12]`** 🚀 **一次性合入 5 项硬核物理、量化、GPU MD 与质谱 PR（升级至 `33` 个统一技能 / `23` 个可执行重技能 / `5` 大独立物理验证器）+ 课题体系升级 Phase 1 / Phase 2 分期视图与 4 大全新前沿课题（#13–#16）**：
  - **MD 拓扑/力场预检、21 条 Guardrail 与 Chodera 自动平衡验证器（`md_topology_preflight/1.0`）**（[PR #18](https://github.com/YuyangSunshine/PepPilot/pull/18)）、**纯 CPU 轨迹持续性内核 + 离线 Mol\* 5.13.0 查看器技能（`md-trajectory-persistence-viewer`）**（[PR #19](https://github.com/YuyangSunshine/PepPilot/pull/19)）、**课题 #7 Phase 1：真实 Linux `OpenFF Sage/Interchange` + `OpenMM` 最小化 + 多构象 `Psi4` QM/RESP 审签**（[PR #23](https://github.com/YuyangSunshine/PepPilot/pull/23)）、以及 **课题 #1 Phase 1：真实 CUDA GPU `OpenMM` 复合物构建、口袋诱导契合松弛与 `3×2ns` `AnewDesignBench` 动力学实测**（[PR #24](https://github.com/YuyangSunshine/PepPilot/pull/24)），贡献者 [`@zhao030709`](https://github.com/zhao030709)。
  - **课题 #12 Phase 1：电荷感知 LC-MS/MS 质谱 QC 技能（`peptide-lcms-qc`，经 521 条 MoNA + 8 条 MassBank 实测审计）**（[PR #22](https://github.com/YuyangSunshine/PepPilot/pull/22)），贡献者 [`@AnasBedr`](https://github.com/AnasBedr)。
  - 全面将开放科研课题表升级为 **Phase 1 ✅ / Phase 2 🔵 分期里程碑视图**，并正式新开 **4 大多肽成药核心盲区课题（#13–#16）**：胃肠道/血清蛋白酶与化学降解动力学（[Issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25)）、P-gp 主动外排与内体逃逸门控（[Issue #26](https://github.com/YuyangSunshine/PepPilot/issues/26)）、大环成环动力学与 SPPS 产率/二聚预测（[Issue #27](https://github.com/YuyangSunshine/PepPilot/issues/27)）、非天然大环共折叠手性/张力保真度审计基准（[Issue #28](https://github.com/YuyangSunshine/PepPilot/issues/28)）。
- **`[2026-12]`** 🌟 **合入 3 项高质量社区科研 PR**：**环肽变色龙效应与双溶剂 3D-PSA + `GFN2-xTB ALPB` 引擎**（[PR #17](https://github.com/YuyangSunshine/PepPilot/pull/17)，[`@Linmj-Judy`](https://github.com/Linmj-Judy)，课题 #6 Phase 1）、**单残基修饰位点感知 GP（`residue_pairs`/`morgan3`）与 `(2S,4R)-Hyp` 手性修复**（[PR #20](https://github.com/YuyangSunshine/PepPilot/pull/20)，[`@JingxZ011`](https://github.com/JingxZ011)）、以及 **Propedia 2026 v15 家族防泄漏切分与审计技能**（[PR #21](https://github.com/YuyangSunshine/PepPilot/pull/21)，[`@AnasBedr`](https://github.com/AnasBedr)，课题 #4）。
- **`[2026-12]`** 🎉 **开放科研课题 #2 & #3 正式合入（感谢 [`@yisuanwang`](https://github.com/yisuanwang) 贡献 [PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4) & [PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5)）**：新增 **RCM 全碳订书肽**（`S5/R5/R8/S8` 及 `E/Z` 烯烃立体构型）、**半胱氨酸专一交联剂**（`DCA`、`BTA` 硫缩醛、`HFB`/`DFB` 全氟芳基）、**$\beta$-氨基酸**、**$N$-取代甘氨酸拟肽**及 **8 套电荷守恒 AMBER/RESP 待审参数包**（`approved: false`）；同步将 MCTS 全面升级为 **6 模式物理驱动 PUCT/UCB1 引擎**（`rdkit_3d` + IMHB、`pocket_docking`、`cpmp`、`gp_surrogate`、`hybrid`、Virtual Loss 批量并行与等预算基线对比）。同时在 [GitHub Issues](https://github.com/YuyangSunshine/PepPilot/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch-track) 全新发布 **7 个开放科研共建课题（#6–#12）**！
- **`[2026-12]`** 🔥 **全面补齐大分子 ↔ 小分子多肽上下游桥接能力（新增 `+4` 原生重技能 / `+4` MCP 工具 → 共 `29` 个技能与 `29` 个 MCP 工具）**：正式迁移并去重重构 **`protein-folding-and-energy`**（本地 AlphaFold2/ColabFold、ESMFold、OmegaFold、MMseqs2 MSA、本地 OpenMM AMBER14 松弛/能量、EvoEF2）、**`protein-developability-predictors`**（ESM-2 突变/上位性矩阵、接触图、嵌入、NetSolP、PPTStab、DeepTP、EpHod、SaProt）、**`pdb-binding-site-analyzer`**（RCSB PDB/UniProt 拉取、链解析与口袋残基几何）与 **`peptidomimetic-cheminformatics`**（RDKit Ro5/Veber/bRo5/QED、Tanimoto 相似性、SMARTS 弹头/连接子匹配、PAINS/ADMET 筛选与蛋白-配体作用分析）。
- **`[2026-12]`** 🚀 **发布 [`v0.3.2 (Research Preview)`](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)**：独立 Wheel 完整打包全部技能资产、统一本地大模型环境变量隐私路由、实现因果记忆与认识论主张的跨进程持久化，并打通三维 `ETKDGv3 + MMFF94s` 快速示例闭环。
- **`[2026-12]`** 📊 **公开 4 款大模型在 `AnewDesignBench` 硫醚大环任务上的四臂消融**：覆盖 `DeepSeek-V4-Pro`、`GLM-5.4`、`Kimi-K3.1-Pro` 与 `DeepSeek-V4.1-Flash`（较 Best-of-4 `5胜3平0负`，其中 `82.8%` 的增益来自高难度浅表界面 IL-1$\beta$）。

---

<p align="center">
  <img src="docs/assets/peppilot_architecture_zh.svg" alt="PepPilot 物理门控大环肽与交联双环肽闭环设计智能体架构" width="100%" />
</p>

## 💡 为什么做 PepPilot？

多肽天然处于**生物大分子（蛋白）与小分子药物的黄金交叉地带**。纯蛋白设计工具难以处理非天然氨基酸、共价交联双环与 `bRo5` 透膜化学；而纯小分子工具又缺乏靶点结构折叠、MSA、蛋白语言模型（`ESM-2`）与口袋结合位点分析。

**PepPilot** 在一个**物理门控闭环科学智能体**中同时打通大分子上游与小分子下游，并支持**100% 自由切换任意大模型**（内网 `vLLM`/`Ollama`、`DeepSeek`、`GLM`、`Kimi`、`Claude`、`GPT` 或通过 MCP 挂载到 **OpenAI Codex CLI / Claude Code**）：

- **🛠️ 29 个原生 MCP 智能体工具**：贯通靶点 PDB/UniProt 获取、大分子折叠（`AlphaFold2`/`Boltz-2`/`ESMFold`/`OmegaFold`）、`ESM-2` 上位性与成药性预测、非天然 `BILN ↔ HELM v2` 化学、三维口袋大环对接、连接子/弹头小分子化学信息学、删失感知 Pareto GP、MCTS 与 Fmoc-SPPS 合成规划。
- **⚛️ 14 大原子级折叠、量化、对接与 MD 引擎**：`RDKit ETKDGv3` · `Boltz-2` · `GFN2-xTB (ALPB)` · `P2Rank` · `DiffDock` · `AmberTools tleap (RESP)` · `OpenMM (ff14SB)` · `AutoDock Vina` · `CPMP` · `ProLIF` · `ESM-2`。
- **🧩 34 个统一标准模块化技能**（`19` 个自研原生可执行引擎 + `5` 个开源生态协议适配器 + `10` 个 Adaptyv Bio 社区设计 SOP），源码与独立 Wheel 安装均完整内置。
- **🗄️ 12 大公开多肽数据库防混用底座**：内置单位换算、实验层级隔离与同源家族防泄漏切分（`CycPeptMPDB`、`DBAASP v3`、`GRAMPA`、`ChEMBL`、`PepBDB`、`Propedia v2.3`、`BioLiP2`、`BDB`、`CyclicPepedia`、`THPdb2`、`BIOPEP_UWM`、`RCSB/UniProt`）。

---

## ⚡ 全栈多肽发现能力一览

| 核心能力域 | PepPilot 开箱即用的科研能力 | 核心模型、软件与底层引擎 |
| :--- | :--- | :--- |
| **🧪 1. 非天然与交联双环化学** | **`BILN ↔ HELM v2` 无损双向编译**、未知环肽 SMILES 逆向拆解、生理 pH 7.4 微态电离与 bRo5 透膜/蛋白酶切评估，全面覆盖**首尾酰胺环**、**二硫键环**、**侧链内酰胺环**、**内部 Cys 硫醚套索环（`clac-...@thioether(1,k)`）**、**RCM 全碳订书肽（`S5/R5/R8/S8`, `E/Z`）**、**`DCA/BTA/HFB/DFB` 交联肽**、**$\beta$-氨基酸与拟肽**及 **`TBMB / TATA / DBMB` 三臂双环肽**（含 8 套电荷守恒待审 AMBER/RESP 参数包）。 | `RDKit`、`pyPept`（322 单体库）、`parameter_bundles`、`cyclicpeptide` 环图拆解器 |
| **🧬 2. 大分子/多肽折叠与能量精修** | 通过 **本地 AlphaFold2 (ColabFold)**、**Boltz-2**、**ESMFold**、**OmegaFold** 与 **MMseqs2 MSA** 预测靶点与长肽三维结构；用 **RDKit `ETKDGv3`** 与两阶段隐式溶剂 **`GFN2-xTB` (`ALPB`)** 半经验量子化学精修环肽构象；用本地 **OpenMM AMBER14** 松弛与 **EvoEF2** 评估结合/折叠能。 | `AlphaFold2 (ColabFold)`、`Boltz-2`、`ESMFold`、`OmegaFold`、`MMseqs2`、`GFN2-xTB`、`OpenMM`、`EvoEF2` |
| **🔬 3. 靶点口袋、从头设计与三维对接** | 拉取 RCSB PDB/UniProt 序列与结构、解析链与配体/中心残基口袋几何、调用 **`P2Rank`** 检测空腔与 **`DiffDock` / `AutoDock Vina`** 对接、生成 **`BoltzGen` / `Rosetta GenKIC` / `BindCraft`** 环肽设计规范，并运行自研 128 姿态**三维硫醚/套索大环避碰摆姿与 `ProLIF` 接触精修**。 | `RCSB/UniProt`、`BioPython`、`P2Rank`、`DiffDock`、`AutoDock Vina`、`BoltzGen`、`Rosetta GenKIC`、`BindCraft`、`ProLIF` |
| **💊 4. 连接子、弹头与拟肽化学信息学** | 面向非天然单体砌块、共价交联剂/弹头与大环拟肽 SMILES，提供 **RDKit Ro5 / Veber / bRo5 / QED** 理化评估、**Morgan/MACCS Tanimoto** 相似性检索、**SMARTS** 子结构匹配、**PAINS / ADMET** 过滤、三维构象生成及蛋白-配体作用分析。 | `RDKit`（`Descriptors`、`QED`、`PAINS`、`Morgan/MACCS`、`SMARTS`、`ETKDGv3`） |
| **📈 5. ESM-2 上位性、成药性与多目标寻优** | 计算单/多点突变 **ESM-2** 遮蔽边际上位性、残基接触图与序列嵌入；预测溶解度（**NetSolP**）、热稳定性 $T_m$（**PPTStab**、**DeepTP**）、最适 pH（**EpHod**）与功能（**SaProt**）；锁死交联锚点执行**删失感知（`<`/`>`）GP**、**MCTS** 与 980 条文献驱动的 **Fmoc-SPPS** 合成规划。 | Meta `ESM-2`、`NetSolP`、`PPTStab`、`DeepTP`、`EpHod`、`SaProt`、Censored GP、UCT-MCTS、`CPMP`、`PepINVENT` |
| **🛡️ 6. Fail-Closed 物理门控与科研记忆** | 候选分子须依次通过**五大独立物理核验**（手性与交联拓扑 → 三维键长与反式酰胺 $\omega$ → 口袋碰撞与接触 → MD 力场/二硫键/封端预检 → Chodera 平衡诊断多复本 MD 稳定性），配合**序贯 Tobit $e$-值假设检验**与**四层因果记忆 + ATMS 污染轮次回滚**。 | 五阶段 Validator 套件、`EpistemicEngine`、`CausalFourLayerMemory`、MCP `2025-11-25` |

---

## ⚛️ 14 大原子级折叠、量化、对接与分子动力学引擎

`src/peppilot/engines/` 中的全部 14 套重型原子级计算流水线（`peppilot catalog`）均强制绑定分子化学身份——任何扩散折叠或对接生成的三维坐标，都必须投影并核验回权威手性与共价交联拓扑图：

| 计算阶段 | 引擎名称 | 底层科学软件 | 核心功能与强制执行的物理化学不变量 |
| :--- | :--- | :--- | :--- |
| **1. 共价交联拓扑** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | 权威原子图、末端封端（`Ac`/`NH2`）、pH 微态电荷（含 `+1` 硫鎓交联锚点）、C$\alpha$ 手性与 `TBMB`/`TATA`/二硫键交联图 |
| **2. 三维折叠与构象采样** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit `ETKDGv3`**<br/>**Boltz-2** | 大环距离几何采样 + Boltz-2 扩散三维结构预测，严格投影核验至权威共价拓扑图 |
| **3. 量子化学优化与聚类** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | 两阶段（`normal` → `tight`）隐式溶剂半经验 QM 几何优化、断点续跑与重原子 RMSD 最远点聚类 |
| **4. 受体审计与口袋检测** | `prepare_receptor`<br/>`detect_pockets` | **BioPython**<br/>**P2Rank** | 链与显式辅因子保留审计、缺失残基清单及结合空腔质心假设生成 |
| **5. 全局盲对接与局部精修** | `diffdock_screen`<br/>`vina_refine` | **DiffDock**<br/>**AutoDock Vina** | 面向检测口袋的全局扩散盲对接及局部 Vina 构象精修与复评分 |
| **6. RESP 力场与复合物松弛** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** | 多构象 RESP 电荷参数包（`MSU/NMU/CMU/TMB`）、显式 `SD–CM` 共价键组装与 OpenMM 受限复合物松弛 |
| **7. 透膜预测与生产级 MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(独立准入门控)* | **CPMP**<br/>**OpenMM (CUDA/CPU)** | 环肽被动透膜预测（`PAMPA`/`Caco-2`/`MDCK`/`RRCK`）+ 3 复本分段可续跑 NPT 分子动力学稳定性轨迹 |

---

## 🧩 34 个可插拔多肽技能库（三级生态矩阵）

PepPilot 内置 **34 个统一标准 `SKILL.md` 模块**（`24` 个可执行 Heavy-CLI 技能 + `10` 个社区设计 SOP），源码与独立 Wheel 安装均完整内置：

### 🟢 Tier 1 — 19 个自研原生引擎与上下游桥接套件（`skills/native/`）

| 技能 ID | 底层核心模块 | 本地实质执行 / 可配置服务计算 |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) | 三臂 `TBMB/TATA/DBMB` RESP 力场参数化、口袋质控、`DiffDock/Vina` 与 `OpenMM` 动力学调度 |
| **`crosslinked-peptide-structure`** | [`engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) | 共价交联拓扑 + `RDKit ETKDGv3` 三维构象系综、手性门控与 `Boltz-2 / GFN2-xTB` 精修流水线 |
| **`pocket-macrocycle-docking`** | [`design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) | 全氢三维硫醚/内部 Cys 套索大环构建（`L/D`、`N-Me`、pH 7.4）+ 128 姿态避碰旋转与 `ProLIF` 接触精修 |
| **`biln-helm-compiler`** | [`chemistry/notation.py`](src/peppilot/chemistry/notation.py) *(融合 [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept))* | `BILN ↔ HELM v2` 确定性双向编译（L/D、N-Me、8 种药化 NNAA、套索环、三臂双环）→ RDKit 拓扑与 bRo5 |
| **`protein-folding-and-energy`** *(新增)* | [`protein/__init__.py`](src/peppilot/protein/__init__.py) | 本地 **AlphaFold2 (ColabFold)**、**ESMFold**、**OmegaFold**、**MMseqs2 MSA**、本地 **OpenMM AMBER14** 松弛/能量与 **EvoEF2** |
| **`protein-developability-predictors`** *(新增)* | [`protein/__init__.py`](src/peppilot/protein/__init__.py) | **ESM-2** 突变/上位性矩阵、接触图与嵌入 + **NetSolP**、**PPTStab ($T_m$)**、**DeepTP**、**EpHod (pH)** 与 **SaProt** |
| **`pdb-binding-site-analyzer`** *(新增)* | [`protein/__init__.py`](src/peppilot/protein/__init__.py) | **RCSB PDB** / **UniProt** 序列与结构拉取、链解析、FASTA 提取与配体/中心残基结合口袋几何定位 |
| **`peptidomimetic-cheminformatics`** *(新增)* | [`chemistry/small_molecule.py`](src/peppilot/chemistry/small_molecule.py) | RDKit **Ro5/Veber/bRo5/QED**、**Morgan/MACCS Tanimoto**、**SMARTS** 弹头匹配、三维构象、**PAINS/ADMET** 与蛋白-配体作用分析 |
| **`four-stage-physics-validator`** | [`validators/suite.py`](src/peppilot/validators/suite.py) | 独立确定性核验：手性与交联图、三维键长与反式酰胺（$\omega$）、口袋碰撞/接触与独立多复本 MD 稳定性 |
| **`pareto-lead-optimization`** | [`design/generators.py`](src/peppilot/design/generators.py) | 交联锚点锁死保护的改构枚举 + 支持 `<`/`>` 删失标记的异方差 GP 多目标排序 *(伪目标偏移与方差膨胀近似)* |
| **`esm2-local-scorer`** | [`esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) | 本地 GPU/CPU Meta `ESM-2` 伪对数似然（$\Delta\text{LL}$）零样本突变演化适应度打分 |
| **`peptide-biophysics-gate`** | [`peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) | 零依赖 CPU 净电荷、Eisenberg 两亲疏水矩、胰/糜蛋白酶切位点与溶血风险快筛 |
| **`cyclicpeptide-graph-analyzer`** | [`ecosystem.py`](src/peppilot/ecosystem.py) *(融合 [`dfwlab/cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide))* | 逆向环肽/分支肽 SMILES → 氨基酸边界、N-甲基化计数、CIP 手性中心与大环环尺寸图拆解 |
| **`public-peptide-db-retriever`** | [`datasets/hub.py`](src/peppilot/datasets/hub.py) | 带方法学与删失护栏的 `CycPeptMPDB`（`PEPPILOT_CYCPEPTMPDB_CSV`）、`DBAASP`（`PEPPILOT_DBAASP_DIR`）与在线 `ChEMBL` 检索 |
| **`macrocycle-chameleonicity`** *(新增)* | [`chemistry/chameleonicity.py`](src/peppilot/chemistry/chameleonicity.py) | 水/氯仿/正己烷双溶剂 `rdFreeSASA` 3D-PSA 变色龙效应、配对 IMHB 开关计数与可选双池 `GFN2-xTB ALPB` 溶剂化自由能 |
| **`propedia-family-split`** *(新增)* | [`datasets/propedia_split.py`](src/peppilot/datasets/propedia_split.py) | Propedia 2026 v15 固定版本 7 维连通分量家族防泄漏切分、审计 JSON 与 Parquet 导出（`[propedia]` + MMseqs2） |
| **`peptide-lcms-qc`** *(新增)* | [`chemistry/lcms_qc.py`](src/peppilot/chemistry/lcms_qc.py) | 电荷感知精确质量、同位素质心、正离子 LC-MS/MS 证据与歧义审计（`[lcms]`） |
| **`md-trajectory-persistence-viewer`** *(新增)* | [`engines/md_trajectory_viewer.py`](src/peppilot/engines/md_trajectory_viewer.py) | 纯 CPU Kabsch SVD 轨迹姿态与口袋接触持续性内核（LE/BE `.dcd`、实测热力学门控）+ 离线自包含 Mol\* 5.13.0 HTML 查看器 |
| **`peptide-stability-kinetics`** *(新增)* | [`chemistry/proteolysis_degradation.py`](src/peppilot/chemistry/proteolysis_degradation.py) | 纯标准库 GI（SGF/SIF）与血清蛋白酶切屏蔽动力学 + 天冬酰亚胺化/脱酰胺/DKP/氧化化学降解审计 |

### 🔵 Tier 2 — 5 个开源生态协议适配器（`skills/adapters/`）

| 适配器 ID | 对接的上游开源生态 | 实际生成/执行内容 |
| :--- | :--- | :--- |
| **`boltzgen-macrocycle-adapter`** | MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) | 生成经 RDKit 拓扑校验的靶点热点条件化环肽、二硫键肽与 TBMB 双环肽 `BoltzGen` YAML 规范 |
| **`rosetta-bindcraft-adapter`** | `Rosetta GenKIC` & [`BindCraft`](https://github.com/martinpacesa/BindCraft) | 生成 RosettaScripts `GenKIC` / `PeptideCyclizeMover` 闭环精修 XML 与 `BindCraft` 环肽 Binder 配置 |
| **`pepinvent-chuckles-adapter`** | 阿斯利康 [`PepINVENT`](https://github.com/MolecularAI/PepINVENT) | 检索 322 种 `pyPept` 单体并将掩码位点（`?`）格式化为 `PepINVENT` CHUCKLES 字符串与强化学习配置 |
| **`spps-synthesis-rag-adapter`** | MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent) | Fmoc-SPPS 困难缩合、切割与高稀成环路线诊断 + 980 条实验文献先例相似检索 |
| **`mcts-heuristic-explorer`** | MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp) + PepPilot 物理 MCTS | **6 模式物理驱动 PUCT/UCB1 MCTS**（`heuristic`、`rdkit_3d` + IMHB、`pocket_docking`、`cpmp`、`gp_surrogate`、`hybrid`），支持 Virtual Loss 批量并行与锚点锁定 |

### 🟣 Tier 3 — 10 个社区蛋白与多肽设计 SOP（`skills/community/adaptyvbio/`）

集成来自 [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (MIT) 的 10 套设计规程：`protein-qc`、`binder-design`、`boltzgen`、`bindcraft`、`chai`、`ligandmpnn`、`proteinmpnn`、`rfdiffusion`、`ipsae` 与 `cell-free-expression`。

> **单体覆盖范围透明说明**：内置 `322` 条 `pyPept` 单体库支持目录检索与 `PepINVENT` CHUCKLES 掩码生成；原生 RDKit 全原子拓扑编译与生理 pH 微态电荷计算完整覆盖 `20` 种天然 L/D 氨基酸、全部主链 `N`-甲基化变体（`meX`/`medX`）、`23` 种药化与特种非天然单体（`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`，RCM 烯烃单体 `S5/R5/R8/S8`，$\beta$-氨基酸 `bAla/b3h*` 及拟肽 `Sar/Nphe/Nleu/Nlys/Nglu/Nspe`）与 `9` 类共价成环/交联化学（含 `TBMB/TATA/DBMB`、`RCM E/Z`、`DCA`、`BTA` 硫缩醛、`HFB`/`DFB` 全氟芳基与 `clac-@thioether`）。注：显式 RCM `E/Z` 立体构型的往返序列化以 `canonical_helm`（HELM v2 Section-4 JSON）为权威载体。

---

## 🛠️ 29 个 MCP 智能体工具全景

全部能力通过零第三方依赖的 **MCP `2025-11-25`** 标准总线（`peppilot-mcp`）直接暴露给 **OpenAI Codex CLI**、**Claude Code** 与 **`PepPilotAgent`**：

| 能力域 | MCP 工具名称（`peppilot_*`） |
| :--- | :--- |
| **🧪 正/逆向多肽与小分子化学** | `peppilot_compile_notation` · `peppilot_reverse_decompose_smiles` · `peppilot_score_developability` · `peppilot_small_molecule_chem` |
| **🧬 靶点 PDB、折叠、能量与属性** | `peppilot_assess_target_pdb` · `peppilot_pdb_binding_site` · `peppilot_protein_fold_energy` · `peppilot_protein_properties` |
| **🔬 三维大环设计、对接与协议桥接** | `peppilot_prepare_boltzgen_spec` · `peppilot_build_pocket_macrocycle` · `peppilot_ecosystem_bridge` |
| **📈 多目标寻优与合成规划** | `peppilot_enumerate_modifications` · `peppilot_propose_pareto_batch` · `peppilot_mcts_optimize` · `peppilot_synthesis_plan` |
| **🗄️ 12 大公开多肽专库检索** | `peppilot_list_public_dbs` · `peppilot_query_public_db` |
| **🛡️ 四阶段物理门控与受控作业** | `peppilot_validate_stage` · `peppilot_catalog_domain_tools` · `peppilot_job_profiles` · `peppilot_job_submit` · `peppilot_job_manage` |
| **🧩 可插拔技能与跨会话科研记忆** | `peppilot_search_skills` · `peppilot_read_skill` · `peppilot_run_skill` · `peppilot_epistemic_claim` · `peppilot_causal_memory` · `peppilot_fork_audit` · `peppilot_backtrack_lineage` |

---

## 🗄️ 12 大公开多肽数据库与基准对接

`peppilot_list_public_dbs` 为 **12 大公开多肽数据库**强制执行单位换算、实验层级防混用与同源家族防泄漏切分契约（`peppilot_query_public_db` 支持 `CycPeptMPDB` [`PEPPILOT_CYCPEPTMPDB_CSV`]、`DBAASP` [`PEPPILOT_DBAASP_DIR`] 与在线 `ChEMBL` 活性统一检索；本地未挂载的数据库严格返回 `status="unmounted"` 与 `0` 命中，绝不混入伪示例）：

| 数据库 | 规模与多肽模态 | 核心指标 | 强制执行的科学防混用护栏 |
| :--- | :--- | :--- | :--- |
| **`CycPeptMPDB`** | **8,466** 条 N-Me / 环肽 / 缩酚酸肽 | `PAMPA`, `Caco-2`, `MDCK`, `RRCK` | 严禁将纯被动透膜 `PAMPA` 与受外排影响的 `Caco-2`/`MDCK` 不分层混池 |
| **`DBAASP v3`** | **22,000+** 条线性、环肽、D-AA 与二硫键抗菌肽 | `MIC`, `MBC`, `HC50`（溶血） | 按精确分子量将 $\mu\text{g/mL}$ 转为 $\mu\text{M}$；细胞水平 MIC $\neq$ 靶点 $K_d$ |
| **`GRAMPA`** | **51,345** 条多肽–菌株活性对 | $\log_{10}(\text{MIC }\mu\text{M})$ | 跨库与跨菌种负迁移作用域隔离 |
| **`ChEMBL_Peptide`** | **45,000+** 条治疗性多肽生物活性 | $K_d$, $K_i$, $IC_{50}$, $EC_{50}$ | 实时 REST 检索并无损保留 `<` / `>` 删失边界 |
| **`PepBDB` · `Propedia v2.3` · `BioLiP2`** | **1.3万–4万+** 蛋白–多肽三维复合物 | 三维接触、$\Delta\text{SASA}$、$K_d/K_i$ | 基于簇/家族隔离的防同源泄漏切分器（`peppilot.jobs.data.check_split`） |
| **`BDB`（噬菌体展示库）** | **3,200+** 噬菌体/mRNA 展示文库 | 淘选富集度 / NGS 读数 | 强制标注 `E4_screening_enrichment`，绝不混充平衡解离常数 $K_d$（`E5`） |
| **`CyclicPepedia` · `THPdb2` · `BIOPEP` · `RCSB/UniProt`** | **1.2k–22万+** 临床与晶体结构记录 | 药代半衰期、缺失环区 | 保留不确定端点（`?`, `<`, `>`），杜绝静默类型强转 |

---

## 📊 闭环基准评测与消融分析

我们在 [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) 公开释放的 **2 道硫醚（`C–S–C`）大环肽设计任务**（`O60885` BRD4 口袋与 `P01584` IL-1$\beta$ 浅表蛋白互作界面）上，使用 AnewLabs **未修改的官方 `tests/runtime/scorer.py::measure` 离线静态评分器**（满分 `40.0` 分），对 **4 款可切换大模型底座**进行了四臂消融（零依赖复算脚本：`python examples/recompute_ablation_table.py`）：

<p align="center">
  <img src="docs/assets/peppilot_ablation_chart.svg" alt="PepPilot 多模型与分靶点闭环消融结果" width="98%" />
</p>

| 可自由切换的底层 LLM 底座 | `Arm 1`: 质心直放<br/>*(无姿态优化)* | `Arm 2`: 单轮 +<br/>**相同 3D 摆姿态器** | `Arm 3`: Best-of-4 +<br/>**相同 3D 摆姿态器** *(4 次构建/题)* | **`Arm 4`: `PepPilot` 闭环智能体（/ 40）**<br/>*(BRD4 [构建数] · IL-1$\beta$ [构建数] · 接触恢复率)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(官方 API)* | `0.00` | `10.67` *(`13.33` / `8.00`)* | `10.67` *(`13.33` / `8.00`)* | **`18.00`** *(BRD4 **`20.00`** [30次] · IL-1$\beta$ **`16.00`** [40次, Cys7套索] · **45.0%**)* |
| **`GLM-5.4`** *(火山引擎 Ark)* | `0.00` | `10.33` *(`10.00` / `10.67`)* | `8.33` *(`16.67` / `0.00`)* | **`15.00`** *(BRD4 `16.67` [48次, Cys7套索] · IL-1$\beta$ `13.33` [32次] · **37.5%**)* |
| **`Kimi-K3.1-Pro`** *(火山引擎 Ark)* | `0.00` | `12.00` *(`13.33` / `10.67`)* | `10.33` *(`20.00` / `0.67`)* | **`13.00`** *(BRD4 **`20.00`** [25次] · IL-1$\beta$ `6.00`* [19次, `-10`碰撞] · **45.0%**)* |
| **`DeepSeek-V4.1-Flash`** *(火山 Ark)* | `0.00` | `14.33` *(`23.33` / `5.33`)* | `10.00` *(`16.67` / `3.33`)* | **`12.67`** *(BRD4 `16.67` [39次] · IL-1$\beta$ `8.67`* [42次, `-10`碰撞] · **44.2%**)* |
| **8 组（4 模型 × 2 靶点）等权均值** | **`0.00`** | **`11.83 / 40.0`** | **`9.83 / 40.0`** *(共 32 次构建)* | **`14.67 / 40.0`** *(共 275 次构建 · 较 Arm 3 **5胜3平0负**；较 Arm 2 **6胜2负**)* |

> **科学发现与客观边界说明**：
> - **闭环反馈在高难界面的增益集中度**：在口袋规整的 BRD4（`O60885`）上，`Best-of-4` 基线已达 `16.67`（`PepPilot`: `18.33`，`+1.67`）；而在无反馈采样坍缩至 `3.00` 的浅表蛋白互作界面 IL-1$\beta$（`P01584`）上，闭环缺失接触反馈将均分提升至 `11.00`（`+8.00`，`4胜0平0负`，**贡献了 82.8% 的累计得分增益**）。公开评分卡中的全部 16 条 `clac-...@thioether(1,k)` 入选序列均可经 `peppilot_compile_notation` 无损往返编译。
> - **构建预算与官方完整榜单差距**：`Arm 4` 共执行 `275` 次三维构建（约为 `Arm 3` `32` 次的 `8.6` 倍；截取前 4 次构建的本地代理均分为 `14.33` vs `12.00`），且在提示给定的 `D`-AA/套索环语法空间内寻优。此外，官方 10 题完整环肽赛道通关线（`>= 85/100`）还在 40 分静态分之外叠加了 60 分云端 `AnewMD` 10 ns 动力学稳定性——这直接指向我们下一阶段的两大攻关目标：**严格等计算预算的多靶点对照评测**与 **GPU `Boltz-2 + OpenMM` 诱导契合精修**（详见 [`CONTRIBUTING.md`](CONTRIBUTING.md)）。

---

## 🚀 快速上手

对于线性肽和简单头尾环肽，可用 `scan_mode="single_edit"` [枚举单残基修饰并比较高斯过程模型的描述符](docs/peptide/single-edit.md)，包括天然氨基酸替换、L 型转 D 型、骨架 N-甲基化和已注册的非天然氨基酸替换。用 `residue_pairs` 或 `morgan3` 排序需要可比较的实测数据。

简单头尾环肽可选用[单次骨架 N-甲基化位点枚举与排序](docs/peptide/cyclic-nme.md)。排序需要可比较的实测历史。

纯 Wheel 安装（`pip install .`）与源码可编辑安装（`pip install -e .`）均完整打包全部 **32 个多肽技能**与 **14 套原子级引擎契约**；离线化学编译与三维构象核验**无需任何 API Key**：

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. 运行 10 秒端到端三维示例（TBMB 双环编译 -> 删失感知 GP -> 三维套索大环几何门控）
python examples/quickstart_pipeline.py

# 2. 编译非天然套索环肽与三臂交联双环肽、执行 MCTS 组合优化与 Fmoc-SPPS 合成规划
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --pH 7.4 --developability
peppilot compile "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --pH 7.4 --developability
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 3. 体检全部 14 套原子级引擎、34 个技能模块与 12 大公开多肽数据库
peppilot doctor
peppilot catalog
peppilot dbs
```

### 🤖 接入任意本地或云端大模型运行自主多肽智能体

```bash
# 纯内网本地 vLLM / Ollama（零 API 费用，数据不出机房，默认绝不静默外传云端）
peppilot agent "编译 ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)，执行 3 步 MCTS 组合优化并给出 Fmoc-SPPS 固相合成路线" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# 云端推理模型（DeepSeek 官方 / 火山引擎 Ark / 任意 OpenAI 兼容接口）
peppilot agent "在线检索 ChEMBL 中环孢素类似物的 Kd/IC50 活性测定记录，并逆向拆解其大环 SMILES 骨架" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# 一键将 29 个 MCP 多肽工具与 34 个技能挂载到开源 OpenAI Codex CLI 或 Claude Code
peppilot mcp --install-codex
codex
```

---

## 🗺️ 开放科研课题与共建计划（Phase 1 / Phase 2 分期路线图）

诚邀计算化学、结构生物学、AI4Science 与多肽湿实验方向的研究者共同建设 **PepPilot**！为保持高度科研诚实、清晰呈现每个多肽难题“已落地的一期能力”与“尚待攻克的二期前沿”，课题表采用 **Phase 1 ✅ / Phase 2 🔵 分期里程碑机制**（**Phase 1 与 Phase 2 的实质性合入贡献者均可参与即将发布的 PepPilot 技术报告共同署名**，详见 [`CONTRIBUTING.md`](CONTRIBUTING.md)）：

| 课题编号 | 开放科研方向 | 硬件 / 领域标签 | Phase 1 进展 | Phase 2 进阶 / 前沿攻关目标 | Issue / PR |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **#1** | **GPU 诱导契合共折叠（`Boltz-2`/`Chai-1`）与 10 ns OpenMM 动力学闭环** | GPU · 结构生物 | ✅ Phase 1 ([PR #24](https://github.com/YuyangSunshine/PepPilot/pull/24) `@zhao030709`) | 🔵 耦合 `Boltz-2`/`Chai-1` 共折叠 + 10 靶点 10 ns `md_stability/1.0` 通关 + Skill/MCP | [Issue #6](https://github.com/YuyangSunshine/PepPilot/issues/6) |
| **#2** | **三维物理驱动 & 多目标 Pareto-EHVI MCTS 大环优化器** | CPU/GPU · 搜索 | ✅ Phase 1 & 2 ([PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5) & [PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30) `@yisuanwang`) | ✅ 精确 Pareto-HV/EHVI MCTS（结合 × 变色龙透膜 × SPPS）已合入 | [PR #30](https://github.com/YuyangSunshine/PepPilot/pull/30) |
| **#3** | **订书肽（`RCM E/Z`）、硫缩醛、全氟芳基、$\beta$-AA、拟肽与内酰胺/点击桥** | CPU · 多肽化学 | ✅ Phase 1 & 2 ([PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4) & [PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29) `@yisuanwang`) | ✅ `RCM E/Z`、12 $\beta$-AA、15 拟肽、内酰胺与 CuAAC 桥已合入 *(QM 转正 → #7)* | [PR #29](https://github.com/YuyangSunshine/PepPilot/pull/29) |
| **#4** | **全新 `Tier 1` 原生多肽技能与同源防泄漏 Parquet 数据集构建器** | CPU · 适合首次贡献 | ✅ Propedia ([PR #21](https://github.com/YuyangSunshine/PepPilot/pull/21) `@AnasBedr`) | 🔵 补齐 `CycPeptMPDB`/`DBAASP`/`GRAMPA`/`PepBDB` + 抗巨连通分量图割切分 | [Issue #7](https://github.com/YuyangSunshine/PepPilot/issues/7) |
| **#5** | **`PepPilot-Reasoner` 物理轨迹蒸馏（SFT / GRPO 多肽推理模型）** | GPU · 大模型 / RL | 🟢 开放认领 | 基于 `journal.jsonl` 物理纠错轨迹蒸馏 8B–32B 开源多肽推理模型 | [Issue #8](https://github.com/YuyangSunshine/PepPilot/issues/8) |
| **#6** | **环肽“变色龙效应”与水/氯仿双溶剂 3D-PSA 透膜引擎** | CPU · 多肽化学 | ✅ Phase 1 ([PR #17](https://github.com/YuyangSunshine/PepPilot/pull/17) `@Linmj-Judy`) | 🔵 `ALPB` 几何弛豫、显式水/氯仿 MD 翻转动力学（ΔG<sup>‡</sup>）、pH/pKa 微态与 BILN 输入 | [Issue #9](https://github.com/YuyangSunshine/PepPilot/issues/9) |
| **#7** | **`OpenFF`（Sage / Interchange）与多构象 QM/RESP 自动化审签流水线** | CPU/HPC · 力场量化 | ✅ Phase 1 ([PR #23](https://github.com/YuyangSunshine/PepPilot/pull/23) `@zhao030709`) | 🔵 其余 7/8 套包真实 Psi4 审签转正、QM−MM 残差 `.frcmod` 拟合与 Skill/MCP 接入 | [Issue #10](https://github.com/YuyangSunshine/PepPilot/issues/10) |
| **#8** | **`CycPepBenchmark` 与 `CycPepNet` 等预算多任务基准适配器** | CPU · 适合首次贡献 | 🟢 开放认领 *(参见 [PR #20](https://github.com/YuyangSunshine/PepPilot/pull/20) `@JingxZ011`)* | 等预算多任务基准 + 用 3D 等变/PLM 核函数突破 `43.4%` 跨骨架泛化瓶颈 | [Issue #11](https://github.com/YuyangSunshine/PepPilot/issues/11) |
| **#9** | **全原子流匹配与潜空间扩散适配器（`PepFlow` / `PepGLAD` / `CycDiff-DPO`）** | CPU/GPU · 生成模型 | 🟢 开放认领 | Tier-2 生成协议与执行适配器，接入 PepPilot 五阶段物理门控 | [Issue #12](https://github.com/YuyangSunshine/PepPilot/issues/12) |
| **#10** | **多肽药物偶联物（PDC）与共价弹头可裂解连接子设计引擎** | CPU · 药物化学 | 🟢 开放认领 | 可裂解/不可裂解连接子（`Val-Cit-PAB`、Maleimide–Cys、CuAAC）与载荷偶联 | [Issue #13](https://github.com/YuyangSunshine/PepPilot/issues/13) |
| **#11** | **免疫原性（MHC-II / HLA 呈递）与定量溶血毒理（HC<sub>50</sub>）安全门控** | CPU/GPU · 毒理安全 | 🟢 开放认领 | HLA 呈递风险评估 + 基于 `DBAASP v3` 家族防泄漏切分的定量 HC<sub>50</sub> 预测 | [Issue #14](https://github.com/YuyangSunshine/PepPilot/issues/14) |
| **#12** | **SPPS 质谱分析闭环：LC-MS / MS2 合成产物与副产物自动诊断技能** | CPU · 适合首次贡献 | ✅ Phase 1 & 2a ([PR #22](https://github.com/YuyangSunshine/PepPilot/pull/22) & [PR #32](https://github.com/YuyangSunshine/PepPilot/pull/32) `@AnasBedr`) | 🔵 环肽开环 MS2 碎片与 `mzML` 加载器 *(SPPS 杂质与二聚体简并已合入)* · 📚 [Long *JASMS* '26](https://doi.org/10.1021/jasms.6c00023), [CycloBranch 2 *Anal. Chem.* '20](https://doi.org/10.1021/acs.analchem.0c00170) | [Issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15) |
| **#13** | **胃肠道（SGF/SIF）与血清蛋白酶水解 + 化学降解动力学预测** | CPU · 湿实验 / ADME | ✅ Phase 1 ([PR #33](https://github.com/YuyangSunshine/PepPilot/pull/33) `@chenyangsu`) | 🔵 3D SASA 蛋白酶屏蔽、ML 校准 t<sub>1/2</sub> 与肾清除/白蛋白结合 · 📚 [Kremsmayr *J. Med. Chem.* '22](https://doi.org/10.1021/acs.jmedchem.2c00094), [Nielsen *Chem. Rev.* '17](https://doi.org/10.1021/acs.chemrev.6b00838) | [Issue #25](https://github.com/YuyangSunshine/PepPilot/issues/25) |
| **#14** | **🆕 主动外排（P-gp / BCRP）与内体逃逸胞内递送门控** | CPU/ML · ADME | 🟢 开放认领 | 超越被动 PAMPA：Caco-2 / MDCK-MDR1 外排比（ER）与胞质内体逃逸 · 📚 [Dougherty & Pei *Chem. Rev.* '19](https://doi.org/10.1021/acs.chemrev.9b00008), [CycPeptMPDB *JCIM* '23](https://doi.org/10.1021/acs.jcim.2c01573) | [Issue #26](https://github.com/YuyangSunshine/PepPilot/issues/26) |
| **#15** | **🆕 大环成环动力学与 SPPS 合成产率 / 寡聚副反应预测** | CPU · 多肽化学 | 🟢 开放认领 | 线性前体预组织有效摩尔浓度 + 闭环张力能 ΔE<sub>strain</sub> vs. 二聚风险 · 📚 [White & Yudin *Nat. Chem.* '11](https://doi.org/10.1038/nchem.1062), [Martí-Centelles *Chem. Rev.* '15](https://doi.org/10.1021/acs.chemrev.500055) | [Issue #27](https://github.com/YuyangSunshine/PepPilot/issues/27) |
| **#16** | **🆕 非天然大环共折叠模型手性翻转与几何张力审计基准** | CPU/GPU · 评测基准 | 🟢 开放认领 | 系统审计 `Boltz-2`/`Chai-1`/`AF3` 隐性 L/D 翻转与交联张力 + 修复门控 · 📚 [PoseBusters *Chem. Sci.* '24](https://doi.org/10.1039/D3SC04185A), [Boltz-2 '25](https://doi.org/10.1101/2025.06.14.659707), [AF3 *Nature* '24](https://doi.org/10.1038/s41586-024-07487-w) | [Issue #28](https://github.com/YuyangSunshine/PepPilot/issues/28) |

> **🔌 极速可扩展**：在 `skills/native/` 放入 `SKILL.md` + `scripts/run.py` 即可零侵入接入新技能；在 `src/peppilot/chemistry/notation.py` 添加 SMILES 模板即可扩展非天然单体或交联剂；通过 `SubprocessWorldModelAdapter` 热插拔任意外部 GPU 预测器。点击查看全部 [GitHub 开放课题列表](https://github.com/YuyangSunshine/PepPilot/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch-track)。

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

## 📝 引用方式 (Citing)

如果 **PepPilot** 对您的科研工作有所帮助，欢迎引用本开源仓库（同步维护于 [`CITATION.cff`](CITATION.cff)）：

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

## 👥 社区贡献者 (Community Contributors)

感谢每一位为 **PepPilot** 贡献代码、化学基准与物理验证协议的社区研究者！

<a href="https://github.com/YuyangSunshine/PepPilot/graphs/contributors">
  <img src="docs/assets/contributors.svg" alt="PepPilot Community Contributors" />
</a>

<sub>由 <code>scripts/update_contributors.py</code> 根据 GitHub <a href="https://github.com/YuyangSunshine/PepPilot/graphs/contributors">contributors graph</a> 自动生成。</sub>

---

## 📄 开源协议 (License)

本项目基于 **MIT License** 开源发布，完整条款请参阅根目录 [`LICENSE`](LICENSE) 文件。

上游开源基础组件与数据/协议致谢（包括 `Boehringer-Ingelheim/pyPept`、`dfwlab/cyclicpeptide`、`adaptyvbio/protein-design-skills`、`MolecularAI/PepINVENT`、`ndharms/peptide-agent`、`HannesStark/boltzgen`、`martinpacesa/BindCraft`、`MSDLLCpapers/PepThink-R1`、`houxuc-rgb/AgentPeptide`、`MacromNex`、`matsunagalab/mdclaw` 及 `Mol* Viewer`）详见 [`NOTICE`](NOTICE)。

---

<p align="center">
  <sub><strong>PepPilot</strong> · 面向大环肽与交联双环肽设计的物理门控自主科学智能体 · <a href="README.md">English</a> · <a href="CONTRIBUTING.md">参与共建</a> · <a href="LICENSE">MIT License</a></sub>
</p>
