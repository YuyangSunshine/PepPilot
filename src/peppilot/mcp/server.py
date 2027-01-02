"""Standalone MCP 2025-11-25 JSON-RPC 2.0 stdio server for PepPilot (Codex CLI / Claude Code / PepPilotAgent).

Zero external MCP SDK dependency (100% pure Python stdlib JSON-RPC 2.0 transport + scientific modules).
Exposes 25 high-rigor peptide discovery, database retrieval, Heavy-CLI skill execution, four-stage validation,
surrogate Pareto optimization, MCTS combinatorial optimization, SPPS synthesis RAG, 3D pocket macrocycle docking,
4-layer causal memory, epistemic/ATMS, and controlled job tools under `peppilot_*`:

1. Forward & Reverse Chemistry:
   - `peppilot_compile_notation`
   - `peppilot_reverse_decompose_smiles`
   - `peppilot_score_developability`
2. Public Peptide Databases (12-DB Registry + Local CycPeptMPDB/DBAASP + Live ChEMBL/RCSB/UniProt):
   - `peppilot_list_public_dbs`
   - `peppilot_query_public_db`
3. Target Research, De Novo BoltzGen, Pareto GP, MCTS & SPPS Synthesis:
   - `peppilot_assess_target_pdb`
   - `peppilot_prepare_boltzgen_spec`
   - `peppilot_enumerate_modifications`
   - `peppilot_propose_pareto_batch`
   - `peppilot_mcts_optimize`
   - `peppilot_synthesis_plan`
   - `peppilot_ecosystem_bridge`
4. Four-Stage Deterministic Scientific Validators:
   - `peppilot_validate_stage` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`)
5. Two-Tier Zero-Trust Controlled Scientific Jobs (`exploratory_template` & `production_qualified`):
   - `peppilot_catalog_domain_tools`
   - `peppilot_job_profiles`
   - `peppilot_job_submit`
   - `peppilot_job_manage`
6. Plug-and-Play Heavy-CLI Skills (`SkillRuntime` + `ProcessScope` + SHA-256 Receipts):
   - `peppilot_search_skills`
   - `peppilot_read_skill`
   - `peppilot_run_skill`
7. Epistemic Martingales, 4-Layer Causal Memory, Fork Audit & SHA-256 Provenance:
   - `peppilot_epistemic_claim`
   - `peppilot_causal_memory`
   - `peppilot_fork_audit`
   - `peppilot_backtrack_lineage`
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from ..chemistry.notation import parse_notation
from ..datasets.hub import (
    list_public_databases,
    query_chembl_peptides,
    query_cycpeptmpdb,
    query_dbaasp,
)
from ..design.edit_inputs import EDIT_TYPES, RANK_MODES, SCAN_MODES, enumerate_edits, rank_edits
from ..design.generators import (
    MonomerOptimizationEngine,
    TargetConditionedGenerator,
    score_macrocycle_developability,
)
from ..design.pocket_docking import build_and_dock_pocket_macrocycle
from ..ecosystem import (
    build_pepinvent_chuckles_query,
    build_rosetta_kic_and_bindcraft_protocols,
    recommend_synthesis_and_assembly_conditions,
    reverse_decompose_cyclic_smiles,
    run_mcts_macrocycle_optimization,
    search_pypept_monomers,
)
from ..infra.bus.skill_loader import SkillRegistry
from ..infra.bus.skill_runtime import SkillRuntime
from ..infra.core.causal_memory import CausalFourLayerMemory, CausalObservationTuple
from ..infra.core.epistemic import (
    ClaimContract,
    EpistemicEngine,
    EvidenceObservation,
    EvidencePacket,
)
from ..infra.core.journal import ScientificJournal
from ..infra.core.lineage import LineageGraph
from ..infra.verifier.fork_probe import ForkVariant, evaluate_forks, format_markdown_report
from ..jobs.broker import Broker
from ..jobs.catalog import catalog as domain_catalog
from ..jobs.contracts import artifact_reference
from ..validators.suite import VALIDATOR_REGISTRY, resolve_validator

PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_VERSIONS = {"2024-11-05", "2025-03-26", "2025-06-18", PROTOCOL_VERSION}


class PepPilotMCPServer:
    """Zero-bloat MCP JSON-RPC 2.0 stdio server powering PepPilot inside Codex CLI & PepPilotAgent."""

    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        skill_roots: list[str | Path] | None = None,
        registry_path: str | Path | None = None,
        job_root: str | Path | None = None,
        workspace_dir: str | Path | None = None,
    ) -> None:
        from ..cli import _resolve_default_skill_roots

        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()
        resolved_roots = [Path(p) for p in skill_roots] if skill_roots else _resolve_default_skill_roots(self.repo_root)
        valid_roots: list[str] = []
        for p in resolved_roots:
            try:
                if p.is_dir():
                    valid_roots.append(str(p))
            except OSError:
                pass
        self.skills = SkillRegistry(valid_roots)
        default_ws = (self.repo_root / ".peppilot_workspace") if (self.repo_root / "pyproject.toml").is_file() else (Path.cwd() / ".peppilot_workspace")
        self.workspace_dir = Path(workspace_dir or os.environ.get("PEPPILOT_WORKSPACE") or default_ws).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.journal = ScientificJournal(self.workspace_dir / "mcp_journal.jsonl", run_id="peppilot-mcp")
        self.lineage_path = self.workspace_dir / "mcp_lineage.json"
        self.lineage = LineageGraph.load(self.lineage_path) if self.lineage_path.is_file() else LineageGraph(experiment_id="peppilot-mcp")
        self.epistemic_path = self.workspace_dir / "epistemic_state.json"
        self.epistemic = EpistemicEngine(journal=self.journal, lineage=self.lineage)
        if self.epistemic_path.is_file():
            try:
                self.epistemic.load(self.epistemic_path)
            except Exception:
                pass
        self.memory_path = self.workspace_dir / "causal_memory.json"
        self.memory = CausalFourLayerMemory(journal=self.journal, lineage=self.lineage, epistemic=self.epistemic)
        if self.memory_path.is_file():
            try:
                self.memory.load(self.memory_path)
            except Exception:
                pass
        self.skill_runtime = SkillRuntime(registry=self.skills, journal=self.journal, lineage=self.lineage)
        self.registry_path = str(registry_path or os.environ.get("PEPPILOT_REGISTRY") or "")
        self.job_root = str(job_root or os.environ.get("PEPPILOT_JOB_ROOT") or "")
        self.optimizer = MonomerOptimizationEngine()
        self.generator = TargetConditionedGenerator()
        self.initialized = False

    def _broker(self) -> Broker:
        if not self.registry_path or not self.job_root:
            raise ValueError(
                "Controlled job registry is not configured. Pass --registry / --job-root or set PEPPILOT_REGISTRY and PEPPILOT_JOB_ROOT."
            )
        return Broker(self.job_root, self.registry_path)

    def tool_definitions(self) -> list[dict[str, Any]]:
        edit_filters = {
            "edit_types": {
                "type": "array", "items": {"type": "string", "enum": list(EDIT_TYPES)},
                "minItems": 1, "uniqueItems": True,
                "description": "Single-edit strategies for linear peptides or simple head-to-tail rings. Omit for all four in a single-edit scan.",
            },
            "canonical_subset": {
                "type": "string", "minLength": 1,
                "description": "One-letter amino acid targets for canonical replacements, e.g. AF.",
            },
            "nnaa_subset": {
                "type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True,
                "description": "Registered noncanonical target codes for nnaa edits. Omit for the built-in substitutions.",
            },
        }
        return [
            {
                "name": "peppilot_compile_notation",
                "description": "Deterministically compile BILN, HELM v2, or canonical sequence (linear, head-to-tail cyclic, disulfide, lactam, or TBMB/TATA/DBMB bicyclic with D-AA, N-methyl, and NNAAs) into an RDKit-verified chemical_spec, canonical BILN/HELM, exact mass, charge, and SHA-256 chemical_hash.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "notation": {"type": "string"},
                        "pH": {"type": "number", "default": 7.4},
                        "verify_rdkit": {"type": "boolean", "default": True},
                    },
                    "required": ["notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_score_developability",
                "description": "Evaluate deterministic atomistic & monomer-level developability metrics for a peptide/macrocycle/bicycle (exact MW, TPSA, HBD, HBA, cLogP, trypsin/chymotrypsin protease cleavage liabilities, oxidation sites, and macrocycle passive permeability index).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "notation": {"type": "string"},
                        "pH": {"type": "number", "default": 7.4},
                    },
                    "required": ["notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_list_public_dbs",
                "description": "List the 12 harmonized public peptide & macrocycle databases (CycPeptMPDB, DBAASP, GRAMPA, ChEMBL_Peptide, PepBDB, Propedia, BioLiP2, CyclicPepedia, BDB, THPdb2, BIOPEP_UWM, RCSB_UniProt), their epistemic tiers, and assay-pooling pitfall guards.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "peppilot_query_public_db",
                "description": "Search experimental peptide SAR records across public databases: `cycpeptmpdb` (8,466 macrocycle PAMPA/Caco-2/MDCK/RRCK records), `dbaasp` (antimicrobial/hemolytic MIC/HC50), or `chembl` (live EBI ChEMBL peptidic bioactivities).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "database": {"type": "string", "enum": ["cycpeptmpdb", "dbaasp", "chembl"]},
                        "query": {"type": "string", "default": ""},
                        "assay": {"type": "string", "enum": ["PAMPA", "Caco2", "MDCK", "RRCK"], "default": "PAMPA"},
                        "min_length": {"type": "integer", "default": 4},
                        "max_length": {"type": "integer", "default": 18},
                        "min_log_pe": {"type": "number", "default": -6.0},
                        "require_n_methyl": {"type": "boolean", "default": False},
                        "require_d_aa": {"type": "boolean", "default": False},
                        "require_cyclic": {"type": "boolean", "default": False},
                        "include_bioactivities": {"type": "boolean", "default": True},
                        "include_bundled_examples": {"type": "boolean", "default": False},
                        "limit": {"type": "integer", "default": 10},
                    },
                    "required": ["database"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_assess_target_pdb",
                "description": "Download an experimental PDB mmCIF from RCSB and compute an independently checked inventory of chains, residue spans, missing regions, hetero components, and finite coordinates before receptor preparation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"pdb_id": {"type": "string"}},
                    "required": ["pdb_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_prepare_boltzgen_spec",
                "description": "Generate a reproducible, hash-pinned BoltzGen YAML specification for target-conditioned cyclic/bicyclic peptide binder design against receptor hotspot residues, and optionally project raw sequence proposals into RDKit-verified BILN.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target_structure_path": {"type": "string"},
                        "target_chains": {"type": "array", "items": {"type": "string"}},
                        "hotspot_residues": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "integer"}}},
                        "min_length": {"type": "integer", "default": 8},
                        "max_length": {"type": "integer", "default": 16},
                        "modality": {"type": "string", "enum": ["cyclic", "disulfide_cyclic", "tbmb_bicyclic", "linear"], "default": "cyclic"},
                        "output_dir": {"type": "string"},
                        "num_designs": {"type": "integer", "default": 8},
                        "raw_sequences_to_project": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["target_structure_path", "target_chains", "hotspot_residues", "output_dir"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_enumerate_modifications",
                "description": "Generate anchor-protected monomer-level medicinal chemistry modifications (selective N-methylation, D-enantiomer protease shielding, NNAA bioisosteres Nle/Aib/Cha/Nal/Orn, and canonical point mutants without scrambling crosslink anchors).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "parent_notation": {"type": "string"},
                        "pH": {"type": "number", "default": 7.4},
                        "fixed_positions": {"type": "array", "items": {"type": "integer"}},
                        "scan_mode": {
                            "type": "string", "enum": list(SCAN_MODES), "default": "legacy",
                            "description": "Use single_edit with edit_types for linear peptides and simple head-to-tail rings. cyclic_nme is restricted to single N-methyl edits of simple standard rings. Fixed positions use the supplied numbering.",
                        },
                        **edit_filters,
                        "enable_canonical_point_mutants": {"type": "boolean", "default": True},
                        "enable_n_methyl_scan": {"type": "boolean", "default": True},
                        "enable_d_enantiomer_shield": {"type": "boolean", "default": True},
                        "enable_nnaa_bioisosteres": {"type": "boolean", "default": True},
                        "max_candidates": {
                            "type": "integer", "minimum": 1,
                            "description": "Pool limit. Defaults to 120 for single_edit, 60 for other scans. Use the same explicit limit when comparing enumeration and ranking.",
                        },
                    },
                    "required": ["parent_notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_propose_pareto_batch",
                "description": "Propose a strategy-diverse next-round candidate batch in BILN using PepPilot's censoring-aware Heteroscedastic Tobit-EI Gaussian Process, supporting `<`/`>` censored Kd, MIC, or PAMPA measurements.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "parent_notation": {"type": "string"},
                        "history_records": {"type": "array", "items": {"type": "object"}},
                        "feature_mode": {
                            "type": "string", "enum": list(RANK_MODES), "default": "legacy",
                            "description": "For single-edit ranking choose residue_pairs or morgan3 and specify edit_types. Choose legacy with edit_types for a same-pool six-feature control. Modes ending in _nme only scan N-methylation on standard rings. Use comparable history. Check status, warnings and ties. Unranked candidates are not recommendations.",
                        },
                        **edit_filters,
                        "max_candidates": {
                            "type": "integer", "minimum": 1, "default": 240,
                            "description": "Candidate pool limit for single-edit ranking, before batch selection.",
                        },
                        "objectives": {"type": "array", "items": {"type": "object"}},
                        "batch_size": {"type": "integer", "default": 8},
                        "fixed_positions": {"type": "array", "items": {"type": "integer"}},
                        "pH": {"type": "number", "default": 7.4},
                        "seed": {"type": "integer", "default": 42},
                    },
                    "required": ["parent_notation", "objectives"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_validate_stage",
                "description": "Execute one of the 4 independent deterministic scientific validators (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`) over hash-checked artifacts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "validator_name": {"type": "string", "enum": sorted(VALIDATOR_REGISTRY.keys())},
                        "root_dir": {"type": "string"},
                        "artifact_paths": {"type": "array", "items": {"type": "string"}},
                        "validator_spec": {"type": "object"},
                    },
                    "required": ["validator_name", "root_dir", "artifact_paths", "validator_spec"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_catalog_domain_tools",
                "description": "Inspect the 14 registered atomistic peptide computation tools (RDKit topology/conformers, Boltz, GFN-xTB, P2Rank, DiffDock, AMBER/TLEaP/OpenMM relaxation, Vina rescoring, CPMP permeability) and their source SHA-256 hashes.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "peppilot_job_profiles",
                "description": "List operator-registered controlled job profiles (`exploratory_template` with dynamic parameter slots and `production_qualified` frozen profiles).",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "peppilot_job_submit",
                "description": "Submit a zero-trust persistent scientific computation job to the PepPilot supervisor with explicit resource budgets and optional exploratory template slot_values.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "profile": {"type": "string"},
                        "input_refs": {"type": "array", "items": {"type": "string"}},
                        "idempotency_key": {"type": "string"},
                        "resources": {"type": "object"},
                        "slot_values": {"type": "object"},
                    },
                    "required": ["profile", "input_refs", "idempotency_key", "resources"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_job_manage",
                "description": "Query `status`, `collect` normalized/scientifically-validated deliverables, `cancel`, or `resume` a persistent PepPilot computation job.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["status", "collect", "cancel", "resume", "reattach"]},
                        "job_id": {"type": "string"},
                    },
                    "required": ["action", "job_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_search_skills",
                "description": "Search mounted PepPilot peptide/structural `SKILL.md` modules (including executable Heavy-CLI skills) by keyword, domain, or backend.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "default": ""},
                        "executable_only": {"type": "boolean", "default": False},
                        "limit": {"type": "integer", "default": 15},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_read_skill",
                "description": "Read the full `SKILL.md` protocol and CLI/input contract of a registered PepPilot skill.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"skill_id": {"type": "string"}},
                    "required": ["skill_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_run_skill",
                "description": "Execute a self-contained Heavy-CLI `SKILL.md` bundle (`scripts/run.py` or `entrypoint`) inside `ProcessScope` with descendant reaping, returning structured JSON + SHA-256 journal/lineage receipts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "skill_id": {"type": "string"},
                        "cli_args": {"type": "array", "items": {"type": "string"}},
                        "stdin_json": {"type": "object"},
                    },
                    "required": ["skill_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_epistemic_claim",
                "description": "Manage falsifiable scientific claims (`register`, `register_claim`, `ingest_evidence`, `rollback`, `summary`) with Anytime-Valid Tobit sequential e-values, Shiryaev-Roberts falsification, and persistent cross-session ATMS rollback.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["register", "register_claim", "ingest_evidence", "rollback", "summary"]},
                        "claim_id": {"type": "string"},
                        "statement": {"type": "string"},
                        "metric": {"type": "string", "default": "effect"},
                        "direction": {"type": "string", "enum": ["greater_than", "less_than"], "default": "greater_than"},
                        "null_threshold": {"type": "number", "default": 0.0},
                        "alt_effect_size": {"type": "number", "default": 0.5},
                        "alpha": {"type": "number", "default": 0.05},
                        "domain_scope": {"type": "object"},
                        "round_id": {"type": "string"},
                        "candidate_id": {"type": "string"},
                        "replicate_id": {"type": "string", "description": "Biological or computational replicate identifier (e.g. 'rep_1', 'rep_2') to distinguish independent replicates from network retry replays."},
                        "evidence_id": {"type": "string"},
                        "source_receipt_sha256": {"type": "string"},
                        "effect_value": {"type": "number"},
                        "obs_std": {"type": "number"},
                        "censor_flag": {"type": ["string", "null"], "enum": ["left", "right", None]},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_causal_memory",
                "description": "Interact with PepPilot's 4-Layer Causal Scientific Memory (`Working -> Episodic -> Semantic -> Procedural`): `summary`, `record_note`, `flush_working`, `record_episode`, `evaluate_experience`, or `query_reusable`.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["summary", "record_note", "flush_working", "record_episode", "evaluate_experience", "query_reusable"],
                        },
                        "note": {"type": "string"},
                        "tuple_id": {"type": "string"},
                        "experience_id": {"type": "string"},
                        "round_index": {"type": "integer"},
                        "logged_propensity": {"type": "number"},
                        "treated": {"type": "boolean"},
                        "outcome": {"type": "number"},
                        "covariates": {"type": "array", "items": {"type": "number"}},
                        "context": {"type": "object"},
                        "round_id": {"type": "string", "default": "r1"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_fork_audit",
                "description": "Compare a primary scientific score/prediction against competing methodology forks (e.g. RDKit vs Boltz conformers, DiffDock vs Vina, pH 6.0 vs 7.4) to flag 100x scale flips or sign inversions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "primary_name": {"type": "string"},
                        "primary_value": {},
                        "variants": {"type": "array", "items": {"type": "object"}},
                    },
                    "required": ["primary_name", "primary_value", "variants"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_backtrack_lineage",
                "description": "Verify tamper-evident SHA-256 `journal.jsonl` and `lineage.json` DAG integrity in a job/campaign root and backtrack full provenance for a node.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "work_dir": {"type": "string"},
                        "node_id": {"type": "string"},
                    },
                    "required": ["work_dir"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_reverse_decompose_smiles",
                "description": "Reverse-decompose an unknown cyclic/modified peptide SMILES (`dfwlab/cyclicpeptide` + RDKit amide-graph decomposer) into residue count, N-methyl count, CIP stereocenters, macrocycle ring sizes, and bRo5 properties.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"smiles": {"type": "string"}},
                    "required": ["smiles"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_mcts_optimize",
                "description": "Run multi-step Physics-Rollout MCTS (PUCT/UCB1) or Multi-Objective Pareto-Hypervolume (EHVI) MCTS over combinatorial macrocycle & bicycle modifications with RDKit 3D, dual-solvent chameleonic 3D-PSA, SPPS/cyclization feasibility, pocket docking, CPMP permeability, Tobit-EI GP, and deterministic batched parallel evaluation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "parent_notation": {"type": "string"},
                        "max_depth": {"type": "integer", "default": 3},
                        "iterations": {"type": "integer", "default": 45},
                        "top_k": {"type": "integer", "default": 8},
                        "pH": {"type": "number", "default": 7.4},
                        "fixed_positions": {"type": "array", "items": {"type": "integer"}},
                        "seed": {"type": "integer", "default": 42},
                        "rollout_mode": {
                            "type": "string",
                            "enum": ["heuristic", "rdkit_3d", "chameleonic_3d", "pocket_docking", "cpmp", "gp_surrogate", "hybrid"],
                            "default": "heuristic",
                        },
                        "selection_policy": {"type": "string", "enum": ["puct", "ucb1"], "default": "ucb1"},
                        "optimization_mode": {"type": "string", "enum": ["scalar", "pareto_ehvi"], "default": "scalar"},
                        "pareto_selection_policy": {"type": "string", "enum": ["ehvi", "pareto_ucb"], "default": "ehvi"},
                        "permeability_mode": {
                            "type": "string",
                            "enum": ["chameleonic_3d", "rdkit_3d", "cpmp", "heuristic", "auto"],
                            "default": "chameleonic_3d",
                        },
                        "reference_point": {"type": "array", "items": {"type": "number"}},
                        "ehvi_weight": {"type": "number", "default": 0.65},
                        "exploration_c": {"type": "number", "default": 1.2},
                        "batch_size": {"type": "integer", "default": 1},
                        "max_workers": {"type": "integer", "default": 1},
                        "num_conformers": {"type": "integer", "default": 4},
                        "receptor_path": {"type": "string"},
                        "target_interactions_json": {"type": "string"},
                        "pocket_docking_optimize_pose": {"type": "boolean", "default": True},
                        "cpmp_root": {"type": "string"},
                        "history_records": {"type": "array", "items": {"type": "object"}},
                        "objectives": {"type": "array", "items": {"type": "object"}},
                        "gp_uncertainty_weight": {"type": "number", "default": 0.15},
                        "max_mw": {"type": "number"},
                        "max_abs_charge": {"type": "integer"},
                    },
                    "required": ["parent_notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_synthesis_plan",
                "description": "Recommend Fmoc-SPPS coupling reagents, cleavage cocktails, cyclization/TBMB-crosslinking dilution routes, and retrieve closest experimental literature precedents from the MIT `ndharms/peptide-agent` synthesis corpus.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "notation": {"type": "string"},
                        "target_morphology": {"type": "string", "default": "solution_monomer"},
                        "top_k_literature": {"type": "integer", "default": 5},
                    },
                    "required": ["notation"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_ecosystem_bridge",
                "description": "Bridge to Boehringer-Ingelheim `pyPept` (322-monomer search), AstraZeneca `PepINVENT` (masked CHUCKLES RL/sampling formatting), `Rosetta GenKIC` (`PeptideCyclizeMover` XML), or `BindCraft` peptide binder configs.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "bridge": {"type": "string", "enum": ["pypept_monomers", "pepinvent_chuckles", "rosetta_kic", "bindcraft_peptide"]},
                        "query": {"type": "string", "default": ""},
                        "notation": {"type": "string"},
                        "mask_positions": {"type": "array", "items": {"type": "integer"}},
                        "target_pdb_path": {"type": "string"},
                        "receptor_chain": {"type": "string", "default": "A"},
                        "peptide_chain": {"type": "string", "default": "B"},
                        "hotspot_residues": {"type": "array", "items": {"type": "integer"}},
                        "cyclic_closure": {"type": "boolean", "default": True},
                    },
                    "required": ["bridge"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_build_pocket_macrocycle",
                "description": (
                    "Build a 3D explicit-hydrogen N-chloroacetyl-to-Cys thioether (`C-S-C`) or lariat macrocyclic peptide "
                    "(supporting standard residues, internal-Cys lariat tails, D-amino acids `dA..dY`, and N-methylation `meA..meY`), "
                    "apply physiological pH 7.4 side-chain ionization, optimize clash-free trans-amide 3D orientation inside a "
                    "target `.mae`/`.pdb` pocket, evaluate ProLIF residue interactions, and export Maestro `.mae` & `.sdf`."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "notation_or_sequence": {
                            "type": "string",
                            "description": "Peptide sequence or BILN string, e.g. 'QFNRIWSC', 'QFNRIWCSL' (internal-Cys lariat), or 'Q-dF-N-R-I-meW-S-C'.",
                        },
                        "receptor_path": {"type": "string", "description": "Path to receptor `.mae` or `.pdb` file."},
                        "output_dir": {"type": "string", "description": "Directory to write `<candidate_name>.mae` and `.sdf`."},
                        "target_interactions_json": {"type": "string", "description": "Optional JSON listing target pocket interactions."},
                        "candidate_name": {"type": "string", "default": "candidate"},
                        "optimize_pose": {"type": "boolean", "default": True},
                        "seed": {"type": "integer", "default": 42},
                    },
                    "required": ["notation_or_sequence", "receptor_path", "output_dir"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_protein_fold_energy",
                "description": (
                    "Macromolecule/peptide structure prediction, MSA & energy suite: run `alphafold2` (local ColabFold), "
                    "`esmfold`, `omegafold`, `mmseqs2`, local OpenMM `amber_relax` / `amber_energy`, or `evoef2`."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["alphafold2", "esmfold", "omegafold", "mmseqs2", "amber_relax", "amber_energy", "evoef2"]},
                        "sequence": {"type": "string"},
                        "msa_mode": {"type": "string", "enum": ["mmseqs2_uniref_env", "single_sequence"], "default": "mmseqs2_uniref_env"},
                        "pdb_content": {"type": "string"},
                        "structure_pdb_url": {"type": "string"},
                        "mode": {"type": "string"},
                        "binding_chain_groups": {"type": "string", "default": ""},
                        "max_iterations": {"type": "integer", "default": 200},
                        "output_pdb_path": {"type": "string"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_protein_properties",
                "description": (
                    "ESM-2 evolutionary mutation scoring (`esm2_mutations`, `esm2_matrix` with epistasis delta, `esm2_contacts`, `esm2_embeddings`) "
                    "and protein developability predictors (`netsolp`, `pptstab`, `deeptp`, `ephod`, `saprot`)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["esm2_mutations", "esm2_matrix", "esm2_contacts", "esm2_embeddings", "netsolp", "pptstab", "deeptp", "ephod", "saprot"],
                        },
                        "sequence": {"type": "string"},
                        "sequence_id": {"type": "string", "default": "query"},
                        "mutations": {"type": ["array", "string"]},
                        "candidates": {"type": "array", "items": {"type": "object"}},
                        "model_name": {"type": "string", "default": "esm2_t6_8M_UR50D"},
                        "top_k": {"type": "integer", "default": 20},
                        "structure_url": {"type": "string"},
                        "mode": {"type": "string", "default": "Thermostability"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_pdb_binding_site",
                "description": (
                    "Target structure & sequence utilities: `fetch_pdb`, `fetch_uniprot`, `extract_fasta`, `parse_chains`, "
                    "`identify_binding_sites` (ligand-adjacent pocket residues), and `find_nearby_residues` (around anchor residue)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["fetch_pdb", "fetch_uniprot", "extract_fasta", "parse_chains", "identify_binding_sites", "find_nearby_residues"]},
                        "pdb_id": {"type": "string"},
                        "uniprot_id": {"type": "string"},
                        "fasta_content": {"type": "string"},
                        "pdb_content": {"type": "string"},
                        "chain_id": {"type": "string"},
                        "center_residue_id": {"type": "integer"},
                        "ligand_resname": {"type": "string"},
                        "radius_angstrom": {"type": "number", "default": 5.0},
                        "include_content": {"type": "boolean", "default": False},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "peppilot_small_molecule_chem",
                "description": (
                    "Small-molecule, linker, warhead & peptidomimetic cheminformatics: RDKit `properties` (Ro5/Veber/bRo5/QED), "
                    "`similarity` (Morgan/MACCS Tanimoto), `substructure` (SMARTS), `conformer_3d` (ETKDGv3+MMFF94s), `admet_screen` (PAINS/bRo5), "
                    "and `interactions` (protein-ligand contacts)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["properties", "similarity", "substructure", "conformer_3d", "admet_screen", "interactions"]},
                        "smiles": {"type": "string"},
                        "query_smiles": {"type": "string"},
                        "candidate_smiles": {"type": ["string", "array"]},
                        "smiles_list": {"type": ["string", "array"]},
                        "smarts_pattern": {"type": "string"},
                        "fingerprint": {"type": "string", "enum": ["morgan", "maccs"], "default": "morgan"},
                        "threshold": {"type": "number", "default": 0.0},
                        "filters": {"type": ["string", "array"], "default": "bro5,pains"},
                        "output_format": {"type": "string", "enum": ["sdf", "pdb"], "default": "sdf"},
                        "pdb_content": {"type": "string"},
                        "ligand_resname": {"type": "string"},
                        "cutoff_angstrom": {"type": "number", "default": 4.0},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            },
        ]

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "peppilot_compile_notation":
            comp = parse_notation(
                args["notation"],
                pH=float(args.get("pH", 7.4)),
                verify_rdkit=bool(args.get("verify_rdkit", True)),
            )
            return comp.to_dict()

        if name == "peppilot_score_developability":
            comp = parse_notation(args["notation"], pH=float(args.get("pH", 7.4)), verify_rdkit=True)
            return score_macrocycle_developability(comp)

        if name == "peppilot_list_public_dbs":
            return list_public_databases()

        if name == "peppilot_query_public_db":
            db = args["database"].lower()
            inc_demo = bool(args.get("include_bundled_examples", False))
            if db == "cycpeptmpdb":
                return query_cycpeptmpdb(
                    min_length=int(args.get("min_length", 4)),
                    max_length=int(args.get("max_length", 18)),
                    assay=str(args.get("assay", "PAMPA")),
                    min_log_pe=args.get("min_log_pe", -6.0),
                    require_n_methyl=bool(args.get("require_n_methyl", False)),
                    require_d_aa=bool(args.get("require_d_aa", False)),
                    motif_query=str(args.get("query", "")),
                    limit=int(args.get("limit", 10)),
                    include_bundled_examples=inc_demo,
                )
            if db == "dbaasp":
                return query_dbaasp(
                    motif_query=str(args.get("query", "")),
                    max_length=int(args.get("max_length", 40)),
                    require_cyclic_or_disulfide=bool(args.get("require_cyclic", False)),
                    limit=int(args.get("limit", 10)),
                    include_bundled_examples=inc_demo,
                )
            if db == "chembl":
                return query_chembl_peptides(
                    str(args.get("query", "cyclosporin")),
                    limit=int(args.get("limit", 8)),
                    include_bioactivities=bool(args.get("include_bioactivities", True)),
                )
            raise ValueError(f"Unsupported public database: {db}")

        if name == "peppilot_assess_target_pdb":
            from ..jobs.target_research import assess

            raw = assess(str(args["pdb_id"]).strip())
            return json.loads(raw) if isinstance(raw, str) else raw

        if name == "peppilot_prepare_boltzgen_spec":
            res = self.generator.build_boltzgen_spec(
                target_structure_path=args["target_structure_path"],
                target_chains=list(args["target_chains"]),
                hotspot_residues=dict(args["hotspot_residues"]),
                peptide_length_range=(int(args.get("min_length", 8)), int(args.get("max_length", 16))),
                modality=str(args.get("modality", "cyclic")),
                output_dir=args["output_dir"],
                num_designs=int(args.get("num_designs", 8)),
            )
            if args.get("raw_sequences_to_project"):
                res["projected_verified_candidates"] = self.generator.project_raw_sequences_to_verified_biln(
                    list(args["raw_sequences_to_project"]),
                    modality=str(args.get("modality", "cyclic")),
                )
            return res

        if name == "peppilot_enumerate_modifications":
            return enumerate_edits(self.optimizer, args)

        if name == "peppilot_propose_pareto_batch":
            return rank_edits(self.optimizer, args)

        if name == "peppilot_validate_stage":
            root = Path(args["root_dir"]).resolve(strict=True)
            spec = dict(args["validator_spec"])
            spec["name"] = args["validator_name"]
            ident = {"adhoc_validation": True}
            refs = [
                artifact_reference(root, rel, job_id="adhoc-validate", identity=ident)
                for rel in args["artifact_paths"]
            ]
            validator = resolve_validator(spec)
            return validator(root, refs, ident)

        if name == "peppilot_catalog_domain_tools":
            rows = domain_catalog(self.repo_root)
            return {"tool_count": len(rows), "tools": rows}

        if name == "peppilot_job_profiles":
            b = self._broker()
            return {
                "status": "ok",
                "profiles": [
                    {
                        "profile_id": pid,
                        "tier": p.get("tier", "production_qualified"),
                        "method": p["method"],
                        "purpose": p.get("purpose"),
                        "approved": p.get("approved", False),
                        "inputs": p.get("inputs", []),
                        "parameter_slots": p.get("parameter_slots", {}),
                        "resource_caps": p.get("resource_caps"),
                    }
                    for pid, p in b.registry.get("profiles", {}).items()
                ],
            }

        if name == "peppilot_job_submit":
            b = self._broker()
            return b.submit(
                profile=args["profile"],
                input_refs=list(args["input_refs"]),
                idempotency_key=args["idempotency_key"],
                resources=dict(args["resources"]),
                slot_values=args.get("slot_values"),
            )

        if name == "peppilot_job_manage":
            b = self._broker()
            action = args["action"]
            jid = args["job_id"]
            return getattr(b, action)(jid)

        if name == "peppilot_search_skills":
            return self.skill_runtime.search_skills(
                query=str(args.get("query") or ""),
                executable_only=bool(args.get("executable_only", False)),
                limit=int(args.get("limit", 15)),
            )

        if name == "peppilot_read_skill":
            return {"skill_id": args["skill_id"], "markdown": self.skills.read_skill(args["skill_id"])}

        if name == "peppilot_run_skill":
            return self.skill_runtime.run_skill(
                str(args["skill_id"]),
                cli_args=list(args.get("cli_args") or []),
                stdin_json=args.get("stdin_json"),
            )

        if name == "peppilot_epistemic_claim":
            act = args["action"]
            if act in {"register", "register_claim"}:
                cid = args["claim_id"]
                if cid in self.epistemic.claims:
                    return {"status": "already_registered", "claim": self.epistemic.claims[cid].to_dict()}
                stmt = args.get("statement", cid)
                contract = ClaimContract(
                    claim_id=cid,
                    statement=stmt,
                    metric=str(args.get("metric", "effect")),
                    direction=str(args.get("direction", "greater_than")),
                    null_threshold=float(args.get("null_threshold", 0.0)),
                    alt_effect_size=float(args.get("alt_effect_size", 0.5)),
                    alpha=float(args.get("alpha", 0.05)),
                    scope=dict(args.get("domain_scope") or {}),
                )
                node = self.epistemic.register_claim(contract)
                self.epistemic.save(self.epistemic_path)
                self.lineage.save(self.lineage_path)
                return {"status": "registered", "claim": node.to_dict()}
            if act == "ingest_evidence":
                import hashlib as _hl

                rid = str(args.get("round_id", "r1"))
                val = float(args.get("effect_value", 0.0))
                metric_name = str(args.get("metric", "effect"))
                cand_id = str(args.get("candidate_id") or f"cand_{rid}")
                rep_id = str(args.get("replicate_id") or "rep_1")
                c_flag = args.get("censor_flag")
                explicit_sha = str(args.get("source_receipt_sha256") or "").strip()
                identity_key = json.dumps(
                    {
                        "claim_id": args.get("claim_id"),
                        "round_id": rid,
                        "candidate_id": cand_id,
                        "replicate_id": rep_id,
                        "metric": metric_name,
                        "value": val,
                        "censor_flag": c_flag,
                        "source_sha": explicit_sha,
                    },
                    sort_keys=True,
                )
                sha = explicit_sha or _hl.sha256(identity_key.encode("utf-8")).hexdigest()
                ev_id = str(args.get("evidence_id") or f"ev_{sha[:16]}")
                if ev_id in self.epistemic.evidence_packets:
                    # Idempotent network retry replay: return existing state without re-multiplying e-values!
                    return {
                        "status": "idempotent_replay_ignored",
                        "evidence_id": ev_id,
                        "claims": {k: v.to_dict() for k, v in self.epistemic.claims.items()},
                    }
                pkt = EvidencePacket(
                    evidence_id=ev_id,
                    source_receipt_sha256=sha,
                    observations=[
                        EvidenceObservation(
                            candidate_id=cand_id,
                            metric=metric_name,
                            value=val,
                            obs_std=float(args["obs_std"]) if args.get("obs_std") is not None else None,
                            censor_flag=c_flag,
                        )
                    ],
                    assumptions={rid},
                )
                res = self.epistemic.ingest_evidence(pkt, claim_ids=[args["claim_id"]] if args.get("claim_id") else None)
                self.epistemic.save(self.epistemic_path)
                self.lineage.save(self.lineage_path)
                return {k: v.to_dict() for k, v in res.items()}
            if act == "rollback":
                rid = str(args.get("round_id", "r1"))
                out_rb = self.epistemic.invalidate_assumption(rid, reason="contaminated_or_invalidated_round")
                self.epistemic.save(self.epistemic_path)
                self.memory.rollback_contaminated_assumption(rid, reason="contaminated_or_invalidated_round")
                self.memory.save(self.memory_path)
                self.lineage.save(self.lineage_path)
                return out_rb
            if act == "summary":
                return self.epistemic.summary()
            raise ValueError(f"Unsupported epistemic action: {act}")

        if name == "peppilot_causal_memory":
            act = args["action"]
            if act == "record_note":
                self.memory.record_working_note(str(args.get("note", "")))
                self.memory.save(self.memory_path)
                return {"status": "recorded", "working": self.memory.working.to_dict()}
            if act == "flush_working":
                res_fl = self.memory.flush_working_to_episodic()
                self.memory.save(self.memory_path)
                return res_fl
            if act == "record_episode":
                import re as _re_num

                exp_id = str(args.get("experience_id", "exp_default"))
                rid = str(args.get("round_id", "r1"))
                if "round_index" in args and args["round_index"] is not None:
                    r_idx = int(args["round_index"])
                else:
                    m_r = _re_num.search(r"(\d+)", rid)
                    r_idx = int(m_r.group(1)) if m_r else 1
                raw_prop = args.get("logged_propensity")
                prop_val = None if raw_prop is None else float(raw_prop)
                tup_id = str(args.get("tuple_id") or f"tup_{rid}_{len(self.memory.causal_engine.tuples) + 1}")
                tup = CausalObservationTuple(
                    tuple_id=tup_id,
                    experience_id=exp_id,
                    round_index=r_idx,
                    covariates=[float(x) for x in (args.get("covariates") or [1.0])],
                    treatment=1 if args.get("treated", True) else 0,
                    logged_propensity=prop_val,
                    outcome=float(args.get("outcome", 0.0)),
                    context=dict(args.get("context") or {}),
                    assumptions={rid},
                )
                self.memory.record_causal_episode(tup)
                self.memory.save(self.memory_path)
                return {
                    "status": "recorded_causal_tuple",
                    "tuple_id": tup.tuple_id,
                    "round_index": r_idx,
                    "logged_propensity": prop_val,
                    "propensity_note": "unrecorded_observational_propensity_estimated_via_ridge" if prop_val is None else "explicit_logged_propensity",
                }
            if act == "evaluate_experience":
                est = self.memory.causal_engine.evaluate_experience(str(args["experience_id"]))
                return est.to_dict()
            if act == "query_reusable":
                arts = self.memory.query_reusable_procedural(current_context=dict(args.get("context") or {}))
                return {"reusable_artifacts": [a.to_dict() for a in arts]}
            return self.memory.summary()

        if name == "peppilot_fork_audit":
            variants = [ForkVariant(**v) for v in args["variants"]]
            audit = evaluate_forks(
                primary_name=args["primary_name"],
                primary_value=args["primary_value"],
                variants=variants,
            )
            return {**audit, "markdown": format_markdown_report(audit)}

        if name == "peppilot_backtrack_lineage":
            wdir = Path(args["work_dir"]).resolve(strict=True)
            out: dict[str, Any] = {"work_dir": str(wdir)}
            for j_name in ("journal.jsonl", "mcp_journal.jsonl"):
                j_path = wdir / j_name
                if j_path.is_file() and j_path.stat().st_size > 0:
                    first = json.loads(j_path.read_text(encoding="utf-8").splitlines()[0])
                    journal = ScientificJournal(j_path, run_id=first["run_id"])
                    out["journal"] = {"file": j_name, "verified": True, **journal.summary()}
                    break
            l_path = wdir / "lineage.json"
            if l_path.is_file():
                lg = LineageGraph.load(l_path)
                out["lineage_integrity"] = lg.verify_integrity()
                if args.get("node_id") and args["node_id"] in lg.nodes:
                    out["provenance_chain"] = lg.trace_provenance(args["node_id"])
            return out

        if name == "peppilot_reverse_decompose_smiles":
            return reverse_decompose_cyclic_smiles(args["smiles"])

        if name == "peppilot_mcts_optimize":
            return run_mcts_macrocycle_optimization(
                args["parent_notation"],
                max_depth=int(args.get("max_depth", 3)),
                iterations=int(args.get("iterations", 45)),
                top_k=int(args.get("top_k", 8)),
                pH=float(args.get("pH", 7.4)),
                fixed_positions=args.get("fixed_positions"),
                seed=int(args.get("seed", 42)),
                rollout_mode=str(args.get("rollout_mode", "heuristic")),
                selection_policy=str(args.get("selection_policy", "ucb1")),
                optimization_mode=str(args.get("optimization_mode", "scalar")),
                pareto_selection_policy=str(args.get("pareto_selection_policy", "ehvi")),
                permeability_mode=str(args.get("permeability_mode", "chameleonic_3d")),
                reference_point=args.get("reference_point"),
                ehvi_weight=float(args.get("ehvi_weight", 0.65)),
                exploration_c=float(args.get("exploration_c", 1.2)),
                batch_size=int(args.get("batch_size", 1)),
                max_workers=int(args.get("max_workers", 1)),
                num_conformers=int(args.get("num_conformers", 4)),
                receptor_path=args.get("receptor_path"),
                target_interactions_json=args.get("target_interactions_json"),
                pocket_docking_optimize_pose=bool(args.get("pocket_docking_optimize_pose", True)),
                cpmp_root=str(args.get("cpmp_root", "")),
                history_records=args.get("history_records"),
                objectives=args.get("objectives"),
                gp_uncertainty_weight=float(args.get("gp_uncertainty_weight", 0.15)),
                max_mw=float(args["max_mw"]) if args.get("max_mw") is not None else None,
                max_abs_charge=int(args["max_abs_charge"]) if args.get("max_abs_charge") is not None else None,
            )

        if name == "peppilot_synthesis_plan":
            return recommend_synthesis_and_assembly_conditions(
                args["notation"],
                target_morphology=str(args.get("target_morphology", "solution_monomer")),
                top_k_literature=int(args.get("top_k_literature", 5)),
            )

        if name == "peppilot_ecosystem_bridge":
            b_kind = args["bridge"]
            if b_kind == "pypept_monomers":
                return search_pypept_monomers(str(args.get("query", "")))
            if b_kind == "pepinvent_chuckles":
                return build_pepinvent_chuckles_query(
                    args["notation"],
                    mask_positions=list(args.get("mask_positions") or [1]),
                )
            return build_rosetta_kic_and_bindcraft_protocols(
                mode=b_kind,
                target_pdb_path=args.get("target_pdb_path"),
                receptor_chain=str(args.get("receptor_chain", "A")),
                peptide_chain=str(args.get("peptide_chain", "B")),
                hotspot_residues=args.get("hotspot_residues"),
                cyclic_closure=bool(args.get("cyclic_closure", True)),
            )

        if name == "peppilot_build_pocket_macrocycle":
            return build_and_dock_pocket_macrocycle(
                notation_or_sequence=str(args["notation_or_sequence"]),
                receptor_path=str(args["receptor_path"]),
                output_dir=str(args["output_dir"]),
                target_interactions_json=args.get("target_interactions_json"),
                candidate_name=str(args.get("candidate_name", "candidate")),
                optimize_pose=bool(args.get("optimize_pose", True)),
                seed=int(args.get("seed", 42)),
            )

        if name == "peppilot_protein_fold_energy":
            from ..protein import (
                compute_structure_energy,
                evoef2_calculate_energy,
                mmseqs2_generate_msa,
                omegafold_predict_structure,
                predict_structure_esmfold,
                relax_structure_amber,
                run_local_alphafold2,
            )

            act = str(args["action"]).lower()
            if act == "alphafold2":
                return run_local_alphafold2(args["sequence"], msa_mode=args.get("msa_mode", "mmseqs2_uniref_env"))
            if act == "esmfold":
                return predict_structure_esmfold(args["sequence"], output_pdb_path=args.get("output_pdb_path"))
            if act == "omegafold":
                return omegafold_predict_structure(args["sequence"])
            if act == "mmseqs2":
                return mmseqs2_generate_msa(args["sequence"], mode=args.get("mode") or "unpaired")
            if act == "amber_relax":
                return relax_structure_amber(args["pdb_content"], max_iterations=int(args.get("max_iterations", 200)), output_pdb_path=args.get("output_pdb_path"))
            if act == "amber_energy":
                return compute_structure_energy(args["pdb_content"])
            if act == "evoef2":
                return evoef2_calculate_energy(args["structure_pdb_url"], mode=args.get("mode") or "Stability", binding_chain_groups=args.get("binding_chain_groups", ""))
            raise ValueError(f"Unsupported peppilot_protein_fold_energy action: {act}")

        if name == "peppilot_protein_properties":
            from ..protein import (
                deeptp_predict_protein_properties,
                ephod_predict_optimal_ph,
                evaluate_mutation_matrix_with_esm2,
                evaluate_mutations_with_esm2,
                extract_protein_embeddings_with_esm2,
                netsolp_predict_solubility,
                pptstab_predict_tm,
                predict_protein_contacts_with_esm2,
                saprot_predict_function,
            )

            act = str(args["action"]).lower()
            if act == "esm2_mutations":
                return evaluate_mutations_with_esm2(args["sequence"], args["mutations"], model_name=args.get("model_name", "esm2_t6_8M_UR50D"))
            if act == "esm2_matrix":
                return evaluate_mutation_matrix_with_esm2(args["candidates"], model_name=args.get("model_name", "esm2_t6_8M_UR50D"))
            if act == "esm2_contacts":
                return predict_protein_contacts_with_esm2(args["sequence"], top_k=int(args.get("top_k", 20)), model_name=args.get("model_name", "esm2_t6_8M_UR50D"))
            if act == "esm2_embeddings":
                return extract_protein_embeddings_with_esm2(args["sequence"], model_name=args.get("model_name", "esm2_t6_8M_UR50D"))
            if act == "netsolp":
                return netsolp_predict_solubility(args.get("sequence_id", "query"), args["sequence"])
            if act == "pptstab":
                return pptstab_predict_tm(args.get("sequence_id", "query"), args["sequence"])
            if act == "deeptp":
                return deeptp_predict_protein_properties(args.get("sequence_id", "query"), args["sequence"])
            if act == "ephod":
                return ephod_predict_optimal_ph(args.get("sequence_id", "query"), args["sequence"])
            if act == "saprot":
                return saprot_predict_function(args["structure_url"], mode=args.get("mode", "Thermostability"), sequence=args.get("sequence", ""))
            raise ValueError(f"Unsupported peppilot_protein_properties action: {act}")

        if name == "peppilot_pdb_binding_site":
            from ..protein import (
                extract_sequence_from_fasta,
                fetch_pdb_structure,
                fetch_sequence_by_uniprot_id,
                find_binding_site_residues,
                identify_binding_sites,
                parse_pdb_chains,
            )

            act = str(args["action"]).lower()
            if act == "fetch_pdb":
                return fetch_pdb_structure(args["pdb_id"], include_content=bool(args.get("include_content", False)))
            if act == "fetch_uniprot":
                return fetch_sequence_by_uniprot_id(args["uniprot_id"])
            if act == "extract_fasta":
                return extract_sequence_from_fasta(args["fasta_content"])
            if act == "parse_chains":
                return parse_pdb_chains(args["pdb_content"], chain_id=args.get("chain_id"))
            if act == "identify_binding_sites":
                return identify_binding_sites(args["pdb_content"], radius_angstrom=float(args.get("radius_angstrom", 5.0)), ligand_resname=args.get("ligand_resname"))
            if act == "find_nearby_residues":
                return find_binding_site_residues(args["pdb_content"], chain_id=args["chain_id"], center_residue_id=int(args["center_residue_id"]), radius_angstrom=float(args.get("radius_angstrom", 5.0)))
            raise ValueError(f"Unsupported peppilot_pdb_binding_site action: {act}")

        if name == "peppilot_small_molecule_chem":
            from ..chemistry.small_molecule import (
                analyze_protein_ligand_interactions,
                compute_molecular_properties,
                compute_molecular_similarity,
                generate_3d_conformation,
                predict_admet_properties,
                search_substructure,
            )

            act = str(args["action"]).lower()
            if act == "properties":
                return compute_molecular_properties(args["smiles"])
            if act == "similarity":
                return compute_molecular_similarity(args["query_smiles"], args["candidate_smiles"], fingerprint=args.get("fingerprint", "morgan"), threshold=float(args.get("threshold", 0.0)))
            if act == "substructure":
                return search_substructure(args["smiles_list"], args["smarts_pattern"])
            if act == "conformer_3d":
                return generate_3d_conformation(args["smiles"], output_format=args.get("output_format", "sdf"))
            if act == "admet_screen":
                return predict_admet_properties(list(args["smiles_list"]) if isinstance(args["smiles_list"], list) else [args["smiles_list"]], filters=args.get("filters", "bro5,pains"))
            if act == "interactions":
                return analyze_protein_ligand_interactions(args["pdb_content"], ligand_resname=args.get("ligand_resname"), cutoff_angstrom=float(args.get("cutoff_angstrom", 4.0)))
            raise ValueError(f"Unsupported peppilot_small_molecule_chem action: {act}")

        raise KeyError(f"Unknown MCP tool: {name}")

    def handle_rpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            self.initialized = True
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or PROTOCOL_VERSION)
            negotiated = client_ver if client_ver in SUPPORTED_VERSIONS else PROTOCOL_VERSION
            self.initialized = True
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"listChanged": False}},
                    "serverInfo": {"name": "peppilot-mcp", "version": "0.3.2"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.tool_definitions()}}
        if method == "resources/list":
            res_list = [
                {
                    "uri": f"peppilot://skills/{s['id']}",
                    "name": s["name"],
                    "description": s["description"],
                    "mimeType": "text/markdown",
                }
                for s in self.skills.list_skills()
            ]
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": res_list}}
        if method == "resources/read":
            uri = str(params.get("uri", ""))
            if uri.startswith("peppilot://skills/"):
                sid = uri.removeprefix("peppilot://skills/")
                md = self.skills.read_skill(sid)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": md}]},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"}}
        if method == "tools/call":
            t_name = str(params.get("name", ""))
            t_args = dict(params.get("arguments") or {})
            try:
                payload = self.call_tool(t_name, t_args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
                err_payload = {"error": type(exc).__name__, "message": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                }
        if msg_id is not None:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return None

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_rpc(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="peppilot-mcp", description="PepPilot MCP 2025-11-25 stdio server")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--skills-dir", action="append", default=None)
    parser.add_argument("--registry", default=None)
    parser.add_argument("--job-root", default=None)
    args = parser.parse_args(argv)
    server = PepPilotMCPServer(
        repo_root=args.repo_root,
        skill_roots=args.skills_dir,
        registry_path=args.registry,
        job_root=args.job_root,
    )
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
