"""PepPilot unified command-line interface (`peppilot`).

Supports BOTH:
1. Open-source OpenAI Codex CLI / Claude Code integration via MCP 2025-11-25 (`peppilot mcp`);
2. Standalone pure-Python Autonomous Agent Runtime (`peppilot agent`) supporting ANY OpenAI-compatible
   LLM endpoint (`--base-url`, `--model`, `--api-key-env`, `--env-file`: DeepSeek, Volcengine Ark,
   local vLLM/SGLang/Ollama Qwen/Llama, OpenRouter, OpenAI);
3. Direct scientific subcommands (`doctor`, `compile`, `optimize`, `dbs`, `synthesis`, `mcts`, `decompose`, `catalog`, `submit`, `status`, `collect`, `cancel`, `resume`).
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from .chemistry.notation import parse_notation
from .datasets.hub import (
    list_public_databases,
    query_chembl_peptides,
    query_cycpeptmpdb,
    query_dbaasp,
)
from .design.edit_inputs import (
    EDIT_TYPES, FILTERS, RANK_MODES, SCAN_MODES, enumerate_edits, is_single_edit_batch, rank_edits,
)
from .design.generators import MonomerOptimizationEngine, score_macrocycle_developability
from .infra.bus.skill_loader import SkillRegistry
from .jobs.broker import Broker
from .jobs.catalog import catalog as domain_catalog


def _resolve_default_skill_roots(repo_root: Path) -> list[Path]:
    """Locate the 3-tier skill directories from source checkout first, falling back to packaged wheel assets."""
    tiers = [
        ("skills", "native"),
        ("skills", "adapters"),
        ("skills", "community", "adaptyvbio"),
    ]
    repo_dirs = [repo_root.joinpath(*parts) for parts in tiers]
    try:
        if all(p.is_dir() for p in repo_dirs):
            return repo_dirs
    except OSError:
        pass
    pkg_assets = Path(__file__).resolve().parent
    if pkg_assets.name in {"mcp", "agent", "bus"}:
        pkg_root = Path(__file__).resolve().parents[1] if pkg_assets.name in {"mcp", "agent"} else Path(__file__).resolve().parents[2]
    else:
        pkg_root = pkg_assets
    wheel_dirs = [pkg_root.joinpath("assets", *parts) for parts in tiers]
    out: list[Path] = []
    for r_dir, w_dir in zip(repo_dirs, wheel_dirs):
        try:
            if r_dir.is_dir():
                out.append(r_dir)
                continue
        except OSError:
            pass
        try:
            if w_dir.is_dir():
                out.append(w_dir)
        except OSError:
            pass
    return out


def _doctor_report(repo_root: Path) -> dict[str, Any]:
    pkgs = {}
    for pkg, mod_name in [
        ("rdkit", "rdkit"),
        ("openmm", "openmm"),
        ("biopython", "Bio"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pydantic", "pydantic"),
        ("PyYAML", "yaml"),
        ("boltz", "boltz"),
        ("torch", "torch"),
    ]:
        try:
            __import__(mod_name)
            try:
                pkgs[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                pkgs[pkg] = "installed"
        except Exception:
            pkgs[pkg] = None

    env_bin = Path(sys.executable).resolve().parent
    binaries = {}
    for b in ["codex", "xtb", "vina", "tleap", "antechamber", "obabel", "boltz", "boltzgen", "p2rank", "docker", "apptainer"]:
        found = shutil.which(b)
        if not found and (env_bin / b).is_file():
            found = str(env_bin / b)
        if not found and b == "boltzgen":
            env_bg = shutil.which(str(__import__("os").environ.get("PEPPILOT_BOLTZGEN_BIN", "")))
            if env_bg:
                found = env_bg
        if not found and b == "p2rank":
            env_p2 = shutil.which(str(__import__("os").environ.get("PEPPILOT_P2RANK_BIN", "")))
            if env_p2:
                found = env_p2
        binaries[b] = found

    tools = domain_catalog(repo_root)
    skills = SkillRegistry(_resolve_default_skill_roots(repo_root))
    all_skills = skills.list_skills()
    exec_skills = [s for s in all_skills if s.get("entrypoint")]
    dbs = list_public_databases()
    try:
        is_src = (repo_root / "skills" / "native").is_dir()
    except OSError:
        is_src = False
    return {
        "peppilot_version": "0.3.2",
        "agent_runtimes": ["openai-codex-cli (MCP 2025-11-25)", "peppilot-native-python-agent (any OpenAI-compatible LLM)"],
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "repo_root": str(repo_root),
        "install_mode": "source_checkout" if is_src else "wheel_package",
        "agents_md_present": (repo_root / "AGENTS.md").is_file() or (Path(__file__).resolve().parent / "assets" / "AGENTS.md").is_file(),
        "registered_domain_tools": len(tools),
        "mounted_skills_total": len(all_skills),
        "executable_heavy_cli_skills": len(exec_skills),
        "public_peptide_databases": dbs["database_count"],
        "local_cycpeptmpdb": dbs["local_cycpeptmpdb_mounted"],
        "packages": pkgs,
        "executables": binaries,
        "codex_mcp_command": f"codex mcp add peppilot -- {sys.executable} -m peppilot.mcp.server --repo-root {repo_root}",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="peppilot",
        description="PepPilot: Evidence-Grounded Peptide, Macrocycle & Bicyclic Discovery OS",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Audit scientific packages, Heavy-CLI skills, public DBs, and Codex readiness")
    p_doc.add_argument("--source-root", default=None)

    p_comp = sub.add_parser("compile", help="Compile BILN / HELM / sequence into RDKit-verified chemical_spec & developability")
    p_comp.add_argument("notation", help="BILN, HELM v2, or sequence string")
    p_comp.add_argument("--pH", type=float, default=7.4)
    p_comp.add_argument("--developability", action="store_true")

    p_opt = sub.add_parser("optimize", help="Enumerate anchor-protected monomer modifications or GP Pareto batch")
    p_opt.add_argument("notation", help="Parent BILN or HELM notation")
    p_opt.add_argument("--pH", type=float, help="Override the history file pH (default 7.4)")
    p_opt.add_argument("--max-candidates", type=int, help="Pool limit (default 120 for single_edit enumeration, 40 for other scans, 240 for single-edit ranking)")
    p_opt.add_argument("--history-json", help="Rank using a JSON object with history or history_records and objectives")
    p_opt.add_argument("--scan-mode", choices=SCAN_MODES, help="Enumeration only. Use single_edit for edit filters")
    p_opt.add_argument("--feature-mode", choices=RANK_MODES, help="Ranking only. Use residue_pairs or morgan3 for single edits")
    p_opt.add_argument("--edit-types", nargs="+", choices=EDIT_TYPES, help="Single-edit strategies (space separated)")
    p_opt.add_argument("--canonical-subset", help="One-letter replacement targets, e.g. AF")
    p_opt.add_argument("--nnaa-subset", nargs="+", help="Registered replacement codes, e.g. Aib Nle")
    p_opt.add_argument("--fixed-positions", type=int, nargs="+", help="One-based positions in supplied notation")
    p_opt.add_argument("--batch-size", type=int, help="Override the history file batch size (default 8)")

    p_dbs = sub.add_parser("dbs", help="List or query the 12 harmonized public peptide databases (CycPeptMPDB, DBAASP, ChEMBL)")
    p_dbs.add_argument("--query-db", choices=["cycpeptmpdb", "dbaasp", "chembl"], default=None)
    p_dbs.add_argument("--motif", default="")
    p_dbs.add_argument("--assay", default="PAMPA")
    p_dbs.add_argument("--min-log-pe", type=float, default=-5.5)
    p_dbs.add_argument("--limit", type=int, default=8)

    p_ag = sub.add_parser("agent", help="Run standalone pure-Python PepPilotAgent with ANY OpenAI-compatible LLM")
    p_ag.add_argument("query", help="Scientific peptide research or design request")
    p_ag.add_argument("--model", default=None, help="Model ID e.g. deepseek-chat, qwen3-32b, gpt-4.1")
    p_ag.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint e.g. http://localhost:8000/v1 or https://api.deepseek.com/v1")
    p_ag.add_argument("--api-key-env", default=None, help="Env var holding API key e.g. DEEPSEEK_API_KEY or HUOSHYAN_API_KEY")
    p_ag.add_argument("--env-file", default=None, help="Optional .env file path")
    p_ag.add_argument("--work-dir", default=".peppilot_runs/default")
    p_ag.add_argument("--max-steps", type=int, default=10)
    p_ag.add_argument("--allow-cloud-fallback", action="store_true", help="Explicitly permit failing over to secondary cloud API keys on error")

    p_syn = sub.add_parser("synthesis", help="Recommend SPPS coupling/cleavage/cyclization routes + literature precedents")
    p_syn.add_argument("notation", help="BILN / HELM / sequence")
    p_syn.add_argument("--morphology", default="solution_monomer")

    p_mcts = sub.add_parser("mcts", help="Run multi-step Physics-Rollout or Pareto-EHVI MCTS macrocycle optimization")
    p_mcts.add_argument("notation", help="Parent BILN / HELM")
    p_mcts.add_argument("--depth", type=int, default=3)
    p_mcts.add_argument("--iterations", type=int, default=45)
    p_mcts.add_argument(
        "--rollout-mode",
        default="heuristic",
        choices=["heuristic", "rdkit_3d", "chameleonic_3d", "pocket_docking", "cpmp", "gp_surrogate", "hybrid"],
    )
    p_mcts.add_argument("--selection-policy", default="ucb1", choices=["puct", "ucb1"])
    p_mcts.add_argument("--optimization-mode", default="scalar", choices=["scalar", "pareto_ehvi"])
    p_mcts.add_argument("--pareto-policy", default="ehvi", choices=["ehvi", "pareto_ucb"])
    p_mcts.add_argument(
        "--permeability-mode",
        default="chameleonic_3d",
        choices=["chameleonic_3d", "rdkit_3d", "cpmp", "heuristic", "auto"],
    )
    p_mcts.add_argument("--reference-point", type=float, nargs="+", default=None)
    p_mcts.add_argument("--num-conformers", type=int, default=4)
    p_mcts.add_argument("--batch-size", type=int, default=1)
    p_mcts.add_argument("--workers", type=int, default=1)
    p_mcts.add_argument("--receptor", default=None)
    p_mcts.add_argument("--target-interactions", default=None)
    p_mcts.add_argument("--seed", type=int, default=42)

    p_cham = sub.add_parser(
        "chameleonicity",
        help="Compute dual-solvent 3D-PSA macrocycle chameleonicity (water vs CHCl3/hexane) or benchmark PAMPA CSV",
    )
    p_cham.add_argument("smiles", nargs="?", default=None, help="Isomeric or canonical SMILES (omit when using --pampa-csv)")
    p_cham.add_argument("--num-conformers", type=int, default=16)
    p_cham.add_argument("--energy-window-kcal", type=float, default=5.0)
    p_cham.add_argument("--backend", default="rdkit_mmff_dielectric", choices=["rdkit_mmff_dielectric", "xtb_gfn2_alpb", "auto"])
    p_cham.add_argument("--apolar-solvent", default="chcl3", choices=["chcl3", "hexane"])
    p_cham.add_argument("--include-hexane", action="store_true")
    p_cham.add_argument("--seed", type=int, default=20260401)
    p_cham.add_argument("--pampa-csv", default=None, help="Optional CycPeptMPDB / CPMP PAMPA CSV or CSV.GZ for benchmark mode")
    p_cham.add_argument("--metric", default="delta_3d_psa_A2")
    p_cham.add_argument("--max-records", type=int, default=None)
    p_cham.add_argument("--workers", type=int, default=1)
    p_cham.add_argument("--stratify-by", default=None)

    p_rev = sub.add_parser("decompose", help="Reverse-decompose cyclic/modified peptide SMILES into monomers & ring graph")
    p_rev.add_argument("smiles", help="Isomeric or canonical SMILES")

    p_cat = sub.add_parser("catalog", help="List the 14 hash-pinned peptide computation tools")
    p_cat.add_argument("--source-root", default=None)

    p_mcp = sub.add_parser("mcp", help="Run PepPilot MCP 2025-11-25 stdio server or register with Codex CLI")
    p_mcp.add_argument("--repo-root", default=None)
    p_mcp.add_argument("--registry", default=None)
    p_mcp.add_argument("--job-root", default=None)
    p_mcp.add_argument("--skills-dir", action="append", default=None)
    p_mcp.add_argument("--print-codex-cmd", action="store_true")
    p_mcp.add_argument("--install-codex", action="store_true")

    for name in ("submit", "status", "collect", "cancel", "resume", "reattach"):
        p_job = sub.add_parser(name, help=f"Controlled job action: {name}")
        p_job.add_argument("--root", required=True)
        p_job.add_argument("--registry", required=True)
        if name == "submit":
            p_job.add_argument("--request", required=True)
        else:
            p_job.add_argument("--job-id", required=True)

    args = parser.parse_args(argv)
    default_root = Path(__file__).resolve().parents[2]

    if args.cmd == "doctor":
        root = Path(args.source_root).resolve() if args.source_root else default_root
        print(json.dumps(_doctor_report(root), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "compile":
        comp = parse_notation(args.notation, pH=args.pH, verify_rdkit=True)
        out = comp.to_dict()
        if args.developability:
            out["developability"] = score_macrocycle_developability(comp)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "optimize":
        eng = MonomerOptimizationEngine()
        options = {}
        if args.history_json:
            options = json.loads(Path(args.history_json).read_text(encoding="utf-8"))
            if not isinstance(options, dict):
                parser.error("--history-json must contain an object")
            if "history" in options:
                history = options.pop("history")
                if "history_records" in options and history != options["history_records"]:
                    parser.error("Conflicting history and history_records")
                options["history_records"] = history
            options.setdefault("objectives", [{"name": "score", "direction": "maximize"}])
            if args.batch_size is not None:
                options["batch_size"] = args.batch_size
        # Preserve the complete ranking payload for shared validation. Apply
        # only explicitly provided flags so defaults cannot mask file values.
        options["parent_notation"] = args.notation
        for key in (*FILTERS, "feature_mode", "scan_mode", "max_candidates", "fixed_positions", "pH"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        try:
            if args.history_json:
                # This CLI flag historically applied only to enumeration.
                if not is_single_edit_batch(options) and options.get("feature_mode", "legacy") == "legacy":
                    options.pop("max_candidates", None)
                res = rank_edits(eng, options)
            else:
                res = enumerate_edits(eng, options, default_limit=40)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "dbs":
        if args.query_db == "cycpeptmpdb":
            res = query_cycpeptmpdb(assay=args.assay, min_log_pe=args.min_log_pe, motif_query=args.motif, limit=args.limit)
        elif args.query_db == "dbaasp":
            res = query_dbaasp(motif_query=args.motif, limit=args.limit)
        elif args.query_db == "chembl":
            res = query_chembl_peptides(args.motif or "cyclosporin", limit=args.limit)
        else:
            res = list_public_databases()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "agent":
        from .agent.runtime import PepPilotAgent, build_flexible_llm_client

        client = build_flexible_llm_client(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            env_file=args.env_file,
            allow_fallback=bool(args.allow_cloud_fallback),
        )
        agent = PepPilotAgent(llm_client=client, work_dir=args.work_dir, repo_root=default_root, max_steps=args.max_steps)
        res = agent.run(args.query)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "synthesis":
        from .ecosystem import recommend_synthesis_and_assembly_conditions

        res = recommend_synthesis_and_assembly_conditions(args.notation, target_morphology=args.morphology)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "mcts":
        from .ecosystem import run_mcts_macrocycle_optimization

        res = run_mcts_macrocycle_optimization(
            args.notation,
            max_depth=args.depth,
            iterations=args.iterations,
            rollout_mode=args.rollout_mode,
            selection_policy=args.selection_policy,
            optimization_mode=args.optimization_mode,
            pareto_selection_policy=args.pareto_policy,
            permeability_mode=args.permeability_mode,
            reference_point=args.reference_point,
            num_conformers=args.num_conformers,
            batch_size=args.batch_size,
            max_workers=args.workers,
            receptor_path=args.receptor,
            target_interactions_json=args.target_interactions,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "chameleonicity":
        from .chemistry.chameleonicity import (
            benchmark_pampa_correlation,
            compute_macrocycle_chameleonicity,
            load_pampa_dataset,
        )

        if args.pampa_csv:
            recs = load_pampa_dataset(args.pampa_csv, max_records=args.max_records)
            res = benchmark_pampa_correlation(
                recs,
                metric=args.metric,
                num_conformers=args.num_conformers,
                energy_window_kcal=args.energy_window_kcal,
                random_seed=args.seed,
                backend=args.backend,
                apolar_solvent=args.apolar_solvent,
                include_hexane=bool(args.include_hexane),
                max_workers=args.workers,
                stratify_by=args.stratify_by,
            )
        else:
            if not args.smiles:
                parser.error("chameleonicity requires a SMILES positional argument or --pampa-csv.")
            res = compute_macrocycle_chameleonicity(
                args.smiles,
                num_conformers=args.num_conformers,
                energy_window_kcal=args.energy_window_kcal,
                random_seed=args.seed,
                backend=args.backend,
                apolar_solvent=args.apolar_solvent,
                include_hexane=bool(args.include_hexane),
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "decompose":
        from .ecosystem import reverse_decompose_cyclic_smiles

        res = reverse_decompose_cyclic_smiles(args.smiles)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "catalog":
        root = Path(args.source_root).resolve() if args.source_root else default_root
        print(json.dumps(domain_catalog(root), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "mcp":
        root = Path(args.repo_root).resolve() if args.repo_root else default_root
        cmd_parts = ["codex", "mcp", "add", "peppilot", "--", sys.executable, "-m", "peppilot.mcp.server", "--repo-root", str(root)]
        if args.registry:
            cmd_parts += ["--registry", str(Path(args.registry).resolve())]
        if args.job_root:
            cmd_parts += ["--job-root", str(Path(args.job_root).resolve())]
        if args.print_codex_cmd:
            print(" ".join(cmd_parts))
            return 0
        if args.install_codex:
            codex_bin = shutil.which("codex")
            if not codex_bin:
                print("Error: `codex` binary not found on PATH.", file=sys.stderr)
                return 1
            subprocess.run(["codex", "mcp", "remove", "peppilot"], capture_output=True)
            completed = subprocess.run(cmd_parts, check=False, text=True, capture_output=True)
            sys.stdout.write(completed.stdout)
            sys.stderr.write(completed.stderr)
            return completed.returncode
        from .mcp.server import PepPilotMCPServer

        srv = PepPilotMCPServer(
            repo_root=root,
            skill_roots=args.skills_dir,
            registry_path=args.registry,
            job_root=args.job_root,
        )
        srv.serve_stdio()
        return 0

    broker = Broker(args.root, args.registry)
    if args.cmd == "submit":
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
        out = broker.submit(
            profile=req["profile"],
            input_refs=req["input_refs"],
            idempotency_key=req["idempotency_key"],
            resources=req["resources"],
            slot_values=req.get("slot_values"),
        )
    else:
        out = getattr(broker, args.cmd)(args.job_id)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
