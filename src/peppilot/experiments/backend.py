"""Real, budgeted development backend. No synthetic LLM or assay fallback."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

from ..agent.design_state import DesignAction, DesignState, DesignTask
from ..chemistry.notation import CompiledPeptide, parse_notation
from ..design.generators import _rebuild_biln_with_replacement, detect_crosslink_anchors
from ..design.mcts_physics import SearchBudgetExhausted, run_physics_mcts_macrocycle_optimization
from ..design.single_edit import _changes
from ..infra.core.llm import LLMConfig, ResilientLLMClient, load_env_file
from .budget import BudgetExceeded, BudgetLedger
from .contracts import RunBlocked, atomic_json, digest, public_json, read_json
from .physics import DEVELOPMENT_PROFILES, DevelopmentEvaluator

LLM_METHODS = {"peppilot", "react", "best_of_n"}


def _settings(spec: Any) -> dict[str, Any]:
    settings = dict(spec.settings)
    name = getattr(spec, "model_profile", None)
    if spec.method in LLM_METHODS and name is not None:
        profile = settings.get("llm_profiles", {}).get(name)
        if not isinstance(profile, dict):
            raise RunBlocked("unknown_model_profile", "The named model profile has no explicit configuration")
        settings["llm"] = {**dict(settings.get("llm") or {}), **profile}
    return settings


def _model_settings(settings: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(settings.get("llm") or {})
    if cfg.get("env_file"):
        env_path = Path(cfg["env_file"]).expanduser()
        if not env_path.is_file():
            raise RunBlocked("missing_model_env_file", "The configured model environment file is absent")
        load_env_file(env_path, override=False)
    cfg["model"] = cfg.get("model") or os.getenv("PEPPILOT_LLM_MODEL")
    cfg["base_url"] = cfg.get("base_url") or os.getenv("PEPPILOT_LLM_BASE_URL")
    cfg["api_key_env"] = cfg.get("api_key_env") or os.getenv("PEPPILOT_LLM_API_KEY_ENV", "PEPPILOT_LLM_API_KEY")
    if not cfg["model"] or not cfg["base_url"]:
        raise RunBlocked("model_not_configured", "Set a fixed model and base URL; no default provider will be selected")
    parsed = urlparse(cfg["base_url"])
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise RunBlocked("invalid_model_endpoint", "Use an HTTP(S) endpoint without embedded credentials")
    if not os.getenv(cfg["api_key_env"]):
        if cfg.get("allow_unauthenticated_local") and parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
            os.environ[cfg["api_key_env"]] = "EMPTY_LOCAL_KEY"
        else:
            raise RunBlocked("model_credentials_missing", f"Configured credential variable {cfg['api_key_env']} is unset")
    return cfg


def _resolve_task(public_task: dict[str, Any], spec: Any | None = None) -> DesignTask:
    data = json.loads(json.dumps(public_task))
    base = Path(spec.task_source).parent if spec is not None and spec.task_source else Path.cwd()
    if data.get("receptor_path"):
        path = Path(data["receptor_path"])
        data["receptor_path"] = str((base / path).resolve()) if not path.is_absolute() else str(path)
    context = data.setdefault("context", {})
    if context.get("reference_sdf"):
        path = Path(context["reference_sdf"])
        context["reference_sdf"] = str((base / path).resolve()) if not path.is_absolute() else str(path)
    task = DesignTask.from_dict(data)
    for name, expected in task.metadata.get("input_sha256", {}).items():
        location = task.receptor_path if name == "receptor_path" else task.context.get(name)
        if not isinstance(location, str) or not Path(location).is_file():
            raise RunBlocked("missing_task_artifact", f"Task input {name} is absent")
        actual = hashlib.sha256(Path(location).read_bytes()).hexdigest()
        if actual != expected:
            raise RunBlocked("task_artifact_changed", f"Task input {name} changed after source qualification")
    parent = parse_notation(task.parent_notation, verify_rdkit=True)
    if any(p > parent.length for p in task.fixed_positions):
        raise RunBlocked("invalid_locked_position", "A locked position exceeds the lead length")
    return task


def preflight(spec: Any, public_task: dict[str, Any]) -> dict[str, Any]:
    task = _resolve_task(public_task, spec)
    settings = _settings(spec)
    profile = str(settings.get("scoring_profile", "rdkit_3d_development"))
    if profile not in DEVELOPMENT_PROFILES:
        raise RunBlocked("unqualified_profile", "No qualified evaluator is registered for this scoring profile")
    if spec.mode != "development":
        raise RunBlocked("terminal_protocol_not_frozen", "Development proxies cannot be used as a frozen paper-test endpoint")
    if [objective["metric"] for objective in task.objectives] != ["proxy_reward"]:
        raise RunBlocked("unsupported_development_objective", "This development evaluator requires the explicit proxy_reward objective")
    if spec.method in LLM_METHODS:
        if not settings.get("llm", {}).get("model") or not settings.get("llm", {}).get("base_url"):
            raise RunBlocked("model_not_frozen", "Pin model and base_url in the experiment config; no default provider will be selected")
        _model_settings(settings)
    if public_task.get("readiness", task.metadata.get("readiness")) in {"blocked", "pending", "not_ready"}:
        raise RunBlocked("task_not_ready", "Task data audit is not complete")
    evaluator = DevelopmentEvaluator(task, settings, seed=int(spec.seed or 0), output_dir=Path("."))
    return {"ready": True, "scoring_profile": evaluator.profile,
            "claim_scope": "development_computational_proxy_only",
            "requires_llm": spec.method in LLM_METHODS, "requires_gpu": False}


class BudgetedLLM:
    """Pinned endpoint; no hidden retries; service-reported token accounting."""
    def __init__(self, settings: dict[str, Any], ledger: BudgetLedger, *, config_path: Path | None = None):
        cfg = _model_settings(settings)
        self.ledger = ledger
        self.output_limit = int(cfg.get("max_output_tokens", 2048))
        if not 1 <= self.output_limit <= 16384:
            raise ValueError("max_output_tokens must be in 1..16384")
        self.token_parameter = cfg.get("token_limit_parameter", "max_tokens")
        if self.token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Unsupported token-limit parameter")
        resolved = {key: cfg.get(key) for key in ("model", "base_url", "api_key_env", "temperature", "reasoning_effort")}
        resolved.update(max_output_tokens=self.output_limit, token_limit_parameter=self.token_parameter, max_retries=0)
        if config_path is not None:
            if config_path.exists() and read_json(config_path) != resolved:
                raise RunBlocked("resolved_model_changed", "The model configuration differs from this run's recorded provider")
            if not config_path.exists():
                atomic_json(config_path, resolved)
        self.client = ResilientLLMClient(LLMConfig(
            model=cfg["model"], base_url=cfg["base_url"], api_key_env=cfg["api_key_env"],
            provider_name="experiment_pinned", temperature=cfg.get("temperature", 0.2),
            reasoning_effort=cfg.get("reasoning_effort"),
            timeout_s=float(cfg.get("timeout_seconds", 180)), max_retries=0,
        ), fallback_configs=[])
        self.last_usage: dict[str, Any] = {}

    def complete(self, messages, *, tools=None, tool_choice=None, **extra):
        # Byte length is a planning estimate, not certified billing. Actual
        # usage overruns and missing usage remain visible in the ledger.
        prompt_bytes = len(json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False).encode())
        ticket = self.ledger.reserve("llm_tokens", prompt_bytes + self.output_limit)
        t0 = time.perf_counter()
        try:
            result = self.client.complete(messages, tools=tools, tool_choice=tool_choice,
                                          **{self.token_parameter: self.output_limit, **extra})
        except Exception:
            self.ledger.settle(ticket, status="unknown")
            raise
        usage = result.get("usage") or {}
        actual = usage.get("total_tokens")
        self.last_usage = {"service_usage": public_json(usage), "elapsed_seconds": time.perf_counter() - t0,
                           "reservation_basis": "prompt_utf8_bytes_plus_output_cap",
                           "accounting_scope": "service_reported_tokens_not_dollar_cost"}
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or actual < 0:
            self.ledger.settle(ticket, status="unknown")
            raise RunBlocked("missing_model_usage", "The service omitted token usage; accounting requires reconciliation")
        self.ledger.settle(ticket, actual=actual, status="ok")
        return result


class DesignExecutor:
    def __init__(self, task: DesignTask, ctx: Any):
        self.task, self.ctx, self.ledger = task, ctx, ctx.ledger
        self.seed = int(ctx.spec.seed or 0)
        self.settings = dict(ctx.spec.settings)
        self.root = parse_notation(task.parent_notation, verify_rdkit=True)
        self.locked = set(task.fixed_positions) | set(detect_crosslink_anchors(self.root))
        self.evaluator = DevelopmentEvaluator(task, self.settings, seed=self.seed, output_dir=ctx.run_dir / "structures")
        self.cache_path = ctx.run_dir / "evaluation_cache.json"
        self.action_path = ctx.run_dir / "last_execution_action.json"
        self.active_action: dict[str, Any] = {}
        self.cache_scope = digest({"task": task.to_dict(), "settings": self.settings, "seed": self.seed,
                                   "protocol": getattr(ctx.spec, "protocol_digest", None)})
        persisted = read_json(self.cache_path) if self.cache_path.is_file() else {}
        if persisted and persisted.get("scope") != self.cache_scope:
            raise RunBlocked("cache_scope_mismatch", "Cached observations belong to a different or unidentified evaluation profile")
        self.cache = dict(persisted.get("search", {}))
        self.validation_cache = dict(persisted.get("validation", {}))

    def _persist(self):
        atomic_json(self.cache_path, {"scope": self.cache_scope, "search": self.cache, "validation": self.validation_cache})

    def recover_state(self, state: DesignState) -> DesignState:
        """Recover charged observations if interrupted before a batch checkpoint."""
        rows, feedback = [], []
        for validation, cache in ((False, self.cache), (True, self.validation_cache)):
            for candidate_id, result in cache.items():
                existing = state.candidates.get(candidate_id)
                if existing is not None and (not validation or "replicate_geometry" in existing.checks):
                    continue
                comp = parse_notation(result["notation"], verify_rdkit=True)
                if comp.chemical_hash != candidate_id:
                    raise RunBlocked("cache_identity_mismatch", "Cached candidate identity does not match its notation")
                origin = result.get("origin_action", {})
                parent_id = origin.get("action", {}).get("parent_id") or "lead"
                row, fb = self._record(comp, result, parent_id, validation=validation)
                rows.append(row); feedback.append(fb)
        if rows:
            state.add_candidates(rows)
            state.add_feedback(feedback)
        if self.action_path.exists():
            last = read_json(self.action_path)
            step = int(last.get("step", 0))
            if not any(event.get("step") == step and event.get("action") == last.get("action") for event in state.events):
                state.step = max(state.step, step)
                state.search_batches = max(state.search_batches, int(last.get("search_batches", 0)))
                state.events.append({"step": step, "action": last.get("action"),
                                     "event": "recovered_interrupted_execution",
                                     "result": {"candidate_records": rows, "feedback": feedback},
                                     "note": "Only already charged, persisted observations recovered; no computation rerun."})
        if rows:
            self.ctx.event("archive_recovered", {"candidate_records": len(rows), "new_evaluations": 0})
        return state

    def _remaining(self, kind):
        amount = self.ledger.remaining(kind)
        if amount is None:
            raise ValueError(f"Development experiments require a finite {kind} cap")
        return int(amount)

    def _charge_proposal(self):
        try:
            token = self.ledger.reserve("proposal_attempts")
        except BudgetExceeded as exc:
            raise SearchBudgetExhausted(str(exc)) from exc
        self.ledger.settle(token, actual=1)

    def _constraint_result(self, comp):
        reasons, edits = [], []
        if (comp.length, comp.topology_class, comp.n_terminus, comp.c_terminus) != (
            self.root.length, self.root.topology_class, self.root.n_terminus, self.root.c_terminus):
            reasons.append("topology_termini_or_length_changed")
        if comp.chemical_spec.get("connections") != self.root.chemical_spec.get("connections"):
            reasons.append("covalent_connections_changed")
        noncanonical_change = False
        for original, current in zip(self.root.monomers, comp.monomers):
            if original.raw == current.raw:
                continue
            edits.append(f"{original.index}:{original.raw}->{current.raw}")
            if original.index in self.locked:
                reasons.append(f"locked_site_{original.index}_changed")
            if original.base_aa != current.base_aa and current.nnaa_code is None and "canonical" not in self.task.allowed_edit_types:
                reasons.append("canonical_edit_not_allowed")
            if original.stereo != current.stereo and "d_inversion" not in self.task.allowed_edit_types:
                reasons.append("stereochemical_edit_not_allowed")
            if original.n_methyl != current.n_methyl and "n_methyl" not in self.task.allowed_edit_types:
                reasons.append("n_methyl_edit_not_allowed")
            if original.nnaa_code != current.nnaa_code and "nnaa" not in self.task.allowed_edit_types:
                reasons.append("noncanonical_monomer_edit_not_allowed")
            noncanonical_change |= (original.stereo != current.stereo or original.n_methyl != current.n_methyl
                                    or original.nnaa_code != current.nnaa_code)
        if len(edits) > self.task.max_edit_depth:
            reasons.append("maximum_edit_depth_exceeded")
        from rdkit import Chem
        identity = lambda item: Chem.MolToSmiles(Chem.MolFromSmiles(item.isomeric_smiles), canonical=True, isomericSmiles=True)
        changed = identity(comp) != identity(self.root)
        modification_ok = changed and (noncanonical_change or not self.task.require_noncanonical_edit)
        return not reasons, sorted(set(reasons)), edits, modification_ok

    def _evaluate(self, comp, *, validation=False):
        cache = self.validation_cache if validation else self.cache
        if comp.chemical_hash in cache:
            self.ctx.event("cache_hit", {"candidate_id": comp.chemical_hash, "role": "validation" if validation else "search"})
            return cache[comp.chemical_hash]
        okay, reasons, _, _ = self._constraint_result(comp)
        if not okay:
            raise ValueError("Candidate violates frozen constraints: " + ", ".join(reasons))
        kind = "validation_calls" if validation else "candidate_evaluations"
        try:
            ticket = self.ledger.reserve(kind)
        except BudgetExceeded as exc:
            raise SearchBudgetExhausted(str(exc)) from exc
        t0 = time.perf_counter()
        try:
            result = self.evaluator.evaluate(comp, validation=validation)
        except Exception:
            self.ledger.settle(ticket, actual=1, status="failed")
            raise
        self.ledger.settle(ticket, actual=1, status="ok")
        result["wall_seconds"] = time.perf_counter() - t0
        result["notation"] = comp.canonical_biln
        result["origin_action"] = self.active_action
        cache[comp.chemical_hash] = result
        self._persist()
        self.ctx.event("candidate_evaluated", {"candidate_id": comp.chemical_hash, "kind": kind,
                                              "wall_seconds": result["wall_seconds"], "reward": result["reward"]})
        return result

    def _record(self, comp, result, parent_id, *, validation=False):
        okay, reasons, edits, modification_ok = self._constraint_result(comp)
        metrics = result["physics_metrics"]
        is_parent = comp.chemical_hash == self.root.chemical_hash
        checks = {"chemical_identity": bool(metrics.get("graph_check", {}).get("passed")),
                  "task_constraints": okay, "required_modification": modification_ok if not is_parent else "not_run",
                  "conformer_geometry": bool(metrics.get("geometry_valid"))}
        if validation:
            checks = {"replicate_geometry": bool(metrics.get("geometry_valid")),
                      "replicate_chemical_identity": bool(metrics.get("graph_check", {}).get("passed"))}
        observations = [{"metric": "proxy_reward", "value": result["reward"], "source": self.evaluator.profile,
                         "unit": "arbitrary_proxy", "role": "validation" if validation else "search"}]
        row = {"candidate_id": comp.chemical_hash, "notation": comp.canonical_biln, "parent_id": parent_id,
               "edits": edits, "objectives": {} if validation else {"proxy_reward": result["reward"]}, "checks": checks,
               "artifacts": [{"role": name, "path": value} for name, value in metrics.get("artifacts", {}).items()],
               "observations": observations,
               "metadata": {"is_parent": is_parent, "scientific_metrics": metrics, "constraint_reasons": reasons}}
        failed = [name for name, status in checks.items() if status is False]
        feedback = {"candidate_id": comp.chemical_hash, "category": "constraint_failure" if failed else "observation",
                    "code": "checks_failed" if failed else "computational_observation",
                    "detail": ", ".join(failed) if failed else "Computational proxy evaluated; independent terminal validation is pending.",
                    "checks": checks, "observations": observations}
        return row, feedback

    def _proposal_callback(self, action):
        requested = tuple(action.parameters.get("edit_types", self.task.allowed_edit_types))
        if not requested or not set(requested) <= set(self.task.allowed_edit_types):
            raise ValueError("Action edit types must be a subset of frozen task edit types")
        requested_sites = action.parameters.get("mutable_positions")
        if requested_sites is not None and (not requested_sites or any(
            type(x) is not int or not 1 <= x <= self.root.length or x in self.locked for x in requested_sites
        )):
            raise ValueError("Action mutable_positions contains a locked or nonexistent position")

        def propose(comp, *, mutable_pos, rng, k_branch, pH, max_mw, max_abs_charge):
            sites = [p for p in mutable_pos if requested_sites is None or p in requested_sites]
            choices = [(p, kind, token) for p in sites
                       for kind, token in _changes(comp.monomers[p-1], requested, "ACDEFGHIKLMNPQRSTVWY", None,
                                                  p == 1 and comp.n_terminus == "free" and comp.topology_class == "linear")]
            rng.shuffle(choices)
            proposed, seen, rejected = [], {comp.chemical_hash}, 0
            for pos, kind, token in choices:
                if len(proposed) >= k_branch:
                    break
                if self._remaining("proposal_attempts") == 0:
                    if proposed:
                        break
                    raise SearchBudgetExhausted("Candidate proposal limit reached")
                self._charge_proposal()
                try:
                    child = parse_notation(_rebuild_biln_with_replacement(comp, {pos: token}), pH=pH, verify_rdkit=True)
                except ValueError:
                    rejected += 1
                    continue
                if child.chemical_hash in seen or not self._constraint_result(child)[0]:
                    rejected += 1
                    continue
                seen.add(child.chemical_hash)
                proposed.append((child, f"{pos}:{comp.monomers[pos-1].raw}->{token}"))
            return proposed, rejected
        return propose

    def execute(self, action: DesignAction, state: DesignState) -> dict[str, Any]:
        if action.kind == "finish":
            return {"candidate_records": [], "feedback": []}
        allowed_params = {"edit_types", "mutable_positions", "max_depth", "notations"}
        if set(action.parameters) - allowed_params:
            raise ValueError("Unknown action parameters; frozen evaluator settings cannot be changed")
        self.active_action = {"step": state.step, "search_batches": state.search_batches, "action": action.to_dict()}
        atomic_json(self.action_path, self.active_action)
        rows, feedback = [], []
        if action.kind in {"validate", "repair"}:
            for cid in action.candidate_ids:
                if cid not in state.candidates:
                    raise ValueError("Unknown candidate requested for validation")
                comp = parse_notation(state.candidates[cid].notation, verify_rdkit=True)
                validation = action.kind == "validate"
                if not validation and comp.chemical_hash in self.cache:
                    feedback.append({"candidate_id": cid, "category": "insufficient_evidence", "code": "repair_not_needed",
                                     "detail": "The candidate already has an execution result; no structure-changing repair was requested."})
                    continue
                if self._remaining("validation_calls" if validation else "candidate_evaluations") < 1:
                    break
                result = self._evaluate(comp, validation=validation)
                row, fb = self._record(comp, result, state.candidates[cid].parent_id, validation=validation)
                rows.append(row); feedback.append(fb)
        elif action.kind == "search":
            parent_record = state.candidates.get(action.parent_id or "lead")
            if parent_record is None:
                raise ValueError("Unknown search parent")
            parent = parse_notation(parent_record.notation, verify_rdkit=True)
            cap = min(action.batch_size, self._remaining("candidate_evaluations"))
            if cap <= 0:
                return {"candidate_records": [], "feedback": [{"category": "insufficient_evidence", "code": "evaluation_budget_exhausted"}]}
            if action.strategy == "direct":
                notations = action.parameters.get("notations")
                if not isinstance(notations, (list, tuple)) or not notations:
                    raise ValueError("Direct search needs an explicit notations array")
                if len(notations) > action.batch_size:
                    raise ValueError("Direct proposal batch exceeds the action batch size")
                # The original lead uses one common B slot for every method.
                before = self.ledger.snapshot()["used"]["candidate_evaluations"]
                evaluated = [(self.root, self._evaluate(self.root))]
                for notation in notations:
                    if self.ledger.snapshot()["used"]["candidate_evaluations"] - before >= cap:
                        break
                    self._charge_proposal()
                    try:
                        comp = parse_notation(notation, verify_rdkit=True)
                        okay, reasons, _, _ = self._constraint_result(comp)
                        if not okay:
                            raise ValueError(", ".join(reasons))
                    except ValueError as exc:
                        feedback.append({"category": "constraint_failure", "code": "invalid_direct_proposal", "detail": str(exc)[:400]})
                        continue
                    evaluated.append((comp, self._evaluate(comp)))
            elif action.strategy == "mcts":
                remaining_depth = int(action.parameters.get("max_depth", self.task.max_edit_depth))
                if not 1 <= remaining_depth <= self.task.max_edit_depth:
                    raise ValueError("Action max_depth exceeds the task limit")
                result = run_physics_mcts_macrocycle_optimization(
                    parent.canonical_biln, max_depth=remaining_depth,
                    iterations=max(16, cap * 5), top_k=cap, fixed_positions=sorted(self.locked),
                    seed=self.seed + state.search_batches * 1009, selection_policy="puct",
                    max_evaluations=cap, evaluation_cache=self.cache, evaluation_fn=self._evaluate,
                    proposal_fn=self._proposal_callback(action), branch_factor=3,
                    batch_size=1, max_workers=1, rollout_mode="heuristic",
                )
                evaluated = [(parse_notation(r["canonical_biln"], verify_rdkit=True), r)
                             for r in result["evaluation_records"]]
                self.ctx.event("search_completed", {k: result[k] for k in ["total_evaluations", "cache_hits", "stop_reason", "completed_iterations"]})
            else:
                raise ValueError(f"Unsupported search strategy: {action.strategy}")
            for comp, result in evaluated:
                row, fb = self._record(comp, result, action.parent_id or "lead")
                rows.append(row); feedback.append(fb)
        return {"candidate_records": rows, "feedback": feedback,
                "usage": {"budget": self.ledger.snapshot(), "scoring_profile": self.evaluator.profile}}


def run(ctx: Any) -> dict[str, Any]:
    from ..agent.design_controller import DesignController, FixedPlanner, LLMDesignPlanner

    preflight(ctx.spec, ctx.public_task)
    task = _resolve_task(ctx.public_task, ctx.spec)
    if ctx.spec.method == "mcts":
        # Search-only baseline deliberately uses its budget in one search call.
        # Scientific objectives, edits, evaluators and B/Q caps are unchanged.
        task = replace(task, batch_size=int(ctx.spec.limits["candidate_evaluations"]), max_search_batches=1)
    executor = DesignExecutor(task, ctx)
    llm = None
    if ctx.spec.method in LLM_METHODS:
        llm = BudgetedLLM(_settings(ctx.spec), ctx.ledger, config_path=ctx.run_dir / "resolved_model.json")
        mode = "best_of" if ctx.spec.method == "best_of_n" else ctx.spec.method
        domain_path = Path(__file__).resolve().parents[3] / "AGENTS.md"
        domain = domain_path.read_text() if domain_path.is_file() else ""
        planner = LLMDesignPlanner(llm, mode=mode, domain_instructions=domain)
    else:
        planner = FixedPlanner(validate_per_batch=1)
    controller = DesignController(planner, executor, ctx.ledger,
                                  checkpoint=lambda current: ctx.checkpoint({"state": current.to_dict()}))
    restored = ctx.load_checkpoint()
    state = DesignState.from_dict(restored["state"]) if restored and restored.get("state") else DesignState.initialize(task)
    state = executor.recover_state(state)
    report = controller.run(task, state=state)
    ctx.checkpoint({"state": controller.state.to_dict()})
    return {**report, "submission": report.get("submitted_candidates", []), "verified_success": None,
            "terminal_validation_status": "not_run", "claim_scope": "development_computational_proxy_only",
            "last_model_usage": llm.last_usage if llm else {}}
