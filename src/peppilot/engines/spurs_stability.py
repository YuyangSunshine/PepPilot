"""Real offline GPU SPURS-1 stability inference from shared local checkpoints.

SPURS-1 is a structure-conditioned protein stability model: it requires both the
chain sequence and a complete PDB backbone (N/CA/C/O) for the same chain, and it
predicts mutation-induced ddG-like stability changes (negative = predicted
stabilizing, positive = predicted destabilizing; wild-type substitutions are 0).
The original ``spurs`` checkpoint produces a per-residue 20-column single
substitution matrix; the separate ``spurs_multi`` checkpoint scores combined
double-substitution candidates.

This module never contacts the network, never replays grading-model lookups,
never silently downloads weights, and never falls back to CPU.  The official
inference-only source tree, configs, checkpoints and ESM-2 backbone are
hash-pinned; inference runs in an isolated ``python -I`` worker under a
cross-process GPU lease with process-group cleanup and deadlines.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError

from ._spurs_impl.common import (
    CANONICAL_AA,
    MAX_PDB_BYTES,
    PdbValidationError,
    ddg_direction,
    matrix_sha256,
    normalize_sequence,
    parse_multi_mutation_sets,
    parse_pdb_chain,
    parse_single_mutation_list,
    sha256_file,
    source_tree_sha256,
    top_ddg_entries,
    validate_mutations_against_sequence,
)

VERSION = "1.0.0"
TOOL_NAME = "predict_stability_with_spurs"
BACKEND = "local_spurs_offline_gpu"
BATCH_ARG_MAX = 200
MAX_PDB_BYTES_USED = MAX_PDB_BYTES
TOP_K = 5
SHORT_PEPTIDE_OOD_LENGTH = 50
DEFAULT_TIMEOUT_SECONDS = 300
SOURCE_REPO = "https://github.com/luo-group/SPURS"
SOURCE_COMMIT = "66b43300b87e5998ea800c6d75e659a787b49c7e"
SOURCE_TREE_SHA256 = "9c73e5928c53f38a4afd1a80eed5530aebacea66993d01d02cc9f74403a1319a"
DEFAULT_SOURCE_ROOT = Path("/volume/users/judy/peptide_work/local_models/spurs_inference_66b4330")
DEFAULT_SPURS_PYTHON = Path("/volume/users/judy/miniconda/envs/spurs/bin/python")
ESM2_PATH = Path("/volume/viewers/shared/models/esm2/esm2_t33_650M_UR50D.pt")
ESM2_SHA256 = "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c"
WORKER_SCRIPT = Path(__file__).resolve().parent / "_spurs_impl" / "spurs_worker.py"

MODEL_VARIANTS: dict[str, dict[str, Any]] = {
    "spurs": {
        "name": "SPURS1",
        "task": "stability/megascale",
        "config_path": "/volume/viewers/shared/models/spurs/spurs/.hydra/config.yaml",
        "config_sha256": "f19b40678b0b2af15a10b9281e1a7a52a6f68e40ff235771d71f5d81712e381c",
        "checkpoint_path": "/volume/viewers/shared/models/spurs/spurs/checkpoints/best.ckpt",
        "checkpoint_sha256": "9a1fd0e0b123dc74cc394591034288348594aa9b2f4d152ad808a24d4cd5c642",
        "checkpoint_epoch": 24,
        "checkpoint_global_step": 5300,
        "description": "single-substitution ddG matrix",
    },
    "spurs_multi": {
        "name": "SPURS1-multi",
        "task": "stability/megascale",
        "config_path": "/volume/viewers/shared/models/spurs/spurs_multi/.hydra/config.yaml",
        "config_sha256": "893631adcc4ffda0714123d4d827c54c453c86a923561c0850e75895f374ec48",
        "checkpoint_path": "/volume/viewers/shared/models/spurs/spurs_multi/checkpoints/best.ckpt",
        "checkpoint_sha256": "018081b900a77958f67355f0d323dfdc3e18d63f61c8764f0b268e7c1e32080c",
        "checkpoint_epoch": 21,
        "checkpoint_global_step": 2552,
        "description": "combined double-substitution ddG",
    },
}

SIGN_CONVENTION = {
    "output_name": "ddG",
    "sign": "negative = predicted stabilizing relative to wild type; positive = predicted destabilizing",
    "wild_type_value": 0.0,
    "mutation_positions": "1-based positions in the supplied sequence / parsed PDB chain order, not PDB residue numbering",
    "units": "upstream README documents ddG in kcal/mol; this value is a computed model prediction",
    "not_experimental_measurement": True,
    "not_tm": True,
}

LIMITATIONS = [
    "SPURS predicts mutation-induced stability changes from the supplied fixed backbone; it does not fold, relax or otherwise model the mutant structure.",
    "The predicted ddG is a model output, not an experimental measurement, not a calibrated Tm, and not independent validation of the design.",
    "spurs_multi is a separate checkpoint trained on MegaScale double mutants; combined effects are not guaranteed additive and non-pair candidates are rejected.",
    "Only the requested single PDB chain is scored; multi-chain complexes and inter-chain effects are not modeled.",
    "GPU inference is required; no CPU fallback, no remote API, no grading-model replay, no implicit weight downloads.",
]

WORKER_ENV_SECRET_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")

_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}


class SpursStabilityInput(ToolInput):
    sequence: str = Field(
        min_length=4,
        max_length=1000,
        pattern=f"^[{CANONICAL_AA}]+$",
        description="Wild-type chain sequence; canonical 20 amino-acid letters, 4-1000 residues.",
    )
    pdb_path: str = Field(
        min_length=1,
        max_length=4096,
        description=(
            "Local PDB file for the same single chain.  The requested chain must have a complete "
            "N/CA/C/O backbone and its parsed sequence must exactly equal 'sequence'."
        ),
    )
    chain_id: str = Field(
        default="A",
        pattern="^[A-Za-z0-9]$",
        description="Single PDB chain identifier to score (default 'A').",
    )
    model: Literal["spurs", "spurs_multi"] = Field(
        default="spurs",
        description=(
            "'spurs' = original SPURS-1 single-substitution model; "
            "'spurs_multi' = separate double-substitution model."
        ),
    )
    mutations: str = Field(
        default="",
        max_length=4000,
        description=(
            "For model='spurs': optional comma-separated single substitutions such as 'W1A,R6A'. "
            "For model='spurs_multi': required semicolon-separated candidate sets of exactly two "
            "comma-separated substitutions, e.g. 'V2C,P3T;W1A,V2Y'."
        ),
    )
    include_matrix: bool = Field(
        default=False,
        description=(
            "For model='spurs' only: include the full L x 20 predicted-ddG matrix in the result. "
            "When false only the matrix summary, requested predictions and top effects are returned."
        ),
    )
    timeout: int = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        ge=1,
        le=1800,
        description="Maximum subprocess wall-clock budget in seconds (also bounded by the task deadline).",
    )


def _resolve_source_root() -> Path:
    raw = os.environ.get("BIOMA_SPURS_SOURCE", "").strip()
    return Path(raw).expanduser().resolve() if raw else DEFAULT_SOURCE_ROOT


def _resolve_python() -> Path:
    raw = os.environ.get("BIOMA_SPURS_PYTHON", "").strip()
    return Path(raw).expanduser().resolve() if raw else DEFAULT_SPURS_PYTHON


def _resolve_gpu_device() -> str:
    raw = os.environ.get("BIOMA_SPURS_GPU", "").strip()
    if not raw:
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        else:
            raw = "5"
    device = raw.split(",")[0].strip()
    if not device or device.lower() in {"cpu", "none", "-1"}:
        raise ToolError(
            "SPURS requires a CUDA GPU; CPU/no-device selection is rejected.",
            error_type="unavailable",
            retriable=False,
            backend="SPURS",
        )
    return device


def _resolve_cpu_threads() -> int:
    raw = os.environ.get("BIOMA_SPURS_CPU_THREADS", "2").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 2
    return max(1, min(value, 4))


def _remaining_seconds() -> float | None:
    try:
        from peppilot.engines.stella._runtime import remaining
    except Exception:  # noqa: BLE001 - optional runtime integration
        return None
    return remaining()


def _runtime_check() -> None:
    try:
        from peppilot.engines.stella._runtime import check as deadline_check
    except Exception:  # noqa: BLE001 - optional runtime integration
        deadline_check = None
    if deadline_check is not None:
        deadline_check()


def _effective_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number of seconds")
    remaining = _remaining_seconds()
    if remaining is None:
        return float(timeout)
    if remaining <= 0:
        raise TimeoutError("task monotonic deadline exceeded")
    return min(float(timeout), max(1.0, float(remaining) - 1.0))


def _cached_digest(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _DIGEST_CACHE.get(key)
    if cached is not None:
        return cached
    digest = sha256_file(path)
    _DIGEST_CACHE[key] = digest
    return digest


def _verify_file(label: str, path: Path, expected_sha256: str) -> None:
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ToolError(f"invalid pinned {label} hash.", error_type="unavailable", retriable=False, backend="SPURS")
    if not path.is_file():
        raise ToolError(f"{label} missing: {path}", error_type="unavailable", retriable=False, backend="SPURS")
    actual = _cached_digest(path)
    if actual != expected_sha256:
        raise ToolError(
            f"{label} identity mismatch at {path}: expected {expected_sha256}, got {actual}.",
            error_type="unavailable",
            retriable=False,
            backend="SPURS",
        )


def _verify_assets(model_variant: str) -> None:
    spec = MODEL_VARIANTS[model_variant]
    source_root = _resolve_source_root()
    python = _resolve_python()
    if not WORKER_SCRIPT.is_file():
        raise ToolError(f"SPURS worker script missing: {WORKER_SCRIPT}", error_type="unavailable", retriable=False, backend="SPURS")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ToolError(
            f"SPURS worker interpreter missing/not executable: {python}",
            error_type="unavailable",
            retriable=False,
            backend="SPURS",
        )
    try:
        tree = source_tree_sha256(source_root)
    except ValueError as exc:
        raise ToolError(f"SPURS source root unavailable: {exc}", error_type="unavailable", retriable=False, backend="SPURS") from exc
    if tree != SOURCE_TREE_SHA256:
        raise ToolError(
            f"SPURS source tree identity mismatch at {source_root}: expected {SOURCE_TREE_SHA256}, got {tree}.",
            error_type="unavailable",
            retriable=False,
            backend="SPURS",
        )
    _verify_file("SPURS config", Path(spec["config_path"]), spec["config_sha256"])
    _verify_file("SPURS checkpoint", Path(spec["checkpoint_path"]), spec["checkpoint_sha256"])
    _verify_file("ESM-2 650M backbone", ESM2_PATH, ESM2_SHA256)


def model_identity_for(model_variant: str) -> dict[str, Any]:
    spec = MODEL_VARIANTS[model_variant]
    return {
        "name": spec["name"],
        "task": spec["task"],
        "model_variant": model_variant,
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "source_root": str(_resolve_source_root()),
        "source_tree_sha256": SOURCE_TREE_SHA256,
        "config_path": spec["config_path"],
        "config_sha256": spec["config_sha256"],
        "checkpoint_path": spec["checkpoint_path"],
        "checkpoint_sha256": spec["checkpoint_sha256"],
        "checkpoint_epoch": spec["checkpoint_epoch"],
        "checkpoint_global_step": spec["checkpoint_global_step"],
        "esm2_weights_path": str(ESM2_PATH),
        "esm2_weights_sha256": ESM2_SHA256,
        "python_interpreter": str(_resolve_python()),
    }


def _build_warnings(sequence: str) -> list[str]:
    warnings: list[str] = []
    if len(sequence) < SHORT_PEPTIDE_OOD_LENGTH:
        warnings.append(
            f"short_peptide_ood: sequence length {len(sequence)} < {SHORT_PEPTIDE_OOD_LENGTH} aa; "
            "SPURS-1 was trained on MegaScale single-domain proteins, so short-peptide "
            "predictions are out-of-distribution and should not be treated as calibrated."
        )
    warnings.append(
        "fixed_backbone_assumption: SPURS scores substitutions against the supplied fixed backbone; "
        "it does not refold or relax the mutant structure."
    )
    warnings.append(
        "single_chain_only: only the requested PDB chain is scored; multi-chain complexes and "
        "inter-chain mutations are not modeled."
    )
    return warnings


def _normalize_request(
    sequence: str,
    pdb_path: str,
    chain_id: str,
    model: str,
    mutations: str,
    include_matrix: bool,
    timeout: int,
) -> dict[str, Any]:
    try:
        request = SpursStabilityInput(
            sequence=sequence,
            pdb_path=pdb_path,
            chain_id=chain_id,
            model=model,
            mutations=mutations,
            include_matrix=include_matrix,
            timeout=timeout,
        )
    except ValidationError as exc:
        raise ToolError(f"invalid SPURS request: {exc}", error_type="invalid_input", retriable=False, backend="SPURS") from exc

    seq = normalize_sequence(request.sequence)
    resolved_pdb = Path(request.pdb_path).expanduser().resolve()
    if not resolved_pdb.is_file():
        raise ToolError(f"PDB file not found: {resolved_pdb}", error_type="invalid_input", retriable=False, backend="SPURS")
    if resolved_pdb.stat().st_size > MAX_PDB_BYTES_USED:
        raise ToolError(
            f"PDB file exceeds the {MAX_PDB_BYTES_USED} byte input limit: {resolved_pdb}",
            error_type="invalid_input",
            retriable=False,
            backend="SPURS",
        )
    try:
        chain_metadata = parse_pdb_chain(resolved_pdb, request.chain_id, seq)
    except PdbValidationError as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="SPURS") from exc

    if request.model == "spurs":
        try:
            single_mutations = parse_single_mutation_list(request.mutations)
            validate_mutations_against_sequence(single_mutations, seq, multi=False)
        except ValueError as exc:
            raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="SPURS") from exc
        multi_mutations: list[list[str]] = []
    else:
        if request.include_matrix:
            raise ToolError(
                "include_matrix is only valid for model='spurs'.",
                error_type="invalid_input",
                retriable=False,
                backend="SPURS",
            )
        try:
            multi_mutations = parse_multi_mutation_sets(request.mutations)
            if not multi_mutations:
                raise ValueError("model='spurs_multi' requires mutations, e.g. 'V2C,P3T;W1A,V2Y'.")
            validate_mutations_against_sequence(multi_mutations, seq, multi=True)
        except ValueError as exc:
            raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="SPURS") from exc
        single_mutations = []

    return {
        "sequence": seq,
        "pdb_path": resolved_pdb,
        "pdb_sha256": _cached_digest(resolved_pdb),
        "chain_id": request.chain_id,
        "model": request.model,
        "single_mutations": single_mutations,
        "multi_mutations": multi_mutations,
        "include_matrix": request.include_matrix,
        "timeout": int(request.timeout),
        "chain_metadata": chain_metadata,
    }


@contextmanager
def _gpu_slot(device: str, *, wait_seconds: float):
    import fcntl

    key = hashlib.sha256(str(device).encode()).hexdigest()[:16]
    lock_path = Path("/tmp") / f"bioma-spurs-gpu-{key}.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    try:
        while True:
            _runtime_check()
            left = deadline - time.monotonic()
            remaining = _remaining_seconds()
            if remaining is not None:
                left = min(left, max(0.0, remaining))
            if left <= 0:
                raise TimeoutError("timed out waiting for the SPURS GPU lease")
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        yield
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


def _worker_environment(gpu_device: str, threads: int, home: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "BIOMA_ENV_FILE"
        and not any(marker in key.upper() for marker in WORKER_ENV_SECRET_MARKERS)
    }
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "LD_PRELOAD"):
        env.pop(key, None)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu_device,
            "OMP_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads),
            "OPENBLAS_NUM_THREADS": str(threads),
            "NUMEXPR_NUM_THREADS": str(threads),
            "VECLIB_MAXIMUM_THREADS": str(threads),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONHASHSEED": "0",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "MPLBACKEND": "Agg",
            "TZ": "UTC",
            "HOME": str(home),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "TORCH_HOME": str(home / ".torch"),
        }
    )
    return env


def _terminate_process_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _worker_error(payload: dict[str, Any], log_tail: str) -> ToolError:
    error_type = str(payload.get("error_type", "execution_error"))
    message = str(payload.get("error", "unknown SPURS worker failure"))
    if error_type in {"unavailable", "integrity"}:
        return ToolError(f"SPURS unavailable: {message}", error_type="unavailable", retriable=False, backend="SPURS")
    if error_type == "invalid_input":
        return ToolError(message, error_type="invalid_input", retriable=False, backend="SPURS")
    return ToolError(
        f"SPURS worker failed: {message}{('; log tail: ' + log_tail) if log_tail else ''}",
        error_type="execution_error",
        retriable=False,
        backend="SPURS",
    )


def _build_result(
    normalized: dict[str, Any],
    spec: dict[str, Any],
    worker_payload: dict[str, Any],
) -> dict[str, Any]:
    chain_metadata = normalized["chain_metadata"]
    return {
        "status": "ok",
        "tool": TOOL_NAME,
        "version": VERSION,
        "backend": BACKEND,
        "result_kind": "computed_prediction",
        "model": normalized["model"],
        "sequence": normalized["sequence"],
        "sequence_sha256": hashlib.sha256(normalized["sequence"].encode("ascii")).hexdigest(),
        "sequence_length": len(normalized["sequence"]),
        "structure": {
            "pdb_path": str(normalized["pdb_path"]),
            "pdb_sha256": normalized["pdb_sha256"],
            "chain_id": normalized["chain_id"],
            "parsed_chain_sequence_matches": True,
            "residue_count": int(chain_metadata["residue_count"]),
            "backbone_atoms_required": ["N", "CA", "C", "O"],
        },
        "model_identity": model_identity_for(normalized["model"]),
        "sign_convention": dict(SIGN_CONVENTION),
        "single_substitution": worker_payload.get("single_substitution"),
        "multi_substitution": worker_payload.get("multi_substitution"),
        "warnings": _build_warnings(normalized["sequence"]),
        "limitations": list(LIMITATIONS),
        "gpu": worker_payload["gpu"],
        "runtime": worker_payload["runtime"],
    }


def _run_spurs_prediction(
    sequence: str,
    pdb_path: str,
    chain_id: str = "A",
    model: Literal["spurs", "spurs_multi"] = "spurs",
    mutations: str = "",
    include_matrix: bool = False,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Run real offline GPU SPURS-1 inference and return an input-bound JSON result."""
    normalized = _normalize_request(sequence, pdb_path, chain_id, model, mutations, include_matrix, timeout)
    spec = MODEL_VARIANTS[normalized["model"]]
    gpu_device = _resolve_gpu_device()
    threads = _resolve_cpu_threads()
    _verify_assets(normalized["model"])

    run_dir = Path(tempfile.mkdtemp(prefix="bioma_spurs_"))
    try:
        pdb_copy = run_dir / "input.pdb"
        shutil.copyfile(normalized["pdb_path"], pdb_copy)
        pdb_copy.chmod(0o400)
        if _cached_digest(pdb_copy) != normalized["pdb_sha256"]:
            raise ToolError("SPURS input PDB changed while preparing the isolated worker.", error_type="invalid_input", retriable=False, backend="SPURS")

        request_path = run_dir / "request.json"
        result_path = run_dir / "result.json"
        log_path = run_dir / "worker.log"
        request_payload = {
            "sequence": normalized["sequence"],
            "pdb_path": str(pdb_copy),
            "pdb_sha256": normalized["pdb_sha256"],
            "chain_id": normalized["chain_id"],
            "model": normalized["model"],
            "mutations": normalized["single_mutations"] if normalized["model"] == "spurs" else normalized["multi_mutations"],
            "include_matrix": normalized["include_matrix"],
            "source_root": str(_resolve_source_root()),
            "source_tree_sha256": SOURCE_TREE_SHA256,
            "source_commit": SOURCE_COMMIT,
            "config_path": spec["config_path"],
            "config_sha256": spec["config_sha256"],
            "checkpoint_path": spec["checkpoint_path"],
            "checkpoint_sha256": spec["checkpoint_sha256"],
            "esm2_path": str(ESM2_PATH),
            "esm2_sha256": ESM2_SHA256,
            "cpu_threads": threads,
            "result_path": str(result_path),
        }
        env = _worker_environment(gpu_device, threads, run_dir)
        process: subprocess.Popen | None = None
        try:
            with _gpu_slot(gpu_device, wait_seconds=normalized["timeout"]):
                # Recompute the deadline after the lease wait consumed wall time.
                effective = _effective_timeout(normalized["timeout"])
                request_payload["timeout"] = effective
                request_path.write_text(json.dumps(request_payload, indent=2, sort_keys=True), encoding="utf-8")
                try:
                    with log_path.open("wb") as log:
                        process = subprocess.Popen(
                            [str(_resolve_python()), "-I", str(WORKER_SCRIPT), str(request_path)],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            cwd=str(run_dir),
                            env=env,
                            start_new_session=True,
                            close_fds=True,
                        )
                        try:
                            process.wait(timeout=effective)
                        except subprocess.TimeoutExpired as exc:
                            _terminate_process_group(process)
                            raise ToolError(
                                f"SPURS worker exceeded its {effective:.1f}s wall-clock budget.",
                                error_type="timeout",
                                retriable=True,
                                backend="SPURS",
                            ) from exc
                except ToolError:
                    raise
                except OSError as exc:
                    raise ToolError(
                        f"Could not start the SPURS GPU worker: {exc}",
                        error_type="execution_error",
                        retriable=False,
                        backend="SPURS",
                    ) from exc
        except TimeoutError as exc:
            raise ToolError(
                f"SPURS GPU lease/deadline timeout: {exc}",
                error_type="timeout",
                retriable=True,
                backend="SPURS",
            ) from exc

        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.is_file() else ""
        if process is None or not result_path.is_file():
            returncode = process.returncode if process is not None else "not-started"
            raise ToolError(
                f"SPURS worker produced no result (exit={returncode}).{(' log tail: ' + log_tail) if log_tail else ''}",
                error_type="execution_error",
                retriable=False,
                backend="SPURS",
            )
        try:
            worker_payload = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ToolError("SPURS worker returned invalid JSON.", error_type="invalid_response", retriable=False, backend="SPURS") from exc
        if not isinstance(worker_payload, dict) or worker_payload.get("status") != "ok":
            raise _worker_error(worker_payload if isinstance(worker_payload, dict) else {}, log_tail)

        result = _build_result(normalized, spec, worker_payload)
        if not spurs_stability_result_validator(result, normalized_request_args(normalized)):
            raise ToolError(
                "SPURS worker result failed input-bound validation.",
                error_type="invalid_response",
                retriable=False,
                backend="SPURS",
            )
        return json.dumps(result, ensure_ascii=False, allow_nan=False)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def normalized_request_args(normalized: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the schema arguments for validator/self-check from normalized state."""
    return {
        "sequence": normalized["sequence"],
        "pdb_path": str(normalized["pdb_path"]),
        "chain_id": normalized["chain_id"],
        "model": normalized["model"],
        "mutations": (
            ",".join(normalized["single_mutations"])
            if normalized["model"] == "spurs"
            else ";".join(",".join(item) for item in normalized["multi_mutations"])
        ),
        "include_matrix": normalized["include_matrix"],
        "timeout": normalized["timeout"],
    }


def preflight_spurs() -> dict[str, Any]:
    """Report whether pinned SPURS source/weights/worker assets are ready.

    This performs no model load, no GPU allocation and no network access.
    """
    try:
        source_root = _resolve_source_root()
        python = _resolve_python()
        worker = WORKER_SCRIPT
        model_variants = {}
        for variant, spec in MODEL_VARIANTS.items():
            try:
                _verify_file("config", Path(spec["config_path"]), spec["config_sha256"])
                _verify_file("checkpoint", Path(spec["checkpoint_path"]), spec["checkpoint_sha256"])
                model_variants[variant] = {"ready": True, "checkpoint_sha256": spec["checkpoint_sha256"]}
            except ToolError as exc:
                model_variants[variant] = {"ready": False, "reason": str(exc)}
        _verify_file("ESM-2 650M backbone", ESM2_PATH, ESM2_SHA256)
        try:
            tree = source_tree_sha256(source_root)
        except ValueError as exc:
            raise ToolError(str(exc), error_type="unavailable", retriable=False, backend="SPURS") from exc
        if tree != SOURCE_TREE_SHA256:
            raise ToolError("SPURS source tree identity mismatch", error_type="unavailable", retriable=False, backend="SPURS")
        return {
            "ready": all(item["ready"] for item in model_variants.values()),
            "tool_name": TOOL_NAME,
            "source_root": str(source_root),
            "source_commit": SOURCE_COMMIT,
            "source_tree_sha256": tree,
            "python_interpreter": str(python),
            "worker_script": str(worker),
            "gpu_device": _resolve_gpu_device(),
            "cpu_threads": _resolve_cpu_threads(),
            "model_variants": model_variants,
            "esm2_weights_path": str(ESM2_PATH),
            "esm2_weights_sha256": ESM2_SHA256,
            "limitations": list(LIMITATIONS),
        }
    except ToolError as exc:
        return {"ready": False, "tool_name": TOOL_NAME, "error_type": exc.error_type, "reason": str(exc)}


# ---------------------------------------------------------------------------
# Fail-closed input-bound validator
# ---------------------------------------------------------------------------


def _nonfinite_present(node: Any) -> bool:
    if isinstance(node, bool):
        return False
    if isinstance(node, float):
        return not math.isfinite(node)
    if isinstance(node, dict):
        return any(_nonfinite_present(value) for value in node.values())
    if isinstance(node, list):
        return any(_nonfinite_present(value) for value in node)
    return False


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _entry_legal(entry: Any, sequence: str) -> bool:
    if not isinstance(entry, dict):
        return False
    if set(entry) != {"mutation", "position_1based", "wild_type", "mutant", "predicted_ddg", "direction"}:
        return False
    if not _finite_number(entry["predicted_ddg"]):
        return False
    position = entry["position_1based"]
    if isinstance(position, bool) or not isinstance(position, int) or not 1 <= position <= len(sequence):
        return False
    wild_type, mutant = entry["wild_type"], entry["mutant"]
    if not isinstance(wild_type, str) or not isinstance(mutant, str):
        return False
    if len(wild_type) != 1 or len(mutant) != 1 or wild_type not in CANONICAL_AA or mutant not in CANONICAL_AA:
        return False
    if sequence[position - 1] != wild_type or mutant == wild_type:
        return False
    if entry["mutation"] != f"{wild_type}{position}{mutant}":
        return False
    return entry["direction"] == ddg_direction(float(entry["predicted_ddg"]))


def _valid_single(single: Any, request: SpursStabilityInput, sequence: str) -> bool:
    if not isinstance(single, dict):
        return False
    if set(single) != {
        "alphabet", "shape", "wild_type_zero_max_abs", "min_predicted_ddg", "max_predicted_ddg",
        "matrix_sha256", "predictions", "top_stabilizing", "top_destabilizing", "ddg_matrix",
    }:
        return False
    if single["alphabet"] != CANONICAL_AA or single["shape"] != [len(sequence), len(CANONICAL_AA)]:
        return False
    if not _finite_number(single["wild_type_zero_max_abs"]) or float(single["wild_type_zero_max_abs"]) > 1e-4:
        return False
    if not _finite_number(single["min_predicted_ddg"]) or not _finite_number(single["max_predicted_ddg"]):
        return False
    if float(single["min_predicted_ddg"]) > float(single["max_predicted_ddg"]):
        return False
    if not _hex64(single["matrix_sha256"]):
        return False

    try:
        expected_tokens = parse_single_mutation_list(request.mutations) if request.mutations.strip() else []
        validate_mutations_against_sequence(expected_tokens, sequence, multi=False)
    except ValueError:
        return False
    predictions = single["predictions"]
    if not isinstance(predictions, list) or len(predictions) != len(expected_tokens):
        return False
    for token, entry in zip(expected_tokens, predictions):
        if not _entry_legal(entry, sequence) or entry["mutation"] != token:
            return False

    for key in ("top_stabilizing", "top_destabilizing"):
        entries = single[key]
        if not isinstance(entries, list) or len(entries) != TOP_K:
            return False
        if not all(_entry_legal(entry, sequence) for entry in entries):
            return False
    if not all(float(a["predicted_ddg"]) <= float(b["predicted_ddg"]) for a, b in zip(single["top_stabilizing"], single["top_stabilizing"][1:])):
        return False
    if not all(float(a["predicted_ddg"]) >= float(b["predicted_ddg"]) for a, b in zip(single["top_destabilizing"], single["top_destabilizing"][1:])):
        return False

    matrix = single["ddg_matrix"]
    if request.include_matrix:
        if not isinstance(matrix, list) or len(matrix) != len(sequence) or any(not isinstance(row, list) or len(row) != len(CANONICAL_AA) for row in matrix):
            return False
        if any(not _finite_number(value) for row in matrix for value in row):
            return False
        for index, residue in enumerate(sequence):
            if abs(float(matrix[index][CANONICAL_AA.index(residue)])) > 1e-4:
                return False
        if matrix_sha256(matrix) != single["matrix_sha256"]:
            return False
        minimum = min(float(value) for row in matrix for value in row)
        maximum = max(float(value) for row in matrix for value in row)
        if abs(float(single["min_predicted_ddg"]) - minimum) > 1e-6 or abs(float(single["max_predicted_ddg"]) - maximum) > 1e-6:
            return False
        stabilizing, destabilizing = top_ddg_entries(matrix, sequence, limit=TOP_K)
        if single["top_stabilizing"] != stabilizing or single["top_destabilizing"] != destabilizing:
            return False
        for entry in predictions:
            value = float(matrix[entry["position_1based"] - 1][CANONICAL_AA.index(entry["mutant"])])
            if abs(value - float(entry["predicted_ddg"])) > 1e-6:
                return False
    elif matrix is not None:
        return False
    return True


def _valid_multi(multi: Any, request: SpursStabilityInput, sequence: str) -> bool:
    if not isinstance(multi, dict) or set(multi) != {"alphabet", "predictions"}:
        return False
    if multi["alphabet"] != CANONICAL_AA:
        return False
    try:
        expected_sets = parse_multi_mutation_sets(request.mutations)
        if not expected_sets:
            return False
        validate_mutations_against_sequence(expected_sets, sequence, multi=True)
    except ValueError:
        return False
    predictions = multi["predictions"]
    if not isinstance(predictions, list) or len(predictions) != len(expected_sets):
        return False
    for tokens, entry in zip(expected_sets, predictions):
        if not isinstance(entry, dict) or set(entry) != {"mutations", "positions_1based", "predicted_ddg", "direction"}:
            return False
        if entry["mutations"] != tokens:
            return False
        expected_positions = [int(token[1:-1]) for token in tokens]
        if entry["positions_1based"] != expected_positions:
            return False
        if not _finite_number(entry["predicted_ddg"]) or entry["direction"] != ddg_direction(float(entry["predicted_ddg"])):
            return False
    return True


def spurs_stability_result_validator(result: Any, arguments: dict) -> bool:
    """Fail-closed, input-bound validator for predict_stability_with_spurs."""
    try:
        data = json.loads(result) if isinstance(result, str) else result
        if not isinstance(data, dict) or _nonfinite_present(data):
            return False
        request = SpursStabilityInput.model_validate(arguments)
        sequence = normalize_sequence(request.sequence)
        pdb_path = Path(request.pdb_path).expanduser().resolve()
        if set(data) != {
            "status", "tool", "version", "backend", "result_kind", "model", "sequence", "sequence_sha256",
            "sequence_length", "structure", "model_identity", "sign_convention", "single_substitution",
            "multi_substitution", "warnings", "limitations", "gpu", "runtime",
        }:
            return False
        if data["status"] != "ok" or data["tool"] != TOOL_NAME or data["backend"] != BACKEND:
            return False
        if data["result_kind"] != "computed_prediction" or data["version"] != VERSION or data["model"] != request.model:
            return False
        if data["sequence"] != sequence:
            return False
        if isinstance(data["sequence_length"], bool) or not isinstance(data["sequence_length"], int):
            return False
        if data["sequence_length"] != len(sequence):
            return False
        if data["sequence_sha256"] != hashlib.sha256(sequence.encode("ascii")).hexdigest():
            return False

        structure = data["structure"]
        if not isinstance(structure, dict) or set(structure) != {
            "pdb_path", "pdb_sha256", "chain_id", "parsed_chain_sequence_matches", "residue_count",
            "backbone_atoms_required",
        }:
            return False
        if structure["pdb_path"] != str(pdb_path) or structure["chain_id"] != request.chain_id:
            return False
        if structure["parsed_chain_sequence_matches"] is not True or structure["backbone_atoms_required"] != ["N", "CA", "C", "O"]:
            return False
        if not pdb_path.is_file() or structure["pdb_sha256"] != sha256_file(pdb_path):
            return False
        if isinstance(structure["residue_count"], bool) or not isinstance(structure["residue_count"], int):
            return False
        try:
            parsed = parse_pdb_chain(pdb_path, request.chain_id, sequence)
        except PdbValidationError:
            return False
        if int(structure["residue_count"]) != int(parsed["residue_count"]):
            return False

        if data["model_identity"] != model_identity_for(request.model):
            return False
        if data["sign_convention"] != SIGN_CONVENTION:
            return False

        warnings = data["warnings"]
        if not isinstance(warnings, list) or not warnings or not all(isinstance(item, str) and item.strip() for item in warnings):
            return False
        has_short = any(item.startswith("short_peptide_ood:") for item in warnings)
        if has_short != (len(sequence) < SHORT_PEPTIDE_OOD_LENGTH):
            return False
        if not any(item.startswith("fixed_backbone_assumption:") for item in warnings):
            return False
        if not any(item.startswith("single_chain_only:") for item in warnings):
            return False
        limitations = data["limitations"]
        if not isinstance(limitations, list) or not limitations or not all(isinstance(item, str) and item.strip() for item in limitations):
            return False

        gpu = data["gpu"]
        if not isinstance(gpu, dict) or set(gpu) != {
            "device", "gpu_device", "gpu_name", "gpu_required", "cpu_fallback", "cpu_threads", "offline",
        }:
            return False
        if not str(gpu["device"]).startswith("cuda") or not str(gpu["gpu_name"]).strip() or not str(gpu["gpu_device"]).strip():
            return False
        if gpu["gpu_required"] is not True or gpu["cpu_fallback"] is not False or gpu["offline"] is not True:
            return False
        if isinstance(gpu["cpu_threads"], bool) or not isinstance(gpu["cpu_threads"], int) or not 1 <= gpu["cpu_threads"] <= 4:
            return False

        runtime = data["runtime"]
        if not isinstance(runtime, dict) or set(runtime) != {
            "worker_elapsed_seconds", "model_load_seconds", "inference_seconds", "python_version",
            "torch_version", "cuda_version", "fair_esm_version", "omegaconf_version", "numpy_version",
            "cpu_threads",
        }:
            return False
        for key in ("worker_elapsed_seconds", "model_load_seconds", "inference_seconds"):
            if not _finite_number(runtime[key]) or float(runtime[key]) < 0.0:
                return False
        for key in ("python_version", "torch_version", "cuda_version", "fair_esm_version", "omegaconf_version", "numpy_version"):
            if not isinstance(runtime[key], str) or not runtime[key].strip():
                return False
        if runtime["cpu_threads"] != gpu["cpu_threads"]:
            return False

        if request.model == "spurs":
            if data["multi_substitution"] is not None:
                return False
            if not _valid_single(data["single_substitution"], request, sequence):
                return False
        else:
            if data["single_substitution"] is not None:
                return False
            if not _valid_multi(data["multi_substitution"], request, sequence):
                return False
        return True
    except (ValidationError, ValueError, TypeError, KeyError, OSError, json.JSONDecodeError, OverflowError):
        return False


@peppilot_tool(
    name=TOOL_NAME,
    description=(
        "Run real offline GPU SPURS-1 structure-conditioned stability inference from the shared local checkpoints. "
        "Requires both the target chain sequence and a complete PDB backbone (N/CA/C/O) for the same chain. "
        "The 'spurs' model returns a 20-column single-substitution predicted ddG matrix (negative = stabilizing, "
        "positive = destabilizing, wild type = 0); 'spurs_multi' returns combined predicted ddG for exactly "
        "two-substitution candidates. Outputs are computed model predictions, not experimental measurements and not Tm."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=SpursStabilityInput,
    tags=["protein", "peptide", "stability", "ddG", "spurs", "gpu", "structure"],
    requires_network=False,
    result_kind="computed_prediction",
    result_validator=spurs_stability_result_validator,
)
def predict_stability_with_spurs(sequence: str, pdb_path: str, chain_id: str = "A", model: Literal["spurs", "spurs_multi"] = "spurs", mutations: str = "", include_matrix: bool = False, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> str:
    return _run_spurs_prediction(sequence, pdb_path, chain_id, model, mutations, include_matrix, timeout)
