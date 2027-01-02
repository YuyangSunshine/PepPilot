#!/usr/bin/env python3
"""Isolated offline GPU worker for real SPURS-1 checkpoint inference.

Invoked as ``python -I spurs_worker.py REQUEST.json`` from a neutral working
directory.  The worker verifies every pinned artifact (reviewed SPURS source
tree, configs, checkpoints and ESM-2 backbone), inserts the source root
explicitly, refuses network/hub access and CPU execution, and loads only the
official ``spurs`` or ``spurs_multi`` checkpoint from the supplied directory.
It never runs inside the downloaded repository and never imports code from the
caller's current directory.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# The private helper directory is inserted explicitly; ``-I`` does not add it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CANONICAL_AA,
    PdbValidationError,
    ddg_direction,
    matrix_sha256,
    parse_pdb_chain,
    sha256_file,
    source_tree_sha256,
    top_ddg_entries,
)


class WorkerError(Exception):
    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


def _digest(path: Path) -> str:
    return sha256_file(path)


def _verify_file(label: str, path: Path, expected_sha256: str) -> None:
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise WorkerError("integrity", f"{label}: invalid expected sha256")
    if not path.is_file():
        raise WorkerError("integrity", f"{label} missing: {path}")
    actual = _digest(path)
    if actual != expected_sha256:
        raise WorkerError("integrity", f"{label} sha256 mismatch: expected {expected_sha256}, got {actual}")


def _verify_source(root: Path, expected_tree_sha256: str) -> None:
    if not root.is_dir():
        raise WorkerError("unavailable", f"reviewed SPURS source root missing: {root}")
    actual = source_tree_sha256(root)
    if actual != expected_tree_sha256:
        raise WorkerError(
            "integrity",
            f"SPURS source tree sha256 mismatch: expected {expected_tree_sha256}, got {actual}",
        )


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _install_offline_guards(esm2_path: Path) -> None:
    """Replace hub ESM loading with the pinned local checkpoint only."""
    import esm

    real_local = esm.pretrained.load_model_and_alphabet_local

    def _local_only(name: str, **kwargs: Any):
        if name != "esm2_t33_650M_UR50D":
            raise WorkerError(
                "unavailable",
                f"refusing implicit ESM download for {name!r}; only the pinned local ESM-2 650M backbone is allowed",
            )
        return real_local(str(esm2_path), **kwargs)

    esm.pretrained.load_model_and_alphabet_hub = _local_only
    try:
        import huggingface_hub

        def _blocked(*_args: Any, **_kwargs: Any):
            raise WorkerError("unavailable", "network/hub access is disabled in the offline SPURS worker")

        huggingface_hub.hf_hub_download = _blocked
    except Exception:  # noqa: BLE001, S110 - optional hub hardening
        pass


def _matrix_payload(matrix: list[list[float]], sequence: str, include_matrix: bool) -> dict[str, Any]:
    length = len(sequence)
    if len(matrix) != length or any(len(row) != len(CANONICAL_AA) for row in matrix):
        raise WorkerError("execution_error", "SPURS ddG matrix shape does not match the parsed chain")
    if any(not math.isfinite(float(value)) for row in matrix for value in row):
        raise WorkerError("execution_error", "SPURS ddG matrix contains non-finite values")
    wild_type_zero_max_abs = 0.0
    for index, residue in enumerate(sequence):
        try:
            column = CANONICAL_AA.index(residue)
        except ValueError as exc:
            raise WorkerError("invalid_input", f"sequence residue {residue!r} is not canonical") from exc
        wild_type_zero_max_abs = max(wild_type_zero_max_abs, abs(float(matrix[index][column])))
    if wild_type_zero_max_abs > 1e-4:
        raise WorkerError("execution_error", "SPURS wild-type ddG column is not normalized to zero")
    minimum = min(float(value) for row in matrix for value in row)
    maximum = max(float(value) for row in matrix for value in row)
    digest = matrix_sha256(matrix)
    top_stabilizing, top_destabilizing = top_ddg_entries(matrix, sequence, limit=5)

    payload: dict[str, Any] = {
        "alphabet": CANONICAL_AA,
        "shape": [length, len(CANONICAL_AA)],
        "wild_type_zero_max_abs": round(wild_type_zero_max_abs, 9),
        "min_predicted_ddg": round(minimum, 9),
        "max_predicted_ddg": round(maximum, 9),
        "matrix_sha256": digest,
        "predictions": [],
        "top_stabilizing": top_stabilizing,
        "top_destabilizing": top_destabilizing,
        "ddg_matrix": matrix if include_matrix else None,
    }
    return payload


def _single_predictions(
    matrix: list[list[float]],
    mutations: list[str],
    sequence: str,
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    for token in mutations:
        wild_type = token[0]
        position = int(token[1:-1])
        mutant = token[-1]
        if sequence[position - 1] != wild_type:
            raise WorkerError("invalid_input", f"mutation {token} wild type does not match the parsed chain")
        value = float(matrix[position - 1][CANONICAL_AA.index(mutant)])
        predictions.append(
            {
                "mutation": token,
                "position_1based": position,
                "wild_type": wild_type,
                "mutant": mutant,
                "predicted_ddg": round(value, 9),
                "direction": ddg_direction(value),
            }
        )
    return predictions


def run(request: dict[str, Any]) -> dict[str, Any]:
    sequence = request["sequence"]
    chain_id = request["chain_id"]
    pdb_path = Path(request["pdb_path"])
    model_variant = request["model"]
    if request.get("pdb_sha256") != _digest(pdb_path):
        raise WorkerError("integrity", "input PDB digest changed before worker execution")

    _verify_file("SPURS config", Path(request["config_path"]), request["config_sha256"])
    _verify_file("SPURS checkpoint", Path(request["checkpoint_path"]), request["checkpoint_sha256"])
    _verify_file("ESM-2 650M backbone", Path(request["esm2_path"]), request["esm2_sha256"])

    source_root = Path(request["source_root"])
    _verify_source(source_root, request["source_tree_sha256"])

    # Validate the copied PDB once more before touching model code.
    try:
        parsed = parse_pdb_chain(pdb_path, chain_id, sequence)
    except PdbValidationError as exc:
        raise WorkerError("invalid_input", str(exc)) from exc
    if parsed["sequence"] != sequence:
        raise WorkerError("invalid_input", "PDB/sequence correspondence failed inside the worker")

    import torch

    if not isinstance(request.get("cpu_threads"), int) or not (1 <= request["cpu_threads"] <= 4):
        raise WorkerError("invalid_input", "cpu_threads must be an integer in [1, 4]")
    threads = request["cpu_threads"]
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except (RuntimeError, ValueError):
        pass

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cuda_visible or cuda_visible.split(",")[0].strip().lower() in {"cpu", "none", "-1"}:
        raise WorkerError("unavailable", "CUDA_VISIBLE_DEVICES does not select a GPU; CPU fallback is disabled")
    if not torch.cuda.is_available():
        raise WorkerError("unavailable", "CUDA GPU is required for SPURS inference; CPU fallback is disabled")
    if torch.cuda.device_count() != 1:
        raise WorkerError(
            "unavailable",
            f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}; "
            "SPURS worker requires an explicit single-GPU lease",
        )
    torch.cuda.set_device(0)
    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)

    started = time.perf_counter()
    sys.path.insert(0, str(source_root))
    _install_offline_guards(Path(request["esm2_path"]))

    from spurs.inference import _load, parse_pdb, parse_pdb_for_mutation

    load_started = time.perf_counter()
    model, cfg = _load(request["config_path"], request["checkpoint_path"], model_variant, device)
    model.eval()
    model_load_seconds = time.perf_counter() - load_started

    pdb = parse_pdb(str(pdb_path), "query", chain_id, cfg, device=device)
    if pdb.get("seq") != sequence:
        raise WorkerError("execution_error", "SPURS parser produced a chain sequence that differs from the request")
    if pdb["X"].shape[1] != len(sequence):
        raise WorkerError("execution_error", "SPURS coordinate tensor length differs from the chain sequence")

    inference_started = time.perf_counter()
    if model_variant == "spurs":
        with torch.inference_mode():
            ddg = model(pdb, return_logits=True)
        if ddg.ndim != 2 or tuple(ddg.shape) != (len(sequence), len(CANONICAL_AA)):
            raise WorkerError("execution_error", f"unexpected SPURS ddG matrix shape: {tuple(ddg.shape)}")
        matrix = ddg.detach().to(torch.float64).cpu().tolist()
        payload = _matrix_payload(matrix, sequence, bool(request.get("include_matrix")))
        payload["predictions"] = _single_predictions(matrix, request["mutations"], sequence)
        single_substitution: dict[str, Any] | None = payload
        multi_substitution: dict[str, Any] | None = None
    elif model_variant == "spurs_multi":
        mut_ids, append_tensors = parse_pdb_for_mutation(request["mutations"])
        pdb["mut_ids"] = mut_ids.to(device)
        pdb["append_tensors"] = append_tensors.to(device)
        with torch.inference_mode():
            ddg = model(pdb)
        values = ddg.detach().to(torch.float64).cpu().reshape(-1).tolist()
        if len(values) != len(request["mutations"]):
            raise WorkerError("execution_error", "spurs_multi output count differs from the requested candidate sets")
        if any(not math.isfinite(float(value)) for value in values):
            raise WorkerError("execution_error", "spurs_multi produced non-finite values")
        predictions = []
        for tokens, value in zip(request["mutations"], values):
            positions = [int(token[1:-1]) for token in tokens]
            positions_1based = positions
            predictions.append(
                {
                    "mutations": list(tokens),
                    "positions_1based": positions_1based,
                    "predicted_ddg": round(float(value), 9),
                    "direction": ddg_direction(float(value)),
                }
            )
        single_substitution = None
        multi_substitution = {"alphabet": CANONICAL_AA, "predictions": predictions}
    else:
        raise WorkerError("invalid_input", f"unsupported SPURS model variant {model_variant!r}")
    inference_seconds = time.perf_counter() - inference_started
    elapsed = time.perf_counter() - started

    return {
        "status": "ok",
        "model": model_variant,
        "single_substitution": single_substitution,
        "multi_substitution": multi_substitution,
        "runtime": {
            "worker_elapsed_seconds": round(elapsed, 3),
            "model_load_seconds": round(model_load_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "python_version": platform.python_version(),
            "torch_version": getattr(torch, "__version__", None),
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "fair_esm_version": _version("fair-esm"),
            "omegaconf_version": _version("omegaconf"),
            "numpy_version": _version("numpy"),
            "cpu_threads": threads,
        },
        "gpu": {
            "device": device,
            "gpu_device": cuda_visible.split(",")[0].strip(),
            "gpu_name": gpu_name,
            "gpu_required": True,
            "cpu_fallback": False,
            "cpu_threads": threads,
            "offline": True,
        },
    }


def main() -> int:
    result_path: Path | None = None
    try:
        if len(sys.argv) != 2:
            raise WorkerError("invalid_input", "usage: spurs_worker.py REQUEST.json")
        request_path = Path(sys.argv[1])
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(request, dict):
            raise WorkerError("invalid_input", "worker request must be a JSON object")
        result_path = Path(request["result_path"])
        result = run(request)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps({"status": "ok", "model": request.get("model")}))
        return 0
    except WorkerError as exc:
        payload = {"status": "error", "error_type": exc.error_type, "error": str(exc)}
        if result_path is not None:
            try:
                result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except OSError:
                pass
        print(json.dumps(payload))
        return 1
    except Exception as exc:  # noqa: BLE001 - worker boundary must report failures
        payload = {
            "status": "error",
            "error_type": "execution_error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        if result_path is not None:
            try:
                result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except OSError:
                pass
        print(json.dumps({key: payload[key] for key in ("status", "error_type", "error")}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
