"""Isolated local GPU worker for verified official NetSolP-1.0 ONNX inference.

Invoked as ``python -I netsolp_worker.py`` from a neutral working directory with a JSON
request on stdin. Verifies the official quantized source artifact, the deterministic
FP32 dequantized CUDA graph, and the official alphabet by size and SHA-256, enables ONNX
Runtime profiling, and fails closed unless the profiler proves MatMul/Gemm/Softmax kernels
executed on CUDAExecutionProvider. Prints one JSON line on stdout.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import platform
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MAX_SEQUENCE_LENGTH = 1022
EXPECTED_ALL_TOKENS = [
    "<null_0>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T",
    "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
    "O", ".", "-", "<null_1>", "<cls>", "<mask>", "<sep>",
]
EXPECTED_TOK_TO_IDX = {tok: idx for idx, tok in enumerate(EXPECTED_ALL_TOKENS)}
CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
GPU_DEVICE_RE = re.compile(r"^(?:\d+|GPU-[A-Za-z0-9-]+)$")

MATRIX_MULTIPLY_OPS = frozenset({
    "MatMul", "Gemm", "MatMulInteger", "QLinearMatMul", "Attention", "FusedMatMul",
})
ATTENTION_OPS = frozenset({"Softmax"})


class WorkerError(Exception):
    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type


class _SafeAlphabet:
    """Inert state holder for the official ESM alphabet pickle; no code executes."""


class _RestrictedAlphabetUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "esm.data" and name == "Alphabet":
            return _SafeAlphabet
        raise pickle.UnpicklingError(f"blocked pickle global {module}.{name}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_artifact(label: str, path: Path, expected_size: Any, expected_sha256: Any) -> None:
    if type(expected_size) is not int or expected_size <= 0:
        raise WorkerError("integrity", f"{label}: invalid expected size")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise WorkerError("integrity", f"{label}: invalid expected sha256")
    if not path.is_file():
        raise WorkerError("integrity", f"{label} missing: {path}")
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise WorkerError(
            "integrity",
            f"{label} size mismatch: expected {expected_size}, got {actual_size} ({path})",
        )
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha256:
        raise WorkerError(
            "integrity",
            f"{label} sha256 mismatch: expected {expected_sha256}, got {actual_sha} ({path})",
        )


def _load_alphabet(path: Path) -> _SafeAlphabet:
    try:
        with path.open("rb") as handle:
            alphabet = _RestrictedAlphabetUnpickler(handle).load()
    except Exception as exc:
        raise WorkerError("integrity", f"official ESM12 alphabet pickle rejected: {exc}") from exc
    if not isinstance(alphabet, _SafeAlphabet):
        raise WorkerError("integrity", "official ESM12 alphabet pickle has unexpected type")
    attrs = {
        "prepend_bos": True,
        "append_eos": False,
        "cls_idx": 32,
        "padding_idx": 1,
        "eos_idx": 2,
        "unk_idx": 3,
        "mask_idx": 33,
    }
    for name, expected in attrs.items():
        if getattr(alphabet, name, None) != expected:
            raise WorkerError("integrity", f"alphabet attribute {name} mismatch")
    if list(getattr(alphabet, "all_toks", [])) != EXPECTED_ALL_TOKENS:
        raise WorkerError("integrity", "alphabet token table mismatch")
    if dict(getattr(alphabet, "tok_to_idx", {})) != EXPECTED_TOK_TO_IDX:
        raise WorkerError("integrity", "alphabet token index map mismatch")
    return alphabet


def _tokenize(sequence: str, alphabet: _SafeAlphabet) -> tuple[Any, Any, Any]:
    tok_to_idx = alphabet.tok_to_idx
    if not sequence or len(sequence) > MAX_SEQUENCE_LENGTH:
        raise WorkerError("invalid_input", "sequence length out of range")
    if not set(sequence) <= CANONICAL_AA:
        raise WorkerError("invalid_input", "sequence contains non-canonical amino-acid letters")
    try:
        import numpy as np
    except ImportError as exc:
        raise WorkerError("unavailable", f"numpy unavailable in worker: {exc}") from exc

    # Exact official PredictionServer/data.py BatchConverter semantics:
    # prepend_bos=True, append_eos=False, lengths=len(sequence), mask excludes pad/cls/eos.
    tokens = np.asarray(
        [[alphabet.cls_idx, *[int(tok_to_idx[ch]) for ch in sequence]]],
        dtype=np.int64,
    )
    lengths = np.asarray([len(sequence)], dtype=np.int64)
    non_pad_mask = ~(
        (tokens == int(alphabet.padding_idx))
        | (tokens == int(alphabet.cls_idx))
        | (tokens == int(alphabet.eos_idx))
    )
    if int(non_pad_mask.sum()) != len(sequence):
        raise WorkerError("integrity", "token mask length does not match sequence length")
    return tokens, lengths, non_pad_mask


def _sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_value = math.exp(logit)
    return exp_value / (1.0 + exp_value)


def _profiled_execution_proof(profile_path: Path, active_providers: list[str]) -> dict[str, Any]:
    try:
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkerError("execution_error", f"failed to parse ORT profile: {exc}") from exc
    if not isinstance(raw, list):
        raise WorkerError("execution_error", "ORT profile has unexpected structure")
    runs = [
        event for event in raw
        if event.get("cat") == "Session" and event.get("name") == "model_run"
    ]
    if not runs:
        raise WorkerError("execution_error", "ORT profiler recorded no model_run events")
    run = runs[-1]
    start = run.get("ts", 0)
    end = start + (run.get("dur", 0) or 0)
    events = [
        event for event in raw
        if event.get("cat") == "Node"
        and isinstance(event.get("args"), dict)
        and "provider" in event["args"]
        and start <= event.get("ts", 0) < end
    ]
    if not events:
        raise WorkerError("execution_error", "ORT profiler recorded no kernel events for inference")

    provider_counts = {"CUDAExecutionProvider": 0, "CPUExecutionProvider": 0}
    provider_time = {"CUDAExecutionProvider": 0.0, "CPUExecutionProvider": 0.0}
    op_stats: dict[str, dict[str, Any]] = {}
    for event in events:
        args = event["args"]
        provider = str(args.get("provider", "unknown"))
        op_name = str(args.get("op_name", "unknown"))
        duration_us = float(event.get("dur", 0) or 0)
        if provider not in provider_counts:
            provider_counts[provider] = 0
            provider_time[provider] = 0.0
        provider_counts[provider] += 1
        provider_time[provider] += duration_us
        if op_name in MATRIX_MULTIPLY_OPS or op_name in ATTENTION_OPS:
            entry = op_stats.setdefault(
                op_name,
                {
                    "count": 0,
                    "provider_counts": {"CUDAExecutionProvider": 0, "CPUExecutionProvider": 0},
                    "provider_time_ms": {"CUDAExecutionProvider": 0.0, "CPUExecutionProvider": 0.0},
                },
            )
            entry["count"] += 1
            if provider in entry["provider_counts"]:
                entry["provider_counts"][provider] += 1
                entry["provider_time_ms"][provider] += duration_us

    def _select_ops(allowed: frozenset[str]) -> dict[str, Any]:
        selected = {}
        for op_name in sorted(op for op in op_stats if op in allowed):
            entry = op_stats[op_name]
            selected[op_name] = {
                "count": int(entry["count"]),
                "provider_counts": {
                    provider: int(entry["provider_counts"].get(provider, 0))
                    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
                },
                "provider_time_ms": {
                    provider: round(entry["provider_time_ms"].get(provider, 0.0) / 1000.0, 6)
                    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
                },
            }
        return selected

    matrix_ops = _select_ops(MATRIX_MULTIPLY_OPS)
    attention_ops = _select_ops(ATTENTION_OPS)
    matrix_cuda_count = sum(
        item["provider_counts"]["CUDAExecutionProvider"] for item in matrix_ops.values()
    )
    matrix_cpu_count = sum(
        item["provider_counts"]["CPUExecutionProvider"] for item in matrix_ops.values()
    )
    matrix_cuda_ms = sum(
        item["provider_time_ms"]["CUDAExecutionProvider"] for item in matrix_ops.values()
    )
    matrix_cpu_ms = sum(
        item["provider_time_ms"]["CPUExecutionProvider"] for item in matrix_ops.values()
    )
    matrix_total_ms = matrix_cuda_ms + matrix_cpu_ms
    matrix_cuda_fraction = round(matrix_cuda_ms / matrix_total_ms, 6) if matrix_total_ms > 0 else 0.0
    total_cuda_ms = provider_time["CUDAExecutionProvider"] / 1000.0
    total_cpu_ms = provider_time["CPUExecutionProvider"] / 1000.0
    total_ms = total_cuda_ms + total_cpu_ms
    kernel_cuda_fraction = round(total_cuda_ms / total_ms, 6) if total_ms > 0 else 0.0
    cpu_only_matrix_ops = sorted(
        op_name
        for op_name, item in matrix_ops.items()
        if item["provider_counts"]["CPUExecutionProvider"] > 0
        or item["provider_counts"]["CUDAExecutionProvider"] == 0
    )
    cpu_only_attention_ops = sorted(
        op_name
        for op_name, item in attention_ops.items()
        if item["provider_counts"]["CPUExecutionProvider"] > 0
        or item["provider_counts"]["CUDAExecutionProvider"] == 0
    )
    verified = bool(
        active_providers[:1] == ["CUDAExecutionProvider"]
        and "CUDAExecutionProvider" in active_providers
        and matrix_ops
        and attention_ops
        and matrix_cuda_count > 0
        and matrix_cpu_count == 0
        and matrix_cpu_ms == 0.0
        and not cpu_only_matrix_ops
        and not cpu_only_attention_ops
        and kernel_cuda_fraction >= 0.5
    )
    proof = {
        "profiler_enabled": True,
        "profiling_api": "onnxruntime.SessionOptions.enable_profiling",
        "runs_recorded": len(runs),
        "profiled_run_index": len(runs),
        "kernel_events_total": len(events),
        "provider_kernel_counts": provider_counts,
        "provider_kernel_time_ms": {
            "CUDAExecutionProvider": round(total_cuda_ms, 6),
            "CPUExecutionProvider": round(total_cpu_ms, 6),
        },
        "matrix_multiply_ops": matrix_ops,
        "attention_ops": attention_ops,
        "matrix_multiply_cuda_count": matrix_cuda_count,
        "matrix_multiply_cpu_count": matrix_cpu_count,
        "matrix_multiply_cuda_time_ms": round(matrix_cuda_ms, 6),
        "matrix_multiply_cpu_time_ms": round(matrix_cpu_ms, 6),
        "matrix_multiply_cuda_time_fraction": matrix_cuda_fraction,
        "kernel_time_cuda_fraction": kernel_cuda_fraction,
        "cpu_only_matrix_multiply_ops": cpu_only_matrix_ops,
        "gpu_execution_verified": verified,
    }
    if not verified:
        raise WorkerError(
            "unavailable",
            "profiled inference did not verify matrix-multiply/attention execution on CUDA "
            f"(matrix_ops={matrix_ops}, attention_ops={attention_ops}, "
            f"cpu_only_matrix_ops={cpu_only_matrix_ops}, cpu_only_attention_ops={cpu_only_attention_ops}, "
            f"kernel_cuda_fraction={kernel_cuda_fraction}); refusing provider-only GPU claim",
        )
    return proof


def run(request: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    if not isinstance(request, dict):
        raise WorkerError("invalid_input", "worker request must be a JSON object")
    sequence = request.get("sequence")
    if not isinstance(sequence, str):
        raise WorkerError("invalid_input", "sequence must be a string")
    gpu_device = request.get("gpu_device")
    if not isinstance(gpu_device, str) or not GPU_DEVICE_RE.fullmatch(gpu_device):
        raise WorkerError("invalid_input", "gpu_device must be an explicit physical GPU id")
    model_path = Path(str(request.get("model_path", "")))
    source_model_path = Path(str(request.get("source_official_model_path", "")))
    alphabet_path = Path(str(request.get("alphabet_path", "")))
    _verify_artifact("GPU FP32 model", model_path, request.get("model_size"), request.get("model_sha256"))
    _verify_artifact(
        "official quantized source artifact",
        source_model_path,
        request.get("source_official_model_size"),
        request.get("source_official_model_sha256"),
    )
    _verify_artifact(
        "alphabet", alphabet_path, request.get("alphabet_size"), request.get("alphabet_sha256")
    )
    alphabet = _load_alphabet(alphabet_path)
    tokens, lengths, non_pad_mask = _tokenize(sequence, alphabet)
    threads = request.get("intra_op_num_threads", 1)
    if type(threads) is not int or not (1 <= threads <= 4):
        raise WorkerError("invalid_input", "intra_op_num_threads must be an integer in [1, 4]")

    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise WorkerError("unavailable", f"ONNX Runtime runtime unavailable: {exc}") from exc

    available = list(ort.get_available_providers())
    if "CUDAExecutionProvider" not in available:
        raise WorkerError(
            "unavailable",
            f"CUDAExecutionProvider unavailable (providers={available}); no CPU fallback allowed",
        )

    profile_prefix = str(
        Path(tempfile.gettempdir()) / f"bioma_netsolp_profile_{os.getpid()}_{int(time.time() * 1000)}"
    )
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = threads
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session_options.log_severity_level = 3
    session_options.enable_profiling = True
    session_options.profile_file_prefix = profile_prefix
    load_started = time.perf_counter()
    try:
        session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CUDAExecutionProvider"],
        )
    except Exception as exc:
        raise WorkerError("unavailable", f"failed to create CUDA ONNX Runtime session: {exc}") from exc
    session_load_ms = (time.perf_counter() - load_started) * 1000.0
    active_providers = list(session.get_providers())
    provider_options = dict(session.get_provider_options())
    if active_providers[:1] != ["CUDAExecutionProvider"] or "CUDAExecutionProvider" not in provider_options:
        raise WorkerError(
            "unavailable",
            f"CUDAExecutionProvider was not active (providers={active_providers}); no CPU fallback allowed",
        )
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    if [item.name for item in inputs] != ["tokens", "lengths", "non_pad_mask"]:
        raise WorkerError(
            "integrity",
            f"unexpected official NetSolP ONNX inputs: {[item.name for item in inputs]}",
        )
    if [item.name for item in outputs] != ["output"]:
        raise WorkerError(
            "integrity",
            f"unexpected official NetSolP ONNX outputs: {[item.name for item in outputs]}",
        )

    feed = {"tokens": tokens, "lengths": lengths, "non_pad_mask": non_pad_mask}
    profile_path: Path | None = None
    try:
        # Warm up CUDA kernels/allocations; the second run is profiled and returned.
        warm_started = time.perf_counter()
        try:
            warm_output = session.run(["output"], feed)[0]
        except Exception as exc:
            raise WorkerError("execution_error", f"CUDA ONNX Runtime warmup failed: {exc}") from exc
        warmup_ms = (time.perf_counter() - warm_started) * 1000.0
        inference_started = time.perf_counter()
        try:
            raw_output = session.run(["output"], feed)[0]
        except Exception as exc:
            raise WorkerError("execution_error", f"CUDA ONNX Runtime inference failed: {exc}") from exc
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        profile_started = time.perf_counter()
        profile_name = session.end_profiling()
        if not profile_name:
            raise WorkerError("execution_error", "ORT profiler returned no profile path")
        profile_path = Path(profile_name)
        proof = _profiled_execution_proof(profile_path, active_providers)
        profile_parse_ms = (time.perf_counter() - profile_started) * 1000.0
    finally:
        if profile_path is not None:
            try:
                profile_path.unlink(missing_ok=True)
            except OSError:
                pass

    warm_values = np.asarray(warm_output, dtype=np.float64).reshape(-1)
    values = np.asarray(raw_output, dtype=np.float64).reshape(-1)
    if warm_values.size != 1 or values.size != 1:
        raise WorkerError("execution_error", "expected scalar model output for single sequence")
    logit = float(values[0])
    if not math.isfinite(logit):
        raise WorkerError("execution_error", "model produced non-finite logit")
    if abs(float(warm_values[0]) - logit) > 1e-3:
        raise WorkerError("execution_error", "warmup and inference logits disagree unexpectedly")
    probability = _sigmoid(logit)
    if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
        raise WorkerError("execution_error", "invalid probability computed from logit")
    worker_elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "status": "ok",
        "predicted_solubility": round(probability, 6),
        "predicted_solubility_logit": round(logit, 6),
        "runtime": {
            "device": "cuda",
            "provider": active_providers[0],
            "providers": active_providers,
            "gpu_device": gpu_device,
            "onnxruntime_version": ort.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "intra_op_num_threads": threads,
            "inter_op_num_threads": 1,
            "session_load_ms": round(session_load_ms, 3),
            "warmup_ms": round(warmup_ms, 3),
            "inference_ms": round(inference_ms, 3),
            "worker_elapsed_ms": round(worker_elapsed_ms, 3),
            "profile_parse_ms": round(profile_parse_ms, 3),
            "gpu_execution_proof": proof,
        },
    }


def main() -> int:
    try:
        raw_request = sys.stdin.read()
        request = json.loads(raw_request)
        result = run(request)
    except WorkerError as exc:
        print(json.dumps({"status": "error", "error_type": exc.error_type, "error": str(exc)}))
        return 1
    except json.JSONDecodeError as exc:
        print(json.dumps({"status": "error", "error_type": "invalid_input", "error": f"invalid JSON: {exc}"}))
        return 1
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - defensive worker boundary
        print(json.dumps({
            "status": "error",
            "error_type": "execution_error",
            "error": f"{type(exc).__name__}: {exc}",
        }))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
