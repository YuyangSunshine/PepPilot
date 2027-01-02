"""Authentic offline GPU NetSolP-1.0 inference via verified official ONNX artifacts.

The official NetSolP-1.0 ONNX distribution is dynamically quantized and its
``MatMulInteger`` transformer kernels are assigned to CPUExecutionProvider by
ONNX Runtime 1.20 CUDA EP. To avoid a provider-only "GPU" claim, this module
runs a deterministic FP32 dequantization of the official ESM12 fold-0 solubility
ONNX weights (prepared by ``netsolp_prepare_fp32.py`` from the hash-pinned
official artifact). Every inference enables ONNX Runtime profiling and fails
closed unless the profiler proves all matrix-multiply and attention kernels
(MatMul/Gemm/Softmax) executed on CUDAExecutionProvider.

Only the official ESM12 fold-0 solubility artifact is provisioned. The full
official 5-fold/ESM1b/Distilled/Usability bundle is unavailable; usability and
full-ensemble claims fail closed. A retrained ESM-2 surrogate is never used.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MAX_SEQUENCE_LENGTH = 1022
SHORT_PEPTIDE_OOD_LENGTH = 50
DEFAULT_TIMEOUT_SECONDS = 300.0
MAX_THREADS = 4
DEFAULT_GPU_DEVICE = "4"

DEFAULT_MODELS_DIR = "/volume/users/judy/peptide_work/local_models/netsolp_official_20261229/weights"
DEFAULT_GPU_MODEL_PATH = (
    "/volume/users/judy/peptide_work/local_models/netsolp_gpu_fp32_20261229/"
    "weights/Solubility_ESM12_0_dequant_fp32.onnx"
)
DEFAULT_WORKER_PYTHON = "/volume/users/judy/peptide_work/local_models/netsolp_venv_20261229/bin/python"

BACKEND = "local_netsolp_onnx_cuda"
TOOL = "NetSolP"
MODEL_IDENTITY = "NetSolP-1.0:ESM12:solubility:fold0of5:dequant_fp32_cuda"

UPSTREAM_REPO = "https://github.com/tvinet/NetSolP-1.0"
UPSTREAM_COMMIT = "2b46f418d240f09e143e497b100662d90f46f124"
OFFICIAL_TARBALL = "https://services.healthtech.dtu.dk/services/NetSolP-1.0/netsolp-1.0.ALL.tar.gz"
MIRROR_REPO = "databricks-industry-solutions/genesis-workbench"
MIRROR_COMMIT = "cfd242bba736c29afaf07c26e0333480a1326132"
MIRROR_WEIGHTS_PATH = "modules/small_molecule/netsolp/netsolp_v1/weights"
DERIVATION_ID = (
    "dequantize_weight_uint8_to_fp32_and_replace_dynamic_quantized_MatMul_with_float_MatMul"
)
DERIVATION_SCRIPT = "src/peppilot/engines/netsolp_prepare_fp32.py"

# Exact reviewed artifact hashes. The alphabet is byte-identical to
# /opt/bio_tools/NetSolP-1.0/PredictionServer/models/ESM12_alphabet.pkl.
OFFICIAL_MODEL_SHA256 = "720b7cacea8b3ea5f52e99d51a698f4ebab6a15093aac06f8eb99a9a457c309c"
OFFICIAL_MODEL_SIZE = 88857726
GPU_MODEL_SHA256 = "512382db6b431029eb081110b5c75ff8f9b615281bbe745a84daeea1974f2554"
GPU_MODEL_SIZE = 343615914
ALPHABET_SHA256 = "8e3eb50cd9471d5a8444751717b3776cb93fca9c7773cd34da3136e77bf0efdd"
ALPHABET_SIZE = 812

EXPECTED_ALL_TOKENS = [
    "<null_0>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T",
    "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
    "O", ".", "-", "<null_1>", "<cls>", "<mask>", "<sep>",
]

ARTIFACTS: dict[str, dict[str, Any]] = {
    "solubility": {
        "model_file": "Solubility_ESM12_0_dequant_fp32.onnx",
        "model_sha256": GPU_MODEL_SHA256,
        "model_size": GPU_MODEL_SIZE,
        "source_official_file": "Solubility_ESM12_0_quantized.onnx",
        "source_official_sha256": OFFICIAL_MODEL_SHA256,
        "source_official_size": OFFICIAL_MODEL_SIZE,
        "alphabet_file": "ESM12_alphabet.pkl",
        "alphabet_sha256": ALPHABET_SHA256,
        "alphabet_size": ALPHABET_SIZE,
        "architecture": "ESM12",
        "task": "solubility",
        "fold": 0,
        "expected_folds": 5,
        "computed_folds": 1,
        "ensemble_complete": False,
        "derived_fp32_from_official_quantized": True,
        "derivation": DERIVATION_ID,
        "source_official_url": (
            f"https://raw.githubusercontent.com/{MIRROR_REPO}/{MIRROR_COMMIT}/"
            f"{MIRROR_WEIGHTS_PATH}/Solubility_ESM12_0_quantized.onnx"
        ),
        "alphabet_mirror_url": (
            f"https://raw.githubusercontent.com/{MIRROR_REPO}/{MIRROR_COMMIT}/"
            f"{MIRROR_WEIGHTS_PATH}/ESM12_alphabet.pkl"
        ),
    },
}

PROVISIONED_TASKS = ("solubility",)
UNAVAILABLE_TASKS = {
    "usability": (
        "Official NetSolP-1.0 Usability ONNX weights are not provisioned. The official "
        "DTU distribution https://services.healthtech.dtu.dk/services/NetSolP-1.0/netsolp-1.0.ALL.tar.gz "
        "was unreachable from this environment, and no reviewed official Usability artifact "
        "was available. No surrogate or fabricated usability value is returned."
    ),
}

_SEQUENCE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_UID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_GPU_DEVICE_RE = re.compile(r"^(?:\d+|GPU-[A-Za-z0-9-]+)$")


class NetSolPInputError(ValueError):
    """Invalid NetSolP tool input."""


class NetSolPUnavailableError(RuntimeError):
    """Required official NetSolP artifact/backend is unavailable; fail closed."""


class NetSolPExecutionError(RuntimeError):
    """Local worker failed or returned an invalid payload."""


def normalize_sequence(sequence: Any) -> str:
    if not isinstance(sequence, str):
        raise NetSolPInputError("sequence must be a string")
    seq = re.sub(r"\s+", "", sequence).upper()
    if not seq:
        raise NetSolPInputError("sequence must not be empty")
    if len(seq) > MAX_SEQUENCE_LENGTH:
        raise NetSolPInputError(
            f"sequence length {len(seq)} exceeds NetSolP-1.0 maximum {MAX_SEQUENCE_LENGTH}; "
            "truncation is not performed silently"
        )
    if not _SEQUENCE_RE.fullmatch(seq):
        raise NetSolPInputError(
            "sequence must contain only the canonical 20 amino-acid letters "
            "(ACDEFGHIKLMNPQRSTVWY)"
        )
    return seq


def validate_uniprot_id(uniprot_id: Any) -> str:
    if not isinstance(uniprot_id, str):
        raise NetSolPInputError("uniprot_id must be a string")
    uid = uniprot_id.strip()
    if not _UID_RE.fullmatch(uid):
        raise NetSolPInputError(
            "uniprot_id must be 1-64 characters matching ^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$"
        )
    return uid


def _requested_tasks(prediction_type: Any) -> tuple[str, list[str]]:
    if not isinstance(prediction_type, str):
        raise NetSolPInputError("prediction_type must be one of S, U, SU")
    pred = prediction_type.strip().upper()
    if pred not in {"S", "U", "SU"}:
        raise NetSolPInputError("prediction_type must be one of S, U, SU")
    tasks = []
    if "S" in pred:
        tasks.append("solubility")
    if "U" in pred:
        tasks.append("usability")
    return pred, tasks


def _models_dir() -> Path:
    return Path(os.environ.get("BIOMA_NETSOLP_MODELS_DIR", DEFAULT_MODELS_DIR)).expanduser()


def _gpu_model_path() -> Path:
    raw = os.environ.get("BIOMA_NETSOLP_GPU_MODEL_PATH", "").strip()
    return Path(raw).expanduser() if raw else Path(DEFAULT_GPU_MODEL_PATH)


def _worker_python() -> Path:
    return Path(os.environ.get("BIOMA_NETSOLP_PYTHON", DEFAULT_WORKER_PYTHON)).expanduser()


def _bounded_threads() -> int:
    raw = os.environ.get("BIOMA_NETSOLP_CPU_THREADS", "1").strip() or "1"
    try:
        value = int(raw)
    except ValueError:
        value = 1
    return max(1, min(value, MAX_THREADS))


def resolve_gpu_device() -> str:
    """Resolve one physical GPU id; default GPU 4 unless explicitly overridden."""
    raw = os.environ.get("BIOMA_NETSOLP_GPU", "").strip()
    if raw:
        value = raw.split(",")[0].strip()
        if value.lower() in {"", "cpu", "none", "-1"} or not _GPU_DEVICE_RE.fullmatch(value):
            raise NetSolPUnavailableError(
                f"BIOMA_NETSOLP_GPU={raw!r} does not select a valid CUDA GPU; fail closed"
            )
        return value
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        value = raw.split(",")[0].strip()
        if value.lower() in {"", "cpu", "none", "-1"} or not _GPU_DEVICE_RE.fullmatch(value):
            raise NetSolPUnavailableError(
                f"CUDA_VISIBLE_DEVICES={raw!r} does not select a valid CUDA GPU; fail closed"
            )
        return value
    return DEFAULT_GPU_DEVICE


def _remaining_seconds() -> float | None:
    try:
        from peppilot.engines.stella._runtime import remaining
    except Exception:  # noqa: BLE001 - optional runtime dependency
        return None
    try:
        return remaining()
    except Exception:  # noqa: BLE001 - optional runtime dependency
        return None


def _effective_timeout(timeout: Any) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise NetSolPInputError("timeout must be a number of seconds")
    value = float(timeout)
    if not math.isfinite(value) or not (1.0 <= value <= 1800.0):
        raise NetSolPInputError("timeout must be a finite number of seconds in [1, 1800]")
    remaining = _remaining_seconds()
    if remaining is not None:
        if remaining <= 0:
            raise NetSolPUnavailableError("task monotonic deadline exceeded")
        value = min(value, max(1.0, float(remaining) - 1.0))
    return value


def _worker_environment(gpu_device: str, threads: int) -> dict[str, str]:
    """Build a secret-stripped offline worker environment with explicit GPU/thread caps."""
    try:
        from bioma.backends.analysis.processes import analysis_environment
        env = analysis_environment()
    except Exception:  # noqa: BLE001 - fallback env stripper if bioma unavailable
        env = {
            key: value
            for key, value in os.environ.items()
            if key != "BIOMA_ENV_FILE"
            and not any(
                marker in key.upper()
                for marker in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
            )
        }
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "LD_PRELOAD", "HOME"):
        env.pop(key, None)
    capped = str(threads)
    env.update({
        "CUDA_VISIBLE_DEVICES": gpu_device,
        "OMP_NUM_THREADS": capped,
        "OPENBLAS_NUM_THREADS": capped,
        "MKL_NUM_THREADS": capped,
        "NUMEXPR_NUM_THREADS": capped,
        "VECLIB_MAXIMUM_THREADS": capped,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "MPLBACKEND": "Agg",
        "TZ": "UTC",
    })
    return env


@contextmanager
def _gpu_lock(device: str, deadline: float):
    """Serialize NetSolP GPU use across processes/worktrees with flock and a deadline."""
    import fcntl

    key = hashlib.sha256(str(device).encode()).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"bioma-netsolp-gpu-{key}.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise NetSolPUnavailableError(
                        f"timed out waiting for NetSolP GPU {device} lock before deadline"
                    ) from exc
                time.sleep(0.05)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(descriptor)
        except OSError:
            pass


def _sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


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


def _build_warnings(sequence: str, artifact: dict[str, Any]) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    if len(sequence) < SHORT_PEPTIDE_OOD_LENGTH:
        warnings.append(
            f"short_peptide_ood: sequence length {len(sequence)} < {SHORT_PEPTIDE_OOD_LENGTH} aa; "
            "NetSolP-1.0 was trained on E. coli protein solubility/usability, so short-peptide "
            "predictions are out-of-distribution and should not be treated as calibrated."
        )
    if artifact["computed_folds"] < artifact["expected_folds"]:
        warnings.append(
            f"partial_ensemble: only fold {artifact['fold']} of the official "
            f"{artifact['expected_folds']}-fold {artifact['architecture']} {artifact['task']} ensemble "
            "is provisioned; this is not equivalent to the full NetSolP-1.0 5-fold/ESM1b/Distilled predictor."
        )
    if artifact["derived_fp32_from_official_quantized"]:
        warnings.append(
            "derived_gpu_graph_from_official_quantized: GPU execution uses a deterministic FP32 "
            "dequantization of the official quantized NetSolP-1.0 ONNX weights; activation quantization "
            f"is removed, so probabilities differ slightly from the official quantized graph "
            f"(derived artifact sha256 {artifact['model_sha256']})."
        )
    limitations = [
        (
            "NetSolP-1.0 predicts E. coli expression solubility and purification usability from sequence; "
            "it is not an experimental measurement or a guarantee of expression."
        ),
        (
            "This result is a computed prediction from an official single-fold artifact-derived ONNX graph; "
            "no remote API, retrained ESM-2 surrogate, ground-truth replay, or CPU-only matrix-multiply "
            "substitution was used."
        ),
    ]
    return warnings, limitations


def _is_num(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate_operation_map(ops: Any, *, required: dict[str, int]) -> bool:
    if not isinstance(ops, dict) or not ops:
        return False
    for op, expected_count in required.items():
        if op not in ops:
            return False
        entry = ops[op]
        if not isinstance(entry, dict) or set(entry) != {"count", "provider_counts", "provider_time_ms"}:
            return False
        if type(entry["count"]) is not int or entry["count"] != expected_count:
            return False
        counts = entry["provider_counts"]
        times = entry["provider_time_ms"]
        if not isinstance(counts, dict) or set(counts) != {"CUDAExecutionProvider", "CPUExecutionProvider"}:
            return False
        if not isinstance(times, dict) or set(times) != {"CUDAExecutionProvider", "CPUExecutionProvider"}:
            return False
        for provider in ("CUDAExecutionProvider", "CPUExecutionProvider"):
            if type(counts[provider]) is not int or counts[provider] < 0:
                return False
            if not _is_num(times[provider]) or float(times[provider]) < 0.0:
                return False
        if counts["CUDAExecutionProvider"] != expected_count or counts["CPUExecutionProvider"] != 0:
            return False
        if float(times["CUDAExecutionProvider"]) <= 0.0:
            return False
        if float(times["CPUExecutionProvider"]) > 0.0:
            return False
    return True


def _validate_gpu_execution_proof(proof: Any) -> bool:
    if not isinstance(proof, dict):
        return False
    expected_keys = {
        "profiler_enabled", "profiling_api", "runs_recorded", "profiled_run_index",
        "kernel_events_total", "provider_kernel_counts", "provider_kernel_time_ms",
        "matrix_multiply_ops", "attention_ops",
        "matrix_multiply_cuda_count", "matrix_multiply_cpu_count",
        "matrix_multiply_cuda_time_ms", "matrix_multiply_cpu_time_ms",
        "matrix_multiply_cuda_time_fraction", "kernel_time_cuda_fraction",
        "cpu_only_matrix_multiply_ops", "gpu_execution_verified",
    }
    if set(proof) != expected_keys:
        return False
    if proof["profiler_enabled"] is not True or proof["gpu_execution_verified"] is not True:
        return False
    if not isinstance(proof["profiling_api"], str) or not proof["profiling_api"].strip():
        return False
    if type(proof["runs_recorded"]) is not int or proof["runs_recorded"] < 2:
        return False
    if type(proof["profiled_run_index"]) is not int or proof["profiled_run_index"] < 1:
        return False
    if type(proof["kernel_events_total"]) is not int or proof["kernel_events_total"] <= 0:
        return False
    counts = proof["provider_kernel_counts"]
    times = proof["provider_kernel_time_ms"]
    providers = {"CUDAExecutionProvider", "CPUExecutionProvider"}
    if not isinstance(counts, dict) or set(counts) != providers or not isinstance(times, dict) or set(times) != providers:
        return False
    for provider in providers:
        if type(counts[provider]) is not int or counts[provider] < 0:
            return False
        if not _is_num(times[provider]) or float(times[provider]) < 0.0:
            return False
    if sum(counts.values()) != proof["kernel_events_total"]:
        return False
    if counts["CUDAExecutionProvider"] <= 0 or float(times["CUDAExecutionProvider"]) <= 0.0:
        return False
    if not _validate_operation_map(
        proof["matrix_multiply_ops"],
        required={"MatMul": 96, "Gemm": 1},
    ):
        return False
    if not _validate_operation_map(proof["attention_ops"], required={"Softmax": 12}):
        return False
    if proof["matrix_multiply_cuda_count"] != 97 or proof["matrix_multiply_cpu_count"] != 0:
        return False
    if not _is_num(proof["matrix_multiply_cuda_time_ms"]) or float(proof["matrix_multiply_cuda_time_ms"]) <= 0.0:
        return False
    if not _is_num(proof["matrix_multiply_cpu_time_ms"]) or float(proof["matrix_multiply_cpu_time_ms"]) != 0.0:
        return False
    if not _is_num(proof["matrix_multiply_cuda_time_fraction"]) or float(proof["matrix_multiply_cuda_time_fraction"]) < 0.999:
        return False
    if not _is_num(proof["kernel_time_cuda_fraction"]) or float(proof["kernel_time_cuda_fraction"]) < 0.5:
        return False
    return proof["cpu_only_matrix_multiply_ops"] == []


def validate_netsolp_result(result: Any, arguments: dict) -> bool:
    """Strict offline validator bound to input sequence/id and numerical result bounds."""
    try:
        data = json.loads(result) if isinstance(result, str) else result
        if not isinstance(data, dict) or _nonfinite_present(data):
            return False
        if not isinstance(arguments, dict):
            return False
        uid = validate_uniprot_id(arguments.get("uniprot_id"))
        seq = normalize_sequence(arguments.get("sequence"))
        pred, requested_tasks = _requested_tasks(arguments.get("prediction_type", "S"))

        if data.get("status") != "ok" or data.get("tool") != TOOL:
            return False
        if data.get("backend") != BACKEND or data.get("result_kind") != "computed_prediction":
            return False
        if requested_tasks != list(PROVISIONED_TASKS) or pred != "S":
            return False

        expected_keys = {
            "status", "tool", "backend", "result_kind", "uniprot_id",
            "sequence_length", "sequence_sha256", "prediction_type",
            "model_identity", "computed_tasks", "unavailable_tasks", "model",
            "predicted_solubility", "predicted_solubility_logit",
            "warnings", "limitations", "provenance", "runtime",
        }
        if set(data) != expected_keys:
            return False
        if data.get("uniprot_id") != uid:
            return False
        if type(data.get("sequence_length")) is not int or data["sequence_length"] != len(seq):
            return False
        if data.get("sequence_sha256") != _sequence_sha256(seq):
            return False
        if data.get("prediction_type") != "S":
            return False
        if data.get("computed_tasks") != ["solubility"]:
            return False
        if data.get("model_identity") != MODEL_IDENTITY:
            return False
        if not isinstance(data.get("unavailable_tasks"), dict):
            return False
        if set(data["unavailable_tasks"]) != {"usability"}:
            return False
        reason = data["unavailable_tasks"].get("usability")
        if not isinstance(reason, str) or not reason.strip():
            return False

        model = data.get("model")
        artifact = ARTIFACTS["solubility"]
        expected_model = {
            "name": "NetSolP-1.0",
            "architecture": artifact["architecture"],
            "task": artifact["task"],
            "fold": artifact["fold"],
            "expected_folds": artifact["expected_folds"],
            "computed_folds": artifact["computed_folds"],
            "ensemble_complete": artifact["ensemble_complete"],
            "artifact_file": artifact["model_file"],
            "artifact_sha256": artifact["model_sha256"],
            "source_official_artifact_file": artifact["source_official_file"],
            "source_official_artifact_sha256": artifact["source_official_sha256"],
            "derived_fp32_from_official_quantized": True,
            "derivation": artifact["derivation"],
            "alphabet_file": artifact["alphabet_file"],
            "alphabet_sha256": artifact["alphabet_sha256"],
        }
        if model != expected_model:
            return False

        logit = data.get("predicted_solubility_logit")
        prob = data.get("predicted_solubility")
        if not _is_num(logit) or not _is_num(prob):
            return False
        logit_f = float(logit)
        prob_f = float(prob)
        if not (-100.0 <= logit_f <= 100.0):
            return False
        if not (0.0 <= prob_f <= 1.0):
            return False
        expected_prob = 1.0 / (1.0 + math.exp(-logit_f))
        if abs(prob_f - expected_prob) > 1e-4:
            return False

        warnings = data.get("warnings")
        if not isinstance(warnings, list) or not all(isinstance(w, str) and w.strip() for w in warnings):
            return False
        has_short = any(w.startswith("short_peptide_ood:") for w in warnings)
        if has_short != (len(seq) < SHORT_PEPTIDE_OOD_LENGTH):
            return False
        if not any(w.startswith("partial_ensemble:") for w in warnings):
            return False
        if not any(w.startswith("derived_gpu_graph_from_official_quantized:") for w in warnings):
            return False

        limitations = data.get("limitations")
        if not isinstance(limitations, list) or not limitations:
            return False
        if not all(isinstance(item, str) and item.strip() for item in limitations):
            return False

        prov = data.get("provenance")
        if not isinstance(prov, dict):
            return False
        required_prov = {
            "source_distribution", "official_code_repo", "official_code_commit",
            "mirror_repository", "mirror_commit", "source_official_model_url",
            "alphabet_url", "license", "source_official_model_path",
            "source_official_model_sha256", "gpu_model_path", "gpu_model_sha256",
            "derivation", "derivation_script",
        }
        if set(prov) != required_prov:
            return False
        if prov["source_distribution"] != OFFICIAL_TARBALL:
            return False
        if prov["official_code_repo"] != UPSTREAM_REPO:
            return False
        if prov["official_code_commit"] != UPSTREAM_COMMIT:
            return False
        if prov["mirror_repository"] != MIRROR_REPO:
            return False
        if prov["mirror_commit"] != MIRROR_COMMIT:
            return False
        if prov["source_official_model_url"] != artifact["source_official_url"]:
            return False
        if prov["alphabet_url"] != artifact["alphabet_mirror_url"]:
            return False
        if prov["license"] != "BSD-3-Clause":
            return False
        for key in ("source_official_model_path", "gpu_model_path"):
            if not isinstance(prov.get(key), str) or not prov[key].strip():
                return False
        if Path(prov["source_official_model_path"]).name != artifact["source_official_file"]:
            return False
        if Path(prov["gpu_model_path"]).name != artifact["model_file"]:
            return False
        if prov["source_official_model_sha256"] != artifact["source_official_sha256"]:
            return False
        if prov["gpu_model_sha256"] != artifact["model_sha256"]:
            return False
        if prov["derivation"] != artifact["derivation"]:
            return False
        if prov["derivation_script"] != DERIVATION_SCRIPT:
            return False

        runtime = data.get("runtime")
        if not isinstance(runtime, dict):
            return False
        required_runtime = {
            "device", "provider", "providers", "gpu_device", "onnxruntime_version",
            "numpy_version", "python_version", "intra_op_num_threads",
            "inter_op_num_threads", "session_load_ms", "warmup_ms", "inference_ms",
            "worker_elapsed_ms", "profile_parse_ms", "gpu_execution_proof",
        }
        if set(runtime) != required_runtime:
            return False
        if runtime["device"] != "cuda" or runtime["provider"] != "CUDAExecutionProvider":
            return False
        providers = runtime.get("providers")
        if not isinstance(providers, list) or not providers or providers[0] != "CUDAExecutionProvider":
            return False
        if any(p not in {"CUDAExecutionProvider", "CPUExecutionProvider"} for p in providers):
            return False
        if not isinstance(runtime.get("gpu_device"), str) or not _GPU_DEVICE_RE.fullmatch(runtime["gpu_device"]):
            return False
        for key in ("onnxruntime_version", "numpy_version", "python_version"):
            if not isinstance(runtime.get(key), str) or not runtime[key].strip():
                return False
        if type(runtime["intra_op_num_threads"]) is not int or not (1 <= runtime["intra_op_num_threads"] <= MAX_THREADS):
            return False
        if type(runtime["inter_op_num_threads"]) is not int or runtime["inter_op_num_threads"] != 1:
            return False
        for key in ("session_load_ms", "warmup_ms", "inference_ms", "worker_elapsed_ms", "profile_parse_ms"):
            value = runtime.get(key)
            if not _is_num(value) or float(value) < 0.0:
                return False
        return _validate_gpu_execution_proof(runtime.get("gpu_execution_proof"))
    except (KeyError, ValueError, TypeError, OSError):
        return False


def _terminate_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def run_netsolp_prediction(
    uniprot_id: str,
    sequence: str,
    prediction_type: str = "S",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run verified local GPU NetSolP-1.0 inference and return an input-bound result."""
    seq = normalize_sequence(sequence)
    uid = validate_uniprot_id(uniprot_id)
    pred, requested_tasks = _requested_tasks(prediction_type)
    missing = [task for task in requested_tasks if task not in PROVISIONED_TASKS]
    if missing:
        details = "; ".join(UNAVAILABLE_TASKS.get(task, f"{task} artifacts unavailable") for task in missing)
        raise NetSolPUnavailableError(
            f"NetSolP-1.0 requested task(s) {missing} cannot be computed offline: {details}"
        )
    artifact = ARTIFACTS["solubility"]
    models_dir = _models_dir()
    model_path = _gpu_model_path()
    source_official_path = models_dir / artifact["source_official_file"]
    alphabet_path = models_dir / artifact["alphabet_file"]
    for label, path in (
        ("GPU FP32 model", model_path),
        ("official quantized source artifact", source_official_path),
        ("alphabet", alphabet_path),
    ):
        if not path.is_file():
            raise NetSolPUnavailableError(
                f"NetSolP-1.0 {label} missing: {path}. Official artifacts are not available; "
                "refusing to substitute a retrained surrogate or remote API."
            )
    worker_py = _worker_python()
    if not worker_py.is_file():
        raise NetSolPUnavailableError(
            f"NetSolP-1.0 worker Python not found: {worker_py}. Set BIOMA_NETSOLP_PYTHON to the "
            "isolated ONNX Runtime GPU environment."
        )
    worker_script = Path(__file__).with_name("netsolp_worker.py")
    if not worker_script.is_file():
        raise NetSolPUnavailableError(f"NetSolP-1.0 worker script missing: {worker_script}")

    timeout_value = _effective_timeout(timeout)
    started = time.monotonic()
    gpu_device = resolve_gpu_device()
    threads = _bounded_threads()
    request = {
        "sequence": seq,
        "gpu_device": gpu_device,
        "model_path": str(model_path),
        "model_sha256": artifact["model_sha256"],
        "model_size": artifact["model_size"],
        "source_official_model_path": str(source_official_path),
        "source_official_model_sha256": artifact["source_official_sha256"],
        "source_official_model_size": artifact["source_official_size"],
        "alphabet_path": str(alphabet_path),
        "alphabet_sha256": artifact["alphabet_sha256"],
        "alphabet_size": artifact["alphabet_size"],
        "intra_op_num_threads": threads,
    }
    env = _worker_environment(gpu_device, threads)
    deadline = started + timeout_value
    with _gpu_lock(gpu_device, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise NetSolPUnavailableError("NetSolP-1.0 timeout expired before worker launch")
        proc = None
        try:
            proc = subprocess.Popen(
                [str(worker_py), "-I", str(worker_script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=tempfile.gettempdir(),
                env=env,
                start_new_session=True,
            )
            stdout, stderr = proc.communicate(json.dumps(request), timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            if proc is not None:
                _terminate_process_group(proc)
            raise NetSolPExecutionError(
                f"local NetSolP-1.0 worker exceeded bounded timeout {timeout_value:.1f}s"
            ) from exc
        except OSError as exc:
            raise NetSolPExecutionError(f"local NetSolP-1.0 worker failed to run: {exc}") from exc
    lines = [line for line in (stdout or "").splitlines() if line.strip()]
    if not lines:
        detail = (stderr or "").strip()[-500:]
        raise NetSolPExecutionError(
            f"local NetSolP-1.0 worker produced no output (exit={proc.returncode if proc else '?'}): {detail}"
        )
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise NetSolPExecutionError(
            f"local NetSolP-1.0 worker returned non-JSON output (exit={proc.returncode if proc else '?'})"
        ) from exc
    if not isinstance(payload, dict):
        raise NetSolPExecutionError("local NetSolP-1.0 worker returned an invalid payload")
    if payload.get("status") != "ok":
        error_type = str(payload.get("error_type", "execution_error"))
        message = str(payload.get("error", "unknown local NetSolP-1.0 worker failure"))
        if error_type == "unavailable":
            raise NetSolPUnavailableError(message)
        if error_type == "integrity":
            raise NetSolPUnavailableError(f"NetSolP-1.0 artifact integrity check failed: {message}")
        if error_type == "invalid_input":
            raise NetSolPInputError(message)
        raise NetSolPExecutionError(f"local NetSolP-1.0 worker error: {message}")

    warnings, limitations = _build_warnings(seq, artifact)
    proof = payload["runtime"]["gpu_execution_proof"]
    limitations.append(
        "ORT profiler verified CUDA execution for matrix-multiply kernels: "
        f"{proof['matrix_multiply_ops']['MatMul']['provider_counts']['CUDAExecutionProvider']} MatMul, "
        f"{proof['matrix_multiply_ops']['Gemm']['provider_counts']['CUDAExecutionProvider']} Gemm, "
        f"and {proof['attention_ops']['Softmax']['provider_counts']['CUDAExecutionProvider']} Softmax kernels "
        f"on CUDA with {proof['matrix_multiply_cpu_count']} CPU matrix multiplies "
        f"(CUDA kernel time {proof['provider_kernel_time_ms']['CUDAExecutionProvider']} ms vs "
        f"CPU {proof['provider_kernel_time_ms']['CPUExecutionProvider']} ms)."
    )
    result = {
        "status": "ok",
        "tool": TOOL,
        "backend": BACKEND,
        "result_kind": "computed_prediction",
        "uniprot_id": uid,
        "sequence_length": len(seq),
        "sequence_sha256": _sequence_sha256(seq),
        "prediction_type": pred,
        "model_identity": MODEL_IDENTITY,
        "computed_tasks": ["solubility"],
        "unavailable_tasks": dict(UNAVAILABLE_TASKS),
        "model": {
            "name": "NetSolP-1.0",
            "architecture": artifact["architecture"],
            "task": artifact["task"],
            "fold": artifact["fold"],
            "expected_folds": artifact["expected_folds"],
            "computed_folds": artifact["computed_folds"],
            "ensemble_complete": artifact["ensemble_complete"],
            "artifact_file": artifact["model_file"],
            "artifact_sha256": artifact["model_sha256"],
            "source_official_artifact_file": artifact["source_official_file"],
            "source_official_artifact_sha256": artifact["source_official_sha256"],
            "derived_fp32_from_official_quantized": True,
            "derivation": artifact["derivation"],
            "alphabet_file": artifact["alphabet_file"],
            "alphabet_sha256": artifact["alphabet_sha256"],
        },
        "predicted_solubility": payload["predicted_solubility"],
        "predicted_solubility_logit": payload["predicted_solubility_logit"],
        "warnings": warnings,
        "limitations": limitations,
        "provenance": {
            "source_distribution": OFFICIAL_TARBALL,
            "official_code_repo": UPSTREAM_REPO,
            "official_code_commit": UPSTREAM_COMMIT,
            "mirror_repository": MIRROR_REPO,
            "mirror_commit": MIRROR_COMMIT,
            "source_official_model_url": artifact["source_official_url"],
            "alphabet_url": artifact["alphabet_mirror_url"],
            "license": "BSD-3-Clause",
            "source_official_model_path": str(source_official_path),
            "source_official_model_sha256": artifact["source_official_sha256"],
            "gpu_model_path": str(model_path),
            "gpu_model_sha256": artifact["model_sha256"],
            "derivation": artifact["derivation"],
            "derivation_script": DERIVATION_SCRIPT,
        },
        "runtime": payload["runtime"],
    }
    if not validate_netsolp_result(result, {
        "uniprot_id": uniprot_id,
        "sequence": sequence,
        "prediction_type": prediction_type,
    }):
        raise NetSolPExecutionError("local NetSolP-1.0 worker result failed strict validation")
    return result
