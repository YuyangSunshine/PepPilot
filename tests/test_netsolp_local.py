"""Offline contract/validator tests and live GPU profiler-audited NetSolP-1.0 tests."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from peppilot.engines.errors import ToolError
from peppilot.engines import local_netsolp
from peppilot.engines.netsolp import (
    NetSolPPredictionInput,
    netsolp_predict_solubility,
    netsolp_result_validator,
)

SAMPLE_SEQ = "FALALKKALKALKKAL"
SAMPLE_ARGS = {"uniprot_id": "P00001", "sequence": SAMPLE_SEQ}
MODELS_DIR = Path(local_netsolp.DEFAULT_MODELS_DIR)
GPU_MODEL_PATH = Path(local_netsolp.DEFAULT_GPU_MODEL_PATH)
WORKER_PYTHON = Path(local_netsolp.DEFAULT_WORKER_PYTHON)
WORKER_SCRIPT = Path(local_netsolp.__file__).with_name("netsolp_worker.py")


def _sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit))


def _good_proof() -> dict:
    def op_entry(count: int, cuda_ms: float) -> dict:
        return {
            "count": count,
            "provider_counts": {"CUDAExecutionProvider": count, "CPUExecutionProvider": 0},
            "provider_time_ms": {"CUDAExecutionProvider": cuda_ms, "CPUExecutionProvider": 0.0},
        }

    return {
        "profiler_enabled": True,
        "profiling_api": "onnxruntime.SessionOptions.enable_profiling",
        "runs_recorded": 2,
        "profiled_run_index": 2,
        "kernel_events_total": 674,
        "provider_kernel_counts": {"CUDAExecutionProvider": 477, "CPUExecutionProvider": 197},
        "provider_kernel_time_ms": {"CUDAExecutionProvider": 3.2, "CPUExecutionProvider": 0.3},
        "matrix_multiply_ops": {"Gemm": op_entry(1, 0.02), "MatMul": op_entry(96, 1.2)},
        "attention_ops": {"Softmax": op_entry(12, 0.06)},
        "matrix_multiply_cuda_count": 97,
        "matrix_multiply_cpu_count": 0,
        "matrix_multiply_cuda_time_ms": 1.22,
        "matrix_multiply_cpu_time_ms": 0.0,
        "matrix_multiply_cuda_time_fraction": 1.0,
        "kernel_time_cuda_fraction": 0.914286,
        "cpu_only_matrix_multiply_ops": [],
        "gpu_execution_verified": True,
    }


def _good_result(sequence: str = SAMPLE_SEQ, uniprot_id: str = "P00001") -> dict:
    seq = local_netsolp.normalize_sequence(sequence)
    logit = 1.351578
    prob = round(_sigmoid(logit), 6)
    artifact = local_netsolp.ARTIFACTS["solubility"]
    warnings, limitations = local_netsolp._build_warnings(seq, artifact)
    return {
        "status": "ok",
        "tool": "NetSolP",
        "backend": local_netsolp.BACKEND,
        "result_kind": "computed_prediction",
        "uniprot_id": uniprot_id,
        "sequence_length": len(seq),
        "sequence_sha256": hashlib.sha256(seq.encode("ascii")).hexdigest(),
        "prediction_type": "S",
        "model_identity": local_netsolp.MODEL_IDENTITY,
        "computed_tasks": ["solubility"],
        "unavailable_tasks": dict(local_netsolp.UNAVAILABLE_TASKS),
        "model": {
            "name": "NetSolP-1.0",
            "architecture": "ESM12",
            "task": "solubility",
            "fold": 0,
            "expected_folds": 5,
            "computed_folds": 1,
            "ensemble_complete": False,
            "artifact_file": artifact["model_file"],
            "artifact_sha256": artifact["model_sha256"],
            "source_official_artifact_file": artifact["source_official_file"],
            "source_official_artifact_sha256": artifact["source_official_sha256"],
            "derived_fp32_from_official_quantized": True,
            "derivation": artifact["derivation"],
            "alphabet_file": artifact["alphabet_file"],
            "alphabet_sha256": artifact["alphabet_sha256"],
        },
        "predicted_solubility": prob,
        "predicted_solubility_logit": logit,
        "warnings": warnings,
        "limitations": limitations,
        "provenance": {
            "source_distribution": local_netsolp.OFFICIAL_TARBALL,
            "official_code_repo": local_netsolp.UPSTREAM_REPO,
            "official_code_commit": local_netsolp.UPSTREAM_COMMIT,
            "mirror_repository": local_netsolp.MIRROR_REPO,
            "mirror_commit": local_netsolp.MIRROR_COMMIT,
            "source_official_model_url": artifact["source_official_url"],
            "alphabet_url": artifact["alphabet_mirror_url"],
            "license": "BSD-3-Clause",
            "source_official_model_path": str(MODELS_DIR / artifact["source_official_file"]),
            "source_official_model_sha256": artifact["source_official_sha256"],
            "gpu_model_path": str(GPU_MODEL_PATH),
            "gpu_model_sha256": artifact["model_sha256"],
            "derivation": artifact["derivation"],
            "derivation_script": local_netsolp.DERIVATION_SCRIPT,
        },
        "runtime": {
            "device": "cuda",
            "provider": "CUDAExecutionProvider",
            "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "gpu_device": "4",
            "onnxruntime_version": "1.20.2",
            "numpy_version": "1.26.4",
            "python_version": "3.11.18",
            "intra_op_num_threads": 1,
            "inter_op_num_threads": 1,
            "session_load_ms": 800.0,
            "warmup_ms": 50.0,
            "inference_ms": 10.0,
            "worker_elapsed_ms": 1000.0,
            "profile_parse_ms": 20.0,
            "gpu_execution_proof": _good_proof(),
        },
    }


def test_netsolp_schema_and_tool_contract_offline():
    tool = netsolp_predict_solubility._peppilot_tool
    assert tool.result_kind == "computed_prediction"
    assert tool.requires_network is False
    assert callable(tool.result_validator)
    schema = tool.parameters_schema()
    assert schema.get("type") == "object"
    tool.args_schema.model_validate(SAMPLE_ARGS)
    tool.args_schema.model_validate({**SAMPLE_ARGS, "prediction_type": "SU"})

    invalid_payloads = [
        {"uniprot_id": "P00001", "sequence": ""},
        {"uniprot_id": "P00001", "sequence": "FALAXKKAL"},
        {"uniprot_id": "P00001", "sequence": "falalkk"},
        {"uniprot_id": "bad id", "sequence": SAMPLE_SEQ},
        {"uniprot_id": "P00001", "sequence": "A" * 1023},
        {**SAMPLE_ARGS, "unexpected": 1},
        {**SAMPLE_ARGS, "prediction_type": "X"},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValidationError):
            tool.args_schema.model_validate(payload)
    assert NetSolPPredictionInput(**SAMPLE_ARGS).prediction_type == "S"


def test_netsolp_validator_binds_sequence_id_and_profiler_gpu_evidence():
    good = _good_result()
    args = {"uniprot_id": "P00001", "sequence": SAMPLE_SEQ, "prediction_type": "S"}
    assert netsolp_result_validator(good, args) is True
    assert netsolp_result_validator(json.dumps(good), args) is True
    assert netsolp_result_validator(json.dumps(good), SAMPLE_ARGS) is True

    assert netsolp_result_validator(good, {**args, "sequence": SAMPLE_SEQ + "G"}) is False
    assert netsolp_result_validator(good, {**args, "uniprot_id": "P00002"}) is False
    assert netsolp_result_validator(good, {**args, "prediction_type": "U"}) is False
    assert netsolp_result_validator({"status": "error"}, args) is False
    assert netsolp_result_validator({"status": "unavailable"}, args) is False
    assert netsolp_result_validator("not json", args) is False
    assert netsolp_result_validator(good, {}) is False

    for key, value in [
        ("predicted_solubility", 1.01),
        ("predicted_solubility", -0.01),
        ("predicted_solubility", float("nan")),
        ("predicted_solubility_logit", float("inf")),
        ("predicted_solubility_logit", 200.0),
        ("predicted_solubility", 0.5),
        ("sequence_length", True),
        ("sequence_length", len(SAMPLE_SEQ) + 1),
        ("sequence_sha256", "0" * 64),
        ("backend", "remote_netsolp_api"),
        ("model_identity", "esm2_surrogate"),
        ("computed_tasks", ["solubility", "usability"]),
    ]:
        tampered = {**good, key: value}
        assert netsolp_result_validator(tampered, args) is False, (key, value)

    tampered = json.loads(json.dumps(good))
    tampered["model"]["artifact_sha256"] = "f" * 64
    assert netsolp_result_validator(tampered, args) is False
    tampered = json.loads(json.dumps(good))
    tampered["model"]["source_official_artifact_sha256"] = "f" * 64
    assert netsolp_result_validator(tampered, args) is False
    tampered = json.loads(json.dumps(good))
    tampered["model"]["derived_fp32_from_official_quantized"] = False
    assert netsolp_result_validator(tampered, args) is False
    tampered = json.loads(json.dumps(good))
    tampered["runtime"]["provider"] = "CPUExecutionProvider"
    assert netsolp_result_validator(tampered, args) is False
    tampered = json.loads(json.dumps(good))
    tampered["runtime"]["providers"] = ["CPUExecutionProvider"]
    assert netsolp_result_validator(tampered, args) is False
    tampered = json.loads(json.dumps(good))
    tampered["runtime"]["gpu_device"] = "cpu"
    assert netsolp_result_validator(tampered, args) is False

    # Actual profiler evidence must be present and show CUDA-heavy kernels.
    for mutate in [
        lambda p: p.pop("gpu_execution_proof"),
        lambda p: p["gpu_execution_proof"].update(gpu_execution_verified=False),
        lambda p: p["gpu_execution_proof"].update(matrix_multiply_cpu_count=1),
        lambda p: p["gpu_execution_proof"].update(matrix_multiply_cuda_count=96),
        lambda p: p["gpu_execution_proof"].update(kernel_time_cuda_fraction=0.1),
        lambda p: p["gpu_execution_proof"]["matrix_multiply_ops"]["MatMul"]["provider_counts"].update(
            {"CUDAExecutionProvider": 95, "CPUExecutionProvider": 1}
        ),
        lambda p: p["gpu_execution_proof"]["matrix_multiply_ops"]["MatMul"]["provider_time_ms"].update(
            {"CPUExecutionProvider": 0.1}
        ),
        lambda p: p["gpu_execution_proof"]["matrix_multiply_ops"].pop("Gemm"),
        lambda p: p["gpu_execution_proof"]["attention_ops"]["Softmax"]["provider_counts"].update(
            {"CUDAExecutionProvider": 0, "CPUExecutionProvider": 12}
        ),
        lambda p: p["gpu_execution_proof"]["provider_kernel_counts"].update(
            {"CUDAExecutionProvider": 1}
        ),
    ]:
        tampered = json.loads(json.dumps(good))
        mutate(tampered["runtime"])
        assert netsolp_result_validator(tampered, args) is False

    tampered = json.loads(json.dumps(good))
    tampered["warnings"] = [w for w in tampered["warnings"] if not w.startswith("short_peptide_ood:")]
    assert netsolp_result_validator(tampered, args) is False
    tampered = json.loads(json.dumps(good))
    tampered["warnings"] = [
        w for w in tampered["warnings"]
        if not w.startswith("derived_gpu_graph_from_official_quantized:")
    ]
    assert netsolp_result_validator(tampered, args) is False
    long_seq = "M" * 60
    long_good = _good_result(long_seq)
    assert netsolp_result_validator(long_good, {"uniprot_id": "P00001", "sequence": long_seq}) is True
    assert any(w.startswith("short_peptide_ood:") for w in long_good["warnings"]) is False


def test_netsolp_fails_closed_for_invalid_inputs_and_unavailable_tasks():
    with pytest.raises(ToolError) as exc_info:
        netsolp_predict_solubility(uniprot_id="P00001", sequence="FALAXKKAL")
    assert exc_info.value.error_type == "invalid_input"
    with pytest.raises(ToolError) as exc_info:
        netsolp_predict_solubility(uniprot_id="P00001", sequence="A" * 1023)
    assert exc_info.value.error_type == "invalid_input"
    with pytest.raises(ToolError) as exc_info:
        netsolp_predict_solubility(uniprot_id="bad id", sequence=SAMPLE_SEQ)
    assert exc_info.value.error_type == "invalid_input"
    for pred in ("U", "SU"):
        with pytest.raises(ToolError) as exc_info:
            netsolp_predict_solubility(uniprot_id="P00001", sequence=SAMPLE_SEQ, prediction_type=pred)
        assert exc_info.value.error_type == "unavailable"
    assert "Usability" in str(exc_info.value) or "usability" in str(exc_info.value)


def test_netsolp_gpu_device_resolution_and_secret_stripped_environment(monkeypatch):
    monkeypatch.delenv("BIOMA_NETSOLP_GPU", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert local_netsolp.resolve_gpu_device() == "4"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    assert local_netsolp.resolve_gpu_device() == "6"
    monkeypatch.setenv("BIOMA_NETSOLP_GPU", "5")
    assert local_netsolp.resolve_gpu_device() == "5"
    monkeypatch.setenv("BIOMA_NETSOLP_GPU", "cpu")
    with pytest.raises(local_netsolp.NetSolPUnavailableError):
        local_netsolp.resolve_gpu_device()
    monkeypatch.setenv("BIOMA_NETSOLP_GPU", "7")
    for key in ("BIOMA_LLM_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LD_PRELOAD", "PYTHONPATH", "PYTHONSTARTUP"):
        monkeypatch.setenv(key, "secret-or-path")
    monkeypatch.setenv("HOME", "/root")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    env = local_netsolp._worker_environment("7", 1)
    assert env["CUDA_VISIBLE_DEVICES"] == "7"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    for key in (
        "BIOMA_LLM_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LD_PRELOAD",
        "PYTHONPATH", "PYTHONSTARTUP", "HOME",
    ):
        assert key not in env


def test_netsolp_fails_closed_on_missing_or_tampered_artifacts(tmp_path, monkeypatch):
    empty = tmp_path / "empty_models"
    empty.mkdir()
    monkeypatch.setenv("BIOMA_NETSOLP_MODELS_DIR", str(empty))
    monkeypatch.setenv("BIOMA_NETSOLP_GPU_MODEL_PATH", str(empty / "missing_fp32.onnx"))
    with pytest.raises(ToolError) as exc_info:
        netsolp_predict_solubility(uniprot_id="P00001", sequence=SAMPLE_SEQ)
    assert exc_info.value.error_type == "unavailable"
    assert "missing" in str(exc_info.value)

    official = tmp_path / "official"
    gpu = tmp_path / "gpu"
    official.mkdir()
    gpu.mkdir()
    (official / local_netsolp.ARTIFACTS["solubility"]["source_official_file"]).write_bytes(b"bad official")
    (official / local_netsolp.ARTIFACTS["solubility"]["alphabet_file"]).write_bytes(b"bad alphabet")
    gpu_model = gpu / local_netsolp.ARTIFACTS["solubility"]["model_file"]
    gpu_model.write_bytes(b"bad gpu model")
    monkeypatch.setenv("BIOMA_NETSOLP_MODELS_DIR", str(official))
    monkeypatch.setenv("BIOMA_NETSOLP_GPU_MODEL_PATH", str(gpu_model))
    if not WORKER_PYTHON.is_file():
        pytest.skip("isolated ONNX Runtime worker environment is not present")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "4"))
    with pytest.raises(ToolError) as exc_info:
        netsolp_predict_solubility(uniprot_id="P00001", sequence=SAMPLE_SEQ)
    assert exc_info.value.error_type == "unavailable"
    assert "integrity check failed" in str(exc_info.value)


def test_netsolp_worker_fails_closed_when_quantized_graph_runs_matrix_ops_on_cpu(monkeypatch):
    source_official = MODELS_DIR / "Solubility_ESM12_0_quantized.onnx"
    alphabet = MODELS_DIR / "ESM12_alphabet.pkl"
    if not (source_official.is_file() and alphabet.is_file() and WORKER_PYTHON.is_file()):
        pytest.skip("official quantized artifact or isolated ONNX Runtime worker env not present")
    monkeypatch.delenv("BIOMA_NETSOLP_GPU", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "4"))
    env = local_netsolp._worker_environment("4", 1)
    request = {
        "sequence": SAMPLE_SEQ,
        "gpu_device": "4",
        # Point the model path at the original dynamically quantized official artifact:
        # its 96 MatMulInteger kernels are CPU-assigned by ORT CUDA EP and must fail closed.
        "model_path": str(source_official),
        "model_sha256": local_netsolp.OFFICIAL_MODEL_SHA256,
        "model_size": local_netsolp.OFFICIAL_MODEL_SIZE,
        "source_official_model_path": str(source_official),
        "source_official_model_sha256": local_netsolp.OFFICIAL_MODEL_SHA256,
        "source_official_model_size": local_netsolp.OFFICIAL_MODEL_SIZE,
        "alphabet_path": str(alphabet),
        "alphabet_sha256": local_netsolp.ALPHABET_SHA256,
        "alphabet_size": local_netsolp.ALPHABET_SIZE,
        "intra_op_num_threads": 1,
    }
    proc = subprocess.run(
        [str(WORKER_PYTHON), "-I", str(WORKER_SCRIPT)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=120,
        cwd="/tmp",
        env=env,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, proc.stderr
    payload = json.loads(lines[-1])
    assert payload["status"] == "error"
    assert payload["error_type"] == "unavailable"
    assert "did not verify matrix-multiply/attention execution on CUDA" in payload["error"]


@pytest.mark.skipif(
    not (GPU_MODEL_PATH.is_file() and (MODELS_DIR / "Solubility_ESM12_0_quantized.onnx").is_file()
         and (MODELS_DIR / "ESM12_alphabet.pkl").is_file() and WORKER_PYTHON.is_file()),
    reason="Official NetSolP-1.0 artifacts or isolated ONNX Runtime GPU env not present",
)
def test_netsolp_live_local_gpu_profiler_smoke(monkeypatch):
    monkeypatch.delenv("BIOMA_NETSOLP_GPU", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    raw = netsolp_predict_solubility(uniprot_id="P00001", sequence=SAMPLE_SEQ)
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["tool"] == "NetSolP"
    assert data["backend"] == "local_netsolp_onnx_cuda"
    assert data["result_kind"] == "computed_prediction"
    assert data["model_identity"] == "NetSolP-1.0:ESM12:solubility:fold0of5:dequant_fp32_cuda"
    assert data["model"]["fold"] == 0
    assert data["model"]["expected_folds"] == 5
    assert data["model"]["computed_folds"] == 1
    assert data["model"]["ensemble_complete"] is False
    assert data["model"]["derived_fp32_from_official_quantized"] is True
    assert data["computed_tasks"] == ["solubility"]
    assert "predicted_usability" not in data
    assert "usability" in data["unavailable_tasks"]
    assert 0.0 <= data["predicted_solubility"] <= 1.0
    assert math.isfinite(data["predicted_solubility_logit"])
    assert any(w.startswith("short_peptide_ood:") for w in data["warnings"])
    assert any(w.startswith("partial_ensemble:") for w in data["warnings"])
    assert any(w.startswith("derived_gpu_graph_from_official_quantized:") for w in data["warnings"])
    assert data["provenance"]["source_official_model_sha256"] == local_netsolp.OFFICIAL_MODEL_SHA256
    assert data["provenance"]["gpu_model_sha256"] == local_netsolp.GPU_MODEL_SHA256
    assert data["provenance"]["derivation_script"] == local_netsolp.DERIVATION_SCRIPT
    assert data["runtime"]["provider"] == "CUDAExecutionProvider"
    assert data["runtime"]["providers"][0] == "CUDAExecutionProvider"
    assert data["runtime"]["gpu_device"] == "4"
    assert data["runtime"]["intra_op_num_threads"] == 1
    assert data["runtime"]["inter_op_num_threads"] == 1
    assert data["runtime"]["inference_ms"] >= 0
    proof = data["runtime"]["gpu_execution_proof"]
    assert proof["profiler_enabled"] is True
    assert proof["gpu_execution_verified"] is True
    assert proof["matrix_multiply_ops"]["MatMul"]["provider_counts"] == {
        "CUDAExecutionProvider": 96, "CPUExecutionProvider": 0,
    }
    assert proof["matrix_multiply_ops"]["Gemm"]["provider_counts"] == {
        "CUDAExecutionProvider": 1, "CPUExecutionProvider": 0,
    }
    assert proof["attention_ops"]["Softmax"]["provider_counts"] == {
        "CUDAExecutionProvider": 12, "CPUExecutionProvider": 0,
    }
    assert proof["matrix_multiply_cuda_count"] == 97
    assert proof["matrix_multiply_cpu_count"] == 0
    assert proof["matrix_multiply_cpu_time_ms"] == 0.0
    assert proof["kernel_time_cuda_fraction"] >= 0.5
    assert proof["provider_kernel_time_ms"]["CUDAExecutionProvider"] > 0.0
    assert netsolp_result_validator(raw, SAMPLE_ARGS) is True
    assert netsolp_result_validator(raw, {**SAMPLE_ARGS, "sequence": SAMPLE_SEQ + "A"}) is False
    assert netsolp_result_validator(raw, {**SAMPLE_ARGS, "uniprot_id": "P99999"}) is False

    tampered = json.loads(raw)
    tampered["predicted_solubility"] = 1.5
    assert netsolp_result_validator(tampered, SAMPLE_ARGS) is False
    tampered = json.loads(raw)
    tampered["runtime"]["provider"] = "CPUExecutionProvider"
    assert netsolp_result_validator(tampered, SAMPLE_ARGS) is False
    tampered = json.loads(raw)
    tampered["runtime"]["gpu_execution_proof"]["matrix_multiply_ops"]["MatMul"]["provider_counts"][
        "CPUExecutionProvider"
    ] = 1
    assert netsolp_result_validator(tampered, SAMPLE_ARGS) is False
