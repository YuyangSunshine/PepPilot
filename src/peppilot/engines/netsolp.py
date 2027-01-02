"""Offline local-GPU NetSolP-1.0 solubility prediction tools.

Ported from bioma-peptide-rl ``research_toolbox.py`` (commit 6caac0b / 1a59bae).
Only the local GPU NetSolP tools are included here; the rest of the remote
research toolbox is not part of PepPilot.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import Field

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _load_local_netsolp():
    """Load the sibling offline NetSolP helper without assuming sys.path layout."""
    from . import local_netsolp
    return local_netsolp


def netsolp_result_validator(result: Any, arguments: dict) -> bool:
    """Input-bound fail-closed validator for offline GPU NetSolP-1.0 output."""
    try:
        return bool(_load_local_netsolp().validate_netsolp_result(result, arguments))
    except Exception:
        return False


class NetSolPPredictionInput(ToolInput):
    uniprot_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$",
        description="Protein identifier (1-64 chars; letters, digits, and ._:-).",
    )
    sequence: str = Field(
        min_length=1,
        max_length=1022,
        pattern=r"^[ACDEFGHIKLMNPQRSTVWY]+$",
        description="Canonical 20-letter amino-acid sequence (max 1022 aa; no silent truncation).",
    )
    prediction_type: Literal["S", "U", "SU"] = Field(
        default="S",
        description=(
            "Requested official NetSolP task: S=solubility, U=usability, SU=both. "
            "Tasks lacking provisioned official weights fail closed."
        ),
    )
    timeout: int = Field(default=300, ge=1, le=1800, description="Maximum local GPU inference wait time in seconds.")


@peppilot_tool(
    name="netsolp_predict_solubility",
    description=(
        "Predict E. coli protein solubility OFFLINE on local GPU with verified official "
        "NetSolP-1.0 ESM12 fold-0 solubility weights, using a deterministic FP32 dequantized "
        "CUDA graph of the hash-pinned official quantized ONNX artifact. OnnxRuntime profiling "
        "is required and results fail closed unless profiler evidence proves MatMul/Gemm/Softmax "
        "kernels actually executed on CUDAExecutionProvider (no provider-only GPU claim). "
        "Returns input-bound solubility, explicit unavailable_tasks for missing official "
        "usability/full-ensemble weights, short-peptide OOD warnings, provenance and runtime. "
        "No remote API, CPU matrix-multiply substitution, or retrained-surrogate substitution."
    ),
    category="analysis",
    version="2.1.0",
    author="PredAgent Team",
    args_schema=NetSolPPredictionInput,
    tags=["protein", "solubility", "netsolp", "local-inference", "offline", "gpu"],
    requires_network=False,
    result_kind="computed_prediction",
    result_validator=netsolp_result_validator,
)
def netsolp_predict_solubility(
    uniprot_id: str,
    sequence: str,
    prediction_type: Literal["S", "U", "SU"] = "S",
    timeout: int = 300,
) -> str:
    """Run verified local GPU NetSolP-1.0 inference; fail closed when requested weights are absent."""
    helper = _load_local_netsolp()
    try:
        return _json(
            helper.run_netsolp_prediction(
                uniprot_id=uniprot_id,
                sequence=sequence,
                prediction_type=prediction_type,
                timeout=float(timeout),
            )
        )
    except helper.NetSolPInputError as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="NetSolP") from exc
    except helper.NetSolPUnavailableError as exc:
        raise ToolError(str(exc), error_type="unavailable", retriable=False, backend="NetSolP") from exc
    except helper.NetSolPExecutionError as exc:
        raise ToolError(str(exc), error_type="execution_error", retriable=False, backend="NetSolP") from exc


class NetSolPPartialGPUInput(NetSolPPredictionInput):
    prediction_type: Literal["S"] = Field(
        default="S", description="Only solubility is provisioned for this partial derived GPU variant."
    )


@peppilot_tool(
    name="netsolp_esm12_fold0_fp32_solubility",
    description=(
        "EXPLORATORY PARTIAL/DERIVED NetSolP: predict E. coli protein solubility using "
        "ESM12 fold 0 of 5 and a profiler-verified FP32 CUDA graph derived from the "
        "official quantized ONNX weights. Activation quantization is removed, so values "
        "are NOT numerically identical to the original quantized graph. This is NOT the "
        "full NetSolP-1.0 ensemble, provides NO usability prediction, and short peptides "
        "are out of distribution. Use only as uncertain supporting evidence; trajectories "
        "using this variant are exploratory, never rl_clean."
    ),
    category="analysis",
    version="1.0.0",
    author="BioMA",
    args_schema=NetSolPPartialGPUInput,
    tags=["protein", "solubility", "netsolp", "partial", "derived-fp32", "exploratory", "offline"],
    requires_network=False,
    result_kind="computed_prediction",
    result_validator=netsolp_result_validator,
)
def netsolp_esm12_fold0_fp32_solubility(
    uniprot_id: str, sequence: str, prediction_type: Literal["S"] = "S", timeout: int = 300
) -> str:
    """Explicit exploratory alias; native Tool.call still executes and validates this receipt."""
    args = NetSolPPartialGPUInput(
        uniprot_id=uniprot_id, sequence=sequence, prediction_type=prediction_type, timeout=timeout
    )
    return netsolp_predict_solubility(**args.model_dump())


