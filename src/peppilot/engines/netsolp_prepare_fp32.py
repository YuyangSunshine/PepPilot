"""Deterministically prepare the CUDA-compatible FP32 NetSolP-1.0 fold-0 graph.

The official NetSolP-1.0 ONNX artifact is dynamically quantized: its transformer
matrix multiplications are ``MatMulInteger`` nodes. ONNX Runtime's CUDA EP assigns
those ``MatMulInteger`` kernels to CPU (verified by profiler), so running the
official quantized file would be provider-only GPU, not real GPU inference.

This preparation script replaces each calibrated/dynamically-quantized
``DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul(scale)`` chain with a
float ``MatMul`` over dequantized official weights (or the original float
activations for attention MatMuls), preserving the official ONNX weights and
graph I/O names. The resulting graph is pinned by SHA-256 and transparently
labelled as derived-from-official-quantized in the tool result.

Run outside downloaded repos with an isolated interpreter, e.g.:
    python -I tools/our_tools/netsolp_prepare_fp32.py SOURCE.onnx OUTPUT.onnx
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import onnx

OFFICIAL_MODEL_SHA256 = "720b7cacea8b3ea5f52e99d51a698f4ebab6a15093aac06f8eb99a9a457c309c"
DERIVATION_ID = "dequantize_weight_uint8_to_fp32_and_replace_dynamic_quantized_MatMul_with_float_MatMul"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_to_numpy(tensor: onnx.TensorProto) -> np.ndarray:
    import numpy as np
    import onnx

    dtype_map = {
        onnx.TensorProto.FLOAT: np.float32,
        onnx.TensorProto.UINT8: np.uint8,
        onnx.TensorProto.INT8: np.int8,
        onnx.TensorProto.INT32: np.int32,
        onnx.TensorProto.INT64: np.int64,
    }
    dtype = dtype_map[tensor.data_type]
    if tensor.raw_data:
        return np.frombuffer(tensor.raw_data, dtype=dtype).reshape(list(tensor.dims))
    values = tensor.float_data if dtype == np.float32 else tensor.int32_data
    return np.asarray(values, dtype=dtype).reshape(list(tensor.dims))


def convert(source: Path, output: Path) -> dict:
    import numpy as np
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    initializers = {item.name: item for item in graph.initializer}
    producers = {}
    for node in graph.node:
        for name in node.output:
            producers[name] = node

    def consumers_of(name: str) -> list:
        return [node for node in graph.node if name in node.input]

    remove_ids: set[int] = set()
    replacements: dict[int, onnx.NodeProto] = {}
    new_initializers: list[onnx.TensorProto] = []
    matrix_ops = 0
    for node in graph.node:
        if node.op_type != "MatMulInteger":
            continue
        matrix_ops += 1
        qout = node.output[0]
        cast_nodes = consumers_of(qout)
        if len(cast_nodes) != 1 or cast_nodes[0].op_type != "Cast":
            raise RuntimeError(f"unexpected MatMulInteger output consumer: {node.name}")
        cast = cast_nodes[0]
        cast_out = cast.output[0]
        scale_nodes = consumers_of(cast_out)
        if len(scale_nodes) != 1 or scale_nodes[0].op_type != "Mul":
            raise RuntimeError(f"unexpected Cast output consumer: {node.name}")
        output_mul = scale_nodes[0]
        final_output = output_mul.output[0]
        scale_inputs = [name for name in output_mul.input if name != cast_out]
        if len(scale_inputs) != 1:
            raise RuntimeError(f"unexpected MatMul output scale: {node.name}")
        scale_mul = producers.get(scale_inputs[0])
        if scale_mul is None or scale_mul.op_type != "Mul":
            raise RuntimeError(f"missing scale multiplication node: {node.name}")
        activation_dq = producers.get(node.input[0])
        if activation_dq is None or activation_dq.op_type != "DynamicQuantizeLinear":
            raise RuntimeError(f"unexpected activation quantization: {node.name}")
        original_activation = activation_dq.input[0]
        weight_input = node.input[1]
        if weight_input in initializers:
            if not weight_input.endswith("_quantized"):
                raise RuntimeError(f"unexpected static weight name: {weight_input}")
            base = weight_input[: -len("_quantized")]
            weight_tensor = initializers[weight_input]
            zero_tensor = initializers[node.input[3]]
            scale_tensor = initializers[f"{base}_scale"]
            if (
                len(weight_tensor.dims) != 2
                or tuple(scale_tensor.dims) != ()
                or tuple(zero_tensor.dims) != ()
                or weight_tensor.data_type != onnx.TensorProto.UINT8
            ):
                raise RuntimeError(f"unexpected static quantization layout: {node.name}")
            weights_q = _tensor_to_numpy(weight_tensor)
            zero_point = _tensor_to_numpy(zero_tensor).reshape(-1)[0]
            scale = _tensor_to_numpy(scale_tensor).reshape(-1)[0]
            weights_fp32 = (
                weights_q.astype(np.float32) - np.float32(zero_point)
            ) * np.float32(scale)
            new_name = f"dequant_fp32::{weight_input}"
            new_initializers.append(
                numpy_helper.from_array(weights_fp32.astype(np.float32), name=new_name)
            )
            original_weight = new_name
        else:
            weight_dq = producers.get(weight_input)
            if weight_dq is None or weight_dq.op_type != "DynamicQuantizeLinear":
                raise RuntimeError(f"unexpected dynamic weight producer: {node.name}")
            original_weight = weight_dq.input[0]
        replacements[id(node)] = onnx.helper.make_node(
            "MatMul",
            [original_activation, original_weight],
            [final_output],
            name=node.name.replace("_quant", "") + "_dequant_fp32",
        )
        remove_ids.update({id(node), id(cast), id(output_mul), id(scale_mul)})

    if matrix_ops != 96:
        raise RuntimeError(f"expected 96 quantized MatMulInteger nodes, found {matrix_ops}")
    rebuilt = []
    for node in graph.node:
        if id(node) in replacements:
            rebuilt.append(replacements[id(node)])
        elif id(node) not in remove_ids:
            rebuilt.append(node)
    changed = True
    while changed:
        changed = False
        used = {output.name for output in graph.output}
        for node in rebuilt:
            used.update(node.input)
        kept = []
        for node in rebuilt:
            if any(name in used for name in node.output):
                kept.append(node)
            else:
                changed = True
        rebuilt = kept
    graph.ClearField("node")
    graph.node.extend(rebuilt)

    merged = {item.name: item for item in graph.initializer}
    for item in new_initializers:
        merged[item.name] = item
    used_initializers = set()
    for node in graph.node:
        used_initializers.update(node.input)
    kept_initializers = [item for name, item in merged.items() if name in used_initializers]
    graph.ClearField("initializer")
    graph.initializer.extend(kept_initializers)

    model.producer_name = "bioma-netsolp-dequant-fp32"
    model.doc_string = (
        "Derived FP32 CUDA-compatible graph dequantized from official NetSolP-1.0 "
        "Solubility_ESM12_0_quantized.onnx: quantized MatMulInteger chains replaced "
        "by float MatMul with dequantized official weights."
    )
    model.metadata_props.add(key="source_official_sha256", value=OFFICIAL_MODEL_SHA256)
    model.metadata_props.add(key="derivation", value=DERIVATION_ID)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output))
    return {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "output": str(output),
        "output_sha256": sha256_file(output),
        "output_size_bytes": os.path.getsize(output),
        "derivation": DERIVATION_ID,
        "quantized_matmul_nodes_converted": matrix_ops,
        "node_op_counts": dict(sorted(collections.Counter(node.op_type for node in graph.node).items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-source-sha256", default=OFFICIAL_MODEL_SHA256)
    args = parser.parse_args()
    actual_sha = sha256_file(args.source)
    if args.expected_source_sha256 and actual_sha != args.expected_source_sha256:
        raise SystemExit(
            f"source sha256 mismatch: expected {args.expected_source_sha256}, got {actual_sha}"
        )
    print(json.dumps(convert(args.source, args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
