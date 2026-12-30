"""Offline contract/validator tests and live GPU smoke tests for SPURS-1 stability."""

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
from peppilot.engines import spurs_stability as spurs
from peppilot.engines._spurs_impl.common import (
    CANONICAL_AA,
    THREE_TO_ONE,
    ddg_entry,
    matrix_sha256,
    parse_pdb_chain,
    top_ddg_entries,
)

DOCK1_PDB = spurs.DEFAULT_SOURCE_ROOT / "fixtures" / "DOCK1_MOUSE.pdb"
DOCK1_SEQUENCE = "WVPTKREEKYGVAFYNYDARGADELSLQIGDTVHILETYEGWYRGYTLRKKSKKGIFPASYIHLKE"
THREE_TO_ONE_REVERSE = {value: key for key, value in THREE_TO_ONE.items() if key != "MSE"}


def _write_backbone_pdb(path: Path, sequence: str, *, start: int = 1) -> None:
    """Write a minimal complete N/CA/C/O PDB chain for offline validation tests."""
    lines: list[str] = []
    serial = 1
    for index, residue in enumerate(sequence):
        residue_name = THREE_TO_ONE_REVERSE[residue]
        residue_number = start + index
        for atom_offset, atom in enumerate(("N", "CA", "C", "O")):
            lines.append(
                f"ATOM  {serial:5d} {atom:>4s} {residue_name:3s} A{residue_number:4d}    "
                f"{index * 3.8 + atom_offset * 1.1:8.3f}{atom_offset * 0.5:8.3f}{0.0:8.3f}"
                "  1.00  0.00           "
                + ("N" if atom == "N" else "C")
            )
            serial += 1
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _synthetic_sequence(length: int = 8) -> str:
    return (CANONICAL_AA * ((length // len(CANONICAL_AA)) + 1))[:length]


def _fake_matrix(sequence: str) -> list[list[float]]:
    matrix: list[list[float]] = []
    for index, wild_type in enumerate(sequence):
        row = []
        for aa_index, residue in enumerate(CANONICAL_AA):
            if residue == wild_type:
                row.append(0.0)
            else:
                row.append(round((0.1 if aa_index % 3 else -0.1) + 0.01 * index, 6))
        matrix.append(row)
    return matrix


def _single_result(sequence: str, pdb_path: Path, mutations: str, include_matrix: bool) -> dict:
    matrix = _fake_matrix(sequence)
    stabilizing, destabilizing = top_ddg_entries(matrix, sequence, limit=spurs.TOP_K)
    tokens = spurs.parse_single_mutation_list(mutations) if mutations.strip() else []
    predictions = []
    for token in tokens:
        position = int(token[1:-1])
        predictions.append(ddg_entry(matrix[position - 1][CANONICAL_AA.index(token[-1])], position, token[-1], sequence))
    single = {
        "alphabet": CANONICAL_AA,
        "shape": [len(sequence), len(CANONICAL_AA)],
        "wild_type_zero_max_abs": 0.0,
        "min_predicted_ddg": round(min(value for row in matrix for value in row), 9),
        "max_predicted_ddg": round(max(value for row in matrix for value in row), 9),
        "matrix_sha256": matrix_sha256(matrix),
        "predictions": predictions,
        "top_stabilizing": stabilizing,
        "top_destabilizing": destabilizing,
        "ddg_matrix": matrix if include_matrix else None,
    }
    return {
        "status": "ok",
        "tool": spurs.TOOL_NAME,
        "version": spurs.VERSION,
        "backend": spurs.BACKEND,
        "result_kind": "computed_prediction",
        "model": "spurs",
        "sequence": sequence,
        "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        "sequence_length": len(sequence),
        "structure": {
            "pdb_path": str(pdb_path.resolve()),
            "pdb_sha256": spurs.sha256_file(pdb_path),
            "chain_id": "A",
            "parsed_chain_sequence_matches": True,
            "residue_count": len(sequence),
            "backbone_atoms_required": ["N", "CA", "C", "O"],
        },
        "model_identity": spurs.model_identity_for("spurs"),
        "sign_convention": dict(spurs.SIGN_CONVENTION),
        "single_substitution": single,
        "multi_substitution": None,
        "warnings": spurs._build_warnings(sequence),
        "limitations": list(spurs.LIMITATIONS),
        "gpu": {
            "device": "cuda:0",
            "gpu_device": "5",
            "gpu_name": "NVIDIA A100-PCIE-40GB",
            "gpu_required": True,
            "cpu_fallback": False,
            "cpu_threads": 2,
            "offline": True,
        },
        "runtime": {
            "worker_elapsed_seconds": 1.0,
            "model_load_seconds": 0.5,
            "inference_seconds": 0.1,
            "python_version": "3.10.22",
            "torch_version": "2.3.1+cu121",
            "cuda_version": "12.1",
            "fair_esm_version": "2.0.0",
            "omegaconf_version": "2.3.1",
            "numpy_version": "1.26.4",
            "cpu_threads": 2,
        },
    }


def _multi_result(sequence: str, pdb_path: Path, mutations: str) -> dict:
    sets = spurs.parse_multi_mutation_sets(mutations)
    predictions = []
    for index, tokens in enumerate(sets):
        value = 0.5 + index
        predictions.append(
            {
                "mutations": list(tokens),
                "positions_1based": [int(token[1:-1]) for token in tokens],
                "predicted_ddg": value,
                "direction": "destabilizing" if value > 0 else "stabilizing",
            }
        )
    return {
        "status": "ok",
        "tool": spurs.TOOL_NAME,
        "version": spurs.VERSION,
        "backend": spurs.BACKEND,
        "result_kind": "computed_prediction",
        "model": "spurs_multi",
        "sequence": sequence,
        "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        "sequence_length": len(sequence),
        "structure": {
            "pdb_path": str(pdb_path.resolve()),
            "pdb_sha256": spurs.sha256_file(pdb_path),
            "chain_id": "A",
            "parsed_chain_sequence_matches": True,
            "residue_count": len(sequence),
            "backbone_atoms_required": ["N", "CA", "C", "O"],
        },
        "model_identity": spurs.model_identity_for("spurs_multi"),
        "sign_convention": dict(spurs.SIGN_CONVENTION),
        "single_substitution": None,
        "multi_substitution": {"alphabet": CANONICAL_AA, "predictions": predictions},
        "warnings": spurs._build_warnings(sequence),
        "limitations": list(spurs.LIMITATIONS),
        "gpu": {
            "device": "cuda:0",
            "gpu_device": "5",
            "gpu_name": "NVIDIA A100-PCIE-40GB",
            "gpu_required": True,
            "cpu_fallback": False,
            "cpu_threads": 2,
            "offline": True,
        },
        "runtime": {
            "worker_elapsed_seconds": 1.0,
            "model_load_seconds": 0.5,
            "inference_seconds": 0.1,
            "python_version": "3.10.22",
            "torch_version": "2.3.1+cu121",
            "cuda_version": "12.1",
            "fair_esm_version": "2.0.0",
            "omegaconf_version": "2.3.1",
            "numpy_version": "1.26.4",
            "cpu_threads": 2,
        },
    }


def _arguments(sequence: str, pdb_path: Path, model: str, mutations: str, include_matrix: bool) -> dict:
    return {
        "sequence": sequence,
        "pdb_path": str(pdb_path),
        "chain_id": "A",
        "model": model,
        "mutations": mutations,
        "include_matrix": include_matrix,
        "timeout": 300,
    }


def test_spurs_tool_schema_and_contract_offline(tmp_path):
    tool = spurs.predict_stability_with_spurs._peppilot_tool
    assert tool.name == "predict_stability_with_spurs"
    assert tool.result_kind == "computed_prediction"
    assert tool.requires_network is False
    assert callable(tool.result_validator)
    schema = tool.parameters_schema()
    assert schema.get("type") == "object"
    sample = {
        "sequence": DOCK1_SEQUENCE,
        "pdb_path": str(tmp_path / "input.pdb"),
        "chain_id": "A",
        "model": "spurs",
        "mutations": "W1A,R6A",
        "include_matrix": False,
        "timeout": 300,
    }
    tool.args_schema.model_validate(sample)
    tool.args_schema.model_validate({**sample, "include_matrix": True})
    invalid_samples = [
        {**sample, "sequence": "FALAXKKALK"},
        {**sample, "sequence": "FAL"},
        {**sample, "chain_id": "AB"},
        {**sample, "model": "spurs2"},
        {**sample, "timeout": 0},
        {**sample, "extra": 1},
    ]
    for payload in invalid_samples:
        with pytest.raises(ValidationError):
            tool.args_schema.model_validate(payload)


def test_spurs_input_validation_fails_closed_before_worker(tmp_path):
    pdb = tmp_path / "ok.pdb"
    sequence = _synthetic_sequence(8)
    _write_backbone_pdb(pdb, sequence)

    bad_calls = [
        ({"sequence": "FALAXKKALK", "pdb_path": str(pdb)}, "invalid_input"),
        ({"sequence": "FAL", "pdb_path": str(pdb)}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(tmp_path / "missing.pdb")}, "invalid_input"),
        ({"sequence": "A" * len(sequence), "pdb_path": str(pdb)}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "mutations": "A2G"}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "mutations": "A1A"}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "mutations": "A9G"}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "model": "spurs_multi", "include_matrix": True}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "model": "spurs_multi"}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "model": "spurs_multi", "mutations": "A1G"}, "invalid_input"),
        ({"sequence": sequence, "pdb_path": str(pdb), "model": "spurs_multi", "mutations": "A1G,A1V"}, "invalid_input"),
    ]
    for kwargs, expected in bad_calls:
        with pytest.raises(ToolError) as exc_info:
            spurs.predict_stability_with_spurs(**kwargs)
        assert exc_info.value.error_type == expected


def test_pdb_parser_rejects_incomplete_nonstandard_and_gap(tmp_path):
    good = tmp_path / "good.pdb"
    _write_backbone_pdb(good, "ACDEFG")
    parsed = parse_pdb_chain(good, "A", "ACDEFG")
    assert parsed["sequence"] == "ACDEFG" and parsed["residue_count"] == 6

    incomplete = tmp_path / "incomplete.pdb"
    incomplete.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="missing backbone atom O"):
        parse_pdb_chain(incomplete, "A", "A")

    gap = tmp_path / "gap.pdb"
    gap.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  O   ALA A   1       3.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      5  N   GLY A   3       4.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      6  CA  GLY A   3       5.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      7  C   GLY A   3       6.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      8  O   GLY A   3       7.000   0.000   0.000  1.00  0.00           O\n"
        "END\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="gap at residue number 2"):
        parse_pdb_chain(gap, "A", "AG")


def test_spurs_single_validator_is_input_bound_and_fail_closed(tmp_path):
    sequence = _synthetic_sequence(8)
    pdb = tmp_path / "input.pdb"
    _write_backbone_pdb(pdb, sequence)
    mutations = "A1G,C2A"
    arguments = _arguments(sequence, pdb, "spurs", mutations, True)
    result = _single_result(sequence, pdb, mutations, True)
    assert spurs.spurs_stability_result_validator(result, arguments) is True
    assert spurs.spurs_stability_result_validator(json.dumps(result), arguments) is True

    wrong_sequence = _arguments(_synthetic_sequence(7), pdb, "spurs", mutations, True)
    assert spurs.spurs_stability_result_validator(result, wrong_sequence) is False
    assert spurs.spurs_stability_result_validator(result, {**arguments, "chain_id": "B"}) is False
    assert spurs.spurs_stability_result_validator(result, {**arguments, "mutations": "A1V,C2A"}) is False
    assert spurs.spurs_stability_result_validator(result, {**arguments, "model": "spurs_multi"}) is False
    assert spurs.spurs_stability_result_validator(result, {**arguments, "include_matrix": False}) is False
    for bad in (None, {}, {"status": "ok"}, "Error: not available", []):
        assert spurs.spurs_stability_result_validator(bad, arguments) is False

    tampered = json.loads(json.dumps(result))
    tampered["pdb_sha256"] = "0" * 64
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["single_substitution"]["ddg_matrix"][0][0] += 1.0
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["single_substitution"]["predictions"][0]["predicted_ddg"] = float("nan")
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["runtime"]["torch_version"] = ""
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["gpu"]["cpu_fallback"] = True
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["warnings"] = [item for item in tampered["warnings"] if not item.startswith("short_peptide_ood:")]
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    assert spurs.spurs_stability_result_validator(result, {}) is False


def test_spurs_single_validator_matrix_free_summary_is_less_strict_but_legal(tmp_path):
    sequence = _synthetic_sequence(8)
    pdb = tmp_path / "input.pdb"
    _write_backbone_pdb(pdb, sequence)
    arguments = _arguments(sequence, pdb, "spurs", "", False)
    result = _single_result(sequence, pdb, "", False)
    assert spurs.spurs_stability_result_validator(result, arguments) is True
    tampered = json.loads(json.dumps(result))
    tampered["single_substitution"]["ddg_matrix"] = [[0.0] * 20] * len(sequence)
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["single_substitution"]["top_stabilizing"][0]["mutation"] = "A1A"
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False


def test_spurs_multi_validator_is_input_bound_and_fail_closed(tmp_path):
    sequence = _synthetic_sequence(8)
    pdb = tmp_path / "input.pdb"
    _write_backbone_pdb(pdb, sequence)
    mutations = "A1G,C2A;D3V,E4G"
    arguments = _arguments(sequence, pdb, "spurs_multi", mutations, False)
    result = _multi_result(sequence, pdb, mutations)
    assert spurs.spurs_stability_result_validator(result, arguments) is True
    assert spurs.spurs_stability_result_validator(result, {**arguments, "mutations": "A1G,C2A"}) is False
    assert spurs.spurs_stability_result_validator(result, {**arguments, "model": "spurs"}) is False
    assert spurs.spurs_stability_result_validator(result, {**arguments, "mutations": ""}) is False
    tampered = json.loads(json.dumps(result))
    tampered["multi_substitution"]["predictions"][0]["predicted_ddg"] = float("inf")
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False
    tampered = json.loads(json.dumps(result))
    tampered["multi_substitution"]["predictions"][0]["mutations"] = ["A1V", "C2A"]
    assert spurs.spurs_stability_result_validator(tampered, arguments) is False


def test_spurs_gpu_resolution_fails_closed_on_cpu_selection(monkeypatch):
    monkeypatch.setenv("BIOMA_SPURS_GPU", "cpu")
    with pytest.raises(ToolError):
        spurs._resolve_gpu_device()
    monkeypatch.setenv("BIOMA_SPURS_GPU", "5")
    assert spurs._resolve_gpu_device() == "5"
    monkeypatch.delenv("BIOMA_SPURS_GPU")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ToolError):
        spurs._resolve_gpu_device()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6")
    assert spurs._resolve_gpu_device() == "5"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert spurs._resolve_gpu_device() == "5"


def test_spurs_short_peptide_warning_is_added():
    short = spurs._build_warnings("FALALKKALKALKKAL")
    assert any(item.startswith("short_peptide_ood:") for item in short)
    long = spurs._build_warnings("M" * 60)
    assert not any(item.startswith("short_peptide_ood:") for item in long)
    assert any(item.startswith("fixed_backbone_assumption:") for item in long)
    assert any(item.startswith("single_chain_only:") for item in long)


OMEGAFOLD_PEPTIDE_PDB = Path(
    "/volume/users/judy/peptide_work/bioma-peptide-rl/artifacts/local_folding/omegafold/"
    "2ddcc4eb9985_ebb049d39357/output/query.pdb"
)
COLABFOLD_PEPTIDE_PDB = Path(
    "/volume/users/judy/peptide_work/bioma-peptide-rl/artifacts/local_alphafold/"
    "2ddcc4eb9985_d6c5c1c004bd/prediction/query_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_000.pdb"
)
PEPTIDE_SEQUENCE = "FALALKKALKALKKAL"


def test_spurs_folding_artifact_pdb_sequence_and_residue_numbering(tmp_path):
    if not OMEGAFOLD_PEPTIDE_PDB.is_file() or not COLABFOLD_PEPTIDE_PDB.is_file():
        pytest.skip("folding artifact peptide PDBs are not present")
    omega = parse_pdb_chain(OMEGAFOLD_PEPTIDE_PDB, "A", PEPTIDE_SEQUENCE)
    colab = parse_pdb_chain(COLABFOLD_PEPTIDE_PDB, "A", PEPTIDE_SEQUENCE)
    assert omega["sequence"] == PEPTIDE_SEQUENCE and omega["residue_count"] == 16
    assert colab["sequence"] == PEPTIDE_SEQUENCE and colab["residue_count"] == 16
    # OmegaFold writes 0-based residue numbers; ColabFold writes 1-based numbers.
    assert omega["first_residue_number"] == 0 and omega["last_residue_number"] == 15
    assert colab["first_residue_number"] == 1 and colab["last_residue_number"] == 16


def _has_nvidia_gpu() -> bool:
    try:
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5, check=False)
        return probe.returncode == 0 and "GPU " in probe.stdout
    except (OSError, subprocess.SubprocessError):
        return False


SPURS_LIVE_READY = (
    DOCK1_PDB.is_file()
    and spurs.DEFAULT_SOURCE_ROOT.is_dir()
    and Path(spurs.MODEL_VARIANTS["spurs"]["checkpoint_path"]).is_file()
    and Path(spurs.MODEL_VARIANTS["spurs_multi"]["checkpoint_path"]).is_file()
    and spurs.ESM2_PATH.is_file()
    and spurs.WORKER_SCRIPT.is_file()
    and spurs._resolve_python().is_file()
    and _has_nvidia_gpu()
)


@pytest.mark.skipif(not SPURS_LIVE_READY, reason="SPURS source/weights/GPU worker assets are not present")
def test_spurs_live_gpu_single_and_multi(monkeypatch):
    sequence = parse_pdb_chain(DOCK1_PDB, "A", DOCK1_SEQUENCE)["sequence"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "5"))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")

    single_raw = spurs.predict_stability_with_spurs(
        sequence=sequence,
        pdb_path=str(DOCK1_PDB),
        chain_id="A",
        model="spurs",
        mutations="W1A,R6A",
        include_matrix=True,
        timeout=300,
    )
    single = json.loads(single_raw)
    assert single["status"] == "ok" and single["model"] == "spurs"
    assert single["single_substitution"]["shape"] == [len(sequence), 20]
    assert single["single_substitution"]["wild_type_zero_max_abs"] <= 1e-4
    values = {item["mutation"]: item["predicted_ddg"] for item in single["single_substitution"]["predictions"]}
    assert abs(values["W1A"] - 0.721361279) < 1e-5
    assert abs(values["R6A"] - (-0.307204336)) < 1e-5
    assert spurs.spurs_stability_result_validator(single_raw, _arguments(sequence, DOCK1_PDB, "spurs", "W1A,R6A", True)) is True
    assert spurs.spurs_stability_result_validator(single_raw, _arguments(sequence, DOCK1_PDB, "spurs", "W1G,R6A", True)) is False

    multi_raw = spurs.predict_stability_with_spurs(
        sequence=sequence,
        pdb_path=str(DOCK1_PDB),
        chain_id="A",
        model="spurs_multi",
        mutations="V2C,P3T;W1A,V2Y",
        timeout=300,
    )
    multi = json.loads(multi_raw)
    assert multi["status"] == "ok" and multi["model"] == "spurs_multi"
    values = [item["predicted_ddg"] for item in multi["multi_substitution"]["predictions"]]
    assert abs(values[0] - 0.848256826) < 1e-5
    assert abs(values[1] - 1.077220321) < 1e-5
    assert multi["multi_substitution"]["predictions"][0]["mutations"] == ["V2C", "P3T"]
    assert spurs.spurs_stability_result_validator(multi_raw, _arguments(sequence, DOCK1_PDB, "spurs_multi", "V2C,P3T;W1A,V2Y", False)) is True
    assert spurs.spurs_stability_result_validator(multi_raw, _arguments(sequence, DOCK1_PDB, "spurs_multi", "V2C,P3T", False)) is False


@pytest.mark.skipif(not SPURS_LIVE_READY, reason="SPURS source/weights/GPU worker assets are not present")
def test_spurs_live_output_is_deterministic(monkeypatch):
    sequence = parse_pdb_chain(DOCK1_PDB, "A", DOCK1_SEQUENCE)["sequence"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "5"))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    first = json.loads(
        spurs.predict_stability_with_spurs(
            sequence=sequence,
            pdb_path=str(DOCK1_PDB),
            chain_id="A",
            model="spurs",
            mutations="W1A",
            include_matrix=True,
            timeout=300,
        )
    )
    second = json.loads(
        spurs.predict_stability_with_spurs(
            sequence=sequence,
            pdb_path=str(DOCK1_PDB),
            chain_id="A",
            model="spurs",
            mutations="W1A",
            include_matrix=True,
            timeout=300,
        )
    )
    assert first["single_substitution"]["predictions"] == second["single_substitution"]["predictions"]
    assert first["single_substitution"]["matrix_sha256"] == second["single_substitution"]["matrix_sha256"]
    assert math.isfinite(first["single_substitution"]["predictions"][0]["predicted_ddg"])


@pytest.mark.skipif(
    not SPURS_LIVE_READY or not OMEGAFOLD_PEPTIDE_PDB.is_file(),
    reason="SPURS worker/GPU or the OmegaFold peptide artifact is not present",
)
def test_spurs_live_short_peptide_from_omegafold_artifact(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "5"))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    raw = spurs.predict_stability_with_spurs(
        sequence=PEPTIDE_SEQUENCE,
        pdb_path=str(OMEGAFOLD_PEPTIDE_PDB),
        chain_id="A",
        model="spurs",
        mutations="F1A,A2G",
        include_matrix=True,
        timeout=300,
    )
    data = json.loads(raw)
    assert data["status"] == "ok" and data["model"] == "spurs"
    assert data["single_substitution"]["shape"] == [16, 20]
    assert data["structure"]["residue_count"] == 16
    assert any(item.startswith("short_peptide_ood:") for item in data["warnings"])
    matrix = data["single_substitution"]["ddg_matrix"]
    for prediction in data["single_substitution"]["predictions"]:
        assert prediction["position_1based"] in (1, 2)
        assert prediction["wild_type"] == PEPTIDE_SEQUENCE[prediction["position_1based"] - 1]
        column = CANONICAL_AA.index(prediction["mutant"])
        assert abs(matrix[prediction["position_1based"] - 1][column] - prediction["predicted_ddg"]) < 1e-6
    arguments = _arguments(PEPTIDE_SEQUENCE, OMEGAFOLD_PEPTIDE_PDB, "spurs", "F1A,A2G", True)
    assert spurs.spurs_stability_result_validator(raw, arguments) is True
    assert spurs.spurs_stability_result_validator(raw, {**arguments, "chain_id": "B"}) is False
