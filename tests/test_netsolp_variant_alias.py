"""The exploratory NetSolP variant must not look like full original-model support."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from peppilot.engines import netsolp as toolbox


def test_preparation_helper_is_discoverable_without_importing_onnx():
    import importlib.util
    from pathlib import Path
    path = Path(toolbox.__file__).with_name('netsolp_prepare_fp32.py')
    spec = importlib.util.spec_from_file_location('netsolp_preparation_lazy_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.convert)
    assert 'onnx' not in vars(module)
    assert 'numpy_helper' not in vars(module)


def test_partial_derived_alias_has_explicit_typed_contract():
    tool = toolbox.netsolp_esm12_fold0_fp32_solubility._peppilot_tool
    assert tool.name == 'netsolp_esm12_fold0_fp32_solubility'
    assert tool.result_kind == 'computed_prediction'
    assert callable(tool.result_validator)
    assert tool.requires_network is False
    assert 'PARTIAL/DERIVED' in tool.description
    assert 'NOT numerically identical' in tool.description
    assert 'never rl_clean' in tool.description
    assert tool.result_validator is toolbox.netsolp_result_validator


def test_partial_alias_does_not_advertise_unavailable_usability():
    with pytest.raises(ValidationError):
        toolbox.NetSolPPartialGPUInput(uniprot_id='candidate', sequence='AKLAKLA', prediction_type='SU')
    assert toolbox.NetSolPPartialGPUInput(uniprot_id='candidate', sequence='AKLAKLA').prediction_type == 'S'


def test_partial_alias_delegates_once_without_numeric_changes(monkeypatch):
    calls = []
    fixture = '{"synthetic_fixture": true}'
    def compute(**kwargs):
        calls.append(kwargs)
        return fixture
    monkeypatch.setattr(toolbox, 'netsolp_predict_solubility', compute)
    assert toolbox.netsolp_esm12_fold0_fp32_solubility('candidate', 'AKLAKLA') == fixture
    assert calls == [{'uniprot_id': 'candidate', 'sequence': 'AKLAKLA', 'prediction_type': 'S', 'timeout': 300}]
