import json

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.cyclic_peptide_descriptors import (
    batch_compute_cyclic_peptide_descriptors as run_batch,
)
from peppilot.engines.cyclic_peptide_descriptors import (
    batch_descriptor_result_validator,
    descriptor_result_validator,
)
from peppilot.engines.cyclic_peptide_descriptors import (
    compute_cyclic_peptide_descriptors as run,
)


@pytest.mark.parametrize('smiles,nh,nme,groups,substituted', [
    ('CC(=O)N', 1, 0, 0, 0),
    ('CC(=O)NC', 1, 1, 1, 0),
    ('CC(=O)N(C)C', 0, 1, 2, 1),
    ('CC(=O)N1CCCC1', 0, 0, 0, 1),
    ('O=C1NCC(=O)NC1', 2, 0, 0, 0),
    ('CN1CC(=O)NCC1=O', 1, 1, 1, 1),
])
def test_exact_graph_amide_counts(smiles, nh, nme, groups, substituted):
    result = json.loads(run(smiles))
    d = result['descriptors']
    assert d['AmideNHCount'] == nh
    assert d['NMeAmideCount'] == nme
    assert d['NMeGroupCount'] == groups
    assert d['NSubstitutedAmideCount'] == substituted
    assert descriptor_result_validator(result, {'smiles': smiles})


def test_provenance_and_validator_tamper():
    s = 'CN1CC(=O)NCC1=O'
    r = json.loads(run(s))
    assert r['evidence_id'].startswith('calculation:sha256:')
    assert r['canonical_smiles']
    assert not descriptor_result_validator(r, {'smiles': 'CC(=O)N'})
    r['descriptors']['MW'] += 1
    assert not descriptor_result_validator(r, {'smiles': s})
    assert not descriptor_result_validator({'status': 'ok'}, {'smiles': s})


def test_no_3d_or_prediction_claims():
    r = json.loads(run('O=C1NCC(=O)NC1'))
    assert not any('permeability' in k.lower() or '3d' in k.lower() for k in r['descriptors'])
    assert any('No 3D' in v for v in r['limitations'])
    assert r['descriptors']['LargestSymmSSSRRingSize'] == 6


@pytest.mark.parametrize('smiles', ['not_smiles', 'CC.CC', ''])
def test_bad_inputs_fail(smiles):
    with pytest.raises(ToolError):
        run(smiles)


def test_batch_descriptors_ranking_tanimoto_bounds_and_validator():
    parent = 'CC(C)C[C@H]1NC(=O)[C@@H]2CCCN2C(=O)CN(Cc2ccccc2)C(=O)[C@@H](CC(C)C)NC(=O)[C@@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccccc2)NC1=O'
    nme_analog = 'CC(C)C[C@H]1N(C)C(=O)[C@@H]2CCCN2C(=O)CN(Cc2ccccc2)C(=O)[C@@H](CC(C)C)N(C)C(=O)[C@@H](C)NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccccc2)NC1=O'
    smiles_list = [parent, nme_analog, 'NOT_A_SMILES', nme_analog]
    labels = ['Parent', 'DiMe', 'Broken', 'DupDiMe']
    raw = run_batch(
        smiles_list=smiles_list,
        labels=labels,
        parent_smiles=parent,
        mw_min=300.0,
        mw_max=1600.0,
        clogp_min=0.0,
        clogp_max=6.0,
        tpsa_max=350.0,
    )
    data = json.loads(raw)
    assert data['status'] == 'ok'
    assert data['count'] == 4
    assert data['valid_count'] == 3
    assert data['evidence_id'].startswith('calculation:sha256:')
    # Top ranked should be DiMe (higher NMeFrac than Parent)
    assert data['ranked_by_2d_permeability_heuristics'][0]['label'] in {'DiMe', 'DupDiMe'}
    items = {it['label']: it for it in data['items']}
    assert items['Parent']['identical_to_parent'] is True
    assert items['Parent']['passes_2d_bounds'] is False
    assert items['DiMe']['identical_to_parent'] is False
    assert 0.5 < items['DiMe']['tanimoto_to_parent'] < 1.0
    assert items['DiMe']['passes_2d_bounds'] is True
    assert items['Broken']['valid'] is False
    assert items['DupDiMe']['duplicate_of'] == 'DiMe'
    assert items['DupDiMe']['passes_2d_bounds'] is False

    args = {
        'smiles_list': smiles_list,
        'labels': labels,
        'parent_smiles': parent,
        'mw_min': 300.0,
        'mw_max': 1600.0,
        'clogp_min': 0.0,
        'clogp_max': 6.0,
        'tpsa_max': 350.0,
    }
    assert batch_descriptor_result_validator(data, args) is True
    data['items'][0]['MW'] = 9999.0
    assert batch_descriptor_result_validator(data, args) is False


def test_batch_descriptors_size_and_label_validation():
    with pytest.raises(ToolError):
        run_batch(smiles_list=[])
    with pytest.raises(ToolError):
        run_batch(smiles_list=['CC(=O)N'] * 17)
    with pytest.raises(ToolError):
        run_batch(smiles_list=['CC(=O)N', 'CC(=O)NC'], labels=['only_one'])

