"""Auditable 2D molecular-graph descriptors for cyclic-peptide QA.

Counts are graph definitions, not guesses from HELM names, permeability scores,
measured properties, or a simulation of solvent-dependent backbone shielding.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import Field

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError

VERSION = '1.0.0'


class CyclicPeptideDescriptorsInput(ToolInput):
    smiles: str = Field(min_length=1, max_length=20000,
                        description='One explicit isomeric molecular SMILES; no HELM or answer labels.')


def _calculate(smiles: str) -> dict[str, Any]:
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Invalid molecular SMILES')
    if mol.GetNumHeavyAtoms() > 1500:
        raise ValueError('Descriptor molecule exceeds 1500 heavy atoms')
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError('Expected one connected molecular graph; specify chemical components explicitly')
    # Normalize explicit H representation without losing isotopic H or stereo.
    mol = Chem.RemoveHs(mol)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    amide_n: set[int] = set()
    carbonyl_c: set[int] = set()
    for carbon in mol.GetAtoms():
        if carbon.GetAtomicNum() != 6:
            continue
        if not any(b.GetBondType() == Chem.BondType.DOUBLE and
                   b.GetOtherAtom(carbon).GetAtomicNum() == 8 for b in carbon.GetBonds()):
            continue
        for bond in carbon.GetBonds():
            neighbor = bond.GetOtherAtom(carbon)
            if neighbor.GetAtomicNum() == 7 and bond.GetBondType() == Chem.BondType.SINGLE:
                amide_n.add(neighbor.GetIdx())
                carbonyl_c.add(carbon.GetIdx())
    nh = sorted(i for i in amide_n if mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) > 0)
    tertiary = sorted(i for i in amide_n
                      if mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) == 0
                      and sum(n.GetAtomicNum() > 1 for n in mol.GetAtomWithIdx(i).GetNeighbors()) >= 3)
    methyl_pairs: set[tuple[int, int]] = set()
    for i in amide_n:
        nitrogen = mol.GetAtomWithIdx(i)
        for carbon in nitrogen.GetNeighbors():
            if carbon.GetAtomicNum() != 6 or carbon.GetIdx() in carbonyl_c:
                continue
            bond = mol.GetBondBetweenAtoms(i, carbon.GetIdx())
            if (bond.GetBondType() == Chem.BondType.SINGLE
                    and carbon.GetTotalNumHs(includeNeighbors=True) == 3
                    and sum(n.GetAtomicNum() > 1 for n in carbon.GetNeighbors()) == 1):
                methyl_pairs.add((i, carbon.GetIdx()))
    rings = [list(r) for r in Chem.GetSymmSSSR(mol)]
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    descriptors = {
        'MW': round(Descriptors.MolWt(mol), 6),
        'ExactMW': round(Descriptors.ExactMolWt(mol), 6),
        'LogP': round(Descriptors.MolLogP(mol), 6),
        'TPSA': round(rdMolDescriptors.CalcTPSA(mol), 6),
        'HBD': rdMolDescriptors.CalcNumHBD(mol),
        'HBA': rdMolDescriptors.CalcNumHBA(mol),
        'RotatableBonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
        'HeavyAtomCount': mol.GetNumHeavyAtoms(),
        'FormalCharge': Chem.GetFormalCharge(mol),
        'AmideNitrogenCount': len(amide_n),
        'AmideNHCount': len(nh),
        'AmideNHydrogenCount': sum(mol.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True) for i in nh),
        'NSubstitutedAmideCount': len(tertiary),
        'NMeAmideCount': len({i for i, _ in methyl_pairs}),
        'NMeGroupCount': len(methyl_pairs),
        'NMeAmideFraction': round(len({i for i, _ in methyl_pairs}) / len(amide_n), 6) if amide_n else 0.0,
        'RingCount': rdMolDescriptors.CalcNumRings(mol),
        'AromaticRingCount': rdMolDescriptors.CalcNumAromaticRings(mol),
        'LargestSymmSSSRRingSize': max(map(len, rings), default=0),
        'SymmSSSRMacrocycleCount': sum(len(r) >= 12 for r in rings),
        'AssignedStereoCenterCount': sum(label != '?' for _, label in centers),
        'UnassignedStereoCenterCount': sum(label == '?' for _, label in centers),
    }
    body = {
        'status': 'ok', 'tool': 'compute_cyclic_peptide_descriptors',
        'version': VERSION, 'rdkit_version': rdBase.rdkitVersion,
        'canonical_smiles': canonical,
        'source_smiles_sha256': hashlib.sha256(smiles.encode()).hexdigest(),
        'descriptors': descriptors,
        'atom_indices': {
            'index_basis': 'RDKit parsed input after RemoveHs; zero-based, not canonical-SMILES order',
            'amide_nitrogens': sorted(amide_n), 'amide_NH': nh,
            'N_substituted_amides': tertiary, 'N_methyl_pairs': [list(x) for x in sorted(methyl_pairs)],
            'symm_sssr_rings': rings, 'stereocenters': [[i, label] for i, label in centers],
        },
        'definitions': {
            'AmideNHCount': 'Unique N atoms single-bonded to C(=O) and bearing >=1 H; includes side-chain/primary amides.',
            'NSubstitutedAmideCount': 'Unique amide N atoms with zero H and >=3 heavy-atom neighbors; includes proline.',
            'NMeAmideCount': 'Unique amide N atoms bonded to a terminal CH3 carbon; proline alone is not N-methylation.',
            'NMeGroupCount': 'Number of N-CH3 bonds at amide nitrogens; dimethyl amide has two groups but one NMe N.',
            'LargestSymmSSSRRingSize': 'Largest symmetrized smallest-ring basis cycle, not the longest possible cycle in a bridged graph.',
        },
        'limitations': [
            '2D deterministic graph calculation; not a measured or predicted permeability value.',
            'No 3D conformer, solvent-exposed PSA, intramolecular hydrogen-bond occupancy or chameleonicity was computed.',
            'Graph counts include non-backbone amides; compare recorded atom indices instead of assuming residue annotations.',
            'Neither lower MW nor more N-methyl groups guarantees higher cyclic-peptide PAMPA permeability.',
        ],
    }
    body['evidence_id'] = 'calculation:sha256:' + hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return body


def descriptor_result_validator(result: Any, arguments: dict) -> bool:
    """Deterministically recheck the input-bound complete result; never trust status alone."""
    try:
        result = json.loads(result) if isinstance(result, str) else result
        smiles = arguments.get('smiles')
        return isinstance(smiles, str) and result == _calculate(smiles)
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name='compute_cyclic_peptide_descriptors',
    description=('Compute audited RDKit 2D macrocycle graph descriptors from one explicit SMILES: '
                 'MW, LogP, TPSA, HBD/HBA, exact amide-NH/N-methyl/N-substituted counts, ring basis and stereo; '
                 'returns input-bound atom indices and definitions. Not a permeability predictor or 3D evidence.'),
    category='analysis', version=VERSION, author='BioMA', args_schema=CyclicPeptideDescriptorsInput,
    tags=['rdkit', 'cyclic-peptide', 'pampa', 'descriptor', '2d'],
    result_kind='calculation', result_validator=descriptor_result_validator,
)
def compute_cyclic_peptide_descriptors(smiles: str) -> str:
    try:
        return json.dumps(_calculate(smiles), ensure_ascii=False, sort_keys=True)
    except ImportError as exc:
        raise ToolError('RDKit unavailable in this interpreter; use the pinned PepPilot runtime.',
                        error_type='unavailable', retriable=False, backend='RDKit') from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type='invalid_input', retriable=False, backend='RDKit') from exc


BATCH_VERSION = '1.0.0'


class BatchCyclicPeptideDescriptorsInput(ToolInput):
    smiles_list: list[str] = Field(
        min_length=1,
        max_length=16,
        description='List of 1 to 16 explicit isomeric molecular SMILES strings to evaluate in one call.',
    )
    labels: list[str] = Field(
        default_factory=list,
        description='Optional labels matching smiles_list length (e.g. ["1", "2", ...]). Leave empty to auto-number.',
    )
    parent_smiles: str = Field(
        default='',
        max_length=20000,
        description='Optional parent/reference SMILES; when non-empty, computes RDKit Morgan (r=2, 1024-bit) Tanimoto for each item.',
    )
    mw_min: float = Field(default=0.0, description='Optional lower MW bound (Da); 0 disables.')
    mw_max: float = Field(default=0.0, description='Optional upper MW bound (Da); 0 disables.')
    clogp_min: float = Field(default=-99.0, description='Optional lower cLogP bound; <= -99 disables.')
    clogp_max: float = Field(default=99.0, description='Optional upper cLogP bound; >= 99 disables.')
    tpsa_max: float = Field(default=0.0, description='Optional upper TPSA bound (A^2); 0 disables.')
    include_ranking: bool = Field(default=True, description='Include ranked_by_2d_permeability_heuristics comparison table (default True).')


def _morgan_fp(mol: Any) -> Any:
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    return gen.GetFingerprint(mol)


def _calculate_batch(
    smiles_list: list[str],
    labels: list[str] | None = None,
    parent_smiles: str | None = None,
    mw_min: float | None = None,
    mw_max: float | None = None,
    clogp_min: float | None = None,
    clogp_max: float | None = None,
    tpsa_max: float | None = None,
) -> dict[str, Any]:
    from rdkit import Chem, DataStructs, rdBase

    if not isinstance(smiles_list, list) or not (1 <= len(smiles_list) <= 16):
        raise ValueError('smiles_list must contain between 1 and 16 SMILES strings')
    use_labels = labels if labels else None
    if use_labels is not None and len(use_labels) != len(smiles_list):
        raise ValueError(f'labels length ({len(use_labels)}) must match smiles_list length ({len(smiles_list)})')

    resolved_labels = [str(x) for x in use_labels] if use_labels is not None else [str(i + 1) for i in range(len(smiles_list))]
    eff_mw_min = mw_min if (mw_min is not None and mw_min > 0) else None
    eff_mw_max = mw_max if (mw_max is not None and mw_max > 0) else None
    eff_clogp_min = clogp_min if (clogp_min is not None and clogp_min > -98.0) else None
    eff_clogp_max = clogp_max if (clogp_max is not None and clogp_max < 98.0) else None
    eff_tpsa_max = tpsa_max if (tpsa_max is not None and tpsa_max > 0) else None

    parent_fp = None
    parent_canon = None
    if parent_smiles is not None and parent_smiles.strip():
        pmol = Chem.MolFromSmiles(parent_smiles)
        if pmol is None or len(Chem.GetMolFrags(pmol)) != 1:
            raise ValueError('Invalid single-component parent_smiles')
        pmol = Chem.RemoveHs(pmol)
        parent_canon = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True)
        parent_fp = _morgan_fp(pmol)

    seen_canon: dict[str, str] = {}
    items: list[dict[str, Any]] = []
    for idx, (label, smi) in enumerate(zip(resolved_labels, smiles_list, strict=True), start=1):
        if not isinstance(smi, str) or not smi.strip() or len(smi) > 20000:
            items.append({'index': idx, 'label': label, 'valid': False, 'error': 'Empty or oversized SMILES'})
            continue
        try:
            full = _calculate(smi)
        except ValueError as exc:
            items.append({'index': idx, 'label': label, 'valid': False, 'error': str(exc)})
            continue

        d = full['descriptors']
        mw = d['MW']
        tpsa = d['TPSA']
        clogp = d['LogP']
        tpsa_per_mw = round(tpsa / mw, 5) if mw > 0 else 0.0
        canon = full['canonical_smiles']
        duplicate_of = seen_canon.get(canon)
        if duplicate_of is None:
            seen_canon[canon] = label

        row: dict[str, Any] = {
            'index': idx,
            'label': label,
            'valid': True,
            'MW': round(mw, 2),
            'LogP': round(clogp, 3),
            'TPSA': round(tpsa, 2),
            'TPSA_per_MW': tpsa_per_mw,
            'HBD': d['HBD'],
            'HBA': d['HBA'],
            'RotB': d['RotatableBonds'],
            'Charge': d['FormalCharge'],
            'AmideN': d['AmideNitrogenCount'],
            'AmideNH': d['AmideNHCount'],
            'NSubst': d['NSubstitutedAmideCount'],
            'NMe': d['NMeAmideCount'],
            'NMeFrac': round(d['NMeAmideFraction'], 4),
            'MaxRing': d['LargestSymmSSSRRingSize'],
            'AromRings': d['AromaticRingCount'],
        }
        if duplicate_of is not None:
            row['duplicate_of'] = duplicate_of

        if parent_fp is not None:
            mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
            tan = round(float(DataStructs.TanimotoSimilarity(parent_fp, _morgan_fp(mol))), 4)
            row['tanimoto_to_parent'] = tan
            row['identical_to_parent'] = (canon == parent_canon)

        violations: list[str] = []
        if d['LargestSymmSSSRRingSize'] < 12:
            violations.append(f'MaxRing={d["LargestSymmSSSRRingSize"]}<12')
        if eff_mw_min is not None and mw < eff_mw_min:
            violations.append(f'MW={mw:.1f}<{eff_mw_min}')
        if eff_mw_max is not None and mw > eff_mw_max:
            violations.append(f'MW={mw:.1f}>{eff_mw_max}')
        if eff_clogp_min is not None and clogp < eff_clogp_min:
            violations.append(f'LogP={clogp:.2f}<{eff_clogp_min}')
        if eff_clogp_max is not None and clogp > eff_clogp_max:
            violations.append(f'LogP={clogp:.2f}>{eff_clogp_max}')
        if eff_tpsa_max is not None and tpsa > eff_tpsa_max:
            violations.append(f'TPSA={tpsa:.1f}>{eff_tpsa_max}')
        if duplicate_of is not None:
            violations.append(f'duplicate_of_{duplicate_of}')
        if row.get('identical_to_parent'):
            violations.append('identical_to_parent')
        if any(b is not None for b in (eff_mw_min, eff_mw_max, eff_clogp_min, eff_clogp_max, eff_tpsa_max)) or parent_fp is not None:
            row['passes_2d_bounds'] = (len(violations) == 0)
            if violations:
                row['violations'] = violations

        items.append(row)

    valid_items = [it for it in items if it.get('valid')]
    ranked = sorted(
        valid_items,
        key=lambda it: (
            -float(it['NMeFrac']),
            float(it['TPSA_per_MW']),
            int(it['AmideNH']),
            -float(it['NSubst']) / max(1, int(it['AmideN'])),
            int(it['index']),
        ),
    )
    ranked_summary = [
        {
            'rank': r_idx,
            'index': it['index'],
            'label': it['label'],
            'NMeFrac': it['NMeFrac'],
            'AmideNH': it['AmideNH'],
            'TPSA_per_MW': it['TPSA_per_MW'],
            'LogP': it['LogP'],
            'MW': it['MW'],
        }
        for r_idx, it in enumerate(ranked, start=1)
    ]

    body: dict[str, Any] = {
        'status': 'ok',
        'tool': 'batch_compute_cyclic_peptide_descriptors',
        'version': BATCH_VERSION,
        'rdkit_version': rdBase.rdkitVersion,
        'count': len(smiles_list),
        'valid_count': len(valid_items),
        'parent_canonical_smiles': parent_canon,
        'items': items,
        'ranked_by_2d_permeability_heuristics': ranked_summary,
        'note': (
            'Deterministic 2D RDKit batch descriptors sorted by higher NMeFrac, lower TPSA_per_MW, and fewer AmideNH. '
            'For close finalists (|delta NMeFrac| < 0.08 or chameleonic/stereochemical differences), run '
            'analyze_cyclic_peptide_3d_imhb on the top 2-3 finalists.'
        ),
    }
    body['evidence_id'] = 'calculation:sha256:' + hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    ).hexdigest()
    return body


def batch_descriptor_result_validator(result: Any, arguments: dict) -> bool:
    """Deterministically recheck the input-bound batch descriptor table."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        smiles_list = arguments.get('smiles_list')
        if not isinstance(smiles_list, list):
            return False
        expected = _calculate_batch(
            smiles_list=smiles_list,
            labels=arguments.get('labels'),
            parent_smiles=arguments.get('parent_smiles'),
            mw_min=arguments.get('mw_min'),
            mw_max=arguments.get('mw_max'),
            clogp_min=arguments.get('clogp_min'),
            clogp_max=arguments.get('clogp_max'),
            tpsa_max=arguments.get('tpsa_max'),
        )
        return parsed == expected
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name='batch_compute_cyclic_peptide_descriptors',
    description=(
        'Compute audited RDKit 2D cyclic-peptide descriptors for a batch of 1 to 16 SMILES in ONE call, '
        'returning compact per-candidate MW, LogP, TPSA, TPSA_per_MW, HBD/HBA, AmideNH, NMeFrac, MaxRing, '
        'optional Morgan Tanimoto to parent_smiles, optional MW/LogP/TPSA bound checks, and a ranked comparison table.'
    ),
    category='analysis',
    version=BATCH_VERSION,
    author='BioMA',
    args_schema=BatchCyclicPeptideDescriptorsInput,
    tags=['rdkit', 'cyclic-peptide', 'pampa', 'descriptor', '2d', 'batch', 'screening'],
    result_kind='calculation',
    result_validator=batch_descriptor_result_validator,
)
def batch_compute_cyclic_peptide_descriptors(
    smiles_list: list[str],
    labels: list[str] | None = None,
    parent_smiles: str = '',
    mw_min: float = 0.0,
    mw_max: float = 0.0,
    clogp_min: float = -99.0,
    clogp_max: float = 99.0,
    tpsa_max: float = 0.0,
    include_ranking: bool = True,
) -> str:
    del include_ranking
    try:
        out = _calculate_batch(
            smiles_list=smiles_list,
            labels=labels,
            parent_smiles=parent_smiles,
            mw_min=mw_min,
            mw_max=mw_max,
            clogp_min=clogp_min,
            clogp_max=clogp_max,
            tpsa_max=tpsa_max,
        )
        return json.dumps(out, ensure_ascii=False, sort_keys=True)
    except ImportError as exc:
        raise ToolError(
            'RDKit unavailable in this interpreter; use the pinned PepPilot runtime.',
            error_type='unavailable',
            retriable=False,
            backend='RDKit',
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type='invalid_input', retriable=False, backend='RDKit') from exc
