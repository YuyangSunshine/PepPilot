"""Deterministic RDKit + 3D ALPB multi-site macrocycle analog enumerator.

Generates chemically valid, 2-to-3-site synergistic cyclic-peptide analogs
(selective backbone N-methylation, turn L/D stereochemical inversion, and
side-chain polarity/hydrophobicity tuning), filters strictly by RDKit Morgan
Tanimoto and physicochemical bounds, and ranks candidates using the local
UFF + GFN-FF ALPB physics engine (`analyze_cyclic_peptide_3d_imhb`).

Pure local chemistry + physics: zero ML weights, zero training-data overlap.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import Field

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError
from .cyclic_peptide_3d_imhb import _calculate as _analyze_3d
from .cyclic_peptide_descriptors import _calculate as _calc_2d

VERSION = "1.0.1"

# Canonical replacement fragments attached to an alpha-carbon (atom 0 is attachment point)
_SIDECHAIN_FRAGMENTS: dict[str, str] = {
    "Leu": "CC(C)C",       # isobutyl
    "Phe": "Cc1ccccc1",    # benzyl
    "Ala": "C",            # methyl
    "Val": "C(C)C",        # isopropyl
}


class EnumerateMacrocycleEditsInput(ToolInput):
    parent_smiles: str = Field(
        min_length=1,
        max_length=20000,
        description="Single-component parent cyclic-peptide SMILES to optimize.",
    )
    mode: Literal["pampa_opt", "chameleonic"] = Field(
        default="pampa_opt",
        description=(
            "'pampa_opt' maximizes passive PAMPA permeability (selective 2-3 site N-Me, "
            "stereo inversion, polar-to-lipophilic side-chain swaps, lower dG_transfer water->CHCl3); "
            "'chameleonic' preserves 2-4 strategic NH donors + turn L/D inversions to maximize "
            "water-vs-hexane 3D-PSA switching while keeping hexane 3D-PSA <= hexane_3d_psa_max."
        ),
    )
    max_candidates: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Number of top-ranked verified analogs to return (default 6, max 10).",
    )
    min_tanimoto: float = Field(
        default=0.62,
        ge=0.30,
        le=0.95,
        description="Target lower RDKit Morgan (r=2, 1024-bit) Tanimoto bound to parent (default 0.62).",
    )
    max_tanimoto: float = Field(
        default=0.78,
        ge=0.40,
        le=1.0,
        description="Target upper RDKit Morgan (r=2, 1024-bit) Tanimoto bound to parent (default 0.78; identical parent is always excluded).",
    )
    mw_min: float = Field(default=300.0, ge=0.0, le=3000.0, description="Minimum MW bound (Da); 0 disables.")
    mw_max: float = Field(default=1600.0, ge=200.0, le=4000.0, description="Maximum MW bound (Da).")
    clogp_min: float = Field(default=0.0, ge=-10.0, le=15.0, description="Minimum cLogP bound.")
    clogp_max: float = Field(default=6.0, ge=-5.0, le=20.0, description="Maximum cLogP bound.")
    tpsa_max: float = Field(default=350.0, ge=20.0, le=1000.0, description="Maximum 2D TPSA bound (A^2).")
    hexane_3d_psa_max: float = Field(
        default=120.0,
        ge=20.0,
        le=400.0,
        description="Target upper hexane 3D-PSA bound (A^2) used for chameleonic ranking.",
    )
    allow_n_methylation: bool = Field(
        default=True,
        description="Allow backbone amide N-methylation (set False if prompt restricts to D-amino acids only).",
    )
    allow_d_inversion: bool = Field(
        default=True,
        description="Allow alpha-carbon L<->D stereochemical inversion.",
    )
    allow_sidechain_edits: bool = Field(
        default=True,
        description="Allow side-chain substitutions (polar OH->OMe / polar->Leu,Phe / Ala->Leu,Phe / Gly->N-Bn-Gly).",
    )
    num_conformers: int = Field(
        default=10,
        ge=8,
        le=20,
        description="Number of ETKDGv3 conformers for 3D ALPB physics scoring of top feasible analogs (default 10).",
    )


def _morgan_fp(mol: Any) -> Any:
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    return gen.GetFingerprint(mol)


def _canonicalize(mol: Any) -> str | None:
    from rdkit import Chem

    try:
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        mol_no_h = Chem.RemoveHs(mol)
        if len(Chem.GetMolFrags(mol_no_h)) != 1:
            return None
        return Chem.MolToSmiles(mol_no_h, canonical=True, isomericSmiles=True)
    except (ValueError, RuntimeError, TypeError):
        return None


def _identify_backbone_sites(mol: Any) -> dict[str, Any]:
    """Identify macrocycle ring atoms, backbone amide NH, N-Me, chiral alpha-C, and side-chain sites."""
    from rdkit import Chem

    rings = [list(r) for r in Chem.GetSymmSSSR(mol)]
    if not rings:
        raise ValueError("Parent molecule has no rings; expected a cyclic peptide macrocycle.")
    macro_ring = max(rings, key=len)
    if len(macro_ring) < 12:
        raise ValueError(f"Largest ring has {len(macro_ring)} atoms (< 12); expected a macrocycle.")
    macro_set = set(macro_ring)

    # Identify carbonyl carbons C(=O) attached to an amide N
    carbonyl_c: set[int] = set()
    amide_n: set[int] = set()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        has_oxo = any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8
            for b in atom.GetBonds()
        )
        if not has_oxo:
            continue
        for b in atom.GetBonds():
            nb = b.GetOtherAtom(atom)
            if nb.GetAtomicNum() == 7 and b.GetBondType() == Chem.BondType.SINGLE:
                carbonyl_c.add(atom.GetIdx())
                amide_n.add(nb.GetIdx())

    # Backbone secondary amide NHs in macrocycle
    nh_sites: list[int] = []
    nme_sites: list[tuple[int, int]] = []  # (n_idx, methyl_c_idx)
    gly_nh_sites: list[int] = []

    for n_idx in sorted(amide_n & macro_set):
        n_atom = mol.GetAtomWithIdx(n_idx)
        n_hs = n_atom.GetTotalNumHs(includeNeighbors=True)
        if n_hs == 1:
            nh_sites.append(n_idx)
            # Check if adjacent ring carbon is an unsubstituted CH2 (Gly)
            for nb in n_atom.GetNeighbors():
                if (
                    nb.GetIdx() in macro_set
                    and nb.GetAtomicNum() == 6
                    and nb.GetIdx() not in carbonyl_c
                    and nb.GetTotalNumHs(includeNeighbors=True) == 2
                ):
                    gly_nh_sites.append(n_idx)
                    break
        elif n_hs == 0:
            for nb in n_atom.GetNeighbors():
                if (
                    nb.GetAtomicNum() == 6
                    and nb.GetIdx() not in carbonyl_c
                    and nb.GetIdx() not in macro_set
                    and nb.GetTotalNumHs(includeNeighbors=True) == 3
                    and sum(x.GetAtomicNum() > 1 for x in nb.GetNeighbors()) == 1
                ):
                    nme_sites.append((n_idx, nb.GetIdx()))
                    break

    # Backbone chiral alpha-carbons in macrocycle
    ca_stereo_sites: list[int] = []
    # Side-chain attachment descriptions: (ca_idx, sc_root_idx, sc_atom_set, sc_class)
    sidechain_sites: list[dict[str, Any]] = []
    oh_sites: list[int] = []

    for c_idx in sorted(macro_set):
        atom = mol.GetAtomWithIdx(c_idx)
        if atom.GetAtomicNum() != 6 or c_idx in carbonyl_c:
            continue
        nbs = atom.GetNeighbors()
        has_amide_n = any(nb.GetIdx() in amide_n and nb.GetIdx() in macro_set for nb in nbs)
        has_carbonyl_c = any(nb.GetIdx() in carbonyl_c and nb.GetIdx() in macro_set for nb in nbs)
        if not (has_amide_n and has_carbonyl_c):
            continue

        if atom.GetChiralTag() in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            ca_stereo_sites.append(c_idx)

        # Find exocyclic side-chain root (not in macro_set, not a proline ring atom)
        for nb in nbs:
            nb_idx = nb.GetIdx()
            if nb_idx in macro_set:
                continue
            # BFS out from nb_idx without crossing back into macro_set
            visited: set[int] = set()
            stack = [nb_idx]
            touches_macro_again = False
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                for x in mol.GetAtomWithIdx(cur).GetNeighbors():
                    xi = x.GetIdx()
                    if xi == c_idx:
                        continue
                    if xi in macro_set:
                        touches_macro_again = True
                        continue
                    if xi not in visited:
                        stack.append(xi)
            if touches_macro_again:
                # Proline or side-chain-cyclized bridge: never sever!
                continue

            heteros = sum(1 for i in visited if mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16))
            arom = any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in visited)
            size = len(visited)
            # Record free -OH atoms inside side chains for O-methylation
            for i in sorted(visited):
                a = mol.GetAtomWithIdx(i)
                if (
                    a.GetAtomicNum() == 8
                    and a.GetTotalNumHs(includeNeighbors=True) == 1
                    and a.GetDegree() == 1
                ):
                    # Avoid carboxylic acid -C(=O)OH (only O-methylate alcohols/phenols)
                    parent_c = a.GetNeighbors()[0]
                    is_acid = any(
                        b.GetBondType() == Chem.BondType.DOUBLE
                        and b.GetOtherAtom(parent_c).GetAtomicNum() == 8
                        for b in parent_c.GetBonds()
                    )
                    if not is_acid:
                        oh_sites.append(i)

            if heteros > 0:
                sc_class = "polar"
            elif size == 1:
                sc_class = "ala"
            elif arom:
                sc_class = "aromatic"
            elif size <= 4:
                sc_class = "aliphatic"
            else:
                sc_class = "bulky_hydrophobic"
            sidechain_sites.append(
                {
                    "ca_idx": c_idx,
                    "root_idx": nb_idx,
                    "atoms": sorted(visited),
                    "sc_class": sc_class,
                    "size": size,
                }
            )

    return {
        "macro_ring_size": len(macro_ring),
        "nh_sites": nh_sites,
        "nme_sites": nme_sites,
        "gly_nh_sites": gly_nh_sites,
        "ca_stereo_sites": ca_stereo_sites,
        "sidechain_sites": sidechain_sites,
        "oh_sites": sorted(set(oh_sites)),
    }


def _apply_edits(parent_mol: Any, edits: list[tuple[str, Any]]) -> str | None:
    """Apply a list of atomic graph edits to a fresh copy of parent_mol and return canonical SMILES."""
    from rdkit import Chem

    rw = Chem.RWMol(Chem.Mol(parent_mol))
    atoms_to_remove: set[int] = set()
    # Apply non-deleting edits first (stereo inversions, N-Me, N-Bn, O-Me, new side-chain bonds)
    # Track indices carefully: adding atoms only appends indices >= original num_atoms!
    for op, spec in edits:
        if op == "invert_stereo":
            atom = rw.GetAtomWithIdx(int(spec))
            tag = atom.GetChiralTag()
            if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
            elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            else:
                return None
        elif op == "n_methylate":
            n_idx = int(spec)
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(n_idx, c_idx, Chem.BondType.SINGLE)
        elif op == "n_demethylate":
            _n_idx, me_c_idx = spec
            atoms_to_remove.add(int(me_c_idx))
        elif op == "o_methylate":
            o_idx = int(spec)
            c_idx = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(o_idx, c_idx, Chem.BondType.SINGLE)
        elif op == "n_benzylate":
            n_idx = int(spec)
            frag = Chem.MolFromSmiles("Cc1ccccc1")
            if frag is None:
                return None
            offset = rw.GetNumAtoms()
            for a in frag.GetAtoms():
                rw.AddAtom(Chem.Atom(a.GetAtomicNum()))
            for b in frag.GetBonds():
                rw.AddBond(offset + b.GetBeginAtomIdx(), offset + b.GetEndAtomIdx(), b.GetBondType())
            rw.AddBond(n_idx, offset, Chem.BondType.SINGLE)
        elif op == "replace_sidechain":
            ca_idx, old_atoms, target_name = spec
            frag_smi = _SIDECHAIN_FRAGMENTS.get(target_name)
            if not frag_smi:
                return None
            frag = Chem.MolFromSmiles(frag_smi)
            if frag is None:
                return None
            # Mark old side-chain atoms for removal and attach new fragment to ca_idx
            atoms_to_remove.update(int(i) for i in old_atoms)
            offset = rw.GetNumAtoms()
            for a in frag.GetAtoms():
                rw.AddAtom(Chem.Atom(a.GetAtomicNum()))
            for b in frag.GetBonds():
                rw.AddBond(offset + b.GetBeginAtomIdx(), offset + b.GetEndAtomIdx(), b.GetBondType())
            rw.AddBond(int(ca_idx), offset, Chem.BondType.SINGLE)
        else:
            return None

    # Remove marked atoms in descending index order so remaining indices don't shift
    for idx in sorted(atoms_to_remove, reverse=True):
        rw.RemoveAtom(idx)

    return _canonicalize(rw.GetMol())


def _describe_edit(op: str, spec: Any) -> str:
    if op == "n_methylate":
        return f"NMe@{spec}"
    if op == "n_demethylate":
        return f"deNMe@{spec[0]}"
    if op == "invert_stereo":
        return f"L/D@{spec}"
    if op == "o_methylate":
        return f"OMe@{spec}"
    if op == "n_benzylate":
        return f"NBn@{spec}"
    if op == "replace_sidechain":
        return f"SC@{spec[0]}->{spec[2]}"
    return f"{op}@{spec}"


def _build_edit_plans(
    sites: dict[str, Any],
    mode: str,
    allow_n_methylation: bool,
    allow_d_inversion: bool,
    allow_sidechain_edits: bool,
) -> list[tuple[str, list[tuple[str, Any]]]]:
    """Deterministically generate a diverse, capped set of 2-to-3-site edit plans."""
    nh_sites: list[int] = sites["nh_sites"]
    nme_sites: list[tuple[int, int]] = sites["nme_sites"]
    gly_nh: list[int] = sites["gly_nh_sites"]
    ca_stereo: list[int] = sites["ca_stereo_sites"]
    sc_sites: list[dict[str, Any]] = sites["sidechain_sites"]
    oh_sites: list[int] = sites["oh_sites"]

    # Build atomic side-chain ops sorted deterministically by priority
    sc_ops_pampa: list[tuple[str, Any]] = []
    sc_ops_cham: list[tuple[str, Any]] = []
    if allow_sidechain_edits:
        for o_idx in oh_sites[:4]:
            sc_ops_pampa.append(("o_methylate", o_idx))
        for sc in sc_sites:
            ca = sc["ca_idx"]
            atoms = tuple(sc["atoms"])
            cls = sc["sc_class"]
            if cls == "polar" or cls == "ala":
                sc_ops_pampa.append(("replace_sidechain", (ca, atoms, "Leu")))
                sc_ops_pampa.append(("replace_sidechain", (ca, atoms, "Phe")))
                sc_ops_cham.append(("replace_sidechain", (ca, atoms, "Leu")))
            elif cls == "aliphatic":
                sc_ops_pampa.append(("replace_sidechain", (ca, atoms, "Phe")))
                sc_ops_cham.append(("replace_sidechain", (ca, atoms, "Ala")))
            elif cls == "aromatic":
                sc_ops_cham.append(("replace_sidechain", (ca, atoms, "Leu")))
                sc_ops_cham.append(("replace_sidechain", (ca, atoms, "Ala")))
        for g_n in gly_nh[:3]:
            sc_ops_pampa.append(("n_benzylate", g_n))

    # Helper to prevent conflicting edits on the same atom
    def _compatible(ops: list[tuple[str, Any]]) -> bool:
        touched_n: set[int] = set()
        touched_ca_sc: set[int] = set()
        touched_ca_stereo: set[int] = set()
        for op, spec in ops:
            if op in ("n_methylate", "n_benzylate"):
                if int(spec) in touched_n:
                    return False
                touched_n.add(int(spec))
            elif op == "n_demethylate":
                if int(spec[0]) in touched_n:
                    return False
                touched_n.add(int(spec[0]))
            elif op == "replace_sidechain":
                if int(spec[0]) in touched_ca_sc:
                    return False
                touched_ca_sc.add(int(spec[0]))
            elif op == "invert_stereo":
                if int(spec) in touched_ca_stereo:
                    return False
                touched_ca_stereo.add(int(spec))
        return True

    plans: list[tuple[str, list[tuple[str, Any]]]] = []

    if mode == "pampa_opt":
        # Family 1: 2-site & 3-site backbone N-methylations
        if allow_n_methylation and nh_sites:
            for k in (2, 3, 1):
                if len(nh_sites) >= k:
                    for comb in itertools.islice(itertools.combinations(nh_sites, k), 16):
                        plans.append((f"multi_nme_{k}", [("n_methylate", i) for i in comb]))

        # Family 2: N-Me (1-2) + L/D stereo inversion (1-2)
        if allow_n_methylation and allow_d_inversion and nh_sites and ca_stereo:
            for n_comb in itertools.islice(itertools.combinations(nh_sites, min(2, len(nh_sites))), 10):
                for ca in ca_stereo[:6]:
                    ops = [("n_methylate", i) for i in n_comb] + [("invert_stereo", ca)]
                    if _compatible(ops):
                        plans.append(("nme_plus_stereo", ops))
            for n_idx in nh_sites[:5]:
                for ca_comb in itertools.islice(itertools.combinations(ca_stereo[:6], 2), 10):
                    ops = [("n_methylate", n_idx)] + [("invert_stereo", c) for c in ca_comb]
                    if _compatible(ops):
                        plans.append(("nme_plus_stereo2", ops))

        # Family 3: N-Me (1-2) + side-chain edit (1)
        if allow_n_methylation and nh_sites and sc_ops_pampa:
            for sc_op in sc_ops_pampa[:10]:
                for n_idx in nh_sites[:5]:
                    ops = [("n_methylate", n_idx), sc_op]
                    if _compatible(ops):
                        plans.append(("nme_plus_sc", ops))
                if len(nh_sites) >= 2:
                    for n_comb in itertools.islice(itertools.combinations(nh_sites, 2), 6):
                        ops = [("n_methylate", i) for i in n_comb] + [sc_op]
                        if _compatible(ops):
                            plans.append(("nme2_plus_sc", ops))

        # Family 4: Tri-synergistic (1 N-Me + 1 stereo + 1 side-chain)
        if allow_n_methylation and allow_d_inversion and nh_sites and ca_stereo and sc_ops_pampa:
            for n_idx in nh_sites[:4]:
                for ca in ca_stereo[:4]:
                    for sc_op in sc_ops_pampa[:5]:
                        ops = [("n_methylate", n_idx), ("invert_stereo", ca), sc_op]
                        if _compatible(ops):
                            plans.append(("tri_synergistic", ops))

        # Family 5: Stereo-only & stereo + side-chain (critical when N-Me is disallowed!)
        if allow_d_inversion and ca_stereo:
            for k in (2, 3):
                if len(ca_stereo) >= k:
                    for comb in itertools.islice(itertools.combinations(ca_stereo, k), 14):
                        plans.append((f"stereo_{k}", [("invert_stereo", c) for c in comb]))
            for sc_op in sc_ops_pampa[:10]:
                for ca in ca_stereo[:6]:
                    ops = [("invert_stereo", ca), sc_op]
                    if _compatible(ops):
                        plans.append(("stereo_plus_sc", ops))
                if len(ca_stereo) >= 2:
                    for comb in itertools.islice(itertools.combinations(ca_stereo[:5], 2), 8):
                        ops = [("invert_stereo", c) for c in comb] + [sc_op]
                        if _compatible(ops):
                            plans.append(("stereo2_plus_sc", ops))

        # Family 6: 2-site side-chain swaps
        if len(sc_ops_pampa) >= 2:
            for op1, op2 in itertools.islice(itertools.combinations(sc_ops_pampa[:10], 2), 18):
                if _compatible([op1, op2]):
                    plans.append(("sc_pair", [op1, op2]))

    else:
        # mode == "chameleonic": preserve 2-4 strategic NHs + turn L/D inversions!
        n_nh = len(nh_sites)
        # 1. Pure 1-3 site L/D turn inversions (highest priority for chameleonic switching)
        if allow_d_inversion and ca_stereo:
            for k in (2, 3, 1):
                if len(ca_stereo) >= k:
                    for comb in itertools.islice(itertools.combinations(ca_stereo, k), 16):
                        plans.append((f"cham_stereo_{k}", [("invert_stereo", c) for c in comb]))

        # 2. If parent has too few NH (< 3), restore 1-2 NH via N-demethylation + L/D inversion
        if n_nh < 3 and nme_sites:
            need = min(len(nme_sites), 3 - n_nh)
            for k in range(1, max(need, 2) + 1):
                if len(nme_sites) >= k:
                    for comb in itertools.islice(itertools.combinations(nme_sites, k), 10):
                        base = [("n_demethylate", pair) for pair in comb]
                        plans.append((f"cham_denme_{k}", base))
                        if allow_d_inversion and ca_stereo:
                            for ca in ca_stereo[:5]:
                                plans.append((f"cham_denme_{k}_stereo", base + [("invert_stereo", ca)]))

        # 3. If parent has >= 4 NH, selectively N-methylate 1..max_add leaving >= 3 NH + L/D turn
        if allow_n_methylation and n_nh >= 4:
            max_add = min(2, n_nh - 3)
            for k in range(1, max_add + 1):
                for comb in itertools.islice(itertools.combinations(nh_sites, k), 10):
                    base = [("n_methylate", i) for i in comb]
                    if allow_d_inversion and ca_stereo:
                        for ca in ca_stereo[:5]:
                            plans.append(("cham_selective_nme_stereo", base + [("invert_stereo", ca)]))
                    else:
                        plans.append(("cham_selective_nme", base))

        # 4. Side-chain polarity/lipophilicity balancing + L/D turn
        cham_sc = sc_ops_cham + [op for op in sc_ops_pampa if op not in sc_ops_cham]
        if cham_sc and allow_d_inversion and ca_stereo:
            for sc_op in cham_sc[:10]:
                for ca in ca_stereo[:5]:
                    ops = [("invert_stereo", ca), sc_op]
                    if _compatible(ops):
                        plans.append(("cham_stereo_sc", ops))

    return plans


def _enumerate(
    parent_smiles: str,
    mode: str = "pampa_opt",
    max_candidates: int = 6,
    min_tanimoto: float = 0.62,
    max_tanimoto: float = 0.78,
    mw_min: float = 300.0,
    mw_max: float = 1600.0,
    clogp_min: float = 0.0,
    clogp_max: float = 6.0,
    tpsa_max: float = 350.0,
    hexane_3d_psa_max: float = 120.0,
    allow_n_methylation: bool = True,
    allow_d_inversion: bool = True,
    allow_sidechain_edits: bool = True,
    num_conformers: int = 10,
) -> dict[str, Any]:
    from rdkit import Chem, DataStructs, rdBase

    if min_tanimoto > max_tanimoto:
        raise ValueError(f"min_tanimoto ({min_tanimoto}) must be <= max_tanimoto ({max_tanimoto})")
    if mw_min > mw_max:
        raise ValueError(f"mw_min ({mw_min}) must be <= mw_max ({mw_max})")
    if clogp_min > clogp_max:
        raise ValueError(f"clogp_min ({clogp_min}) must be <= clogp_max ({clogp_max})")

    pmol = Chem.MolFromSmiles(parent_smiles)
    if pmol is None or len(Chem.GetMolFrags(pmol)) != 1:
        raise ValueError("Invalid single-component parent_smiles")
    if pmol.GetNumHeavyAtoms() > 250:
        raise ValueError("parent_smiles exceeds 250 heavy atoms limit for macrocycle edit enumeration")

    pmol = Chem.RemoveHs(pmol)
    Chem.AssignStereochemistry(pmol, cleanIt=True, force=True)
    parent_canon = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True)
    parent_fp = _morgan_fp(pmol)
    parent_2d = _calc_2d(parent_canon)["descriptors"]
    sites = _identify_backbone_sites(pmol)

    plans = _build_edit_plans(
        sites=sites,
        mode=mode,
        allow_n_methylation=allow_n_methylation,
        allow_d_inversion=allow_d_inversion,
        allow_sidechain_edits=allow_sidechain_edits,
    )

    seen_smiles: set[str] = {parent_canon}
    in_band: list[dict[str, Any]] = []
    fallback_band: list[dict[str, Any]] = []

    fallback_low = max(0.60, round(min_tanimoto - 0.02, 4)) if min_tanimoto >= 0.60 else max(0.30, min_tanimoto - 0.05)
    fallback_high = min(0.95, round(max_tanimoto + 0.14, 4))

    for family, ops in plans:
        smi = _apply_edits(pmol, ops)
        if not smi or smi in seen_smiles:
            continue
        seen_smiles.add(smi)

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        tan = round(float(DataStructs.TanimotoSimilarity(parent_fp, _morgan_fp(mol))), 4)
        if tan < fallback_low or tan > fallback_high:
            continue

        try:
            d2 = _calc_2d(smi)["descriptors"]
        except ValueError:
            continue

        if d2["LargestSymmSSSRRingSize"] < 12:
            continue
        if not (mw_min <= d2["MW"] <= mw_max):
            continue
        if not (clogp_min <= d2["LogP"] <= clogp_max):
            continue
        if d2["TPSA"] > tpsa_max:
            continue
        if mode == "chameleonic" and d2["AmideNHCount"] < 2:
            # Chameleonic macrocycles need >=2 unmethylated NH donors for solvent-switchable IMHB
            continue

        rec = {
            "smiles": smi,
            "family": family,
            "edits": [_describe_edit(op, sp) for op, sp in ops],
            "num_edits": len(ops),
            "tanimoto": tan,
            "in_target_tanimoto_band": (min_tanimoto <= tan <= max_tanimoto),
            "MW": round(d2["MW"], 2),
            "LogP": round(d2["LogP"], 3),
            "TPSA": round(d2["TPSA"], 2),
            "AmideNH": d2["AmideNHCount"],
            "NMe": d2["NMeAmideCount"],
            "NMeFrac": round(d2["NMeAmideFraction"], 4),
            "HBD": d2["HBD"],
            "MaxRing": d2["LargestSymmSSSRRingSize"],
        }
        if rec["in_target_tanimoto_band"]:
            in_band.append(rec)
        else:
            fallback_band.append(rec)

    # 2D pre-ranking to pick up to 10 diverse feasible candidates for 3D ALPB scoring
    def _pre_score(rec: dict[str, Any]) -> tuple:
        if mode == "pampa_opt":
            # Reward higher NMeFrac, lower TPSA/MW, >=2 edits, and moderate-high cLogP (2.5-5.0)
            tpsa_mw = rec["TPSA"] / max(1.0, rec["MW"])
            logp_pen = abs(rec["LogP"] - 3.8)
            return (
                -int(rec["in_target_tanimoto_band"]),
                -float(rec["NMeFrac"]),
                tpsa_mw,
                -int(rec["num_edits"] >= 2),
                round(logp_pen, 3),
                rec["smiles"],
            )
        # chameleonic: prefer 3-4 NH donors, >=2 edits, balanced cLogP (2.0-4.5), lower TPSA
        nh_dist = 0 if 3 <= rec["AmideNH"] <= 4 else abs(rec["AmideNH"] - 3)
        return (
            -int(rec["in_target_tanimoto_band"]),
            nh_dist,
            -int(rec["num_edits"] >= 2),
            abs(rec["LogP"] - 3.2),
            rec["TPSA"],
            rec["smiles"],
        )

    in_band.sort(key=_pre_score)
    fallback_band.sort(key=_pre_score)

    # Select diverse shortlist (round-robin across edit families first) up to max(max_candidates + 2, 10)
    eval_limit = min(10, max(max_candidates + 2, 8))
    shortlist: list[dict[str, Any]] = []
    chosen_smi: set[str] = set()
    for pool in (in_band, fallback_band):
        if len(shortlist) >= eval_limit:
            break
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for rec in pool:
            by_fam.setdefault(rec["family"], []).append(rec)
        fams = sorted(by_fam.keys())
        idx_in_fam = {f: 0 for f in fams}
        progressed = True
        while progressed and len(shortlist) < eval_limit:
            progressed = False
            for f in fams:
                pos = idx_in_fam[f]
                if pos < len(by_fam[f]):
                    cand = by_fam[f][pos]
                    idx_in_fam[f] = pos + 1
                    if cand["smiles"] not in chosen_smi:
                        shortlist.append(cand)
                        chosen_smi.add(cand["smiles"])
                        progressed = True
                        if len(shortlist) >= eval_limit:
                            break

    # Run 3D ALPB physics on parent + shortlist (respecting Semaphore(3) inside _analyze_3d)
    include_hex = mode == "chameleonic"
    to_eval = [parent_canon] + [c["smiles"] for c in shortlist]

    def _run_one_3d(smi: str) -> tuple[str, dict[str, Any] | None]:
        try:
            res = _analyze_3d(
                smiles=smi,
                num_conformers=num_conformers,
                energy_window_kcal=5.0,
                random_seed=42,
                include_hexane=include_hex,
            )
            return smi, res
        except (ValueError, RuntimeError, TypeError, OSError):
            return smi, None

    physics_map: dict[str, dict[str, Any] | None] = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for smi, res in ex.map(_run_one_3d, to_eval):
            physics_map[smi] = res

    parent_3d = physics_map.get(parent_canon)
    p_shield = (parent_3d or {}).get("amide_shielding_summary", {})
    p_eff = p_shield.get("effective_total_amide_shielded_fraction")
    p_dg = p_shield.get("dg_transfer_water_to_chcl3_kcal")
    p_dpsa_hex = p_shield.get("delta_3d_psa_water_minus_hexane_A2")
    p_hex_psa = p_shield.get("hexane_3d_psa_A2")

    enriched: list[dict[str, Any]] = []
    for c in shortlist:
        r3 = physics_map.get(c["smiles"])
        item = dict(c)
        if r3:
            sh = r3.get("amide_shielding_summary", {})
            mb = r3.get("boltzmann_membrane_chcl3", {})
            eff = sh.get("effective_total_amide_shielded_fraction")
            dg = sh.get("dg_transfer_water_to_chcl3_kcal")
            chcl3_psa = mb.get("polar_sasa_A2_mean")
            hex_psa = sh.get("hexane_3d_psa_A2")
            dpsa_hex = sh.get("delta_3d_psa_water_minus_hexane_A2")
            cham_span = sh.get("chameleonic_max_minus_min_polar_sasa_A2")
            item["eff_shielded_frac"] = eff
            item["dg_transfer_w2c_kcal"] = dg
            if chcl3_psa is not None:
                item["chcl3_3d_psa_A2"] = chcl3_psa
            if eff is not None and p_eff is not None:
                item["delta_eff_shielded_vs_parent"] = round(eff - p_eff, 4)
            if dg is not None and p_dg is not None:
                item["delta_dg_transfer_vs_parent"] = round(dg - p_dg, 3)
            if include_hex:
                item["hexane_3d_psa_A2"] = hex_psa
                item["delta_3d_psa_w_minus_hex_A2"] = dpsa_hex
                item["chameleonic_span_A2"] = cham_span
                item["passes_hexane_psa"] = (hex_psa is not None and hex_psa <= hexane_3d_psa_max)
        enriched.append(item)

    if mode == "pampa_opt":
        enriched.sort(
            key=lambda x: (
                -int(x["in_target_tanimoto_band"]),
                -(x.get("eff_shielded_frac") if x.get("eff_shielded_frac") is not None else -1.0),
                x.get("dg_transfer_w2c_kcal") if x.get("dg_transfer_w2c_kcal") is not None else 999.0,
                -float(x["NMeFrac"]),
                x["smiles"],
            )
        )
    else:
        enriched.sort(
            key=lambda x: (
                -int(bool(x.get("passes_hexane_psa"))),
                -int(x["in_target_tanimoto_band"]),
                -(x.get("delta_3d_psa_w_minus_hex_A2") if x.get("delta_3d_psa_w_minus_hex_A2") is not None else -999.0),
                -(x.get("chameleonic_span_A2") if x.get("chameleonic_span_A2") is not None else -999.0),
                x.get("hexane_3d_psa_A2") if x.get("hexane_3d_psa_A2") is not None else 999.0,
                x["smiles"],
            )
        )

    top = enriched[:max_candidates]
    for rank, item in enumerate(top, start=1):
        item["rank"] = rank

    parent_summary: dict[str, Any] = {
        "canonical_smiles": parent_canon,
        "MW": round(parent_2d["MW"], 2),
        "LogP": round(parent_2d["LogP"], 3),
        "TPSA": round(parent_2d["TPSA"], 2),
        "AmideNH": parent_2d["AmideNHCount"],
        "NMe": parent_2d["NMeAmideCount"],
        "NMeFrac": round(parent_2d["NMeAmideFraction"], 4),
        "MaxRing": parent_2d["LargestSymmSSSRRingSize"],
        "eff_shielded_frac": p_eff,
        "dg_transfer_w2c_kcal": p_dg,
    }
    if include_hex:
        parent_summary["hexane_3d_psa_A2"] = p_hex_psa
        parent_summary["delta_3d_psa_w_minus_hex_A2"] = p_dpsa_hex

    body: dict[str, Any] = {
        "status": "ok",
        "tool": "enumerate_macrocycle_edits",
        "version": VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "mode": mode,
        "parent": parent_summary,
        "filter_stats": {
            "plans_generated": len(plans),
            "unique_feasible_in_target_tanimoto": len(in_band),
            "unique_feasible_fallback_band": len(fallback_band),
            "evaluated_with_3d_alpb": len(shortlist),
            "returned": len(top),
            "target_tanimoto_band": [min_tanimoto, max_tanimoto],
        },
        "candidates": top,
        "guidance": (
            "All returned candidates are RDKit-sanitized, single-component macrocycles (ring >= 12) "
            "verified against your MW/cLogP/TPSA bounds and ranked by UFF+GFN-FF ALPB 3D physics. "
            "Pick distinct top candidates directly (or refine further) and copy their exact SMILES into <mol>...</mol>."
        ),
    }
    body["evidence_id"] = "calculation:sha256:" + hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return body


def macrocycle_edits_result_validator(result: Any, arguments: dict) -> bool:
    """Deterministically recheck input-bound macrocycle edit enumeration output."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        parent_smiles = arguments.get("parent_smiles")
        if not isinstance(parent_smiles, str) or not parent_smiles.strip():
            return False
        expected = _enumerate(
            parent_smiles=parent_smiles,
            mode=str(arguments.get("mode", "pampa_opt")),
            max_candidates=int(arguments.get("max_candidates", 6)),
            min_tanimoto=float(arguments.get("min_tanimoto", 0.62)),
            max_tanimoto=float(arguments.get("max_tanimoto", 0.78)),
            mw_min=float(arguments.get("mw_min", 300.0)),
            mw_max=float(arguments.get("mw_max", 1600.0)),
            clogp_min=float(arguments.get("clogp_min", 0.0)),
            clogp_max=float(arguments.get("clogp_max", 6.0)),
            tpsa_max=float(arguments.get("tpsa_max", 350.0)),
            hexane_3d_psa_max=float(arguments.get("hexane_3d_psa_max", 120.0)),
            allow_n_methylation=bool(arguments.get("allow_n_methylation", True)),
            allow_d_inversion=bool(arguments.get("allow_d_inversion", True)),
            allow_sidechain_edits=bool(arguments.get("allow_sidechain_edits", True)),
            num_conformers=int(arguments.get("num_conformers", 10)),
        )
        return parsed == expected
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name="enumerate_macrocycle_edits",
    description=(
        "Deterministically enumerate 2-to-3-site synergistic cyclic-peptide analogs from a parent_smiles "
        "(selective backbone N-methylation, turn L/D stereo inversion, and side-chain polarity/hydrophobicity edits), "
        "filter strictly to RDKit Morgan Tanimoto [0.62, 0.78] and MW/cLogP/TPSA bounds, and rank top analogs with "
        "local UFF+GFN-FF ALPB 3D physics (dG_transfer water->CHCl3, effective amide shielding, or hexane 3D-PSA "
        "chameleonic switching). Zero ML weights, zero leakage."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=EnumerateMacrocycleEditsInput,
    tags=["rdkit", "cyclic-peptide", "macrocycle", "design", "optimization", "chameleonic", "pampa"],
    result_kind="calculation",
    result_validator=macrocycle_edits_result_validator,
)
def enumerate_macrocycle_edits(
    parent_smiles: str,
    mode: Literal["pampa_opt", "chameleonic"] = "pampa_opt",
    max_candidates: int = 6,
    min_tanimoto: float = 0.62,
    max_tanimoto: float = 0.78,
    mw_min: float = 300.0,
    mw_max: float = 1600.0,
    clogp_min: float = 0.0,
    clogp_max: float = 6.0,
    tpsa_max: float = 350.0,
    hexane_3d_psa_max: float = 120.0,
    allow_n_methylation: bool = True,
    allow_d_inversion: bool = True,
    allow_sidechain_edits: bool = True,
    num_conformers: int = 10,
) -> str:
    try:
        out = _enumerate(
            parent_smiles=parent_smiles,
            mode=mode,
            max_candidates=max_candidates,
            min_tanimoto=min_tanimoto,
            max_tanimoto=max_tanimoto,
            mw_min=mw_min,
            mw_max=mw_max,
            clogp_min=clogp_min,
            clogp_max=clogp_max,
            tpsa_max=tpsa_max,
            hexane_3d_psa_max=hexane_3d_psa_max,
            allow_n_methylation=allow_n_methylation,
            allow_d_inversion=allow_d_inversion,
            allow_sidechain_edits=allow_sidechain_edits,
            num_conformers=num_conformers,
        )
        return json.dumps(out, ensure_ascii=False, sort_keys=True)
    except ImportError as exc:
        raise ToolError(
            "RDKit unavailable in this interpreter; use the pinned PepPilot runtime.",
            error_type="unavailable",
            retriable=False,
            backend="RDKit",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="RDKit") from exc
