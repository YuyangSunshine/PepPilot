"""GI (SGF/SIF) & serum proteolytic cleavage and chemical degradation kinetics engine.

Implements Open Research Track #13 (Issue #25) as a deterministic, pure-stdlib CPU
chemistry module accepting PepPilot BILN, HELM v2, or canonical peptide sequences.
Optional RDKit atomistic verification (`verify_rdkit=True`) is imported lazily via
`peppilot.chemistry.notation.parse_notation` so minimal no-RDKit wheel installs and
skill `--describe` calls remain completely dependency-free.

Epistemic boundary:
- Proteolytic hazard rates, stability indices (`[0, 1]`), and indicative half-life tiers
  are sequence- and topology-grounded mechanistic risk estimates, NEVER experimental
  pharmacokinetic or USP-SGF/SIF measurements.
- Reference chemical degradation half-lives (e.g. Asn deamidation, Asp aspartimide)
  reflect unconstrained model-peptide benchmarks at pH 7.4, 37 C and do not account for
  tertiary 3D folding, formulation excipients, or solid-phase reaction conditions.
- In vivo blood/plasma half-life is also affected by renal glomerular filtration,
  plasma protein binding, receptor-mediated clearance, and protease inhibition loops
  (e.g., SFTI-1) not modeled by local cleavage susceptibility alone.

Primary literature sources:
- Schechter, I. & Berger, A. (1967) Biochem. Biophys. Res. Commun. 27(2):157-162
  (protease subsite nomenclature P4-P3').
- Keil, B. (1992) Specificity of Proteolysis (Springer-Verlag) & Gasteiger, E. et al.
  (2005) ExPASy PeptideCutter, The Proteomics Protocols Handbook, pp. 571-607,
  DOI: 10.1385/1-59259-890-0:571 (pepsin, trypsin, chymotrypsin, elastase rules).
- Hamuro, Y. et al. (2008) Rapid Commun. Mass Spectrom. 22(7):1041-1046,
  DOI: 10.1002/rcm.3467 (pepsin P1/P1' specificity and Pro/basic blocking).
- Rodriguez, J. et al. (2008) J. Proteome Res. 7(1):300-305,
  DOI: 10.1021/pr0705035 (empirical trypsin Keil-rule exceptions & acidic slowdown).
- Bode, W., Meyer, E., & Powers, J. C. (1989) Biochemistry 28(5):1951-1963,
  DOI: 10.1021/bi00431a001 (pancreatic and leukocyte elastase substrate specificity).
- Mentlein, R. (1999) Regul. Pept. 85(1):9-24,
  DOI: 10.1016/S0167-0115(99)00089-0 (DPP-4 N-terminal Xaa-Pro/Ala cleavage).
- Werle, M. & Bernkop-Schnurch, A. (2006) Amino Acids 30(4):351-367,
  DOI: 10.1007/s00726-005-0289-3 (exopeptidase capping and proteolytic shielding).
- Bottger, R. et al. (2017) PLoS ONE 12(6):e0178943,
  DOI: 10.1371/journal.pone.0178943 (blood/serum proteolysis, Orn & D-Arg shielding).
- Nielsen, D. S. et al. (2017) Chem. Rev. 117(12):8094-8128,
  DOI: 10.1021/acs.chemrev.6b00838 (oral cyclic peptide GI stability principles).
- Kremsmayr, T. et al. (2022) J. Med. Chem. 65(8):6191-6206,
  DOI: 10.1021/acs.jmedchem.2c00094 (USP-SGF/SIF half-lives & local shielding strategies).
- Geiger, T. & Clarke, S. (1987) J. Biol. Chem. 262(2):785-794,
  DOI: 10.1016/S0021-9258(19)75855-4 (Asn-Gly t1/2=1.4 d; Asp-Gly 34x slower).
- Stephenson, R. C. & Clarke, S. (1989) J. Biol. Chem. 264(11):6164-6170,
  DOI: 10.1016/S0021-9258(18)83327-0 (Asn/Asp-Gly/Ser/Ala succinimide kinetics).
- Robinson, N. E. & Robinson, A. B. (2001) PNAS 98(3):944-949 & 98(22):12409-12413,
  DOI: 10.1073/pnas.98.3.944 (sequence-dependent pentapeptide deamidation clocks).
- Subiros-Funosas, R. et al. (2011) Tetrahedron 67(45):8595-8606,
  DOI: 10.1016/j.tet.2011.08.046 (SPPS aspartimide risk and N-alkylation blocking).
- Gisin, B. F. & Merrifield, R. B. (1972) J. Am. Chem. Soc. 94(9):3102-3106 &
  Capasso, S., Vergara, A., & Mazzarella, L. (1998) J. Am. Chem. Soc. 120(9):1990-1995,
  DOI: 10.1021/ja972051a (diketopiperazine formation).
- Manning, M. C. et al. (2010) Pharm. Res. 27(4):544-575,
  DOI: 10.1007/s11095-009-0045-6 (Met/Cys/Trp oxidation and pyroglutamate kinetics).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .notation import (
    BETA_AA_MONOMERS,
    PEPTOID_MONOMERS,
    STAPLE_OLEFIN_MONOMERS,
    CompiledPeptide,
    MonomerToken,
    parse_notation,
)

VALID_COMPARTMENTS: tuple[str, ...] = ("sgf", "sif", "serum")
MAX_PEPTIDE_LENGTH = 500
_CA_DISUBSTITUTED_CODES: frozenset[str] = frozenset({"Aib"}) | STAPLE_OLEFIN_MONOMERS
_PROLINE_LIKE_CODES: frozenset[str] = frozenset({"Hyp"})
_TRYPSIN_RESISTANT_BASIC: frozenset[str] = frozenset({"Orn", "Dab"})
_AROMATIC_ANALOG_CODES: frozenset[str] = frozenset({"Cha", "Nal"})

# Compartment enzyme weighting calibrated to USP-SGF (pepsin pH 1.2),
# USP-SIF (pancreatin: trypsin, chymotrypsin, elastase, carboxypeptidases pH 6.8),
# and human serum/plasma (exopeptidases, DPP-4, diluted serine endopeptidases).
# Sources: Kremsmayr et al. (2022) J. Med. Chem. 65:6191-6206;
# Bottger et al. (2017) PLoS ONE 12:e0178943; Mentlein (1999) Regul. Pept. 85:9-24.
COMPARTMENT_ENZYME_WEIGHTS: dict[str, dict[str, float]] = {
    "sgf": {
        "pepsin": 1.00,
    },
    "sif": {
        "trypsin": 1.00,
        "chymotrypsin": 0.90,
        "elastase": 0.35,
        "aminopeptidase": 0.40,
        "carboxypeptidase": 0.65,
    },
    "serum": {
        "aminopeptidase": 0.55,
        "carboxypeptidase": 0.55,
        "dpp4": 0.85,
        "serum_trypsin_like": 0.55,
        "serum_chymotrypsin_like": 0.35,
        "serum_elastase_like": 0.20,
    },
}

# Exponential hazard decay constants alpha_c for dimensionless stability index
# S_c = exp(-alpha_c * Lambda_c) in [0, 1].
# Chosen so a single unshielded canonical scissile bond (Lambda ~ 0.6-1.0) shifts
# S_c below ~0.55 (labile), whereas well-shielded scaffolds (Lambda <= 0.15) remain >= 0.85.
COMPARTMENT_HAZARD_ALPHA: dict[str, float] = {
    "sgf": 1.05,
    "sif": 0.90,
    "serum": 0.55,
}

# Reference unconstrained Asn-Xaa deamidation half-lives in days at pH 7.4, 37 C.
# Sources: Geiger & Clarke (1987) J. Biol. Chem. 262:785-794 (Asn-Gly 1.4 d, Asn-Leu ~56 d);
# Stephenson & Clarke (1989) J. Biol. Chem. 264:6164-6170 (Asn-Ser 8.0 d, Asn-Ala 20.2 d);
# Robinson & Robinson (2001) PNAS 98:944-949 & 98:12409-12413 (pentapeptide clocks).
ASN_DEAMIDATION_REF_T12_DAYS: dict[str, float] = {
    "G": 1.4,
    "S": 8.0,
    "H": 10.0,
    "A": 20.2,
    "D": 28.0,
    "N": 30.0,
    "T": 35.0,
    "C": 32.0,
    "K": 38.0,
    "R": 40.0,
    "E": 45.0,
    "Q": 45.0,
    "M": 48.0,
    "F": 60.0,
    "Y": 65.0,
    "W": 75.0,
    "L": 60.0,
    "I": 200.0,
    "V": 200.0,
}

# Reference unconstrained Asp-Xaa succinimide/aspartimide aqueous half-lives (days, pH 7.4, 37 C)
# and Fmoc-SPPS piperidine risk tiers.
# Sources: Stephenson & Clarke (1989) J. Biol. Chem. 264:6164-6170 (Val-Tyr-Pro-Asp-X-Ala:
# Asp-Gly ~41 d, Asp-Ser 168 d, Asp-Ala 266 d; Asp 13.1-35.6x slower than Asn);
# Geiger & Clarke (1987) (Asp-Gly ~34x slower than Asn-Gly 1.4 d);
# Subiros-Funosas et al. (2011) Tetrahedron 67:8595-8606 (SPPS aspartimide risk ranking).
ASP_ASPARTIMIDE_REF: dict[str, tuple[float, str, str]] = {
    # next_aa: (aqueous_ref_t12_days, aqueous_severity, spps_risk)
    "G": (41.0, "critical", "critical"),
    "S": (168.0, "high", "high"),
    "N": (140.0, "high", "high"),
    "C": (160.0, "high", "high"),
    "R": (180.0, "moderate", "high"),
    "T": (200.0, "moderate", "high"),
    "H": (190.0, "moderate", "moderate"),
    "A": (266.0, "moderate", "moderate"),
    "D": (250.0, "moderate", "moderate"),
    "E": (280.0, "low", "moderate"),
    "Q": (280.0, "low", "moderate"),
    "K": (290.0, "low", "low"),
    "M": (300.0, "low", "low"),
    "F": (450.0, "low", "low"),
    "Y": (450.0, "low", "low"),
    "W": (500.0, "low", "low"),
    "L": (600.0, "low", "low"),
    "I": (900.0, "low", "low"),
    "V": (900.0, "low", "low"),
}


@dataclass(frozen=True)
class TopologySummary:
    """Extracted covalent ring, anchor, and terminal accessibility metadata."""

    is_head_to_tail: bool
    free_n_terminus: bool
    free_c_terminus: bool
    bridges: tuple[tuple[int, int, str], ...]
    anchor_residues: frozenset[int]
    bridged_cys_indices: frozenset[int]
    bridged_met_indices: frozenset[int]
    disulfide_pairs: tuple[tuple[int, int], ...]
    redox_stable_bridges: tuple[str, ...]


def _parse_pep_res_index(atom_spec: Any) -> int | None:
    if not isinstance(atom_spec, str):
        return None
    m = re.match(r"^PEP:(\d+):", atom_spec)
    return int(m.group(1)) if m else None


def extract_topology_summary(compiled: CompiledPeptide) -> TopologySummary:
    """Extract covalent loops, anchor residues, and bridged Cys/Met indices from `CompiledPeptide`."""
    conns = compiled.chemical_spec.get("connections", [])
    is_h2t = compiled.topology_class == "head_to_tail_cyclic"
    bridges: list[tuple[int, int, str]] = []
    anchors: set[int] = set()
    bridged_cys: set[int] = set()
    bridged_met: set[int] = set()
    disulfide_pairs: list[tuple[int, int]] = []
    redox_stable: list[str] = []
    component_arms: dict[str, list[int]] = defaultdict(list)

    for conn in conns:
        cid = str(conn.get("connection_id", ""))
        if cid.startswith("head_to_tail"):
            is_h2t = True
            continue
        if "component_id" in conn and "peptide_residue" in conn:
            comp_id = str(conn["component_id"])
            res_idx = int(conn["peptide_residue"])
            atom_name = str(conn.get("peptide_atom", "")).upper()
            anchors.add(res_idx)
            component_arms[comp_id].append(res_idx)
            if atom_name == "SG":
                bridged_cys.add(res_idx)
            elif atom_name == "SD":
                bridged_met.add(res_idx)
            if comp_id not in redox_stable:
                redox_stable.append(comp_id)
            continue

        a1 = conn.get("atom1", "")
        a2 = conn.get("atom2", "")
        r1 = _parse_pep_res_index(a1)
        r2 = _parse_pep_res_index(a2)

        if cid.startswith("disulfide") and r1 is not None and r2 is not None:
            lo, hi = min(r1, r2), max(r1, r2)
            bridges.append((lo, hi, "disulfide"))
            disulfide_pairs.append((lo, hi))
            anchors.update((lo, hi))
            bridged_cys.update((lo, hi))
        elif cid.startswith("n_chloroacetyl_thioether") and r2 is not None:
            lo, hi = 1, r2
            bridges.append((lo, hi, "thioether"))
            anchors.update((lo, hi))
            bridged_cys.add(r2)
            if "thioether" not in redox_stable:
                redox_stable.append("thioether")
        elif cid.startswith("rcm_olefin") and r1 is not None and r2 is not None:
            lo, hi = min(r1, r2), max(r1, r2)
            bridges.append((lo, hi, "rcm_olefin"))
            anchors.update((lo, hi))
            if "rcm_olefin" not in redox_stable:
                redox_stable.append("rcm_olefin")
        elif r1 is not None and r2 is not None and r1 != r2:
            lo, hi = min(r1, r2), max(r1, r2)
            kind = cid.split("_")[0] or "bridge"
            bridges.append((lo, hi, kind))
            anchors.update((lo, hi))
            if ":SG" in str(a1):
                bridged_cys.add(r1)
            if ":SG" in str(a2):
                bridged_cys.add(r2)

    for comp_id, res_list in sorted(component_arms.items()):
        uniq = sorted(set(res_list))
        for k in range(len(uniq) - 1):
            bridges.append((uniq[k], uniq[k + 1], comp_id))

    free_n = (not is_h2t) and compiled.n_terminus == "free"
    free_c = (not is_h2t) and compiled.c_terminus == "free"
    return TopologySummary(
        is_head_to_tail=is_h2t,
        free_n_terminus=free_n,
        free_c_terminus=free_c,
        bridges=tuple(bridges),
        anchor_residues=frozenset(anchors),
        bridged_cys_indices=frozenset(bridged_cys),
        bridged_met_indices=frozenset(bridged_met),
        disulfide_pairs=tuple(disulfide_pairs),
        redox_stable_bridges=tuple(redox_stable),
    )


def _is_proline_like(m: MonomerToken | None) -> bool:
    if m is None:
        return False
    return m.base_aa == "P" or (m.nnaa_code in _PROLINE_LIKE_CODES)


def _is_n_alkylated(m: MonomerToken | None) -> bool:
    if m is None:
        return False
    return bool(m.n_methyl) or (m.nnaa_code in PEPTOID_MONOMERS)


def _is_beta_aa(m: MonomerToken | None) -> bool:
    if m is None:
        return False
    return m.nnaa_code in BETA_AA_MONOMERS


def _is_ca_disubstituted(m: MonomerToken | None) -> bool:
    if m is None:
        return False
    return m.nnaa_code in _CA_DISUBSTITUTED_CODES


def _get_subsite(
    monomers: Sequence[MonomerToken],
    bond_idx: int,
    offset: int,
    is_head_to_tail: bool,
) -> MonomerToken | None:
    """Return Schechter-Berger subsite relative to bond `(bond_idx, bond_idx+1)` (0-based).

    offset=0 -> P1, offset=1 -> P1', offset=-1 -> P2, offset=-2 -> P3, offset=-3 -> P4, offset=2 -> P2'.
    """
    n = len(monomers)
    pos = bond_idx + offset
    if is_head_to_tail:
        return monomers[pos % n]
    if 0 <= pos < n:
        return monomers[pos]
    return None


def _bond_ring_enclosure(
    bond_p1_1based: int,
    bond_p1p_1based: int,
    length: int,
    topo: TopologySummary,
) -> tuple[int | None, int]:
    """Return `(smallest_enclosing_loop_span, enclosing_bridge_count)` for a backbone bond."""
    spans: list[int] = []
    if topo.is_head_to_tail:
        spans.append(length)
    # Normal sequential bond (k, k+1)
    if bond_p1p_1based == bond_p1_1based + 1:
        k = bond_p1_1based
        for lo, hi, _kind in topo.bridges:
            if lo <= k < hi:
                spans.append(hi - lo + 1)
    if not spans:
        return None, 0
    return min(spans), len(spans)


def _steric_shielding_multiplier(
    p2: MonomerToken | None,
    p1: MonomerToken,
    p1p: MonomerToken,
    p2p: MonomerToken | None,
    *,
    enclosing_loop_size: int | None,
    enclosing_bridge_count: int,
    topo: TopologySummary,
    enzyme: str,
) -> tuple[float, list[str]]:
    """Compute local steric and topological shielding factor in `(0, 1]` for a scissile bond.

    Citations:
    - Kremsmayr et al. (2022) J. Med. Chem. 65(8):6191-6206 (DOI: 10.1021/acs.jmedchem.2c00094):
      Demonstrated that C-alpha methylation (4.4 h), beta3-homo substitution (3.6 h),
      N-alpha methylation at P1' (2.9 h), and D-AA inversion (2.8 h to >24 h) shield
      scissile bonds 20-35x in USP-SIF, while backbone cyclization alone fails to prevent
      cleavage of exposed internal sites (`c(OT)` t1/2 = 7 min; `RTD-1` t1/2 = 3 min).
    - Nielsen et al. (2017) Chem. Rev. 117(12):8094-8128 (DOI: 10.1021/acs.chemrev.6b00838):
      Conformational shielding in tight macrocycles and N-methylated cyclic scaffolds.
    """
    factor = 1.0
    notes: list[str] = []

    # 1. D-enantiomer stereoinversion at P1 / P1' and flanking P2 / P2'
    if p1.stereo == "D":
        factor *= 0.05
        notes.append(f"d_aa_at_P1({p1.raw})")
    if p1p.stereo == "D":
        factor *= 0.05
        notes.append(f"d_aa_at_P1'({p1p.raw})")
    if p2 is not None and p2.stereo == "D":
        factor *= 0.65
        notes.append(f"d_aa_at_P2({p2.raw})")
    if p2p is not None and p2p.stereo == "D":
        factor *= 0.65
        notes.append(f"d_aa_at_P2'({p2p.raw})")

    # 2. Backbone N-methylation / peptoid N-alkylation (removes scissile NH at P1')
    if _is_n_alkylated(p1p):
        factor *= 0.05
        notes.append(f"n_methyl_or_peptoid_at_P1'({p1p.raw})")
    if _is_n_alkylated(p1):
        factor *= 0.45
        notes.append(f"n_methyl_or_peptoid_at_P1({p1.raw})")
    if _is_n_alkylated(p2p):
        factor *= 0.75
        notes.append(f"n_methyl_or_peptoid_at_P2'({p2p.raw})")

    # 3. C-alpha disubstituted residues (Aib, RCM olefin anchors S5/R5/R8/S8)
    if _is_ca_disubstituted(p1):
        factor *= 0.06
        notes.append(f"ca_disubstituted_at_P1({p1.raw})")
    if _is_ca_disubstituted(p1p):
        factor *= 0.06
        notes.append(f"ca_disubstituted_at_P1'({p1p.raw})")
    if _is_ca_disubstituted(p2):
        factor *= 0.70
        notes.append(f"ca_disubstituted_at_P2({p2.raw})")
    if _is_ca_disubstituted(p2p):
        factor *= 0.70
        notes.append(f"ca_disubstituted_at_P2'({p2p.raw})")

    # 4. Beta-amino acid backbone elongation (extra methylene shifts amide geometry)
    if _is_beta_aa(p1):
        factor *= 0.08
        notes.append(f"beta_aa_at_P1({p1.raw})")
    if _is_beta_aa(p1p):
        factor *= 0.08
        notes.append(f"beta_aa_at_P1'({p1p.raw})")
    if _is_beta_aa(p2):
        factor *= 0.75
        notes.append(f"beta_aa_at_P2({p2.raw})")
    if _is_beta_aa(p2p):
        factor *= 0.75
        notes.append(f"beta_aa_at_P2'({p2p.raw})")

    # 5. Direct covalent bridge / crosslink anchor steric hindrance
    if p1.index in topo.anchor_residues:
        factor *= 0.35
        notes.append(f"crosslink_anchor_at_P1({p1.index})")
    if p1p.index in topo.anchor_residues:
        factor *= 0.35
        notes.append(f"crosslink_anchor_at_P1'({p1p.index})")

    # 6. Macrocycle / disulfide / staple loop conformational restriction (intra-ring only)
    if enclosing_loop_size is not None and enzyme not in {"aminopeptidase", "carboxypeptidase", "dpp4"}:
        if enclosing_loop_size <= 6:
            # Pepsin's extended 7-subsite cleft (P4-P3') is strongly excluded from <=6-aa
            # disulfide/macrocycle rings (e.g. OT, VP, octreotide SGF t1/2 > 24 h; Kremsmayr 2022).
            loop_f = 0.15 if enzyme == "pepsin" else 0.35
            factor *= loop_f
            notes.append(f"tight_ring_loop(span={enclosing_loop_size})")
        elif enclosing_loop_size <= 10:
            loop_f = 0.55 if enzyme == "pepsin" else 0.65
            factor *= loop_f
            notes.append(f"medium_ring_loop(span={enclosing_loop_size})")
        else:
            factor *= 0.85
            notes.append(f"large_ring_loop(span={enclosing_loop_size})")

        if enclosing_bridge_count >= 2:
            # Conservative multi-bridge stiffening (does NOT claim immunity for exposed Arg loops)
            multi_f = max(0.35, 0.75 ** (enclosing_bridge_count - 1))
            factor *= multi_f
            notes.append(f"multi_bridge_constraint(n={enclosing_bridge_count})")

    return max(0.005, round(factor, 6)), notes


def _score_pepsin_bond(
    p4: MonomerToken | None,
    p3: MonomerToken | None,
    p2: MonomerToken | None,
    p1: MonomerToken,
    p1p: MonomerToken,
    p2p: MonomerToken | None,
    *,
    sgf_ph: float,
) -> tuple[float, float, list[str]]:
    """Evaluate pepsin cleavage specificity and Keil (1992) / Hamuro (2008) rules.

    Citations:
    - Keil (1992) Specificity of Proteolysis & ExPASy PeptideCutter (Gasteiger et al. 2005):
      At pH 1.3, prefers F/L in P1 or P1'; at pH >= 2, broadens to F/L/W/Y.
      Inhibited by H/K/R at P3, R at P1, and P at P2, P1, P1', or P2'; enhanced by P at P3/P4.
    - Hamuro et al. (2008) Rapid Commun. Mass Spectrom. 22:1041-1046:
      Paired hydrophobic/aromatic P1-P1' (e.g., F-F, F-W in somatostatin) cleave fastest.
    """
    notes: list[str] = []
    aa1, aa1p = p1.base_aa, p1p.base_aa
    primary = {"F", "L"}
    aromatic_ext = {"F", "L", "W", "Y"}
    p1_arom = aa1 in aromatic_ext or (p1.nnaa_code in _AROMATIC_ANALOG_CODES)
    p1p_arom = aa1p in aromatic_ext or (p1p.nnaa_code in _AROMATIC_ANALOG_CODES)

    if sgf_ph <= 1.5:
        if (aa1 in primary or p1.nnaa_code in _AROMATIC_ANALOG_CODES) and p1p_arom:
            k_base = 1.00
        elif p1_arom and (aa1p in primary or p1p.nnaa_code in _AROMATIC_ANALOG_CODES):
            k_base = 0.90
        elif aa1 in primary:
            k_base = 0.65
        elif aa1p in primary:
            k_base = 0.45
        elif aa1 in {"W", "Y"} and aa1p in {"W", "Y"}:
            k_base = 0.55
        elif aa1 in {"W", "Y"} or aa1p in {"W", "Y"}:
            k_base = 0.25
        else:
            return 0.0, 1.0, notes
    else:
        if p1_arom and p1p_arom:
            k_base = 1.00
        elif p1_arom:
            k_base = 0.70
        elif p1p_arom:
            k_base = 0.55
        elif aa1 in {"M", "E"} or aa1p in {"M", "E"}:
            k_base = 0.20
        else:
            return 0.0, 1.0, notes

    keil = 1.0
    if p3 is not None and p3.base_aa in {"H", "K", "R"}:
        keil *= 0.05
        notes.append(f"keil_pepsin_basic_P3({p3.base_aa})")
    if aa1 == "R":
        keil *= 0.02
        notes.append("keil_pepsin_Arg_P1")
    if _is_proline_like(p2):
        keil *= 0.05
        notes.append("keil_pepsin_Pro_P2")
    if _is_proline_like(p1) or _is_proline_like(p1p):
        keil *= 0.05
        notes.append("hamuro_pepsin_Pro_P1_or_P1'")
    if _is_proline_like(p2p):
        keil *= 0.05
        notes.append("keil_pepsin_Pro_P2'")
    if _is_proline_like(p3) or _is_proline_like(p4):
        keil *= 1.15
        notes.append("keil_pepsin_Pro_P3_P4_enhancement")
    return k_base, keil, notes


def _score_trypsin_bond(
    p2: MonomerToken | None,
    p1: MonomerToken,
    p1p: MonomerToken,
    *,
    serum_mode: bool = False,
) -> tuple[float, float, list[str]]:
    """Evaluate trypsin / serum trypsin-like cleavage specificity and Keil (1992) exceptions.

    Citations:
    - Keil (1992) & Gasteiger et al. (2005) ExPASy PeptideCutter:
      Cleaves C-terminal to K/R; blocked by P at P1' except W-K-P and M-R-P;
      attenuated at (C/D,K,D), (C,K,H/Y), (C,R,K), (R,R,H/R).
    - Rodriguez et al. (2008) J. Proteome Res. 7:300-305 (Arg > Lys; acidic neighborhood attenuation).
    - Bottger et al. (2017) PLoS ONE 12:e0178943 (Orn/Dab resist trypsin; dibasic RR/KR/RK/KK labile in serum).
    """
    notes: list[str] = []
    if p1.nnaa_code in _TRYPSIN_RESISTANT_BASIC:
        k_base = 0.15
        notes.append(f"shortened_basic_sidechain({p1.nnaa_code})")
    elif p1.base_aa == "R":
        k_base = 1.00
    elif p1.base_aa == "K":
        k_base = 0.85
    else:
        return 0.0, 1.0, notes

    keil = 1.0
    p2_aa = p2.base_aa if p2 is not None else None
    p1_aa, p1p_aa = p1.base_aa, p1p.base_aa

    if _is_proline_like(p1p):
        if (p2_aa == "W" and p1_aa == "K") or (p2_aa == "M" and p1_aa == "R"):
            keil *= 0.25
            notes.append(f"keil_trypsin_proline_exception({p2_aa}{p1_aa}P)")
        else:
            keil *= 0.03
            notes.append("keil_trypsin_Pro_P1'_block")
    else:
        if (
            (p2_aa in {"C", "D"} and p1_aa == "K" and p1p_aa == "D")
            or (p2_aa == "C" and p1_aa == "K" and p1p_aa in {"H", "Y"})
            or (p2_aa == "C" and p1_aa == "R" and p1p_aa == "K")
            or (p2_aa == "R" and p1_aa == "R" and p1p_aa in {"H", "R"})
        ):
            keil *= 0.30
            notes.append(f"keil_trypsin_motif_attenuation({p2_aa}{p1_aa}{p1p_aa})")
        elif p1p_aa in {"D", "E"} or p2_aa in {"D", "E"}:
            keil *= 0.60
            notes.append("rodriguez_trypsin_acidic_neighborhood")

    if serum_mode and (p1p_aa in {"K", "R"} or p2_aa in {"K", "R"}) and not _is_proline_like(p1p):
        keil *= 1.35
        notes.append("serum_dibasic_convertase_enhancement")
    return k_base, keil, notes


def _score_chymotrypsin_bond(
    p1: MonomerToken,
    p1p: MonomerToken,
) -> tuple[float, float, list[str]]:
    """Evaluate chymotrypsin high- and low-specificity cleavage rules (Keil 1992).

    Citations:
    - Keil (1992) & Gasteiger et al. (2005) ExPASy PeptideCutter:
      High specificity: P1 in {F, Y, W} (blocked by P1'=P; W-M blocked).
      Low specificity: P1 in {L, M, H} (L-P, M-P/Y, H-D/M/P/W blocked).
    - Kremsmayr et al. (2022) J. Med. Chem. 65:6191-6206:
      Pancreatic chymotrypsin rapidly cleaves Oxytocin at Leu8-Gly9 (t1/2 = 8 min).
    """
    notes: list[str] = []
    aa1, aa1p = p1.base_aa, p1p.base_aa
    if p1.nnaa_code in _AROMATIC_ANALOG_CODES:
        k_base = 0.45
        notes.append(f"aromatic_analog_P1({p1.nnaa_code})")
    elif p1.nnaa_code == "Nle":
        k_base = 0.25
        notes.append("norleucine_P1")
    elif aa1 in {"F", "Y", "W"}:
        k_base = 1.00
    elif aa1 == "L":
        k_base = 0.55
    elif aa1 == "M":
        k_base = 0.40
    elif aa1 == "H":
        k_base = 0.25
    else:
        return 0.0, 1.0, notes

    keil = 1.0
    if _is_proline_like(p1p):
        keil *= 0.03
        notes.append("keil_chymotrypsin_Pro_P1'_block")
    elif aa1 == "W" and aa1p == "M":
        keil *= 0.10
        notes.append("keil_chymotrypsin_WM_block")
    elif aa1 == "M" and aa1p == "Y":
        keil *= 0.10
        notes.append("keil_chymotrypsin_MY_block")
    elif aa1 == "H" and aa1p in {"D", "M", "W"}:
        keil *= 0.10
        notes.append(f"keil_chymotrypsin_H{aa1p}_block")
    return k_base, keil, notes


def _score_elastase_bond(
    p1: MonomerToken,
    p1p: MonomerToken,
    *,
    neutrophil_only: bool = False,
) -> tuple[float, float, list[str]]:
    """Evaluate pancreatic (SIF) or neutrophil (serum) elastase specificity.

    Citations:
    - Bode, Meyer & Powers (1989) Biochemistry 28(5):1951-1963 (pancreatic elastase A,V,I,L,S,T,G).
    - Gasteiger et al. (2005) ExPASy PeptideCutter (neutrophil elastase EC 3.4.21.37: P1=A/V).
    """
    notes: list[str] = []
    if _is_proline_like(p1):
        return 0.0, 1.0, notes
    aa1 = p1.base_aa
    if neutrophil_only:
        if aa1 in {"A", "V"} and p1.nnaa_code is None:
            k_base = 0.45
        else:
            return 0.0, 1.0, notes
    else:
        if aa1 in {"A", "V"} and p1.nnaa_code is None:
            k_base = 0.40
        elif aa1 in {"I", "L"} and p1.nnaa_code is None:
            k_base = 0.30
        elif aa1 in {"S", "T", "G"} and p1.nnaa_code is None:
            k_base = 0.15
        else:
            return 0.0, 1.0, notes

    keil = 1.0
    if _is_proline_like(p1p):
        keil *= 0.03
        notes.append("elastase_Pro_P1'_block")
    return k_base, keil, notes


def _score_exopeptidases(
    monomers: Sequence[MonomerToken],
    bond_idx: int,
    topo: TopologySummary,
    compartment: str,
) -> dict[str, tuple[float, list[str]]]:
    """Evaluate aminopeptidase, carboxypeptidase A/B, and DPP-4 on terminal bonds.

    Citations:
    - Mentlein (1999) Regul. Pept. 85:9-24 (DPP-4 cleaves Xaa-Pro/Ala at bond 2-3 if N-term free).
    - Werle & Bernkop-Schnurch (2006) Amino Acids 30:351-367 (N-acetylation & C-amidation block
      aminopeptidases and carboxypeptidases).
    - Kremsmayr et al. (2022) J. Med. Chem. 65:6191-6206 (plecanatide C-term Leu16 & linaclotide
      C-term Tyr14 carboxypeptidase excision vs dolcanatide D-Asn1/D-Leu16 protection).
    """
    n = len(monomers)
    out: dict[str, tuple[float, list[str]]] = {}
    if topo.is_head_to_tail:
        return out

    # Bond 0 = residues 1-2: aminopeptidase
    if bond_idx == 0 and topo.free_n_terminus:
        m1, m2 = monomers[0], monomers[1]
        notes: list[str] = ["free_n_terminus"]
        k = 0.55 if m1.base_aa in {"A", "L", "F", "Y", "R", "K", "M"} else 0.35
        if _is_proline_like(m2):
            k *= 0.10
            notes.append("aminopeptidase_Pro_pos2_block")
        elif _is_proline_like(m1):
            k *= 0.25
            notes.append("aminopeptidase_Pro_pos1_attenuation")
        out["aminopeptidase"] = (k, notes)

    # Bond 1 = residues 2-3: DPP-4 (serum)
    if compartment == "serum" and bond_idx == 1 and topo.free_n_terminus and n >= 3:
        m1, m2, m3 = monomers[0], monomers[1], monomers[2]
        if m2.base_aa in {"P", "A"} and m2.nnaa_code is None:
            notes_dpp: list[str] = [f"dpp4_motif({m1.base_aa}-{m2.base_aa})"]
            k = 0.90 if m2.base_aa == "P" else 0.65
            if _is_proline_like(m3):
                k *= 0.02
                notes_dpp.append("dpp4_Pro_pos3_block")
            if m1.stereo == "D" or _is_n_alkylated(m1) or _is_ca_disubstituted(m1) or _is_beta_aa(m1):
                k *= 0.10
                notes_dpp.append("dpp4_pos1_modified_shield")
            out["dpp4"] = (k, notes_dpp)

    # Last bond (n-2) = residues (n-1)-n: carboxypeptidase A/B
    if bond_idx == n - 2 and topo.free_c_terminus:
        m_prev, m_last = monomers[n - 2], monomers[n - 1]
        notes_c: list[str] = ["free_c_terminus"]
        if m_last.base_aa in {"K", "R"} and m_last.nnaa_code not in _TRYPSIN_RESISTANT_BASIC:
            k = 0.75
            notes_c.append("carboxypeptidase_B_basic_Cterm")
        elif m_last.base_aa in {"F", "Y", "W", "L", "I", "V", "A", "M"}:
            k = 0.70
            notes_c.append("carboxypeptidase_A_hydrophobic_Cterm")
        else:
            k = 0.25
        if _is_proline_like(m_last) or _is_proline_like(m_prev):
            k *= 0.05
            notes_c.append("carboxypeptidase_Pro_block")
        out["carboxypeptidase"] = (k, notes_c)

    return out


def _indicative_tier(compartment: str, total_hazard: float) -> tuple[str, str]:
    """Map dimensionless compartment hazard sum to an indicative stability risk tier.

    Returns `(tier_id, indicative_half_life_band)`. Explicitly descriptive rather than
    a claim of experimental half-life.
    """
    if compartment in {"sgf", "sif"}:
        if total_hazard >= 1.50:
            return "very_high_risk", "< 15 min (rapid GI cleavage risk)"
        if total_hazard >= 0.75:
            return "high_risk", "15-60 min (significant GI liability)"
        if total_hazard >= 0.25:
            return "moderate_risk", "1-6 h (partial protection; residual site active)"
        return "low_risk", "> 6 h (protease-shielded sequence/topology)"
    # serum
    if total_hazard >= 2.20:
        return "very_high_risk", "< 15 min (high serum proteolytic susceptibility)"
    if total_hazard >= 1.10:
        return "high_risk", "15-60 min (moderate-high serum proteolysis risk)"
    if total_hazard >= 0.45:
        return "moderate_risk", "1-6 h (partially shielded in serum)"
    return "low_risk", "> 6 h (proteolytically shielded; renal clearance still applies in vivo)"


def analyze_proteolysis(
    compiled: CompiledPeptide,
    *,
    compartments: Sequence[str] = VALID_COMPARTMENTS,
    sgf_ph: float = 1.2,
) -> dict[str, Any]:
    """Compute per-bond proteolytic cleavage susceptibility across SGF, SIF, and serum.

    Every bond `(P1, P1')` is scored under pseudo-first-order parallel cleavage kinetics:
    ``h_{c,b} = sum_e w_{c,e} * k_{e,base}(b) * M_{keil,e}(b) * M_{shield}(b)``.
    Total compartment hazard ``Lambda_c = sum_b h_{c,b}`` maps to dimensionless stability
    index ``S_c = exp(-alpha_c * Lambda_c)`` in ``[0, 1]``.

    Citations:
    - Keil (1992); Gasteiger et al. (2005) DOI: 10.1385/1-59259-890-0:571
    - Hamuro et al. (2008) DOI: 10.1002/rcm.3467
    - Rodriguez et al. (2008) DOI: 10.1021/pr0705035
    - Bode, Meyer & Powers (1989) DOI: 10.1021/bi00431a001
    - Mentlein (1999) DOI: 10.1016/S0167-0115(99)00089-0
    - Bottger et al. (2017) DOI: 10.1371/journal.pone.0178943
    - Nielsen et al. (2017) DOI: 10.1021/acs.chemrev.6b00838
    - Kremsmayr et al. (2022) DOI: 10.1021/acs.jmedchem.2c00094
    """
    if compiled.length < 2:
        raise ValueError("Peptide must contain at least 2 residues for bond-level proteolysis analysis")
    if compiled.length > MAX_PEPTIDE_LENGTH:
        raise ValueError(f"Peptide length {compiled.length} exceeds limit ({MAX_PEPTIDE_LENGTH})")
    if not (
        isinstance(sgf_ph, (int, float))
        and not isinstance(sgf_ph, bool)
        and math.isfinite(sgf_ph)
        and 0.5 <= float(sgf_ph) <= 7.0
    ):
        raise ValueError(f"sgf_ph must be finite and within [0.5, 7.0], got {sgf_ph!r}")

    req_compartments: list[str] = []
    for c in compartments:
        key = str(c).strip().lower()
        if key not in VALID_COMPARTMENTS:
            raise ValueError(f"Unsupported compartment {c!r}; valid options: {VALID_COMPARTMENTS}")
        if key not in req_compartments:
            req_compartments.append(key)
    if not req_compartments:
        raise ValueError("At least one compartment must be requested")

    topo = extract_topology_summary(compiled)
    monomers = compiled.monomers
    n = len(monomers)
    bond_count = n if topo.is_head_to_tail else n - 1

    compartment_results: dict[str, Any] = {}
    for comp in req_compartments:
        weights = COMPARTMENT_ENZYME_WEIGHTS[comp]
        bond_records: list[dict[str, Any]] = []
        total_hazard = 0.0

        for b_idx in range(bond_count):
            p4 = _get_subsite(monomers, b_idx, -3, topo.is_head_to_tail)
            p3 = _get_subsite(monomers, b_idx, -2, topo.is_head_to_tail)
            p2 = _get_subsite(monomers, b_idx, -1, topo.is_head_to_tail)
            p1 = monomers[b_idx]
            p1p = monomers[(b_idx + 1) % n]
            p2p = _get_subsite(monomers, b_idx, 2, topo.is_head_to_tail)

            loop_span, bridge_cnt = _bond_ring_enclosure(p1.index, p1p.index, n, topo)
            enzyme_scores: dict[str, float] = {}
            enzyme_notes: list[str] = []
            shield_notes_union: list[str] = []

            candidates: list[tuple[str, float, float, list[str]]] = []
            if comp == "sgf":
                kb, km, en = _score_pepsin_bond(p4, p3, p2, p1, p1p, p2p, sgf_ph=float(sgf_ph))
                candidates.append(("pepsin", kb, km, en))
            elif comp == "sif":
                candidates.append(("trypsin", *_score_trypsin_bond(p2, p1, p1p, serum_mode=False)))
                candidates.append(("chymotrypsin", *_score_chymotrypsin_bond(p1, p1p)))
                candidates.append(("elastase", *_score_elastase_bond(p1, p1p, neutrophil_only=False)))
                for exo_name, (kb_exo, en_exo) in _score_exopeptidases(monomers, b_idx, topo, comp).items():
                    candidates.append((exo_name, kb_exo, 1.0, en_exo))
            elif comp == "serum":
                candidates.append(("serum_trypsin_like", *_score_trypsin_bond(p2, p1, p1p, serum_mode=True)))
                candidates.append(("serum_chymotrypsin_like", *_score_chymotrypsin_bond(p1, p1p)))
                candidates.append(("serum_elastase_like", *_score_elastase_bond(p1, p1p, neutrophil_only=True)))
                for exo_name, (kb_exo, en_exo) in _score_exopeptidases(monomers, b_idx, topo, comp).items():
                    candidates.append((exo_name, kb_exo, 1.0, en_exo))

            for enz_name, k_base, keil_mod, e_notes in candidates:
                if k_base <= 0.0:
                    continue
                sh_f, sh_n = _steric_shielding_multiplier(
                    p2,
                    p1,
                    p1p,
                    p2p,
                    enclosing_loop_size=loop_span,
                    enclosing_bridge_count=bridge_cnt,
                    topo=topo,
                    enzyme=enz_name,
                )
                eff = weights[enz_name] * k_base * keil_mod * sh_f
                if eff > 0.0:
                    enzyme_scores[enz_name] = round(eff, 5)
                    enzyme_notes.extend(e_notes)
                    for item in sh_n:
                        if item not in shield_notes_union:
                            shield_notes_union.append(item)

            bond_hazard = round(sum(enzyme_scores.values()), 5)
            total_hazard += bond_hazard
            dominant_enzyme = max(enzyme_scores, key=enzyme_scores.get) if enzyme_scores else None
            bond_records.append(
                {
                    "bond": f"{p1.index}-{p1p.index}",
                    "p1_index": p1.index,
                    "p1p_index": p1p.index,
                    "p1_token": p1.raw,
                    "p1p_token": p1p.raw,
                    "location": "intra_ring" if loop_span is not None else "exocyclic_or_linear",
                    "enclosing_loop_span": loop_span,
                    "hazard_rate": bond_hazard,
                    "dominant_enzyme": dominant_enzyme,
                    "enzyme_hazards": enzyme_scores,
                    "shielding_factors": shield_notes_union,
                    "rule_notes": enzyme_notes,
                }
            )

        total_hazard = round(total_hazard, 5)
        max_bond_hazard = round(max((b["hazard_rate"] for b in bond_records), default=0.0), 5)
        mean_bond_hazard = round(total_hazard / max(1, len(bond_records)), 5)
        alpha = COMPARTMENT_HAZARD_ALPHA[comp]
        stability_index = round(math.exp(-alpha * total_hazard), 4)
        bottleneck_stability_index = round(math.exp(-1.5 * max_bond_hazard), 4)
        mean_bond_stability_index = round(math.exp(-4.0 * mean_bond_hazard), 4)
        tier, band = _indicative_tier(comp, total_hazard)
        hotspots = sorted(
            [b for b in bond_records if b["hazard_rate"] >= 0.05],
            key=lambda x: (-x["hazard_rate"], x["p1_index"]),
        )
        compartment_results[comp] = {
            "total_hazard_rate": total_hazard,
            "max_bond_hazard_rate": max_bond_hazard,
            "mean_bond_hazard_rate": mean_bond_hazard,
            "stability_index": stability_index,
            "bottleneck_stability_index": bottleneck_stability_index,
            "mean_bond_stability_index": mean_bond_stability_index,
            "risk_tier": tier,
            "indicative_half_life_band": band,
            "labile_bond_count": len(hotspots),
            "top_hotspots": hotspots[:5],
            "per_bond": bond_records,
        }

    return {
        "topology": {
            "topology_class": compiled.topology_class,
            "length": compiled.length,
            "is_head_to_tail": topo.is_head_to_tail,
            "free_n_terminus": topo.free_n_terminus,
            "free_c_terminus": topo.free_c_terminus,
            "bridge_count": len(topo.bridges) + (1 if topo.is_head_to_tail else 0),
            "anchor_residues": sorted(topo.anchor_residues),
        },
        "compartments": compartment_results,
    }


def analyze_chemical_degradation(
    compiled: CompiledPeptide,
    *,
    formulation_ph: float = 7.4,
) -> dict[str, Any]:
    """Audit sequence- and topology-dependent chemical degradation liabilities.

    Evaluates:
    1. `aspartimide`: Asp-Xaa cyclic imide formation (Geiger & Clarke 1987; Stephenson &
       Clarke 1989; Subiros-Funosas et al. 2011; blocked when Xaa is Pro/Hyp/N-Me/peptoid).
    2. `deamidation`: Asn-Xaa succinimide deamidation with unconstrained pH 7.4 / 37 C
       reference half-lives (Geiger & Clarke 1987; Stephenson & Clarke 1989; Robinson &
       Robinson 2001 PNAS 98:944-949; blocked when Xaa is Pro/Hyp/N-Me/peptoid).
    3. `dkp`: Diketopiperazine cyclization at free N-terminus residues 1-2 (Gisin &
       Merrifield 1972; Capasso et al. 1998; Manning et al. 2010; blocked by N-cap or
       head-to-tail cyclization).
    4. `met_cys_oxidation`: Free thiol Cys (excluding disulfide/thioether/crosslink-bound
       Cys), free thioether Met (excluding Nle and TBMB/TATA/DBMB sulfonium Met), and Trp
       photo-oxidation (Manning et al. 2010; Ji et al. 2009).
    5. `pyroglutamate`: Free N-terminal Gln/Glu cyclization (Manning et al. 2010).
    """
    if not (
        isinstance(formulation_ph, (int, float))
        and not isinstance(formulation_ph, bool)
        and math.isfinite(formulation_ph)
        and 0.5 <= float(formulation_ph) <= 13.0
    ):
        raise ValueError(f"formulation_ph must be finite and within [0.5, 13.0], got {formulation_ph!r}")

    topo = extract_topology_summary(compiled)
    monomers = compiled.monomers
    n = len(monomers)
    pair_count = n if topo.is_head_to_tail else max(0, n - 1)

    aspartimide_sites: list[dict[str, Any]] = []
    deamidation_sites: list[dict[str, Any]] = []
    dkp_sites: list[dict[str, Any]] = []
    oxidation_sites: list[dict[str, Any]] = []
    pyroglutamate_sites: list[dict[str, Any]] = []
    blocked_or_protected: list[dict[str, Any]] = []

    # pH modulation notes (qualitative kinetic scaling relative to pH 7.4 reference)
    # Acidic pH (< 5.5) accelerates Asp isomerization/hydrolysis and slows base-catalyzed Asn deamidation.
    # Basic pH (> 8.0) accelerates succinimide deamidation and free Cys thiolate oxidation.
    ph_val = float(formulation_ph)
    deam_ph_factor = 1.0 if 6.5 <= ph_val <= 8.0 else (0.35 if ph_val < 6.5 else 2.2)
    asp_ph_factor = 1.0 if 6.5 <= ph_val <= 8.0 else (1.8 if ph_val < 5.5 else 1.5)

    # 1 & 2. Aspartimide (Asp-Xaa) and Deamidation (Asn-Xaa)
    for i in range(pair_count):
        m_curr = monomers[i]
        m_next = monomers[(i + 1) % n]
        if m_curr.nnaa_code is not None:
            continue

        if m_curr.base_aa == "D":
            if _is_proline_like(m_next) or _is_n_alkylated(m_next):
                blocked_or_protected.append(
                    {
                        "liability": "aspartimide",
                        "site": f"{m_curr.index}-{m_next.index}",
                        "motif": f"{m_curr.raw}-{m_next.raw}",
                        "reason": "no_backbone_amide_NH_at_i+1",
                    }
                )
            else:
                ref_t12, aq_sev, spps_sev = ASP_ASPARTIMIDE_REF.get(m_next.base_aa, (400.0, "low", "low"))
                if aq_sev in {"critical", "high", "moderate"} or spps_sev in {"critical", "high", "moderate"}:
                    adj_t12 = round(ref_t12 / asp_ph_factor, 1)
                    aspartimide_sites.append(
                        {
                            "site": f"{m_curr.index}-{m_next.index}",
                            "residue_index": m_curr.index,
                            "motif": f"{m_curr.raw}-{m_next.raw}",
                            "severity": spps_sev,
                            "aqueous_severity": aq_sev,
                            "spps_piperidine_risk": spps_sev,
                            "unconstrained_aqueous_ref_t12_days": adj_t12,
                            "reference": "Geiger & Clarke (1987); Stephenson & Clarke (1989); Subiros-Funosas et al. (2011)",
                        }
                    )

        elif m_curr.base_aa == "N":
            if _is_proline_like(m_next) or _is_n_alkylated(m_next):
                blocked_or_protected.append(
                    {
                        "liability": "deamidation",
                        "site": f"{m_curr.index}-{m_next.index}",
                        "motif": f"{m_curr.raw}-{m_next.raw}",
                        "reason": "no_backbone_amide_NH_at_i+1",
                    }
                )
            else:
                ref_t12 = ASN_DEAMIDATION_REF_T12_DAYS.get(m_next.base_aa, 150.0)
                adj_t12 = round(ref_t12 / deam_ph_factor, 1)
                if adj_t12 <= 5.0:
                    sev = "critical"
                elif adj_t12 <= 15.0:
                    sev = "high"
                elif adj_t12 <= 50.0:
                    sev = "moderate"
                else:
                    sev = "low"
                if sev in {"critical", "high", "moderate"}:
                    deamidation_sites.append(
                        {
                            "site": f"{m_curr.index}-{m_next.index}",
                            "residue_index": m_curr.index,
                            "motif": f"{m_curr.raw}-{m_next.raw}",
                            "severity": sev,
                            "unconstrained_ref_t12_days": adj_t12,
                            "reference": "Geiger & Clarke (1987); Stephenson & Clarke (1989); Robinson & Robinson (2001)",
                        }
                    )

    # 3. Diketopiperazine (DKP) cyclization at free N-terminus positions 1-2
    if n >= 2:
        m1, m2 = monomers[0], monomers[1]
        if not topo.free_n_terminus:
            blocked_or_protected.append(
                {
                    "liability": "dkp",
                    "site": "1-2",
                    "motif": f"{m1.raw}-{m2.raw}",
                    "reason": "head_to_tail_cyclic" if topo.is_head_to_tail else f"n_terminus_capped({compiled.n_terminus})",
                }
            )
        else:
            heterochiral = (m1.stereo in {"L", "D"} and m2.stereo in {"L", "D"} and m1.stereo != m2.stereo)
            if _is_proline_like(m2) or _is_n_alkylated(m2):
                dkp_sites.append(
                    {
                        "site": "1-2",
                        "motif": f"{m1.raw}-{m2.raw}",
                        "severity": "high",
                        "driver": "cis_amide_promoting_pos2(Pro/N-Me/peptoid)",
                        "reference": "Gisin & Merrifield (1972); Capasso et al. (1998); Manning et al. (2010)",
                    }
                )
            elif m2.base_aa == "G" or heterochiral:
                dkp_sites.append(
                    {
                        "site": "1-2",
                        "motif": f"{m1.raw}-{m2.raw}",
                        "severity": "moderate",
                        "driver": "glycine_pos2_or_heterochiral_1_2",
                        "reference": "Capasso et al. (1998); Manning et al. (2010)",
                    }
                )
            elif m1.base_aa == "G" or _is_n_alkylated(m1):
                dkp_sites.append(
                    {
                        "site": "1-2",
                        "motif": f"{m1.raw}-{m2.raw}",
                        "severity": "low",
                        "driver": "low_steric_pos1",
                        "reference": "Manning et al. (2010)",
                    }
                )

    # 4. Oxidation (free Cys, free Met, Trp) with explicit bridge/bioisostere awareness
    for m in monomers:
        if m.base_aa == "C" and m.nnaa_code is None:
            if m.index in topo.bridged_cys_indices:
                blocked_or_protected.append(
                    {
                        "liability": "met_cys_oxidation",
                        "site": str(m.index),
                        "motif": m.raw,
                        "reason": "cys_thiol_covalently_bridged",
                    }
                )
            else:
                oxidation_sites.append(
                    {
                        "residue_index": m.index,
                        "token": m.raw,
                        "subtype": "free_cys_thiol_oxidation",
                        "severity": "high",
                        "reference": "Manning et al. (2010) Pharm. Res. 27:544-575",
                    }
                )
        elif m.base_aa == "M" and m.nnaa_code is None:
            if m.index in topo.bridged_met_indices:
                blocked_or_protected.append(
                    {
                        "liability": "met_cys_oxidation",
                        "site": str(m.index),
                        "motif": m.raw,
                        "reason": "met_sulfur_alkylated_in_crosslink",
                    }
                )
            else:
                oxidation_sites.append(
                    {
                        "residue_index": m.index,
                        "token": m.raw,
                        "subtype": "met_sulfoxide_oxidation",
                        "severity": "high",
                        "reference": "Ji et al. (2009); Manning et al. (2010)",
                    }
                )
        elif m.base_aa == "W" and m.nnaa_code is None:
            oxidation_sites.append(
                {
                    "residue_index": m.index,
                    "token": m.raw,
                    "subtype": "trp_photo_oxidation",
                    "severity": "moderate",
                    "reference": "Ji et al. (2009); Manning et al. (2010)",
                }
            )

    # 5. Free N-terminal Gln/Glu pyroglutamate cyclization
    if n >= 1 and topo.free_n_terminus and monomers[0].nnaa_code is None:
        if monomers[0].base_aa == "Q":
            pyroglutamate_sites.append(
                {
                    "residue_index": 1,
                    "token": monomers[0].raw,
                    "severity": "high",
                    "delta_mass_da": -17.0265,
                    "reference": "Manning et al. (2010) Pharm. Res. 27:544-575",
                }
            )
        elif monomers[0].base_aa == "E":
            pyroglutamate_sites.append(
                {
                    "residue_index": 1,
                    "token": monomers[0].raw,
                    "severity": "low",
                    "delta_mass_da": -18.0106,
                    "reference": "Manning et al. (2010) Pharm. Res. 27:544-575",
                }
            )

    redox_notes: list[str] = []
    if topo.disulfide_pairs:
        redox_notes.append(
            f"{len(topo.disulfide_pairs)} disulfide bridge(s) {list(topo.disulfide_pairs)} are protected from free-thiol oxidation but susceptible to reductive cleavage in reducing environments (cytosol/GSH)."
        )
    if topo.redox_stable_bridges:
        redox_notes.append(
            f"Redox-stable covalent crosslink(s) present: {', '.join(topo.redox_stable_bridges)}."
        )

    sev_weight = {"critical": 1.0, "high": 0.65, "moderate": 0.30, "low": 0.10}
    chem_hazard = (
        sum(sev_weight[s["severity"]] for s in aspartimide_sites)
        + sum(sev_weight[s["severity"]] for s in deamidation_sites)
        + sum(sev_weight[s["severity"]] for s in dkp_sites)
        + sum(sev_weight[s["severity"]] for s in oxidation_sites)
        + sum(sev_weight[s["severity"]] for s in pyroglutamate_sites)
    )
    chem_index = round(math.exp(-0.45 * chem_hazard), 4)

    flags = {
        "aspartimide": len(aspartimide_sites) > 0,
        "deamidation": len(deamidation_sites) > 0,
        "dkp": len(dkp_sites) > 0,
        "met_cys_oxidation": any(
            s["subtype"] in {"free_cys_thiol_oxidation", "met_sulfoxide_oxidation"} for s in oxidation_sites
        ),
        "trp_oxidation": any(s["subtype"] == "trp_photo_oxidation" for s in oxidation_sites),
        "pyroglutamate": len(pyroglutamate_sites) > 0,
    }

    return {
        "formulation_ph": ph_val,
        "chemical_stability_index": chem_index,
        "total_chemical_hazard": round(chem_hazard, 4),
        "flags": flags,
        "liabilities": {
            "aspartimide": aspartimide_sites,
            "deamidation": deamidation_sites,
            "dkp": dkp_sites,
            "met_cys_oxidation": oxidation_sites,
            "pyroglutamate": pyroglutamate_sites,
        },
        "blocked_or_protected_motifs": blocked_or_protected,
        "redox_notes": redox_notes,
    }


def _linear_unmodified_baseline(
    compiled: CompiledPeptide,
    *,
    compartments: Sequence[str],
    sgf_ph: float,
) -> dict[str, float]:
    """Compute unmodified all-L free linear parent hazard for relative shielding ratios."""
    seq = compiled.base_sequence
    if not seq or len(seq) < 2:
        return {}
    parent = parse_notation(seq, verify_rdkit=False)
    res = analyze_proteolysis(parent, compartments=compartments, sgf_ph=sgf_ph)
    return {
        comp: res["compartments"][comp]["total_hazard_rate"]
        for comp in compartments
    }


def _build_recommendations(
    proteolysis: dict[str, Any],
    chemical: dict[str, Any],
) -> list[str]:
    recs: list[str] = []
    for comp in ("sif", "sgf", "serum"):
        cdata = proteolysis["compartments"].get(comp)
        if not cdata or not cdata["top_hotspots"]:
            continue
        top = cdata["top_hotspots"][0]
        if top["hazard_rate"] >= 0.25:
            enz = top["dominant_enzyme"]
            if enz == "aminopeptidase":
                recs.append(
                    f"[{comp.upper()}] N-terminal aminopeptidase liability at bond {top['bond']} ({top['p1_token']}-{top['p1p_token']}): consider N-terminal acetylation (ac-), D-AA at pos 1, or head-to-tail cyclization."
                )
            elif enz == "carboxypeptidase":
                recs.append(
                    f"[{comp.upper()}] C-terminal carboxypeptidase liability at bond {top['bond']} ({top['p1_token']}-{top['p1p_token']}): consider C-terminal amidation (-nh2) or D-AA at the C-terminus."
                )
            elif enz == "dpp4":
                recs.append(
                    f"[{comp.upper()}] DPP-4 cleavage liability at bond {top['bond']} ({top['p1_token']}-{top['p1p_token']}): consider N-capping, Aib/D-AA at pos 2, or N-methylation at pos 3."
                )
            else:
                recs.append(
                    f"[{comp.upper()}] Primary {enz} hotspot at bond {top['bond']} ({top['p1_token']}-{top['p1p_token']}, hazard={top['hazard_rate']}): consider N-methylation at P1' (pos {top['p1p_index']}), D-enantiomer inversion, or Aib/beta3-AA at P1 (Kremsmayr et al. 2022)."
                )

    for site in chemical["liabilities"]["aspartimide"][:2]:
        recs.append(
            f"[CHEM] Aspartimide risk at {site['site']} ({site['motif']}, SPPS={site['spps_piperidine_risk']}): backbone N-methylation at P1' or Asp->Glu removes cyclic imide formation."
        )
    for site in chemical["liabilities"]["deamidation"][:2]:
        if site["severity"] in {"critical", "high"}:
            recs.append(
                f"[CHEM] Fast Asn deamidation at {site['site']} ({site['motif']}, ref t1/2={site['unconstrained_ref_t12_days']} d): consider Asn->Gln or N-methylation at P1'."
            )
    for site in chemical["liabilities"]["dkp"][:1]:
        if site["severity"] in {"high", "moderate"}:
            recs.append(
                f"[CHEM] DKP cyclization risk at free N-terminus {site['motif']}: N-terminal acetylation or head-to-tail cyclization eliminates DKP loss."
            )
    for site in chemical["liabilities"]["met_cys_oxidation"][:2]:
        if site["subtype"] == "met_sulfoxide_oxidation":
            recs.append(
                f"[CHEM] Free Met oxidation at pos {site['residue_index']}: substitute with oxidation-resistant Norleucine (Nle)."
            )
        elif site["subtype"] == "free_cys_thiol_oxidation":
            recs.append(
                f"[CHEM] Unbridged Cys thiol at pos {site['residue_index']}: pair in a defined disulfide/thioether bridge or substitute with Ser/Ala if non-anchor."
            )
    return recs


def predict_stability_kinetics(
    notation: str,
    *,
    compartments: Sequence[str] = VALID_COMPARTMENTS,
    sgf_ph: float = 1.2,
    formulation_ph: float = 7.4,
    verify_rdkit: bool = False,
) -> dict[str, Any]:
    """Predict GI (SGF/SIF) & serum proteolytic susceptibility and chemical degradation kinetics.

    Accepts BILN, HELM v2, or canonical FASTA sequences via `peppilot.chemistry.notation`.
    Computes per-bond protease cleavage hazard rates, local shielding fold-reduction vs the
    unmodified free linear parent, and chemical degradation liability flags (`aspartimide`,
    `deamidation`, `dkp`, `met_cys_oxidation`, `pyroglutamate`).

    Citations:
    - Keil (1992); Gasteiger et al. (2005) ExPASy PeptideCutter
    - Kremsmayr et al. (2022) J. Med. Chem. 65(8):6191-6206 (DOI: 10.1021/acs.jmedchem.2c00094)
    - Nielsen et al. (2017) Chem. Rev. 117(12):8094-8128 (DOI: 10.1021/acs.chemrev.6b00838)
    - Geiger & Clarke (1987); Stephenson & Clarke (1989); Robinson & Robinson (2001)
    - Gisin & Merrifield (1972); Manning et al. (2010)
    """
    if not isinstance(notation, str) or not notation.strip():
        raise ValueError("notation must be a non-empty BILN, HELM, or peptide sequence string")
    if not (
        isinstance(formulation_ph, (int, float))
        and not isinstance(formulation_ph, bool)
        and math.isfinite(formulation_ph)
        and 0.5 <= float(formulation_ph) <= 13.0
    ):
        raise ValueError(f"formulation_ph must be finite and within [0.5, 13.0], got {formulation_ph!r}")
    if not (
        isinstance(sgf_ph, (int, float))
        and not isinstance(sgf_ph, bool)
        and math.isfinite(sgf_ph)
        and 0.5 <= float(sgf_ph) <= 7.0
    ):
        raise ValueError(f"sgf_ph must be finite and within [0.5, 7.0], got {sgf_ph!r}")

    if verify_rdkit:
        try:
            from rdkit import Chem

            _ = Chem
        except ImportError as exc:
            raise ImportError(
                "verify_rdkit=True requires RDKit (install with `pip install 'peppilot[peptide]'`)"
            ) from exc

    compiled = parse_notation(notation.strip(), pH=float(formulation_ph), verify_rdkit=verify_rdkit)
    if verify_rdkit and not compiled.rdkit_verified:
        raise ValueError(
            f"RDKit atomistic verification failed for notation {notation.strip()!r}: {compiled.warnings}"
        )
    prot = analyze_proteolysis(compiled, compartments=compartments, sgf_ph=sgf_ph)
    chem = analyze_chemical_degradation(compiled, formulation_ph=formulation_ph)

    req_comps = list(prot["compartments"].keys())
    linear_hazards = _linear_unmodified_baseline(compiled, compartments=req_comps, sgf_ph=sgf_ph)
    shielding_vs_linear: dict[str, dict[str, float | None]] = {}
    for comp in req_comps:
        h_query = prot["compartments"][comp]["total_hazard_rate"]
        h_parent = linear_hazards.get(comp, 0.0)
        if h_parent > 0.0 and h_query > 0.0:
            fold = round(h_parent / h_query, 3)
        elif h_parent > 0.0 and h_query == 0.0:
            fold = None
        else:
            fold = 1.0
        shielding_vs_linear[comp] = {
            "query_hazard_rate": h_query,
            "unmodified_linear_parent_hazard_rate": h_parent,
            "hazard_reduction_fold": fold,
        }

    comp_indices = [prot["compartments"][c]["stability_index"] for c in req_comps]
    # Bottleneck-weighted composite stability index (worst compartment carries highest weight)
    composite_proteolytic = round(0.6 * min(comp_indices) + 0.4 * (sum(comp_indices) / len(comp_indices)), 4)
    overall_stability = round(0.75 * composite_proteolytic + 0.25 * chem["chemical_stability_index"], 4)

    return {
        "status": "ok",
        "input_notation": notation.strip(),
        "canonical_biln": compiled.canonical_biln,
        "canonical_helm": compiled.canonical_helm,
        "chemical_hash": compiled.chemical_hash,
        "rdkit_verified": bool(compiled.rdkit_verified),
        "topology": prot["topology"],
        "proteolysis": prot["compartments"],
        "shielding_vs_linear_parent": shielding_vs_linear,
        "chemical_degradation": chem,
        "summary": {
            "composite_proteolytic_index": composite_proteolytic,
            "chemical_stability_index": chem["chemical_stability_index"],
            "overall_stability_index": overall_stability,
            "bottleneck_compartment": min(req_comps, key=lambda c: prot["compartments"][c]["stability_index"]),
        },
        "recommendations": _build_recommendations(prot, chem),
        "epistemic_note": (
            "Mechanistic proteolytic hazard and chemical degradation risk scores derived from "
            "published subsite specificity (Keil 1992; Hamuro 2008; Rodriguez 2008) and shielding "
            "rules (Kremsmayr 2022; Nielsen 2017). Indicative half-life tiers are NOT measured "
            "wet-lab t1/2 values and do not model renal clearance, plasma protein binding, "
            "cystine-knot 3D folding, or protease-inhibitory loops."
        ),
    }


def compare_stability_variants(
    parent_notation: str,
    variant_notations: Sequence[str],
    *,
    compartment: str = "sif",
    sgf_ph: float = 1.2,
    formulation_ph: float = 7.4,
    verify_rdkit: bool = False,
) -> dict[str, Any]:
    """Compare a parent peptide against modified variants in a target compartment.

    Ranks variants by predicted proteolytic stability index (descending) and reports
    relative hazard reduction factor versus the parent notation.
    """
    comp_key = str(compartment).strip().lower()
    if comp_key not in VALID_COMPARTMENTS:
        raise ValueError(f"Unsupported compartment {compartment!r}")
    if not variant_notations:
        raise ValueError("variant_notations must contain at least one notation")

    parent_res = predict_stability_kinetics(
        parent_notation,
        compartments=(comp_key,),
        sgf_ph=sgf_ph,
        formulation_ph=formulation_ph,
        verify_rdkit=verify_rdkit,
    )
    parent_h = parent_res["proteolysis"][comp_key]["total_hazard_rate"]
    parent_idx = parent_res["proteolysis"][comp_key]["stability_index"]

    rows: list[dict[str, Any]] = []
    for var in variant_notations:
        res = predict_stability_kinetics(
            var,
            compartments=(comp_key,),
            sgf_ph=sgf_ph,
            formulation_ph=formulation_ph,
            verify_rdkit=verify_rdkit,
        )
        vh = res["proteolysis"][comp_key]["total_hazard_rate"]
        vidx = res["proteolysis"][comp_key]["stability_index"]
        top = res["proteolysis"][comp_key]["top_hotspots"]
        rows.append(
            {
                "notation": var,
                "canonical_biln": res["canonical_biln"],
                "total_hazard_rate": vh,
                "stability_index": vidx,
                "delta_stability_index": round(vidx - parent_idx, 4),
                "hazard_reduction_vs_parent": round(parent_h / vh, 3) if (parent_h > 0 and vh > 0) else None,
                "top_hotspot": top[0]["bond"] if top else None,
                "risk_tier": res["proteolysis"][comp_key]["risk_tier"],
                "chemical_flags": res["chemical_degradation"]["flags"],
            }
        )
    rows.sort(key=lambda r: (-r["stability_index"], r["total_hazard_rate"], r["canonical_biln"]))
    return {
        "status": "ok",
        "compartment": comp_key,
        "parent": {
            "notation": parent_notation,
            "canonical_biln": parent_res["canonical_biln"],
            "total_hazard_rate": parent_h,
            "stability_index": parent_idx,
            "top_hotspot": (
                parent_res["proteolysis"][comp_key]["top_hotspots"][0]["bond"]
                if parent_res["proteolysis"][comp_key]["top_hotspots"]
                else None
            ),
        },
        "ranked_variants": rows,
    }


# ---------------------------------------------------------------------------
# Deterministic Family-Disjoint Benchmarking & Rank Statistics (Pure Stdlib)
# ---------------------------------------------------------------------------
def _normalized_edit_similarity(a: str, b: str) -> float:
    """Exact normalized Levenshtein similarity `1 - d(a, b) / max(|a|, |b|)`."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return 1.0 - (prev[lb] / max(la, lb))


def cluster_sequence_families(
    sequences: Sequence[str],
    *,
    identity_threshold: float = 0.40,
) -> list[int]:
    """Assign connected-component family IDs by normalized Levenshtein similarity.

    Any pair of sequences with `normalized_edit_similarity >= identity_threshold` is
    guaranteed to share a single family component, enabling strict zero-leakage
    family-disjoint evaluation splits (matching PepPilot Track #4 / PR #21).
    """
    if not (
        isinstance(identity_threshold, (int, float))
        and not isinstance(identity_threshold, bool)
        and math.isfinite(identity_threshold)
        and 0.0 < float(identity_threshold) <= 1.0
    ):
        raise ValueError(f"identity_threshold must be in (0, 1], got {identity_threshold!r}")
    n = len(sequences)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    norm_seqs = [s.upper() for s in sequences]
    for i in range(n):
        si = norm_seqs[i]
        li = len(si)
        for j in range(i + 1, n):
            sj = norm_seqs[j]
            lj = len(sj)
            # Necessary upper bound: min(li, lj) / max(li, lj) >= identity_threshold
            if min(li, lj) / max(li, lj, 1) < identity_threshold:
                continue
            if _normalized_edit_similarity(si, sj) >= identity_threshold:
                union(i, j)

    roots = {}
    labels: list[int] = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _validate_finite_series(values: Sequence[float], name: str) -> list[float]:
    out: list[float] = []
    for idx, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name}[{idx}] must be a finite real number, got {v!r}")
        out.append(float(v))
    return out


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Exact tie-aware Spearman rank correlation coefficient (pure stdlib)."""
    if len(x) != len(y) or len(x) < 2:
        return None
    xv = _validate_finite_series(x, "x")
    yv = _validate_finite_series(y, "y")
    rx = _average_ranks(xv)
    ry = _average_ranks(yv)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 6)


def binary_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Exact tie-aware Mann-Whitney U ROC AUC (pure stdlib)."""
    if len(scores) != len(labels) or not scores:
        return None
    sv = _validate_finite_series(scores, "scores")
    clean_labels: list[int] = []
    for idx, y in enumerate(labels):
        if isinstance(y, bool) or y not in (0, 1):
            raise ValueError(f"labels[{idx}] must be binary 0 or 1, got {y!r}")
        clean_labels.append(int(y))
    pos = sum(clean_labels)
    neg = len(clean_labels) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = _average_ranks(sv)
    sum_pos_ranks = sum(r for r, y in zip(ranks, clean_labels) if y == 1)
    auc = (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)
    return round(auc, 6)


def benchmark_stability_dataset(
    records: Sequence[dict[str, Any]],
    *,
    compartment: str = "serum",
    stable_threshold_seconds: float = 1800.0,
    identity_threshold: float = 0.40,
    n_folds: int = 5,
    sgf_ph: float = 1.2,
    verify_rdkit: bool = False,
) -> dict[str, Any]:
    """Evaluate mechanistic stability predictions on an experimental half-life table with family-disjoint audits.

    Each record requires `notation` (BILN/HELM/sequence) and `half_life_seconds` (positive float),
    with optional `id`.

    Computes:
    - Overall and family-collapsed (equal weight per homology cluster) Spearman rho and ROC AUC.
    - Deterministic family-disjoint fold assignment (`n_folds`) with explicit zero-leakage
      verification across folds (`cross_fold_leakage_pairs == 0`).
    - Within-family matched-pair concordance (when two variants share a sequence family and differ
      in predicted stability index, fraction agreeing with experimental half-life ordering).
    """
    comp_key = str(compartment).strip().lower()
    if comp_key not in VALID_COMPARTMENTS:
        raise ValueError(f"Unsupported compartment {compartment!r}")
    if len(records) < 2:
        raise ValueError("records must contain at least 2 entries")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    evaluated: list[dict[str, Any]] = []
    base_seqs: list[str] = []
    for idx, rec in enumerate(records):
        if "notation" not in rec or "half_life_seconds" not in rec:
            raise ValueError(f"Record {idx} missing required 'notation' or 'half_life_seconds'")
        hl = float(rec["half_life_seconds"])
        if not (math.isfinite(hl) and hl > 0.0):
            raise ValueError(f"Record {idx} has invalid half_life_seconds={hl!r}")
        compiled = parse_notation(str(rec["notation"]), verify_rdkit=verify_rdkit)
        res = predict_stability_kinetics(
            str(rec["notation"]),
            compartments=(comp_key,),
            sgf_ph=sgf_ph,
            verify_rdkit=verify_rdkit,
        )
        c_out = res["proteolysis"][comp_key]
        base_seqs.append(compiled.base_sequence)
        evaluated.append(
            {
                "id": rec.get("id", f"rec_{idx}"),
                "notation": str(rec["notation"]),
                "base_sequence": compiled.base_sequence,
                "half_life_seconds": hl,
                "log10_half_life_seconds": round(math.log10(hl), 5),
                "stable_label": 1 if hl >= stable_threshold_seconds else 0,
                "stability_index": c_out["stability_index"],
                "bottleneck_stability_index": c_out["bottleneck_stability_index"],
                "mean_bond_stability_index": c_out["mean_bond_stability_index"],
                "total_hazard_rate": c_out["total_hazard_rate"],
                "max_bond_hazard_rate": c_out["max_bond_hazard_rate"],
                "mean_bond_hazard_rate": c_out["mean_bond_hazard_rate"],
                "top_hotspot": c_out["top_hotspots"][0]["bond"] if c_out["top_hotspots"] else None,
            }
        )

    families = cluster_sequence_families(base_seqs, identity_threshold=identity_threshold)
    for row, fam in zip(evaluated, families):
        row["family_id"] = fam

    # Greedy balanced assignment of whole families into `n_folds` disjoint folds
    fam_members: dict[int, list[int]] = defaultdict(list)
    for idx, fam in enumerate(families):
        fam_members[fam].append(idx)
    actual_folds = min(n_folds, len(fam_members))
    fold_sizes = [0] * actual_folds
    fam_to_fold: dict[int, int] = {}
    for fam, idxs in sorted(fam_members.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        target_fold = min(range(actual_folds), key=lambda f: (fold_sizes[f], f))
        fam_to_fold[fam] = target_fold
        fold_sizes[target_fold] += len(idxs)
    for row in evaluated:
        row["fold"] = fam_to_fold[row["family_id"]]

    # Verify zero cross-fold leakage at `identity_threshold`
    leakage_pairs = 0
    for i in range(len(evaluated)):
        for j in range(i + 1, len(evaluated)):
            if evaluated[i]["fold"] == evaluated[j]["fold"]:
                continue
            si, sj = base_seqs[i].upper(), base_seqs[j].upper()
            if (
                min(len(si), len(sj)) / max(len(si), len(sj), 1) >= identity_threshold
                and _normalized_edit_similarity(si, sj) >= identity_threshold
            ):
                leakage_pairs += 1

    scores = [r["stability_index"] for r in evaluated]
    log_hls = [r["log10_half_life_seconds"] for r in evaluated]
    labels = [r["stable_label"] for r in evaluated]

    def _summarize_metric(score_key: str) -> dict[str, Any]:
        vals = [r[score_key] for r in evaluated]
        f_vals = [sum(vals[i] for i in idxs) / len(idxs) for _, idxs in sorted(fam_members.items())]
        f_log = [sum(log_hls[i] for i in idxs) / len(idxs) for _, idxs in sorted(fam_members.items())]
        f_lbl = [1 if (10.0 ** m) >= stable_threshold_seconds else 0 for m in f_log]
        return {
            "overall_spearman_rho": spearman_rho(vals, log_hls),
            "overall_roc_auc": binary_roc_auc(vals, labels),
            "family_collapsed_spearman_rho": spearman_rho(f_vals, f_log),
            "family_collapsed_roc_auc": binary_roc_auc(f_vals, f_lbl),
        }

    all_metrics_summary = {
        key: _summarize_metric(key)
        for key in ("stability_index", "bottleneck_stability_index", "mean_bond_stability_index")
    }

    # Family-collapsed metrics (one mean point per homology family, using primary stability_index)
    fam_scores: list[float] = []
    fam_log_hls: list[float] = []
    fam_labels: list[int] = []
    for fam, idxs in sorted(fam_members.items()):
        fam_scores.append(sum(scores[i] for i in idxs) / len(idxs))
        mean_log = sum(log_hls[i] for i in idxs) / len(idxs)
        fam_log_hls.append(mean_log)
        fam_labels.append(1 if (10.0 ** mean_log) >= stable_threshold_seconds else 0)

    # Family-disjoint fold AUROCs & Spearman correlations
    fold_metrics: list[dict[str, Any]] = []
    for f in range(actual_folds):
        f_rows = [r for r in evaluated if r["fold"] == f]
        fold_metrics.append(
            {
                "fold": f,
                "n_records": len(f_rows),
                "n_families": len({r["family_id"] for r in f_rows}),
                "spearman_rho": spearman_rho(
                    [r["stability_index"] for r in f_rows],
                    [r["log10_half_life_seconds"] for r in f_rows],
                ),
                "roc_auc": binary_roc_auc(
                    [r["stability_index"] for r in f_rows],
                    [r["stable_label"] for r in f_rows],
                ),
                "bottleneck_roc_auc": binary_roc_auc(
                    [r["bottleneck_stability_index"] for r in f_rows],
                    [r["stable_label"] for r in f_rows],
                ),
            }
        )

    def _pair_concordance(groups: dict[Any, list[int]]) -> dict[str, Any]:
        conc = 0
        disc = 0
        tied = 0
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            for a_pos in range(len(idxs)):
                for b_pos in range(a_pos + 1, len(idxs)):
                    ra, rb = evaluated[idxs[a_pos]], evaluated[idxs[b_pos]]
                    if ra["half_life_seconds"] == rb["half_life_seconds"]:
                        continue
                    if abs(ra["stability_index"] - rb["stability_index"]) < 1e-6:
                        tied += 1
                        continue
                    if (ra["stability_index"] - rb["stability_index"]) * (
                        ra["half_life_seconds"] - rb["half_life_seconds"]
                    ) > 0:
                        conc += 1
                    else:
                        disc += 1
        decided = conc + disc
        return {
            "concordant": conc,
            "discordant": disc,
            "tied_prediction": tied,
            "concordance_rate": round(conc / decided, 4) if decided else None,
        }

    exact_seq_groups: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(evaluated):
        exact_seq_groups[row["base_sequence"].upper()].append(idx)

    return {
        "status": "ok",
        "compartment": comp_key,
        "n_records": len(evaluated),
        "n_families": len(fam_members),
        "identity_threshold": identity_threshold,
        "stable_threshold_seconds": stable_threshold_seconds,
        "cross_fold_leakage_pairs": leakage_pairs,
        "overall": {
            "spearman_rho": spearman_rho(scores, log_hls),
            "roc_auc": binary_roc_auc(scores, labels),
            "n_stable": sum(labels),
            "n_labile": len(labels) - sum(labels),
        },
        "family_collapsed": {
            "n_families": len(fam_members),
            "spearman_rho": spearman_rho(fam_scores, fam_log_hls),
            "roc_auc": binary_roc_auc(fam_scores, fam_labels),
        },
        "all_metrics_summary": all_metrics_summary,
        "exact_sequence_modification_pairs": _pair_concordance(exact_seq_groups),
        "within_family_matched_pairs": _pair_concordance(fam_members),
        "family_disjoint_folds": fold_metrics,
    }
