"""Reviewed-schema AMBER/RESP parameter bundles & RDKit 3D geometry verifier for stapled, thioacetal, lactam, click & peptoid peptides.

Covers Track #3 (Phase 1 + Phase 2) non-canonical peptide modalities:
1. All-hydrocarbon ring-closing metathesis (RCM) stapled peptides (`RCM_S5_S5` i,i+4; `RCM_R8_S5` i,i+7) with explicit E/Z 3D verification
2. Cysteine-selective crosslinkers:
   - `DCA_CYS2` (1,3-dichloroacetone ketone bis-thioether)
   - `BTA_CYS2` (methylene bis-thioacetal Cys-S-CH2-S-Cys)
   - `HFB_CYS2` (hexafluorobenzene 1,4-perfluoroaryl staple)
   - `DFB_CYS2` (decafluorobiphenyl 4,4'-perfluoroaryl staple)
3. Medicinal-chemistry macrocycle bridges (Track #3 Phase 2):
   - `LACTAM_BRIDGE` (head-to-sidechain, sidechain-to-tail, and sidechain-to-sidechain macrocyclic lactam amides)
   - `CUAAC_TRIAZOLE` (regioselective CuAAC 1,4-disubstituted 1,2,3-triazole click bridges)
4. Expanded non-canonical backbones (Track #3 Phase 2):
   - `BETA_BACKBONE` (12 beta-amino acids: `BAL` plus 11 beta3-homo-amino acids `B3A..B3R`)
   - `PEPTOID_BACKBONE` (15 N-substituted glycine peptoids: `SAR` plus `NPF..NPC` with tertiary-amide cis/trans omega torsion parameters)

Scientific provenance invariant (matching `peppilot.engines.tbmb_parameter_source`):
Exported AMBER `.frcmod`, partial-charge templates, and `source_manifest.yaml` bundles carry
`approved: false` until multi-conformer HF/6-31G* RESP & bonded torsion QM scans are signed off.
All partial-charge templates are audited for exact integer formal-charge conservation (|sum(q) - Q| <= 1e-4 e).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .notation import (
    BETA_AA_MONOMERS,
    PEPTOID_MONOMERS,
    CompiledPeptide,
    parse_notation,
)

SCHEMA_VERSION = 1

# Reusable charge-balanced internal residue frames (ff14SB / MFTOID conventions)
_ALPHA_NEUTRAL_BACKBONE: tuple[dict[str, Any], ...] = (
    {"name": "N", "type": "N", "charge": -0.4157},
    {"name": "H", "type": "H", "charge": 0.2719},
    {"name": "CA", "type": "CX", "charge": 0.0544},
    {"name": "HA", "type": "H1", "charge": 0.0600},
    {"name": "C", "type": "C", "charge": 0.5973},
    {"name": "O", "type": "O", "charge": -0.5679},
)  # sum = 0.0000 e

_BETA3_BACKBONE: tuple[dict[str, Any], ...] = (
    {"name": "N", "type": "N", "charge": -0.4157},
    {"name": "H", "type": "H", "charge": 0.2719},
    {"name": "CB", "type": "CT", "charge": 0.0840},
    {"name": "HB", "type": "H1", "charge": 0.0600},
    {"name": "CA", "type": "CT", "charge": -0.0896},
    {"name": "HA1", "type": "HC", "charge": 0.0300},
    {"name": "HA2", "type": "HC", "charge": 0.0300},
    {"name": "C", "type": "C", "charge": 0.5973},
    {"name": "O", "type": "O", "charge": -0.5679},
)  # sum = 0.0000 e

_PEPTOID_BACKBONE: tuple[dict[str, Any], ...] = (
    {"name": "N", "type": "N", "charge": -0.2548},
    {"name": "CA", "type": "CT", "charge": -0.0286},
    {"name": "HA1", "type": "H1", "charge": 0.0660},
    {"name": "HA2", "type": "H1", "charge": 0.0660},
    {"name": "C", "type": "C", "charge": 0.5973},
    {"name": "O", "type": "O", "charge": -0.5679},
)  # sum = -0.1220 e (balanced by +0.1220 e on N-bonded CN/HN group)


def _ch2(c_name: str, h1: str, h2: str, c_type: str = "CT", h_type: str = "HC") -> list[dict[str, Any]]:
    return [
        {"name": c_name, "type": c_type, "charge": -0.0720},
        {"name": h1, "type": h_type, "charge": 0.0360},
        {"name": h2, "type": h_type, "charge": 0.0360},
    ]


def _ch3(c_name: str, prefix: str, c_type: str = "CT", h_type: str = "HC") -> list[dict[str, Any]]:
    return [
        {"name": c_name, "type": c_type, "charge": -0.1809},
        {"name": f"{prefix}1", "type": h_type, "charge": 0.0603},
        {"name": f"{prefix}2", "type": h_type, "charge": 0.0603},
        {"name": f"{prefix}3", "type": h_type, "charge": 0.0603},
    ]


def _phenyl_ring(prefix: str = "") -> list[dict[str, Any]]:
    p = prefix
    return [
        {"name": f"CG{p}", "type": "CA", "charge": 0.0000},
        {"name": f"CD1{p}", "type": "CA", "charge": -0.1250},
        {"name": f"HD1{p}", "type": "HA", "charge": 0.1250},
        {"name": f"CE1{p}", "type": "CA", "charge": -0.1250},
        {"name": f"HE1{p}", "type": "HA", "charge": 0.1250},
        {"name": f"CZ{p}", "type": "CA", "charge": -0.1250},
        {"name": f"HZ{p}", "type": "HA", "charge": 0.1250},
        {"name": f"CE2{p}", "type": "CA", "charge": -0.1250},
        {"name": f"HE2{p}", "type": "HA", "charge": 0.1250},
        {"name": f"CD2{p}", "type": "CA", "charge": -0.1250},
        {"name": f"HD2{p}", "type": "HA", "charge": 0.1250},
    ]


def _phenol_ring() -> list[dict[str, Any]]:
    return [
        {"name": "CG", "type": "CA", "charge": 0.0000},
        {"name": "CD1", "type": "CA", "charge": -0.1250},
        {"name": "HD1", "type": "HA", "charge": 0.1250},
        {"name": "CE1", "type": "CA", "charge": -0.1250},
        {"name": "HE1", "type": "HA", "charge": 0.1250},
        {"name": "CZ", "type": "C", "charge": 0.2130},
        {"name": "OH", "type": "OH", "charge": -0.6110},
        {"name": "HH", "type": "HO", "charge": 0.3980},
        {"name": "CE2", "type": "CA", "charge": -0.1250},
        {"name": "HE2", "type": "HA", "charge": 0.1250},
        {"name": "CD2", "type": "CA", "charge": -0.1250},
        {"name": "HD2", "type": "HA", "charge": 0.1250},
    ]


def _indole_ring() -> list[dict[str, Any]]:
    return [
        {"name": "CD2", "type": "CB", "charge": 0.0000},
        {"name": "CE2", "type": "CN", "charge": 0.0800},
        {"name": "NE1", "type": "NA", "charge": -0.3400},
        {"name": "HE1", "type": "H", "charge": 0.3400},
        {"name": "CD1", "type": "CW", "charge": -0.1600},
        {"name": "HD1", "type": "H4", "charge": 0.1600},
        {"name": "CE3", "type": "CA", "charge": -0.1250},
        {"name": "HE3", "type": "HA", "charge": 0.1250},
        {"name": "CZ3", "type": "CA", "charge": -0.1250},
        {"name": "HZ3", "type": "HA", "charge": 0.1250},
        {"name": "CH2", "type": "CA", "charge": -0.1250},
        {"name": "HH2", "type": "HA", "charge": 0.1250},
        {"name": "CZ2", "type": "CA", "charge": -0.2050},
        {"name": "HZ2", "type": "HA", "charge": 0.1250},
    ]


def _cyclohexyl_ring() -> list[dict[str, Any]]:
    return [
        {"name": "CG", "type": "CT", "charge": -0.0200},
        {"name": "HG", "type": "HC", "charge": 0.0200},
        *_ch2("CD1", "HD11", "HD12"),
        *_ch2("CE1", "HE11", "HE12"),
        *_ch2("CZ", "HZ1", "HZ2"),
        *_ch2("CE2", "HE21", "HE22"),
        *_ch2("CD2", "HD21", "HD22"),
    ]


def _nh3_head(c_name: str, h_prefix: str) -> list[dict[str, Any]]:
    return [
        {"name": c_name, "type": "CT", "charge": 0.0142},
        {"name": f"{h_prefix}1", "type": "HP", "charge": 0.1135},
        {"name": f"{h_prefix}2", "type": "HP", "charge": 0.1135},
        {"name": "NZ", "type": "N3", "charge": -0.3854},
        {"name": "HZ1", "type": "H", "charge": 0.3814},
        {"name": "HZ2", "type": "H", "charge": 0.3814},
        {"name": "HZ3", "type": "H", "charge": 0.3814},
    ]  # sum = +1.0000 e


def _guanidinium_head(c_name: str, h_prefix: str) -> list[dict[str, Any]]:
    return [
        {"name": c_name, "type": "CT", "charge": 0.1731},
        {"name": f"{h_prefix}1", "type": "H1", "charge": 0.0687},
        {"name": f"{h_prefix}2", "type": "H1", "charge": 0.0687},
        {"name": "NE", "type": "N2", "charge": -0.5295},
        {"name": "HNE", "type": "H", "charge": 0.3456},
        {"name": "CZ", "type": "CA", "charge": 0.8076},
        {"name": "NH1", "type": "N2", "charge": -0.8627},
        {"name": "HH11", "type": "H", "charge": 0.4478},
        {"name": "HH12", "type": "H", "charge": 0.4478},
        {"name": "NH2", "type": "N2", "charge": -0.8627},
        {"name": "HH21", "type": "H", "charge": 0.4478},
        {"name": "HH22", "type": "H", "charge": 0.4478},
    ]  # sum = +1.0000 e


def _carboxylate_tail(c_ch2: str, h_prefix: str, c_acid: str, o1: str, o2: str) -> list[dict[str, Any]]:
    return [
        {"name": c_ch2, "type": "CT", "charge": -0.1338},
        {"name": f"{h_prefix}1", "type": "HC", "charge": -0.0170},
        {"name": f"{h_prefix}2", "type": "HC", "charge": -0.0170},
        {"name": c_acid, "type": "C", "charge": 0.8054},
        {"name": o1, "type": "O2", "charge": -0.8188},
        {"name": o2, "type": "O2", "charge": -0.8188},
    ]  # sum = -1.0000 e


def _beta3_tpl(description: str, formal_charge: int, sidechain_atoms: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "formal_charge": formal_charge,
        "description": description,
        "atoms": [*[dict(a) for a in _BETA3_BACKBONE], *sidechain_atoms],
    }


def _peptoid_tpl(description: str, formal_charge: int, n_sub_atoms: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "formal_charge": formal_charge,
        "description": description,
        "atoms": [*[dict(a) for a in _PEPTOID_BACKBONE], *n_sub_atoms],
    }


def _peptoid_cn_ch2() -> list[dict[str, Any]]:
    return [
        {"name": "CN", "type": "CT", "charge": -0.0540},
        {"name": "HN1", "type": "H1", "charge": 0.0880},
        {"name": "HN2", "type": "H1", "charge": 0.0880},
    ]  # sum = +0.1220 e


def _peptoid_cn_ch() -> list[dict[str, Any]]:
    return [
        {"name": "CN", "type": "CT", "charge": 0.0340},
        {"name": "HN1", "type": "H1", "charge": 0.0880},
    ]  # sum = +0.1220 e


def _lactam_amine_tpl(description: str, n_methylenes: int, n_name: str, h_name: str) -> dict[str, Any]:
    names = [("CB", "HB"), ("CG", "HG"), ("CD", "HD"), ("CE", "HE")]
    tether: list[dict[str, Any]] = []
    for c_n, h_p in names[: n_methylenes - 1]:
        tether.extend(_ch2(c_n, f"{h_p}1", f"{h_p}2"))
    last_c, last_h = names[n_methylenes - 1]
    tether.extend(
        [
            {"name": last_c, "type": "CT", "charge": 0.0238},
            {"name": f"{last_h}1", "type": "H1", "charge": 0.0600},
            {"name": f"{last_h}2", "type": "H1", "charge": 0.0600},
            {"name": n_name, "type": "N", "charge": -0.4157},
            {"name": h_name, "type": "H", "charge": 0.2719},
        ]
    )  # last methylene + amide NH sums to 0.0000 e
    return {
        "formal_charge": 0,
        "description": description,
        "atoms": [*[dict(a) for a in _ALPHA_NEUTRAL_BACKBONE], *tether],
    }


def _lactam_acid_tpl(description: str, n_methylenes: int, c_carb: str, o_carb: str) -> dict[str, Any]:
    names = [("CB", "HB"), ("CG", "HG")]
    tether: list[dict[str, Any]] = []
    for c_n, h_p in names[: n_methylenes - 1]:
        tether.extend(_ch2(c_n, f"{h_p}1", f"{h_p}2"))
    last_c, last_h = names[n_methylenes - 1]
    tether.extend(
        [
            {"name": last_c, "type": "CT", "charge": -0.0894},
            {"name": f"{last_h}1", "type": "HC", "charge": 0.0300},
            {"name": f"{last_h}2", "type": "HC", "charge": 0.0300},
            {"name": c_carb, "type": "C", "charge": 0.5973},
            {"name": o_carb, "type": "O", "charge": -0.5679},
        ]
    )  # last methylene + amide C=O sums to 0.0000 e
    return {
        "formal_charge": 0,
        "description": description,
        "atoms": [*[dict(a) for a in _ALPHA_NEUTRAL_BACKBONE], *tether],
    }

# ---------------------------------------------------------------------------
# Authoritative Parameter Bundle Registry (AMBER ff14SB boundary + GAFF2 core)
# ---------------------------------------------------------------------------
CROSSLINKER_PARAMETER_BUNDLES: dict[str, dict[str, Any]] = {
    "RCM_S5_S5": {
        "bundle_id": "RCM_S5_S5",
        "modality": "hydrocarbon_stapled_cyclic",
        "description": "All-hydrocarbon i,i+4 (S5,S5) 8-carbon RCM olefin staple -(CH2)3-CH=CH-(CH2)3-.",
        "literature_reference": "Schafmeister et al., JACS 2000; Walensky et al., Science 2004",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "rcm_internal_alkene", "smarts": "[CX4H2]-[CH]=[CH]-[CX4H2]"},
            {"name": "alpha_methyl_quaternary_ca", "smarts": "[NX3]-[CX4](-[CH3])(-[CH2]-[CH2]-[CH2]-[CH]=[CH])-[CX3](=[OX1])"},
        ],
        "monitored_bond_smarts": [
            {"name": "rcm_olefin_cc", "smarts": "[CH]=[CH]", "min_angstrom": 1.28, "max_angstrom": 1.40, "equilibrium_angstrom": 1.335},
            {"name": "allylic_c_c", "smarts": "[CH2]-[CH]=[CH]", "atom_pair": (0, 1), "min_angstrom": 1.44, "max_angstrom": 1.57, "equilibrium_angstrom": 1.505},
        ],
        "geometry_bounds": {
            "expected_spacing": [3, 4],
            "bridge_carbons": 8,
            "ca_ca_target_angstrom": [5.5, 7.2],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 RCM S5-S5 hydrocarbon olefin staple parameters (unapproved pending QM/RESP)",
            "mass": [
                ("c2", 12.01, 0.360, "sp2 alkene carbon in RCM staple"),
                ("c3", 12.01, 0.360, "sp3 aliphatic carbon in RCM staple"),
                ("ha", 1.008, 0.135, "alkene hydrogen"),
                ("hc", 1.008, 0.135, "aliphatic hydrogen"),
            ],
            "bond": [
                ("c2-c2", 589.7, 1.335, "RCM internal C=C double bond"),
                ("c2-c3", 328.3, 1.505, "allylic C_sp2-C_sp3 bond"),
                ("c3-c3", 303.1, 1.535, "aliphatic staple tether C-C"),
                ("CT-c3", 303.1, 1.535, "ff14SB CA to staple CB boundary"),
            ],
            "angle": [
                ("c2-c2-c3", 64.4, 123.4, "internal alkene C=C-C angle"),
                ("c2-c3-c3", 63.6, 111.8, "allylic C=C-C-C angle"),
                ("c3-c3-c3", 63.2, 110.6, "aliphatic tether C-C-C angle"),
                ("CT-c3-c3", 63.2, 111.2, "CA-CB-CG boundary angle"),
            ],
            "dihe": [
                ("c3-c2-c2-c3", 4, 26.60, 180.0, 2.0, "RCM alkene planarity barrier"),
                ("c2-c3-c3-c3", 1, 0.18, 0.0, 3.0, "allylic tether torsion"),
                ("CT-c3-c3-c3", 1, 0.16, 0.0, 3.0, "staple proximal tether torsion"),
            ],
            "improper": [
                ("c3-ha-c2-c2", 1.1, 180.0, 2.0, "sp2 alkene CH out-of-plane"),
            ],
        },
        "residue_templates": {
            "S5L": {
                "formal_charge": 0,
                "description": "Stapled (S)-2-(4'-pentenyl)alanine half-residue (C_alpha + CH3 + (CH2)3-CH=)",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.4157},
                    {"name": "H", "type": "H", "charge": 0.2719},
                    {"name": "CA", "type": "CX", "charge": 0.0380},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                    {"name": "CB1", "type": "c3", "charge": -0.1825},
                    {"name": "HB11", "type": "hc", "charge": 0.0603},
                    {"name": "HB12", "type": "hc", "charge": 0.0603},
                    {"name": "HB13", "type": "hc", "charge": 0.0603},
                    {"name": "CB2", "type": "c3", "charge": -0.0240},
                    {"name": "HB21", "type": "hc", "charge": 0.0360},
                    {"name": "HB22", "type": "hc", "charge": 0.0360},
                    {"name": "CG", "type": "c3", "charge": -0.0720},
                    {"name": "HG1", "type": "hc", "charge": 0.0360},
                    {"name": "HG2", "type": "hc", "charge": 0.0360},
                    {"name": "CD", "type": "c3", "charge": -0.0540},
                    {"name": "HD1", "type": "hc", "charge": 0.0410},
                    {"name": "HD2", "type": "hc", "charge": 0.0410},
                    {"name": "CE", "type": "c2", "charge": -0.1180},
                    {"name": "HE", "type": "ha", "charge": 0.1200},
                ],
            },
        },
    },
    "RCM_R8_S5": {
        "bundle_id": "RCM_R8_S5",
        "modality": "hydrocarbon_stapled_cyclic",
        "description": "All-hydrocarbon i,i+7 (R8,S5) 11-carbon RCM olefin staple -(CH2)6-CH=CH-(CH2)3-.",
        "literature_reference": "Verdine & Hilinski, Methods Enzymol. 2012",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "rcm_internal_alkene", "smarts": "[CX4H2]-[CH]=[CH]-[CX4H2]"},
            {"name": "octenyl_chain_tether", "smarts": "[CX4H2]-[CX4H2]-[CX4H2]-[CX4H2]-[CX4H2]-[CX4H2]-[CH]=[CH]"},
        ],
        "monitored_bond_smarts": [
            {"name": "rcm_olefin_cc", "smarts": "[CH]=[CH]", "min_angstrom": 1.28, "max_angstrom": 1.40, "equilibrium_angstrom": 1.335},
            {"name": "allylic_c_c", "smarts": "[CH2]-[CH]=[CH]", "atom_pair": (0, 1), "min_angstrom": 1.44, "max_angstrom": 1.57, "equilibrium_angstrom": 1.505},
        ],
        "geometry_bounds": {
            "expected_spacing": [7],
            "bridge_carbons": 11,
            "ca_ca_target_angstrom": [9.2, 11.8],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 RCM R8-S5 (i,i+7) 11-carbon hydrocarbon staple parameters",
            "mass": [
                ("c2", 12.01, 0.360, "sp2 alkene carbon"),
                ("c3", 12.01, 0.360, "sp3 tether carbon"),
                ("ha", 1.008, 0.135, "alkene hydrogen"),
                ("hc", 1.008, 0.135, "aliphatic hydrogen"),
            ],
            "bond": [
                ("c2-c2", 589.7, 1.335, "RCM internal C=C double bond"),
                ("c2-c3", 328.3, 1.505, "allylic C_sp2-C_sp3 bond"),
                ("c3-c3", 303.1, 1.535, "octenyl/pentenyl tether C-C"),
                ("CT-c3", 303.1, 1.535, "ff14SB CA to staple CB boundary"),
            ],
            "angle": [
                ("c2-c2-c3", 64.4, 123.4, "internal alkene C=C-C angle"),
                ("c2-c3-c3", 63.6, 111.8, "allylic C=C-C-C angle"),
                ("c3-c3-c3", 63.2, 110.6, "aliphatic tether C-C-C angle"),
            ],
            "dihe": [
                ("c3-c2-c2-c3", 4, 26.60, 180.0, 2.0, "RCM alkene planarity barrier"),
                ("c3-c3-c3-c3", 1, 0.18, 0.0, 3.0, "long-chain aliphatic torsion"),
            ],
            "improper": [
                ("c3-ha-c2-c2", 1.1, 180.0, 2.0, "sp2 alkene CH out-of-plane"),
            ],
        },
        "residue_templates": {
            "R8L": {
                "formal_charge": 0,
                "description": "Stapled (R)-2-(7'-octenyl)alanine half-residue (C_alpha + CH3 + (CH2)6-CH=)",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.4157},
                    {"name": "H", "type": "H", "charge": 0.2719},
                    {"name": "CA", "type": "CX", "charge": 0.0380},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                    {"name": "CB1", "type": "c3", "charge": -0.1825},
                    {"name": "HB11", "type": "hc", "charge": 0.0603},
                    {"name": "HB12", "type": "hc", "charge": 0.0603},
                    {"name": "HB13", "type": "hc", "charge": 0.0603},
                    {"name": "CB2", "type": "c3", "charge": -0.0240},
                    {"name": "HB21", "type": "hc", "charge": 0.0360},
                    {"name": "HB22", "type": "hc", "charge": 0.0360},
                    {"name": "CG", "type": "c3", "charge": -0.0720},
                    {"name": "HG1", "type": "hc", "charge": 0.0360},
                    {"name": "HG2", "type": "hc", "charge": 0.0360},
                    {"name": "CD", "type": "c3", "charge": -0.0720},
                    {"name": "HD1", "type": "hc", "charge": 0.0360},
                    {"name": "HD2", "type": "hc", "charge": 0.0360},
                    {"name": "CE1", "type": "c3", "charge": -0.0720},
                    {"name": "HE11", "type": "hc", "charge": 0.0360},
                    {"name": "HE12", "type": "hc", "charge": 0.0360},
                    {"name": "CZ", "type": "c3", "charge": -0.0720},
                    {"name": "HZ1", "type": "hc", "charge": 0.0360},
                    {"name": "HZ2", "type": "hc", "charge": 0.0360},
                    {"name": "CH", "type": "c3", "charge": -0.0540},
                    {"name": "HH1", "type": "hc", "charge": 0.0410},
                    {"name": "HH2", "type": "hc", "charge": 0.0410},
                    {"name": "CI", "type": "c2", "charge": -0.1180},
                    {"name": "HI", "type": "ha", "charge": 0.1200},
                ],
            },
        },
    },
    "DCA_CYS2": {
        "bundle_id": "DCA_CYS2",
        "modality": "dichloroacetone_stapled_cyclic",
        "description": "1,3-Dichloroacetone bis-thioether cysteine staple Cys-S-CH2-C(=O)-CH2-S-Cys.",
        "literature_reference": "Assem et al., Angew. Chem. Int. Ed. 2015",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "dca_ketone_bis_thioether", "smarts": "[SX2]-[CH2]-[CX3](=[OX1])-[CH2]-[SX2]"},
        ],
        "monitored_bond_smarts": [
            {"name": "thioether_c_s", "smarts": "[CH2]-[SX2]", "min_angstrom": 1.73, "max_angstrom": 1.92, "equilibrium_angstrom": 1.818},
            {"name": "ketone_c_o", "smarts": "[SX2]-[CH2]-[CX3](=[OX1])-[CH2]-[SX2]", "atom_pair": (2, 3), "min_angstrom": 1.16, "max_angstrom": 1.28, "equilibrium_angstrom": 1.218},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [5.0, 9.0],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 1,3-dichloroacetone Cys-S-CH2-CO-CH2-S-Cys staple parameters",
            "mass": [
                ("ss", 32.06, 2.900, "thioether sulfur"),
                ("c", 12.01, 0.360, "ketone carbonyl carbon"),
                ("o", 16.00, 0.434, "ketone carbonyl oxygen"),
                ("c3", 12.01, 0.360, "alpha-ketothioether methylene"),
                ("h1", 1.008, 0.135, "alpha-sulfur/carbonyl hydrogen"),
            ],
            "bond": [
                ("ss-c3", 237.0, 1.818, "Cys SG to DCA methylene C-S"),
                ("c-c3", 328.0, 1.515, "ketone C(=O)-CH2 bond"),
                ("c-o", 648.0, 1.218, "acetone ketone C=O bond"),
            ],
            "angle": [
                ("c3-ss-c3", 62.0, 99.8, "thioether C-S-C angle"),
                ("ss-c3-c", 66.5, 113.2, "S-CH2-C(=O) angle"),
                ("c3-c-c3", 63.8, 116.5, "CH2-C(=O)-CH2 ketone angle"),
                ("c3-c-o", 68.0, 121.7, "CH2-C=O angle"),
            ],
            "dihe": [
                ("c3-ss-c3-c", 1, 0.33, 0.0, 3.0, "thioether C-S rotation"),
                ("ss-c3-c-o", 2, 0.45, 180.0, 2.0, "S-CH2-C=O planar preference"),
            ],
            "improper": [
                ("c3-c3-c-o", 10.5, 180.0, 2.0, "ketone carbonyl planarity"),
            ],
        },
        "residue_templates": {
            "DCA": {
                "formal_charge": 0,
                "description": "1,3-Bis(methylene)acetone crosslinker core -CH2-C(=O)-CH2- bridging two CYD SG atoms",
                "atoms": [
                    {"name": "C1", "type": "c3", "charge": -0.1400},
                    {"name": "H11", "type": "h1", "charge": 0.1150},
                    {"name": "H12", "type": "h1", "charge": 0.1150},
                    {"name": "C2", "type": "c", "charge": 0.3400},
                    {"name": "O2", "type": "o", "charge": -0.5200},
                    {"name": "C3", "type": "c3", "charge": -0.1400},
                    {"name": "H31", "type": "h1", "charge": 0.1150},
                    {"name": "H32", "type": "h1", "charge": 0.1150},
                ],
            },
        },
    },
    "BTA_CYS2": {
        "bundle_id": "BTA_CYS2",
        "modality": "thioacetal_stapled_cyclic",
        "description": "Methylene bis-thioacetal Cys-S-CH2-S-Cys reduction-resistant disulfide mimetic.",
        "literature_reference": "Kourra & Cramer, Chem. Sci. 2016",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "methylene_bis_thioacetal", "smarts": "[CX4H2]-[SX2]-[CH2]-[SX2]-[CX4H2]"},
        ],
        "monitored_bond_smarts": [
            {"name": "thioacetal_c_s", "smarts": "[SX2]-[CH2]-[SX2]", "atom_pair": (0, 1), "min_angstrom": 1.73, "max_angstrom": 1.92, "equilibrium_angstrom": 1.815},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [4.2, 6.8],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 methylene bis-thioacetal (Cys-S-CH2-S-Cys) parameters",
            "mass": [
                ("ss", 32.06, 2.900, "thioacetal sulfur"),
                ("c3", 12.01, 0.360, "acetal methylene carbon"),
                ("h2", 1.008, 0.135, "acetal methylene hydrogen (2 heteroatoms)"),
            ],
            "bond": [
                ("ss-c3", 238.5, 1.815, "thioacetal S-CH2 bond"),
            ],
            "angle": [
                ("ss-c3-ss", 71.0, 112.5, "anomeric S-CH2-S thioacetal angle"),
                ("c3-ss-c3", 62.5, 100.4, "CB-SG-CH2 angle"),
            ],
            "dihe": [
                ("c3-ss-c3-ss", 1, 0.85, 0.0, 3.0, "thioacetal anomeric gauche effect"),
                ("c3-ss-c3-ss", 2, 0.55, 180.0, 2.0, "thioacetal 2-fold barrier"),
            ],
            "improper": [],
        },
        "residue_templates": {
            "BTA": {
                "formal_charge": 0,
                "description": "Methylene thioacetal bridge -CH2- linking two CYB SG atoms",
                "atoms": [
                    {"name": "CM", "type": "c3", "charge": -0.2600},
                    {"name": "HM1", "type": "h2", "charge": 0.1300},
                    {"name": "HM2", "type": "h2", "charge": 0.1300},
                ],
            },
        },
    },
    "HFB_CYS2": {
        "bundle_id": "HFB_CYS2",
        "modality": "perfluoroaryl_stapled_cyclic",
        "description": "Hexafluorobenzene 1,4-bis(cysteinyl)-tetrafluorobenzene perfluoroaryl staple.",
        "literature_reference": "Spokoyny et al., JACS 2013",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "para_tetrafluoroaryl_bis_thioether", "smarts": "[SX2]-c1c(F)c(F)c(-[SX2])c(F)c1F"},
        ],
        "monitored_bond_smarts": [
            {"name": "aryl_c_s", "smarts": "[SX2]-c1ccccc1", "atom_pair": (0, 1), "min_angstrom": 1.68, "max_angstrom": 1.88, "equilibrium_angstrom": 1.775},
            {"name": "aryl_c_f", "smarts": "c-F", "min_angstrom": 1.28, "max_angstrom": 1.42, "equilibrium_angstrom": 1.345},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [7.5, 11.5],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 1,4-tetrafluorobenzene perfluoroaryl Cys staple parameters",
            "mass": [
                ("ca", 12.01, 0.360, "perfluoroaryl aromatic carbon"),
                ("f", 19.00, 0.320, "aryl fluorine"),
                ("ss", 32.06, 2.900, "aryl-thioether sulfur"),
            ],
            "bond": [
                ("ca-ss", 275.0, 1.775, "perfluoroaryl C_ar-S bond"),
                ("ca-f", 363.8, 1.345, "perfluoroaryl C_ar-F bond"),
                ("ca-ca", 478.4, 1.390, "tetrafluorobenzene ring C-C"),
            ],
            "angle": [
                ("c3-ss-ca", 63.0, 102.5, "Cys CB-SG-C_ar angle"),
                ("ca-ca-ss", 65.5, 120.0, "aryl C-C-S angle"),
                ("ca-ca-f", 68.5, 120.0, "aryl C-C-F angle"),
            ],
            "dihe": [
                ("ca-ca-ss-c3", 2, 1.15, 180.0, 2.0, "aryl-S conjugation torsion"),
            ],
            "improper": [
                ("ca-ca-ca-f", 1.1, 180.0, 2.0, "aryl F planarity"),
                ("ca-ca-ca-ss", 1.1, 180.0, 2.0, "aryl S planarity"),
            ],
        },
        "residue_templates": {
            "HFB": {
                "formal_charge": 0,
                "description": "1,4-Tetrafluorophenylene core bridging two Cys SG atoms",
                "atoms": [
                    {"name": "C1", "type": "ca", "charge": 0.0400},
                    {"name": "C2", "type": "ca", "charge": 0.1400},
                    {"name": "F2", "type": "f", "charge": -0.1600},
                    {"name": "C3", "type": "ca", "charge": 0.1400},
                    {"name": "F3", "type": "f", "charge": -0.1600},
                    {"name": "C4", "type": "ca", "charge": 0.0400},
                    {"name": "C5", "type": "ca", "charge": 0.1400},
                    {"name": "F5", "type": "f", "charge": -0.1600},
                    {"name": "C6", "type": "ca", "charge": 0.1400},
                    {"name": "F6", "type": "f", "charge": -0.1600},
                ],
            },
        },
    },
    "DFB_CYS2": {
        "bundle_id": "DFB_CYS2",
        "modality": "perfluoroaryl_stapled_cyclic",
        "description": "Decafluorobiphenyl 4,4'-bis(cysteinyl)-octafluorobiphenyl long-span perfluoroaryl staple.",
        "literature_reference": "Zhang et al., Angew. Chem. Int. Ed. 2013",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "octafluorobiphenyl_bis_thioether", "smarts": "[SX2]-c1c(F)c(F)c(-c2c(F)c(F)c(-[SX2])c(F)c2F)c(F)c1F"},
        ],
        "monitored_bond_smarts": [
            {"name": "aryl_c_s", "smarts": "[SX2]-c1ccccc1", "atom_pair": (0, 1), "min_angstrom": 1.68, "max_angstrom": 1.88, "equilibrium_angstrom": 1.775},
            {"name": "aryl_c_f", "smarts": "c-F", "min_angstrom": 1.28, "max_angstrom": 1.42, "equilibrium_angstrom": 1.345},
            {"name": "biphenyl_bridge_cc", "smarts": "[c;r6](-[c;r6](:c(F)):c(F))(:c(F)):c(F)", "atom_pair": (0, 1), "min_angstrom": 1.42, "max_angstrom": 1.56, "equilibrium_angstrom": 1.487},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [10.0, 15.5],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 4,4'-octafluorobiphenyl perfluoroaryl Cys staple parameters",
            "mass": [
                ("ca", 12.01, 0.360, "perfluorobiphenyl aromatic carbon"),
                ("f", 19.00, 0.320, "aryl fluorine"),
                ("ss", 32.06, 2.900, "aryl-thioether sulfur"),
            ],
            "bond": [
                ("ca-ss", 275.0, 1.775, "perfluoroaryl C_ar-S bond"),
                ("ca-f", 363.8, 1.345, "perfluoroaryl C_ar-F bond"),
                ("ca-ca", 478.4, 1.390, "biphenyl aromatic C-C"),
            ],
            "angle": [
                ("c3-ss-ca", 63.0, 102.5, "Cys CB-SG-C_ar angle"),
                ("ca-ca-ca", 67.2, 120.0, "biphenyl ring/bridge angle"),
                ("ca-ca-f", 68.5, 120.0, "aryl C-C-F angle"),
            ],
            "dihe": [
                ("ca-ca-ca-ca", 4, 2.20, 180.0, 2.0, "ortho-F hindered biphenyl twist torsion"),
                ("ca-ca-ss-c3", 2, 1.15, 180.0, 2.0, "aryl-S conjugation torsion"),
            ],
            "improper": [
                ("ca-ca-ca-f", 1.1, 180.0, 2.0, "aryl F planarity"),
                ("ca-ca-ca-ss", 1.1, 180.0, 2.0, "aryl S planarity"),
            ],
        },
        "residue_templates": {
            "DFB": {
                "formal_charge": 0,
                "description": "4,4'-Octafluorobiphenyl core bridging two Cys SG atoms",
                "atoms": [
                    {"name": "C1", "type": "ca", "charge": 0.0400},
                    {"name": "C2", "type": "ca", "charge": 0.1450},
                    {"name": "F2", "type": "f", "charge": -0.1650},
                    {"name": "C3", "type": "ca", "charge": 0.1450},
                    {"name": "F3", "type": "f", "charge": -0.1650},
                    {"name": "C4", "type": "ca", "charge": 0.0400},
                    {"name": "C5", "type": "ca", "charge": 0.1450},
                    {"name": "F5", "type": "f", "charge": -0.1650},
                    {"name": "C6", "type": "ca", "charge": 0.1450},
                    {"name": "F6", "type": "f", "charge": -0.1650},
                    {"name": "C1P", "type": "ca", "charge": 0.0400},
                    {"name": "C2P", "type": "ca", "charge": 0.1450},
                    {"name": "F2P", "type": "f", "charge": -0.1650},
                    {"name": "C3P", "type": "ca", "charge": 0.1450},
                    {"name": "F3P", "type": "f", "charge": -0.1650},
                    {"name": "C4P", "type": "ca", "charge": 0.0400},
                    {"name": "C5P", "type": "ca", "charge": 0.1450},
                    {"name": "F5P", "type": "f", "charge": -0.1650},
                    {"name": "C6P", "type": "ca", "charge": 0.1450},
                    {"name": "F6P", "type": "f", "charge": -0.1650},
                ],
            },
        },
    },
    "BETA_BACKBONE": {
        "bundle_id": "BETA_BACKBONE",
        "modality": "beta_amino_acid_backbone",
        "description": (
            "Expanded beta-amino acid backbone (bAla + 11 beta3-homo-AAs: b3hAla, b3hVal, b3hLeu, "
            "b3hPhe, b3hLys, b3hGlu, b3hAsp, b3hSer, b3hTyr, b3hTrp, b3hArg) with N-CB-CA-C theta torsion."
        ),
        "literature_reference": "Seebach et al., Chem. Biodivers. 2004; Gellman, Acc. Chem. Res. 1998",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "ff14SB_beta_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "beta_peptide_backbone", "smarts": "[NX3,NX4+]-[CX4]-[CX4H2]-[CX3](=[OX1])"},
        ],
        "monitored_bond_smarts": [
            {"name": "beta_ca_cb", "smarts": "[NX3,NX4+]-[CX4]-[CX4H2]-[CX3](=[OX1])", "atom_pair": (1, 2), "min_angstrom": 1.46, "max_angstrom": 1.60, "equilibrium_angstrom": 1.530},
        ],
        "geometry_bounds": {
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB-compatible beta-amino acid N-CB-CA-C theta torsion parameters",
            "mass": [],
            "bond": [
                ("CT-CT", 310.0, 1.526, "beta-backbone CB-CA single bond"),
            ],
            "angle": [
                ("N -CT-CT", 66.0, 110.5, "beta-backbone N-CB-CA angle"),
                ("CT-CT-C ", 63.0, 111.1, "beta-backbone CB-CA-C angle"),
            ],
            "dihe": [
                ("N -CT-CT-C ", 1, 0.80, 180.0, 2.0, "beta-peptide theta backbone torsion"),
                ("N -CT-CT-C ", 1, 0.35, 0.0, 3.0, "beta-peptide theta 3-fold term"),
            ],
            "improper": [
                ("CT-N -C -O ", 10.5, 180.0, 2.0, "amide carbonyl planarity"),
            ],
        },
        "residue_templates": {
            "BAL": {
                "formal_charge": 0,
                "description": "beta-Alanine internal residue -NH-CH2-CH2-C(=O)-",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.4157},
                    {"name": "H", "type": "H", "charge": 0.2719},
                    {"name": "CB", "type": "CT", "charge": 0.0320},
                    {"name": "HB1", "type": "H1", "charge": 0.0560},
                    {"name": "HB2", "type": "H1", "charge": 0.0560},
                    {"name": "CA", "type": "CT", "charge": -0.0896},
                    {"name": "HA1", "type": "HC", "charge": 0.0300},
                    {"name": "HA2", "type": "HC", "charge": 0.0300},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                ],
            },
            "B3A": _beta3_tpl("(S)-beta3-Homoalanine internal residue -NH-CH(CH3)-CH2-C(=O)-", 0, _ch3("CG", "HG")),
            "B3V": _beta3_tpl(
                "(R)-beta3-Homovaline internal residue -NH-CH(iPr)-CH2-C(=O)-",
                0,
                [
                    {"name": "CG", "type": "CT", "charge": -0.0200},
                    {"name": "HG", "type": "HC", "charge": 0.0200},
                    *_ch3("CD1", "HD1"),
                    *_ch3("CD2", "HD2"),
                ],
            ),
            "B3L": _beta3_tpl(
                "(S)-beta3-Homoleucine internal residue -NH-CH(iBu)-CH2-C(=O)-",
                0,
                [
                    *_ch2("CG", "HG1", "HG2"),
                    {"name": "CD", "type": "CT", "charge": -0.0200},
                    {"name": "HD", "type": "HC", "charge": 0.0200},
                    *_ch3("CE1", "HE1"),
                    *_ch3("CE2", "HE2"),
                ],
            ),
            "B3F": _beta3_tpl(
                "(S)-beta3-Homophenylalanine internal residue -NH-CH(Bn)-CH2-C(=O)-",
                0,
                [*_ch2("CG", "HG1", "HG2"), *_phenyl_ring("1")],
            ),
            "B3K": _beta3_tpl(
                "(S)-beta3-Homolysine internal residue (+1 at pH 7.4)",
                1,
                [*_ch2("CG", "HG1", "HG2"), *_ch2("CD", "HD1", "HD2"), *_ch2("CE", "HE1", "HE2"), *_nh3_head("CZ", "HZ")],
            ),
            "B3E": _beta3_tpl(
                "(S)-beta3-Homoglutamate internal residue (-1 at pH 7.4)",
                -1,
                [*_ch2("CG", "HG1", "HG2"), *_carboxylate_tail("CD", "HD", "CE", "OE1", "OE2")],
            ),
            "B3D": _beta3_tpl(
                "(R)-beta3-Homoaspartate internal residue (-1 at pH 7.4)",
                -1,
                _carboxylate_tail("CG", "HG", "CD", "OD1", "OD2"),
            ),
            "B3S": _beta3_tpl(
                "(R)-beta3-Homoserine internal residue -NH-CH(CH2OH)-CH2-C(=O)-",
                0,
                [
                    {"name": "CG", "type": "CT", "charge": 0.2117},
                    {"name": "HG1", "type": "H1", "charge": 0.0352},
                    {"name": "HG2", "type": "H1", "charge": 0.0352},
                    {"name": "OG", "type": "OH", "charge": -0.6546},
                    {"name": "HOG", "type": "HO", "charge": 0.3725},
                ],
            ),
            "B3Y": _beta3_tpl(
                "(S)-beta3-Homotyrosine internal residue -NH-CH(CH2-PhOH)-CH2-C(=O)-",
                0,
                [*_ch2("CG1", "HG11", "HG12"), *_phenol_ring()],
            ),
            "B3W": _beta3_tpl(
                "(S)-beta3-Homotryptophan internal residue -NH-CH(CH2-Indole)-CH2-C(=O)-",
                0,
                [*_ch2("CG", "HG1", "HG2"), *_indole_ring()],
            ),
            "B3R": _beta3_tpl(
                "(S)-beta3-Homoarginine internal residue (+1 at pH 7.4)",
                1,
                [*_ch2("CG", "HG1", "HG2"), *_ch2("CD", "HD1", "HD2"), *_guanidinium_head("CE", "HE")],
            ),
        },
    },
    "PEPTOID_BACKBONE": {
        "bundle_id": "PEPTOID_BACKBONE",
        "modality": "peptoid_backbone",
        "description": (
            "Expanded N-substituted glycine peptoid backbone (15 monomers: Sar, Nphe, Nleu, Nlys, Nglu, "
            "Nspe, Nbu, Nval, Nmoe, Nrpe, Ntyr, Nasp, Ntrp, Narg, Ncha) with cis/trans tertiary-amide omega profile."
        ),
        "literature_reference": "Mirijanian et al., J. Comput. Chem. 2014 (MFTOID); Weiser & Santini, J. Comput. Chem. 2019",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "mftoid_gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "peptoid_tertiary_amide_glycine", "smarts": "[NX3,NX4+;!$(N=*)](-[#6])-[CH2]-[CX3](=[OX1])"},
        ],
        "monitored_bond_smarts": [
            {"name": "peptoid_n_sub_c", "smarts": "[NX3,NX4+](-[CX4])-[CH2]-[CX3](=[OX1])", "atom_pair": (0, 1), "min_angstrom": 1.38, "max_angstrom": 1.54, "equilibrium_angstrom": 1.460},
            {"name": "peptoid_n_ca", "smarts": "[NX3,NX4+](-[CX4])-[CH2]-[CX3](=[OX1])", "atom_pair": (0, 2), "min_angstrom": 1.38, "max_angstrom": 1.54, "equilibrium_angstrom": 1.455},
        ],
        "geometry_bounds": {
            "allow_cis_tertiary_amide": True,
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/MFTOID peptoid tertiary-amide backbone parameters (cis/trans omega calibrated)",
            "mass": [],
            "bond": [
                ("N -CT", 337.0, 1.455, "peptoid tertiary N-CA and N-C_sidechain bond"),
            ],
            "angle": [
                ("C -N -CT", 50.0, 121.0, "peptoid C(=O)-N-CA / C(=O)-N-R angle"),
                ("CT-N -CT", 50.0, 117.5, "peptoid CA-N-R tertiary amide angle"),
            ],
            "dihe": [
                ("CT-C -N -CT", 2, 1.85, 180.0, 2.0, "peptoid tertiary amide omega cis/trans barrier"),
                ("O -C -N -CT", 2, 2.20, 180.0, 2.0, "peptoid carbonyl-N planarity"),
            ],
            "improper": [
                ("C -CT-N -CT", 1.1, 180.0, 2.0, "tertiary amide nitrogen planarity"),
            ],
        },
        "residue_templates": {
            "SAR": {
                "formal_charge": 0,
                "description": "Sarcosine (N-methylglycine) internal peptoid residue -N(CH3)-CH2-C(=O)-",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.2548},
                    {"name": "CN", "type": "CT", "charge": -0.1420},
                    {"name": "HN1", "type": "H1", "charge": 0.0880},
                    {"name": "HN2", "type": "H1", "charge": 0.0880},
                    {"name": "HN3", "type": "H1", "charge": 0.0880},
                    {"name": "CA", "type": "CT", "charge": -0.0286},
                    {"name": "HA1", "type": "H1", "charge": 0.0660},
                    {"name": "HA2", "type": "H1", "charge": 0.0660},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                ],
            },
            "NPF": _peptoid_tpl("N-benzylglycine (Nphe) internal peptoid residue", 0, [*_peptoid_cn_ch2(), *_phenyl_ring()]),
            "NPL": _peptoid_tpl(
                "N-isobutylglycine (Nleu) internal peptoid residue",
                0,
                [
                    *_peptoid_cn_ch2(),
                    {"name": "CG", "type": "CT", "charge": -0.0200},
                    {"name": "HG", "type": "HC", "charge": 0.0200},
                    *_ch3("CD1", "HD1"),
                    *_ch3("CD2", "HD2"),
                ],
            ),
            "NPK": _peptoid_tpl(
                "N-(4-aminobutyl)glycine (Nlys) internal peptoid residue (+1 at pH 7.4)",
                1,
                [*_peptoid_cn_ch2(), *_ch2("CG", "HG1", "HG2"), *_ch2("CD", "HD1", "HD2"), *_nh3_head("CE", "HE")],
            ),
            "NPE": _peptoid_tpl(
                "N-(3-carboxypropyl)glycine (Nglu) internal peptoid residue (-1 at pH 7.4)",
                -1,
                [*_peptoid_cn_ch2(), *_ch2("CG", "HG1", "HG2"), *_carboxylate_tail("CD", "HD", "CE", "OE1", "OE2")],
            ),
            "NSP": _peptoid_tpl(
                "N-((S)-1-phenylethyl)glycine (Nspe) chiral internal peptoid residue",
                0,
                [*_peptoid_cn_ch(), *_ch3("CM", "HM"), *_phenyl_ring()],
            ),
            "NPB": _peptoid_tpl(
                "N-butylglycine (Nbu) internal peptoid residue",
                0,
                [*_peptoid_cn_ch2(), *_ch2("CG", "HG1", "HG2"), *_ch2("CD", "HD1", "HD2"), *_ch3("CE", "HE")],
            ),
            "NPV": _peptoid_tpl(
                "N-isopropylglycine (Nval) alpha-branched internal peptoid residue",
                0,
                [*_peptoid_cn_ch(), *_ch3("CG1", "HG1"), *_ch3("CG2", "HG2")],
            ),
            "NPM": _peptoid_tpl(
                "N-(2-methoxyethyl)glycine (Nmoe) polar neutral internal peptoid residue",
                0,
                [
                    *_peptoid_cn_ch2(),
                    {"name": "CG", "type": "CT", "charge": 0.1400},
                    {"name": "HG1", "type": "H1", "charge": 0.0500},
                    {"name": "HG2", "type": "H1", "charge": 0.0500},
                    {"name": "OG", "type": "OS", "charge": -0.4200},
                    {"name": "CD", "type": "CT", "charge": 0.0300},
                    {"name": "HD1", "type": "H1", "charge": 0.0500},
                    {"name": "HD2", "type": "H1", "charge": 0.0500},
                    {"name": "HD3", "type": "H1", "charge": 0.0500},
                ],
            ),
            "NRP": _peptoid_tpl(
                "N-((R)-1-phenylethyl)glycine (Nrpe) chiral internal peptoid residue",
                0,
                [*_peptoid_cn_ch(), *_ch3("CM", "HM"), *_phenyl_ring()],
            ),
            "NPY": _peptoid_tpl("N-(4-hydroxybenzyl)glycine (Ntyr) internal peptoid residue", 0, [*_peptoid_cn_ch2(), *_phenol_ring()]),
            "NPD": _peptoid_tpl(
                "N-(carboxymethyl)glycine (Nasp) internal peptoid residue (-1 at pH 7.4)",
                -1,
                [
                    {"name": "CN", "type": "CT", "charge": -0.1878},
                    {"name": "HN1", "type": "H1", "charge": 0.0710},
                    {"name": "HN2", "type": "H1", "charge": 0.0710},
                    {"name": "CG", "type": "C", "charge": 0.8054},
                    {"name": "OD1", "type": "O2", "charge": -0.8188},
                    {"name": "OD2", "type": "O2", "charge": -0.8188},
                ],  # sum = -0.8780 e + (-0.1220 e backbone) = -1.0000 e
            ),
            "NPW": _peptoid_tpl(
                "N-(2-(1H-indol-3-yl)ethyl)glycine (Ntrp) internal peptoid residue",
                0,
                [*_peptoid_cn_ch2(), *_ch2("CG", "HG1", "HG2"), *_indole_ring()],
            ),
            "NPR": _peptoid_tpl(
                "N-(3-guanidinopropyl)glycine (Narg) internal peptoid residue (+1 at pH 7.4)",
                1,
                [*_peptoid_cn_ch2(), *_ch2("CG", "HG1", "HG2"), *_guanidinium_head("CD", "HD")],
            ),
            "NPC": _peptoid_tpl(
                "N-(cyclohexylmethyl)glycine (Ncha) internal peptoid residue",
                0,
                [*_peptoid_cn_ch2(), *_cyclohexyl_ring()],
            ),
        },
    },
    "LACTAM_BRIDGE": {
        "bundle_id": "LACTAM_BRIDGE",
        "modality": "lactam_macrocycle_bridge",
        "description": (
            "Macrocyclic lactam amide bridge parameters covering head-to-sidechain (N-term -> Asp/Glu), "
            "sidechain-to-tail (Lys/Orn/Dab/Dap -> C-term), and sidechain-to-sidechain lactams."
        ),
        "literature_reference": "Felix et al., Int. J. Pept. Protein Res. 1988; Taylor, Biopolymers 2002",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "ff14SB_lactam_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "macrocyclic_lactam_amide", "smarts": "[CX3;R](=[OX1])-[NX3;R]"},
        ],
        "monitored_bond_smarts": [
            {"name": "lactam_amide_cn", "smarts": "[CX3;R](=[OX1])-[NX3;R]", "atom_pair": (0, 2), "min_angstrom": 1.28, "max_angstrom": 1.42, "equilibrium_angstrom": 1.335},
            {"name": "lactam_carbonyl_co", "smarts": "[CX3;R](=[OX1])-[NX3;R]", "atom_pair": (0, 1), "min_angstrom": 1.18, "max_angstrom": 1.28, "equilibrium_angstrom": 1.229},
        ],
        "geometry_bounds": {
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB-compatible macrocyclic sidechain/terminal lactam amide bridge parameters",
            "mass": [],
            "bond": [
                ("C -N ", 490.0, 1.335, "lactam macrocycle C(=O)-N amide bond"),
                ("CT-C ", 317.0, 1.522, "sidechain CH2-C(=O) lactam carbonyl bond"),
                ("CT-N ", 337.0, 1.456, "sidechain CH2-NH lactam amine bond"),
            ],
            "angle": [
                ("CT-C -N ", 70.0, 116.6, "lactam CH2-C(=O)-N angle"),
                ("O -C -N ", 80.0, 122.9, "lactam O=C-N angle"),
                ("C -N -CT", 50.0, 121.9, "lactam C(=O)-N-CH2 angle"),
                ("C -N -H ", 50.0, 120.0, "lactam C(=O)-N-H angle"),
            ],
            "dihe": [
                ("CT-C -N -CT", 4, 10.00, 180.0, 2.0, "lactam amide omega planarity barrier"),
                ("O -C -N -H ", 1, 2.50, 180.0, 2.0, "lactam trans-amide O=C-N-H preference"),
                ("CT-CT-C -N ", 1, 0.20, 0.0, 3.0, "sidechain carboxylate tether torsion"),
            ],
            "improper": [
                ("CT-N -C -O ", 10.5, 180.0, 2.0, "lactam carbonyl planarity"),
                ("C -CT-N -H ", 1.1, 180.0, 2.0, "lactam amide nitrogen planarity"),
            ],
        },
        "residue_templates": {
            "LYL": _lactam_amine_tpl("Lactam-bridged L-Lysine internal residue (-NH-CH((CH2)4-NH-)-C(=O)-)", 4, "NZ", "HZ"),
            "ORL": _lactam_amine_tpl("Lactam-bridged L-Ornithine internal residue (-NH-CH((CH2)3-NH-)-C(=O)-)", 3, "NE", "HE"),
            "DBL": _lactam_amine_tpl("Lactam-bridged L-Dab internal residue (-NH-CH((CH2)2-NH-)-C(=O)-)", 2, "ND", "HD"),
            "DPL": _lactam_amine_tpl("Lactam-bridged L-Dap internal residue (-NH-CH(CH2-NH-)-C(=O)-)", 1, "NG", "HG"),
            "ASL": _lactam_acid_tpl("Lactam-bridged L-Aspartate internal residue (-NH-CH(CH2-C(=O)-)-C(=O)-)", 1, "CG", "OD1"),
            "GLL": _lactam_acid_tpl("Lactam-bridged L-Glutamate internal residue (-NH-CH((CH2)2-C(=O)-)-C(=O)-)", 2, "CD", "OE1"),
        },
    },
    "CUAAC_TRIAZOLE": {
        "bundle_id": "CUAAC_TRIAZOLE",
        "modality": "triazole_click_cyclic",
        "description": (
            "Cu(I)-catalyzed azide-alkyne cycloaddition (CuAAC) regioselective 1,4-disubstituted "
            "1,2,3-triazole macrocycle bridge (AzAla/Aha/AzOrn/AzLys + Pra/Hpg)."
        ),
        "literature_reference": "Tornoe et al., J. Org. Chem. 2002; Cantel et al., J. Org. Chem. 2008; Lau et al., Chem. Soc. Rev. 2015",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "cuaac_1_4_disubstituted_triazole", "smarts": "[CX4]-[n]1:[n]:[n]:[c](-[CX4]):[cH]:1"},
        ],
        "monitored_bond_smarts": [
            {"name": "triazole_n1_c_tether", "smarts": "[CX4]-[n]1:[n]:[n]:[c](-[CX4]):[cH]:1", "atom_pair": (0, 1), "min_angstrom": 1.40, "max_angstrom": 1.54, "equilibrium_angstrom": 1.462},
            {"name": "triazole_c4_c_tether", "smarts": "[CX4]-[n]1:[n]:[n]:[c](-[CX4]):[cH]:1", "atom_pair": (4, 5), "min_angstrom": 1.44, "max_angstrom": 1.56, "equilibrium_angstrom": 1.498},
            {"name": "triazole_n2_n3", "smarts": "[CX4]-[n]1:[n]:[n]:[c](-[CX4]):[cH]:1", "atom_pair": (2, 3), "min_angstrom": 1.24, "max_angstrom": 1.38, "equilibrium_angstrom": 1.310},
            {"name": "triazole_c4_c5", "smarts": "[CX4]-[n]1:[n]:[n]:[c](-[CX4]):[cH]:1", "atom_pair": (4, 6), "min_angstrom": 1.31, "max_angstrom": 1.44, "equilibrium_angstrom": 1.368},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [5.0, 11.5],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 1,4-disubstituted 1,2,3-triazole CuAAC click bridge parameters",
            "mass": [
                ("na", 14.01, 0.530, "1,2,3-triazole N1 pyrrole-like sp2 nitrogen"),
                ("nc", 14.01, 0.530, "1,2,3-triazole N2/N3 pyridine-like sp2 nitrogen"),
                ("cc", 12.01, 0.360, "1,2,3-triazole C4/C5 aromatic carbon"),
                ("h4", 1.008, 0.135, "1,2,3-triazole C5-H aromatic proton"),
                ("c3", 12.01, 0.360, "tether sp3 carbon linked to triazole"),
                ("h1", 1.008, 0.135, "alpha-triazole methylene hydrogen"),
            ],
            "bond": [
                ("na-nc", 436.0, 1.345, "triazole N1-N2 aromatic bond"),
                ("nc-nc", 506.0, 1.310, "triazole N2=N3 aromatic bond"),
                ("nc-cc", 446.0, 1.362, "triazole N3-C4 aromatic bond"),
                ("cc-cc", 495.0, 1.368, "triazole C4=C5 aromatic bond"),
                ("na-cc", 422.0, 1.352, "triazole N1-C5 aromatic bond"),
                ("na-c3", 332.0, 1.462, "azide tether C-N1 exocyclic bond"),
                ("cc-c3", 336.0, 1.498, "alkyne tether C-C4 exocyclic bond"),
            ],
            "angle": [
                ("na-nc-nc", 72.0, 107.2, "triazole N1-N2-N3 ring angle"),
                ("nc-nc-cc", 71.5, 108.8, "triazole N2-N3-C4 ring angle"),
                ("nc-cc-cc", 70.0, 108.2, "triazole N3-C4-C5 ring angle"),
                ("cc-cc-na", 71.0, 104.8, "triazole C4-C5-N1 ring angle"),
                ("cc-na-nc", 72.5, 111.0, "triazole C5-N1-N2 ring angle"),
                ("c3-na-nc", 66.0, 121.0, "tether C-N1-N2 exocyclic angle"),
                ("c3-cc-nc", 66.5, 122.5, "tether C-C4-N3 exocyclic angle"),
            ],
            "dihe": [
                ("c3-c3-na-nc", 2, 0.35, 180.0, 2.0, "azide tether rotation about C-N1"),
                ("c3-c3-cc-nc", 2, 0.25, 180.0, 2.0, "alkyne tether rotation about C-C4"),
                ("na-nc-nc-cc", 4, 14.50, 180.0, 2.0, "1,2,3-triazole aromatic ring planarity"),
            ],
            "improper": [
                ("cc-nc-na-c3", 1.1, 180.0, 2.0, "triazole N1 substituent planarity"),
                ("cc-nc-cc-c3", 1.1, 180.0, 2.0, "triazole C4 substituent planarity"),
                ("cc-na-cc-h4", 1.1, 180.0, 2.0, "triazole C5-H out-of-plane"),
            ],
        },
        "residue_templates": {
            "TRZ": {
                "formal_charge": 0,
                "description": "1,4-Disubstituted 1H-1,2,3-triazole aromatic bridge core (N1, N2, N3, C4, C5, H5)",
                "atoms": [
                    {"name": "N1", "type": "na", "charge": 0.0820},
                    {"name": "N2", "type": "nc", "charge": -0.1940},
                    {"name": "N3", "type": "nc", "charge": -0.2680},
                    {"name": "C4", "type": "cc", "charge": 0.2260},
                    {"name": "C5", "type": "cc", "charge": -0.0640},
                    {"name": "H5", "type": "h4", "charge": 0.2180},
                ],
            },
            "AZK": {
                "formal_charge": 0,
                "description": "CuAAC-clicked N6-azido-L-lysine anchor residue (-NH-CH((CH2)4-)-C(=O)- linked to TRZ:N1)",
                "atoms": [
                    *[dict(a) for a in _ALPHA_NEUTRAL_BACKBONE],
                    *_ch2("CB", "HB1", "HB2", "c3", "hc"),
                    *_ch2("CG", "HG1", "HG2", "c3", "hc"),
                    *_ch2("CD", "HD1", "HD2", "c3", "hc"),
                    {"name": "CE", "type": "c3", "charge": -0.1320},
                    {"name": "HE1", "type": "h1", "charge": 0.0660},
                    {"name": "HE2", "type": "h1", "charge": 0.0660},
                ],
            },
            "PRA": {
                "formal_charge": 0,
                "description": "CuAAC-clicked L-propargylglycine anchor residue (-NH-CH(CH2-)-C(=O)- linked to TRZ:C4)",
                "atoms": [
                    *[dict(a) for a in _ALPHA_NEUTRAL_BACKBONE],
                    {"name": "CB", "type": "c3", "charge": -0.1120},
                    {"name": "HB1", "type": "h1", "charge": 0.0560},
                    {"name": "HB2", "type": "h1", "charge": 0.0560},
                ],
            },
        },
    },
}


def list_parameter_bundles() -> dict[str, Any]:
    """List all registered non-canonical crosslinker & backbone parameter bundles."""
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_count": len(CROSSLINKER_PARAMETER_BUNDLES),
        "bundles": [
            {
                "bundle_id": bid,
                "modality": b["modality"],
                "description": b["description"],
                "backbone_forcefield": b["backbone_forcefield"],
                "crosslink_forcefield": b["crosslink_forcefield"],
                "review_status": b["review_status"],
                "approved": b["approved"],
                "residue_templates": sorted(b["residue_templates"]),
            }
            for bid, b in CROSSLINKER_PARAMETER_BUNDLES.items()
        ],
    }


def get_parameter_bundle(bundle_id: str) -> dict[str, Any]:
    """Return a deep copy of a registered parameter bundle or fail closed."""
    key = bundle_id.strip().upper()
    if key not in CROSSLINKER_PARAMETER_BUNDLES:
        raise ValueError(
            f"Unknown parameter bundle {bundle_id!r}. Registered: {sorted(CROSSLINKER_PARAMETER_BUNDLES)}"
        )
    return json.loads(json.dumps(CROSSLINKER_PARAMETER_BUNDLES[key]))


def infer_parameter_bundles_for_peptide(compiled: CompiledPeptide) -> list[str]:
    """Determine which Bounty #3 parameter bundles apply to a compiled peptide topology."""
    selected: list[str] = []
    comp_ids = {str(c.get("component_id", "")).upper() for c in compiled.chemical_spec.get("components", [])}
    if "DCA" in comp_ids:
        selected.append("DCA_CYS2")
    if "BTA" in comp_ids:
        selected.append("BTA_CYS2")
    if "HFB" in comp_ids:
        selected.append("HFB_CYS2")
    if "DFB" in comp_ids:
        selected.append("DFB_CYS2")

    for conn in compiled.chemical_spec.get("connections", []):
        cid = str(conn.get("connection_id", ""))
        if cid.startswith("rcm_olefin_"):
            bridge_c = int(conn.get("bridge_carbons", 8))
            bid = "RCM_R8_S5" if bridge_c >= 11 else "RCM_S5_S5"
            if bid not in selected:
                selected.append(bid)
        elif cid.startswith("cuaac_triazole_") and "CUAAC_TRIAZOLE" not in selected:
            selected.append("CUAAC_TRIAZOLE")
        elif cid.startswith("lactam_") and "LACTAM_BRIDGE" not in selected:
            selected.append("LACTAM_BRIDGE")

    if any(m.nnaa_code in BETA_AA_MONOMERS for m in compiled.monomers):
        selected.append("BETA_BACKBONE")
    if any(m.nnaa_code in PEPTOID_MONOMERS for m in compiled.monomers):
        selected.append("PEPTOID_BACKBONE")
    return selected


def audit_bundle_charge_conservation(bundle_id: str, *, tol: float = 1e-4) -> dict[str, Any]:
    """Verify every residue template in a parameter bundle sums to its exact formal integer charge."""
    bundle = get_parameter_bundle(bundle_id)
    results: dict[str, Any] = {}
    all_ok = True
    for res_name, tpl in bundle["residue_templates"].items():
        q_sum = sum(float(a["charge"]) for a in tpl["atoms"])
        q_expected = float(tpl["formal_charge"])
        residual = abs(q_sum - q_expected)
        ok = residual <= tol
        if not ok:
            all_ok = False
        results[res_name] = {
            "atom_count": len(tpl["atoms"]),
            "expected_formal_charge": q_expected,
            "partial_charge_sum": round(q_sum, 6),
            "abs_residual_e": round(residual, 6),
            "passed": ok,
        }
    return {
        "bundle_id": bundle["bundle_id"],
        "tolerance_e": tol,
        "passed": all_ok,
        "residues": results,
    }


def render_amber_frcmod(bundle_id: str) -> str:
    """Render an AMBER-formatted `.frcmod` parameter file for the specified bundle."""
    bundle = get_parameter_bundle(bundle_id)
    spec = bundle["amber_frcmod"]
    lines: list[str] = [spec["remark"], "MASS"]
    for atype, mass, pol, note in spec.get("mass", []):
        lines.append(f"{atype:<2s} {mass:8.3f} {pol:8.3f}   # {note}")
    lines.append("")
    lines.append("BOND")
    for pair, k, r0, note in spec.get("bond", []):
        lines.append(f"{pair:<5s} {k:7.2f} {r0:7.3f}   # {note}")
    lines.append("")
    lines.append("ANGLE")
    for triple, k, th0, note in spec.get("angle", []):
        lines.append(f"{triple:<8s} {k:7.2f} {th0:7.2f}   # {note}")
    lines.append("")
    lines.append("DIHE")
    for quad, idivf, pk, phase, pn, note in spec.get("dihe", []):
        lines.append(f"{quad:<11s} {idivf:2d} {pk:7.3f} {phase:7.2f} {pn:5.1f}   # {note}")
    lines.append("")
    lines.append("IMPROPER")
    for quad, pk, phase, pn, note in spec.get("improper", []):
        lines.append(f"{quad:<11s} {pk:7.3f} {phase:7.2f} {pn:5.1f}   # {note}")
    lines.append("")
    lines.append("NONBON")
    lines.append("")
    return "\n".join(lines)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_amber_parameter_bundle(bundle_id: str, output_dir: str | Path) -> dict[str, Any]:
    """Write auditable `.frcmod`, charge-checked residue JSON, and SHA-256 `source_manifest.yaml`."""
    import yaml
    bundle = get_parameter_bundle(bundle_id)
    charge_audit = audit_bundle_charge_conservation(bundle_id)
    if not charge_audit["passed"]:
        raise ValueError(f"Bundle {bundle_id} failed formal charge conservation audit: {charge_audit}")

    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    stem = bundle["bundle_id"].lower()

    frcmod_path = out_p / f"{stem}.frcmod"
    frcmod_text = render_amber_frcmod(bundle_id)
    frcmod_path.write_text(frcmod_text, encoding="utf-8")

    charges_path = out_p / f"{stem}_residue_charges.json"
    charges_payload = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle["bundle_id"],
        "backbone_forcefield": bundle["backbone_forcefield"],
        "crosslink_forcefield": bundle["crosslink_forcefield"],
        "review_status": bundle["review_status"],
        "approved": False,
        "charge_conservation_audit": charge_audit,
        "residue_templates": bundle["residue_templates"],
    }
    charges_bytes = (json.dumps(charges_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    charges_path.write_bytes(charges_bytes)

    manifest_path = out_p / "source_manifest.yaml"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle["bundle_id"],
        "modality": bundle["modality"],
        "literature_reference": bundle["literature_reference"],
        "backbone_forcefield": bundle["backbone_forcefield"],
        "crosslink_forcefield": bundle["crosslink_forcefield"],
        "review_status": bundle["review_status"],
        "approved": False,
        "artifacts": {
            "frcmod": {"file": frcmod_path.name, "sha256": _sha256_bytes(frcmod_text.encode("utf-8"))},
            "residue_charges": {"file": charges_path.name, "sha256": _sha256_bytes(charges_bytes)},
        },
        "charge_conservation_passed": True,
    }
    manifest_text = yaml.safe_dump(manifest, sort_keys=False)
    manifest_path.write_text(manifest_text, encoding="utf-8")

    return {
        "status": "ok",
        "bundle_id": bundle["bundle_id"],
        "approved": False,
        "frcmod_path": str(frcmod_path),
        "residue_charges_path": str(charges_path),
        "source_manifest_path": str(manifest_path),
        "frcmod_sha256": manifest["artifacts"]["frcmod"]["sha256"],
        "residue_charges_sha256": manifest["artifacts"]["residue_charges"]["sha256"],
        "charge_audit": charge_audit,
    }


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def verify_crosslinked_3d_geometry(
    notation_or_compiled: str | CompiledPeptide,
    *,
    pH: float = 7.4,
    seed: int = 42,
    num_confs: int = 4,
    max_iters: int = 400,
) -> dict[str, Any]:
    """Verify SMARTS topology, 3D ETKDGv3+MMFF94s conformer geometry, bond lengths & clash bounds."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    comp = (
        notation_or_compiled
        if isinstance(notation_or_compiled, CompiledPeptide)
        else parse_notation(notation_or_compiled, pH=pH, verify_rdkit=True)
    )
    if not comp.isomeric_smiles:
        raise ValueError("Compiled peptide is missing RDKit isomeric_smiles; compile with verify_rdkit=True.")

    mol = Chem.MolFromSmiles(comp.isomeric_smiles)
    if mol is None:
        raise ValueError("Failed to reconstruct RDKit Mol from compiled isomeric_smiles.")

    bundle_ids = infer_parameter_bundles_for_peptide(comp)
    smarts_checks: list[dict[str, Any]] = []
    failures: list[str] = []

    for bid in bundle_ids:
        b = CROSSLINKER_PARAMETER_BUNDLES[bid]
        for rule in b.get("required_smarts", []):
            pat = Chem.MolFromSmarts(rule["smarts"])
            if pat is None:
                raise ValueError(f"Invalid bundle SMARTS in {bid}: {rule['smarts']}")
            matches = mol.GetSubstructMatches(pat)
            ok = len(matches) > 0
            smarts_checks.append(
                {"bundle_id": bid, "name": rule["name"], "smarts": rule["smarts"], "match_count": len(matches), "passed": ok}
            )
            if not ok:
                failures.append(f"missing_required_smarts:{bid}:{rule['name']}")

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useMacrocycleTorsions = True
    params.useRandomCoords = True
    params.maxIterations = 500
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_confs)), params=params))
    if not cids:
        raise ValueError(f"ETKDGv3 3D conformer embedding failed for {comp.canonical_biln}")

    expected_ez = sorted(
        str(conn.get("olefin_geometry", "")).upper()
        for conn in comp.chemical_spec.get("connections", [])
        if str(conn.get("connection_id", "")).startswith("rcm_olefin_")
        and str(conn.get("olefin_geometry", "")).upper() in {"E", "Z"}
    )

    def _inspect_alkene_3d(cid_val: int) -> tuple[bool, list[dict[str, Any]]]:
        if not expected_ez:
            return True, []
        probe = Chem.Mol(mol_h, False)
        probe.AddConformer(mol_h.GetConformer(cid_val), assignId=True)
        Chem.AssignStereochemistryFrom3D(probe)
        alk_pat = Chem.MolFromSmarts("[CX4H2]-[CH]=[CH]-[CX4H2]")
        matches = list(probe.GetSubstructMatches(alk_pat)) if alk_pat is not None else []
        bond_desc_map: dict[int, str] = {}
        for si in Chem.FindPotentialStereo(probe):
            if si.type == Chem.StereoType.Bond_Double:
                bond_desc_map[int(si.centeredOn)] = (
                    "E" if si.descriptor == Chem.StereoDescriptor.Bond_Trans else
                    ("Z" if si.descriptor == Chem.StereoDescriptor.Bond_Cis else "unspecified")
                )
        observed_list: list[dict[str, Any]] = []
        observed_ez: list[str] = []
        for quad in matches:
            bond = probe.GetBondBetweenAtoms(quad[1], quad[2])
            if bond is None:
                continue
            b_idx = int(bond.GetIdx())
            obs_lbl = bond_desc_map.get(b_idx)
            if obs_lbl is None:
                st = bond.GetStereo()
                obs_lbl = "E" if st == Chem.BondStereo.STEREOE else ("Z" if st == Chem.BondStereo.STEREOZ else "unspecified")
            dihed_abs = round(abs(float(rdMolTransforms.GetDihedralDeg(probe.GetConformer(0), *quad))), 2)
            geom_ok = (obs_lbl == "E" and dihed_abs >= 150.0) or (obs_lbl == "Z" and dihed_abs <= 30.0)
            observed_list.append(
                {
                    "bond_idx": b_idx,
                    "observed_geometry": obs_lbl,
                    "abs_dihedral_deg": dihed_abs,
                    "geometry_consistent": geom_ok,
                }
            )
            if obs_lbl in {"E", "Z"}:
                observed_ez.append(obs_lbl)
        all_match = sorted(observed_ez) == expected_ez and all(item["geometry_consistent"] for item in observed_list)
        return all_match, observed_list

    best_cid = cids[0]
    best_energy = float("inf")
    best_stereo_cid: int | None = None
    best_stereo_energy = float("inf")
    ff_used = "MMFF94s"
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    for cid in cids:
        e_val = float("inf")
        if mmff_props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=int(max_iters))
                e_val = float(ff.CalcEnergy())
            else:
                ff_used = "UFF"
                uff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
                if uff is not None:
                    uff.Minimize(maxIts=int(max_iters))
                    e_val = float(uff.CalcEnergy())
        else:
            ff_used = "UFF"
            uff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if uff is not None:
                uff.Minimize(maxIts=int(max_iters))
                e_val = float(uff.CalcEnergy())
        if math.isfinite(e_val) and e_val < best_energy:
            best_energy = e_val
            best_cid = cid
        if expected_ez and math.isfinite(e_val):
            ok_st, _ = _inspect_alkene_3d(cid)
            if ok_st and e_val < best_stereo_energy:
                best_stereo_energy = e_val
                best_stereo_cid = cid

    if expected_ez and best_stereo_cid is not None:
        best_cid = best_stereo_cid
        best_energy = best_stereo_energy

    alkene_stereo_ok, alkene_stereo_checks = _inspect_alkene_3d(best_cid)
    if expected_ez and not alkene_stereo_ok:
        failures.append(f"rcm_3d_alkene_stereo_mismatch:expected={expected_ez}:observed={alkene_stereo_checks}")

    conf = mol_h.GetConformer(best_cid)
    heavy_indices = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    coords: dict[int, tuple[float, float, float]] = {}
    for idx in heavy_indices:
        p = conf.GetAtomPosition(idx)
        coords[idx] = (float(p.x), float(p.y), float(p.z))

    # Global covalent bond-length and 1-4+ steric clash check
    bonded_12_13: set[tuple[int, int]] = set()
    min_bond = 999.0
    max_bond = 0.0
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in coords and j in coords:
            d = _dist3(coords[i], coords[j])
            min_bond = min(min_bond, d)
            max_bond = max(max_bond, d)
            bonded_12_13.add((min(i, j), max(i, j)))
            if d < 0.90 or d > 2.35:
                failures.append(f"covalent_bond_out_of_range:{i}-{j}:{d:.3f}A")

    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                bonded_12_13.add((min(nbrs[a_i], nbrs[b_i]), max(nbrs[a_i], nbrs[b_i])))

    min_nonbonded = 999.0
    for a_i in range(len(heavy_indices)):
        u = heavy_indices[a_i]
        for b_i in range(a_i + 1, len(heavy_indices)):
            v = heavy_indices[b_i]
            if (min(u, v), max(u, v)) in bonded_12_13:
                continue
            d = _dist3(coords[u], coords[v])
            min_nonbonded = min(min_nonbonded, d)
    if min_nonbonded < 1.85:
        failures.append(f"internal_steric_clash:{min_nonbonded:.3f}A<1.85A")

    # Crosslinker-specific monitored bond length measurements
    monitored_bonds: list[dict[str, Any]] = []
    for bid in bundle_ids:
        b = CROSSLINKER_PARAMETER_BUNDLES[bid]
        for bspec in b.get("monitored_bond_smarts", []):
            pat = Chem.MolFromSmarts(bspec["smarts"])
            if pat is None:
                continue
            matches = mol_h.GetSubstructMatches(pat, uniquify=False)
            a_i, a_j = bspec.get("atom_pair", (0, 1))
            seen_pairs: set[tuple[int, int]] = set()
            lengths: list[float] = []
            for m in matches:
                u, v = m[a_i], m[a_j]
                pair = (min(u, v), max(u, v))
                if pair in seen_pairs or u not in coords or v not in coords:
                    continue
                seen_pairs.add(pair)
                lengths.append(round(_dist3(coords[u], coords[v]), 4))
            lo_lim = float(bspec["min_angstrom"])
            hi_lim = float(bspec["max_angstrom"])
            ok = bool(lengths) and all(lo_lim <= lv <= hi_lim for lv in lengths)
            monitored_bonds.append(
                {
                    "bundle_id": bid,
                    "name": bspec["name"],
                    "measured_angstrom": lengths,
                    "allowed_range_angstrom": [lo_lim, hi_lim],
                    "equilibrium_angstrom": bspec.get("equilibrium_angstrom"),
                    "passed": ok,
                }
            )
            if not ok:
                failures.append(f"monitored_bond_violation:{bid}:{bspec['name']}:{lengths}")

    ring_sizes = sorted(len(r) for r in mol.GetRingInfo().AtomRings())
    macro_rings = [r for r in ring_sizes if r >= 12]
    e_per_heavy = round(best_energy / max(1, len(heavy_indices)), 4) if math.isfinite(best_energy) else None

    return {
        "status": "ok" if not failures else "failed",
        "passed": not failures,
        "canonical_biln": comp.canonical_biln,
        "topology_class": comp.topology_class,
        "inferred_parameter_bundles": bundle_ids,
        "forcefield": ff_used,
        "best_conformer_id": int(best_cid),
        "conformers_embedded": len(cids),
        "heavy_atom_count": len(heavy_indices),
        "energy_kcal_mol": round(best_energy, 3) if math.isfinite(best_energy) else None,
        "energy_per_heavy_atom_kcal_mol": e_per_heavy,
        "min_covalent_bond_angstrom": round(min_bond, 4),
        "max_covalent_bond_angstrom": round(max_bond, 4),
        "min_nonbonded_heavy_angstrom": round(min_nonbonded, 4),
        "macrocycle_ring_sizes": macro_rings,
        "smarts_checks": smarts_checks,
        "monitored_bonds": monitored_bonds,
        "alkene_stereo_checks": alkene_stereo_checks,
        "failures": failures,
        "conformer_mol_block": Chem.MolToMolBlock(mol_h, confId=best_cid),
    }


__all__ = [
    "CROSSLINKER_PARAMETER_BUNDLES",
    "audit_bundle_charge_conservation",
    "export_amber_parameter_bundle",
    "get_parameter_bundle",
    "infer_parameter_bundles_for_peptide",
    "list_parameter_bundles",
    "render_amber_frcmod",
    "verify_crosslinked_3d_geometry",
]
