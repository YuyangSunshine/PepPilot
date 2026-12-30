"""First-principles peptide membrane partitioning, secondary-structure propensity, and public novelty checks.

Provides two governed, zero-leakage BioMA tools:
1. ``analyze_peptide_membrane_and_structure`` (pure local calculation):
   - Wimley-White interfacial (DeltaG_wif) and octanol/core (DeltaG_woct) transfer free energies
   - pH 7.4 vs tumor-acidic pH 6.5 net charge with explicit free or C-terminal amidated (-NH2) termini
   - Helical-wheel hydrophobic arc angle (100 deg projection) & Eisenberg-Weiss membrane phase regime
   - Pace-Scholtz alpha-helix penalty, Chou-Fasman P_alpha/P_beta/P_turn propensities, and 6-mer beta-aggregation hotspots
2. ``check_peptide_sequence_novelty`` (public archive lookup):
   - Exact sequence lookup against UniParc (MD5 checksum across UniProtKB/Patents/RefSeq/EMBL),
     Europe PMC literature exact-string search, and optional RCSB PDB seqmotif search.
"""

from __future__ import annotations

import hashlib
import json
import math
from time import sleep
from typing import Any

import requests
from pydantic import Field, model_validator

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError, requests_tool_error

from .peptide_biophysics import (
    _CHOU_FASMAN_ALPHA,
    _EISENBERG,
    _PACE_SCHOLTZ_DDG,
    _clean_sequence,
    _hydrophobic_moment,
    _resolve_sequences_arg,
)

VERSION = "1.0.0"

# Wimley & White (1996, Nature Struct. Biol. 3:842-848) whole-residue water->POPC interface scale (kcal/mol)
# Negative values favor partitioning into the lipid bilayer interface.
_WIMLEY_WHITE_IF: dict[str, float] = {
    "W": -1.85, "F": -1.13, "Y": -0.94, "L": -0.56, "I": -0.31,
    "C": -0.24, "M": -0.23, "V": 0.07, "S": 0.13, "T": 0.14,
    "A": 0.17, "H": 0.17, "N": 0.42, "P": 0.45, "Q": 0.58,
    "G": 0.01, "R": 0.81, "K": 0.99, "D": 1.23, "E": 2.02,
}

# Wimley, Creamer & White (1996, Biochemistry 35:5109-5124) whole-residue water->octanol/core scale (kcal/mol)
# Negative values favor deep hydrophobic core insertion (elevated RBC lysis risk when strongly negative).
_WIMLEY_WHITE_OCT: dict[str, float] = {
    "W": -2.09, "F": -1.71, "L": -1.25, "I": -1.12, "Y": -0.71,
    "M": -0.67, "V": -0.46, "C": -0.02, "P": 0.14, "T": 0.25,
    "S": 0.46, "A": 0.50, "Q": 0.77, "N": 0.85, "G": 1.15,
    "R": 1.81, "H": 2.33, "K": 2.80, "E": 3.63, "D": 3.64,
}

# Chou & Fasman (1978, Adv. Enzymol. 47:45-148) P_beta and P_turn conformational parameters
_CHOU_FASMAN_BETA: dict[str, float] = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37,
    "L": 1.30, "C": 1.19, "T": 1.19, "Q": 1.10, "M": 1.05,
    "R": 0.93, "N": 0.89, "H": 0.87, "A": 0.83, "S": 0.75,
    "G": 0.75, "K": 0.74, "P": 0.55, "D": 0.54, "E": 0.37,
}
_CHOU_FASMAN_TURN: dict[str, float] = {
    "N": 1.56, "G": 1.56, "P": 1.52, "D": 1.46, "S": 1.43,
    "C": 1.19, "Y": 1.14, "K": 1.01, "Q": 0.98, "T": 0.96,
    "W": 0.96, "R": 0.95, "H": 0.95, "E": 0.74, "A": 0.66,
    "M": 0.60, "F": 0.60, "L": 0.59, "V": 0.50, "I": 0.47,
}

# Pawar et al. (2005, J. Mol. Biol. 350:379-392) intrinsic beta-aggregation propensity (Zagg-style scale)
_BETA_AGG_PROPENSITY: dict[str, float] = {
    "I": 2.92, "V": 2.55, "F": 2.32, "W": 2.04, "Y": 1.81,
    "L": 1.55, "C": 1.24, "M": 0.82, "T": 0.27, "A": -0.15,
    "S": -0.68, "Q": -0.84, "N": -1.10, "G": -1.23, "H": -1.35,
    "R": -2.42, "K": -2.75, "D": -3.12, "E": -3.28, "P": -3.50,
}

_WHEEL_HYDROPHOBIC = frozenset("FILVWMYAC")


def _charge_with_termini(seq: str, ph: float, c_terminus: str) -> float:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    q = float(ProteinAnalysis(seq).charge_at_pH(ph))
    if c_terminus == "amidated":
        # Removing the C-terminal carboxylate (-COO-, pKa ~ 3.2) adds ~1 / (1 + 10^(3.2 - pH))
        q += 1.0 / (1.0 + 10.0 ** (3.2 - ph))
    return round(q, 3)


def _helical_wheel_hydrophobic_arc(seq: str, angle_deg: float = 100.0) -> dict[str, Any]:
    """Compute helical-wheel hydrophobic sector geometry (100 deg ideal alpha-helix projection)."""
    # Project each residue to [0, 360)
    polar_angles: list[float] = []
    hydro_angles: list[float] = []
    for idx, ch in enumerate(seq):
        ang = (idx * angle_deg) % 360.0
        if ch in _WHEEL_HYDROPHOBIC:
            hydro_angles.append(ang)
        else:
            polar_angles.append(ang)

    if not hydro_angles:
        return {"hydrophobic_arc_deg": 0.0, "hydrophobic_face_purity": 0.0}
    if not polar_angles:
        return {"hydrophobic_arc_deg": 360.0, "hydrophobic_face_purity": 1.0}

    # Maximum angular gap between consecutive polar/charged residues equals the uninterrupted hydrophobic arc
    polar_sorted = sorted(polar_angles)
    gaps: list[float] = []
    for i in range(len(polar_sorted)):
        a = polar_sorted[i]
        b = polar_sorted[(i + 1) % len(polar_sorted)]
        gap = (b - a) % 360.0
        if gap == 0.0 and len(polar_sorted) == 1:
            gap = 360.0
        gaps.append(gap)
    max_gap = max(gaps)

    # Also compute hydrophobic moment direction and fraction of hydrophobic residues on the +/-90 deg hydrophobic hemisphere
    rad = math.radians(angle_deg)
    sin_s = sum(_EISENBERG[ch] * math.sin(i * rad) for i, ch in enumerate(seq))
    cos_s = sum(_EISENBERG[ch] * math.cos(i * rad) for i, ch in enumerate(seq))
    axis_deg = math.degrees(math.atan2(sin_s, cos_s)) % 360.0
    on_hydro_face = 0
    hydro_face_total = 0
    for idx, ch in enumerate(seq):
        ang = (idx * angle_deg) % 360.0
        diff = abs(((ang - axis_deg + 180.0) % 360.0) - 180.0)
        if diff <= 90.0:
            hydro_face_total += 1
            if ch in _WHEEL_HYDROPHOBIC:
                on_hydro_face += 1
    hydro_face_purity = round(on_hydro_face / max(1, hydro_face_total), 3)
    return {
        "hydrophobic_arc_deg": round(max_gap, 1),
        "hydrophobic_face_purity": hydro_face_purity,
    }


def _eisenberg_membrane_regime(mean_h: float, muh_alpha: float) -> str:
    """Classify peptide on the Eisenberg-Weiss <H> vs <muH> hydrophobic-moment plot."""
    if mean_h >= 0.75 or (mean_h >= 0.55 and muh_alpha < 0.30):
        return "transmembrane_or_high_lysis_risk"
    if muh_alpha >= 0.42 and -0.35 <= mean_h < 0.75:
        return "surface_seeking_amphipathic"
    if mean_h < -0.35 and muh_alpha < 0.42:
        return "soluble_cationic_or_globular"
    return "borderline_amphipathic"


def _analyze_membrane_single(seq: str, c_terminus: str) -> dict[str, Any]:
    n = len(seq)
    dg_wif = sum(_WIMLEY_WHITE_IF[ch] for ch in seq)
    dg_woct = sum(_WIMLEY_WHITE_OCT[ch] for ch in seq)
    mean_h = sum(_EISENBERG[ch] for ch in seq) / n
    muh_a = _hydrophobic_moment(seq, 100.0)
    muh_b = _hydrophobic_moment(seq, 160.0)

    # 11-mer (or full-seq if shorter) sliding window peak amphipathicity & interfacial affinity
    win = min(11, n)
    max_win_muh = 0.0
    min_win_wif = 999.0
    for i in range(n - win + 1):
        seg = seq[i : i + win]
        max_win_muh = max(max_win_muh, _hydrophobic_moment(seg, 100.0))
        min_win_wif = min(min_win_wif, sum(_WIMLEY_WHITE_IF[ch] for ch in seg))

    # 6-mer (or full-seq if shorter) beta-aggregation / amyloid hotspot peak
    agg_win = min(6, n)
    max_agg_score = -99.0
    max_agg_motif = ""
    for i in range(n - agg_win + 1):
        seg = seq[i : i + agg_win]
        sc = sum(_BETA_AGG_PROPENSITY[ch] for ch in seg) / agg_win
        if sc > max_agg_score:
            max_agg_score = sc
            max_agg_motif = seg

    p_alpha = sum(_CHOU_FASMAN_ALPHA[ch] for ch in seq) / n
    p_beta = sum(_CHOU_FASMAN_BETA[ch] for ch in seq) / n
    p_turn = sum(_CHOU_FASMAN_TURN[ch] for ch in seq) / n
    ps_ddg = sum(_PACE_SCHOLTZ_DDG[ch] for ch in seq) / n
    helix_factor = max(0.0, min(1.0, (1.0 - max(0.0, ps_ddg - 0.35) / 0.85)))
    muh_a_eff = muh_a * helix_factor

    q74 = _charge_with_termini(seq, 7.4, c_terminus)
    q65 = _charge_with_termini(seq, 6.5, c_terminus)
    wheel = _helical_wheel_hydrophobic_arc(seq, 100.0)

    # Structural secondary-structure lean
    if p_alpha >= max(p_beta, p_turn) and ps_ddg <= 0.52:
        ss_lean = "alpha_helix_favored"
    elif p_beta >= max(p_alpha, p_turn) and p_beta >= 1.05:
        ss_lean = "beta_strand_favored"
    elif p_turn >= max(p_alpha, p_beta) or ps_ddg >= 0.65:
        ss_lean = "turn_or_coil_favored"
    else:
        ss_lean = "mixed_or_marginally_helical"

    return {
        "sequence": seq,
        "length": n,
        "c_terminus": c_terminus,
        "charge_ph74": q74,
        "charge_ph65": q65,
        "delta_charge_tumor_ph65_minus_74": round(q65 - q74, 3),
        "dg_wif_kcal_mol": round(dg_wif, 3),
        "dg_wif_per_res": round(dg_wif / n, 3),
        "dg_woct_kcal_mol": round(dg_woct, 3),
        "dg_oct_minus_if_kcal_mol": round(dg_woct - dg_wif, 3),
        "best_11mer_dg_wif": round(min_win_wif, 3),
        "mean_eisenberg_h": round(mean_h, 3),
        "muH_alpha": round(muh_a, 3),
        "muH_alpha_helicity_adjusted": round(muh_a_eff, 3),
        "best_11mer_muH_alpha": round(max_win_muh, 3),
        "muH_beta": round(muh_b, 3),
        "eisenberg_membrane_class": _eisenberg_membrane_regime(mean_h, muh_a_eff),
        "hydrophobic_arc_deg": wheel["hydrophobic_arc_deg"],
        "hydrophobic_face_purity": wheel["hydrophobic_face_purity"],
        "chou_fasman_p_alpha": round(p_alpha, 3),
        "chou_fasman_p_beta": round(p_beta, 3),
        "chou_fasman_p_turn": round(p_turn, 3),
        "pace_scholtz_helix_ddg_mean": round(ps_ddg, 3),
        "secondary_structure_lean": ss_lean,
        "max_6mer_beta_agg_score": round(max_agg_score, 3),
        "max_6mer_beta_agg_motif": max_agg_motif,
        "aromatic_anchors": {
            "W": seq.count("W"),
            "F": seq.count("F"),
            "Y": seq.count("Y"),
            "total_WFY": seq.count("W") + seq.count("F") + seq.count("Y"),
        },
    }


def _analyze_membrane_batch(
    sequences: list[str],
    labels: list[str] | None = None,
    c_terminus: str = "free",
) -> dict[str, Any]:
    from Bio import __version__ as biopython_version

    if not isinstance(sequences, list) or not (1 <= len(sequences) <= 16):
        raise ValueError("sequences must be a list of 1 to 16 canonical linear peptide sequences.")
    ct = str(c_terminus or "free").strip().lower()
    if ct in {"nh2", "-nh2", "amd", "amide", "amidated"}:
        ct = "amidated"
    elif ct in {"free", "oh", "-oh", "cooh", "acid"}:
        ct = "free"
    else:
        raise ValueError("c_terminus must be 'free' or 'amidated'.")

    resolved_labels = (
        [str(x) for x in labels[: len(sequences)]] + [str(i + 1) for i in range(len(labels), len(sequences))]
        if labels
        else [str(i + 1) for i in range(len(sequences))]
    )

    items = []
    for idx, (lbl, raw_seq) in enumerate(zip(resolved_labels, sequences, strict=True), start=1):
        clean = _clean_sequence(raw_seq)
        rec = _analyze_membrane_single(clean, ct)
        rec["index"] = idx
        rec["label"] = lbl
        items.append(rec)

    body: dict[str, Any] = {
        "status": "ok",
        "tool": "analyze_peptide_membrane_and_structure",
        "version": VERSION,
        "biopython_version": biopython_version,
        "c_terminus": ct,
        "count": len(items),
        "items": items,
        "evidence_scope": (
            "First-principles biophysical/thermodynamic calculations (Wimley-White bilayer transfer energies, "
            "Pace-Scholtz/Chou-Fasman secondary-structure propensities, helical-wheel geometry, and beta-aggregation hotspots). "
            "Not measured wet-lab IC50, MIC, or HC50."
        ),
    }
    body["evidence_id"] = "calculation:sha256:" + hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return body


class MembraneStructureInput(ToolInput):
    sequences: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="1 to 16 canonical linear peptide sequences to analyze in one batch.",
    )
    sequence: str = Field(
        default="",
        max_length=1000,
        description="Optional single-sequence alias for sequences=[sequence].",
    )
    labels: list[str] = Field(
        default_factory=list,
        description="Optional labels matching sequences.",
    )
    c_terminus: str = Field(
        default="free",
        description="C-terminal state: 'free' (carboxylate -COOH) or 'amidated' (-NH2).",
    )

    @model_validator(mode="after")
    def _require_any_sequence(self):
        resolved = _resolve_sequences_arg(self.sequences, self.sequence)
        if not (1 <= len(resolved) <= 16):
            raise ValueError("Provide 1 to 16 sequences via 'sequences' (or a single 'sequence').")
        return self


def validate_membrane_and_structure(result: Any, arguments: dict) -> bool:
    """Fail-closed recomputing validator for analyze_peptide_membrane_and_structure."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        resolved = _resolve_sequences_arg(arguments.get("sequences"), arguments.get("sequence"))
        expected = _analyze_membrane_batch(
            sequences=resolved,
            labels=arguments.get("labels"),
            c_terminus=arguments.get("c_terminus", "free"),
        )
        return isinstance(parsed, dict) and parsed == expected
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name="analyze_peptide_membrane_and_structure",
    description=(
        "Compute first-principles membrane thermodynamics and secondary-structure biophysics for 1-16 linear peptides: "
        "Wimley-White water->interface (dg_wif) and water->octanol/core (dg_woct) transfer free energies, "
        "C-terminal amidated/free net charge at pH 7.4 vs tumor pH 6.5 (delta_charge_tumor_ph65_minus_74), "
        "helical-wheel hydrophobic arc angle & face purity, Eisenberg-Weiss membrane regime, "
        "Pace-Scholtz helix free-energy penalty, Chou-Fasman P_alpha/P_beta/P_turn propensities, "
        "and 6-mer beta-aggregation/amyloid hotspot score. Zero training-data leakage."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=MembraneStructureInput,
    tags=[
        "peptide",
        "membrane",
        "wimley-white",
        "helix",
        "helical-wheel",
        "amyloid",
        "aggregation",
        "acp",
        "amp",
        "cpp",
        "biophysics",
    ],
    result_kind="calculation",
    result_validator=validate_membrane_and_structure,
)
def analyze_peptide_membrane_and_structure(
    sequences: list[str] | None = None,
    labels: list[str] | None = None,
    c_terminus: str = "free",
    sequence: str = "",
) -> str:
    try:
        resolved = _resolve_sequences_arg(sequences, sequence)
        out = _analyze_membrane_batch(resolved, labels=labels, c_terminus=c_terminus)
        return json.dumps(out, ensure_ascii=False, sort_keys=True)
    except ImportError as exc:
        raise ToolError(
            "Biopython unavailable in this interpreter; use the pinned PepPilot runtime.",
            error_type="unavailable",
            retriable=False,
            backend="Biopython",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="Biopython") from exc


# ──────────────────────────────────────────────────────────────────────
# check_peptide_sequence_novelty (Public UniParc + Europe PMC + RCSB PDB)
# ──────────────────────────────────────────────────────────────────────


def _http_get_json(url: str, params: dict[str, Any], backend: str, timeout: int = 25) -> dict[str, Any]:
    resp = None
    backoffs = (1.0, 2.0, 4.0, 6.0)
    max_attempts = len(backoffs) + 1
    for attempt in range(max_attempts):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt < len(backoffs):
                sleep(backoffs[attempt])
                continue
            raise requests_tool_error(exc, backend=backend) from exc
        if resp.status_code in {429, 500, 502, 503, 504} and attempt < len(backoffs):
            sleep(backoffs[attempt])
            continue
        break
    assert resp is not None
    try:
        resp.raise_for_status()
        return resp.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise requests_tool_error(exc, backend=backend) from exc


def _query_uniparc_exact(seq: str) -> dict[str, Any]:
    md5 = hashlib.md5(seq.encode("ascii")).hexdigest().upper()
    data = _http_get_json(
        "https://rest.uniprot.org/uniparc/search",
        {"query": f"checksum:{md5}", "format": "json", "size": 3},
        backend="UniParc",
    )
    results = data.get("results") or []
    hits = []
    for rec in results[:3]:
        xrefs = rec.get("uniParcCrossReferences") or []
        dbs = sorted({str(x.get("database") or "") for x in xrefs if x.get("database")})[:6]
        ids = [f"{x.get('database')}:{x.get('id')}" for x in xrefs[:5] if x.get("id")]
        hits.append({
            "upi": rec.get("uniParcId"),
            "databases": dbs,
            "sample_xrefs": ids,
            "xref_count": len(xrefs),
        })
    return {"md5": md5, "exact_hit_count": len(results), "hits": hits}


def _query_epmc_exact(seq: str) -> dict[str, Any]:
    data = _http_get_json(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        {"query": f'"{seq}"', "format": "json", "pageSize": 3},
        backend="EuropePMC",
    )
    hit_count = int(data.get("hitCount") or 0)
    articles = []
    for item in (data.get("resultList") or {}).get("result") or []:
        articles.append({
            "pmid": item.get("pmid"),
            "pmcid": item.get("pmcid"),
            "year": item.get("pubYear"),
            "title": str(item.get("title") or "")[:160],
        })
    return {"hit_count": hit_count, "sample_articles": articles[:2]}


def _query_pdb_motif(seq: str) -> dict[str, Any]:
    payload = {
        "query": {
            "type": "terminal",
            "service": "seqmotif",
            "parameters": {"value": seq, "pattern_type": "simple", "sequence_type": "protein"},
        },
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": 3}},
    }
    resp = None
    backoffs = (1.0, 2.0, 4.0, 6.0)
    max_attempts = len(backoffs) + 1
    for attempt in range(max_attempts):
        try:
            resp = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=payload, timeout=25)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt < len(backoffs):
                sleep(backoffs[attempt])
                continue
            raise requests_tool_error(exc, backend="RCSB-PDB") from exc
        if resp.status_code in {429, 500, 502, 503, 504} and attempt < len(backoffs):
            sleep(backoffs[attempt])
            continue
        break
    assert resp is not None
    if resp.status_code == 204 or not resp.text.strip():
        return {"entity_hit_count": 0, "sample_entities": []}
    try:
        resp.raise_for_status()
        data = resp.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        raise requests_tool_error(exc, backend="RCSB-PDB") from exc
    return {
        "entity_hit_count": int(data.get("total_count") or 0),
        "sample_entities": [r.get("identifier") for r in (data.get("result_set") or [])[:3] if r.get("identifier")],
    }


class PeptideNoveltyInput(ToolInput):
    sequences: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="1 to 8 canonical linear peptide sequences to check for exact prior art / novelty.",
    )
    sequence: str = Field(
        default="",
        max_length=1000,
        description="Optional single-sequence alias for sequences=[sequence].",
    )
    include_pdb: bool = Field(
        default=False,
        description="If true, also query RCSB PDB exact sequence motif containment.",
    )

    @model_validator(mode="after")
    def _require_any_sequence(self):
        resolved = _resolve_sequences_arg(self.sequences, self.sequence)
        if not (1 <= len(resolved) <= 8):
            raise ValueError("Provide 1 to 8 sequences via 'sequences' (or a single 'sequence').")
        return self


def validate_peptide_novelty(result: Any, arguments: dict) -> bool:
    """Fail-closed structural and sequence-correspondence validator for check_peptide_sequence_novelty."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        if not isinstance(parsed, dict) or parsed.get("status") != "ok":
            return False
        if parsed.get("tool") != "check_peptide_sequence_novelty":
            return False
        resolved = [_clean_sequence(s) for s in _resolve_sequences_arg(arguments.get("sequences"), arguments.get("sequence"))]
        items = parsed.get("items")
        if not isinstance(items, list) or len(items) != len(resolved):
            return False
        include_pdb = bool(arguments.get("include_pdb", False))
        for seq, it in zip(resolved, items, strict=True):
            if not isinstance(it, dict) or it.get("sequence") != seq:
                return False
            up = it.get("uniparc")
            ep = it.get("europe_pmc")
            if not isinstance(up, dict) or not isinstance(up.get("exact_hit_count"), int):
                return False
            if not isinstance(ep, dict) or not isinstance(ep.get("hit_count"), int):
                return False
            if include_pdb:
                pdb = it.get("rcsb_pdb")
                if not isinstance(pdb, dict) or not isinstance(pdb.get("entity_hit_count"), int):
                    return False
            if it.get("novelty_status") not in {
                "novel_in_queried_public_archives",
                "known_in_public_archives",
            }:
                return False
        return True
    except (ValueError, TypeError, KeyError):
        return False


@peppilot_tool(
    name="check_peptide_sequence_novelty",
    description=(
        "Audit whether 1-8 linear peptide sequences already exist in public protein/patent/literature archives "
        "(exact full-length MD5 match in UniParc covering UniProtKB/Patents/RefSeq/PDB, exact sequence-string search "
        "in Europe PMC literature, and optional RCSB PDB exact motif containment). Useful for confirming novelty of "
        "designed scaffolds and identifying prior-art literature/patents for reference peptides."
    ),
    category="database",
    version=VERSION,
    author="BioMA",
    args_schema=PeptideNoveltyInput,
    tags=["peptide", "novelty", "fto", "uniparc", "patent", "europe_pmc", "pdb", "prior_art"],
    result_kind="retrieved_fact",
    result_validator=validate_peptide_novelty,
    requires_network=True,
)
def check_peptide_sequence_novelty(
    sequences: list[str] | None = None,
    sequence: str = "",
    include_pdb: bool = False,
) -> str:
    try:
        raw_seqs = _resolve_sequences_arg(sequences, sequence)
        if not (1 <= len(raw_seqs) <= 8):
            raise ValueError("Provide 1 to 8 canonical peptide sequences.")
        cleaned = [_clean_sequence(s) for s in raw_seqs]
    except ValueError as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="PeptideNovelty") from exc

    items: list[dict[str, Any]] = []
    for seq in cleaned:
        up = _query_uniparc_exact(seq)
        ep = _query_epmc_exact(seq)
        rec: dict[str, Any] = {
            "sequence": seq,
            "length": len(seq),
            "uniparc": up,
            "europe_pmc": ep,
        }
        total_hits = up["exact_hit_count"] + ep["hit_count"]
        if include_pdb:
            pdb = _query_pdb_motif(seq)
            rec["rcsb_pdb"] = pdb
            total_hits += pdb["entity_hit_count"]
        rec["novelty_status"] = (
            "known_in_public_archives" if total_hits > 0 else "novel_in_queried_public_archives"
        )
        items.append(rec)

    out = {
        "status": "ok",
        "tool": "check_peptide_sequence_novelty",
        "version": VERSION,
        "count": len(items),
        "archives_queried": ["UniParc(MD5)", "EuropePMC(exact)"] + (["RCSB-PDB(seqmotif)"] if include_pdb else []),
        "items": items,
    }
    return json.dumps(out, ensure_ascii=False, sort_keys=True)
