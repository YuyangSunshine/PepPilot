"""Deterministic linear-peptide biophysical descriptors and pairwise sequence comparison.

Pure local Biopython/Python calculations with fail-closed recomputing validators.
Outputs are deterministic sequence-derived descriptors and alignments, not measured
bioactivity, MIC, EC50, hemolysis, or cellular uptake values.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from pydantic import Field, model_validator

from peppilot.engines.base import ToolInput, peppilot_tool
from peppilot.engines.errors import ToolError

VERSION = "1.1.0"

_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_HYDROPHOBIC_AA = frozenset("AVILMFWY")
_PATCH_HYDROPHOBIC_AA = frozenset("VILFWMY")
_BASIC_KR = frozenset("KR")

# Eisenberg consensus hydrophobicity scale (Eisenberg et al., 1982, Nature 299:371-374)
_EISENBERG: dict[str, float] = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}

# Boman index (Radzicka & Wolfenden 1988, negated solubility kcal/mol; Boman 2003)
_BOMAN: dict[str, float] = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.00,
}


def _clean_sequence(seq: str, *, strip_non_canonical: bool = False) -> str:
    if not isinstance(seq, str):
        raise ValueError("Peptide sequence must be a string.")  # noqa: TRY004
    cleaned = "".join(seq.split()).upper()
    if not cleaned:
        raise ValueError("Peptide sequence is empty.")
    if len(cleaned) > 1000:
        raise ValueError("Peptide sequence exceeds 1000 residues.")
    if strip_non_canonical:
        import re as _re
        # Strip common hydrocarbon-staple tokens (S5, R8, S8, R5, B8, B5) and non-canonical letters/digits
        cleaned = _re.sub(r"(?:[SRB][358]|X|B|Z|J|U|O|[^A-Z])", "", cleaned)
        if not cleaned:
            raise ValueError("Peptide sequence has no canonical amino acids after stripping non-canonical tokens.")
    invalid = sorted(set(cleaned) - _VALID_AA)
    if invalid:
        raise ValueError(f"Peptide sequence contains non-canonical residues: {invalid}")
    return cleaned


def _max_run(seq: str, alphabet: frozenset[str]) -> int:
    best = cur = 0
    for ch in seq:
        if ch in alphabet:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _hydrophobic_moment(seq: str, angle_deg: float) -> float:
    rad = math.radians(angle_deg)
    sin_sum = sum(_EISENBERG[ch] * math.sin(i * rad) for i, ch in enumerate(seq))
    cos_sum = sum(_EISENBERG[ch] * math.cos(i * rad) for i, ch in enumerate(seq))
    return math.hypot(sin_sum, cos_sum) / len(seq)


def _single_peptide_metrics(seq: str, ph: float, angle_deg: float) -> dict[str, Any]:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    cleaned = _clean_sequence(seq)
    analysis = ProteinAnalysis(cleaned)
    n = len(cleaned)
    counts = analysis.count_amino_acids()
    arg_n = counts["R"]
    lys_n = counts["K"]
    his_n = counts["H"]
    asp_n = counts["D"]
    glu_n = counts["E"]
    basic_kr = arg_n + lys_n
    aliphatic_idx = 100.0 * (
        counts["A"] / n
        + 2.9 * (counts["V"] / n)
        + 3.9 * ((counts["I"] + counts["L"]) / n)
    )
    boman = sum(_BOMAN[ch] for ch in cleaned) / n
    mean_h = sum(_EISENBERG[ch] for ch in cleaned) / n
    hydrophobic_n = sum(1 for ch in cleaned if ch in _HYDROPHOBIC_AA)
    return {
        "sequence": cleaned,
        "sequence_sha256": hashlib.sha256(cleaned.encode("ascii")).hexdigest(),
        "length": n,
        "molecular_weight_da": round(analysis.molecular_weight(), 3),
        "net_charge_at_ph": round(analysis.charge_at_pH(ph), 4),
        "formal_sidechain_charge": basic_kr - (asp_n + glu_n),
        "isoelectric_point": round(analysis.isoelectric_point(), 4),
        "gravy": round(analysis.gravy(), 4),
        "aromaticity": round(analysis.aromaticity(), 4),
        "instability_index": round(analysis.instability_index(), 4),
        "aliphatic_index": round(aliphatic_idx, 3),
        "boman_index": round(boman, 4),
        "mean_hydrophobicity_eisenberg": round(mean_h, 4),
        "hydrophobic_moment_alpha": round(_hydrophobic_moment(cleaned, 100.0), 4),
        "hydrophobic_moment_beta": round(_hydrophobic_moment(cleaned, 160.0), 4),
        "hydrophobic_moment_at_angle": round(_hydrophobic_moment(cleaned, angle_deg), 4),
        "hydrophobic_fraction": round(hydrophobic_n / n, 4),
        "basic_kr_count": basic_kr,
        "cationic_krh_count": basic_kr + his_n,
        "anionic_de_count": asp_n + glu_n,
        "arg_count": arg_n,
        "lys_count": lys_n,
        "arg_to_kr_ratio": round(arg_n / basic_kr, 4) if basic_kr else 0.0,
        "max_poly_basic_run": _max_run(cleaned, _BASIC_KR),
        "max_hydrophobic_run": _max_run(cleaned, _PATCH_HYDROPHOBIC_AA),
        "cysteine_count": counts["C"],
        "pro_gly_fraction": round((counts["P"] + counts["G"]) / n, 4),
        "aromatic_wfy_count": counts["W"] + counts["F"] + counts["Y"],
    }


def _analyze_batch(
    sequences: list[str],
    ph: float = 7.4,
    angle_deg: float = 100.0,
    strip_non_canonical: bool = False,
) -> dict[str, Any]:
    from Bio import __version__ as biopython_version

    if not isinstance(sequences, list) or not (1 <= len(sequences) <= 16):
        raise ValueError("sequences must be a list of 1 to 16 canonical linear peptide sequences.")
    if isinstance(ph, bool) or not isinstance(ph, (int, float)) or not math.isfinite(ph) or not (0.0 <= ph <= 14.0):
        raise ValueError("ph must be a finite number between 0 and 14.")
    if (
        isinstance(angle_deg, bool)
        or not isinstance(angle_deg, (int, float))
        or not math.isfinite(angle_deg)
        or not (0.0 <= angle_deg <= 360.0)
    ):
        raise ValueError("angle_deg must be a finite number between 0 and 360.")
    ph_f = float(ph)
    ang_f = float(angle_deg)
    peptides = [
        _single_peptide_metrics(_clean_sequence(seq, strip_non_canonical=strip_non_canonical), ph_f, ang_f)
        for seq in sequences
    ]
    return {
        "status": "ok",
        "tool": "analyze_peptide_properties",
        "version": VERSION,
        "biopython_version": biopython_version,
        "ph": ph_f,
        "angle_deg": ang_f,
        "count": len(peptides),
        "peptides": peptides,
        "limitations": [
            "Sequence-based 1D/helical-wheel physicochemical calculations; not measured MIC, EC50, hemolysis, or uptake.",
            "Henderson-Hasselbalch charge assumes canonical free N-/C-termini without amidations or PTMs.",
        ],
    }


def _resolve_sequences_arg(sequences: list[str] | None, sequence: str | None) -> list[str]:
    if isinstance(sequences, list) and sequences:
        return sequences
    if isinstance(sequence, str) and sequence.strip():
        return [sequence]
    return list(sequences) if isinstance(sequences, list) else []


class PeptideBiophysicsInput(ToolInput):
    sequences: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="One or more canonical linear peptide sequences (1-16 sequences in one batch).",
    )
    sequence: str = Field(
        default="",
        max_length=1000,
        description="Optional single-sequence alias for sequences=[sequence].",
    )
    ph: float = Field(default=7.4, ge=0.0, le=14.0, description="pH for Henderson-Hasselbalch net charge.")
    angle_deg: float = Field(
        default=100.0,
        ge=0.0,
        le=360.0,
        description="Residue periodicity angle in degrees for Eisenberg hydrophobic moment (100=alpha-helix, 160=beta-strand).",
    )
    strip_non_canonical: bool = Field(
        default=False,
        description="If true, strip hydrocarbon-staple / non-canonical markers (e.g. S5, R8, X) to analyze the canonical core.",
    )

    @model_validator(mode="after")
    def _require_any_sequence(self):
        resolved = _resolve_sequences_arg(self.sequences, self.sequence)
        if not (1 <= len(resolved) <= 16):
            raise ValueError("Provide 1 to 16 sequences via 'sequences' (or a single 'sequence').")
        return self


def validate_peptide_properties(result: Any, arguments: dict) -> bool:
    """Fail-closed recomputing validator for analyze_peptide_properties."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        resolved_seqs = _resolve_sequences_arg(arguments.get("sequences"), arguments.get("sequence"))
        expected = _analyze_batch(
            resolved_seqs,
            arguments.get("ph", 7.4),
            arguments.get("angle_deg", 100.0),
            strip_non_canonical=bool(arguments.get("strip_non_canonical", False)),
        )
        return isinstance(parsed, dict) and parsed == expected
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name="analyze_peptide_properties",
    description=(
        "Compute deterministic linear-peptide biophysical descriptors in batch (1-16 sequences; accepts sequences=[...] or single sequence='...'): "
        "length, MW, net charge at pH 7.4, pI, GRAVY, aliphatic index, Boman index, Eisenberg alpha/beta "
        "hydrophobic moment (muH), Arg/(Arg+Lys) ratio, poly-basic and hydrophobic run lengths, and Cys/aromatic counts."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=PeptideBiophysicsInput,
    tags=["peptide", "amp", "cpp", "biophysics", "charge", "hydrophobic-moment", "biopython"],
    result_kind="calculation",
    result_validator=validate_peptide_properties,
)
def analyze_peptide_properties(
    sequences: list[str] | None = None,
    ph: float = 7.4,
    angle_deg: float = 100.0,
    sequence: str = "",
    strip_non_canonical: bool = False,
) -> str:
    try:
        resolved = _resolve_sequences_arg(sequences, sequence)
        return json.dumps(
            _analyze_batch(resolved, ph=ph, angle_deg=angle_deg, strip_non_canonical=strip_non_canonical),
            ensure_ascii=False,
            sort_keys=True,
        )
    except ImportError as exc:
        raise ToolError(
            "Biopython unavailable in this interpreter; use the pinned PepPilot runtime.",
            error_type="unavailable",
            retriable=False,
            backend="Biopython",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="Biopython") from exc


def _extract_aligned_strings(alignment) -> tuple[str, str]:
    """Reconstruct gapped alignment strings deterministically from alignment coordinates."""
    seq_a = str(alignment.target)
    seq_b = str(alignment.query)
    coords = alignment.coordinates
    out_a: list[str] = []
    out_b: list[str] = []
    for k in range(coords.shape[1] - 1):
        a0, a1 = int(coords[0, k]), int(coords[0, k + 1])
        b0, b1 = int(coords[1, k]), int(coords[1, k + 1])
        if a1 > a0 and b1 > b0:
            out_a.append(seq_a[a0:a1])
            out_b.append(seq_b[b0:b1])
        elif a1 > a0:
            out_a.append(seq_a[a0:a1])
            out_b.append("-" * (a1 - a0))
        elif b1 > b0:
            out_a.append("-" * (b1 - b0))
            out_b.append(seq_b[b0:b1])
    return "".join(out_a), "".join(out_b)


def _compare_pair(sequence_a: str, sequence_b: str, ph: float = 7.4, angle_deg: float = 100.0) -> dict[str, Any]:
    from Bio import __version__ as biopython_version
    from Bio.Align import PairwiseAligner, substitution_matrices

    if isinstance(ph, bool) or not isinstance(ph, (int, float)) or not math.isfinite(ph) or not (0.0 <= ph <= 14.0):
        raise ValueError("ph must be a finite number between 0 and 14.")
    if (
        isinstance(angle_deg, bool)
        or not isinstance(angle_deg, (int, float))
        or not math.isfinite(angle_deg)
        or not (0.0 <= angle_deg <= 360.0)
    ):
        raise ValueError("angle_deg must be a finite number between 0 and 360.")
    ph_f = float(ph)
    ang_f = float(angle_deg)
    seq_a = _clean_sequence(sequence_a)
    seq_b = _clean_sequence(sequence_b)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    alignment = aligner.align(seq_a, seq_b)[0]
    aligned_a, aligned_b = _extract_aligned_strings(alignment)

    pos_a = 0
    pos_b = 0
    exact_matches = 0
    substitutions: list[str] = []
    insertions_in_b = 0
    deletions_in_b = 0
    for ca, cb in zip(aligned_a, aligned_b):
        if ca != "-":
            pos_a += 1
        if cb != "-":
            pos_b += 1
        if ca == cb and ca != "-":
            exact_matches += 1
        elif ca != "-" and cb != "-":
            substitutions.append(f"{ca}{pos_a}{cb}")
        elif ca == "-" and cb != "-":
            insertions_in_b += 1
        elif ca != "-" and cb == "-":
            deletions_in_b += 1

    # Leading/trailing terminal gap counts
    lead_gaps_a = len(aligned_a) - len(aligned_a.lstrip("-"))
    lead_gaps_b = len(aligned_b) - len(aligned_b.lstrip("-"))
    trail_gaps_a = len(aligned_a) - len(aligned_a.rstrip("-"))
    trail_gaps_b = len(aligned_b) - len(aligned_b.rstrip("-"))

    props_a = _single_peptide_metrics(seq_a, ph_f, ang_f)
    props_b = _single_peptide_metrics(seq_b, ph_f, ang_f)
    delta_keys = (
        "length",
        "molecular_weight_da",
        "net_charge_at_ph",
        "isoelectric_point",
        "gravy",
        "boman_index",
        "aliphatic_index",
        "hydrophobic_moment_alpha",
        "hydrophobic_moment_beta",
        "hydrophobic_fraction",
        "basic_kr_count",
        "arg_count",
        "lys_count",
        "anionic_de_count",
        "max_poly_basic_run",
        "max_hydrophobic_run",
        "cysteine_count",
        "aromatic_wfy_count",
    )
    deltas = {k: round(props_b[k] - props_a[k], 4) for k in delta_keys}
    aligned_len = len(aligned_a)
    max_len = max(len(seq_a), len(seq_b))

    return {
        "status": "ok",
        "tool": "compare_peptide_sequences",
        "version": VERSION,
        "biopython_version": biopython_version,
        "ph": ph_f,
        "angle_deg": ang_f,
        "sequence_a": seq_a,
        "sequence_b": seq_b,
        "alignment": {
            "matrix": "BLOSUM62",
            "mode": "global",
            "score": round(float(alignment.score), 3),
            "aligned_a": aligned_a,
            "aligned_b": aligned_b,
            "aligned_length": aligned_len,
            "exact_matches": exact_matches,
            "percent_identity_aligned": round(100.0 * exact_matches / aligned_len, 2) if aligned_len else 0.0,
            "percent_identity_max_len": round(100.0 * exact_matches / max_len, 2) if max_len else 0.0,
            "substitutions": substitutions[:50],
            "substitution_count": len(substitutions),
            "insertions_in_b": insertions_in_b,
            "deletions_in_b": deletions_in_b,
            "n_terminal_extension_b": lead_gaps_a,
            "n_terminal_truncation_b": lead_gaps_b,
            "c_terminal_extension_b": trail_gaps_a,
            "c_terminal_truncation_b": trail_gaps_b,
        },
        "properties_a": props_a,
        "properties_b": props_b,
        "deltas_b_minus_a": deltas,
    }


class ComparePeptideSequencesInput(ToolInput):
    sequence_a: str = Field(default="", max_length=1000, description="First canonical linear peptide sequence (Peptide/Ligand/CPP A).")
    sequence_b: str = Field(default="", max_length=1000, description="Second canonical linear peptide sequence (Peptide/Ligand/CPP B).")
    seq1: str = Field(default="", max_length=1000, description="Optional alias for sequence_a.")
    seq2: str = Field(default="", max_length=1000, description="Optional alias for sequence_b.")
    ph: float = Field(default=7.4, ge=0.0, le=14.0, description="pH for Henderson-Hasselbalch net charge comparison.")
    angle_deg: float = Field(
        default=100.0,
        ge=0.0,
        le=360.0,
        description="Residue periodicity angle in degrees for Eisenberg hydrophobic moment (100=alpha-helix, 160=beta-strand).",
    )

    @model_validator(mode="after")
    def _require_pair(self):
        a = (self.sequence_a or self.seq1).strip()
        b = (self.sequence_b or self.seq2).strip()
        if not a or not b:
            raise ValueError("Provide both sequences via sequence_a & sequence_b (or seq1 & seq2).")
        return self


def validate_peptide_comparison(result: Any, arguments: dict) -> bool:
    """Fail-closed recomputing validator for compare_peptide_sequences."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        seq_a = arguments.get("sequence_a") or arguments.get("seq1")
        seq_b = arguments.get("sequence_b") or arguments.get("seq2")
        expected = _compare_pair(
            seq_a,
            seq_b,
            arguments.get("ph", 7.4),
            arguments.get("angle_deg", 100.0),
        )
        return isinstance(parsed, dict) and parsed == expected
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name="compare_peptide_sequences",
    description=(
        "Globally align two linear peptide sequences (BLOSUM62; accepts sequence_a/sequence_b or seq1/seq2) and compute exact residue substitutions, "
        "indels, N-/C-terminal truncations/extensions, percent identity, and side-by-side biophysical "
        "property deltas (charge at pH 7.4, GRAVY, hydrophobic moment, Boman index, Arg/Lys, poly-basic run)."
    ),
    category="analysis",
    version=VERSION,
    author="BioMA",
    args_schema=ComparePeptideSequencesInput,
    tags=["peptide", "alignment", "comparison", "amp", "cpp", "receptor-ligand", "biopython"],
    result_kind="calculation",
    result_validator=validate_peptide_comparison,
)
def compare_peptide_sequences(
    sequence_a: str = "",
    sequence_b: str = "",
    ph: float = 7.4,
    angle_deg: float = 100.0,
    seq1: str = "",
    seq2: str = "",
) -> str:
    try:
        resolved_a = sequence_a or seq1
        resolved_b = sequence_b or seq2
        return json.dumps(
            _compare_pair(resolved_a, resolved_b, ph=ph, angle_deg=angle_deg),
            ensure_ascii=False,
            sort_keys=True,
        )
    except ImportError as exc:
        raise ToolError(
            "Biopython unavailable in this interpreter; use the pinned PepPilot runtime.",
            error_type="unavailable",
            retriable=False,
            backend="Biopython",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc), error_type="invalid_input", retriable=False, backend="Biopython") from exc


PANEL_VERSION = "1.2.0"
_REF_GLP1 = "HAEGTFTSDVSSYLEGQAAKEFIAWLVKGR"
_REF_GCGR = "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT"

# Pace & Scholtz (1998, Biophys. J. 75:422-427) alpha-helix propensity scale (kcal/mol; lower = stronger helix former)
_PACE_SCHOLTZ_DDG: dict[str, float] = {
    "A": 0.00, "L": 0.21, "R": 0.21, "M": 0.24, "K": 0.26,
    "Q": 0.39, "E": 0.40, "I": 0.41, "W": 0.49, "S": 0.50,
    "Y": 0.53, "F": 0.54, "V": 0.61, "H": 0.61, "N": 0.65,
    "T": 0.66, "C": 0.68, "D": 0.69, "G": 1.00, "P": 3.16,
}

# Chou-Fasman alpha-helix conformational parameter P_alpha (>1.0 helix former, <0.8 breaker)
_CHOU_FASMAN_ALPHA: dict[str, float] = {
    "E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.16,
    "F": 1.13, "Q": 1.11, "W": 1.08, "I": 1.08, "V": 1.06,
    "D": 1.01, "H": 1.00, "R": 0.98, "T": 0.83, "S": 0.77,
    "C": 0.70, "Y": 0.69, "N": 0.67, "P": 0.57, "G": 0.57,
}


def _shannon_entropy(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    counts: dict[str, int] = {}
    for ch in seq:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _chemical_liabilities(seq: str) -> list[str]:
    """Pure sequence-level developability / chemical-stability liability flags."""
    flags: list[str] = []
    if any(m in seq for m in ("DG", "DS", "DH")):
        flags.append("asp_isomerization_motif")
    if any(m in seq for m in ("NG", "NS", "NT", "NH")):
        flags.append("asn_deamidation_motif")
    if "DP" in seq:
        flags.append("dp_acid_cleavage")
    if "M" in seq:
        flags.append("met_oxidation")
    c_cnt = seq.count("C")
    if c_cnt % 2 == 1:
        flags.append("unpaired_cys")
    n = max(len(seq), 1)
    if (seq.count("D") + seq.count("E")) / n >= 0.45:
        flags.append("high_acidic_fraction")
    return flags


def _max_homopolymer_run(seq: str) -> tuple[int, str]:
    best = 0
    best_aa = ""
    cur = 0
    prev = ""
    for ch in seq:
        if ch == prev:
            cur += 1
        else:
            prev = ch
            cur = 1
        if cur > best:
            best = cur
            best_aa = ch
    return best, best_aa


def _seq_identity_and_muts(ref_seq: str, cand_seq: str) -> tuple[float, list[str]]:
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(ref_seq, cand_seq)[0]
    a_str = str(aln[0])
    b_str = str(aln[1])
    matches = 0
    pos = 0
    muts: list[str] = []
    for ca, cb in zip(a_str, b_str, strict=True):
        if ca != "-":
            pos += 1
        if ca == cb and ca != "-":
            matches += 1
        elif ca != "-" and cb != "-":
            muts.append(f"{ca}{pos}{cb}")
        elif ca == "-" and cb != "-":
            muts.append(f"ins{pos}{cb}")
        elif ca != "-" and cb == "-":
            muts.append(f"{ca}{pos}del")
    denom = max(len(ref_seq), len(cand_seq), 1)
    return round(matches / denom, 4), muts[:20]


class ScreenLinearPeptidePanelInput(ToolInput):
    sequences: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="List of 1 to 16 canonical linear peptide sequences to screen or verify in ONE call.",
    )
    sequence: str = Field(
        default="",
        max_length=1000,
        description="Optional single-sequence alias for sequences=[sequence].",
    )
    labels: list[str] = Field(
        default_factory=list,
        description="Optional labels matching sequences (e.g. ['1', '2', ...]); leave empty to auto-number.",
    )
    mode: str = Field(
        default="general",
        description="Screening context: 'general', 'cpp', 'amp', 'acp', 'avp', 'pk', 'protease', 'sa', or 'hormone' (hormone adds incretin GLP-1/GCGR motif & identity audit).",
    )
    reference_sequence: str = Field(
        default="",
        max_length=1000,
        description="Optional reference/parent/patented sequence to compute exact BLOSUM62 identity and point mutations.",
    )
    references: str = Field(
        default="",
        max_length=1000,
        description="Optional alias for reference_sequence ('none' disables).",
    )
    ph: float = Field(default=7.4, ge=0.0, le=14.0, description="pH for net charge calculation.")
    min_length: int = Field(default=0, ge=0, le=1000, description="Optional minimum length bound; 0 disables.")
    max_length: int = Field(default=0, ge=0, le=1000, description="Optional maximum length bound; 0 disables.")
    min_net_charge: float = Field(default=-99.0, ge=-100.0, le=100.0, description="Optional lower net charge bound; <=-99 disables.")
    max_net_charge: float = Field(default=99.0, ge=-50.0, le=100.0, description="Optional upper net charge bound; >=99 disables.")
    min_charge: float = Field(default=-99.0, ge=-100.0, le=100.0, description="Optional alias for min_net_charge.")
    max_charge: float = Field(default=99.0, ge=-50.0, le=100.0, description="Optional alias for max_net_charge.")
    max_homopolymer_run: int = Field(default=4, ge=1, le=1000, description="Homopolymer run warning/gate threshold (default 4; e.g. 100 disables).")
    max_identity_to_ref: float = Field(default=1.0, ge=0.0, le=1.0, description="Optional FTO/scaffold-hopping identity ceiling (1.0 disables).")
    max_pairwise_identity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Optional internal panel diversity ceiling between candidates (e.g. 0.70 or 0.80; 1.0 disables).",
    )

    @model_validator(mode="after")
    def _require_any_sequence(self):
        resolved = _resolve_sequences_arg(self.sequences, self.sequence)
        if not (1 <= len(resolved) <= 16):
            raise ValueError("Provide 1 to 16 sequences via 'sequences' (or a single 'sequence').")
        return self


def _resolve_panel_bounds(
    reference_sequence: str = "",
    references: str = "",
    min_net_charge: float = -99.0,
    min_charge: float = -99.0,
    max_net_charge: float = 99.0,
    max_charge: float = 99.0,
) -> tuple[str, float, float]:
    ref = (reference_sequence or "").strip()
    if not ref and isinstance(references, str):
        r2 = references.strip()
        if r2.lower() not in {"", "none", "null", "n/a"}:
            ref = r2
    eff_min_q = float(min_net_charge) if float(min_net_charge) > -98.0 else float(min_charge)
    eff_max_q = float(max_net_charge) if float(max_net_charge) < 98.0 else float(max_charge)
    return ref, eff_min_q, eff_max_q


def _screen_panel(
    sequences: list[str],
    labels: list[str] | None = None,
    mode: str = "general",
    reference_sequence: str = "",
    ph: float = 7.4,
    min_length: int = 0,
    max_length: int = 0,
    min_net_charge: float = -99.0,
    max_net_charge: float = 99.0,
    max_homopolymer_run: int = 4,
    max_identity_to_ref: float = 1.0,
    max_pairwise_identity: float = 1.0,
) -> dict[str, Any]:
    from Bio import __version__ as biopython_version

    if not isinstance(sequences, list) or not (1 <= len(sequences) <= 16):
        raise ValueError("sequences must contain 1 to 16 linear peptide strings.")
    use_labels = [str(x) for x in labels] if labels else None
    if use_labels is not None:
        if len(use_labels) >= len(sequences):
            resolved_labels = use_labels[: len(sequences)]
        else:
            resolved_labels = use_labels + [str(i + 1) for i in range(len(use_labels), len(sequences))]
    else:
        resolved_labels = [str(i + 1) for i in range(len(sequences))]

    mode_raw = str(mode or "general").strip().lower()
    _mode_aliases = {
        "acp": "amp",
        "avp": "amp",
        "acp_avp": "amp",
        "antimicrobial": "amp",
        "antiviral": "amp",
        "anticancer": "amp",
        "cell_penetrating": "cpp",
        "incretin": "hormone",
        "gpcr": "hormone",
        "pk": "general",
        "peptide_pk": "general",
        "protease": "general",
        "protease_substrate": "general",
        "sa": "general",
        "self_assembling": "general",
        "metabolic": "general",
        "epitope": "general",
        "immune": "general",
    }
    mode_norm = _mode_aliases.get(mode_raw, mode_raw)
    if mode_norm not in {"general", "cpp", "amp", "hormone"}:
        raise ValueError(
            "mode must be one of 'general', 'cpp', 'amp', 'acp', 'avp', 'pk', 'protease', 'sa', or 'hormone'."
        )

    ref_clean = _clean_sequence(reference_sequence) if reference_sequence and reference_sequence.strip() else ""

    seen_seq: dict[str, str] = {}
    items: list[dict[str, Any]] = []
    valid_seqs: list[tuple[str, str]] = []

    for idx, (label, raw_seq) in enumerate(zip(resolved_labels, sequences, strict=True), start=1):
        try:
            clean = _clean_sequence(raw_seq)
            m = _single_peptide_metrics(clean, float(ph), 100.0)
        except ValueError as exc:
            items.append({"index": idx, "label": label, "valid": False, "error": str(exc)})
            continue

        dup_of = seen_seq.get(clean)
        if dup_of is None:
            seen_seq[clean] = label
            valid_seqs.append((label, clean))

        hom_len, hom_aa = _max_homopolymer_run(clean)
        poly_r = _max_run(clean, frozenset("R"))
        trp_n = clean.count("W")
        phe_n = clean.count("F")
        tyr_n = clean.count("Y")
        n_res = m["length"]
        helix_pa = sum(_CHOU_FASMAN_ALPHA[ch] for ch in clean) / n_res
        ps_ddg = sum(_PACE_SCHOLTZ_DDG[ch] for ch in clean) / n_res
        gp_cnt = clean.count("G") + clean.count("P")
        st_cnt = clean.count("S") + clean.count("T")
        # Effective alpha-helical moment dampened when helix-breaker penalty is high
        helix_factor = max(0.0, min(1.0, (1.0 - max(0.0, ps_ddg - 0.35) / 0.85)))
        muh_eff = round(m["hydrophobic_moment_alpha"] * helix_factor, 3)
        entropy = round(_shannon_entropy(clean), 3)
        liabilities = _chemical_liabilities(clean)

        row: dict[str, Any] = {
            "index": idx,
            "label": label,
            "valid": True,
            "len": n_res,
            "charge": round(m["net_charge_at_ph"], 2),
            "charge_amidated_est": round(m["net_charge_at_ph"] + 1.0, 2),
            "q_per_aa": round(m["net_charge_at_ph"] / n_res, 3),
            "pI": round(m["isoelectric_point"], 2),
            "GRAVY": round(m["gravy"], 3),
            "muH_a": round(m["hydrophobic_moment_alpha"], 3),
            "muH_a_eff": muh_eff,
            "muH_b": round(m["hydrophobic_moment_beta"], 3),
            "helix_Pa": round(helix_pa, 3),
            "helix_ddG": round(ps_ddg, 3),
            "GP_count": gp_cnt,
            "ST_count": st_cnt,
            "Boman": round(m["boman_index"], 2),
            "hydro_frac": round(m["hydrophobic_fraction"], 3),
            "R": m["arg_count"],
            "K": m["lys_count"],
            "DE": m["anionic_de_count"],
            "W": trp_n,
            "F": phe_n,
            "Y": tyr_n,
            "aromatic_wfy": trp_n + phe_n + tyr_n,
            "C": m["cysteine_count"],
            "unique_aa": len(set(clean)),
            "entropy": entropy,
            "max_R_run": poly_r,
            "max_hom_run": f"{hom_len}{hom_aa}",
            "max_hydro_run": m["max_hydrophobic_run"],
        }
        if liabilities:
            row["chem_liabilities"] = liabilities
        if dup_of is not None:
            row["duplicate_of"] = dup_of

        if ref_clean:
            ident, muts = _seq_identity_and_muts(ref_clean, clean)
            row["identity_to_ref"] = ident
            row["mut_count_vs_ref"] = len(muts)
            if len(muts) <= 10:
                row["muts_vs_ref"] = muts

        if mode_norm == "hormone":
            id_glp1, _ = _seq_identity_and_muts(_REF_GLP1, clean)
            id_gcgr, _ = _seq_identity_and_muts(_REF_GCGR, clean)
            row["id_to_hGLP1"] = id_glp1
            row["id_to_hGCGR"] = id_gcgr
            row["nterm_1_10"] = clean[:10]
            if len(clean) >= 3:
                row["pos1_2_3"] = clean[:3]

        violations: list[str] = []
        if min_length > 0 and n_res < min_length:
            violations.append(f"len={n_res}<{min_length}")
        if max_length > 0 and n_res > max_length:
            violations.append(f"len={n_res}>{max_length}")
        if min_net_charge > -98.0 and m["net_charge_at_ph"] < min_net_charge:
            violations.append(f"charge={m['net_charge_at_ph']:.2f}<{min_net_charge}")
        if max_net_charge < 98.0 and m["net_charge_at_ph"] > max_net_charge:
            violations.append(f"charge={m['net_charge_at_ph']:.2f}>{max_net_charge}")
        if hom_len > max_homopolymer_run:
            violations.append(f"homopolymer={hom_len}{hom_aa}>{max_homopolymer_run}")
        if ref_clean and max_identity_to_ref < 0.9999 and row.get("identity_to_ref", 0.0) > max_identity_to_ref:
            violations.append(f"id_to_ref={row['identity_to_ref']}>{max_identity_to_ref}")
        if dup_of is not None:
            violations.append(f"duplicate_of_{dup_of}")
        row["passes_constraints"] = len(violations) == 0
        if violations:
            row["violations"] = violations
        items.append(row)

    # Compute panel pairwise max identity & closest pair (diversity check across all valid sequences up to 16)
    max_pair_id = None
    most_similar_pair = None
    if len(valid_seqs) >= 2:
        best_id = -1.0
        best_pair: list[str] | None = None
        for i in range(len(valid_seqs)):
            for j in range(i + 1, len(valid_seqs)):
                pid, _ = _seq_identity_and_muts(valid_seqs[i][1], valid_seqs[j][1])
                if pid > best_id:
                    best_id = pid
                    best_pair = [valid_seqs[i][0], valid_seqs[j][0]]
        max_pair_id = best_id
        if best_pair is not None:
            most_similar_pair = {"pair": best_pair, "identity": best_id}

    panel_passes_diversity = (
        True
        if (max_pair_id is None or max_pairwise_identity >= 0.9999)
        else (max_pair_id <= max_pairwise_identity + 1e-9)
    )

    valid_items = [it for it in items if it.get("valid")]
    if mode_norm == "hormone":
        ranked = sorted(
            valid_items,
            key=lambda it: (
                -max(float(it.get("id_to_hGLP1", 0.0)), float(it.get("id_to_hGCGR", 0.0))),
                -float(it.get("identity_to_ref", 0.0)),
                int(it["index"]),
            ),
        )
    elif mode_norm in {"cpp", "amp"}:
        # Heuristic screening sort: cationic (+2..+9), non-excessive GRAVY, preserved helicity (muH_a_eff), no poly-hydrophobic lysis risk
        def _bio_rank(it: dict[str, Any]) -> tuple:
            q = float(it["charge"])
            gravy = float(it["GRAVY"])
            muh_e = float(it["muH_a_eff"])
            lytic_pen = int(it["max_hydro_run"] >= 5) + int(gravy > 0.35) + int(it["max_R_run"] >= 5)
            q_ok = 1 if 2.0 <= q <= 10.0 else 0
            return (-q_ok, lytic_pen, -round(muh_e, 3), -round(q, 2), int(it["index"]))

        ranked = sorted(valid_items, key=_bio_rank)
    else:
        ranked = sorted(valid_items, key=lambda it: (-float(it["charge"]), -float(it["muH_a_eff"]), int(it["index"])))

    ranked_summary = [
        {
            "rank": r_i,
            "index": it["index"],
            "label": it["label"],
            "len": it["len"],
            "charge": it["charge"],
            "GRAVY": it["GRAVY"],
            "muH_a": it["muH_a"],
            "muH_a_eff": it["muH_a_eff"],
            "helix_Pa": it["helix_Pa"],
            "R": it["R"],
            "K": it["K"],
            "wfy": it["aromatic_wfy"],
            **(
                {"id_GLP1": it["id_to_hGLP1"], "id_GCGR": it["id_to_hGCGR"], "pos1_3": it.get("pos1_2_3", "")}
                if mode_norm == "hormone"
                else {}
            ),
        }
        for r_i, it in enumerate(ranked, start=1)
    ]

    body: dict[str, Any] = {
        "status": "ok",
        "tool": "screen_linear_peptide_panel",
        "version": PANEL_VERSION,
        "biopython_version": biopython_version,
        "mode": mode_norm,
        "count": len(sequences),
        "valid_count": len(valid_items),
        "max_pairwise_identity": max_pair_id,
        "most_similar_pair": most_similar_pair,
        "panel_passes_diversity": panel_passes_diversity,
        "items": items,
        "ranked_summary": ranked_summary,
    }
    body["evidence_id"] = "calculation:sha256:" + hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return body


def validate_linear_peptide_panel(result: Any, arguments: dict) -> bool:
    """Fail-closed recomputing validator for screen_linear_peptide_panel."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        resolved_seqs = _resolve_sequences_arg(arguments.get("sequences"), arguments.get("sequence"))
        ref, eff_min_q, eff_max_q = _resolve_panel_bounds(
            reference_sequence=arguments.get("reference_sequence", ""),
            references=arguments.get("references", ""),
            min_net_charge=arguments.get("min_net_charge", -99.0),
            min_charge=arguments.get("min_charge", -99.0),
            max_net_charge=arguments.get("max_net_charge", 99.0),
            max_charge=arguments.get("max_charge", 99.0),
        )
        expected = _screen_panel(
            sequences=resolved_seqs,
            labels=arguments.get("labels"),
            mode=arguments.get("mode", "general"),
            reference_sequence=ref,
            ph=arguments.get("ph", 7.4),
            min_length=arguments.get("min_length", 0),
            max_length=arguments.get("max_length", 0),
            min_net_charge=eff_min_q,
            max_net_charge=eff_max_q,
            max_homopolymer_run=arguments.get("max_homopolymer_run", 4),
            max_identity_to_ref=arguments.get("max_identity_to_ref", 1.0),
            max_pairwise_identity=arguments.get("max_pairwise_identity", 1.0),
        )
        return isinstance(parsed, dict) and parsed == expected
    except (ValueError, TypeError, KeyError, ImportError, RuntimeError):
        return False


@peppilot_tool(
    name="screen_linear_peptide_panel",
    description=(
        "Deterministically screen or verify 1 to 16 canonical linear peptide sequences in ONE call "
        "for CPP, AMP, ACP/AVP, PK, Protease, Self-Assembling, or Hormone/GPCR tasks: computes length, "
        "charge at pH 7.4 (+ estimated C-amidated charge), charge density, pI, GRAVY, ideal & helicity-dampened "
        "alpha/beta hydrophobic moment (muH_a, muH_a_eff), Chou-Fasman helix_Pa & Pace-Scholtz helix_ddG, "
        "Boman index, Arg/Lys/Trp/Phe/Tyr/aromatic_wfy/Cys/GP/ST counts, unique_aa, Shannon entropy, "
        "chemical liability motifs (DG/NG/DP/Met/unpaired Cys), max poly-Arg & homopolymer & hydrophobic runs, "
        "optional BLOSUM62 identity & mutations vs reference_sequence, internal panel pairwise max identity & "
        "most_similar_pair, optional GLP-1/GCGR incretin motif comparison (mode='hormone'), and Stage-0 bound checks."
    ),
    category="analysis",
    version=PANEL_VERSION,
    author="BioMA",
    args_schema=ScreenLinearPeptidePanelInput,
    tags=["peptide", "cpp", "amp", "acp", "hormone", "gpcr", "pk", "batch", "screening", "biopython"],
    result_kind="calculation",
    result_validator=validate_linear_peptide_panel,
)
def screen_linear_peptide_panel(
    sequences: list[str] | None = None,
    labels: list[str] | None = None,
    mode: str = "general",
    reference_sequence: str = "",
    ph: float = 7.4,
    min_length: int = 0,
    max_length: int = 0,
    min_net_charge: float = -99.0,
    max_net_charge: float = 99.0,
    max_homopolymer_run: int = 4,
    max_identity_to_ref: float = 1.0,
    max_pairwise_identity: float = 1.0,
    sequence: str = "",
    references: str = "",
    min_charge: float = -99.0,
    max_charge: float = 99.0,
) -> str:
    try:
        resolved_seqs = _resolve_sequences_arg(sequences, sequence)
        ref, eff_min_q, eff_max_q = _resolve_panel_bounds(
            reference_sequence=reference_sequence,
            references=references,
            min_net_charge=min_net_charge,
            min_charge=min_charge,
            max_net_charge=max_net_charge,
            max_charge=max_charge,
        )
        out = _screen_panel(
            sequences=resolved_seqs,
            labels=labels,
            mode=mode,
            reference_sequence=ref,
            ph=ph,
            min_length=min_length,
            max_length=max_length,
            min_net_charge=eff_min_q,
            max_net_charge=eff_max_q,
            max_homopolymer_run=max_homopolymer_run,
            max_identity_to_ref=max_identity_to_ref,
            max_pairwise_identity=max_pairwise_identity,
        )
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
