"""Standard-library helpers shared by the SPURS tool and its isolated worker.

The helpers stay pure-Python so the BioMA runtime (which does not install torch)
can validate inputs, source identity and PDB/sequence correspondence before any
GPU worker starts.  No network, model or checkpoint code runs here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
MUTATION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])([1-9]\d{0,4})([ACDEFGHIKLMNPQRSTVWY])$")

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",  # SPURS' own PDB reader maps selenomethionine HETATM to MET.
}

MAX_PDB_BYTES = 50 * 1024 * 1024
BACKBONE_ATOMS = ("N", "CA", "C", "O")


class PdbValidationError(ValueError):
    """Input PDB cannot be represented as a single complete SPURS chain."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_digest(path: str | Path, *, size: int | None = None, max_bytes: int | None = None) -> tuple[str, int]:
    """Return (sha256, size) for a regular file, rejecting oversized paths."""
    p = Path(path)
    stat = p.stat()
    if max_bytes is not None and stat.st_size > max_bytes:
        raise ValueError(f"file larger than allowed limit: {p}")
    if size is not None and stat.st_size != size:
        raise ValueError(f"file size mismatch for {p}: expected {size}, got {stat.st_size}")
    return sha256_file(p), stat.st_size


def source_tree_sha256(root: str | Path) -> str:
    """Deterministic digest over every regular file under a reviewed source root.

    ``__pycache__`` directories and orphan ``.pyc`` files are excluded so a
    bytecode cache cannot silently change the pinned identity.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise ValueError(f"source root is not a directory: {root_path}")
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if name.endswith(".pyc"):
                continue
            full = Path(dirpath) / name
            if not full.is_file() or full.is_symlink():
                continue
            rel = full.relative_to(root_path).as_posix()
            entries.append((rel, sha256_file(full)))
    entries.sort()
    payload = "".join(f"{rel} {digest}\n" for rel, digest in entries)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def normalize_sequence(sequence: str, *, min_length: int = 4, max_length: int = 1000) -> str:
    if not isinstance(sequence, str):
        raise ValueError("sequence must be a string")  # noqa: TRY004 - callers catch ValueError
    value = sequence.strip().upper()
    if not (min_length <= len(value) <= max_length):
        raise ValueError(f"sequence length must be in [{min_length}, {max_length}]")
    if not set(value) <= set(CANONICAL_AA):
        raise ValueError(f"sequence must contain only standard amino-acid letters {CANONICAL_AA}")
    return value


def _parse_mutation_token(token: str) -> tuple[str, int, str]:
    match = MUTATION_RE.fullmatch(token)
    if match is None:
        raise ValueError(f"invalid mutation token {token!r}; expected e.g. 'W1A'")
    wild_type, position, mutant = match.group(1), int(match.group(2)), match.group(3)
    return wild_type, position, mutant


def parse_single_mutation_list(text: str, *, max_items: int = 200) -> list[str]:
    """Parse comma/whitespace-separated single substitutions for the SPURS-1 model."""
    if not isinstance(text, str) or not text.strip():
        return []
    tokens = [part for part in re.split(r"[,;\s]+", text.strip()) if part]
    if len(tokens) > max_items:
        raise ValueError(f"too many mutations: {len(tokens)} > {max_items}")
    normalized: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        wt, position, mutant = _parse_mutation_token(token.upper())
        canonical = f"{wt}{position}{mutant}"
        if canonical in seen:
            raise ValueError(f"duplicate mutation token {canonical}")
        seen.add(canonical)
        normalized.append(canonical)
    return normalized


def parse_multi_mutation_sets(text: str, *, max_sets: int = 100) -> list[list[str]]:
    """Parse semicolon-separated double-mutation candidate sets for spurs_multi.

    Each candidate set is two comma/space-separated substitutions, for example
    ``V2C,P3T;W1A,V2Y``.  The upstream multi checkpoint was trained on exactly
    two substitutions per MegaScale double mutant, so other sizes fail closed.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    raw_sets = [part.strip() for part in re.split(r"[;]", text) if part.strip()]
    if len(raw_sets) > max_sets:
        raise ValueError(f"too many mutation sets: {len(raw_sets)} > {max_sets}")
    sets: list[list[str]] = []
    for raw in raw_sets:
        tokens = [part for part in re.split(r"[,;\s]+", raw) if part]
        if len(tokens) != 2:
            raise ValueError(
                f"spurs_multi needs exactly two substitutions per candidate set; got {len(tokens)} in {raw!r}"
            )
        normalized = [_parse_mutation_token(token.upper()) for token in tokens]
        canonical = [f"{wt}{position}{mutant}" for wt, position, mutant in normalized]
        sets.append(canonical)
    return sets


def validate_mutations_against_sequence(
    mutations: list[str] | list[list[str]],
    sequence: str,
    *,
    multi: bool,
) -> None:
    """Fail closed when a requested substitution does not match the supplied chain."""
    if multi:
        for mutation_set in mutations:  # type: ignore[union-attr]
            positions: list[int] = []
            for token in mutation_set:
                wild_type, position, mutant = _parse_mutation_token(token)
                if not 1 <= position <= len(sequence):
                    raise ValueError(f"mutation position out of range for {token}")
                if sequence[position - 1] != wild_type:
                    raise ValueError(
                        f"mutation {token} wild type {wild_type} does not match sequence "
                        f"residue {sequence[position - 1]} at position {position}"
                    )
                if mutant == wild_type:
                    raise ValueError(f"mutation {token} is not a substitution (mutant equals wild type)")
                if position in positions:
                    raise ValueError(f"duplicate position {position} in candidate set {mutation_set}")
                positions.append(position)
    else:
        for token in mutations:  # type: ignore[assignment]
            wild_type, position, mutant = _parse_mutation_token(token)
            if not 1 <= position <= len(sequence):
                raise ValueError(f"mutation position out of range for {token}")
            if sequence[position - 1] != wild_type:
                raise ValueError(
                    f"mutation {token} wild type {wild_type} does not match sequence "
                    f"residue {sequence[position - 1]} at position {position}"
                )
            if mutant == wild_type:
                raise ValueError(f"mutation {token} is not a substitution (mutant equals wild type)")


def parse_pdb_chain(pdb_path: str | Path, chain_id: str, expected_sequence: str) -> dict[str, object]:
    """Strictly extract one SPURS-compatible PDB chain and verify correspondence.

    Mirrors the semantics of SPURS' own ``alt_parse_PDB`` reader (ATOM records,
    HETATM MSE-as-MET, residue-number/insertion-code ordering) but fails closed
    on missing residue numbers, non-standard residues, missing backbone atoms
    or non-finite coordinates, which SPURS would otherwise silently replace with
    gaps/zeros.  Returns a small metadata dict.
    """
    if not isinstance(chain_id, str) or not re.fullmatch(r"[A-Za-z0-9]", chain_id or ""):
        raise PdbValidationError("chain_id must be a single alphanumeric PDB chain identifier")
    path = Path(pdb_path)
    if not path.is_file():
        raise PdbValidationError(f"PDB file not found: {path}")
    if path.stat().st_size > MAX_PDB_BYTES:
        raise PdbValidationError(f"PDB file exceeds {MAX_PDB_BYTES} bytes: {path}")

    residues: dict[tuple[int, str], dict[str, object]] = {}
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise PdbValidationError(f"could not read PDB file: {path}") from exc

    for line in raw.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue
        residue_name = line[17:20].strip()
        if line.startswith("HETATM"):
            if residue_name != "MSE":
                continue
            residue_name = "MET"
        if line[21:22] != chain_id:
            continue
        residue_field = line[22:27].strip()
        if not residue_field:
            continue
        if residue_field[-1].isalpha():
            insertion_code, number_text = residue_field[-1], residue_field[:-1]
        else:
            insertion_code, number_text = "", residue_field
        if not number_text.lstrip("+-").isdigit():
            raise PdbValidationError(f"unparseable PDB residue number {residue_field!r}")
        residue_number = int(number_text)
        atom_name = line[12:16].strip()
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError as exc:
            raise PdbValidationError(f"unparseable PDB coordinates for {residue_name}{residue_number}") from exc
        if not all(math.isfinite(value) for value in xyz):
            raise PdbValidationError(f"non-finite coordinates for {residue_name}{residue_number}")
        key = (residue_number, insertion_code)
        entry = residues.setdefault(key, {"name": residue_name, "atoms": {}})
        if not isinstance(entry["atoms"], dict):
            raise PdbValidationError("internal PDB residue state is invalid")
        # First altloc record wins, matching SPURS' own reader.
        entry["atoms"].setdefault(atom_name, xyz)

    if not residues:
        raise PdbValidationError(f"PDB chain {chain_id!r} contains no ATOM records: {path}")

    min_number = min(key[0] for key in residues)
    max_number = max(key[0] for key in residues)
    sequence_parts: list[str] = []
    residue_numbers: list[int] = []
    for residue_number in range(min_number, max_number + 1):
        keys = sorted(key for key in residues if key[0] == residue_number)
        if not keys:
            raise PdbValidationError(
                f"PDB chain {chain_id!r} has a gap at residue number {residue_number}; "
                "SPURS cannot score an incomplete chain"
            )
        for key in keys:
            entry = residues[key]
            one_letter = THREE_TO_ONE.get(str(entry["name"]))
            if one_letter is None:
                raise PdbValidationError(
                    f"non-standard residue {entry['name']!r} at PDB position {key[0]}{key[1]}"
                )
            atoms = entry["atoms"]
            if not isinstance(atoms, dict):
                raise PdbValidationError("internal PDB residue state is invalid")
            for atom in BACKBONE_ATOMS:
                if atom not in atoms:
                    raise PdbValidationError(
                        f"missing backbone atom {atom} for {entry['name']}{key[0]}{key[1]}"
                    )
            sequence_parts.append(one_letter)
            residue_numbers.append(residue_number)

    parsed_sequence = "".join(sequence_parts)
    if parsed_sequence != expected_sequence:
        raise PdbValidationError(
            "PDB chain sequence does not match the supplied sequence "
            f"(parsed length {len(parsed_sequence)}, supplied length {len(expected_sequence)})"
        )
    return {
        "chain_id": chain_id,
        "sequence": parsed_sequence,
        "residue_count": len(parsed_sequence),
        "first_residue_number": min_number,
        "last_residue_number": max_number,
    }


def matrix_sha256(matrix: list[list[float]]) -> str:
    """Canonical digest for a rounded L x 20 predicted-ddG matrix."""
    rounded = [[round(float(value), 6) for value in row] for row in matrix]
    payload = json.dumps(rounded, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def ddg_direction(value: float) -> str:
    if value < -1e-12:
        return "stabilizing"
    if value > 1e-12:
        return "destabilizing"
    return "neutral"


def ddg_entry(value: float, position: int, mutant: str, sequence: str) -> dict[str, object]:
    wild_type = sequence[position - 1]
    return {
        "mutation": f"{wild_type}{position}{mutant}",
        "position_1based": position,
        "wild_type": wild_type,
        "mutant": mutant,
        "predicted_ddg": round(float(value), 9),
        "direction": ddg_direction(float(value)),
    }


def top_ddg_entries(
    matrix: list[list[float]], sequence: str, *, limit: int = 5
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Deterministic top stabilizing (lowest) and destabilizing (highest) entries."""
    entries: list[tuple[float, int, int, str]] = []
    for index, residue in enumerate(sequence, start=1):
        wild_type_column = CANONICAL_AA.index(residue)
        for aa_index, mutant in enumerate(CANONICAL_AA):
            if aa_index == wild_type_column:
                continue
            entries.append((float(matrix[index - 1][aa_index]), index, aa_index, mutant))
    ascending = sorted(entries, key=lambda item: (item[0], item[1], item[2]))
    descending = sorted(entries, key=lambda item: (-item[0], item[1], item[2]))
    stabilizing = [ddg_entry(value, position, mutant, sequence) for value, position, _, mutant in ascending[:limit]]
    destabilizing = [ddg_entry(value, position, mutant, sequence) for value, position, _, mutant in descending[:limit]]
    return stabilizing, destabilizing
