"""Formula- and charge-aware peptide LC-MS quality-control calculations.

This is analytical evidence matching, not a synthesis protocol. Mass matches
do not establish structure, stereochemistry, purity, or reaction conversion.
RDKit is loaded only on execution; the skill metadata is dependency-free.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

PROTON = 1.007276466621
ELECTRON = 0.000548579909065
ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br")
MAX_PEAKS = 10000
MAX_ISOTOPE = 6

# Free amino-acid elemental formulas expressed as dehydrated residues.
RESIDUES = {
    "A": "C3H5NO",
    "R": "C6H12N4O",
    "N": "C4H6N2O2",
    "D": "C4H5NO3",
    "C": "C3H5NOS",
    "E": "C5H7NO3",
    "Q": "C5H8N2O2",
    "G": "C2H3NO",
    "H": "C6H7N3O",
    "I": "C6H11NO",
    "L": "C6H11NO",
    "K": "C6H12N2O",
    "M": "C5H9NOS",
    "F": "C9H9NO",
    "P": "C5H7NO",
    "S": "C3H5NO2",
    "T": "C4H7NO2",
    "W": "C11H10N2O",
    "Y": "C9H9NO2",
    "V": "C5H9NO",
}


@dataclass(frozen=True)
class Species:
    label: str
    atoms: tuple[tuple[str, int], ...]
    fixed_charge: int = 0
    kind: str = "target"
    molecule_count: int = 1

    @property
    def composition(self) -> dict[str, int]:
        return dict(self.atoms)


def formula_text(atoms: dict[str, int]) -> str:
    return "".join(
        k + (str(atoms[k]) if atoms[k] != 1 else "")
        for k in ("C", "H", *sorted(set(atoms) - {"C", "H"}))
        if atoms.get(k, 0) > 0
    )


def formula_counts(formula: str) -> dict[str, int]:
    parts = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
    if not parts or "".join(a + b for a, b in parts) != formula:
        raise ValueError("Unsupported formula")
    if len({a for a, _ in parts}) != len(parts):
        raise ValueError("Repeated element in formula")
    result = {a: int(b or 1) for a, b in parts}
    if set(result) - set(ELEMENTS) or any(v <= 0 for v in result.values()):
        raise ValueError("Unsupported element or count")
    return result


def species(
    label: str,
    atoms: dict[str, int],
    fixed_charge: int = 0,
    kind: str = "target",
    *,
    molecule_count: int = 1,
) -> Species:
    if set(atoms) - set(ELEMENTS) or any(
        not isinstance(v, int) or v < 0 for v in atoms.values()
    ):
        raise ValueError(f"Invalid elemental composition for {label}")
    if fixed_charge < 0:
        raise ValueError("Negative permanent-charge species unsupported")
    return Species(
        label,
        tuple(sorted((k, v) for k, v in atoms.items() if v)),
        fixed_charge,
        kind,
        molecule_count,
    )


def shifted(
    parent: Species,
    label: str,
    delta: dict[str, int],
    *,
    fixed_delta: int = 0,
    kind: str = "formula_hypothesis",
) -> Species:
    atoms = parent.composition
    for k, v in delta.items():
        atoms[k] = atoms.get(k, 0) + v
    return species(
        label,
        atoms,
        parent.fixed_charge + fixed_delta,
        kind,
        molecule_count=parent.molecule_count,
    )


def _table():
    from rdkit import Chem

    return Chem.GetPeriodicTable()


@lru_cache(maxsize=64)
def _element(symbol: str) -> tuple[float, float, tuple[tuple[int, float, float], ...]]:
    """RDKit isotope table: nominal offset, exact mass delta, abundance."""
    pt = _table()
    number = pt.GetAtomicNumber(symbol)
    base = int(pt.GetMostCommonIsotope(number))
    mass = float(pt.GetMassForIsotope(number, base))
    # Every supported element has its most abundant isotope as lightest stable isotope.
    choices = []
    for isotope in range(base, base + 15):
        abundance = float(pt.GetAbundanceForIsotope(number, isotope)) / 100
        if abundance > 0:
            choices.append(
                (
                    isotope - base,
                    float(pt.GetMassForIsotope(number, isotope)) - mass,
                    abundance,
                )
            )
    if not choices or abs(sum(p for _, _, p in choices) - 1) > 0.002:
        raise ValueError(f"Incomplete isotope table for {symbol}")
    total = sum(p for _, _, p in choices)
    return (
        mass,
        float(pt.GetAtomicWeight(number)),
        tuple((n, dm, p / total) for n, dm, p in choices),
    )


def reference_species(notation: str, pH: float = 7.4):
    """Normalize proton-exchange state while preserving intrinsic sulfonium charge.

    The compiler returns a pH-specific graph. Its net q includes acid/base
    protonation and intrinsic positive sulfonium charge p. Altering only H by
    p-q produces a consistently proton-exchange-neutral reference (charge p).
    """
    from rdkit import Chem

    from peppilot.chemistry.notation import parse_notation

    if not isinstance(notation, str) or not notation.strip() or len(notation) > 4000:
        raise ValueError("Provide a nonempty notation of at most 4000 characters")
    if (
        isinstance(pH, bool)
        or not isinstance(pH, (float, int))
        or not math.isfinite(pH)
        or not 0 <= pH <= 14
    ):
        raise ValueError("pH must be finite and in [0,14]")
    comp = parse_notation(notation, pH=float(pH), verify_rdkit=True)
    if not comp.rdkit_verified or not comp.isomeric_smiles:
        raise ValueError("Verified RDKit graph required; install peppilot[lcms]")
    if comp.length > 120:
        raise ValueError("Peptide length exceeds 120 residues")
    mol = Chem.MolFromSmiles(comp.isomeric_smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Invalid or disconnected analyte graph")
    fixed = sum(
        1
        for x in comp.chemical_spec["charge_states"]
        if x.get("basis") == "alkylated sulfonium product"
    )
    if fixed != sum(
        1
        for a in mol.GetAtoms()
        if a.GetSymbol() == "S" and a.GetFormalCharge() == 1 and a.GetDegree() == 3
    ):
        raise ValueError("Permanent charge specification disagrees with graph")
    q = int(Chem.GetFormalCharge(mol))
    atoms = Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms())
    if q != comp.total_charge:
        raise ValueError("Compiler charge disagrees with RDKit graph")
    atoms["H"] += fixed - q
    return comp, species("target", dict(atoms), fixed)


def reference_mass(sp: Species) -> tuple[float, float]:
    """Monoisotopic and average reference-ion masses, with electron correction."""
    mono = sum(_element(k)[0] * v for k, v in sp.atoms) - sp.fixed_charge * ELECTRON
    average = sum(_element(k)[1] * v for k, v in sp.atoms) - sp.fixed_charge * ELECTRON
    return mono, average


def ion_mz(sp: Species, charge: int) -> float:
    if (
        isinstance(charge, bool)
        or not isinstance(charge, int)
        or charge < max(1, sp.fixed_charge)
        or charge > 12
    ):
        raise ValueError("Net positive charge must be >= permanent charge and <=12")
    return (reference_mass(sp)[0] + (charge - sp.fixed_charge) * PROTON) / charge


def isotope_envelope(sp: Species, charge: int, count: int = 5) -> dict[str, Any]:
    """Centroids of nominal isotopic bins (not resolved fine structure).

    Propagate probability and probability-weighted exact mass shift. The first
    count bins retain absolute probability; discarded tail is never renormalized.
    """
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or not 1 <= count <= MAX_ISOTOPE + 1
    ):
        raise ValueError("Isotope bin count must be an integer in [1,7]")
    from copy import deepcopy

    return deepcopy(_isotope_envelope(sp.atoms, sp.fixed_charge, charge, count))


@lru_cache(maxsize=256)
def _isotope_envelope(composition, fixed_charge, charge, count):
    sp = Species("composition", composition, fixed_charge)
    mz0 = ion_mz(sp, charge)
    atoms = sp.composition
    atoms["H"] = atoms.get("H", 0) + charge - sp.fixed_charge
    probs = [1.0] + [0.0] * (count - 1)
    moments = [0.0] * count
    for sym, n_atoms in atoms.items():
        distribution = _element(sym)[2]
        for _ in range(n_atoms):
            newp, newm = [0.0] * count, [0.0] * count
            for i, p in enumerate(probs):
                for delta, dm, abundance in distribution:
                    j = i + delta
                    if j >= count:
                        continue
                    newp[j] += p * abundance
                    newm[j] += (moments[i] + p * dm) * abundance
            probs, moments = newp, newm
    peaks = [
        {"isotope": i, "mz": mz0 + moments[i] / p / charge, "probability": p}
        for i, p in enumerate(probs)
        if p > 0
    ]
    return {
        "peaks": peaks,
        "captured_probability": sum(probs),
        "discarded_probability": max(0.0, 1 - sum(probs)),
        "resolution": "nominal_neutron_bin_centroid",
    }


def _residue_composition(monomer) -> dict[str, int]:
    if not monomer.n_methyl and monomer.nnaa_code is None:
        return formula_counts(RESIDUES[monomer.base_aa])
    _, d = reference_species(f"G-{monomer.raw}")
    atoms = d.composition
    for k, v in {"C": 2, "H": 5, "N": 1, "O": 2}.items():
        atoms[k] = atoms.get(k, 0) - v
    if any(v < 0 for v in atoms.values()):
        raise ValueError("Unrecognized residue formula")
    return atoms


def candidate_library(comp, target: Species) -> list[Species]:
    """Enumerate formula-level alternative analytes, not confirmed structures."""
    from peppilot.chemistry.notation import PEPTOID_MONOMERS

    output = [target]
    connections = comp.chemical_spec.get("connections", [])
    anchors = set()
    for c in connections:
        if "peptide_residue" in c:
            anchors.add(c["peptide_residue"])
        elif not c["connection_id"].startswith("head_to_tail"):
            for key in ("atom1", "atom2"):
                match = re.match(r"PEP:(\d+):", c.get(key, ""))
                if match:
                    anchors.add(int(match.group(1)))
            if c["connection_id"].startswith("n_chloroacetyl_thioether"):
                anchors.add(1)
    # Residue loss only when that site is not the support for a crosslink and
    # at least two residues remain. Site-isobaric candidates remain separate.
    for m in comp.monomers:
        if m.index not in anchors and comp.length > 2:
            residue = _residue_composition(m)
            output.append(
                shifted(
                    target,
                    f"deletion_at_{m.index}_{m.raw}",
                    {k: -v for k, v in residue.items()},
                )
            )
        if m.base_aa == "M" and m.nnaa_code is None and m.index not in anchors:
            output.append(
                shifted(target, f"methionine_oxidation_at_{m.index}", {"O": 1})
            )
        if (
            m.base_aa == "D"
            and m.nnaa_code is None
            and m.index not in anchors
            and m.index < comp.length
        ):
            following = comp.monomers[m.index]
            if (
                following.base_aa != "P"
                and not following.n_methyl
                and following.nnaa_code not in PEPTOID_MONOMERS
            ):
                output.append(
                    shifted(
                        target, f"aspartimide_formula_at_{m.index}", {"H": -2, "O": -1}
                    )
                )
    # Phase 2: composition-level alternatives only, restricted to canonical
    # accessible sites. No enumeration of combined modifications or prediction
    # of which reactions actually occurred.
    for m in comp.monomers:
        if m.index in anchors or m.nnaa_code is not None:
            continue
        if m.base_aa == "M":
            output.append(
                shifted(target, f"methionine_dioxidation_at_{m.index}", {"O": 2})
            )
        elif m.base_aa == "C":
            for n in (1, 2, 3):
                output.append(
                    shifted(target, f"cysteine_oxidation_O{n}_at_{m.index}", {"O": n})
                )
        if m.base_aa in "DESTY":
            output.append(
                shifted(
                    target,
                    f"retained_tert_butyl_formula_at_{m.index}",
                    {"C": 4, "H": 8},
                )
            )
        if m.base_aa == "K":
            output.append(
                shifted(
                    target,
                    f"retained_Boc_formula_at_{m.index}",
                    {"C": 5, "H": 8, "O": 2},
                )
            )
        if m.base_aa in "CNQH":
            output.append(
                shifted(
                    target, f"retained_trityl_formula_at_{m.index}", {"C": 19, "H": 14}
                )
            )
        if m.base_aa == "R":
            output.append(
                shifted(
                    target,
                    f"retained_Pbf_formula_at_{m.index}",
                    {"C": 13, "H": 16, "O": 3, "S": 1},
                )
            )
    if (
        comp.n_terminus == "free"
        and not any(c["connection_id"].startswith("head_to_tail") for c in connections)
        and 1 not in anchors
        and comp.monomers[0].nnaa_code is None
    ):
        output.append(
            shifted(target, "retained_N_Fmoc_formula", {"C": 15, "H": 10, "O": 2})
        )
        output.append(
            shifted(target, "retained_N_Boc_formula", {"C": 5, "H": 8, "O": 2})
        )

    # A dimer composition is not a confirmed covalent structure. Two copies
    # of a simple ring monomer have exactly the same m/z when charge doubles.
    # Do not enumerate arbitrary multiring/linker alternatives.
    simple_canonical = all(
        not m.n_methyl and m.nnaa_code is None for m in comp.monomers
    )
    if simple_canonical and target.fixed_charge == 0:
        twice = species(
            "two_target_copies",
            {k: 2 * v for k, v in target.atoms},
            kind="formula_hypothesis",
            molecule_count=2,
        )
        if comp.topology_class == "head_to_tail_cyclic" and len(connections) == 1:
            output.extend(
                [
                    shifted(twice, "cyclic_homodimer_formula", {}),
                    shifted(twice, "linear_homodimer_formula", {"H": 2, "O": 1}),
                ]
            )
        elif comp.topology_class == "disulfide_cyclic" and len(connections) == 1:
            output.extend(
                [
                    shifted(twice, "two_disulfide_homodimer_formula", {}),
                    shifted(twice, "one_disulfide_homodimer_formula", {"H": 2}),
                ]
            )
        elif (
            comp.topology_class == "linear"
            and sum(m.base_aa == "C" for m in comp.monomers) == 1
        ):
            output.append(shifted(twice, "disulfide_homodimer_formula", {"H": -2}))
    for c in connections:
        cid = c["connection_id"]
        if cid.startswith(("head_to_tail", "lactam")):
            output.append(shifted(target, f"open_{cid}", {"H": 2, "O": 1}))
        elif cid.startswith("disulfide"):
            output.append(shifted(target, f"reduced_{cid}", {"H": 2}))
        elif cid.startswith("rcm_olefin"):
            output.append(shifted(target, f"open_{cid}", {"C": 2, "H": 4}))
    # Unattached arms restore the original leaving atom and Cys thiol H,
    # or remove a permanent sulfonium charge for an unbound Met anchor.
    for component, leaving in (("TBMB", "Br"), ("DCA", "Cl")):
        arms = [c for c in connections if c.get("component_id") == component]
        expected = 3 if component == "TBMB" else 2
        if len(arms) != expected:
            continue  # avoid ambiguous multiple linker identities
        for n in range(1, len(arms)):
            for absent in combinations(arms, n):
                cys = sum(c["peptide_atom"] == "SG" for c in absent)
                met = n - cys
                positions = "_".join(str(c["peptide_residue"]) for c in absent)
                output.append(
                    shifted(
                        target,
                        f"{component}_unattached_arms_at_{positions}",
                        {leaving: n, "H": cys},
                        fixed_delta=-met,
                    )
                )
    output.append(
        shifted(
            target,
            "TFA_adduct_formula",
            {"C": 2, "H": 1, "F": 3, "O": 2},
            kind="adduct_hypothesis",
        )
    )
    return output


def _fragment_library(comp) -> list[tuple[str, float]]:
    """Canonical uncapped linear b/y ions only (positive, singly charged)."""
    if (
        comp.topology_class != "linear"
        or comp.n_terminus != "free"
        or comp.c_terminus != "free"
        or any(m.n_methyl or m.nnaa_code for m in comp.monomers)
    ):
        return []
    masses = [
        reference_mass(species("residue", formula_counts(RESIDUES[m.base_aa])))[0]
        for m in comp.monomers
    ]
    water = 2 * _element("H")[0] + _element("O")[0]
    total = sum(masses)
    fragments = []
    running = 0.0
    for i, mass in enumerate(masses[:-1], 1):
        running += mass
        fragments.extend(
            [
                (f"b{i}", running + PROTON),
                (f"y{len(masses) - i}", total - running + water + PROTON),
            ]
        )
    return fragments


def _float(value, label):
    if isinstance(value, bool):
        raise TypeError(f"Invalid {label}")
    try:
        v = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {label}") from exc
    if not math.isfinite(v):
        raise ValueError(f"Non-finite {label}")
    return v


def parse_peaks(rows) -> list[dict[str, float]]:
    if not isinstance(rows, list) or len(rows) > MAX_PEAKS:
        raise ValueError("Peaks must be a list of at most 10000 rows")
    output = []
    seen = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) not in (
            {"mz", "intensity"},
            {"mz", "intensity", "charge"},
        ):
            raise ValueError(f"Peak {i} requires mz and intensity; optional charge")
        mz, intensity = _float(row["mz"], "mz"), _float(row["intensity"], "intensity")
        if mz <= 0 or intensity < 0 or mz in seen:
            raise ValueError("Require positive unique m/z and nonnegative intensity")
        seen.add(mz)
        result = {"mz": mz, "intensity": intensity}
        if "charge" in row:
            charge = row["charge"]
            if isinstance(charge, str) and charge.isascii() and charge.isdecimal():
                charge = int(charge)
            if (
                isinstance(charge, bool)
                or not isinstance(charge, int)
                or not 1 <= charge <= 12
            ):
                raise ValueError("Peak charge must be an integer in [1,12]")
            result["charge"] = charge
        output.append(result)
    return sorted(output, key=lambda row: row["mz"])


def load_peak_csv(path: str | Path) -> list[dict[str, float]]:
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise ValueError("CSV exceeds 2 MB")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or sorted(reader.fieldnames) not in (
            ["intensity", "mz"],
            ["charge", "intensity", "mz"],
        ):
            raise ValueError(
                "CSV must contain mz,intensity and optional charge columns"
            )
        rows = []
        for row in reader:
            if len(rows) >= MAX_PEAKS:
                raise ValueError("Too many peak rows")
            if row.get("charge") == "":
                del row["charge"]
            rows.append(row)
    return parse_peaks(rows)


def ppm_error(observed, expected):
    return (observed - expected) / expected * 1e6


def _match(peaks, targets, tolerance):
    """Retain every candidate within tolerance; no arbitrary tie-breaking."""
    import bisect

    ordered = sorted(targets, key=lambda t: t["mz"])
    masses = [t["mz"] for t in ordered]
    fractional = tolerance / 1e6
    matches = []
    for peak in peaks:
        obs = peak["mz"]
        lo = bisect.bisect_left(masses, obs / (1 + fractional))
        hi = bisect.bisect_right(masses, obs / (1 - fractional))
        hits = [
            {**t, "ppm_error": ppm_error(obs, t["mz"])}
            for t in ordered[lo:hi]
            if abs(ppm_error(obs, t["mz"])) <= tolerance
            and ("charge" not in peak or peak["charge"] == t.get("charge"))
        ]
        if hits:
            groups = {}
            for hit in hits:
                key = (
                    hit.get("formula"),
                    hit.get("reference_charge"),
                    hit.get("charge"),
                    hit.get("isotope"),
                )
                if key[0] is None:
                    key = (*key, hit["label"])
                groups.setdefault(key, []).append(hit["label"])
            matches.append(
                {
                    **peak,
                    "hits": hits,
                    "ambiguous": len(hits) != 1,
                    "formula_ion_group_count": len(groups),
                    "formula_ion_groups": [
                        {
                            "formula": k[0],
                            "reference_charge": k[1],
                            "charge": k[2],
                            "isotope": k[3],
                            "labels": labels,
                        }
                        for k, labels in groups.items()
                    ],
                    "identity_confirmed": False,
                }
            )
    return matches


def analyze(
    notation: str,
    *,
    peaks=None,
    ppm_tolerance: float = 10.0,
    max_charge: int = 4,
    isotope_bins: int = 5,
    pH: float = 7.4,
    spectrum_type: str = "ms1",
    precursor_mz=None,
    precursor_charge: int | None = None,
) -> dict[str, Any]:
    tolerance = _float(ppm_tolerance, "ppm_tolerance")
    if not 0 < tolerance <= 1000:
        raise ValueError("ppm_tolerance must be >0 and <=1000")
    if (
        isinstance(max_charge, bool)
        or not isinstance(max_charge, int)
        or not 1 <= max_charge <= 12
    ):
        raise ValueError("max_charge must be an integer in [1,12]")
    if (
        isinstance(isotope_bins, bool)
        or not isinstance(isotope_bins, int)
        or not 1 <= isotope_bins <= MAX_ISOTOPE + 1
    ):
        raise ValueError("isotope_bins must be an integer in [1,7]")
    if spectrum_type not in ("ms1", "ms2"):
        raise ValueError("spectrum_type must be ms1 or ms2")
    if precursor_mz is not None and spectrum_type != "ms2":
        raise ValueError("precursor_mz is only meaningful for ms2")
    if precursor_charge is not None and (
        spectrum_type != "ms2"
        or precursor_mz is None
        or isinstance(precursor_charge, bool)
        or not isinstance(precursor_charge, int)
        or not 1 <= precursor_charge <= 12
    ):
        raise ValueError(
            "precursor_charge requires MS2 precursor_mz and an integer in [1,12]"
        )
    comp, target = reference_species(notation, pH)
    if max_charge < target.fixed_charge:
        raise ValueError("max_charge below intrinsic charge")
    rows = parse_peaks([] if peaks is None else peaks)
    library = candidate_library(comp, target)
    targets, records, precursor_targets = [], [], []
    for sp in library:
        mono, avg = reference_mass(sp)
        parent_atoms = {k: n * sp.molecule_count for k, n in target.atoms}
        atoms = sp.composition
        parent_delta = {
            k: atoms.get(k, 0) - parent_atoms.get(k, 0)
            for k in sorted(set(atoms) | set(parent_atoms))
            if atoms.get(k, 0) != parent_atoms.get(k, 0)
        }
        record = {
            "label": sp.label,
            "kind": sp.kind,
            "formula": formula_text(sp.composition),
            "reference_charge": sp.fixed_charge,
            "reference_monoisotopic_mass": mono,
            "reference_average_mass": avg,
            "molecule_count": sp.molecule_count,
            "delta_elements_vs_single_target": {
                k: sp.composition.get(k, 0) - target.composition.get(k, 0)
                for k in sorted(set(sp.composition) | set(target.composition))
                if sp.composition.get(k, 0) != target.composition.get(k, 0)
            },
            "reference_mass_delta_vs_single_target": mono - reference_mass(target)[0],
            "delta_elements_vs_parent_copies": parent_delta,
            "reference_mass_delta_vs_parent_copies": mono
            - reference_mass(target)[0] * sp.molecule_count,
            "identity_confirmed": False,
            "ions": [],
        }
        for z in range(max(1, sp.fixed_charge), max_charge + 1):
            mz = ion_mz(sp, z)
            ion = {
                "charge": z,
                "mz": mz,
                "label": sp.label,
                "kind": sp.kind,
                "formula": record["formula"],
                "reference_charge": sp.fixed_charge,
                "molecule_count": sp.molecule_count,
            }
            precursor_targets.append(ion)
            if sp.kind == "target" or (spectrum_type == "ms1" and rows):
                envelope = isotope_envelope(sp, z, isotope_bins)
                if sp.kind == "target":
                    record["ions"].append({**ion, "isotope_envelope": envelope})
                else:
                    record["ions"].append(ion)
                targets.extend(
                    {**ion, "mz": p["mz"], "isotope": p["isotope"]}
                    for p in envelope["peaks"]
                )
            else:
                record["ions"].append(ion)
        records.append(record)
    warnings = [
        "Mass agreement alone does not confirm chemical identity or purity.",
        "Ion area ratios cannot quantify reaction conversion without calibrated response and chromatography.",
        "Alternative byproduct/adduct formulas are hypotheses; isobaric and modeled isotope matches are retained.",
        "Positive proton-addition series only; charge states below permanent charge are not modeled.",
        "Signal fraction excludes ambiguous and unmatched peaks; it is not purity or conversion.",
        "Optional peak charges filter candidates only; they must be assigned independently by the user or instrument.",
        "A dimer and monomer can share m/z at different charge states; a single formula match cannot distinguish covalent topology or site.",
        "Unmodeled or combined modifications may be absent from the finite candidate library.",
    ]
    if spectrum_type == "ms1":
        matches = _match(rows, targets, tolerance)
        precursor_matches = []
        table = "intact_ms1_matches"
    else:
        frags = [
            {"label": lab, "mz": mz, "kind": "canonical_linear_fragment", "charge": 1}
            for lab, mz in _fragment_library(comp)
        ]
        if not frags:
            warnings.append(
                "Fragment annotation unavailable for capped, modified or cyclic peptides."
            )
        matches = _match(rows, frags, tolerance)
        precursor_matches = []
        if precursor_mz is not None:
            pmz = _float(precursor_mz, "precursor_mz")
            if pmz <= 0:
                raise ValueError("precursor_mz must be positive")
            precursor = {"mz": pmz, "intensity": 0.0}
            if precursor_charge is not None:
                precursor["charge"] = precursor_charge
            precursor_matches = _match([precursor], precursor_targets, tolerance)
        warnings.append(
            "MS2 product ions are never treated as intact target/byproduct evidence."
        )
        table = "ms2_fragment_matches"
    unique_mono = [
        r
        for r in matches
        if not r["ambiguous"]
        and r["hits"][0]["kind"] == "target"
        and r["hits"][0].get("isotope") == 0
        and r["intensity"] > 0
    ]
    # This is observed ion signal among uniquely matched positive MS1 peaks,
    # NOT estimated molar abundance, purity or chemical conversion.
    signal = None
    if spectrum_type == "ms1":
        unique = [r for r in matches if not r["ambiguous"] and r["intensity"] > 0]
        scale = max((r["intensity"] for r in unique), default=0.0)
        if scale:
            denominator = sum(r["intensity"] / scale for r in unique)
            signal = (
                sum(
                    r["intensity"] / scale
                    for r in unique
                    if r["hits"][0]["kind"] == "target"
                )
                / denominator
            )
    evidence = {}
    if spectrum_type == "ms1":
        for match in matches:
            if match["intensity"] <= 0:
                continue
            for hit in match["hits"]:
                if hit["kind"] == "target" or hit.get("isotope") != 0:
                    continue
                entry = evidence.setdefault(
                    hit["label"],
                    {
                        "unique_monoisotopic_peak_count": 0,
                        "ambiguous_monoisotopic_peak_count": 0,
                        "identity_confirmed": False,
                    },
                )
                field = (
                    "ambiguous_monoisotopic_peak_count"
                    if match["ambiguous"]
                    else "unique_monoisotopic_peak_count"
                )
                entry[field] += 1
    for record in records[1:]:
        record["ms1_evidence"] = (
            evidence.get(record["label"]) if spectrum_type == "ms1" else None
        )
    return {
        "schema_version": "peptide-lcms-qc/1.0",
        "status": "ok",
        "canonical_helm": comp.canonical_helm,
        "chemical_hash": comp.chemical_hash,
        "topology_class": comp.topology_class,
        "spectrum_type": spectrum_type,
        "ppm_tolerance": tolerance,
        "target": records[0],
        "formula_hypotheses": records[1:],
        table: matches,
        "precursor_matches": precursor_matches,
        "unique_target_monoisotopic_peak_count": len(unique_mono),
        "matched_peak_count": len(matches),
        "peak_count": len(rows),
        "observed_target_signal_fraction_of_unique_matches": signal,
        "target_evidence": (
            (
                "compatible_ms2_precursor_metadata_only"
                if any(
                    not m["ambiguous"] and m["hits"][0]["kind"] == "target"
                    for m in precursor_matches
                )
                else "no_unique_compatible_ms2_precursor_metadata"
            )
            if spectrum_type == "ms2"
            else "mass_compatible"
            if unique_mono
            else "no_unique_positive_monoisotopic_target_peak"
        ),
        "identity_confirmed": False,
        "conversion_estimate": None,
        "warnings": warnings,
    }
