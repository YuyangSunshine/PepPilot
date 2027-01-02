"""OpenFF (Sage / Interchange) parameterization & OpenMM minimization engine.

NAGL -> AM1-BCC charge assignment and formal-charge conservation workflow adapted
from matsunagalab/mdclaw (mdclaw/amber/openmm_build.py, MIT License, Copyright (c)
2026 Yasuhiro Matsunaga, Matsunaga Lab, Saitama University), extended for PepPilot
Track #7 with:
- BILN/HELM & SMILES non-canonical cyclic/stapled/peptoid parameterization,
- explicit ``charge_from_molecules`` preservation & exported OpenMM/Interchange
  charge verification,
- OpenMM XML triple & GROMACS export + real OpenMM energy minimization linked to
  PepPilot's Stage-2 ``conformer_geometry/1.0`` validator,
- strict Track #7 QM/RESP sign-off provenance & promotion gates.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
from typing import Any, Literal

from .errors import ToolError, ToolErrorType

try:
    from .errors import get_guardrail_action as _upstream_get_guardrail_action
except ImportError:  # pragma: no cover - upstream main before PR #18
    _upstream_get_guardrail_action = None

DEFAULT_OPENFF_FORCEFIELD = "openff-2.2.0.offxml"
DEFAULT_NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
CHARGE_CONSERVATION_TOLERANCE_E = 1e-4
EXPORTED_PER_ATOM_CHARGE_TOLERANCE_E = 1e-3

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VALID_CHARGE_METHODS = frozenset({"nagl", "am1bcc"})
_VALID_EXPORT_FORMATS = frozenset({"openmm_xml", "gromacs"})
_VALID_INPUT_FORMATS = frozenset({"auto", "smiles", "notation"})
_SMILES_SYNTAX_CHARS = frozenset("[]=#\\/")
_PEPTIDE_CROSSLINK_RE = re.compile(
    r"@(?:TBMB|TATA|DBMB|RCM(?:_[EZ])?|STAPLE(?:_[EZ])?|DCA|BTA|HFB|DFB|THIOACETAL|thioether|disulfide|lactam(?:_[NC]|_head|_tail)?|[NC]_lactam|cuaac|triazole|click)\(",
    re.IGNORECASE,
)
_BILN_CHAIN_RE = re.compile(
    r"^[A-Za-z0-9(),]+(?:-[A-Za-z0-9(),]+){2,}(?:\.[A-Za-z0-9_]+(?:\(\d+,\d+\))+)*$"
)
_BILN_CAPPED_OR_ANCHORED_RE = re.compile(
    r"^(?:(?:ac|clac)-[A-Za-z0-9(),.-]+|[A-Za-z0-9(),.-]+-(?:nh2|am)|[A-Za-z0-9()]+\(\d+,\d+\)(?:-[A-Za-z0-9(),]+)+)$",
    re.IGNORECASE,
)

_LOCAL_GUARDRAIL_ACTIONS: dict[str, str] = {
    "ok": "Success; proceed to the next step.",
    "openff_invalid_input": "Check the BILN/HELM notation, SMILES stereochemistry, forcefield name, or numeric options.",
    "openff_backend_unavailable": (
        "Install optional OpenFF/OpenMM dependencies (rdkit, openff-toolkit, openff-interchange, openmm) "
        "via conda-forge before running OpenFF parameterization."
    ),
    "openff_charge_assignment_failed": (
        "Inspect formal charges, protonation state, and NAGL/AM1-BCC dependencies; confirm |sum(q) - Q| <= 1e-4 e."
    ),
    "openmm_minimization_failed": (
        "Inspect exported OpenMM system.xml/state.xml for steric clashes or non-finite forces before retrying minimization."
    ),
    "qm_resp_backend_unavailable": (
        "Install optional QM/RESP dependencies (rdkit, numpy, psi4, and optionally ambertools) via conda-forge."
    ),
    "qm_resp_execution_failed": (
        "Inspect QM SCF convergence, conformer geometry, or torsion scan constraints before retrying sign-off."
    ),
    "qm_resp_signoff_incomplete": (
        "Keep approved=False until multi-conformer (>=2) QM/RESP charges, torsion scan verification, "
        "charge conservation (|sum(q) - Q| <= 1e-4 e), and SHA-256 artifact manifests are complete."
    ),
    "qm_resp_artifact_missing": "Regenerate or restore all declared QM/RESP artifacts inside root_dir.",
    "qm_resp_artifact_hash_mismatch": "Re-verify file integrity and regenerate the manifest SHA-256 checksums.",
}


def _guardrail_action(code: str, fallback: str = "") -> str:
    if _upstream_get_guardrail_action is not None:
        try:
            text = _upstream_get_guardrail_action(code, fallback)
            if text:
                return str(text)
        except Exception:  # noqa: BLE001
            pass
    return _LOCAL_GUARDRAIL_ACTIONS.get(code, fallback or "Inspect the reported error details before retrying.")


def _make_tool_error(
    message: str,
    *,
    error_type: ToolErrorType,
    retriable: bool,
    code: str,
    backend: str = "OpenFF",
    next_action: str | None = None,
) -> ToolError:
    action = next_action or _guardrail_action(code)
    err = ToolError(message, error_type=error_type, retriable=retriable, backend=backend)
    err.code = code  # type: ignore[attr-defined]
    err.next_action = action  # type: ignore[attr-defined]
    return err


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError, AttributeError):
        return False


def _dist_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_safe_relative_path(raw: str) -> bool:
    if not raw or "\x00" in raw:
        return False
    win_path = PureWindowsPath(raw)
    if PurePosixPath(raw).is_absolute() or win_path.is_absolute() or bool(win_path.drive):
        return False
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/"):
        return False
    parts = PurePosixPath(normalized).parts
    if not parts or any(part == ".." for part in parts):
        return False
    return True


def _resolve_confined_regular_file(root_resolved: Path, rel_str: str) -> tuple[Path | None, str | None]:
    """Confine a relative path inside ``root_resolved``, rejecting symlinks and escapes."""
    if not _is_safe_relative_path(rel_str):
        return None, f"unsafe artifact path rejected (absolute, drive-relative, or traversal): {rel_str!r}"
    current = root_resolved
    for part in PurePosixPath(rel_str.replace("\\", "/")).parts:
        current = current / part
        if current.is_symlink():
            return None, f"symlink artifact path rejected: {rel_str!r}"
    try:
        target = current.resolve()
    except OSError as exc:
        return None, f"cannot resolve artifact path {rel_str!r}: {exc}"
    if not target.is_relative_to(root_resolved):
        return None, f"artifact path escapes root_dir: {rel_str!r}"
    if not target.is_file():
        return None, f"artifact file missing: {rel_str}"
    return target, None


def _parse_manifest_artifacts(artifacts: Any) -> tuple[list[tuple[str, str]], list[str]]:
    """Normalize manifest ``artifacts`` (dict or list) into ``(rel_path, sha256)`` pairs."""
    entries: list[tuple[str, str]] = []
    parse_errors: list[str] = []

    if isinstance(artifacts, dict):
        if not artifacts:
            return [], ["artifacts mapping is empty"]
        for key, value in artifacts.items():
            if isinstance(value, str):
                entries.append((str(key), value))
            elif isinstance(value, dict):
                rel = value.get("relative_path") or value.get("path") or value.get("file") or key
                sha = value.get("sha256")
                if not isinstance(rel, str) or not isinstance(sha, str):
                    parse_errors.append(f"artifact entry {key!r} must provide string relative_path and sha256")
                    continue
                entries.append((rel, sha))
            else:
                parse_errors.append(f"artifact entry {key!r} must be a sha256 hex string or dict")
        return entries, parse_errors

    if isinstance(artifacts, list):
        if not artifacts:
            return [], ["artifacts list is empty"]
        for idx, item in enumerate(artifacts):
            if not isinstance(item, dict):
                parse_errors.append(f"artifacts[{idx}] must be a dict with relative_path and sha256")
                continue
            rel = item.get("relative_path") or item.get("path") or item.get("file")
            sha = item.get("sha256")
            if not isinstance(rel, str) or not isinstance(sha, str):
                parse_errors.append(f"artifacts[{idx}] must provide string relative_path and sha256")
                continue
            entries.append((rel, sha))
        return entries, parse_errors

    return [], ["artifacts must be a non-empty dict or list when root_dir is provided"]


def probe_openff_stack() -> dict[str, Any]:
    """Probe availability of optional OpenFF/OpenMM/QM tools without importing heavy libs."""
    psi4_present = _has_module("psi4") or (shutil.which("psi4") is not None)
    return {
        "rdkit": _has_module("rdkit"),
        "numpy": _has_module("numpy"),
        "openff_toolkit": _has_module("openff.toolkit"),
        "openff_interchange": _has_module("openff.interchange"),
        "openff_nagl": _has_module("openff.nagl"),
        "openmm": _has_module("openmm"),
        "openmmforcefields": _has_module("openmmforcefields"),
        "psi4": psi4_present,
        "psi4_python": _has_module("psi4"),
        "antechamber": shutil.which("antechamber") is not None,
        "resp": shutil.which("resp") is not None,
        "parmchk2": shutil.which("parmchk2") is not None,
        "versions": {
            "rdkit": _dist_version("rdkit"),
            "openmm": _dist_version("OpenMM") or _dist_version("openmm"),
            "openff_toolkit": _dist_version("openff-toolkit"),
            "openff_interchange": _dist_version("openff-interchange"),
            "openff_forcefields": _dist_version("openff-forcefields"),
            "openff_nagl": _dist_version("openff-nagl"),
            "psi4": _dist_version("psi4"),
        },
    }


def validate_qm_resp_signoff_manifest(
    manifest: dict[str, Any],
    root_dir: str | Path | None = None,
    *,
    tolerance: float = CHARGE_CONSERVATION_TOLERANCE_E,
) -> dict[str, Any]:
    """Enforce Track #7 QM/RESP sign-off provenance rules on a parameter manifest.

    A manifest is eligible for ``approved: True`` only when it documents a
    non-empty ``qm_method``, at least 2 conformers, ``torsion_scan_verified``
    strictly ``True``, charge conservation within ``tolerance`` (or explicit
    ``charges_verified: True`` when sums are omitted), and — whenever ``root_dir``
    is provided — intact, non-escaping artifacts whose SHA-256 digests match.
    """
    if isinstance(tolerance, bool) or not _is_finite_real(tolerance) or float(tolerance) < 0.0:
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance!r}")
    tol = float(tolerance)

    if not isinstance(manifest, dict):
        code = "qm_resp_signoff_incomplete"
        action = _guardrail_action(code)
        return {
            "ok": False,
            "eligible_for_approval": False,
            "code": code,
            "next_action": action,
            "checks": {
                "qm_method_present": False,
                "conformer_count_ge_2": False,
                "torsion_scan_verified": False,
                "charge_conservation_verified": False,
                "artifacts_verified": False if root_dir is not None else None,
            },
            "errors": [{"code": code, "message": "manifest must be a dictionary", "next_action": action}],
            "warnings": [],
        }

    signoff_issues: list[str] = []
    artifact_errors: list[dict[str, str]] = []

    qm_method = manifest.get("qm_method")
    qm_method_ok = isinstance(qm_method, str) and bool(qm_method.strip())
    if not qm_method_ok:
        signoff_issues.append("qm_method must be a non-empty string (e.g. 'HF/6-31G*' or DFT RESP)")

    conformer_count = manifest.get("conformer_count")
    conformer_count_ok = (
        isinstance(conformer_count, int) and not isinstance(conformer_count, bool) and conformer_count >= 2
    )
    if not conformer_count_ok:
        signoff_issues.append(f"conformer_count must be an int >= 2, got {conformer_count!r}")

    torsion_scan_ok = manifest.get("torsion_scan_verified") is True
    if not torsion_scan_ok:
        signoff_issues.append("torsion_scan_verified must be strictly True")

    q_sum = manifest.get("partial_charge_sum_e")
    q_exp = manifest.get("expected_formal_charge_e")
    explicit_charges_verified = manifest.get("charges_verified")
    if explicit_charges_verified is False:
        charge_ok = False
        signoff_issues.append("charges_verified is explicitly False")
    elif q_sum is not None or q_exp is not None:
        if not (_is_finite_real(q_sum) and _is_finite_real(q_exp)):
            charge_ok = False
            signoff_issues.append(
                f"partial_charge_sum_e ({q_sum!r}) and expected_formal_charge_e ({q_exp!r}) must both be finite numbers"
            )
        else:
            delta = abs(float(q_sum) - float(q_exp))
            charge_ok = delta <= tol
            if not charge_ok:
                signoff_issues.append(
                    f"charge conservation failed: |{float(q_sum):.6f} - {float(q_exp):.6f}| = {delta:.6g} > {tol:.6g}"
                )
    else:
        charge_ok = explicit_charges_verified is True
        if not charge_ok:
            signoff_issues.append(
                "charges_verified must be True when partial_charge_sum_e and expected_formal_charge_e are omitted"
            )

    artifacts_ok: bool | None = None
    raw_artifacts = manifest.get("artifacts")
    if root_dir is not None:
        root_resolved = Path(root_dir).resolve()
        entries, parse_errs = _parse_manifest_artifacts(raw_artifacts)
        for msg in parse_errs:
            code = "qm_resp_artifact_missing"
            artifact_errors.append({"code": code, "message": msg, "next_action": _guardrail_action(code)})
        for rel_str, expected_sha in entries:
            target, path_err = _resolve_confined_regular_file(root_resolved, rel_str)
            if path_err is not None or target is None:
                code = "qm_resp_artifact_missing"
                artifact_errors.append({
                    "code": code,
                    "message": path_err or f"artifact file missing: {rel_str}",
                    "next_action": _guardrail_action(code),
                })
                continue
            if not _SHA256_RE.fullmatch(expected_sha):
                code = "qm_resp_artifact_hash_mismatch"
                artifact_errors.append({
                    "code": code,
                    "message": f"invalid sha256 digest for {rel_str}: {expected_sha!r}",
                    "next_action": _guardrail_action(code),
                })
                continue
            actual_sha = _sha256_file(target)
            if actual_sha.lower() != expected_sha.lower():
                code = "qm_resp_artifact_hash_mismatch"
                artifact_errors.append({
                    "code": code,
                    "message": f"sha256 mismatch for {rel_str}: expected={expected_sha.lower()}, actual={actual_sha.lower()}",
                    "next_action": _guardrail_action(code),
                })
        artifacts_ok = not artifact_errors and bool(entries)
    elif raw_artifacts is not None or manifest.get("approved") is True:
        entries, parse_errs = _parse_manifest_artifacts(raw_artifacts)
        for msg in parse_errs:
            code = "qm_resp_artifact_missing"
            artifact_errors.append({"code": code, "message": msg, "next_action": _guardrail_action(code)})
        for rel_str, expected_sha in entries:
            if not _is_safe_relative_path(rel_str):
                code = "qm_resp_artifact_missing"
                artifact_errors.append({
                    "code": code,
                    "message": f"unsafe artifact path rejected (absolute, drive-relative, or traversal): {rel_str!r}",
                    "next_action": _guardrail_action(code),
                })
            elif not _SHA256_RE.fullmatch(expected_sha):
                code = "qm_resp_artifact_hash_mismatch"
                artifact_errors.append({
                    "code": code,
                    "message": f"invalid sha256 digest for {rel_str}: {expected_sha!r}",
                    "next_action": _guardrail_action(code),
                })
        if artifact_errors:
            artifacts_ok = False

    eligible = (
        qm_method_ok
        and conformer_count_ok
        and torsion_scan_ok
        and charge_ok
        and (artifacts_ok is not False)
    )

    approved_raw = manifest.get("approved")
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    if approved_raw is True:
        if signoff_issues:
            code = "qm_resp_signoff_incomplete"
            action = _guardrail_action(code)
            errors.append({
                "code": code,
                "message": "; ".join(signoff_issues),
                "next_action": action,
            })
        errors.extend(artifact_errors)
    elif approved_raw is not None and not isinstance(approved_raw, bool):
        code = "qm_resp_signoff_incomplete"
        errors.append({
            "code": code,
            "message": f"approved must be a boolean, got {approved_raw!r}",
            "next_action": _guardrail_action(code),
        })
        errors.extend(artifact_errors)
    else:
        errors.extend(artifact_errors)
        if signoff_issues:
            warnings.append({
                "code": "qm_resp_signoff_incomplete",
                "message": "Provisional manifest not yet eligible for approved=True: " + "; ".join(signoff_issues),
            })

    ok = not errors
    primary_code = errors[0]["code"] if errors else "ok"
    next_action = errors[0]["next_action"] if errors else _guardrail_action("ok")
    return {
        "ok": ok,
        "eligible_for_approval": eligible,
        "code": primary_code,
        "next_action": next_action,
        "checks": {
            "qm_method_present": qm_method_ok,
            "conformer_count_ge_2": conformer_count_ok,
            "torsion_scan_verified": torsion_scan_ok,
            "charge_conservation_verified": charge_ok,
            "artifacts_verified": artifacts_ok,
        },
        "errors": errors,
        "warnings": warnings,
    }


def promote_qm_resp_signoff_manifest(
    manifest: dict[str, Any],
    root_dir: str | Path,
    *,
    reviewer: str = "",
    tolerance: float = CHARGE_CONSERVATION_TOLERANCE_E,
) -> dict[str, Any]:
    """Promote a verified multi-conformer QM/RESP manifest to ``approved: True``.

    Fails closed via ``ToolError`` unless all Track #7 provenance checks and
    every SHA-256 artifact checksum under ``root_dir`` pass.
    """
    verdict = validate_qm_resp_signoff_manifest(manifest, root_dir=root_dir, tolerance=tolerance)
    has_numeric_charge_audit = (
        isinstance(manifest, dict)
        and _is_finite_real(manifest.get("partial_charge_sum_e"))
        and _is_finite_real(manifest.get("expected_formal_charge_e"))
    )
    if (
        not verdict["ok"]
        or not verdict["eligible_for_approval"]
        or verdict["checks"]["artifacts_verified"] is not True
        or not has_numeric_charge_audit
    ):
        code = verdict["code"] if verdict["code"] != "ok" else "qm_resp_signoff_incomplete"
        reasons = [e["message"] for e in verdict["errors"]] + [w["message"] for w in verdict["warnings"]]
        if not has_numeric_charge_audit:
            reasons.append("numeric partial_charge_sum_e and expected_formal_charge_e are required for promotion")
        raise _make_tool_error(
            "Cannot promote parameter manifest to approved=True: " + ("; ".join(reasons) or "sign-off incomplete"),
            error_type="invalid_input",
            retriable=False,
            code=code,
            backend="QM-RESP",
        )
    try:
        promoted = json.loads(json.dumps(manifest, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise _make_tool_error(
            f"Manifest contains non-serializable or non-finite values: {exc}",
            error_type="invalid_input",
            retriable=False,
            code="qm_resp_signoff_incomplete",
            backend="QM-RESP",
        ) from exc
    promoted["approved"] = True
    promoted["review_status"] = "approved_qm_resp_signed_off"
    if reviewer.strip():
        promoted["reviewed_by"] = reviewer.strip()
    recheck = validate_qm_resp_signoff_manifest(promoted, root_dir=root_dir, tolerance=tolerance)
    if not recheck["ok"] or not recheck["eligible_for_approval"]:
        raise _make_tool_error(
            "Post-promotion validation failed unexpectedly.",
            error_type="internal",
            retriable=False,
            code="qm_resp_signoff_incomplete",
            backend="QM-RESP",
        )
    return promoted


def detect_peptide_input_format(text: str) -> Literal["smiles", "notation"]:
    """Classify an input string as raw SMILES vs BILN/HELM peptide notation."""
    s = text.strip()
    if not s:
        return "smiles"
    if s.startswith("PEPTIDE1{") or "$$$" in s:
        return "notation"
    if s.lower().startswith("cyclo("):
        return "notation"
    if _PEPTIDE_CROSSLINK_RE.search(s):
        return "notation"
    if any(ch in _SMILES_SYNTAX_CHARS for ch in s):
        return "smiles"
    if _BILN_CHAIN_RE.fullmatch(s) or _BILN_CAPPED_OR_ANCHORED_RE.fullmatch(s):
        return "notation"
    return "smiles"


_detect_input_format = detect_peptide_input_format


def _quantity_to_elementary_charge(value: Any) -> float:
    if value is None:
        raise ValueError("charge quantity is None")
    if hasattr(value, "m_as"):
        try:
            from openff.units import unit as off_unit

            return float(value.m_as(off_unit.elementary_charge))
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "value_in_unit"):
        try:
            from openmm import unit as omm_unit

            return float(value.value_in_unit(omm_unit.elementary_charge))
        except Exception:  # noqa: BLE001
            pass
    return float(value)


def _molecule_partial_charges_list_e(molecule: Any) -> list[float] | None:
    charges = getattr(molecule, "partial_charges", None)
    if charges is None:
        return None
    if hasattr(charges, "m_as"):
        try:
            from openff.units import unit as off_unit

            return [float(q) for q in charges.m_as(off_unit.elementary_charge)]
        except Exception:  # noqa: BLE001
            pass
    return [_quantity_to_elementary_charge(charge) for charge in charges]


def _molecule_partial_charge_sum_e(molecule: Any) -> float | None:
    charges = _molecule_partial_charges_list_e(molecule)
    if charges is None:
        return None
    return math.fsum(charges)


def _extract_interchange_charges_e(interchange: Any) -> list[float] | None:
    collections = getattr(interchange, "collections", None)
    if not isinstance(collections, dict):
        return None
    elec = collections.get("Electrostatics")
    if elec is None:
        return None
    raw_charges = getattr(elec, "charges", None)
    if raw_charges is None and hasattr(elec, "get_charges") and callable(elec.get_charges):
        try:
            raw_charges = elec.get_charges()
        except Exception:  # noqa: BLE001
            raw_charges = None
    if raw_charges is None:
        return None
    if isinstance(raw_charges, dict):

        def _key_sort(item: tuple[Any, Any]) -> tuple[int, Any]:
            k = item[0]
            if hasattr(k, "atom_indices") and k.atom_indices:
                return (0, tuple(int(i) for i in k.atom_indices))
            if isinstance(k, int):
                return (0, (k,))
            if isinstance(k, tuple) and all(isinstance(i, int) for i in k):
                return (0, k)
            return (1, str(k))

        ordered = [v for _, v in sorted(raw_charges.items(), key=_key_sort)]
        return [_quantity_to_elementary_charge(v) for v in ordered]
    if hasattr(raw_charges, "m_as"):
        try:
            from openff.units import unit as off_unit

            return [float(q) for q in raw_charges.m_as(off_unit.elementary_charge)]
        except Exception:  # noqa: BLE001
            pass
    try:
        return [_quantity_to_elementary_charge(q) for q in raw_charges]
    except TypeError:
        return None


def _extract_openmm_nonbonded_charges_e(system: Any) -> list[float] | None:
    if not (hasattr(system, "getNumForces") and hasattr(system, "getForce")):
        return None
    n_forces = int(system.getNumForces())
    for idx in range(n_forces):
        force = system.getForce(idx)
        cls_name = type(force).__name__
        if (
            cls_name == "NonbondedForce"
            or getattr(force, "force_type", "") == "NonbondedForce"
            or (
                "Nonbonded" in cls_name
                and hasattr(force, "getNumParticles")
                and hasattr(force, "getParticleParameters")
            )
        ):
            n_particles = int(force.getNumParticles())
            charges: list[float] = []
            for p_idx in range(n_particles):
                params = force.getParticleParameters(p_idx)
                charges.append(_quantity_to_elementary_charge(params[0]))
            return charges
    return None


def _verify_exported_charges(
    exported_charges_e: list[float],
    *,
    expected_formal_charge_e: float,
    assigned_charges_e: list[float] | None,
    source_label: str,
    net_tolerance: float = CHARGE_CONSERVATION_TOLERANCE_E,
    per_atom_tolerance: float = EXPORTED_PER_ATOM_CHARGE_TOLERANCE_E,
) -> dict[str, Any]:
    if not exported_charges_e or any(not math.isfinite(q) for q in exported_charges_e):
        raise _make_tool_error(
            f"Exported {source_label} partial charges are empty or non-finite.",
            error_type="internal",
            retriable=False,
            code="openff_charge_assignment_failed",
        )
    exported_sum = math.fsum(exported_charges_e)
    net_delta = abs(exported_sum - expected_formal_charge_e)
    if net_delta > net_tolerance:
        raise _make_tool_error(
            f"Exported {source_label} net charge {exported_sum:.6f} e deviates from expected formal charge "
            f"{expected_formal_charge_e:.6f} e (delta={net_delta:.6g} > {net_tolerance:.6g}).",
            error_type="internal",
            retriable=False,
            code="openff_charge_assignment_failed",
        )
    per_atom_checked = False
    max_per_atom_diff: float | None = None
    if assigned_charges_e is not None and len(exported_charges_e) == len(assigned_charges_e):
        per_atom_checked = True
        max_per_atom_diff = max(
            abs(exp_q - asg_q) for exp_q, asg_q in zip(exported_charges_e, assigned_charges_e)
        )
        if max_per_atom_diff > per_atom_tolerance:
            raise _make_tool_error(
                f"Exported {source_label} partial charges disagree with assigned molecule charges "
                f"(max per-atom deviation {max_per_atom_diff:.6g} e > {per_atom_tolerance:.6g} e).",
                error_type="internal",
                retriable=False,
                code="openff_charge_assignment_failed",
            )
    return {
        "source": source_label,
        "particle_count": len(exported_charges_e),
        "net_charge_e": exported_sum,
        "net_delta_e": net_delta,
        "per_atom_checked": per_atom_checked,
        "max_per_atom_diff_e": max_per_atom_diff,
    }


def _assign_openff_charges(
    off_mol: Any,
    *,
    charge_method: str,
    expected_charge_e: float,
    tolerance: float = CHARGE_CONSERVATION_TOLERANCE_E,
) -> dict[str, Any]:
    """Assign NAGL charges with fallback to AM1-BCC and strict charge conservation."""
    provenance: dict[str, Any] = {
        "requested_method": charge_method,
        "nagl_model": DEFAULT_NAGL_MODEL if charge_method == "nagl" else None,
        "expected_formal_charge_e": expected_charge_e,
        "tolerance_e": tolerance,
        "fallback_reason": None,
    }

    if charge_method == "nagl":
        try:
            from openff.toolkit.utils.nagl_wrapper import NAGLToolkitWrapper

            toolkit = NAGLToolkitWrapper()
            off_mol.assign_partial_charges(
                partial_charge_method=DEFAULT_NAGL_MODEL,
                toolkit_registry=toolkit,
                normalize_partial_charges=True,
            )
            charge_sum = _molecule_partial_charge_sum_e(off_mol)
            if charge_sum is None or not math.isfinite(charge_sum) or abs(charge_sum - expected_charge_e) > tolerance:
                raise ValueError(
                    f"NAGL partial charge sum {charge_sum!r} deviates from formal charge {expected_charge_e!r}"
                )
            provenance["method_used"] = "nagl"
            provenance["partial_charge_sum_e"] = charge_sum
            provenance["status"] = "success"
            return provenance
        except Exception as exc:  # noqa: BLE001 - fall back to AM1-BCC
            try:
                off_mol.partial_charges = None
            except Exception:  # noqa: BLE001
                pass
            provenance["fallback_reason"] = f"{type(exc).__name__}: {exc}"

    try:
        off_mol.partial_charges = None
    except Exception:  # noqa: BLE001
        pass

    try:
        confs = getattr(off_mol, "conformers", None)
        try:
            off_mol.assign_partial_charges(
                partial_charge_method="am1bcc",
                normalize_partial_charges=True,
                use_conformers=list(confs) if confs else None,
            )
        except TypeError:
            off_mol.assign_partial_charges(
                partial_charge_method="am1bcc",
                normalize_partial_charges=True,
            )
        charge_sum = _molecule_partial_charge_sum_e(off_mol)
        if charge_sum is None or not math.isfinite(charge_sum) or abs(charge_sum - expected_charge_e) > tolerance:
            raise ValueError(
                f"AM1-BCC partial charge sum {charge_sum!r} deviates from formal charge {expected_charge_e!r}"
            )
    except Exception as exc:
        raise _make_tool_error(
            f"OpenFF partial-charge assignment failed ({type(exc).__name__}: {exc}).",
            error_type="internal",
            retriable=False,
            code="openff_charge_assignment_failed",
        ) from exc

    provenance["method_used"] = "am1bcc_fallback" if provenance["fallback_reason"] else "am1bcc"
    provenance["partial_charge_sum_e"] = charge_sum
    provenance["status"] = "fallback" if provenance["fallback_reason"] else "success"
    return provenance


def _embed_macrocycle_rdkit_conformer(smiles: str, *, seed: int = 42, num_confs: int = 4) -> Any | None:
    """Embed a macrocycle-aware ETKDGv3 + MMFF94s 3D conformer using RDKit."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    base = Chem.MolFromSmiles(smiles)
    if base is None:
        return None
    mol_h = Chem.AddHs(base)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useMacrocycleTorsions = True
    params.useRandomCoords = True
    params.maxIterations = 500
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_confs)), params=params))
    if not cids:
        return None

    best_cid = cids[0]
    best_energy = float("inf")
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    for cid in cids:
        ff = (
            AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if mmff_props is not None
            else AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
        )
        if ff is None:
            continue
        ff.Minimize(maxIts=300)
        energy = float(ff.CalcEnergy())
        if math.isfinite(energy) and energy < best_energy:
            best_energy = energy
            best_cid = cid

    single = Chem.Mol(mol_h)
    conf_copy = Chem.Conformer(mol_h.GetConformer(best_cid))
    conf_copy.SetId(0)
    single.RemoveAllConformers()
    single.AddConformer(conf_copy, assignId=True)
    return single


def _positions_to_angstrom_list(positions: Any) -> list[tuple[float, float, float]]:
    if hasattr(positions, "value_in_unit"):
        from openmm import unit as omm_unit

        pts = positions.value_in_unit(omm_unit.angstrom)
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    if hasattr(positions, "m_as"):
        from openff.units import unit as off_unit

        pts = positions.m_as(off_unit.angstrom)
        return [(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    return [(float(p[0]), float(p[1]), float(p[2])) for p in positions]


def _kabsch_rmsd_angstrom(
    coords_a: list[tuple[float, float, float]],
    coords_b: list[tuple[float, float, float]],
) -> float:
    """Compute reflection-safe Kabsch-aligned RMSD in Angstroms."""
    if not coords_a or len(coords_a) != len(coords_b):
        return 0.0
    import numpy as np

    p = np.asarray(coords_a, dtype=np.float64)
    q = np.asarray(coords_b, dtype=np.float64)
    p_centered = p - p.mean(axis=0, keepdims=True)
    q_centered = q - q.mean(axis=0, keepdims=True)
    cov = p_centered.T @ q_centered
    u_mat, _, vt_mat = np.linalg.svd(cov)
    d_sign = 1.0 if np.linalg.det(vt_mat.T @ u_mat.T) >= 0.0 else -1.0
    rot = vt_mat.T @ np.diag([1.0, 1.0, d_sign]) @ u_mat.T
    aligned = p_centered @ rot.T
    diff = aligned - q_centered
    return float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))


def parameterize_peptide_with_openff(
    notation_or_smiles: str,
    *,
    output_dir: str | Path,
    pH: float = 7.4,
    forcefield: str = DEFAULT_OPENFF_FORCEFIELD,
    charge_method: str = "nagl",
    export_formats: tuple[str, ...] = ("openmm_xml",),
    allow_provisional: bool = True,
    input_format: Literal["auto", "smiles", "notation"] = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Parameterize a peptide or small molecule via OpenFF Sage/Interchange.

    Always emits provisional manifests (``approved: False``) requiring explicit
    multi-conformer QM/RESP sign-off before production promotion. Raises
    ``ToolError`` cleanly without creating placeholder files when optional
    OpenFF/OpenMM packages are unavailable.
    """
    if not isinstance(notation_or_smiles, str) or not notation_or_smiles.strip():
        raise _make_tool_error(
            "notation_or_smiles must be a non-empty BILN/HELM notation or SMILES string.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    if not isinstance(input_format, str) or input_format not in _VALID_INPUT_FORMATS:
        raise _make_tool_error(
            f"Unsupported input_format {input_format!r}; expected one of {sorted(_VALID_INPUT_FORMATS)}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    if charge_method not in _VALID_CHARGE_METHODS:
        raise _make_tool_error(
            f"Unsupported charge_method {charge_method!r}; expected one of {sorted(_VALID_CHARGE_METHODS)}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    formats = tuple(export_formats)
    if not formats or not all(isinstance(fmt, str) and fmt in _VALID_EXPORT_FORMATS for fmt in formats):
        raise _make_tool_error(
            f"export_formats must be a non-empty subset of {sorted(_VALID_EXPORT_FORMATS)}, got {formats!r}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    if isinstance(pH, bool) or not _is_finite_real(pH):
        raise _make_tool_error(
            f"pH must be a finite number, got {pH!r}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise _make_tool_error(
            f"seed must be an integer, got {seed!r}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    if not allow_provisional:
        raise _make_tool_error(
            "OpenFF NAGL/AM1-BCC parameterization only produces provisional parameters requiring QM/RESP sign-off.",
            error_type="invalid_input",
            retriable=False,
            code="qm_resp_signoff_incomplete",
        )

    stack = probe_openff_stack()
    missing_deps = [
        name
        for name, present in (
            ("openff-toolkit", stack["openff_toolkit"]),
            ("openff-interchange", stack["openff_interchange"]),
            ("openmm", stack["openmm"] if "openmm_xml" in formats else True),
        )
        if not present
    ]
    if missing_deps:
        raise _make_tool_error(
            f"OpenFF parameterization unavailable; missing optional dependencies: {', '.join(missing_deps)}.",
            error_type="unavailable",
            retriable=False,
            code="openff_backend_unavailable",
        )

    text = notation_or_smiles.strip()
    resolved_input_format: Literal["smiles", "notation"] = (
        detect_peptide_input_format(text) if input_format == "auto" else input_format
    )
    notation_meta: dict[str, Any] | None = None
    inferred_bundles: list[str] = []
    if resolved_input_format == "notation":
        from ..chemistry.notation import parse_notation
        from ..chemistry.parameter_bundles import infer_parameter_bundles_for_peptide

        try:
            compiled = parse_notation(text, pH=float(pH), verify_rdkit=True)
        except Exception as exc:
            raise _make_tool_error(
                f"Failed to compile peptide notation: {exc}",
                error_type="invalid_input",
                retriable=False,
                code="openff_invalid_input",
            ) from exc
        if not compiled.isomeric_smiles:
            raise _make_tool_error(
                "Peptide notation did not produce a verified isomeric SMILES (RDKit may be unavailable).",
                error_type="invalid_input",
                retriable=False,
                code="openff_invalid_input",
            )
        smiles = compiled.isomeric_smiles
        inferred_bundles = infer_parameter_bundles_for_peptide(compiled)
        notation_meta = {
            "notation_kind": compiled.notation_kind,
            "canonical_biln": compiled.canonical_biln,
            "canonical_helm": compiled.canonical_helm,
            "chemical_hash": compiled.chemical_hash,
            "topology_class": compiled.topology_class,
            "molecular_formula": compiled.molecular_formula,
            "inferred_parameter_bundles": inferred_bundles,
        }
    else:
        if not stack["rdkit"]:
            raise _make_tool_error(
                "RDKit is required to validate SMILES inputs before OpenFF parameterization.",
                error_type="unavailable",
                retriable=False,
                code="openff_backend_unavailable",
            )
        from rdkit import Chem

        rdmol = Chem.MolFromSmiles(text)
        if rdmol is None:
            raise _make_tool_error(
                f"Invalid SMILES string: {text!r}",
                error_type="invalid_input",
                retriable=False,
                code="openff_invalid_input",
            )
        smiles = Chem.MolToSmiles(rdmol, isomericSmiles=True)

    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule

    rdmol_3d: Any | None = None
    conformer_source = "openff_default"
    try:
        if stack["rdkit"] and hasattr(Molecule, "from_rdkit"):
            rdmol_3d = _embed_macrocycle_rdkit_conformer(smiles, seed=seed)
        if rdmol_3d is not None:
            off_mol = Molecule.from_rdkit(rdmol_3d, allow_undefined_stereo=False)
            conformer_source = "rdkit_etkdgv3_macrocycle_mmff94s"
        else:
            off_mol = Molecule.from_smiles(smiles, allow_undefined_stereo=False)
            off_mol.generate_conformers(n_conformers=1)
            if stack["rdkit"] and hasattr(off_mol, "to_rdkit") and callable(off_mol.to_rdkit):
                try:
                    rdmol_3d = off_mol.to_rdkit()
                except Exception:  # noqa: BLE001
                    rdmol_3d = None
    except Exception as exc:
        raise _make_tool_error(
            f"OpenFF could not parse molecule or generate conformer: {exc}",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        ) from exc

    expected_formal_charge_e = _quantity_to_elementary_charge(off_mol.total_charge)
    charge_provenance = _assign_openff_charges(
        off_mol,
        charge_method=charge_method,
        expected_charge_e=expected_formal_charge_e,
        tolerance=CHARGE_CONSERVATION_TOLERANCE_E,
    )
    assigned_charges_e = _molecule_partial_charges_list_e(off_mol)

    try:
        off_ff = ForceField(forcefield)
        off_topology = (
            off_mol.to_topology()
            if hasattr(off_mol, "to_topology") and callable(off_mol.to_topology)
            else [off_mol]
        )
        interchange = Interchange.from_smirnoff(
            off_ff,
            off_topology,
            charge_from_molecules=[off_mol],
        )
    except Exception as exc:
        raise _make_tool_error(
            f"OpenFF Interchange parameterization failed for forcefield {forcefield!r}: {exc}",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        ) from exc

    exported_charge_checks: list[dict[str, Any]] = []
    interchange_charges_e = _extract_interchange_charges_e(interchange)
    if interchange_charges_e is not None:
        exported_charge_checks.append(
            _verify_exported_charges(
                interchange_charges_e,
                expected_formal_charge_e=expected_formal_charge_e,
                assigned_charges_e=assigned_charges_e,
                source_label="interchange_electrostatics",
            )
        )

    openmm_export_bundle: tuple[Any, Any, Any, Any, Any] | None = None
    if "openmm_xml" in formats:
        import openmm
        from openmm import app

        try:
            system = interchange.to_openmm_system()
            nb_charges_e = _extract_openmm_nonbonded_charges_e(system)
            if nb_charges_e is None:
                raise _make_tool_error(
                    "Exported OpenMM System does not contain a verifiable NonbondedForce.",
                    error_type="internal",
                    retriable=False,
                    code="openff_charge_assignment_failed",
                )
            exported_charge_checks.append(
                _verify_exported_charges(
                    nb_charges_e,
                    expected_formal_charge_e=expected_formal_charge_e,
                    assigned_charges_e=assigned_charges_e,
                    source_label="openmm_nonbonded_force",
                )
            )
            topology = interchange.to_openmm_topology()
            raw_pos = getattr(interchange, "positions", None)
            if raw_pos is None and getattr(off_mol, "conformers", None):
                raw_pos = off_mol.conformers[0]
            positions = raw_pos.to_openmm() if hasattr(raw_pos, "to_openmm") else raw_pos
            openmm_export_bundle = (openmm, app, system, topology, positions)
        except ToolError:
            raise
        except Exception as exc:
            raise _make_tool_error(
                f"Failed to export OpenFF Interchange to OpenMM system: {exc}",
                error_type="internal",
                retriable=False,
                code="openff_invalid_input",
            ) from exc

    if not exported_charge_checks:
        raise _make_tool_error(
            "Unable to extract and verify exported partial charges from Interchange or OpenMM.",
            error_type="internal",
            retriable=False,
            code="openff_charge_assignment_failed",
        )
    charge_provenance["exported_charge_verification"] = exported_charge_checks

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    if openmm_export_bundle is not None:
        openmm, app, system, topology, positions = openmm_export_bundle

        sys_path = out_dir / "system.xml"
        top_path = out_dir / "topology.pdb"
        state_path = out_dir / "state.xml"

        sys_path.write_text(openmm.XmlSerializer.serialize(system), encoding="utf-8")
        with top_path.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(topology, positions, fh, keepIds=True)

        integrator = openmm.VerletIntegrator(0.001)
        platform = openmm.Platform.getPlatformByName("Reference")
        context = openmm.Context(system, integrator, platform)
        try:
            context.setPositions(positions)
            state = context.getState(getPositions=True, getVelocities=False)
            state_path.write_text(openmm.XmlSerializer.serialize(state), encoding="utf-8")
        finally:
            del context, integrator

        for fname in ("system.xml", "topology.pdb", "state.xml"):
            artifacts[fname] = _sha256_file(out_dir / fname)

    if rdmol_3d is not None and stack["rdkit"]:
        from rdkit import Chem

        sdf_path = out_dir / "initial_conformer.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        try:
            writer.write(rdmol_3d)
        finally:
            writer.close()
        artifacts["initial_conformer.sdf"] = _sha256_file(sdf_path)

    gromacs_box_nm: float | None = None
    if "gromacs" in formats:
        gro_path = out_dir / "ligand.gro"
        top_path = out_dir / "ligand.top"
        # GROMACS >= 2020 requires periodic box vectors for Interchange.to_gro/to_top.
        # Assign a padded cubic box (only after non-periodic OpenMM export) when box is unset.
        if getattr(interchange, "box", None) is None:
            try:
                import numpy as np
                from openff.units import Quantity as OffQuantity
                from openff.units import unit as off_unit

                raw_ic_pos = getattr(interchange, "positions", None)
                pos_a = _positions_to_angstrom_list(raw_ic_pos) if raw_ic_pos is not None else []
                if pos_a:
                    arr = np.asarray(pos_a, dtype=np.float64)
                    span_nm = float(np.max(np.ptp(arr, axis=0))) / 10.0
                else:
                    span_nm = 1.0
                gromacs_box_nm = round(max(4.0, span_nm + 3.0), 3)
                interchange.box = OffQuantity(np.eye(3, dtype=np.float64) * gromacs_box_nm, off_unit.nanometer)
            except ImportError:
                gromacs_box_nm = None
        try:
            interchange.to_gro(gro_path)
            interchange.to_top(top_path)
        except Exception as exc:
            raise _make_tool_error(
                f"Failed to export OpenFF Interchange to GROMACS (.gro/.top): {exc}",
                error_type="internal",
                retriable=False,
                code="openff_invalid_input",
            ) from exc
        artifacts["ligand.gro"] = _sha256_file(gro_path)
        artifacts["ligand.top"] = _sha256_file(top_path)

    n_atoms = int(getattr(off_mol, "n_atoms", len(assigned_charges_e or [])))
    manifest: dict[str, Any] = {
        "ok": True,
        "code": "ok",
        "approved": False,
        "review_status": "provisional_openff_requires_qm_resp_signoff",
        "forcefield": forcefield,
        "charge_method_requested": charge_method,
        "charge_method_used": charge_provenance["method_used"],
        "charge_provenance": charge_provenance,
        "expected_formal_charge_e": expected_formal_charge_e,
        "partial_charge_sum_e": charge_provenance["partial_charge_sum_e"],
        "charges_verified": True,
        "qm_method": None,
        "conformer_count": int(getattr(off_mol, "n_conformers", 1)),
        "conformer_source": conformer_source,
        "atom_count": n_atoms,
        "torsion_scan_verified": False,
        "isomeric_smiles": smiles,
        "notation_input": text,
        "input_format_requested": input_format,
        "input_format_resolved": resolved_input_format,
        "notation_metadata": notation_meta,
        "inferred_parameter_bundles": inferred_bundles,
        "pH": float(pH),
        "seed": int(seed),
        "export_formats": list(formats),
        "gromacs_box_nm": gromacs_box_nm,
        "output_dir": str(out_dir),
        "artifacts": artifacts,
    }
    manifest_path = out_dir / "parameterization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def minimize_openff_openmm_system(
    parameterization_dir_or_manifest: str | Path,
    *,
    max_iterations: int = 500,
    tolerance_kj_mol_nm: float = 10.0,
    platform_name: str = "CPU",
    run_stage2_validator: bool = True,
    max_nonproline_cis_bonds: int | None = None,
) -> dict[str, Any]:
    """Run real OpenMM L-BFGS energy minimization on an OpenFF-exported system.

    Verifies SHA-256 checksums of input artifacts, evaluates initial and final
    potential energies (confirming 0 NaNs and non-increasing energy), writes
    ``minimized.state.xml``, ``minimized.pdb``, and ``minimized.sdf``, and
    optionally audits ``minimized.sdf`` with PepPilot's Stage-2
    ``conformer_geometry/1.0`` validator.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise _make_tool_error(
            f"max_iterations must be a positive integer, got {max_iterations!r}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )
    if not _is_finite_real(tolerance_kj_mol_nm) or float(tolerance_kj_mol_nm) <= 0.0:
        raise _make_tool_error(
            f"tolerance_kj_mol_nm must be a finite positive number, got {tolerance_kj_mol_nm!r}.",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
        )

    stack = probe_openff_stack()
    if not stack["openmm"]:
        raise _make_tool_error(
            "OpenMM is unavailable; install openmm via conda-forge before running minimization.",
            error_type="unavailable",
            retriable=False,
            code="openff_backend_unavailable",
            backend="OpenMM",
        )

    target = Path(parameterization_dir_or_manifest).resolve()
    if target.is_file():
        manifest_path = target
        out_dir = target.parent
    else:
        out_dir = target
        manifest_path = out_dir / "parameterization_manifest.json"

    if not manifest_path.is_file():
        raise _make_tool_error(
            f"Parameterization manifest not found: {manifest_path}",
            error_type="not_found",
            retriable=False,
            code="qm_resp_artifact_missing",
            backend="OpenMM",
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _make_tool_error(
            f"Failed to parse parameterization manifest {manifest_path}: {exc}",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
            backend="OpenMM",
        ) from exc
    if not isinstance(manifest, dict):
        raise _make_tool_error(
            f"Parameterization manifest must be a JSON object: {manifest_path}",
            error_type="invalid_input",
            retriable=False,
            code="openff_invalid_input",
            backend="OpenMM",
        )
    art_entries, art_parse_errs = _parse_manifest_artifacts(manifest.get("artifacts"))
    if art_parse_errs or not art_entries:
        raise _make_tool_error(
            "Parameterization manifest lacks valid SHA-256 artifact declarations: "
            + ("; ".join(art_parse_errs) or "empty artifacts"),
            error_type="invalid_input",
            retriable=False,
            code="qm_resp_artifact_missing",
            backend="OpenMM",
        )
    declared_artifacts: dict[str, str] = {rel.replace("\\", "/"): sha for rel, sha in art_entries}

    def _verify_required_input_artifact(rel_name: str) -> Path:
        expected_sha = declared_artifacts.get(rel_name)
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            raise _make_tool_error(
                f"Parameterization manifest missing valid SHA-256 digest for required artifact {rel_name!r}.",
                error_type="invalid_input",
                retriable=False,
                code="qm_resp_artifact_missing" if expected_sha is None else "qm_resp_artifact_hash_mismatch",
                backend="OpenMM",
            )
        req_path, path_err = _resolve_confined_regular_file(out_dir, rel_name)
        if path_err is not None or req_path is None:
            raise _make_tool_error(
                f"Required OpenMM export artifact invalid or missing ({rel_name}): {path_err}",
                error_type="not_found",
                retriable=False,
                code="qm_resp_artifact_missing",
                backend="OpenMM",
            )
        if _sha256_file(req_path).lower() != expected_sha.lower():
            raise _make_tool_error(
                f"SHA-256 checksum mismatch for {rel_name}; refusing to minimize tampered artifact.",
                error_type="invalid_input",
                retriable=False,
                code="qm_resp_artifact_hash_mismatch",
                backend="OpenMM",
            )
        return req_path

    sys_path = _verify_required_input_artifact("system.xml")
    top_path = _verify_required_input_artifact("topology.pdb")
    state_path = _verify_required_input_artifact("state.xml")

    import openmm
    from openmm import app, unit

    system = openmm.XmlSerializer.deserialize(sys_path.read_text(encoding="utf-8"))
    init_state = openmm.XmlSerializer.deserialize(state_path.read_text(encoding="utf-8"))
    pdb_top = app.PDBFile(str(top_path)).topology

    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    platform_used = platform_name
    try:
        platform = openmm.Platform.getPlatformByName(platform_name)
    except Exception:  # noqa: BLE001
        platform_used = "Reference"
        platform = openmm.Platform.getPlatformByName("Reference")

    context = openmm.Context(system, integrator, platform)
    try:
        context.setPositions(init_state.getPositions())
        state0 = context.getState(getEnergy=True, getPositions=True, getForces=True)
        e0_kj = float(state0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        f0_vecs = state0.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        pos0_a = _positions_to_angstrom_list(state0.getPositions())

        if not math.isfinite(e0_kj) or any(
            not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz))
            for fx, fy, fz in f0_vecs
        ):
            raise _make_tool_error(
                f"Initial OpenMM state has non-finite energy ({e0_kj!r}) or forces.",
                error_type="internal",
                retriable=False,
                code="openmm_minimization_failed",
                backend="OpenMM",
            )
        f0_max = max(math.sqrt(fx * fx + fy * fy + fz * fz) for fx, fy, fz in f0_vecs)

        openmm.LocalEnergyMinimizer.minimize(
            context,
            tolerance=float(tolerance_kj_mol_nm) * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=int(max_iterations),
        )
        state1 = context.getState(getEnergy=True, getPositions=True, getForces=True)
        e1_kj = float(state1.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        f1_vecs = state1.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        pos1_omm = state1.getPositions()
        pos1_a = _positions_to_angstrom_list(pos1_omm)
        min_state_xml = openmm.XmlSerializer.serialize(state1)
    finally:
        del context, integrator

    nan_coord_count = sum(
        1 for x, y, z in pos1_a if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z))
    )
    if not math.isfinite(e1_kj) or nan_coord_count > 0:
        raise _make_tool_error(
            f"OpenMM minimization produced non-finite energy ({e1_kj!r}) or {nan_coord_count} NaN coordinates.",
            error_type="internal",
            retriable=False,
            code="openmm_minimization_failed",
            backend="OpenMM",
        )
    energy_increase_tol_kj = 1e-4
    f1_max = max(math.sqrt(fx * fx + fy * fy + fz * fz) for fx, fy, fz in f1_vecs)
    delta_e_kj = e1_kj - e0_kj
    if delta_e_kj > energy_increase_tol_kj:
        raise _make_tool_error(
            f"OpenMM energy increased during minimization (E0={e0_kj:.3f}, E1={e1_kj:.3f} kJ/mol).",
            error_type="internal",
            retriable=False,
            code="openmm_minimization_failed",
            backend="OpenMM",
        )

    min_state_path = out_dir / "minimized.state.xml"
    min_pdb_path = out_dir / "minimized.pdb"
    min_state_path.write_text(min_state_xml, encoding="utf-8")
    with min_pdb_path.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(pdb_top, pos1_omm, fh, keepIds=True)

    output_artifacts: dict[str, str] = {
        "minimized.state.xml": _sha256_file(min_state_path),
        "minimized.pdb": _sha256_file(min_pdb_path),
    }

    heavy_indices = [
        atom.index
        for atom in pdb_top.atoms()
        if atom.element is not None and atom.element.atomic_number > 1
    ]
    heavy_rmsd_a = (
        _kabsch_rmsd_angstrom([pos0_a[i] for i in heavy_indices], [pos1_a[i] for i in heavy_indices])
        if stack["numpy"] and heavy_indices
        else None
    )

    stage2_result: dict[str, Any] | None = None
    min_sdf_path = out_dir / "minimized.sdf"
    has_declared_sdf = "initial_conformer.sdf" in declared_artifacts
    if stack["rdkit"] and has_declared_sdf:
        init_sdf_path = _verify_required_input_artifact("initial_conformer.sdf")
        from rdkit import Chem
        from rdkit.Geometry import Point3D

        suppl = Chem.SDMolSupplier(str(init_sdf_path), removeHs=False, sanitize=True)
        mols = [m for m in suppl if m is not None]
        if not mols or mols[0].GetNumAtoms() != len(pos1_a):
            raise _make_tool_error(
                "initial_conformer.sdf atom count does not match OpenMM minimized coordinates.",
                error_type="internal",
                retriable=False,
                code="openmm_minimization_failed",
                backend="OpenMM",
            )
        mol_min = Chem.Mol(mols[0])
        conf = mol_min.GetConformer(0)
        for idx, (x, y, z) in enumerate(pos1_a):
            conf.SetAtomPosition(idx, Point3D(x, y, z))
        writer = Chem.SDWriter(str(min_sdf_path))
        try:
            writer.write(mol_min)
        finally:
            writer.close()
        output_artifacts["minimized.sdf"] = _sha256_file(min_sdf_path)

        if run_stage2_validator:
            from ..jobs.contracts import artifact_reference
            from ..validators.suite import conformer_geometry_validator

            inferred = manifest.get("inferred_parameter_bundles") or []
            cis_limit = (
                int(max_nonproline_cis_bonds)
                if max_nonproline_cis_bonds is not None
                else (2 if "PEPTOID_BACKBONE" in inferred else 0)
            )
            identity = {"workflow": "track7_openff_openmm_minimize", "smiles": manifest.get("isomeric_smiles")}
            ref = artifact_reference(out_dir, "minimized.sdf", job_id="openff_openmm_minimize", identity=identity)
            validator = conformer_geometry_validator(
                {
                    "max_nonproline_cis_bonds": cis_limit,
                    "candidates": {
                        "minimized": {
                            "artifact": "minimized.sdf",
                            "smiles": manifest.get("isomeric_smiles"),
                        }
                    },
                }
            )
            verdict = validator(out_dir, [ref], identity)
            stage2_result = {
                "passed": verdict["passed_candidates"] == ["minimized"],
                "validator_version": verdict["validator_version"],
                "max_nonproline_cis_bonds": cis_limit,
                "metrics": verdict["metrics"].get("minimized"),
                "failed_candidates": verdict["failed_candidates"],
            }
    elif run_stage2_validator:
        raise _make_tool_error(
            "Cannot run Stage-2 conformer_geometry/1.0 validator without RDKit and initial_conformer.sdf.",
            error_type="unavailable",
            retriable=False,
            code="openff_backend_unavailable",
            backend="OpenMM",
        )

    stage2_ok = True if stage2_result is None else bool(stage2_result["passed"])
    min_ok = bool(nan_coord_count == 0 and delta_e_kj <= energy_increase_tol_kj and stage2_ok)
    summary: dict[str, Any] = {
        "ok": min_ok,
        "code": "ok" if min_ok else "openmm_minimization_failed",
        "platform_used": platform_used,
        "max_iterations": int(max_iterations),
        "tolerance_kj_mol_nm": float(tolerance_kj_mol_nm),
        "initial_energy_kj_mol": round(e0_kj, 4),
        "final_energy_kj_mol": round(e1_kj, 4),
        "delta_energy_kj_mol": round(delta_e_kj, 4),
        "energy_decreased": bool(e1_kj < e0_kj),
        "initial_max_force_kj_mol_nm": round(f0_max, 4),
        "final_max_force_kj_mol_nm": round(f1_max, 4),
        "nan_coordinate_count": nan_coord_count,
        "heavy_atom_rmsd_angstrom": round(heavy_rmsd_a, 4) if heavy_rmsd_a is not None else None,
        "stage2_conformer_geometry": stage2_result,
        "artifacts": output_artifacts,
        "output_dir": str(out_dir),
    }
    summary_path = out_dir / "minimization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


_QM_RESP_EXPORTS = frozenset({
    "QM_RESP_BUNDLE_MODELS",
    "fit_multiconformer_two_stage_resp",
    "run_multiconformer_qm_resp_signoff",
})


def __getattr__(name: str) -> Any:
    """Lazily re-export Track #7 QM/RESP helpers without creating a circular import."""
    if name in _QM_RESP_EXPORTS:
        from . import qm_resp_signoff

        return getattr(qm_resp_signoff, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CHARGE_CONSERVATION_TOLERANCE_E",
    "DEFAULT_NAGL_MODEL",
    "DEFAULT_OPENFF_FORCEFIELD",
    "QM_RESP_BUNDLE_MODELS",
    "detect_peptide_input_format",
    "fit_multiconformer_two_stage_resp",
    "minimize_openff_openmm_system",
    "parameterize_peptide_with_openff",
    "probe_openff_stack",
    "promote_qm_resp_signoff_manifest",
    "run_multiconformer_qm_resp_signoff",
    "validate_qm_resp_signoff_manifest",
]
