"""Typed execution errors and stable guardrail code registry for PepPilot."""
from __future__ import annotations

from email.utils import parsedate_to_datetime
from typing import Any, Literal

ToolErrorType = Literal[
    "rate_limit",
    "timeout",
    "connection",
    "forbidden",
    "not_found",
    "unavailable",
    "invalid_input",
    "internal",
    "execution_error",
    "invalid_response",
]


# Guardrail registry adapted from matsunagalab/mdclaw (MIT License,
# Copyright (c) 2026 Yasuhiro Matsunaga, Matsunaga Lab, Saitama University).
GUARDRAIL_CODES: dict[str, str] = {
    "ok": "Success; proceed to the next step.",
    # Force-field and solvent compatibility
    "ff_unknown": "Select a supported protein force field (e.g., ff19SB, ff14SB, ff14SBonlysc, ff15ipq, fb15).",
    "ff_obsolete": "Replace the obsolete force field (ff94/ff96/ff99) with ff19SB or ff14SB.",
    "ff_water_incompatible": "Change the water model to a recommended pairing or switch to a compatible protein force field.",
    "ff_water_unknown": "Use a catalogued water model (opc, opc3, tip3p, spce, tip4pew, tip3pfb, tip4pfb).",
    "ff_phospho_xml_incompatible": "Switch phosphorylated systems from ff14SB to ff19SB with phosaa19SB.",
    "ff_implicit_model_unsupported": "Use a supported Generalized Born model (hct, obc1, obc2, gbn, gbn2).",
    "ff_implicit_conflict": "Specify either water_model (explicit solvent) or implicit_solvent (GB), never both.",
    "vacuum_production_disallowed": "Choose explicit solvent or a supported implicit-solvent model before production MD.",
    "ff_pairing_acceptable": "Proceed if intended, or switch to the recommended water model for production MD.",
    "ff_implicit_recommended_variant": "Proceed if intended, or switch to ff14SBonlysc for Generalized Born implicit-solvent runs.",
    # Disulfide contract
    "disulfide_plan_conflict": "Resolve duplicate, self-bonded, or conflicting disulfide partner declarations before building topology.",
    "disulfide_sulfur_chemistry_error": "Fix oxidized/reduced cysteine atom naming and residue types (strip HG from CYX; keep CYM unbonded).",
    "detected_disulfides_suppressed": "Restore omitted SSBOND pairs in declared_pairs, remove declared_pairs, or mark intentional reductions with form_bond=false.",
    "unbonded_disulfide_geometry": "Declare the close SG-SG pair as a disulfide bond or explicitly mark it reduced with form_bond=false.",
    "disulfide_site_not_found": "Provide exact chain ID, residue number, and insertion code matching a unique cysteine in the PDB.",
    # Terminal caps
    "terminal_cap_on_native_terminus": "Remove ACE/NME caps from native polymer termini unless artificial capping was explicitly requested.",
    "terminal_cap_missing_atoms": "Restore missing required heavy atoms on ACE (C, O, CH3) or NME (N and C/CH3) caps before topology building.",
    # Partial-charge conservation & preflight gate
    "charge_conservation_failed": "Verify residue template partial charges so their sum matches the integer formal charge within tolerance.",
    "charge_array_invalid": "Provide a non-empty sequence of finite numeric partial charges and a finite expected formal charge.",
    "md_preflight_failed": "Inspect the preflight errors list, fix all reported guardrail violations, and re-run preflight.",
}


def get_guardrail_action(code: str, fallback: str = "") -> str:
    """Return the imperative agent action for a stable guardrail ``code``."""
    return GUARDRAIL_CODES.get(code, fallback)


class ToolError(RuntimeError):
    """Engine failure with machine-readable retry semantics and guardrail metadata."""

    def __init__(
        self,
        message: str,
        *,
        error_type: ToolErrorType,
        retriable: bool,
        backend: str = "",
        retry_after_seconds: float | None = None,
        code: str = "",
        next_action: str = "",
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retriable = retriable
        self.backend = backend
        self.retry_after_seconds = retry_after_seconds
        self.code = code
        self.next_action = next_action

    def to_envelope(self) -> dict[str, Any]:
        """Serialize this error into the structured agent-facing guardrail envelope."""
        return {
            "ok": False, "error_type": self.error_type, "code": self.code,
            "message": str(self), "next_action": self.next_action,
            "retriable": self.retriable, "backend": self.backend,
            "retry_after_seconds": self.retry_after_seconds,
        }


def requests_tool_error(exc: Exception, *, backend: str) -> ToolError:
    import requests

    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code == 429:
        return ToolError(
            f"{backend} rate limit exceeded.",
            error_type="rate_limit",
            retriable=True,
            backend=backend,
            retry_after_seconds=_retry_after_seconds(response),
        )
    if status_code in {401, 403}:
        return ToolError(f"{backend} rejected request with HTTP {status_code}.", error_type="forbidden", retriable=False, backend=backend)
    if status_code == 404:
        return ToolError(f"{backend} resource was not found.", error_type="not_found", retriable=False, backend=backend)
    if status_code in {400, 405, 409, 422}:
        return ToolError(f"{backend} rejected invalid input with HTTP {status_code}.", error_type="invalid_input", retriable=False, backend=backend)
    if isinstance(exc, requests.exceptions.Timeout):
        return ToolError(f"{backend} request timed out.", error_type="timeout", retriable=True, backend=backend)
    if isinstance(exc, requests.exceptions.ConnectionError):
        return ToolError(f"Could not connect to {backend}.", error_type="connection", retriable=True, backend=backend)
    if status_code is not None:
        retriable = int(status_code) >= 500
        return ToolError(f"{backend} returned HTTP {status_code}.", error_type="unavailable" if retriable else "internal", retriable=retriable, backend=backend)
    return ToolError(f"{backend} request failed.", error_type="internal", retriable=False, backend=backend)


def _retry_after_seconds(response: object) -> float | None:
    headers = getattr(response, "headers", {}) or {}
    value = str(headers.get("Retry-After") or "").strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            from datetime import datetime, timezone

            retry_at = parsedate_to_datetime(value)
            now = datetime.now(timezone.utc)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - now).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None
