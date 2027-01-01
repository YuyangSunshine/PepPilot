"""Durable reservation ledger; all scientific evaluators share this instance.

Reserve immediately before a real operation. A failed operation still costs
its actual usage. Unknown outcomes retain the reserved amount, and must never
be retried as if the first call were free. A run has one writer process; this
class serializes threads inside that process.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Mapping
import uuid

from .contracts import BUDGET_KINDS, canonical_json, utc_now


class BudgetExceeded(RuntimeError):
    def __init__(self, kind: str, requested: float, remaining: float):
        self.kind = kind
        self.requested = requested
        self.available = remaining
        super().__init__(f"Budget exhausted for {kind}: requested {requested}, remaining {remaining}.")


class DuplicateEvent(ValueError):
    pass


def _amount(value: int | float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Budget amounts must be nonnegative finite numbers.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("Budget amounts must be nonnegative finite numbers.")
    return number


class BudgetLedger:
    def __init__(
        self, limits: Mapping[str, int | float | None], *, path: Path | None = None
    ):
        unknown = set(limits) - set(BUDGET_KINDS)
        if unknown:
            raise ValueError(f"Unknown budget categories: {sorted(unknown)}")
        self.limits = {
            kind: None if limits.get(kind) is None else _amount(limits[kind])
            for kind in BUDGET_KINDS
        }
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._events: list[dict[str, Any]] = []
        self._reservations: dict[str, dict[str, Any]] = {}
        self._used = dict.fromkeys(BUDGET_KINDS, 0.0)
        self._event_ids: set[str] = set()
        self._unknown: set[str] = set()
        self._violations: list[dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Budget ledger has an incomplete/corrupt record at line {number}; reconciliation is required.") from exc
                self._apply(event)
                self._events.append(event)
            if not self._events or self._events[0].get("event") != "limits":
                raise ValueError("Existing budget ledger is missing its limits record.")
        else:
            self._append({"event": "limits", "limits": self.limits})

    def _apply(self, event: dict[str, Any]) -> None:
        event_type = event["event"]
        if event_type == "limits":
            if event["limits"] != self.limits:
                raise ValueError("Cannot resume a ledger with different limits.")
        elif event_type == "reserve":
            reservation_id = event["reservation_id"]
            if event["event_id"] in self._event_ids or reservation_id in self._reservations:
                raise DuplicateEvent("Duplicate reservation in the budget ledger.")
            self._event_ids.add(event["event_id"])
            self._reservations[reservation_id] = dict(event, settled=False)
        elif event_type == "settle":
            reservation = self._reservations[event["reservation_id"]]
            if reservation["settled"]:
                raise DuplicateEvent("Reservation is already settled.")
            reservation.update(settled=True, actual=event["actual"], status=event["status"])
            self._used[reservation["kind"]] += event["actual"]
            if event["status"] == "unknown":
                self._unknown.add(event["reservation_id"])
            if event.get("over_limit"):
                self._violations.append(event)
        else:
            raise ValueError(f"Unknown budget event: {event_type}")

    def _append(self, event: dict[str, Any]) -> None:
        event = dict(event, sequence=len(self._events), timestamp=utc_now())
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(canonical_json(event) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        self._apply(event)
        self._events.append(event)

    def _reserved(self, kind: str) -> float:
        return sum(
            record["amount"] for record in self._reservations.values()
            if record["kind"] == kind and not record["settled"]
        )

    def remaining(self, kind: str) -> float | None:
        with self._lock:
            if kind not in self.limits:
                raise ValueError(f"Unknown budget category: {kind}")
            limit = self.limits[kind]
            return None if limit is None else max(0.0, limit - self._used[kind] - self._reserved(kind))

    def reserve(
        self, kind: str, amount: int | float = 1, event_id: str | None = None
    ) -> str:
        with self._lock:
            quantity = _amount(amount)
            event_id = str(event_id) if event_id is not None else uuid.uuid4().hex
            if event_id in self._event_ids:
                raise DuplicateEvent(f"Event {event_id!r} already has a reservation.")
            remaining = self.remaining(kind)
            if remaining is not None and quantity > remaining:
                raise BudgetExceeded(kind, quantity, remaining)
            reservation_id = uuid.uuid4().hex
            self._append({
                "event": "reserve", "reservation_id": reservation_id,
                "event_id": event_id, "kind": kind, "amount": quantity,
            })
            return reservation_id

    def settle(
        self, reservation_id: str, actual: int | float | None = None, status: str = "ok"
    ) -> dict[str, Any]:
        with self._lock:
            if status not in {"ok", "failed", "cancelled", "unknown"}:
                raise ValueError("status must be ok, failed, cancelled, or unknown.")
            if reservation_id not in self._reservations:
                raise KeyError("Unknown reservation.")
            reservation = self._reservations[reservation_id]
            if reservation["settled"]:
                raise DuplicateEvent("Reservation is already settled.")
            quantity = reservation["amount"] if actual is None else _amount(actual)
            if status == "cancelled" and quantity != 0:
                raise ValueError("Only a confirmed unexecuted operation may be cancelled with actual=0.")
            if status == "unknown" and quantity < reservation["amount"]:
                raise ValueError("Unknown usage cannot release a reserved budget.")
            kind = reservation["kind"]
            limit = self.limits[kind]
            projected = self._used[kind] + self._reserved(kind) - reservation["amount"] + quantity
            over_limit = limit is not None and projected > limit
            self._append({
                "event": "settle", "reservation_id": reservation_id,
                "actual": quantity, "status": status, "over_limit": over_limit,
            })
            if over_limit:
                raise BudgetExceeded(kind, quantity, max(0.0, limit - (projected - quantity)))
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pending = [
                {key: row[key] for key in ("reservation_id", "event_id", "kind", "amount")}
                for row in self._reservations.values() if not row["settled"]
            ]
            return {
                "limits": dict(self.limits), "used": dict(self._used),
                "reserved": {kind: self._reserved(kind) for kind in BUDGET_KINDS},
                "remaining": {kind: self.remaining(kind) for kind in BUDGET_KINDS},
                "events": len(self._events), "pending": pending,
                "unknown_usage": sorted(self._unknown),
                "accounting_complete": not pending and not self._unknown and not self._violations,
                "violations": list(self._violations),
            }
