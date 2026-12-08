"""Track projected monthly cost changes between commits."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path


_FIELDS = (
    "prev_commit",
    "curr_commit",
    "prev_monthly_projected_usd",
    "curr_monthly_projected_usd",
    "delta_usd",
)


def _monthly_projection(snapshot: dict, label: str) -> float:
    field = "monthly_projected_usd"
    value = snapshot.get(field)
    message = f"{label}.{field} must be a finite, non-negative number"
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(message)
    try:
        amount = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(message)
    return amount


def _commit_id(snapshot: dict, label: str) -> str | None:
    commit = snapshot.get("commit_sha", snapshot.get("commit"))
    if commit is not None and (not isinstance(commit, str) or not commit.strip()):
        raise ValueError(f"{label} commit ID must be a non-empty string")
    return commit


class CostTrendLedger:
    """Keep an in-memory history in the order comparisons are recorded."""

    def __init__(self) -> None:
        self._history: list[dict] = []

    @property
    def history(self) -> list[dict]:
        """Return a copy of the recorded comparisons."""
        return [entry.copy() for entry in self._history]

    def compute_cost_delta(self, prev_snapshot: dict, curr_snapshot: dict) -> dict:
        """Record the current projection minus the previous projection.

        Snapshots use the budget gate's ``monthly_projected_usd`` field and may
        supply a commit ID as ``commit_sha`` or ``commit``. The signed delta
        uses the budget gate's eight-decimal USD precision.
        """
        previous = _monthly_projection(prev_snapshot, "prev_snapshot")
        current = _monthly_projection(curr_snapshot, "curr_snapshot")
        entry = {
            "prev_commit": _commit_id(prev_snapshot, "prev_snapshot"),
            "curr_commit": _commit_id(curr_snapshot, "curr_snapshot"),
            "prev_monthly_projected_usd": previous,
            "curr_monthly_projected_usd": current,
            "delta_usd": round(current - previous, 8) or 0.0,
        }
        self._history.append(entry)
        return entry.copy()

    def export_csv(self, path: str | Path | None = None) -> str:
        """Return CSV with a header and optionally write it to a UTF-8 file."""
        with io.StringIO(newline="") as buffer:
            writer = csv.DictWriter(buffer, fieldnames=_FIELDS)
            writer.writeheader()
            writer.writerows(self.history)
            content = buffer.getvalue()
        if path is not None:
            Path(path).write_text(content, encoding="utf-8", newline="")
        return content

    def export_json(self, path: str | Path | None = None) -> str:
        """Return a JSON array and optionally write it to a UTF-8 file."""
        content = json.dumps(self.history, indent=2, allow_nan=False) + "\n"
        if path is not None:
            Path(path).write_text(content, encoding="utf-8", newline="")
        return content
