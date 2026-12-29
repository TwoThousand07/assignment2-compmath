"""Shared helpers for Assignment 2."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np

CSV_FIELDS = ("problem", "method", "result", "residual", "updates", "status")


def vector_residual_inf(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    """Return ||b - A x||_infinity for a linear system."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(b - A @ x)))


def matrix_norm_inf(M: np.ndarray) -> float:
    """Return the matrix infinity norm (largest absolute row sum)."""
    M = np.asarray(M, dtype=float)
    return float(np.max(np.sum(np.abs(M), axis=1)))


def make_row(
    problem: str,
    method: str,
    result: Any,
    residual: float,
    updates: int | None,
    status: str,
) -> dict[str, str]:
    """Build one normalized results.csv row; arrays are stored as JSON."""
    import json

    if isinstance(result, np.ndarray):
        result = result.tolist()
    if isinstance(result, (list, tuple, dict)):
        result_text = json.dumps(result, separators=(",", ":"))
    else:
        result_text = str(result)
    return {
        "problem": problem,
        "method": method,
        "result": result_text,
        "residual": f"{float(residual):.12g}",
        "updates": "" if updates is None else str(updates),
        "status": status,
    }


def write_results_csv(rows: Iterable[dict[str, str]], path: str | Path = "results.csv") -> None:
    """Upsert rows by (problem, method), preserving other team members' rows."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[tuple[str, str], dict[str, str]] = {}
    if destination.exists() and destination.stat().st_size:
        with destination.open(newline="", encoding="utf-8") as stream:
            for old in csv.DictReader(stream):
                if old.get("problem") and old.get("method"):
                    merged[(old["problem"], old["method"])] = {key: old.get(key, "") or "" for key in CSV_FIELDS}
    for row in rows:
        normalized = {key: str(row.get(key, "") or "") for key in CSV_FIELDS}
        merged[(normalized["problem"], normalized["method"])] = normalized
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(merged[key] for key in sorted(merged))
