"""P2: direct and iterative methods for the second linear system."""
from __future__ import annotations

import numpy as np

from common import make_row, vector_residual_inf
from p1 import iterate, solve_cramer, solve_gauss_jordan, solve_gaussian

A_P2 = np.array([[10.0, 1.0, 1.0], [2.0, 10.0, 1.0], [2.0, 2.0, 10.0]])
b_P2 = np.array([12.0, 13.0, 14.0])


def gauss_seidel_first_sweep(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return x after exactly one Gauss-Seidel sweep from a zero start."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n, dtype=float)
    for i in range(n):
        left = A[i, :i] @ x[:i]
        right = A[i, i + 1:] @ x[i + 1:]
        x[i] = (b[i] - left - right) / A[i, i]
    return x


def run_p2() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    direct = (
        ("cramer", solve_cramer(A_P2, b_P2)),
        ("gaussian_elimination", solve_gaussian(A_P2, b_P2)),
        ("gauss_jordan", solve_gauss_jordan(A_P2, b_P2)),
    )
    for method, x in direct:
        rows.append(make_row("P2", method, x, vector_residual_inf(A_P2, x, b_P2), None, "completed"))
    for method in ("jacobi", "gauss_seidel", "sor"):
        x, residual, sweeps, status = iterate(A_P2, b_P2, method)
        rows.append(make_row("P2", method, x, residual, sweeps, status))
    return rows


if __name__ == "__main__":
    first_sweep = gauss_seidel_first_sweep(A_P2, b_P2)
    print("First Gauss-Seidel sweep for P2:", first_sweep)
    for row in run_p2():
        print(row)
