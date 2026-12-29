"""P3: direct and iterative methods for the four-variable system"""
from __future__ import annotations

import numpy as np

from common import make_row, vector_residual_inf
from p1 import (
    A_P1,
    determinant,
    iterate,
    solve_cramer,
    solve_gauss_jordan,
    solve_gaussian,
)
from p2 import A_P2

A_P3 = np.array(
    [
        [5.0, 1.0, 1.0, 1.0],
        [1.0, 7.0, 1.0, 1.0],
        [1.0, 1.0, 6.0, 1.0],
        [1.0, 1.0, 1.0, 4.0],
    ]
)
b_P3 = np.array([4.0, 12.0, -5.0, -6.0])


def check_determinants() -> dict[str, tuple[float, float]]:
    """Compare the team's own determinant function with NumPy for P1–P3

    np.linalg.det is used here only as an independent check
    """
    values: dict[str, tuple[float, float]] = {}
    for name, A in (("P1", A_P1), ("P2", A_P2), ("P3", A_P3)):
        own_value = determinant(A)
        reference_value = float(np.linalg.det(A))
        if not np.isclose(own_value, reference_value, rtol=1e-12, atol=1e-12):
            raise AssertionError(f"determinant check failed for {name}")
        values[name] = (own_value, reference_value)
    return values


def run_p3() -> list[dict[str, str]]:
    """Return the six P3 result rows in the shared project format"""
    rows: list[dict[str, str]] = []
    direct_methods = (
        ("cramer", solve_cramer),
        ("gaussian_elimination", solve_gaussian),
        ("gauss_jordan", solve_gauss_jordan),
    )
    for method, solver in direct_methods:
        x = solver(A_P3, b_P3)
        rows.append(
            make_row(
                "P3",
                method,
                x,
                vector_residual_inf(A_P3, x, b_P3),
                None,
                "completed",
            )
        )

    for method in ("jacobi", "gauss_seidel", "sor"):
        x, residual, sweeps, status = iterate(A_P3, b_P3, method, omega=1.1)
        rows.append(make_row("P3", method, x, residual, sweeps, status))
    return rows


if __name__ == "__main__":
    print("Determinant checks (custom, NumPy):")
    for name, (own, reference) in check_determinants().items():
        print(f"{name}: {own:.12g}, {reference:.12g}")
    for row in run_p3():
        print(row)
