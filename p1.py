"""P1: direct and iterative methods for the first linear system."""
from __future__ import annotations

import numpy as np

from common import make_row, vector_residual_inf

A_P1 = np.array([[1.0, 1.0, 1.0], [2.0, -3.0, 4.0], [3.0, 4.0, 5.0]])
b_P1 = np.array([9.0, 13.0, 40.0])


def determinant(A: np.ndarray) -> float:
    """Compute a determinant by elimination with partial pivoting."""
    M = np.array(A, dtype=float, copy=True)
    n, m = M.shape
    if n != m:
        raise ValueError("determinant requires a square matrix")
    sign = 1.0
    det = 1.0
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(M[col:, col])))
        if abs(M[pivot, col]) < 1e-15:
            return 0.0
        if pivot != col:
            M[[col, pivot]] = M[[pivot, col]]
            sign *= -1.0
        value = M[col, col]
        det *= value
        for row in range(col + 1, n):
            factor = M[row, col] / value
            M[row, col + 1:] -= factor * M[col, col + 1:]
            M[row, col] = 0.0
    return sign * det


def solve_cramer(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    det_A = determinant(A)
    if abs(det_A) < 1e-15:
        raise ValueError("Cramer's rule requires a nonsingular matrix")
    x = np.empty(len(b), dtype=float)
    for col in range(len(b)):
        replaced = np.array(A, dtype=float, copy=True)
        replaced[:, col] = b
        x[col] = determinant(replaced) / det_A
    return x


def solve_gaussian(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gaussian elimination with partial pivoting and back substitution."""
    M = np.column_stack((np.asarray(A, float), np.asarray(b, float))).copy()
    n = len(b)
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(M[col:, col])))
        if abs(M[pivot, col]) < 1e-15:
            raise ValueError("singular system")
        M[[col, pivot]] = M[[pivot, col]]
        for row in range(col + 1, n):
            factor = M[row, col] / M[col, col]
            M[row, col:] -= factor * M[col, col:]
    x = np.zeros(n, dtype=float)
    for row in range(n - 1, -1, -1):
        x[row] = (M[row, -1] - M[row, row + 1:n] @ x[row + 1:n]) / M[row, row]
    return x


def solve_gauss_jordan(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    M = np.column_stack((np.asarray(A, float), np.asarray(b, float))).copy()
    n = len(b)
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(M[col:, col])))
        if abs(M[pivot, col]) < 1e-15:
            raise ValueError("singular system")
        M[[col, pivot]] = M[[pivot, col]]
        M[col] /= M[col, col]
        for row in range(n):
            if row != col:
                M[row] -= M[row, col] * M[col]
    return M[:, -1]


def iterate(A: np.ndarray, b: np.ndarray, method: str, omega: float = 1.1,
            tolerance: float = 1e-6, max_sweeps: int = 100) -> tuple[np.ndarray, float, int, str]:
    """Run Jacobi, Gauss-Seidel, or SOR and stop on residual after each sweep."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    if np.any(np.diag(A) == 0):
        raise ValueError("iterative methods require nonzero diagonal entries")
    x = np.zeros(n, dtype=float)
    residual = vector_residual_inf(A, x, b)
    for sweep in range(1, max_sweeps + 1):
        old = x.copy()
        if method == "jacobi":
            x = (b - (A @ old - np.diag(A) * old)) / np.diag(A)
        elif method in ("gauss_seidel", "sor"):
            for i in range(n):
                left = A[i, :i] @ x[:i]
                right = A[i, i + 1:] @ old[i + 1:]
                gs_value = (b[i] - left - right) / A[i, i]
                x[i] = gs_value if method == "gauss_seidel" else (1.0 - omega) * old[i] + omega * gs_value
        else:
            raise ValueError(f"unknown iterative method: {method}")
        residual = vector_residual_inf(A, x, b)
        if residual < tolerance:
            return x, residual, sweep, "converged"
    return x, residual, max_sweeps, "max_iter"


def run_p1() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    direct = (
        ("cramer", solve_cramer(A_P1, b_P1)),
        ("gaussian_elimination", solve_gaussian(A_P1, b_P1)),
        ("gauss_jordan", solve_gauss_jordan(A_P1, b_P1)),
    )
    for method, x in direct:
        rows.append(make_row("P1", method, x, vector_residual_inf(A_P1, x, b_P1), None, "completed"))
    for method in ("jacobi", "gauss_seidel", "sor"):
        x, residual, sweeps, status = iterate(A_P1, b_P1, method)
        rows.append(make_row("P1", method, x, residual, sweeps, status))
    return rows
