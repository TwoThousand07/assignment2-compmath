"""P4 option B: inverse from LU factorization with partial pivoting."""
from __future__ import annotations

import numpy as np

from common import make_row, matrix_norm_inf

B_P4 = np.array([[1.0, 10.0, 1.0], [2.0, 0.0, 1.0], [3.0, 3.0, 2.0]])


def lu_factor_partial_pivot(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return P, L, U such that P @ A == L @ U."""
    U = np.array(A, dtype=float, copy=True)
    n, m = U.shape
    if n != m:
        raise ValueError("LU factorization requires a square matrix")
    P = np.eye(n)
    L = np.eye(n)
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(U[col:, col])))
        if abs(U[pivot, col]) < 1e-15:
            raise ValueError("singular matrix")
        if pivot != col:
            U[[col, pivot], :] = U[[pivot, col], :]
            P[[col, pivot], :] = P[[pivot, col], :]
            if col:
                L[[col, pivot], :col] = L[[pivot, col], :col]
        for row in range(col + 1, n):
            L[row, col] = U[row, col] / U[col, col]
            U[row, col:] -= L[row, col] * U[col, col:]
            U[row, col] = 0.0
    return P, L, U


def forward_substitution(L: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    z = np.zeros(len(rhs), dtype=float)
    for row in range(len(rhs)):
        z[row] = (rhs[row] - L[row, :row] @ z[:row]) / L[row, row]
    return z


def back_substitution(U: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    y = np.zeros(len(rhs), dtype=float)
    for row in range(len(rhs) - 1, -1, -1):
        y[row] = (rhs[row] - U[row, row + 1:] @ y[row + 1:]) / U[row, row]
    return y


def inverse_from_lu(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P, L, U = lu_factor_partial_pivot(A)
    n = len(A)
    X = np.column_stack([
        back_substitution(U, forward_substitution(L, P @ np.eye(n)[:, j]))
        for j in range(n)
    ])
    return X, P, L, U


def run_p4() -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, P, L, U = inverse_from_lu(B_P4)
    residual = matrix_norm_inf(np.eye(len(B_P4)) - B_P4 @ X)
    row = make_row("P4", "lu_partial_pivoting", X, residual, None, "completed")
    return [row], X, P, L, U
