"""P5 option B: eigenpairs of a symmetric matrix via one Jacobi rotation."""
from __future__ import annotations

import numpy as np

from common import make_row

C_P5 = np.array([[5.0, 0.0, 1.0], [0.0, -2.0, 0.0], [1.0, 0.0, 5.0]])


def jacobi_rotation_13(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build the (1,3)-plane rotation Q that zeroes C[0,2] and C[2,0], and return Q, Q^T C Q."""
    C = np.asarray(C, dtype=float)
    p, q = 0, 2
    if abs(C[p, p] - C[q, q]) < 1e-15:
        theta = np.pi / 4.0
    else:
        theta = 0.5 * np.arctan2(2.0 * C[p, q], C[p, p] - C[q, q])
    c, s = np.cos(theta), np.sin(theta)
    Q = np.eye(len(C))
    Q[p, p] = c
    Q[q, q] = c
    Q[p, q] = -s
    Q[q, p] = s
    D = Q.T @ C @ Q
    return Q, D


def eigenpairs_from_rotation(C: np.ndarray, Q: np.ndarray, D: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Pair each diagonal entry of D with its column of Q (D's off-plane row/col is already diagonal)."""
    pairs = []
    for i in range(len(D)):
        lam = D[i, i]
        vec = Q[:, i]
        pairs.append((lam, vec))
    return pairs


def run_p5() -> tuple[list[dict[str, str]], np.ndarray, np.ndarray, list[tuple[float, np.ndarray]]]:
    Q, D = jacobi_rotation_13(C_P5)
    pairs = eigenpairs_from_rotation(C_P5, Q, D)
    residuals = [float(np.linalg.norm(C_P5 @ vec - lam * vec)) for lam, vec in pairs]
    worst = max(residuals)
    result = [[float(lam), vec.tolist()] for lam, vec in pairs]
    row = make_row("P5", "jacobi_rotation", result, worst, None, "completed")
    return [row], Q, D, pairs


if __name__ == "__main__":
    rows, Q, D, pairs = run_p5()
    print("Q =\n", Q)
    print("Q^T C Q =\n", D)
    for lam, vec in pairs:
        print(f"lambda={lam:.6f}, v={vec}")
    print(rows[0])
