from pathlib import Path

from common import write_results_csv
from p1 import run_p1
from p2 import run_p2
from p3 import run_p3, check_determinants
from p4 import run_p4
from p5 import run_p5


def main() -> None:
    p1_rows = run_p1()
    p2_rows = run_p2()
    p3_rows = run_p3()
    p4_rows, X, P, L, U = run_p4()
    p5_rows, Q, D, pairs = run_p5()
    write_results_csv([*p1_rows, *p2_rows, *p3_rows, *p4_rows, *p5_rows], Path(__file__).with_name("results.csv"))

    print("P1 results:")
    for row in p1_rows:
        print(f"{row['method']}: x={row['result']}, residual={row['residual']}, "
              f"updates={row['updates'] or '-'}, status={row['status']}")
    print("\nP2 results:")
    for row in p2_rows:
        print(f"{row['method']}: x={row['result']}, residual={row['residual']}, "
              f"updates={row['updates'] or '-'}, status={row['status']}")
    print("\nP3 determinant checks (custom, NumPy):")
    for name, (own, reference) in check_determinants().items():
        print(f"{name}: {own:.12g}, {reference:.12g}")
    print("\nP3 results:")
    for row in p3_rows:
        print(f"{row['method']}: x={row['result']}, residual={row['residual']}, "
              f"updates={row['updates'] or '-'}, status={row['status']}")
    print("\nP4 LU factorization (P @ B = L @ U):")
    print("P =\n", P)
    print("L =\n", L)
    print("U =\n", U)
    print("B inverse =\n", X)
    print(f"P4 residual ||I - B X||_inf = {p4_rows[0]['residual']}")
    print("\nP5 Jacobi rotation (1,3 plane):")
    print("Q =\n", Q)
    print("Q^T C Q =\n", D)
    for lam, vec in pairs:
        print(f"lambda={lam:.6f}, v={vec}")
    print(f"P5 worst residual = {p5_rows[0]['residual']}")
    print("\nUpdated results.csv")


if __name__ == "__main__":
    main()
