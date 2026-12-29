"""Run the completed P1 and P4 parts and update results.csv."""
from pathlib import Path

from common import write_results_csv
from p1 import run_p1
from p4 import run_p4


def main() -> None:
    p1_rows = run_p1()
    p4_rows, X, P, L, U = run_p4()
    write_results_csv([*p1_rows, *p4_rows], Path(__file__).with_name("results.csv"))

    print("P1 results:")
    for row in p1_rows:
        print(f"{row['method']}: x={row['result']}, residual={row['residual']}, "
              f"updates={row['updates'] or '-'}, status={row['status']}")
    print("\nP4 LU factorization (P @ B = L @ U):")
    print("P =\n", P)
    print("L =\n", L)
    print("U =\n", U)
    print("B inverse =\n", X)
    print(f"P4 residual ||I - B X||_inf = {p4_rows[0]['residual']}")
    print("\nUpdated results.csv")


if __name__ == "__main__":
    main()
