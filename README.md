# Computational Mathematics — Assignment 2

This starter project contains the P1 and P4 (LU option) implementation. It uses NumPy for array operations; the requested algorithms are implemented directly in Python.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 main.py
```

Running `main.py` prints the P1 results and the P4 LU factors/inverse, then updates `results.csv`.

## Shared interface for P2 and P3

- Put each problem implementation in `p2.py` or `p3.py` and expose `run_p2()` / `run_p3()` returning a list of row dictionaries.
- Use `common.make_row(problem, method, result, residual, updates, status)` to format each row.
- Use `common.vector_residual_inf(A, x, b)` for `||b - A x||_infinity` and `common.matrix_norm_inf(M)` for the matrix infinity norm.
- Add the new `run_p2()` / `run_p3()` outputs to `main.py` when those modules are ready.
- `common.write_results_csv` upserts by `(problem, method)`, so running one person's part preserves other existing rows.

CSV columns are `problem,method,result,residual,updates,status`. Use `completed` for direct methods and P4 LU; use `converged` or `max_iter` for iterative methods. Leave `updates` blank for direct methods and LU. The final team CSV should contain 20 rows.

## P1 intermediate calculation

For Gaussian elimination, the first pivot is `a11 = 1`. Applying `R2 <- R2 - 2 R1` and `R3 <- R3 - 3 R1` to the augmented matrix gives

```text
[1   1   1 |  9]
[0  -5   2 | -5]
[0   1   2 | 13]
```

The direct methods return approximately `(1, 3, 5)`. The P1 iterative runs reach the 100-sweep limit, as recorded in `results.csv`.
