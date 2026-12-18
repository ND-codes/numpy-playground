"""Benchmark runner — fills in across Tuesday evening and Saturday's long block.

Goal: at array sizes from 1k to 10M, time loop-based vs vectorized
implementations of 10 common operations. Write results to results/ and
the comparison chart to assets/.

Operations to benchmark (target list, refine as you go):
1. sum
2. element-wise multiply
3. dot product
4. matrix multiply
5. max / argmax
6. boolean masking
7. cumulative sum
8. moving average
9. pairwise distance
10. softmax over rows
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from numpy_playground.benchmarks import (
    cumsum_loop,
    cumsum_vectorized,
    dot_loop,
    dot_vectorized,
    mask_loop,
    mask_vectorized,
    matmul_loop,
    matmul_vectorized,
    max_loop,
    max_vectorized,
    movavg_loop,
    movavg_vectorized,
    multiply_loop,
    multiply_vectorized,
    pairwise_loop,
    pairwise_vectorized,
    softmax_loop,
    softmax_vectorized,
    sum_loop,
    sum_vectorized,
    time_it,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    ASSETS_DIR.mkdir(exist_ok=True)

    sizes = [1_000, 10_000, 100_000, 1_000_000]
    rows: list[dict[str, float | int | str]] = []

    for n in sizes:
        py_arr = list(range(n))
        np_arr = np.arange(n, dtype=np.float64)

        t_loop = time_it(sum_loop, py_arr, repeats=3)
        t_vec = time_it(sum_vectorized, np_arr, repeats=3)
        rows.append(
            {"op": "sum", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"sum      n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 2 — element-wise multiply needs two arrays
        py_arr2 = list(range(n))  # second Python list
        np_arr2 = np.arange(n, dtype=np.float64)  # second NumPy array
        t_loop = time_it(multiply_loop, py_arr, py_arr2, repeats=3)
        t_vec = time_it(multiply_vectorized, np_arr, np_arr2, repeats=3)
        rows.append(
            {"op": "multiply", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"multiply n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 3 — dot product (reuses py_arr2 / np_arr2 from multiply)
        t_loop = time_it(dot_loop, py_arr, py_arr2, repeats=3)
        t_vec = time_it(dot_vectorized, np_arr, np_arr2, repeats=3)
        rows.append(
            {"op": "dot", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"dot      n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 4 — matrix multiply
        # Loop is O(side³) — only run for small matrices (side ≤ 100) to avoid waiting minutes.
        # For n=100_000+, we record vectorized only and skip the loop row.
        side = int(np.sqrt(n))  # treat n as total matrix elements → sidexside matrix
        rng = np.random.default_rng(42)
        np_mat_a = rng.random((side, side))
        np_mat_b = rng.random((side, side))
        t_vec = time_it(matmul_vectorized, np_mat_a, np_mat_b, repeats=3)
        if side <= 100:
            py_mat_a = np_mat_a.tolist()  # convert to Python list-of-lists for loop version
            py_mat_b = np_mat_b.tolist()
            t_loop = time_it(matmul_loop, py_mat_a, py_mat_b, repeats=3)
            rows.append(
                {
                    "op": "matmul",
                    "n": n,
                    "loop_s": t_loop,
                    "vec_s": t_vec,
                    "speedup": t_loop / t_vec,
                }
            )
            print(
                f"matmul   n={n:>9} ({side}x{side}): loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x"
            )
        else:
            print(
                f"matmul   n={n:>9} ({side}x{side}): loop skipped — O(side³) too slow  vec {t_vec:.6f}s"
            )

        # Operation 5 — max / argmax (reuses py_arr / np_arr)
        t_loop = time_it(max_loop, py_arr, repeats=3)
        t_vec = time_it(max_vectorized, np_arr, repeats=3)
        rows.append(
            {"op": "max", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"max      n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 6 — boolean masking
        # Use 0.5 as threshold — roughly half the array passes (random floats 0-1).
        py_float_arr = [float(x) / n for x in range(n)]  # values 0.0 to ~1.0
        np_float_arr = np.linspace(0, 1, n)  # same range, NumPy version
        t_loop = time_it(mask_loop, py_float_arr, 0.5, repeats=3)
        t_vec = time_it(mask_vectorized, np_float_arr, 0.5, repeats=3)
        rows.append(
            {"op": "mask", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"mask     n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 7 — cumulative sum (reuses py_arr / np_arr)
        t_loop = time_it(cumsum_loop, py_arr, repeats=3)
        t_vec = time_it(cumsum_vectorized, np_arr, repeats=3)
        rows.append(
            {"op": "cumsum", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"cumsum   n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 8 — moving average, window=10
        # py_arr values are ints (range(n)) — cast to float for the loop version
        py_float_arr2 = [float(x) for x in py_arr]
        window = 10
        t_loop = time_it(movavg_loop, py_float_arr2, window, repeats=3)
        t_vec = time_it(movavg_vectorized, np_arr, window, repeats=3)
        rows.append(
            {"op": "movavg", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(f"movavg   n={n:>9}: loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x")

        # Operation 9 — pairwise distance
        # Use int(sqrt(n)) points in 2D: total elements ≈ n, consistent with matmul sizing.
        m_pts = int(np.sqrt(n))
        np_pts = np.random.default_rng(99).random((m_pts, 2))
        t_vec = time_it(pairwise_vectorized, np_pts, repeats=3)
        if m_pts <= 100:
            py_pts = np_pts.tolist()  # list-of-lists for the loop version
            t_loop = time_it(pairwise_loop, py_pts, repeats=3)
            rows.append(
                {
                    "op": "pairwise",
                    "n": n,
                    "loop_s": t_loop,
                    "vec_s": t_vec,
                    "speedup": t_loop / t_vec,
                }
            )
            print(
                f"pairwise n={n:>9} ({m_pts} pts): loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x"
            )
        else:
            print(
                f"pairwise n={n:>9} ({m_pts} pts): loop skipped — O(M²) too slow  vec {t_vec:.6f}s"
            )

        # Operation 10 — softmax over rows
        # Shape: (n//10, 10) — n//10 samples, 10 classes. Realistic classification shape.
        rows_count = max(1, n // 10)
        np_mat = np.random.default_rng(7).standard_normal((rows_count, 10))
        py_mat = np_mat.tolist()
        t_loop = time_it(softmax_loop, py_mat, repeats=3)
        t_vec = time_it(softmax_vectorized, np_mat, repeats=3)
        rows.append(
            {"op": "softmax", "n": n, "loop_s": t_loop, "vec_s": t_vec, "speedup": t_loop / t_vec}
        )
        print(
            f"softmax  n={n:>9} ({rows_count}x10): loop {t_loop:.4f}s  vec {t_vec:.6f}s  {t_loop / t_vec:.1f}x"
        )

    (RESULTS_DIR / "results.json").write_text(json.dumps(rows, indent=2))

    # Group rows by operation name so we can plot one line per operation.
    ops: dict[str, list[dict[str, float | int | str]]] = {}
    for r in rows:
        ops.setdefault(str(r["op"]), []).append(r)

    plt.figure(figsize=(10, 6))
    for op_name, op_rows in ops.items():
        op_sizes = [r["n"] for r in op_rows]
        speedups = [r["speedup"] for r in op_rows]
        plt.semilogx(op_sizes, speedups, "o-", label=op_name)

    plt.xlabel("Array size (log scale)")
    plt.ylabel("Speedup  (loop time ÷ vectorized time)")
    plt.title("NumPy vectorization speedup by operation")
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "speedup_all.png", dpi=150)
    print(f"\nChart written to {ASSETS_DIR / 'speedup_all.png'}")


if __name__ == "__main__":
    main()
