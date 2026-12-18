"""Sanity tests for the benchmark harness. Full benchmark suite lives in
scripts/run_benchmark.py and runs Saturday.
"""

from __future__ import annotations

import numpy as np

from numpy_playground.benchmarks import sum_loop, sum_vectorized, time_it


def test_sum_implementations_agree() -> None:
    arr = list(range(1_000))
    np_arr = np.arange(1_000, dtype=np.float64)
    assert sum_loop(arr) == sum_vectorized(np_arr)


def test_time_it_returns_positive() -> None:
    arr = np.arange(100, dtype=np.float64)
    elapsed = time_it(sum_vectorized, arr, repeats=1)
    assert elapsed >= 0.0
