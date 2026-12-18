"""Benchmark harness comparing vectorized vs loop-based implementations.

You will fill these in Tuesday evening (vectorize-vs-loops block) and Saturday
(benchmark suite long block). The structure is here so the test file can already
import what it needs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class BenchmarkResult:
    """One run of one implementation at one size."""

    name: str
    size: int
    seconds: float


def time_it(fn: Callable[..., Any], *args: Any, repeats: int = 3) -> float:
    """Return the best-of-N elapsed seconds for a single function call."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
    return best


# Example pair you will replace with the real 10 operations.
def sum_loop(arr: list[float]) -> float:
    """Pure-Python loop sum. The baseline."""
    total = 0.0
    for x in arr:
        total += x
    return total


def sum_vectorized(arr: np.ndarray) -> float:
    """NumPy vectorized sum. The contender."""
    return float(np.sum(arr))


# ---------------------------------------------------------------------------
# Operation 2 — Element-wise multiply
# ---------------------------------------------------------------------------
def multiply_loop(a: list[float], b: list[float]) -> list[float]:
    """Multiply two arrays element-by-element using a Python loop."""
    result = [0.0] * len(a)  # pre-allocate output — faster than .append()
    for i in range(len(a)):
        result[i] = a[i] * b[i]
    return result


def multiply_vectorized(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise multiply using NumPy's overloaded * operator."""
    out: np.ndarray = a * b  # NumPy dispatches this to compiled C — no Python per-element cost
    return out


# ---------------------------------------------------------------------------
# Operation 3 — Dot product
# ---------------------------------------------------------------------------
def dot_loop(a: list[float], b: list[float]) -> float:
    """Dot product via Python loop: sum of element-wise products."""
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]  # multiply matching pair, accumulate into total
    return total


def dot_vectorized(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product via np.dot — calls a BLAS routine under the hood."""
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Operation 4 — Matrix multiply
# ---------------------------------------------------------------------------
def matmul_loop(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix multiply via three nested Python loops — O(side³).
    Only feasible for small matrices (side ≤ 100).
    """
    m, k, cols = len(a), len(a[0]), len(b[0])
    c = [[0.0] * cols for _ in range(m)]  # output matrix, all zeros
    for i in range(m):  # row of A
        for j in range(cols):  # column of B
            for kk in range(k):  # inner dimension — the dot product axis
                c[i][j] += a[i][kk] * b[kk][j]
    return c


def matmul_vectorized(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiply via @ — dispatches to BLAS DGEMM."""
    out: np.ndarray = a @ b
    return out


# ---------------------------------------------------------------------------
# Operation 5 — Max / argmax
# ---------------------------------------------------------------------------
def max_loop(arr: list[float]) -> tuple[float, int]:
    """Find the max value and its index using a Python loop."""
    best_val = arr[0]
    best_idx = 0
    for i in range(1, len(arr)):
        if arr[i] > best_val:  # new champion found — update both trackers
            best_val = arr[i]
            best_idx = i
    return best_val, best_idx


def max_vectorized(arr: np.ndarray) -> tuple[float, int]:
    """Find max and argmax using NumPy — two C-level passes, no Python overhead."""
    return float(np.max(arr)), int(np.argmax(arr))


# ---------------------------------------------------------------------------
# Operation 6 — Boolean masking
# ---------------------------------------------------------------------------
def mask_loop(arr: list[float], threshold: float) -> list[float]:
    """Filter elements above threshold using a Python list comprehension."""
    return [x for x in arr if x > threshold]  # still a loop — one if-check per element


def mask_vectorized(arr: np.ndarray, threshold: float) -> np.ndarray:
    """Filter using NumPy boolean indexing.
    Step 1: arr > threshold  → bool array (C-level comparison, no Python loop)
    Step 2: arr[bool_array]  → fancy indexing copies only True positions
    """
    return arr[arr > threshold]


# ---------------------------------------------------------------------------
# Operation 7 — Cumulative sum
# ---------------------------------------------------------------------------
def cumsum_loop(arr: list[float]) -> list[float]:
    """Running total using a Python loop."""
    result = [0.0] * len(arr)
    running = 0.0
    for i, x in enumerate(arr):
        running += x  # accumulate into running total
        result[i] = running  # store snapshot at position i
    return result


def cumsum_vectorized(arr: np.ndarray) -> np.ndarray:
    """Cumulative sum using np.cumsum — single C-level pass."""
    return np.cumsum(arr)


# ---------------------------------------------------------------------------
# Operation 8 — Moving average
# ---------------------------------------------------------------------------
def movavg_loop(arr: list[float], window: int) -> list[float]:
    """Moving average via Python loop — one full slice + sum per output element."""
    result = []
    for i in range(len(arr) - window + 1):  # only positions where full window fits
        result.append(sum(arr[i : i + window]) / window)
    return result


def movavg_vectorized(arr: np.ndarray, window: int) -> np.ndarray:
    """Moving average via np.convolve with a uniform kernel.
    Kernel = [1/w, 1/w, ..., 1/w] — convolving with this is identical to
    averaging each window. mode='valid' returns only fully-overlapping positions.
    """
    return np.convolve(arr, np.ones(window) / window, mode="valid")


# ---------------------------------------------------------------------------
# Operation 9 — Pairwise Euclidean distance
# ---------------------------------------------------------------------------
def pairwise_loop(points: list[list[float]]) -> list[list[float]]:
    """Pairwise distance via three nested Python loops — O(M² x D)."""
    m = len(points)
    d = len(points[0])
    result = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            sq = 0.0
            for k in range(d):
                sq += (points[i][k] - points[j][k]) ** 2  # squared diff per dim
            result[i][j] = sq**0.5  # sqrt of sum → Euclidean distance
    return result


def pairwise_vectorized(points: np.ndarray) -> np.ndarray:
    """Pairwise distance via broadcasting — same as Exercise 07.
    points[:, None, :] is (M, 1, D); points[None, :, :] is (1, M, D).
    Subtraction broadcasts to (M, M, D) — all differences at once, no Python loop.
    """
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    out: np.ndarray = np.sqrt((diff**2).sum(axis=-1))
    return out


# ---------------------------------------------------------------------------
# Operation 10 — Softmax over rows
# ---------------------------------------------------------------------------
def softmax_loop(matrix: list[list[float]]) -> list[list[float]]:
    """Softmax row-by-row using Python loops and math.exp."""
    import math

    result = []
    for row in matrix:
        max_val = max(row)  # subtract max for numerical stability
        exp_row = [math.exp(x - max_val) for x in row]
        total = sum(exp_row)
        result.append([v / total for v in exp_row])  # normalise so row sums to 1
    return result


def softmax_vectorized(matrix: np.ndarray) -> np.ndarray:
    """Softmax over rows using NumPy — same as Exercise 16.
    keepdims=True preserves shape (M, 1) so broadcasting divides each row correctly.
    """
    shifted = matrix - matrix.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    out: np.ndarray = exp / exp.sum(axis=1, keepdims=True)
    return out
