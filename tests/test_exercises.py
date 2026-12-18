"""20 NumPy exercises — Week 1 Day 1.

Rules:
1. Implement each function from scratch. No copying from tutorials.
2. Each test asserts against a hand-computed expected output.
3. If you cannot hand-compute the expected output, the exercise is too vague.
   Make it more concrete before solving.
4. Pass `pytest -k exercise_NN` to run one at a time.

After all 20 pass, commit and push. That is the deliverable for tonight.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Exercise 01 — Create a 5x5 matrix where each row is [0, 1, 2, 3, 4].
# ---------------------------------------------------------------------------
def exercise_01() -> np.ndarray:
    # np.tile repeats the row-vector (5,) five times along axis 0.
    return np.tile(np.arange(5), (5, 1))


def test_exercise_01() -> None:
    result = exercise_01()
    assert result.shape == (5, 5)
    expected = np.tile(np.arange(5), (5, 1))
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# Exercise 02 — 10x10 checkerboard of 0s and 1s. No Python loops.
# ---------------------------------------------------------------------------
def exercise_02() -> np.ndarray:
    # Sum of indices (row + col) is even → 0, odd → 1.
    # np.indices returns two (10,10) arrays of row and column indices.
    return (np.indices((10, 10)).sum(axis=0) % 2).astype(int)


def test_exercise_02() -> None:
    result = exercise_02()
    assert result.shape == (10, 10)
    assert result[0, 0] in (0, 1)
    # Adjacent cells along a row alternate.
    assert result[0, 0] != result[0, 1]
    # Adjacent cells along a column alternate.
    assert result[0, 0] != result[1, 0]
    # Total count of 1s and 0s each = 50.
    assert np.sum(result == 0) == 50
    assert np.sum(result == 1) == 50


# ---------------------------------------------------------------------------
# Exercise 03 — Reverse a 1D array in place. No slicing with [::-1].
# ---------------------------------------------------------------------------
def exercise_03(arr: np.ndarray) -> np.ndarray:
    # Build a reversed index array and use it to reorder elements in place.
    arr[:] = arr[np.arange(len(arr) - 1, -1, -1)]
    return arr


def test_exercise_03() -> None:
    arr = np.array([1, 2, 3, 4, 5])
    result = exercise_03(arr.copy())
    np.testing.assert_array_equal(result, np.array([5, 4, 3, 2, 1]))


# ---------------------------------------------------------------------------
# Exercise 04 — Indices of the 3 largest values in a 1D array.
# ---------------------------------------------------------------------------
def exercise_04(arr: np.ndarray) -> np.ndarray:
    # argsort returns indices that would sort the array ascending;
    # take the last 3 to get the indices of the 3 largest values.
    return np.argsort(arr)[-3:]


def test_exercise_04() -> None:
    arr = np.array([1, 7, 3, 9, 2, 8])
    result = exercise_04(arr)
    # The 3 largest values are 9, 8, 7 at indices 3, 5, 1.
    assert set(result.tolist()) == {1, 3, 5}


# ---------------------------------------------------------------------------
# Exercise 05 — Moving average of a 1D sequence, window size 3.
# ---------------------------------------------------------------------------
def exercise_05(arr: np.ndarray, window: int = 3) -> np.ndarray:
    # np.convolve with a uniform kernel of size `window` and mode='valid'
    # produces one output value per full window position.
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def test_exercise_05() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = exercise_05(arr, window=3)
    np.testing.assert_allclose(result, np.array([2.0, 3.0, 4.0]))


# ---------------------------------------------------------------------------
# Exercise 06 — Normalize matrix so each column has mean 0 and std 1.
# ---------------------------------------------------------------------------
def exercise_06(matrix: np.ndarray) -> np.ndarray:
    # Subtract column mean and divide by column std.
    # keepdims=True broadcasts correctly against the (100,5) matrix.
    col_mean = matrix.mean(axis=0)
    col_std = matrix.std(axis=0)
    return (matrix - col_mean) / col_std


def test_exercise_06() -> None:
    rng = np.random.default_rng(seed=42)
    matrix = rng.standard_normal((100, 5)) * 10 + 3
    result = exercise_06(matrix)
    np.testing.assert_allclose(result.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(result.std(axis=0), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Exercise 07 — Pairwise Euclidean distance between rows of two matrices.
# Use broadcasting only. No scipy.
# ---------------------------------------------------------------------------
def exercise_07(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a[:, None, :] is (M, 1, D); b[None, :, :] is (1, N, D).
    # Difference broadcasts to (M, N, D); sum over D gives (M, N) squared distances.
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


def test_exercise_07() -> None:
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    b = np.array([[0.0, 0.0], [2.0, 2.0]])
    result = exercise_07(a, b)
    expected = np.array([[0.0, 2 * np.sqrt(2)], [np.sqrt(2), np.sqrt(2)]])
    np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# Exercise 08 — Clip values above a threshold to the threshold, vectorized.
# Do not use np.clip.
# ---------------------------------------------------------------------------
def exercise_08(arr: np.ndarray, threshold: float) -> np.ndarray:
    # np.where: where condition is True keep arr, else replace with threshold.
    return np.where(arr > threshold, threshold, arr)


def test_exercise_08() -> None:
    arr = np.array([1.0, 5.0, 3.0, 8.0, 2.0])
    result = exercise_08(arr, threshold=4.0)
    np.testing.assert_array_equal(result, np.array([1.0, 4.0, 3.0, 4.0, 2.0]))


# ---------------------------------------------------------------------------
# Exercise 09 — Most frequent value in a 1D array.
# ---------------------------------------------------------------------------
def exercise_09(arr: np.ndarray) -> int:
    # np.unique with return_counts gives each unique value and how often it appears.
    values, counts = np.unique(arr, return_counts=True)
    return int(values[np.argmax(counts)])


def test_exercise_09() -> None:
    arr = np.array([1, 2, 2, 3, 3, 3, 4])
    assert exercise_09(arr) == 3


# ---------------------------------------------------------------------------
# Exercise 10 — Array of 0s with a border of 1s. Given dimensions (h, w).
# ---------------------------------------------------------------------------
def exercise_10(h: int, w: int) -> np.ndarray:
    result = np.zeros((h, w), dtype=int)
    result[0, :] = 1  # top row
    result[-1, :] = 1  # bottom row
    result[:, 0] = 1  # left column
    result[:, -1] = 1  # right column
    return result


def test_exercise_10() -> None:
    result = exercise_10(4, 5)
    assert result.shape == (4, 5)
    # Border is all 1s.
    assert result[0, :].sum() == 5
    assert result[-1, :].sum() == 5
    assert result[:, 0].sum() == 4
    assert result[:, -1].sum() == 4
    # Interior is all 0s.
    assert result[1:-1, 1:-1].sum() == 0


# ---------------------------------------------------------------------------
# Exercise 11 — Reshape a 1D array into the closest square 2D array.
# Pad with zeros if needed.
# ---------------------------------------------------------------------------
def exercise_11(arr: np.ndarray) -> np.ndarray:
    # Ceiling square root gives the side length of the smallest square
    # that fits all elements.
    side = int(np.ceil(np.sqrt(len(arr))))
    padded = np.zeros(side * side, dtype=arr.dtype)
    padded[: len(arr)] = arr
    return padded.reshape(side, side)


def test_exercise_11() -> None:
    arr = np.array([1, 2, 3, 4, 5])  # closest square is 3x3, pad 4 zeros
    result = exercise_11(arr)
    assert result.shape == (3, 3)
    assert np.sum(result) == 15


# ---------------------------------------------------------------------------
# Exercise 12 — Convert an RGB image (H, W, 3) to grayscale using
# Y = 0.299 R + 0.587 G + 0.114 B.
# ---------------------------------------------------------------------------
def exercise_12(image: np.ndarray) -> np.ndarray:
    # Matrix-vector multiply along the channel axis: (H, W, 3) @ (3,) → (H, W).
    weights = np.array([0.299, 0.587, 0.114])
    return image @ weights


def test_exercise_12() -> None:
    image = np.zeros((4, 4, 3), dtype=np.float64)
    image[:, :, 0] = 100.0  # pure red
    result = exercise_12(image)
    assert result.shape == (4, 4)
    np.testing.assert_allclose(result, np.full((4, 4), 29.9))


# ---------------------------------------------------------------------------
# Exercise 13 — n-th Fibonacci using np.linalg.matrix_power on [[1,1],[1,0]].
# ---------------------------------------------------------------------------
def exercise_13(n: int) -> int:
    # The matrix [[1,1],[1,0]]^n has F(n) at position [0,1] (and [1,0]).
    # matrix_power(M, 0) = identity → [0,1] = 0, which is F(0). ✓
    m = np.array([[1, 1], [1, 0]])
    return int(np.linalg.matrix_power(m, n)[0, 1])


def test_exercise_13() -> None:
    expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    for i, exp in enumerate(expected):
        assert exercise_13(i) == exp


# ---------------------------------------------------------------------------
# Exercise 14 — Sliding-window sum using np.lib.stride_tricks.sliding_window_view.
# ---------------------------------------------------------------------------
def exercise_14(arr: np.ndarray, window: int) -> np.ndarray:
    # sliding_window_view returns shape (N - window + 1, window).
    # Sum over the window axis to get per-window totals.
    windows = np.lib.stride_tricks.sliding_window_view(arr, window)
    return windows.sum(axis=-1)


def test_exercise_14() -> None:
    arr = np.arange(10)  # 0..9
    result = exercise_14(arr, window=3)
    expected = np.array([3, 6, 9, 12, 15, 18, 21, 24])
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# Exercise 15 — Indices where two equal-length arrays differ.
# ---------------------------------------------------------------------------
def exercise_15(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # np.where on a boolean mask returns a tuple; [0] extracts the index array.
    return np.where(a != b)[0]


def test_exercise_15() -> None:
    a = np.array([1, 2, 3, 4, 5])
    b = np.array([1, 7, 3, 8, 5])
    result = exercise_15(a, b)
    np.testing.assert_array_equal(np.sort(result), np.array([1, 3]))


# ---------------------------------------------------------------------------
# Exercise 16 — Softmax along the last axis of a 2D array. No loops.
# Subtract max for numerical stability.
# ---------------------------------------------------------------------------
def exercise_16(matrix: np.ndarray) -> np.ndarray:
    # Subtract row-wise max to prevent overflow in exp (numerical stability trick).
    shifted = matrix - matrix.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def test_exercise_16() -> None:
    m = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    result = exercise_16(m)
    # Each row sums to 1.
    np.testing.assert_allclose(result.sum(axis=1), [1.0, 1.0])
    # Row 2 is uniform across 3 elements.
    np.testing.assert_allclose(result[1], [1 / 3, 1 / 3, 1 / 3])


# ---------------------------------------------------------------------------
# Exercise 17 — Build a 10-bin histogram of pixel intensities (0-255) without
# np.histogram. Use only np.bincount or arithmetic.
# ---------------------------------------------------------------------------
def exercise_17(pixels: np.ndarray) -> np.ndarray:
    # Divide intensity range [0, 256) into 10 equal bins of width 25.6.
    # Integer truncation maps each pixel to bin 0-9; clip 255 → bin 9.
    bins = np.minimum((pixels / 25.6).astype(int), 9)
    return np.bincount(bins, minlength=10)


def test_exercise_17() -> None:
    pixels = np.array([0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 255])
    result = exercise_17(pixels)
    assert result.shape == (10,)
    assert result.sum() == len(pixels)


# ---------------------------------------------------------------------------
# Exercise 18 — One-hot encode a 1D integer array.
# ---------------------------------------------------------------------------
def exercise_18(labels: np.ndarray, num_classes: int) -> np.ndarray:
    # Start with all zeros; use fancy indexing to set the correct column to 1.
    result = np.zeros((len(labels), num_classes), dtype=int)
    result[np.arange(len(labels)), labels] = 1
    return result


def test_exercise_18() -> None:
    labels = np.array([0, 2, 1, 2])
    result = exercise_18(labels, num_classes=3)
    expected = np.array(
        [
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 0, 1],
        ]
    )
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# Exercise 19 — Index of the point closest to a query point.
# Given points of shape (N, 2) and a query (2,), return the index.
# ---------------------------------------------------------------------------
def exercise_19(points: np.ndarray, query: np.ndarray) -> int:
    # Broadcast subtraction: (N, 2) - (2,) → (N, 2); square, sum, sqrt → (N,).
    dists = np.sqrt(((points - query) ** 2).sum(axis=1))
    return int(np.argmin(dists))


def test_exercise_19() -> None:
    points = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]])
    query = np.array([0.9, 0.9])
    assert exercise_19(points, query) == 1


# ---------------------------------------------------------------------------
# Exercise 20 — Matrix multiplication using only broadcasting and sum.
# No @, np.dot, np.matmul, or np.einsum.
# ---------------------------------------------------------------------------
def exercise_20(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a is (M, K), b is (K, N).
    # a[:, :, None] → (M, K, 1); b[None, :, :] → (1, K, N).
    # Product broadcasts to (M, K, N); summing over axis=1 (the K axis) → (M, N).
    return (a[:, :, np.newaxis] * b[np.newaxis, :, :]).sum(axis=1)


def test_exercise_20() -> None:
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5, 6], [7, 8]])
    result = exercise_20(a, b)
    np.testing.assert_array_equal(result, a @ b)


# ---------------------------------------------------------------------------
# Smoke test — make sure the test file itself imports clean.
# Delete this once all 20 above are implemented.
# ---------------------------------------------------------------------------
def test_smoke_imports() -> None:
    """The module imports successfully."""
    import numpy_playground  # noqa: F401

    assert True
