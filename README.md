# numpy-playground

Week 1 of a 3-year AI mastery arc. Built to prove a simple claim: vectorized NumPy beats Python loops at every workload size that matters.

## Why this repo exists

Every applied-ML and AI-systems engineer needs to think in arrays, not in for-loops. This repo is the proof-of-skill artifact for Week 1: 20 hand-implemented NumPy exercises, a benchmark suite comparing vectorized vs loop-based implementations across 10 common operations, and the chart that comes out of it.

## What is in here

- `src/numpy_playground/` — vectorized and loop-based implementations side by side.
- `tests/test_exercises.py` — 20 from-scratch exercises with hand-computed expected outputs.
- `tests/test_benchmarks.py` — benchmark harness, timing scaling from 1k to 10M elements.
- `scripts/run_benchmark.py` — runs the full suite, writes results to `results/` and a chart to `assets/`.

## Setup

```bash
# Install uv if you do not have it:
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the venv and install
uv venv
uv pip install -e ".[dev]"

# Hook up pre-commit
pre-commit install

# Run the tests
pytest

# Run the benchmark
python scripts/run_benchmark.py
```

## Headline result

**Matrix multiply on a 100x100 matrix: NumPy is 2,337x faster than pure Python loops** (0.382 s vs 0.16 ms).

![Speedup of vectorized NumPy over Python loops for 10 operations](assets/speedup_all.png)

Every one of the 10 operations got faster. Peak speedup per operation:

| Operation | Array size | Speedup |
|---|---|---|
| Matrix multiply | 100x100 | 2,337x |
| Dot product | 10,000 | 385x |
| Element-wise multiply | 10,000 | 178x |
| Moving average | 100,000 | 120x |
| Sum | 100,000 | 96x |
| Max / argmax | 100,000 | 94x |
| Cumulative sum | 100,000 | 44x |
| Boolean mask | 100,000 | 32x |
| Pairwise distance | 10,000 | 23x |
| Softmax over rows | 100,000 | 13x |

### Why vectorized code wins

A Python loop pays the interpreter's overhead on every single element: look up the type, unbox the number, do the maths, box the result. NumPy hands the whole array to compiled C in one call. The data sits side by side in memory, so the CPU can stream it and use SIMD instructions to process several numbers at once. Matrix multiply wins biggest because NumPy passes it to BLAS, a linear algebra library tuned over decades for exactly this job.

Results from one run on a Windows laptop with Python 3.13. Your numbers will differ, but the pattern holds. Raw timings are written to `results/results.json` when you run the benchmark.

## License

MIT.
