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

_(Filled in after Saturday's long block — chart goes here.)_

## License

MIT.
