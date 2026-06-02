# Image Pipeline

This project is an image-processing benchmark pipeline that compares multiple Python backends and an Apple Silicon NEON-accelerated C++ backend.

## Project structure

- `generate_img.py` — generates 20 sample `512×512` test images in `images/`
- `benchmark.py` — runs the benchmark across multiple backends and saves a chart to `outputs/benchmark_phase1.png`
- `pipeline/` — Python backends and shared pipeline helpers
- `neon/` — NEON C++ backend, shared library build, and C++ tests
- `venv/` — Python virtual environment used for dependencies

## Benchmark results

The benchmark was run with 20 generated images on a 10-core machine.

| Backend | Time | Speedup vs serial |
|---|---|---|
| Serial (NumPy baseline) | 0.346s | baseline |
| `mp.Pool` (10 workers) | 0.547s | 0.63× |
| `mp.Pool` (5 workers) | 0.476s | 0.73× |
| ProcessPoolExecutor + `as_completed` | 0.613s | 0.57× |
| Mixed (thread load + process compute) | 0.570s | 0.61× |
| Full async pipeline | 0.633s | 0.55× |

## Notes

- The benchmark chart is saved to `outputs/benchmark_phase1.png`
- The NEON C++ backend was rebuilt and verified with `neon/make test`

## How to run

1. Build the NEON library:
   ```bash
   cd neon
   make test
   ```

2. Generate images:
   ```bash
   ../venv/bin/python ../generate_img.py
   ```

3. Run the benchmark:
   ```bash
   ../venv/bin/python ../benchmark.py
   ```

## Dependencies

- Python 3.9
- `numpy`
- `pillow`
- `matplotlib`
- Apple Silicon compiler toolchain for NEON build
