# Binary ROI validation

Validated with Julia 1.12.5 on 2026-10-30. All 29,263 assertions passed across
the new ROI tests (284) and existing reduction, streaming mean, scalar dispatch /
inference, similarity, histogram-buffer and descriptor suites (28,979).

## CPU 1 benchmark

The process reported one Julia thread and logical CPU 1. Julia and BLAS used
one thread; timing ran after this task's correctness processes had finished.
Inputs use `N0f8`; mask density is the selected fraction. Medians below are in
microseconds (100 BenchmarkTools samples). The reference explicitly builds the
mask and selected-value copy before averaging.

| Size | Density | Copy mean | ROI mean | ROI median | ROI mode |
|:--|--:|--:|--:|--:|--:|
| (256, 256) | 0.01 | 37.39 | 14.48 | 29.77 | 29.49 |
| (256, 256) | 0.5 | 252.02 | 197.80 | 241.82 | 236.66 |
| (256, 256) | 1.0 | 94.00 | 67.41 | 46.99 | 46.63 |
| (64, 64, 32) | 0.01 | 71.41 | 30.77 | 59.65 | 58.16 |
| (64, 64, 32) | 0.5 | 517.71 | 460.40 | 507.16 | 500.52 |
| (64, 64, 32) | 1.0 | 201.72 | 142.08 | 95.87 | 95.81 |

ROI mean was 1.12–2.58× faster than this copy-based reference.
Every measured ROI mean, std, median, mode, centroid and IoU call used **zero
warmed heap allocations** at all six size/density combinations. First calls
can allocate reusable scratch. These are measurements on this machine, not CI
timing thresholds.

Reproduce in a prepared Julia environment, reserving logical CPU 1:

```sh
taskset -c 1 env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  julia --startup-file=no --project validation/binary_roi_benchmark.jl
```

[ROI contracts and further candidates](../docs/src/image_scalar_contract.md#same-size-binary-roi-overloads)
