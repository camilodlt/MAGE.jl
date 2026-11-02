# ROI distribution and motion location validation

Julia 1.12.5. This change passed 12,683 assertions: 2,940 new distribution /
motion ROI checks, 284 earlier ROI checks, and 9,459 existing object-attention
checks covering locators, descriptors and zoom.

Coverage includes 2D/3D sources, N0f8/N0f16/Float32/Float64 and binary pixels;
all-black/all-white, singleton and mixed masks; constant images; identical
frames; excluded changes; registered dispatch, inference and arity. Full 2D
ROIs are compared with existing whole-image methods. 3D coordinates and
selected distributions are checked against an independent reference.

## CPU 1 timings

Timing ran after correctness tests in the same process, pinned with
`taskset -c 1`, `JULIA_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`. The process
confirmed logical CPU 1 and one Julia thread. These are medians in microseconds
for N0f8 inputs, 100 samples, one evaluation per sample.

| Size | ROI | contrast_x | odd_x | rare_x | motion_x |
|:--|:--|--:|--:|--:|--:|
| (256, 256) | black | 19.68 | 18.33 | 18.35 | 43.79 |
| (256, 256) | white | 367.75 | 167.82 | 220.65 | 123.28 |
| (256, 256) | mixed | 580.44 | 575.23 | 580.89 | 307.32 |
| (64, 64, 32) | black | 40.37 | 36.54 | 36.40 | 135.35 |
| (64, 64, 32) | white | 808.28 | 429.89 | 531.39 | 318.71 |
| (64, 64, 32) | mixed | 1298.70 | 1284.68 | 1336.08 | 751.75 |

All **48** measured combinations (eight x/y functions × three masks × two
sizes) had **zero warmed heap allocations**; the benchmark asserts this.
Histograms use reusable task-local storage, so the first call can allocate.

Reproduce after reserving logical CPU 1:

```sh
taskset -c 1 env JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  julia --startup-file=no --project validation/roi_locate_benchmark.jl
```

[ROI semantics](../docs/src/image_scalar_contract.md#distribution-and-motion-location-details)
