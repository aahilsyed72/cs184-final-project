### Frame time, 1280x720, 1 spp, default camera, star sky + blackbody disk, adaptive step 0.02

Median of repeated runs after a warm-up. GPU times are wall clock for the whole frame (dispatch to completion, including the lookup-table build for the table mode). Error is against a CPU double-precision render with 10x smaller steps (step 0.002).

| method | frame time (ms) | speedup vs CPU 1 thread | speedup vs CPU 8 threads | vs GPU float | mean RK4 steps/ray | pixels differing | RMSE (8-bit) |
|---|---|---|---|---|---|---|---|
| CPU, 1 thread (double) | 7589.8 | 1.0x | 0.1x | - | 142 | 0.0055% | 0.185 |
| CPU, 8 threads OpenMP (double) | 1007.9 | 7.5x | 1.0x | - | 142 | 0.0055% | 0.185 |
| GPU, emulated double (df64) | 383.0 | 19.8x | 2.6x | 0.04x | 142 | 0.0056% | 0.206 |
| GPU, float | 15.0 | 504.3x | 67.0x | 1.00x | 142 | 0.0077% | 0.210 |
| GPU, float + wavefront compaction (best budget, 64) | 20.0 | 379.1x | 50.3x | 0.75x | 142 | 0.0077% | 0.210 |
| GPU, float + deflection lookup table (rebuilt every frame) | 14.7 | 518.1x | 68.8x | 1.03x | 0 (table) | 0.0209% | 1.195 |
| GPU, float + deflection lookup table (reused, same camera radius) | 3.6 | 2132.0x | 283.1x | 4.23x | 0 (table) | 0.0209% | 1.195 |

Reference render (CPU 8 threads, step 0.002): 10083 ms.

### Wavefront: steps per ray per pass

| budget | frame time (ms) | GPU kernel time (ms) | passes | vs plain GPU float |
|---|---|---|---|---|
| 8 | 33.3 | 23.2 | 44 | 0.45x |
| 16 | 26.5 | 22.1 | 23 | 0.57x |
| 32 | 32.8 | 39.6 | 12 | 0.46x |
| 64 | 20.0 | 17.4 | 7 | 0.75x |
| 128 | 23.1 | 20.5 | 4 | 0.65x |

### Adaptive vs. fixed steps (fixed 0.03 = adaptive's step size at the photon sphere)

| method | adaptive 0.02 (ms) | fixed 0.03 (ms) | fixed / adaptive | mean steps/ray adaptive -> fixed |
|---|---|---|---|---|
| CPU 8 threads | 1007.9 | 8743.1 | 8.7x | 142 -> 1344 |
| GPU float | 15.0 | 135.7 | 9.0x | 142 -> 1344 |
| GPU wavefront (budget 32) | 32.8 | 260.7 | 8.0x | 142 -> 1344 |

### Precision: float vs. emulated double on the GPU (adaptive steps)

| step | float (ms) | df64 (ms) | df64 / float | float: pixels differing | df64: pixels differing |
|---|---|---|---|---|---|
| 0.005 | 85.5 | 1703.6 | 19.9x | 0.0071% | 0.0005% |
| 0.01 | 29.2 | 766.1 | 26.3x | 0.0052% | 0.0015% |
| 0.02 | 15.0 | 383.0 | 25.4x | 0.0077% | 0.0056% |
| 0.05 | 11.1 | 191.2 | 17.3x | 0.0128% | 0.0104% |
| 0.1 | 7.3 | 170.2 | 23.4x | 0.0607% | 0.0596% |

### Lookup table size (launch angles x orbit-angle samples)

| table | build on CPU (ms) | frame time incl. build (ms) | GPU kernel (ms) | pixels differing | RMSE |
|---|---|---|---|---|---|
| 512x128 | 1.4 | 3.4 | 1.28 | 0.2568% | 3.072 |
| 1024x256 | 3.1 | 4.9 | 1.17 | 0.0789% | 1.749 |
| 2048x512 | 4.9 | 6.8 | 1.18 | 0.0307% | 1.330 |
| 4096x1024 | 11.1 | 14.7 | 0.69 | 0.0209% | 1.195 |
| 8192x2048 | 25.6 | 29.6 | 1.57 | 0.0113% | 0.494 |

### SIMD utilization of the plain GPU kernel (from per-pixel RK4 step counts)

Fraction of SIMD lanes doing useful work, if each 32-lane group waits for its slowest ray.

| pixels per SIMD group | utilization |
|---|---|
| 8x4 block (our 8x8 threadgroups) | 98.2% |
| 32x1 row segment | 96.2% |
| 32 random pixels (no locality) | 46.7% |

Steps per ray: mean 142, median 180, 99th percentile 360, max 584.
