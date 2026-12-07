# CS 184 Final Project — Schwarzschild Black Hole Renderer

A CPU (OpenMP) and GPU (Metal) ray tracer for a non-spinning (Schwarzschild) black hole. Every pixel's ray is integrated as a
null geodesic with RK4, so the black hole's shadow, the Einstein ring, and the lensed sky all come out
of the physics, not out of hand-placed effects.

| Checkerboard sky (shows the lensing) | Starfield |
|---|---|
| ![checker](renders/stage1_checker.png) | ![stars](renders/stage1_stars.png) |

| RK4 steps per pixel — adaptive step | RK4 steps per pixel — fixed step |
|---|---|
| ![adaptive](renders/heatmap_adaptive.png) | ![fixed](renders/heatmap_fixed.png) |

## Physics in one paragraph

Units are r_s = 1 (horizon at r = 1, photon sphere at r = 1.5). Each ray obeys
`d²x/dλ² = -1.5 h² x / |x|^5`, with `h = |x × v|` conserved. This pulls toward the center, so each ray
stays in a plane, and its orbit equation is exactly the Schwarzschild photon equation
`u'' + u = 1.5 u²` (u = 1/r). So it traces the true light paths in plain 3D Cartesian coordinates.
Steps shrink near the hole (`dλ = 0.02·r`). A ray ends when r < 1 (captured → black), when r > 50 and
moving outward (escaped → sample the sky), or after a step limit. The camera models an observer hovering
at its radius, which makes the shadow's size match Synge's formula
`sin α = (3√3/2 / r)·√(1 − 1/r)` to within a pixel.

## Build

Requires CMake ≥ 3.16, a C++17 compiler, and OpenMP.

```bash
# macOS (Apple clang needs Homebrew's OpenMP runtime)
brew install cmake libomp

# Linux: GCC ships with OpenMP; just have cmake installed

cmake -S . -B build
cmake --build build -j
```

## Usage

```bash
./build/blackhole --sky checker --spp 4 -o renders/checker.png      # lensing debug view
./build/blackhole --sky stars   --spp 4 -o renders/stars.png        # procedural starfield
./build/blackhole --sky path/to/milkyway.jpg --spp 4 -o renders/sky.png   # any equirectangular map (png/jpg/hdr)

# step-count heatmap + timing row in a CSV
./build/blackhole --sky checker --heatmap renders/heat.png --csv results/timing.csv

# fixed step instead of adaptive, single thread
./build/blackhole --fixed 0.03 --threads 1 -o renders/fixed.png
```

Main options (`--help` lists them all):

The thin disk now uses approximate blackbody coloring by default. Use
`--disk none` for the original Stage 1 scene (no disk; used by `scripts/bench.sh`),
`--disk stripes` for the diagnostic orange bands or `--disk blackbody` for
temperature-based shading. The temperature profile peaks at 6500 K just
outside the inner edge (r = 49/12), with relative brightness scaled by T^4.
This is an appearance approximation; redshift and Doppler effects are not included.

| option | meaning | default |
|---|---|---|
| `--pos x,y,z` / `--lookat x,y,z` / `--up x,y,z` | camera (world is z-up) | `0,-20,2` / origin / `0,0,1` |
| `--inclination deg` | angle from +z: 0 face-on, 90 edge-on | off |
| `--fov deg`, `--res WxH` | vertical FOV, resolution | 40, 1280x720 |
| `--spp n` | samples per pixel (antialiasing) | 1 |
| `--sky S` | `stars`, `checker`, or an image path | `stars` |
| `--step k` / `--fixed dl` | adaptive `dλ = k·r`, or a fixed `dλ` | adaptive 0.02 |
| `--rmax R`, `--maxsteps N` | escape radius, step limit | 50, 20000 |
| `--threads N` | OpenMP threads (1 = single-threaded) | all cores |
| `--heatmap f.png`, `--heat-range lo,hi` | per-pixel step-count heatmap | off |
| `--csv f.csv` | append render time / step stats | off |
| `--flatcam` | turn off the hovering-observer camera correction | off |

### Disk viewing angles

`--inclination` keeps the camera's distance from the origin (from `--pos`,
or about 20.1 by default), puts it in the negative-y half-plane, and aims it
at the origin with z-up. It overrides the orientation from `--pos`, `--lookat`,
and `--up` regardless of argument order. Omit it to keep the original camera.
Exactly 90 degrees is a degenerate view for a zero-thickness disk; use 80
degrees for the nearly edge-on result.

Run these commands to produce the four Person 2 images:

```bash
./build/blackhole --sky stars --disk stripes --inclination 30 --res 1280x720 --spp 4 -o renders/disk_stripes_30.png
./build/blackhole --sky stars --disk stripes --inclination 80 --res 1280x720 --spp 4 -o renders/disk_stripes_80.png
./build/blackhole --sky stars --disk blackbody --inclination 30 --res 1280x720 --spp 4 -o renders/disk_blackbody_30.png
./build/blackhole --sky stars --disk blackbody --inclination 80 --res 1280x720 --spp 4 -o renders/disk_blackbody_80.png
```

## Benchmarks

```bash
scripts/bench.sh    # ~8 min: {640x360, 1280x720} x {adaptive, fixed} x {1,4,8 threads}, plus accuracy sweep
```

Writes `results/timing.csv`, `results/accuracy.csv`, and `results/bench_summary.md`. On an Apple M3
(4 performance + 4 efficiency cores) at 1280x720:

| step mode | 1 thread | 8 threads | steps / ray |
|---|---|---|---|
| adaptive 0.02 | 7.7 s | 1.48 s | 230 |
| fixed 0.03 | 70.4 s | 15.2 s | 2224 |

Both give the same image; adaptive needs ~10x fewer steps. See [NOTES.md](NOTES.md) for the full tables
and analysis.

## GPU (Metal, macOS)

Add `--gpu MODE` to any command. It supports every option above (disk modes, `--redshift`,
`--doppler`, `--disk-hit`, skies, `--spp`, `--inclination`) and writes the same outputs.

```bash
./build/blackhole --gpu mega --inclination 80 --redshift --doppler --spp 4 -o renders/gpu.png
./build/blackhole --gpu lut  --repeat 10                 # median frame time of 10 runs
scripts/bench_gpu.sh                                     # ~5 min: all modes + accuracy sweeps
```

| mode | what it does | 1280x720 frame (M3) |
|---|---|---|
| `mega` | one float thread per pixel, the direct port (use this) | 15 ms (67× CPU 8 threads) |
| `df64` | emulated double (Apple GPUs have no FP64) | 383 ms |
| `wave` | bounded passes + compaction of live rays (`--wave-budget N`) | 20 ms |
| `lut` | precomputed deflection table, no per-pixel integration (`--lut-size N,M`) | 15 ms rebuilt, 3.6 ms reused |

Results and analysis: [NOTES.md](NOTES.md) ("GPU port and GPU optimization") and
`results/gpu/summary.md`.

## Layout

```
src/geodesic.h        RK4 null-geodesic integrator (adaptive or fixed step)
src/main.cpp          camera, command-line options, OpenMP render loop, PNG/CSV output
src/sky.h             equirectangular sky, procedural starfield, checkerboard
src/heatmap.h         step-count heatmap with legend (log-scale inferno, built-in bitmap font)
src/colormap.h        inferno colormap table
src/vec3.h            small vector type (double, or float with -DBH_FLOAT=ON)
src/disk.h            thin disk: hit tests (linear / bisection), blackbody, redshift, Doppler
src/lut.h             deflection lookup table for --gpu lut (built on the CPU)
src/gpu/              Metal backend: kernels.metal, host code (gpu_metal.mm), shared params
scripts/              benchmark + summary scripts (bench.sh for CPU, bench_gpu.sh for GPU)
renders/, results/    output images and benchmark data
third_party/          stb_image, stb_image_write (public domain / MIT, by Sean Barrett)
NOTES.md              development log: what was built, problems hit, measurements
```

## Status

- [x] Stage 1 — shadow, Einstein ring, lensed starfield / checkerboard
- [x] Step-count heatmaps, timing CSV, adaptive vs fixed step comparison
- [x] Stage 2 — thin accretion disk (r = 3–15) with multiple plane crossings, blackbody color
- [x] Stage 3 — critical impact parameter check (vs 3√3/2 ≈ 2.598) across step sizes
- [x] Integrator comparison (Euler, RK4, RK45, leapfrog), angular-momentum drift, float vs. double
- [x] Gravitational redshift, Doppler beaming, bisection disk hits
- [x] GPU port (Metal) and GPU optimizations: emulated double, wavefront compaction, deflection lookup table
- [x] Final renders, flythrough video, final webpage
- [ ] Presentation

## Disk-hit accuracy

Use `--disk-hit linear` (the default) or `--disk-hit bisection` to choose how
we find disk crossings. Bisection tries shorter RK4 steps from the start of
the crossing step, up to 24 times, until it gets close to z = 0. It also uses
the refined tangent for Doppler shading. Crossings outside the ring still
let the ray continue.

```bash
./build/blackhole --sky stars --disk blackbody --inclination 80 --disk-hit bisection --redshift --doppler --spp 4 -o renders/bisection_80.png
```

The comparison script below **creates renders** at 30 and 80 degrees, using
one sample per pixel and one CPU thread. It needs the packages in
`analysis/requirements.txt` and a built `build/blackhole` executable.

```bash
python3 analysis/compare_disk_hits.py
```

It compares linear and bisection at step scale 0.02 to a bisection reference
at 0.001, then checks that reference against 0.0005. Three runs per case give
median render times. Outputs go to `results/disk_hits/`:

- `summary.csv`: mean/max hit-position error (in horizon-radius units),
  outcome disagreements, step-limit counts, timing per ray, extra RK4 steps,
  and total force evaluations per ray (four per RK4 step).
- Render PNGs and absolute difference images amplified by 20, using the same
  scale. Image errors use saved 8-bit sRGB images, not radiance.
- Per-ray hit CSVs and timing logs. `--hits file.csv` requires `--spp 1`.

Position errors only include rays that hit the disk in both versions. Check
outcome disagreements separately, and make sure reference vs. tighter-reference
errors are small before drawing conclusions. Large position differences can
also mean a ray selected a different disk crossing. Refinement cannot fix errors
already accumulated earlier along the ray, or crossings missed by the endpoint
sign check. The original step heatmaps count tracing steps only; extra disk-hit
RK4 work is reported separately in the terminal and hit CSVs.

Run the small numerical check without rendering:

```bash
c++ -std=c++17 -Isrc tests/disk_hit_test.cpp -o /tmp/disk_hit_test
/tmp/disk_hit_test
```

### Camera flythrough

Run `python3 scripts/render_flythrough.py` after building the renderer. This makes
`renders/flythrough/flythrough.mp4`: a 6-second, 24 fps camera move at 960x540,
with 4 samples per pixel, procedural stars, redshift, Doppler, and bisection disk hits.
The camera moves around the hole while getting closer and lowering toward the disk.
It always looks at the origin. This is a sequence of stationary-camera renders,
not a simulation of a freely falling observer.

The script also saves the camera positions and renderer log. To make another take,
choose a new folder, for example:

```bash
python3 scripts/render_flythrough.py --output renders/flythrough_720p --res 1280x720
```

The individual frames are ignored by Git. Keep the MP4 for the website/video.
