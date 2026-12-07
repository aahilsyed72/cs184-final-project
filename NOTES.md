# Black Hole Renderer — Development Notes

Schwarzschild (non-spinning) black hole, units r_s = 1. C++17 / CMake / OpenMP, PNG via stb_image_write.

Build:
```
cmake -S . -B build && cmake --build build -j
./build/blackhole --help
```

Machine: Apple Silicon (arm64), 8 cores, Apple clang 15 + Homebrew libomp.

---

## Stage 1 — Shadow + lensed starfield

### What was implemented
- `src/geodesic.h` — ray integrator.
  - Equation of motion: `d²x/dλ² = -1.5 h² x / |x|^5`, with `h = |x × v|` computed once per ray.
    This is a central force, so motion stays in a plane and h is conserved. Its Binet orbit
    equation is `u'' + u = 1.5 u²` (u = 1/r), the Schwarzschild photon orbit equation. So it
    traces the correct light paths, just with a non-affine parameter λ.
  - Classic RK4 on the first-order system (x' = v, v' = a(x)).
  - Adaptive step `dλ = 0.02 · r`, clamped to [1e-4, 1]. Steps are small near the hole and large far away.
  - Termination: `r < 1` → captured; `r > 50` *and* moving outward → escaped; 20000 steps → give up (black).
  - Generic `on_step(prev, cur)` callback for detecting disk crossings in Stage 2.
- `src/sky.h` — equirectangular sky lookup (bilinear, wraps in longitude), procedural starfield,
  and a 10° checkerboard with a red equator and green longitude-0/180 lines for debugging.
- `src/main.cpp` — pinhole camera (`--pos --lookat --up --fov --res`), stratified supersampling (`--spp`),
  OpenMP over rows with `schedule(dynamic)`, linear → sRGB output.
- Star maps load through `stbi_loadf`, which returns linear floats. It removes gamma from PNG/JPG and leaves .hdr as is.

### Problems hit and fixes
1. **Shadow ~3% too large.** The first render's shadow was 260 px across at r = 20; theory says 252.5 px.
   The camera launched rays in *coordinate* directions. A real observer hovering at radius r measures
   angles in their local frame, where radial lengths are stretched by 1/√(1−1/r). So
   tan α_coord = tan α_local / √(1−1/r).
   Substituting into the orbit invariant (u')² + u² − u³ = 1/b² gives b = r·sin α_local / √(1−1/r),
   which is Synge's shadow formula.
   **Fix:** scale the radial component of each launch direction by √(1−1/r) (`Camera::ray_dir`).
   `--flatcam` turns the correction off for comparison.

   | camera r | predicted diameter | flat camera | corrected camera |
   |---|---|---|---|
   | 20 | 252.5 px | 260 px | 252 px |
   | 8  | 630.8 px | 674 px | 630 px |

   (1280x720, 40° vertical FOV, camera in the equatorial plane looking at the hole.)
2. Small LSP errors in the editor before the first CMake configure. These came from the language
   server parsing the headers as pre-C++11 without a compile database. `CMAKE_EXPORT_COMPILE_COMMANDS`
   fixes it; there was no real compile error.
3. Apple clang has no OpenMP runtime → installed `libomp` with Homebrew, set `OpenMP_ROOT` in CMake.

### Known approximations
- Escaped rays are colored by their direction at r = 50, not the true asymptotic direction. The
  bending left after r = 50 is of order r_s/r ≈ 0.02 rad (about 1°) at most, and smooth across the image. Raise it with `--rmax 200` if needed.

- **Why stars near the Einstein ring look like streaks but stars by the shadow look like normal dots.**
  Both are lensing, in opposite directions. Near the Einstein ring, images are stretched along the ring
  and barely changed toward the center, so stars become arcs. Just outside the shadow, rays skim the
  photon sphere and swing ≥180°, so the whole sky (including behind the camera) is squeezed into a thin
  band. Stars there shrink to sub-pixel dots, which look like a normal dense starfield.
  The placeholder starfield adds to the streaking: each star is one pixel in the 4096x2048 sky image
  (0.09°), about 3 screen pixels at FOV 40°, so any stretching is easy to see.

### Renders
| file | command | time (8 threads) |
|---|---|---|
| `renders/stage1_checker.png` | `--sky checker --spp 4` | 5.5 s |
| `renders/stage1_stars.png`   | `--sky stars --spp 4`   | 6.5 s |

Default camera: pos (0,−20,2), look-at origin, FOV 40°, 1280x720. 5.4% of rays are captured; none hit the step limit.

---

## Instrumentation — step counts, heatmaps, timing, fixed vs adaptive steps

### What was implemented
- **Fixed-step mode** (`--fixed dl`): `TraceParams::adaptive = false` makes `trace_ray` use a constant
  `dλ = dl` instead of `0.02·r`. The default comparison uses `--fixed 0.03`, which equals the adaptive
  step at the photon sphere (0.02 × 1.5), so both modes resolve the hardest region equally well.
- **Per-pixel step counting:** `trace_ray` already reported steps taken. The render loop now saves the
  average steps per sample for every pixel (`steps_px`) and adds them into `total_steps` with an OpenMP
  `reduction(+:...)`, so threads don't share a counter.
- **Heatmap** (`--heatmap file.png`, `--heat-range lo,hi`): `src/heatmap.h` maps step counts on a
  **log scale** through matplotlib's *inferno* colormap (`src/colormap.h`, 33 sampled entries,
  interpolated) and adds a legend strip: color bar, 1-2-5 ticks per decade, labels, and the step mode.
  Text uses a built-in 5x7 bitmap font, so no font library is needed. Log scale, because counts range
  from ~150 (empty sky) to 20000 (rays stuck orbiting) — on a linear scale everything except the
  photon ring would be one color.
- **CSV timing** (`--csv file.csv`): appends one row per render with resolution, spp, threads, step mode,
  render time, total steps, steps/s, mean steps/ray, max steps in a pixel, captured %, and max-step rays.
  The timer covers only the ray-tracing loop (not sky creation or PNG writing).
- `scripts/bench.sh` runs {640x360, 1280x720} × {adaptive 0.02, fixed 0.03} × {1, 4, 8 threads}, 3 repeats
  each, into `results/timing.csv`. It then renders both heatmaps on the same color range and runs an
  accuracy sweep. `scripts/summarize_bench.py` takes medians and writes `results/bench_summary.md`.

### Results (Apple M3: 4 performance + 4 efficiency cores)

#### Render timing (median of repeats, 1 spp, checker sky, camera at r = 20)

| resolution | step mode | threads | render time (s) | speedup vs 1 thread | total RK4 steps | mean steps/ray | steps/s |
|---|---|---|---|---|---|---|---|
| 640x360 | adaptive 0.02 | 1 | 1.704 | 1.00x | 52,895,924 | 230 | 3.1e+07 |
| 640x360 | adaptive 0.02 | 4 | 0.477 | 3.57x | 52,895,924 | 230 | 1.11e+08 |
| 640x360 | adaptive 0.02 | 8 | 0.314 | 5.42x | 52,895,924 | 230 | 1.68e+08 |
| 640x360 | fixed 0.03 | 1 | 16.415 | 1.00x | 512,400,312 | 2224 | 3.12e+07 |
| 640x360 | fixed 0.03 | 4 | 4.408 | 3.72x | 512,400,312 | 2224 | 1.16e+08 |
| 640x360 | fixed 0.03 | 8 | 2.861 | 5.74x | 512,400,312 | 2224 | 1.79e+08 |
| 1280x720 | adaptive 0.02 | 1 | 7.713 | 1.00x | 211,571,772 | 230 | 2.74e+07 |
| 1280x720 | adaptive 0.02 | 4 | 2.170 | 3.55x | 211,571,772 | 230 | 9.75e+07 |
| 1280x720 | adaptive 0.02 | 8 | 1.484 | 5.20x | 211,571,772 | 230 | 1.43e+08 |
| 1280x720 | fixed 0.03 | 1 | 70.411 | 1.00x | 2,049,486,832 | 2224 | 2.91e+07 |
| 1280x720 | fixed 0.03 | 4 | 20.383 | 3.45x | 2,049,486,832 | 2224 | 1.01e+08 |
| 1280x720 | fixed 0.03 | 8 | 15.169 | 4.64x | 2,049,486,832 | 2224 | 1.35e+08 |

#### Accuracy vs. cost (640x360, vs. adaptive step 0.002 reference)

| step mode | mean steps/ray | render time (s) | captured % | pixels differing from reference |
|---|---|---|---|---|
| adaptive 0.002 (reference) | 2288 | 4.247 | 5.375 | 0.000% |
| adaptive 0.01 | 458 | 0.768 | 5.375 | 0.002% |
| adaptive 0.02 | 230 | 0.387 | 5.375 | 0.001% |
| adaptive 0.05 | 103 | 0.170 | 5.375 | 0.001% |
| adaptive 0.1 | 74 | 0.143 | 5.375 | 0.004% |
| fixed 0.03 | 2224 | 3.543 | 5.375 | 0.000% |
| fixed 0.1 | 668 | 1.004 | 5.375 | 0.001% |
| fixed 0.3 | 223 | 0.343 | 5.375 | 0.012% |
| fixed 1 | 67 | 0.106 | 4.823 | 1.123% |

Heatmaps (1280x720, same 100–20000 color range): `renders/heatmap_adaptive.png`, `renders/heatmap_fixed.png`.

### Observations
- **OpenMP scaling:** ~3.5–3.7x on 4 threads, ~5.2–5.7x on 8. The 4→8 gain is smaller because threads
  5–8 run on the M3's slower efficiency cores. The longest runs (70 s single-thread at 1280x720 fixed)
  scaled worst (4.6x on 8). I suspect thermal throttling during those long runs, but I didn't measure it.
- **Raw speed is identical** in both modes (~3e7 steps/s single-thread, ~33 ns per RK4 step = 4 force
  evaluations). All of the time difference comes from step *count*.
- **Fixed 0.03 vs adaptive 0.02:** same image (both match the reference to ≤0.001% of pixels), but fixed
  takes **9.7x more steps and time**. It uses the tiny photon-sphere step all the way out to r = 50.
  The adaptive heatmap shows work concentrated in a thin ring at the shadow edge (rays that skim
  r = 1.5); the fixed heatmap is ~2200 steps almost everywhere.
- **Fair comparison at equal cost:** fixed 0.3 uses about as many steps as adaptive 0.02 (223 vs 230)
  and is still nearly correct (0.012% of pixels wrong vs 0.001%) — 10x more errors, but both are small,
  because RK4 is 4th order and in this scene the camera is only at r = 20. Fixed steps fail quickly once
  they get too coarse: at `--fixed 1` the shadow shrinks (4.82% captured vs 5.375%) and 1.1% of pixels
  are wrong. The likely cause is that a step of 1 is as big as the horizon radius, so near-grazing
  rays can step past the r < 1 test or drift off their true path (not checked ray by ray). Adaptive steps stay correct even at 0.1 (74 steps/ray).
  Adaptive should pull further ahead for distant cameras, where fixed steps waste even more work
  crossing empty space (not measured).
- Caveat: the "pixels differing" metric uses the checker sky at 640x360, so it under-counts errors in
  the very thin photon ring. The Stage 3 critical-impact-parameter test is a sharper accuracy check.

### Problems hit
- The accuracy summary first crashed: the renderer writes step 1.0 as `1` (`%g`), but the script saved
  `fixed_1.0.png`. Fixed by using `1` in `bench.sh`.

---

## Stage 2 — Accretion disk (Ronald Aung)

### Adding the disk

Added `src/disk.h` for the disk intersections and colors, then connected it to the ray loop in
`main.cpp`. The disk is a flat ring at `z = 0`, from radius 3 to 15. These distances use the same
units as the rest of the renderer, where the horizon radius is 1.

After each RK4 step, we check whether the ray went from above the disk's plane to below it, or
the other way around. If it did, we use a straight line between the two positions to estimate
where it crossed. We then check whether that point is between the disk's inner and outer edges.
Crossing the plane through the central hole or outside radius 15 doesn't count as a hit, so the
ray keeps going and can hit the disk on a later crossing. The disk is opaque, so the first valid
hit stops the ray and supplies its color.

Started with alternating orange stripes, each one radius unit wide. This made it easier to see
how the curved rays distort the disk before adding the temperature colors. The stripes are still
available with `--disk stripes`.

### Temperature and color

The blackbody mode uses this temperature profile:

`T(r) ∝ r^(-3/4) * (1 - sqrt(3/r))^(1/4)`

The temperature is zero right at the inner edge, peaks a little farther out at about radius 4.08,
and then drops toward the outer edge. We set the peak to 6500 K to get visible warm-to-white colors.
The temperature-to-RGB conversion uses Tanner Helland's approximation, and the color is converted
to linear RGB before averaging pixel samples. Brightness is scaled by `(T / T_peak)^4`, so the
outer disk is dimmer. This is a simple color model, not a full spectral calculation.

`--disk blackbody` selects this mode and is now the default. Both modes use the same disk and
ray paths; only the shading changes.

### Viewing angles and results

Added `--inclination` to change the viewing angle while keeping the camera the same distance
from the black hole. The angle is measured from the vertical axis: 0 degrees looks straight down
at the disk, and 90 degrees is directly side-on. The camera points at the center.

The four renders are 1280x720:

| Striped disk, 30 degrees | Striped disk, 80 degrees |
|---|---|
| ![Striped disk at 30 degrees](renders/disk_stripes_30.png) | ![Striped disk at 80 degrees](renders/disk_stripes_80.png) |

| Blackbody disk, 30 degrees | Blackbody disk, 80 degrees |
|---|---|
| ![Blackbody disk at 30 degrees](renders/disk_blackbody_30.png) | ![Blackbody disk at 80 degrees](renders/disk_blackbody_80.png) |

At 30 degrees, we see more of the disk's surface and the stripes look like rings around the
shadow. At 80 degrees, the front of the disk crosses in front of the shadow, while the far side
appears as an arch above it. The disk itself is still flat; the curved light paths cause that shape.
The blackbody versions have a bright white inner region that fades into brown farther out.
The disk extends past the image edges with the current camera distance and field of view.

### Things to watch out for

- Stopping on a disk hit used to skip the loop's final step-count increment. That was corrected
  so disk-hit rays include their last RK4 step in the heatmaps and statistics. Disk hits also
  have their own counter instead of being counted as rays that ran out of steps.
- The intersection is estimated with a straight segment between RK4 steps. We haven't measured
  its error against a more accurate intersection method yet.
- The disk has no thickness. Rays that lie entirely in its plane don't have a unique crossing,
  so an exactly side-on view is a special case. The 80-degree view avoids that.
- Redshift and Doppler brightening aren't included yet. These renders only use the radial
  temperature profile for disk color and brightness.

The code builds, and numerical checks passed for disk crossings, the temperature peak, valid
color values, and camera angles. The images were also checked visually; that doesn't replace
an accuracy comparison against a reference.

---

## Person 4 — star map render (steps 2–3)

Rendered the existing `assets/starmap_2020_4k_gal.jpg` sky at 1280x720 with
four samples per pixel and the disk disabled. Compared camera positions
`(0,-20,2)`, `(-20,0,2)`, and `(-20,0,8)` at the default 40-degree vertical
field of view. The `(-20,0,2)` view produced the clearest bright lensing ring;
increasing its field of view to 55 degrees kept the complete ring in frame.
Saved this selection as `images/shadow_stars.png`, already referenced by the
Preliminary Results section in `index.html`.

Reproduce from the repository root:

```bash
cmake -S . -B build
cmake --build build -j
./build/blackhole --sky assets/starmap_2020_4k_gal.jpg --disk none --pos -20,0,2 --fov 55 --res 1280x720 --spp 4 --threads 8 -o images/shadow_stars.png
```

The build succeeded and all four candidate renders were visually inspected.
The selected render traced 3,686,400 rays: 96,968 captured, 3,589,432 escaped,
zero disk hits, and zero rays reaching the step limit. The bright band is the
lensed sky; disk shading was disabled explicitly because it is enabled by default.

---

## Integrator accuracy — Euler vs. RK4 vs. adaptive RK45

Code: `analysis/integrators.py` (Python/NumPy, separate from the C++ renderer). To reproduce:

```
python3 -m venv analysis/.venv
analysis/.venv/bin/pip install -r analysis/requirements.txt
analysis/.venv/bin/python analysis/integrators.py
```

It writes `images/integrator_error.png`, `analysis/results/convergence.csv` and
`analysis/results/critical_b.md`. It runs in a few seconds.

### Setup

- The test problem is the photon orbit in its orbital plane, with u = 1/r and r_s = 1:
  `u'' = -u + 1.5 u^2`, where ' is d/dphi. Rays start at u = 0, u' = 1/b. A ray escapes when u
  returns to 0, and the deflection angle is phi_exit - pi. It is captured if u reaches 1
  (the horizon), or counted as captured if it is still bound after phi = 200.
- **Ground truth.** Uses the exact integral `phi_total = 2 ∫_0^u0 du / sqrt(1/b^2 - u^2 + u^3)`,
  where u0 is the turning point. Factoring the cubic and substituting u = u0 - s^2 removes the
  square-root singularity, and scipy `quad` then evaluates it. As an independent check it is
  compared with scipy's DOP853 (rtol 1e-13). The two agree to 1e-14 for b ≥ 3.5, 2e-13 at
  b = 2.65 and 4e-12 at b = 2.6, so errors below about 1e-12 don't mean much for the rays
  closest to critical.
- **Integrators, written by hand:** forward Euler (1 eval per step), classic RK4 with a fixed
  step (4 evals per step), and Dormand–Prince RK45. RK45 has embedded error control, reuses the
  last stage for the next step (6 evals per step) and limits steps to 0.5. Its tolerance is mixed
  absolute/relative: `tol * (1 + |y|)`. Every call to the right-hand side is counted, including
  rejected RK45 steps.
- **Exit angle.** When a step ends with u < 0, the exact crossing is found with 3 Newton
  iterations on the size of that last step, each using the method's own step function. This keeps
  the exit angle as accurate as the method itself. Interpolating linearly would cap RK4 at O(h^2).
  These evaluations are counted too.

### Error vs. cost

![Deflection error vs. function evaluations](images/integrator_error.png)

Fitted slopes of log(error) vs. log(evals), and cost to reach 1e-6 rad:

| b | Euler slope | RK4 slope | RK45 slope | RK4 evals for 1e-6 | RK45 evals for 1e-6 |
|---|---|---|---|---|---|
| 20   | -1.1 | -4.3 | -7.2 | 171  | 99  |
| 2.65 | -1.1 | -4.2 | -6.4 | 486  | 256 |
| 2.6  | -1.1 | -4.2 | -6.4 | 1656 | 541 |

- Euler and RK4 converge at their expected orders, 1 and 4. RK45 falls off faster than order 5
  in this range. Its error per step is 5th order, and tightening the tolerance also puts the
  steps where they are needed, so the slope is steep until the ground-truth floor is reached.
- Euler never reaches 1e-6 within 3×10^5 evaluations. Extrapolating at b = 2.65 gives about
  10^8 evaluations.
- Near the critical b the deflection grows (6.8 rad at b = 2.6), and every method needs more
  evaluations for the same error. RK45's advantage over RK4 grows from 1.7× at b = 20 to 3.1× at
  b = 2.6, because it can take small steps only near the photon sphere. This is the same effect as
  the renderer's adaptive steps concentrating work in the photon ring.
- Coarse Euler wrongly *captures* rays at b = 2.65 and 2.6 (the x marks on the plot). Euler adds
  energy to oscillatory solutions, so u overshoots, the ray dips closer than it should and falls
  in.

### Critical impact parameter

For each method and setting, the smallest escaping b was found by bisection on [2, 3.5],
36 iterations (bracket about 2e-11). Exact value: 3√3/2 = 2.5980762114.

| Method | Setting | Smallest escaping b | Error |
|---|---|---|---|
| Euler | h = 0.1 | 2.6785185440 | +8.0e-2 |
| Euler | h = 0.01 | 2.6058011596 | +7.7e-3 |
| Euler | h = 0.001 | 2.5988455203 | +7.7e-4 |
| RK4 | h = 0.5 | 2.5975271825 | -5.5e-4 |
| RK4 | h = 0.1 | 2.5980755755 | -6.4e-7 |
| RK4 | h = 0.01 | 2.5980762113 | -4.3e-11 |
| RK45 | tol 1e-3 | 2.5980407958 | -3.5e-5 |
| RK45 | tol 1e-6 | 2.5980730379 | -3.2e-6 |
| RK45 | tol 1e-9 | 2.5980762098 | -1.5e-9 |

- Euler's error shrinks 10× for each 10× smaller step (first order), and it is always biased
  high: the shadow comes out too big. RK4's error shrinks by about 10^4 per 10× smaller step.
- RK4 and RK45 err slightly low: they let a few rays that should be captured escape.
- The shadow edge is the most sensitive part of the image, and even RK45 at tol 1e-3 places it
  within 4e-5 of the right b. In the renderer (camera at r = 20, 40° vertical FOV, 720 rows),
  one pixel is about 0.001 rad, or Δb ≈ 0.02. Integrator error at the shadow edge is therefore
  hundreds of times smaller than a pixel for RK4 or RK45, while coarse Euler (h = 0.1, error 0.08)
  would be off by about 4 pixels.

### Caveats

- This is the planar 1D problem in φ. The renderer integrates 3D Cartesian positions in a
  different parameter, with steps of 0.02 r, so the step sizes here don't map directly to the
  renderer's.
- Leapfrog/symplectic integrators and drift in the conserved angular momentum are not done yet.
  They are planned for Week 3.


---

## Final disk results — Ronald Aung

For the milestone, I added the disk, striped and blackbody shading, and the camera angle
option. For the final part, I added gravitational redshift, Doppler beaming, and a more
accurate way to find where a ray hits the disk.

### Redshift and Doppler

Redshift changes the temperature the camera sees based on where the light was emitted
and where the camera is. With the horizon radius set to 1, the factor is
`sqrt((1 - 1/r_hit) / (1 - 1/r_camera))`. In these views the camera is farther out than
the disk, so the disk looks dimmer and warmer with `--redshift` on.

For `--doppler`, the disk material moves in circular orbits, counterclockwise when viewed
from above. Its speed, measured locally with light speed set to 1, is
`1 / sqrt(2 * (r - 1))`. I use the photon direction at the hit, converted to the local
frame, and calculate `D = 1 / (gamma * (1 - dot(velocity, photon_direction)))`.
One detail that matters is flipping the ray direction: we trace from the camera into
the scene, but the light travels the other way. The local conversion also adjusts the
radial part of the tangent before normalizing it.

Both effects multiply the emitted temperature. The shifted temperature goes into the
RGB calculation and the existing `(T_observed / T_peak)^4` brightness scale. I don't
multiply by the fourth power of the shift again, since that would count the dimming or
brightening twice. Both flags are off by default and only affect blackbody shading.

### Effect comparisons

These are 1280x720 renders with four samples per pixel, the same star background, default
exposure, and linear disk hits. Within each angle, only the effect flags change.
The angle is measured from the disk's vertical axis, so 80 degrees is almost side-on.

| Effect | 30 degrees | 80 degrees |
|---|---|---|
| Neither effect | ![Neither effect, 30 degrees](renders/no_effects_30.png) | ![Neither effect, 80 degrees](renders/no_effects_80.png) |
| Redshift only | ![Redshift only, 30 degrees](renders/redshift_30.png) | ![Redshift only, 80 degrees](renders/redshift_80.png) |
| Doppler only | ![Doppler only, 30 degrees](renders/doppler_30.png) | ![Doppler only, 80 degrees](renders/doppler_80.png) |
| Both | ![Both, 30 degrees](renders/both_30.png) | ![Both, 80 degrees](renders/both_80.png) |

Redshift dims the inner region without changing the disk's shape. Doppler makes the left
side brighter and the right side dimmer in these views. With both on, the uneven brightness
is still there, but the bright patch is smaller than with Doppler alone. The brightest
parts clip to white, so some color differences are hidden at this exposure. These are
visual comparisons, not a numerical ranking of which effect matters most.

### Finding the disk hit more accurately

The original method joins two ray positions with a straight line and finds where that
line crosses z = 0. The new `--disk-hit bisection` mode checks the curved path instead.
It starts from the previous ray state and takes a shorter RK4 step to the middle of the
interval. Depending on which side of the plane that point is on, it keeps one half and
tries again. It stops at `abs(z) < 1e-10` or after 24 trials. It uses the ray's original
conserved angular momentum throughout. A crossing outside radii 3 to 15 still lets the
ray continue. Linear remains the default.

I compared both methods using `analysis/compare_disk_hits.py`. The test uses 320x180,
one sample per pixel, one CPU thread, a checker sky, blackbody shading, and no redshift
or Doppler. Each case runs three times; the times below are medians of the tracing loop,
not file writing. Both methods use step scale 0.02. The reference uses bisection at 0.001,
with another run at 0.0005 to check that the reference has settled down.

Hit error means the distance between a method's hit position and the reference hit,
in horizon-radius units. It only includes rays that hit the disk in both versions.

| Angle | Method | Mean hit error | Max hit error | Render time | Extra RK4 steps/ray |
|---|---|---|---|---|---|
| 30° | linear | 5.063e-05 | 1.107e-04 | 0.1589 s | 0.00 |
| 30° | bisection | 1.584e-08 | 5.105e-05 | 0.1828 s | 24.07 |
| 80° | linear | 2.788e-05 | 2.193e-03 | 0.1601 s | 0.00 |
| 80° | bisection | 1.549e-07 | 2.198e-03 | 0.1821 s | 20.59 |

Bisection reduced the mean hit error by about 3,200x at 30 degrees and 180x at 80 degrees.
It added 15.0% and 13.7% to render time, or about 0.415 and 0.382 microseconds per ray.
The extra RK4 counts include every refined plane crossing, even ones outside the disk,
so the average can exceed 24 per ray. Total force evaluations per ray went from 458.72
to 555.00 at 30 degrees and 480.31 to 562.66 at 80 degrees.

There were no outcome disagreements and no rays hit the step limit. The mean difference
between the two references was 9.23e-11 at 30 degrees and 2.42e-10 at 80 degrees,
much smaller than the errors being measured. The reference is still a numerical estimate,
not an exact answer.

The bisection PNGs matched the reference PNGs exactly at this resolution and 8-bit color
precision. Linear's average absolute sRGB image errors were 7.67e-6 and 2.00e-6 on a
0-to-1 scale. That means the position improvement is much larger than the visible change.
At 80 degrees, the worst hit error did not improve: it changed from about 0.002193 to
0.002198. Refining the crossing can't fix errors already built up earlier along the ray.
We haven't isolated the cause of that worst-case ray.

Full data: [summary.csv](results/disk_hits/summary.csv). Difference images are absolute
RGB differences amplified 20x, using the same scale:

| Angle | Linear vs. reference | Bisection vs. reference |
|---|---|---|
| 30° | [Difference](results/disk_hits/30_linear_difference_20x.png) | [Difference](results/disk_hits/30_bisection_difference_20x.png) |
| 80° | [Difference](results/disk_hits/80_linear_difference_20x.png) | [Difference](results/disk_hits/80_bisection_difference_20x.png) |

### Checks and limitations

The small C++ test in `tests/disk_hit_test.cpp` checks a curved crossing against tiny RK4
steps, crossings in both directions, hits exactly at a step endpoint, and misses through
the central hole. Temporary checks also covered the redshift and Doppler factors and
unchanged shading when the flags are off. The code builds successfully.

The main lesson for me was that a more accurate hit doesn't always make a visibly different
pixel. Linear was already close in these images; bisection gave better position accuracy
at a measurable extra cost. The disk still has zero thickness, and the endpoint sign check
can miss crossings within a large step. The blackbody RGB colors are an approximation,
not a full spectral calculation. The camera is stationary and the disk uses circular
orbits. Changing the shading doesn't change the ray paths.
---

## Integrator accuracy, part 2 — leapfrog and float vs. double

### Leapfrog

Added a leapfrog (kick–drift–kick) step to `analysis/integrators.py`: half a velocity update
from the pull at the current position, a full position update with the new velocity, then
the second half velocity update from the pull at the new position. It costs 2 evaluations
per step (the second could be reused as the next step's first; not done here).

It is 2nd order, so it lands between Euler and RK4 on the error-vs-cost plot at every b.
Its critical-b error shrinks exactly 100× per 10× smaller step:

| Leapfrog step | Smallest escaping b | Error |
|---|---|---|
| h = 0.1 | 2.6002447072 | +2.2e-3 |
| h = 0.01 | 2.5980978623 | +2.2e-5 |
| h = 0.001 | 2.5980764279 | +2.2e-7 |

Like Euler it errs high (the shadow comes out slightly too big), but 37× less than Euler at
h = 0.1. For a single ray, which passes the hole once, RK4 is the better choice. Leapfrog's
selling point, that it doesn't drift over long orbits, matters less here because even rays
near the photon sphere only loop a few times.

### Drift in the conserved quantity

The orbit equation has a quantity that never changes along a true ray:
`E = w^2 + u^2 - u^3` (= 1/b^2), where w = du/dphi. It is the analogue of energy for this
equation. Each method was run on a b = 3 ray with the same step (h = 0.05; RK45 at tol 1e-6),
recording the relative error in E every step. In the planar u equation, angular momentum is
built in and can't drift, so E is the quantity to track. (In the 3D renderer, angular
momentum h is conserved by symmetry.)

Two runs: one real ray until it escapes, and a long run where the equation keeps going past
the exit for 600 rad. Past the exit, u goes negative, which isn't physical, but it is a
clean long-run test of each integrator.

![Drift in E](images/integrator_drift.png)

| Run | Method | Steps | Final drift | Max drift |
|---|---|---|---|---|
| One real ray | Euler | 100 | 9.0e-2 | 9.0e-2 |
| One real ray | Leapfrog | 97 | 5.2e-6 | 4.8e-4 |
| One real ray | RK4 | 97 | 6.4e-9 | 4.8e-8 |
| One real ray | RK45 | 12 | 1.4e-6 | 2.5e-6 |
| Long run | Euler | 271 (fell in) | 3.5e-1 | 3.6e-1 |
| Long run | Leapfrog | 12000 | 4.1e-4 | 7.5e-4 |
| Long run | RK4 | 12000 | 3.5e-6 | 3.5e-6 |
| Long run | RK45 | 1759 | 3.7e-4 | 3.7e-4 |

- **Euler** gains E steadily. In the long run it gains so much that the orbit gets pushed
  over the photon sphere and falls in after 271 steps. This is the same effect that makes
  Euler's shadow too big.
- **Leapfrog's** error oscillates but stays bounded: about the same after 12,000 steps as
  after 100. That is what being symplectic buys.
- **RK4** has a much smaller error at the same step, but it grows steadily (roughly linearly
  in the number of steps). Extrapolating, it would reach leapfrog's level after about 1.7
  million steps, far more than any of our rays take. **RK45** drifts too: error control keeps
  each step accurate, but doesn't stop the slow drift.
- Conclusion: for rendering, where each ray is short, RK4 is the right choice. Leapfrog would
  matter for long simulations (orbits that run for millions of steps), not for our images.

### Image error vs. render time

`analysis/image_error.py` reuses the milestone accuracy renders (`results/accuracy/`,
640x360, 8 threads) and reports each setting's error against the adaptive-0.002 reference,
both as % of pixels differing and as RMSE.

![Image error vs. render time](images/image_error.png)

| Step setting | Mean steps/ray | Render time (s) | Pixels differing | RMSE (0–255) |
|---|---|---|---|---|
| adaptive 0.1 | 74 | 0.143 | 0.004% | 0.96 |
| adaptive 0.05 | 103 | 0.170 | 0.001% | 0.46 |
| adaptive 0.02 | 230 | 0.387 | 0.001% | 0.46 |
| adaptive 0.01 | 458 | 0.768 | 0.002% | 0.66 |
| fixed 1 | 67 | 0.106 | 1.123% | 18.17 |
| fixed 0.3 | 223 | 0.343 | 0.012% | 1.69 |
| fixed 0.1 | 668 | 1.004 | 0.001% | 0.46 |
| fixed 0.03 | 2224 | 3.543 | 0.000% | 0.00 |

- Adaptive steps reach the same image quality as fixed steps much sooner: adaptive 0.05 has
  the same error as fixed 0.1 (0.001%, RMSE 0.46) at 0.17 s instead of 1.0 s, about 6× faster.
- Adaptive levels off at about 2 differing pixels (RMSE 0.46). Those pixels sit in the photon
  ring and don't settle until the step is close to the reference's. The small bump at
  adaptive 0.01 is the same couple of pixels flipping, not a real trend.
- Fixed 0.03 matches the reference exactly (error 0, drawn at the bottom edge of the log plot).
  Its steps are larger than the reference's near the hole (0.03 vs. about 0.003 at the
  photon sphere), but with about 2,200 steps per ray both are accurate enough that every pixel
  lands on the same color. It is also 9× slower than adaptive 0.02, which is only 2 pixels off.
- The checker metric is coarse, so these are visible-error numbers. For numerical error,
  see the critical-b table and error-vs-evaluations plot above.

### Float vs. double

`vec3.h` now has a `Real` type, `double` by default. Building with
`cmake -S . -B build-float -DBH_FLOAT=ON` makes `Vec3` and the ray stepping in `geodesic.h`
use `float` (camera setup, sky lookup and the disk stay as they were). `analysis/precision.py`
renders the same scenes with both builds and counts pixels that differ by more than 2.5/255,
the same metric as the milestone accuracy table.

Sanity check: the double build after the change reproduces the milestone render exactly (0 pixels differ).

640x360 checker sky, camera at r = 20, reference = double at adaptive step 0.002:

| Step setting | Float vs. double | Double vs. reference | Float vs. reference |
|---|---|---|---|
| adaptive 0.02 (default) | 0.001% (2 pixels) | 0.001% | 0.002% |
| adaptive 0.005 | 0.002% | 0.000% | 0.002% |
| adaptive 0.002 | 0.005% | 0.000% | 0.005% |
| fixed 0.03 | 0.004% | 0.000% | 0.004% |

Star map at 1280x720 (camera (-20,0,2), FOV 55, step 0.02): 0.0011% of pixels differ
(about 10 of 921,600), the largest by 13/255, and none by more than 50/255.

![Float vs. double](images/precision_diff.png)

- **Float is fine for the GPU port at our step sizes.** It changes a couple of pixels per
  image, all at the edge of the photon ring, where rays loop around the hole and round-off
  gets amplified.
- **With float, smaller steps make it slightly worse, not better.** Going from step 0.02 to
  0.002 takes 10× more steps, and each one adds round-off, so float's error grows from 0.001%
  to 0.005% while double's error drops to 0. With float there is a best step size, and our
  default 0.02 is already about there.
- CPU times are about the same for both builds. The speedup from float is a GPU effect
  (Person 1's measurements), not something this CPU test shows.
- Caveat: the checker metric is coarse. Errors smaller than a checker square or a star don't
  show up, so this measures visible error, not numerical error.

## Final flythrough and report assembly — Allen Chen

I added `scripts/render_flythrough.py` to move the camera around the hole while
getting closer and lowering toward the disk. The camera goes from radius 32 to
24 and from 55 to 80 degrees from vertical. It keeps looking at the origin.
I eased the motion at the start and end so it doesn't suddenly start or stop.

The clip is six seconds, 24 fps, and 960x540 with four samples per pixel. It uses
procedural stars, blackbody shading, redshift, Doppler, and bisection disk hits.
I rendered 144 frames on the CPU and joined them with ffmpeg. The MP4 passed a
full decode check. This is a camera animation made from stationary-observer
renders, not a physical simulation of someone falling into the hole.

I also rebuilt `index.html` as the final report using the measurements already
in the repo. The old page is saved as `milestone.html`. The final page includes
the flythrough, the disk comparisons, integrator and precision results, problems
we ran into, and references. The final team video/slides links, GPU results, and
remaining individual credits still need to be added when the team sends them.
`presentation/FINAL_PRESENTATION_PLAN.md` has a suggested speaking order and the
assets to use. The team deck and recording still need everyone's contributions.
#### Why: truncation vs. round-off (the U-curve)

`analysis/float_ucurve.py` measures the numerical error directly. It traces one ray with RK4,
with all of u and w in float32 or in float64, across step sizes from 1 to 1e-5, and compares
the deflection to the exact value.

![Float vs. double U-curve](images/float_ucurve.png)

- **Big steps:** float and double are identical. The error is the method's own truncation
  error, and the precision doesn't matter.
- **Small steps:** double keeps improving down to about 1e-14, but float levels off at about
  1e-6 (b = 3) to 2e-5 (b = 2.65, closer to the photon sphere). Then it gets *worse* as the
  step shrinks, ending about 1,000× worse than its best at h = 1e-5. Each step adds a little
  float32 round-off (7 significant digits), and more steps add more of it.
- **The renderer's step (about 0.02 in angle, the gray band) sits right at the start of
  float's trough.** It's small enough that truncation error is gone, and large enough that
  round-off hasn't piled up yet. That's why the float build only changed 2 pixels.
- In pixel terms: at the renderer's distance, one pixel is about 0.001 rad, and float's
  error there is about 1e-6 to 1e-5 rad, so it's 100× or more below a pixel even near the
  photon ring.
- Single low points on the float curve (like h ≈ 1.8e-3 at b = 3) are lucky cancellations,
  so the typical trough value is reported instead (median over 0.001 ≤ h ≤ 0.03).
- Takeaway for the GPU port: use float, and **don't** shrink the step to compensate. With
  float, smaller steps make things worse.

---

## GPU port and GPU optimization (Aahil)

### What was built
- `--gpu MODE` renders the same scene on the GPU with Metal (Apple M3, 10-core GPU). Every
  CPU feature is supported: adaptive/fixed steps, disk with stripes or blackbody, `--redshift`,
  `--doppler`, `--disk-hit bisection`, star map or checker sky, `--spp`, `--inclination`.
  The PNG, heatmap, CSV and ray counts go through the same code as the CPU path.
- `src/gpu/kernels.metal` holds four kernels, each a separate optimization to measure:
  - `mega`: one thread per pixel, float, traces each ray from start to finish. A direct
    port of `trace_ray` + `intersect_disk` + `shade_disk`.
  - `df64`: the same in **emulated double**. Apple GPUs have no FP64 hardware at all, so a
    "double" is a pair of floats (hi + lo) combined with error-free sums and `fma` products
    (~48 bits of mantissa). It is compiled in a second library with fast math off, because
    the error-free tricks need exact IEEE rounding.
  - `wave`: wavefront version for uneven per-pixel work. Each pass advances every live ray
    by at most N steps, then the survivors are compacted into a new list (one atomic per
    SIMD group, using `simd_prefix_exclusive_sum`), so the next pass has no finished lanes.
    Once few rays are left, the last pass just finishes them.
  - `lut`: precomputed **deflection lookup table**. A Schwarzschild hole is spherically
    symmetric, so for a camera at radius r0 every ray is the same 2D orbit, rotated. The only
    thing that varies per pixel is the launch angle alpha from the outward radial
    direction. `src/lut.h` traces N launch angles once on the CPU (double, OpenMP) and stores
    each one's fate, exit angle, and u = 1/r at M orbit angles (Hermite-interpolated between
    RK4 steps). Per pixel, the GPU computes alpha and the orbit plane, then reads off the exit
    direction. The disk hit is where the orbit plane meets z = 0 (at orbit angle
    phi_n + k*pi), so it checks r at those angles. The Doppler tangent comes from du/dphi.
    No integration per pixel at all.
- The shader is compiled from source when the program starts (`newLibraryWithSource`), since
  the offline `metal` compiler only comes with full Xcode. CMake embeds
  `gpu_shared.h + kernels.metal` into the binary as a string. `gpu_shared.h` is one parameter
  struct that compiles as both C++ and Metal (4-byte fields only, so both layouts match).
- `--repeat N` does a warm-up run and reports the median of N timed runs; `--bench-csv`
  appends a row per run. `scripts/bench_gpu.sh` runs everything below, and
  `scripts/summarize_gpu.py` scores every image and writes `results/gpu/summary.md`
  (all tables), `results/gpu/accuracy.csv`, and the plots. `scripts/compare_images.py`
  compares any renders against a reference.

### Does it match the CPU?
Same metric as the milestone and Person 3: % of pixels where any channel is off by more than
2/255, against the CPU double render with the same settings.

| scene | GPU float | GPU df64 | GPU wavefront | GPU table (4096x1024) |
|---|---|---|---|---|
| default, 1280x720, 1 spp | 0.0021% (RMSE 0.10) | 0.0002% (0.09) | 0.0021% (0.10) | 0.016% (1.21) |
| 80°, redshift + Doppler + bisection, 4 spp | 0.0048% (0.13) | 0.0000% (max 1/255) | 0.0048% (0.13) | 0.042% (1.26) |
| 30°, checker sky + stripes | 0.0029% | — | — | 0.031% |

Ray counts agree to a few rays out of 921,600 (e.g. 28,592 captured on both). df64 matches
the CPU to within 1/255 on every pixel with all disk effects on, which checks both the
port and the float-float arithmetic. The float differences are single pixels at the edge of
the photon ring, as Person 3's float build predicted. Difference images (×20):
`images/gpu_diff_mega.png` (nearly black) and `images/gpu_diff_lut.png` (a thin ring at the
shadow edge plus a few shifted stars).

### Speed
1280x720, 1 spp, default camera, star sky + blackbody disk, adaptive 0.02. Frame time is
the median wall clock for a whole frame (dispatch to completion; for the table, including
building it on the CPU). Error is against a CPU double render with step 0.002.

![Frame time by method](images/gpu_speedup.png)

| method | frame time | vs CPU 1 thread | vs CPU 8 threads | vs GPU float | pixels differing |
|---|---|---|---|---|---|
| CPU, 1 thread (double) | 7590 ms | 1× | — | — | 0.0055% |
| CPU, 8 threads OpenMP (double) | 1008 ms | 7.5× | 1× | — | 0.0055% |
| GPU, emulated double (df64) | 383 ms | 20× | 2.6× | 0.04× | 0.0056% |
| **GPU, float** | **15.0 ms** | **504×** | **67×** | 1× | 0.0077% |
| GPU, float + wavefront (best budget, 64) | 20.0 ms | 379× | 50× | 0.75× | 0.0077% |
| GPU, float + lookup table, rebuilt per frame | 14.7 ms | 518× | 69× | 1.02× | 0.021% |
| GPU, float + lookup table, reused | 3.6 ms | ~2100× | ~280× | ~4.2× | 0.021% |

(Full tables, including every wavefront budget and table size: `results/gpu/summary.md`.)

### Optimization by optimization
- **GPU at all: 67× faster than 8 CPU threads.** 15 ms per frame is about 66 fps at 1280x720,
  so the flythrough can be rendered at full resolution quickly.
- **Float vs. double: double costs 25×.** With no FP64 hardware, each double add becomes ~20
  float operations and each multiply ~5 plus an `fma`. Across step sizes df64 is 17–26×
  slower than float, and only 2.6× faster than the 8-thread CPU. What it buys is small at
  our step size: at step 0.02 the error is mostly truncation, so float (0.0077%) and df64
  (0.0056%) are nearly the same, and df64 equals the CPU double (0.0055%). Float only
  falls behind at small steps: at step 0.005, float stays at 0.0071% while df64 drops to
  0.0005%. That's the round-off floor from Person 3's U-curve, now on the GPU. **Use float
  at step ~0.02.**
- **Adaptive vs. fixed steps: adaptive is 9× faster on the GPU too.** Fixed 0.03 takes 1344
  steps per ray against adaptive's 142, and frame time scales with it: 15.0 → 136 ms on the GPU,
  1.0 → 8.7 s on the CPU. Same ratio on both, because both are bound by how many RK4 steps
  they do.
- **Wavefront compaction: slower, not faster (0.45–0.75× of plain float).** Measured honestly,
  it never paid off. Reasons:
  - **There was almost no imbalance to fix.** From per-pixel step counts (`--hits`), if each
    32-lane SIMD group waits for its slowest ray, the plain kernel's 8x4 pixel blocks keep
    **98.2%** of lanes busy (32x1 row segments: 96.2%). Neighbouring pixels take nearly the
    same path, so they take nearly the same number of steps. Disk hits also cut off the long
    rays: max 584 steps, 99th percentile 360, mean 142. Utilization would only fall to 47% with
    no pixel locality (32 random pixels per group). So the heatmap's hot spots are spatially
    smooth, which is the case where SIMD hardware is already efficient.
  - Every pass reads and writes each live ray's state (32 bytes) to memory, while the plain
    kernel keeps it in registers the whole time.
  - Each pass is a separate command buffer the CPU waits on (7–44 passes), and each round trip
    costs a fraction of a millisecond, against a 15 ms frame. Timings were also noisy from run
    to run (budget 32 came out slower than 16 and 64).
  - It would pay off for scenes with much more uneven work, such as many rays near the photon
    sphere or a camera inside r = 3. Indirect dispatch (the GPU sizes its own next pass) would
    remove the CPU round trips; we didn't do that.
- **Lookup table: the GPU kernel drops from ~13 ms to 0.7 ms (~20×).** The frame is then
  limited by building the table on the CPU (11 ms for 4096x1024). If the table is rebuilt
  every frame, the total is the same as plain float. The table only depends on the camera's
  **radius**, so a camera that turns or orbits at a fixed distance reuses it: 3.6 ms per
  frame (upload + kernel), about 4× faster than plain float. Smaller tables build faster:
  1024x256 takes 3 ms to build, 4.9 ms per frame, at 0.08% pixels differing.
  The cost is accuracy: interpolating in alpha blurs the exit direction where it changes
  fastest (right at the shadow edge) and shifts some stars by a fraction of a pixel. Error
  falls as the table grows (0.26% → 0.011% from 512x128 to 8192x2048).

### Frame time vs. accuracy
![Frame time vs. image error](images/gpu_frame_time_vs_error.png)

- GPU float is about 40–70× to the left of the CPU line. At coarse steps (0.2–0.05) the two
  have the same error, which is all truncation. From step 0.02 down, float levels off at
  0.005–0.008% while the CPU and df64 keep improving to 0.0005%. That's the float round-off
  floor, and df64 follows the CPU line exactly, just 2–4× faster.
- The table is the fastest option if ~0.03% error is acceptable: 2048x512 takes 6.8 ms per
  frame including the build. For anything better, plain float with adaptive step 0.02–0.05
  (11–15 ms) wins.
- Fixed steps are much slower at the same error (fixed 0.3 is 15 ms at 0.05%, adaptive 0.05
  is 11 ms at 0.013%). Fixed 0.1 does reach a slightly lower floor (0.0037%) than any
  adaptive float run, probably because it takes fewer tiny steps near the hole and so
  builds up less round-off. But it takes 93 ms to get there.

### Problems hit
1. **`half` is a type in Metal.** The df64 RK4 step used a variable named `half` (half the
   step) and the shader failed to compile at runtime. Renamed.
2. **No double precision on the GPU.** This was the plan's "float vs. double" item, and it
   turned into writing float-float arithmetic. It only works with fast math off: fast math
   lets the compiler rearrange `(a + b) - a`, which deletes exactly the rounding error the
   trick keeps.
3. **The team's work landed while this was in progress.** Redshift, Doppler, bisection, and
   `BH_FLOAT` were merged to `main` first. The kernels were updated to match: bisection reruns
   RK4 from the start of the crossing step with the ray's original h2, and the Doppler
   tangent is interpolated (linear) or comes from the refined step (bisection), the same as
   on the CPU.
4. **Lookup-table edge cases.** Near the shadow edge, neighbouring table entries can have
   different fates (one escapes, one is captured). Blending them produces nonsense, so the
   kernel uses the nearest entry there. Computing alpha with `acos` lost all precision for
   rays aimed almost straight at the hole, so it uses `atan2(|d × r̂|, d·r̂)`. When the camera
   sits on the disk plane, the crossing at phi = 0 is the camera itself and is skipped,
   matching the CPU's rule of not counting a step that starts on the plane.

### Caveats
- One GPU (M3, unified memory). GPU times exclude one-time setup (shader compile ~0.1 s, sky
  upload). The table build is counted in its frame time unless the row says "reused".
- The table assumes a static camera at one radius and a perfectly symmetric hole. It
  wouldn't work for a spinning (Kerr) hole, and a moving camera's speed isn't modelled.
- Same coarse pixel metric as the milestone, so these are visible errors, not numerical ones.
