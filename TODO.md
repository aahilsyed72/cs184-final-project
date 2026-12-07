# Final Project TODO

Everything left after the milestone, split across the four of us. Work on your own branch,
keep new code in its own files where you can, and add a short section to `NOTES.md` covering
what you built, the problems you hit, and your measurements. The final page and slides are
built from those notes.

Everyone presents, so everyone should be able to explain their own part and the basic ray tracer.

---

## Person 1 (Aahil): GPU port and GPU optimization
Branch: `gpu`

- [ ] Port the ray integrator (RK4 with adaptive steps, sky lookup, disk hit) to a GPU compute
      shader (Metal on Apple Silicon). Check that it matches the CPU render (per-pixel diff image).
- [ ] Time a frame on the GPU against the CPU/OpenMP version at 1280x720.
- [ ] Add one optimization at a time and time each:
  - [ ] float vs. double precision (use Person 3's accuracy numbers for the error side)
  - [ ] adaptive vs. fixed steps on the GPU
  - [ ] a precomputed deflection lookup table (works because the hole is spherically symmetric)
  - [ ] evening out per-pixel work near the photon ring (the heatmaps show where it piles up)
- [ ] Make the speedup table and a frame-time vs. accuracy plot.
- [ ] Merge everyone's branches into `main`. Update the README status checklist, which still
      shows Stage 2 and Stage 3 as not done.

## Person 2 (Ronald Aung): Redshift, Doppler beaming, disk-hit accuracy
Branch: `redshift`

- [x] Gravitational redshift: scale the disk's observed temperature by the redshift factor
      for light leaving radius r and reaching the camera.
- [x] Doppler beaming: give the disk circular Keplerian orbital velocity, compute the Doppler
      factor from the photon direction at the hit point, and shift the temperature and
      brightness (the approaching side gets brighter and bluer).
- [x] Add flags so each effect can be turned on or off separately (for example `--redshift`, `--doppler`).
- [x] Effect comparison renders at 30° and 80°: no effects, redshift only, Doppler only, both.
      Same camera for all of them so they line up side by side.
- [x] Linear interpolation vs. root finding for disk hits: add a root-finding mode (for example
      bisection or a few Newton steps on z = 0 between the two RK4 points). Compare hit-position
      error against a tight-step reference, the difference image, and the extra cost per ray.

## Person 3: Integrator accuracy, part 2
Branch: `integrators`


- [ ] Track drift in the conserved angular momentum h (and the orbit's "energy" for the u
      equation) over the integration for Euler, RK4, RK45 and leapfrog. Plot drift vs. steps.
- [ ] Image error against a high-accuracy reference render: using `results/accuracy/ref.png`
      (regenerate it if needed), report the error of each fixed and adaptive setting as a number
      (RMSE or % of pixels changed) and plot it against render time.

## Person 4: Final renders, flythrough, website, presentation
Branch: `final`

- [ ] Final renders at several viewing angles (for example 0°, 30°, 60°, 80°) with the star map,
      once Person 2's redshift and Doppler work is merged.
- [x] Flythrough video: script a camera path (orbit and/or fall toward the hole), render the
      frames (use the GPU version once it works, or render at low res on the CPU before then),
      and stitch them with ffmpeg.
- [ ] Final project webpage: build the final writeup from `index.html` and the NOTES sections
      (abstract, technical approach, problems hit, results, references, who did what).
- [ ] Presentation: set up the slide deck, collect 1–2 slides from each person, and put the
      flythrough video and comparison images in it. Plan the order of speakers.

---

## Shared: presentation
- [ ] Each person sends Person 4 1–2 slides on their part: the main image or plot, plus one
      sentence on what it shows.
- [ ] Each person writes a short paragraph on their part for the final webpage.
- [ ] Practice run with everyone before presenting.

## Dependencies
- Person 4's final renders need Person 2's redshift/Doppler merged first.
- Person 1's float vs. double comparison uses Person 3's image-error metric.
- The flythrough is much faster once Person 1's GPU port works. Until then, render it at low res on the CPU.

## Final assembly status

- [x] CPU flythrough rendered and encoded (6 seconds, 960x540, 24 fps).
- [x] Existing 30° and 80° disk renders included, with procedural stars.
- [x] Final report assembled from the measurements in this checkout; milestone page archived.
- [x] Suggested speaking order and asset list saved in `presentation/FINAL_PRESENTATION_PLAN.md`.
- [ ] Add final GPU results and confirm all individual credits.
- [ ] Collect the team slides and add final video/slides links.
- [ ] Team review, recording, publishing, and final PDF submission.
