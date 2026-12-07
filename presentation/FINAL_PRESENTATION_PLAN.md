# Final presentation plan

This is the order we can use once everyone's slides are ready. The GPU section
still needs Aahil's results. Confirm who is speaking for the base renderer and
integrator sections before recording.

## Team video: aim for 1 minute 45 seconds

| Time | Speaker / part | What to show |
|---|---|---|
| 0:00–0:20 | Base-renderer speaker (confirm name) | Shadow/star-map image and a quick explanation of tracing curved rays |
| 0:20–0:50 | Ronald Aung | Disk effects at 80°, then the disk-hit error table |
| 0:50–1:15 | Integrator speaker (confirm name) | Error vs. cost plot, then the float/double comparison |
| 1:15–1:39 | Aahil, once results arrive | Actual GPU demo and measured CPU/GPU frame times |
| 1:39–1:45 | Closing speaker | Play the six-second flythrough and say what we learned |

Every person needs to speak. This is a proposed order, not a finished recording.
If the GPU work changes, replace that section with what was actually completed.

## Ronald's voiceover (about 30 seconds)

“The disk started with stripes to check ray intersections, then temperature-based
colors. On the left, both effects are off. On the right, light loses energy escaping
the black hole, making the disk redder and dimmer. Rotation makes the approaching
side brighter through Doppler beaming.

Bisection reduced average disk-hit error for about fifteen percent more tracing
time. The images looked almost identical, so measuring accuracy mattered.”

## Live presentation: 5 minutes, including the demo

1. Base renderer and the question we wanted to answer: 35 seconds.
2. Disk shading and hit accuracy: 50 seconds, Ronald Aung.
3. Integrator methods and precision: 60 seconds, integrator speaker.
4. GPU implementation and measured results: 70 seconds, Aahil.
5. Demo: 60 seconds. Use the GPU demo if ready and the flythrough as a backup.
6. Main lesson and handoff to questions: 25 seconds.

That adds up to 5 minutes. Keep the live presentation separate from the shorter
final project video.

## Assets already in the repo

- `renders/no_effects_80.png` and `renders/both_80.png`: matching disk comparison.
- `results/disk_hits/summary.csv`: disk-hit measurements.
- `images/shadow_stars.png`: loaded NASA star-map render with the disk off.
- `images/integrator_error.png`: deflection error vs. work.
- `images/integrator_drift.png`: conserved-quantity drift.
- `images/image_error.png`: image error vs. render time.
- `images/precision_diff.png`: float/double comparison.
- `renders/flythrough/flythrough.mp4`: six-second camera move.

## Still needed before submission

- Everyone's final 1–2 slides, including the actual GPU results.
- Confirmed names for the remaining contribution credits.
- The final narrated team video with everyone speaking.
- Final slides and video URLs in `index.html`. The current external links are
  explicitly labeled as milestone material.
- Review the report together, publish it, and print the final page to PDF.
  Check the page count and clickable links before submitting.
