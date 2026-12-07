#!/usr/bin/env bash
# GPU benchmark: CPU vs. each GPU mode and optimization, plus a step-size sweep for
# the frame-time vs. accuracy plot. Every run appends a row to results/gpu/bench.csv
# (renderer's --bench-csv); images go to results/gpu/renders/ (not committed).
# Then scripts/summarize_gpu.py scores each image against the reference and writes
# results/gpu/summary.md and images/gpu_*.png.
#
# Usage: scripts/bench_gpu.sh      (from the project root, after building)
#        QUICK=1 scripts/bench_gpu.sh   skips the slow single-thread CPU runs
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=./build/blackhole
OUT=results/gpu
IMG=$OUT/renders
CSV=$OUT/bench.csv
mkdir -p "$IMG"
rm -f "$CSV" "$IMG"/*.png

# Default scene: 1280x720, 1 spp, camera at (0,-20,2), procedural stars, blackbody disk.
SCENE="--res 1280x720 --spp 1"
GPU_REPS=${GPU_REPS:-7}
CPU_REPS=${CPU_REPS:-3}

run() {  # run NAME ARGS...   (prints the summary line)
  local name=$1; shift
  echo ">> $name"
  $BIN $SCENE "$@" --bench-csv "$CSV" -o "$IMG/$name.png" | grep -E "^wrote" | sed 's/^wrote [^ ]* *//'
}

# Reference: CPU double precision, 10x smaller adaptive steps.
run ref --step 0.002

# ---- baseline and optimizations (adaptive 0.02 unless noted)
[[ -z "${QUICK:-}" ]] && run cpu1 --threads 1 --repeat 1
run cpu8         --repeat $CPU_REPS
run gpu_df64     --gpu df64 --repeat 3
run gpu_mega     --gpu mega --repeat $GPU_REPS
for b in 8 16 32 64 128; do
  run gpu_wave_b$b --gpu wave --wave-budget $b --repeat $GPU_REPS
done
run gpu_lut      --gpu lut  --repeat $GPU_REPS

# ---- adaptive vs. fixed steps (fixed 0.03 = the adaptive step at the photon sphere)
run cpu8_fixed0.03     --fixed 0.03 --repeat 1
run gpu_mega_fixed0.03 --gpu mega --fixed 0.03 --repeat $GPU_REPS
run gpu_wave_fixed0.03 --gpu wave --fixed 0.03 --repeat $GPU_REPS

# ---- frame time vs. accuracy sweeps
for s in 0.005 0.01 0.05 0.1 0.2; do
  run cpu8_step$s     --step $s --repeat $CPU_REPS
  run gpu_mega_step$s --gpu mega --step $s --repeat $GPU_REPS
  run gpu_wave_step$s --gpu wave --step $s --repeat $GPU_REPS
done
for s in 0.005 0.01 0.05 0.1; do
  run gpu_df64_step$s --gpu df64 --step $s --repeat 3
done
for f in 0.1 0.3 1; do
  run gpu_mega_fixed$f --gpu mega --fixed $f --repeat $GPU_REPS
done
for sz in 512,128 1024,256 2048,512 8192,2048; do
  run gpu_lut_${sz/,/x} --gpu lut --lut-size $sz --repeat $GPU_REPS
done

# Per-pixel RK4 step counts (CPU, same scene) for the SIMD-utilization table.
$BIN $SCENE --hits "$IMG/hits.csv" -o "$IMG/hits.png" > /dev/null

python3 scripts/summarize_gpu.py
