#!/usr/bin/env python3
"""Move the camera around the hole, then stitch the frames into an MP4."""
import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=6)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--res', default='960x540')
    parser.add_argument('--spp', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, default=ROOT / 'renders/flythrough')
    args = parser.parse_args()
    count = round(args.seconds * args.fps)
    if args.seconds <= 0 or args.fps <= 0 or count < 2:
        parser.error('Use a positive duration and fps, with at least two frames.')
    renderer = ROOT / 'build/blackhole'
    if not renderer.exists() or not shutil.which('ffmpeg'):
        parser.error('Build blackhole first and install ffmpeg.')
    out = args.output.resolve()
    frames = out / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    # Keep existing runs safe. Use a different output folder for a new take.
    if (out / 'flythrough.mp4').exists() or any(frames.glob('frame_*.png')):
        parser.error('This folder already has a take. Choose another --output folder.')
    with (out / 'camera_path.csv').open('w', newline='') as f, (out / 'render.log').open('w') as log:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time_seconds', 'x', 'y', 'z', 'inclination_degrees', 'radius'])
        for i in range(count):
            t = i / (count - 1)
            # Ease in and out so the camera does not start or stop abruptly.
            u = t * t * (3 - 2 * t)
            angle = math.radians(-110 + 80 * u)
            inclination = math.radians(55 + 25 * u)
            radius = 32 - 8 * u
            x = radius * math.sin(inclination) * math.cos(angle)
            y = radius * math.sin(inclination) * math.sin(angle)
            z = radius * math.cos(inclination)
            writer.writerow([i, i / args.fps, x, y, z, math.degrees(inclination), radius])
            cmd = [str(renderer), '--pos', f'{x:.10f},{y:.10f},{z:.10f}',
                   '--lookat', '0,0,0', '--up', '0,0,1', '--sky', 'stars',
                   '--disk', 'blackbody', '--redshift', '--doppler',
                   '--disk-hit', 'bisection', '--exposure', '0.7',
                   '--res', args.res, '--spp', str(args.spp), '--threads', str(args.threads),
                   '-o', str(frames / f'frame_{i:04d}.png')]
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            if i % 12 == 0 or i == count - 1:
                print(f'Rendered {i + 1}/{count} frames', flush=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n',
                    '-framerate', str(args.fps), '-i', str(frames / 'frame_%04d.png'),
                    '-frames:v', str(count), '-c:v', 'libx264', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    str(out / 'flythrough.mp4')], check=True)
    print(f'Saved {out / "flythrough.mp4"}', flush=True)


if __name__ == '__main__':
    main()
