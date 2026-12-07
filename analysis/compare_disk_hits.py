"""Run matched disk-hit comparisons. This script creates renders when you run it."""
import argparse
import csv
from pathlib import Path
import statistics
import subprocess

import numpy as np
import matplotlib.image as mpimg


def compare_hits(data, reference):
    # Only compare positions when both rays actually hit the disk.
    matched = (data['outcome'] == 3) & (reference['outcome'] == 3)
    distances = np.sqrt(sum((data[c][matched] - reference[c][matched]) ** 2
                            for c in ('x', 'y', 'z')))
    return {
        'matched_disk_rays': int(matched.sum()),
        'outcome_mismatches': int((data['outcome'] != reference['outcome']).sum()),
        'mean_hit_error': float(distances.mean()) if distances.size else float('nan'),
        'max_hit_error': float(distances.max()) if distances.size else float('nan'),
        'step_limit_rays': int((data['outcome'] == 2).sum()),
        'extra_rk4_steps_per_ray': float(data['hit_steps'].mean()),
        'total_force_evals_per_ray': float(4 * (data['trace_steps'] + data['hit_steps']).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--res', default='320x180')
    parser.add_argument('--angles', nargs='+', type=float, default=[30, 80])
    parser.add_argument('--step', type=float, default=0.02)
    parser.add_argument('--reference-step', type=float, default=0.001)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', type=Path, default=Path('results/disk_hits'))
    args = parser.parse_args()
    if args.step <= 0 or args.reference_step <= 0 or args.repeats < 1:
        parser.error('step sizes and repeats must be positive')

    root = Path(__file__).resolve().parents[1]
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    # No shading effects here: keep the comparison focused on intersections.
    for angle in args.angles:
        cases = [('linear', 'linear', args.step),
                 ('bisection', 'bisection', args.step),
                 ('reference', 'bisection', args.reference_step),
                 ('tighter_reference', 'bisection', args.reference_step / 2)]
        runs = {}
        for label, method, step in cases:
            prefix = output / f'{angle:g}_{label}'
            timings = []
            for repeat in range(args.repeats):
                timing_file = output / f'{angle:g}_{label}_{repeat}_timing.csv'
                # Renderer appends timing rows. Read the last row for this run.
                command = [str(root / 'build/blackhole'), '--sky', 'checker',
                           '--disk', 'blackbody', '--disk-hit', method,
                           '--inclination', str(angle), '--res', args.res,
                           '--spp', '1', '--threads', '1', '--step', str(step),
                           '--maxsteps', '1000000', '--hits', str(prefix) + '.csv',
                           '--csv', str(timing_file), '-o', str(prefix) + '.png']
                print(f'{angle:g} degrees: {label}, run {repeat + 1}', flush=True)
                result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
                (output / f'{angle:g}_{label}_{repeat}.log').write_text(result.stdout)
                with timing_file.open() as f:
                    timings.append(float(list(csv.DictReader(f))[-1]['render_s']))
            runs[label] = {
                'hits': np.atleast_1d(np.genfromtxt(str(prefix) + '.csv', delimiter=',', names=True)),
                'image': mpimg.imread(str(prefix) + '.png')[..., :3],
                'seconds': statistics.median(timings),
            }

        for label in ('linear', 'bisection', 'reference'):
            # The reference-vs-tighter row checks whether our reference is stable.
            ref_label = 'tighter_reference' if label == 'reference' else 'reference'
            data, ref = runs[label], runs[ref_label]
            row = {'angle': angle, 'method': label, 'compared_to': ref_label}
            row.update(compare_hits(data['hits'], ref['hits']))
            difference = np.abs(data['image'] - ref['image'])
            row['srgb_image_mae'] = float(difference.mean())
            row['median_render_seconds'] = data['seconds']
            row['microseconds_per_ray'] = 1e6 * data['seconds'] / data['hits'].size
            row['extra_microseconds_per_ray_vs_linear'] = (
                1e6 * (data['seconds'] - runs['linear']['seconds']) / data['hits'].size)
            rows.append(row)
            # Same amplification for every difference image; saved PNGs are sRGB/8-bit.
            mpimg.imsave(output / f'{angle:g}_{label}_difference_20x.png',
                        np.clip(difference * 20, 0, 1))

    with (output / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Results saved to {output / "summary.csv"}')
    print('Check reference vs tighter_reference before treating reference as accurate.')
    print('Position errors exclude hit/miss disagreements; inspect outcome_mismatches too.')


if __name__ == '__main__':
    main()
