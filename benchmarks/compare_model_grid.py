"""Compare two snapshots of the QSMLA model grid, keeping each timing on its NPU."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

GROUPS = ('prefill', 'fine_prefill', 'decode')
MODES = ('eager', 'graph')


def read_lines(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def measured(path):
    rows = {}
    for rec in read_lines(path):
        key = tuple(rec['case']), rec['version']
        samples = rec['us']
        if (key in rows or not rec['valid'] or len(samples) != 7
                or not all(math.isfinite(v) and v > 0 for v in samples)
                or not math.isclose(median(samples), rec['median_us'], rel_tol=0, abs_tol=1e-5)):
            raise ValueError(f'Duplicate or invalid timing: {path}, {key}')
        rows[key] = rec
    return rows


def flags(rec, snapshots):
    start, end = rec['window_ns']
    samples = sorted(rec['us'])
    shared = any(any(card == rec['card'] and pid != rec['pid'] for card, pid in sample['processes'])
                 for sample in snapshots if sample['start'] <= end and start <= sample['end'])
    jitter = samples[3] > 1.35 * samples[1] and samples[5] > 1.5 * samples[1]
    return shared or jitter


def summarize(rows):
    if not rows:
        return {'n': 0}
    worst = min(rows, key=lambda r: r['old_us'] / r['new_us'])
    return {
        'n': len(rows),
        'same_card_geomean': geometric_mean(r['old_us'] / r['new_us'] for r in rows),
        'historical_geomean': geometric_mean(r['historical_us'] / r['new_us'] for r in rows),
        'sum_ratio': sum(r['old_us'] for r in rows) / sum(r['new_us'] for r in rows),
        'at_least_old': sum(r['new_us'] <= r['old_us'] for r in rows),
        'within_5pct': sum(r['new_us'] <= 1.05 * r['old_us'] for r in rows),
        'worst': {k: worst[k] for k in ('grid', 'case', 'old_us', 'new_us')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--new', '--old'):
        parser.add_argument(option, nargs=3, required=True, type=Path, metavar=('PREFILL', 'FINE', 'DECODE'))
    parser.add_argument('--historic', type=Path, required=True)
    parser.add_argument('--occupancy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.historic.open(encoding='utf-8-sig', newline='') as stream:
        hist = {(r['grid'], tuple(int(r[x]) for x in ('B', 'S1', 'S2')), r['mode']): float(r['median_us'])
                for r in csv.DictReader(stream) if r['grid'] in GROUPS and r['mode'] in MODES}
    snapshots = read_lines(args.occupancy)
    pairs = []
    for grid, newfile, oldfile in zip(GROUPS, args.new, args.old):
        current, old = measured(newfile), measured(oldfile)
        expected = {(c, m) for g, c, m in hist if g == grid}
        for name, rows in ((newfile, current), (oldfile, old)):
            if rows.keys() != expected:
                raise ValueError(f'{name}: missing {sorted(expected - rows.keys())}, extra {sorted(rows.keys() - expected)}')
        for case, mode in sorted(expected):
            n, o = current[case, mode], old[case, mode]
            if n['card'] != o['card'] or n['pairs'] != o['pairs']:
                raise ValueError(f'Unmatched NPU or effective pairs: {grid}, {case}, {mode}')
            pairs.append(dict(grid=grid, case=list(case), mode=mode, card=n['card'], pairs=n['pairs'],
                              old_us=o['median_us'], new_us=n['median_us'], historical_us=hist[grid, case, mode],
                              mfu=n['mfu'], qc_flag=flags(o, snapshots) or flags(n, snapshots)))
    report = dict(paired=len(pairs), expected=len(hist), qc_flags=sum(r['qc_flag'] for r in pairs))
    for label, rows in (('all', pairs), ('clean', [r for r in pairs if not r['qc_flag']])):
        report[label] = {}
        for scope in ('overall', *GROUPS):
            report[label][scope] = {mode: summarize([r for r in rows if r['mode'] == mode and
                                                    (scope == 'overall' or r['grid'] == scope)]) for mode in MODES}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with gzip.open(args.out / 'pairs.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for row in pairs:
            print(json.dumps(row), file=stream)
    print(f'{len(pairs)} paired observations, {report["qc_flags"]} flagged by the occupancy/jitter check')


if __name__ == '__main__':
    main()
