"""Flag first-pass shapes for a complete four-mode remeasurement."""
import bisect
import collections
import json
import math
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()

def lines(file):
    return [json.loads(x) for x in file.read_text().splitlines() if x and x.endswith('}')]

samples = lines(root/'logs'/'occupancy.jsonl')
starts = [s['start'] for s in samples]
ends = [s['end'] for s in samples]
reasons = collections.defaultdict(set)
rows = {}
by_reason = collections.Counter()
for f in sorted((root/'raw').glob('*.jsonl')):
    grp = 'prefill' if f.stem.startswith('prefill_part') else f.stem
    for r in lines(f):
        c = tuple(r['case'])
        key = (grp,c,r['version'])
        rows[key] = r
        t0,t1 = r['window_ns']
        flags = []
        for s in samples[bisect.bisect_left(ends,t0):bisect.bisect_right(starts,t1)]:
            if any(d==r['card'] and p!=r['pid'] for d,p in s['processes']):
                flags.append('other_process'); break
        times = sorted(r['us'])
        if times[3]/times[1] > 1.35 and times[5]/times[1] > 1.5:
            flags.append('within_run_spread')
        for flag in flags:
            reasons[(grp,c)].add(flag)
            by_reason[flag] += 1

# At these shapes the QK work is nearly or completely saturated. Check an
# isolated upward latency spike against the four nearest measured widths.
for (grp,c,v),r in rows.items():
    if grp!='fine_prefill' or c[2] < 16384:
        continue
    neighbors = [rows[grp,(c[0],c[1],c[2]+step*1024),v]['median_us']
                 for step in (-2,-1,1,2) if (grp,(c[0],c[1],c[2]+step*1024),v) in rows]
    if len(neighbors)>=3 and r['median_us'] > 1.5*statistics.median(neighbors):
        reasons[grp,c].add('local_s2_spike')
        by_reason['local_s2_spike']+=1
for (grp,c,v),r in rows.items():
    if v not in ('eager','cann_eager') or c[1]==6:
        continue
    graph_mode = 'graph' if v=='eager' else 'cann_graph'
    g=rows.get((grp,c,graph_mode))
    if not g:
        continue
    lo,hi=sorted((r['median_us'],g['median_us']))
    if (lo>5000 and hi>1.15*lo) or (lo>500 and hi>1.5*lo):
        reasons[grp,c].add('prefill_mode_gap')
        by_reason['prefill_mode_gap']+=1
flags = [{'group':g,'case':list(c),'reason':sorted(v)} for (g,c),v in sorted(reasons.items())]
print(json.dumps({'four_mode_records':len(rows),'flagged_shapes':len(flags),'flagged_by_reason':by_reason,'by_group':collections.Counter(x['group'] for x in flags)},ensure_ascii=False))
if len(sys.argv)>2:
    Path(sys.argv[2]).write_text(json.dumps(flags,indent=2)+'\n')
