import json
import os
import re
import subprocess
import time
from pathlib import Path

logdir = Path('logs')
while not Path(os.environ.get('QSMLA_MONITOR_STOP', 'stop_monitor')).exists():
    try:
        t0 = time.time_ns()
        text = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=12)
        if 'Process id' not in text:
            raise ValueError('No process table')
        pairs = re.findall(r'^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\S+\s*\|\s*\d+\s*\|', text, re.M)
        sample = {'start': t0, 'end': time.time_ns(), 'processes': [(int(d), int(p)) for d, p in pairs]}
        data = json.dumps(sample)
        with (logdir/'occupancy.jsonl').open('a') as f:
            print(data, file=f)
        (logdir/'occupancy.tmp').write_text(data)
        os.replace(logdir/'occupancy.tmp', logdir/'occupancy.latest')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(exc, flush=True)
    time.sleep(1)
