import json
import os
from pathlib import Path
import time


def wait_for_slot(device):
    card = int(str(device).split(':')[-1])
    if not os.environ.get('QSMLA_MONITOR'):
        return
    started = time.monotonic()
    last_report = started
    while True:
        try:
            snapshot = json.loads(Path('logs/occupancy.latest').read_text())
            others = [p for d, p in snapshot['processes'] if d == card and p != os.getpid()]
            if time.time_ns() - snapshot['end'] < 15_000_000_000 and not others:
                return
        except FileNotFoundError:
            pass
        if time.monotonic() - last_report > 45:
            print(f'Waiting for a free measurement slot on NPU {card}, {time.monotonic()-started:.0f}s', flush=True)
            last_report = time.monotonic()
        time.sleep(.5)
