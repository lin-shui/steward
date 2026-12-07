"""Reserve a physical Ascend card and record its process list during a run."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Event, Thread
import time


class CardMonitor:
    def __init__(self, card: int, log):
        self.card = card
        self.log = log
        self.pid = os.getpid()
        self.samples = 0
        self.worker_samples = 0
        self.error = None
        self.stop = Event()

    def command(self, resource: str) -> str:
        return subprocess.check_output(
            ['npu-smi', 'info', '-t', resource, '-i', str(self.card), '-c', '0'],
            text=True, timeout=15,
        )

    def sample(self):
        raw = self.command('proc-mem')
        pids = sorted({int(pid) for pid in re.findall(r'Process id:\s*(\d+)', raw)})
        self.log.write(json.dumps(dict(time=time.time(), card=self.card, pids=pids, raw=raw)) + '\n')
        self.log.flush()
        if not pids and 'No process' not in raw:
            raise RuntimeError(f'Unrecognized process list for physical NPU {self.card}')
        self.samples += 1
        self.worker_samples += int(self.pid in pids)
        others = set(pids) - {self.pid}
        if others:
            raise RuntimeError(f'Physical NPU {self.card} is in use by processes {sorted(others)}')

    def poll(self):
        while not self.stop.wait(1):
            try:
                self.sample()
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                self.error = exc
                return

    def check(self):
        if self.error is not None:
            raise self.error


@contextmanager
def monitor_card(card: int, log_path: Path, cache_root: Path):
    locks = cache_root / 'locks'
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f'npu-{card}-die0.lock').open('a') as lock, log_path.open('x') as log:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Physical NPU {card} is reserved by another run') from exc
        monitor = CardMonitor(card, log)
        monitor.sample()
        if 'OK' not in monitor.command('health'):
            raise RuntimeError(f'Physical NPU {card} did not report healthy')
        thread = Thread(target=monitor.poll)
        thread.start()
        try:
            yield monitor
        finally:
            monitor.stop.set()
            thread.join()
        monitor.check()
        monitor.sample()
        if not monitor.worker_samples:
            raise RuntimeError(f'Could not confirm this process on physical NPU {card}')
