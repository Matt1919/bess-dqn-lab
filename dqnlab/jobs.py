"""One isolated training process at a time; uploaded files live in a temporary directory."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pandas as pd

from .data import ROOT


def run_training(content=None, seeds=(7,), progress=None, timeout=900):
    with tempfile.TemporaryDirectory(prefix='bess-n3-') as temporary:
        folder = Path(temporary)
        result = folder / 'result'
        command = [sys.executable, '-u', '-m', 'dqnlab.cli', 'train', '--output', str(result),
                   '--seeds', *map(str, seeds)]
        if content is not None:
            source = folder / 'prices.csv'
            source.write_bytes(content)
            command += ['--csv', str(source)]
        log_path = folder / 'progress.log'
        started = time.monotonic()
        with log_path.open('w', encoding='utf-8') as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                while process.poll() is None:
                    elapsed = time.monotonic() - started
                    if elapsed > timeout:
                        raise TimeoutError('Training exceeded 15 minutes. Use the local command-line runner.')
                    if progress:
                        progress(elapsed, log_path.read_text(encoding='utf-8', errors='replace'))
                    time.sleep(.5)
                if process.returncode:
                    raise RuntimeError(log_path.read_text(encoding='utf-8', errors='replace')[-4000:])
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
        return {
            'archive': (result / 'results.zip').read_bytes(),
            'log': pd.read_csv(result / 'dispatch.csv', parse_dates=['timestamp']),
            'models': [json.loads((result / f'model_seed_{seed}.json').read_text()) for seed in seeds],
            'metadata': json.loads((result / 'run.json').read_text()),
            'elapsed_seconds': time.monotonic() - started,
        }
