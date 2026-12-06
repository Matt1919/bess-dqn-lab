"""Check the frozen baseline and optionally compare a complete retraining run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from dqnlab.data import ROOT
from dqnlab.workbench import SEEDS, backtest, load_default, load_model, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'models/n3/baseline_manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f'Frozen baseline changed: {name}')
    frame = load_default()
    part = frame[(frame.timestamp >= '2026-01-01') & (frame.timestamp < '2026-12-01')]
    log = pd.concat([backtest(frame, part, load_model(seed)) for seed in SEEDS], ignore_index=True)
    actual = summary(log)
    expected = json.loads((ROOT / 'models/n3/pooled_metrics.json').read_text())
    differences = {key: actual[key] - value for key, value in expected.items()}
    for key, value in expected.items():
        np.testing.assert_allclose(actual[key], value, rtol=0, atol=1e-7, err_msg=key)
    report = {'baseline_files_verified': len(manifest['sha256']),
              'period': '2026 January-November, known development data',
              'seeds': list(SEEDS), 'metrics': actual, 'differences_from_original': differences}
    if args.training_run:
        checks = {}
        for seed in SEEDS:
            saved = load_model(seed)
            trained = json.loads((args.training_run / f'model_seed_{seed}.json').read_text())
            fields = ['layers', 'history', 'selected_episode', 'sampled_training_days',
                      'price_mean', 'price_std', 'reward_scale', 'optimizer_updates',
                      'environment_steps', 'replay_horizon_counts']
            checks[str(seed)] = {field: saved[field] == trained[field] for field in fields}
            if not all(checks[str(seed)].values()):
                raise AssertionError(f'Retraining differs for seed {seed}: {checks[str(seed)]}')
        report['retraining_exact_match'] = checks
    content = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + '\n')
    print(content)


if __name__ == '__main__':
    main()
