"""Data preparation and reporting shared by the app and command line."""
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from .agent import rollout
from .core import Battery, validate_prices
from .data import ROOT, digest, load_frame, partition
from .evaluation import metrics

MAX_BYTES = 5 * 1024 * 1024
MAX_DAYS = 1826
SEEDS = (7, 19, 42)


def read_prices(content):
    if len(content) > MAX_BYTES:
        raise ValueError('CSV exceeds the 5 MB limit.')
    try:
        frame = pd.read_csv(BytesIO(content), encoding='utf-8-sig')
        if len(frame) > MAX_DAYS * 48:
            raise ValueError(f'Use at most {MAX_DAYS} complete days.')
        frame = validate_prices(frame)
    except (UnicodeError, pd.errors.ParserError, TypeError) as error:
        raise ValueError(f'Cannot read this CSV: {error}') from error
    if len(frame) < 96:
        raise ValueError('Provide at least two complete days: one warm-up day and one analysis day.')
    frame['observed_price'] = frame.price_aud_mwh.shift(1)
    return frame


def usable_prices(frame):
    return frame.iloc[48:].copy()


def load_default():
    paths = [ROOT / 'data' / name for name in (
        'NSW1_2025_30min.csv', 'NSW1_2026_Q1_30min.csv',
        'NSW1_2026_Q2_SEALED_30min.csv', 'NSW1_2026_Q3_ROUND2_AUDIT_30min.csv',
        'NSW1_2026_OctNov_ROUND3_AUDIT_30min.csv')]
    frame = validate_prices(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))
    frame['observed_price'] = frame.price_aud_mwh.shift(1)
    return frame


def load_model(seed=7):
    if seed not in SEEDS:
        raise ValueError('Bundled seeds are 7, 19 and 42.')
    return json.loads((ROOT / f'models/n3/dqn_seed_{seed}.json').read_text())


def training_parts(frame=None):
    if frame is None:
        frame = load_frame()
        return frame, partition(frame, 'train'), partition(frame, 'validation'), partition(frame, 'gate')
    if len(frame) < 90 * 48:
        raise ValueError('Training requires at least 90 complete days; a year or more is preferable.')
    usable = usable_prices(frame)
    days = usable.timestamp.dt.normalize().unique()
    a, b = int(len(days) * .70), int(len(days) * .85)
    dates = usable.timestamp.dt.normalize()
    return (frame, usable[dates < days[a]],
            usable[(dates >= days[a]) & (dates < days[b])], usable[dates >= days[b]])


def describe_part(frame):
    return {'start': str(frame.timestamp.iloc[0]), 'end': str(frame.timestamp.iloc[-1]),
            'days': len(frame) // 48, 'rows': len(frame), 'sha256': digest(frame)}


def backtest(frame, part, model):
    if part.empty or not np.isfinite(part.observed_price).all():
        raise ValueError('Select complete days after the warm-up day.')
    log = rollout(frame, part, model, Battery())
    assert_physics(log)
    return log


def assert_physics(log):
    b = Battery()
    if not np.isfinite(log.select_dtypes(include='number')).all().all():
        raise ValueError('Simulation produced non-finite values.')
    if log.grid_mw.abs().max() > b.power_mw + 1e-7:
        raise ValueError('Power limit violated.')
    if log.soc.min() < b.soc_min - 1e-7 or log.soc.max() > b.soc_max + 1e-7:
        raise ValueError('SOC limit violated.')
    ends = log.groupby(['seed', log.timestamp.dt.date]).tail(1)
    if (ends.energy_mwh - b.initial_energy).abs().max() > 1e-7:
        raise ValueError('Daily terminal energy constraint violated.')


def summary(log):
    result = metrics(log)
    seeds = log.seed.nunique()
    result.update(revenue_aud=float(log.revenue_aud.sum() / seeds),
                  degradation_aud=float(log.degradation_aud.sum() / seeds),
                  grid_throughput_mwh=float(log.grid_mw.abs().sum() * .5 / seeds),
                  days=int(log.timestamp.dt.date.nunique()), seeds=int(seeds))
    return result


def result_zip(log, metadata, model=None):
    output = BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('dispatch.csv', log.to_csv(index=False))
        archive.writestr('metrics.json', json.dumps(summary(log), indent=2, allow_nan=False))
        archive.writestr('run.json', json.dumps(metadata, indent=2, allow_nan=False))
        if model is not None:
            archive.writestr('model.json', json.dumps(model, indent=2, allow_nan=False))
    return output.getvalue()


def train_run(output, csv=None, seeds=(7,)):
    from .train_factorial import train

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    uploaded = read_prices(Path(csv).read_bytes()) if csv else None
    frame, training, validation, test = training_parts(uploaded)
    metadata = {
        'algorithm': 'original N3', 'n_step': 3, 'per': False, 'episodes': 160,
        'data_source': 'user CSV' if csv else 'bundled NSW1',
        'parts': {name: describe_part(part) for name, part in
                  [('train', training), ('validation', validation), ('test', test)]},
        'test_role': 'chronological evaluation; not used for checkpoint selection' if csv
                     else 'known 2026 Q1 development data, not a fresh holdout',
        'seeds': list(seeds),
    }
    (output / 'run.json').write_text(json.dumps(metadata, indent=2))
    logs = []
    for seed in seeds:
        print(f'Training seed {seed}: 160 episodes', flush=True)
        model = train(frame, training, validation, seed=seed, n_step=3, per=False)
        if csv:
            model['selected_on'] = 'uploaded chronological validation split: cumulative net return'
        model['run'] = metadata
        (output / f'model_seed_{seed}.json').write_text(json.dumps(model, indent=2, allow_nan=False))
        pd.DataFrame(model['history']).to_csv(output / f'history_seed_{seed}.csv', index=False)
        logs.append(backtest(frame, test, model))
    log = pd.concat(logs, ignore_index=True)
    log.to_csv(output / 'dispatch.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(summary(log), indent=2, allow_nan=False))
    with zipfile.ZipFile(output / 'results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.suffix != '.zip':
                archive.write(path, path.name)
    print('Training and evaluation complete.', flush=True)
    return metadata
