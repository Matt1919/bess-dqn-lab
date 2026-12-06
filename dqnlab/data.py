"""Fixed data partitions. Audit prices are loaded only with an explicit flag."""
from pathlib import Path
import hashlib
import pandas as pd
from .core import validate_prices

ROOT = Path(__file__).resolve().parents[1]


def digest(frame):
    df = validate_prices(frame)
    content = '\n'.join(f'{t.isoformat(timespec="seconds")},{p:.8f}' for t,p in zip(df.timestamp,df.price_aud_mwh))
    return hashlib.sha256(content.encode()).hexdigest()


def load_frame(include_audit=False):
    paths = [ROOT/'data/NSW1_2025_30min.csv', ROOT/'data/NSW1_2026_Q1_30min.csv']
    if include_audit:
        paths.append(ROOT/'data/NSW1_2026_Q2_SEALED_30min.csv')
    frame = validate_prices(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))
    frame['observed_price'] = frame.price_aud_mwh.shift(1)
    return frame


def partition(frame, name):
    boundaries = {'train':('2025-01-08','2025-09-01'), 'validation':('2025-09-01','2025-11-01'),
                  'historical':('2025-11-01','2026-01-01'), 'gate':('2026-01-01','2026-04-01'),
                  'audit':('2026-04-01','2026-07-01')}
    a,b = boundaries[name]
    part = frame[(frame.timestamp>=a)&(frame.timestamp<b)].copy()
    if len(part) != (pd.Timestamp(b)-pd.Timestamp(a)).days*48:
        raise ValueError(f'Incomplete {name} period')
    return part
