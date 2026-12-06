import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from dqnlab.core import Battery, synthetic_prices
from dqnlab.data import ROOT
from dqnlab.workbench import (MAX_BYTES, assert_physics, backtest, load_model, read_prices,
                             result_zip, summary, training_parts, usable_prices)


def encoded(frame):
    return frame.to_csv(index=False).encode()


class DataTests(unittest.TestCase):
    def test_negative_prices_and_warmup(self):
        frame = synthetic_prices(days=3)
        frame.loc[48, 'price_aud_mwh'] = -500
        parsed = read_prices(encoded(frame))
        usable = usable_prices(parsed)
        self.assertEqual(len(usable), 96)
        self.assertEqual(usable.iloc[0].observed_price, frame.iloc[47].price_aud_mwh)
        self.assertEqual(usable.iloc[0].price_aud_mwh, -500)

    def test_rejects_invalid_time_and_price_series(self):
        frame = synthetic_prices(days=3)
        fixtures = [frame.iloc[1:], frame.drop(index=60), frame.iloc[::-1], frame.iloc[:48],
                    frame.rename(columns={'price_aud_mwh': 'price'})]
        duplicate = frame.copy()
        duplicate.loc[60, 'timestamp'] = duplicate.loc[59, 'timestamp']
        fixtures.append(duplicate)
        for price in [np.nan, np.inf, -np.inf]:
            bad = frame.copy()
            bad.loc[80, 'price_aud_mwh'] = price
            fixtures.append(bad)
        aware = frame.copy()
        aware['timestamp'] = aware.timestamp.dt.tz_localize('Australia/Brisbane')
        fixtures.append(aware)
        for bad in fixtures:
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    read_prices(encoded(bad))

    def test_upload_limit(self):
        with self.assertRaisesRegex(ValueError, '5 MB'):
            read_prices(b'x' * (MAX_BYTES + 1))

    def test_custom_split_is_chronological_with_lagged_context(self):
        frame = read_prices(encoded(synthetic_prices(days=90)))
        _, train, validation, test = training_parts(frame)
        self.assertLess(train.timestamp.max(), validation.timestamp.min())
        self.assertLess(validation.timestamp.max(), test.timestamp.min())
        self.assertEqual(len(train) + len(validation) + len(test), 89 * 48)
        for part in [train, validation, test]:
            self.assertEqual(part.observed_price.iloc[0], frame.price_aud_mwh.iloc[part.index[0]-1])

    def test_short_training_data_rejected(self):
        with self.assertRaisesRegex(ValueError, '90'):
            training_parts(read_prices(encoded(synthetic_prices(days=89))))

    def test_default_split_preserves_original(self):
        _, train, validation, test = training_parts()
        self.assertEqual(str(train.timestamp.iloc[0]), '2025-01-08 00:00:00')
        self.assertEqual(str(validation.timestamp.iloc[0]), '2025-09-01 00:00:00')
        self.assertEqual(str(test.timestamp.iloc[0]), '2026-01-01 00:00:00')


class ModelTests(unittest.TestCase):
    def test_frozen_baseline_files(self):
        manifest = json.loads((ROOT / 'models/n3/baseline_manifest.json').read_text())
        for name, expected in manifest['sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected, name)

    def test_accounting_constraints_and_download(self):
        frame = read_prices(encoded(synthetic_prices(days=4)))
        model = load_model(7)
        log = backtest(frame, usable_prices(frame), model)
        assert_physics(log)
        np.testing.assert_allclose(log.net_aud, -log.grid_mw * .5 * log.price_aud_mwh - log.grid_mw.abs() * .5 * 1.1)
        self.assertAlmostEqual(summary(log)['mean_return'], log.net_aud.sum())
        archive = zipfile.ZipFile(io.BytesIO(result_zip(log, {'source': 'test'}, model)))
        self.assertEqual(set(archive.namelist()), {'dispatch.csv', 'metrics.json', 'run.json', 'model.json'})
        self.assertEqual(json.loads(archive.read('model.json'))['layers'], model['layers'])

    def test_current_settlement_price_does_not_enter_current_action(self):
        frame = read_prices(encoded(synthetic_prices(days=3)))
        original = backtest(frame, usable_prices(frame), load_model())
        changed = frame[['timestamp', 'price_aud_mwh']].copy()
        changed.loc[48, 'price_aud_mwh'] += 5000
        changed = read_prices(encoded(changed))
        altered = backtest(changed, usable_prices(changed), load_model())
        self.assertEqual(original.action.iloc[0], altered.action.iloc[0])
        self.assertEqual(original.q_selected.iloc[0], altered.q_selected.iloc[0])
        self.assertEqual(original.decision_price_aud_mwh.iloc[0], altered.decision_price_aud_mwh.iloc[0])


class AppTests(unittest.TestCase):
    def test_demo_navigation_languages_and_q_inspection(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=40).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        next(s for s in app.selectbox if s.label == 'Model seed').set_value(19).run()
        app.slider[0].set_value(47).run()
        self.assertFalse(app.exception)
        for page in ['Upload / 上传分析', 'Train / 训练', 'Model / 模型说明']:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
        app.sidebar.selectbox[0].set_value('中文').run()
        self.assertFalse(app.exception)
        app.sidebar.radio[0].set_value('Demo / 默认演示').run()
        self.assertEqual(app.metric[0].label, '净运行收益')


if __name__ == '__main__':
    unittest.main()
