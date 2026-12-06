import importlib.util
import unittest

from dqnlab.core import synthetic_prices
from dqnlab.jobs import run_training
from dqnlab.workbench import read_prices, training_parts


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Install requirements-train.txt')
class TrainingTests(unittest.TestCase):
    def test_uploaded_training_generates_model_and_uses_training_only_scaler(self):
        frame = synthetic_prices(days=90)
        frame.loc[75*48:, 'price_aud_mwh'] += 5000
        content = frame.to_csv(index=False).encode()
        _, train, validation, test = training_parts(read_prices(content))
        result = run_training(content, seeds=(7,), timeout=240)
        model = result['models'][0]
        self.assertEqual(model['n_step'], 3)
        self.assertFalse(model['per'])
        self.assertEqual(model['optimizer_updates'], 3807)
        self.assertEqual(model['environment_steps'], 7680)
        self.assertEqual(model['price_mean'], float(train.price_aud_mwh.mean()))
        self.assertEqual(model['selected_episode'], max(model['history'], key=lambda h: h['validation_net_aud'])['episode'])
        self.assertEqual(result['log'].timestamp.min(), test.timestamp.min())
        self.assertEqual(result['log'].timestamp.max(), test.timestamp.max())
        self.assertTrue(all(str(train.timestamp.min().date()) <= day <= str(train.timestamp.max().date())
                            for day in model['sampled_training_days']))
        self.assertGreater(len(result['archive']), 10000)


if __name__ == '__main__':
    unittest.main()
