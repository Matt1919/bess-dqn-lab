# Training

The app and CLI call the original `dqnlab.train_factorial.train` with `n_step=3`
and `per=False`. It is not a new implementation of N3. Architecture, optimizer,
reward, action set, replay sampling, epsilon schedule and 160-episode budget are
fixed. See the [model card](../MODEL_CARD.md).

## Default reproduction

```bash
python -m pip install -r requirements-train.txt
python -m dqnlab.cli train --seeds 7 19 42 --output runs/reproduce
python scripts/verify_release.py --training-run runs/reproduce
```

Training dates: 2025-01-08 through 2025-08-31. Checkpoint validation: September–
October 2025. Evaluation output: January–March 2026, which is already known
development data. The larger January–November backtest is run by the verification
script using the frozen models. Training never selects a checkpoint on 2026 prices.

## Your CSV

```bash
python -m dqnlab.cli train --csv prices.csv --seeds 7 --output runs/my-market
```

The same algorithm and battery are used. One complete day is warm-up, then the
remaining days are split chronologically 70/15/15. The app displays boundaries
before training. Mean, standard deviation and reward scaling use the training
split only; validation return selects the checkpoint. The final segment is not
sampled for training or checkpoint selection.

Reusing test outputs for manual tuning makes that segment development data. A
single seed or short date range is not adequate evidence of robustness.

## Outputs

- `model_seed_*.json`: weights, training history, selected episode, sampled days,
  normalization, battery, algorithm settings and run metadata.
- `history_seed_*.csv`: validation return, sampled training-day return and learning
  diagnostics every ten episodes. Training-day return is noisy because the day
  and exploratory actions change; it is not a full-training-period performance curve.
- `dispatch.csv`: evaluated half-hour schedules for each seed.
- `metrics.json`: aggregate operating-return, correction and risk metrics.
- `run.json`: source type, seed list, split timestamps, row counts and data hashes.
- `results.zip`: all of the above, generated from the actual new run.

Do not overwrite `models/n3` with custom weights. Original models remain the
default; newly trained models are displayed and exported as separate results.

## Execution

The UI uses an isolated CPU worker process so that PyTorch's global random seed
cannot be changed by another user's training job. A process-wide lock admits one
UI training job at a time, with a 15-minute timeout. Temporary files are cleaned
after the worker exits. CLI runs use explicit new output directories.

Exact matching was checked on the reference environment. Other hardware and
dependency versions may change floating-point training results; the verification
script fails visibly rather than claiming an exact match when one is absent.
