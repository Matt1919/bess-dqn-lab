# BESS DQN Lab

Battery dispatch with a reproducible **3-step Double DQN (N3)**, real Australian
electricity prices, and an interactive Streamlit app.

[Online demo](https://matt1919.github.io/bess-dqn-lab/) · [中文说明](README.zh-CN.md) · [Quick start](docs/QUICKSTART.md) ·
[Model card](MODEL_CARD.md) · [Results](docs/RESULTS.md)

Use the bundled model immediately, upload a price CSV for analysis, or train new
weights with the original N3 trainer. No API key or market-data account is needed.

The online demo runs the original Python inference in your browser through
Pyodide. It supports default data, your CSV, interactive charts and ZIP downloads.
The first visit downloads a Python runtime and may take a moment. Full PyTorch
training is available in the local Streamlit app and CLI, not in the browser demo.

![Default N3 demo](docs/images/demo.png)

## Recorded runs

Every 30 minutes N3 uses the previous interval’s price, battery charge and time of day to choose whether to charge, discharge or hold. Over 334 days of NSW1 prices (January–November 2026), the three training seeds averaged **A$446,968.67** in net operating return, **34.62% above** a fixed price rule (A$332,022.58). Battery constraints adjusted **48.47%** of N3’s power requests on average.

The rule charges below the training-period 25th price percentile, discharges above the 75th, and holds otherwise. Both strategies use the same battery and pay A$1.10 per MWh charged or discharged. The replay period was used during development. Returns exclude trading fees, fixed operating costs and capital costs.

**One day of dispatch:** price available to the agent, executed power and SOC.
Seed 7, 21 July 2026, selected as the day closest to that seed's median daily return.

![N3 daily dispatch: observed and settlement prices, charge/discharge power and SOC](docs/images/n3-daily-dispatch.png)

**Full-period results:** all three seeds are shown, including their variation and
the remaining 48.47% action-correction rate.

![N3 cumulative operating return across three seeds](docs/images/n3-operating-value.png)

**Training and risk:** the saved validation curves show checkpoint selection;
the risk figures summarize the 334-day replay, not the validation period.

![N3 saved training curves and downside-risk metrics](docs/images/n3-training-and-risk.png)

Read [costs and physical assumptions](docs/COSTS_AND_ASSUMPTIONS.md) for what the
return includes, or [open the interactive demo](https://matt1919.github.io/bess-dqn-lab/).
Figure provenance and checks are in [showcase verification](docs/showcase-verification.json).

## What you can do

- **Demo:** inspect price, requested/actual power, SOC, return and Q values.
- **Upload:** validate a 30-minute price CSV and backtest the pretrained policy.
- **Train:** use the bundled dataset or your CSV; download new weights, learning
  history, time splits, dispatch and metrics. Each seed runs 160 episodes.
- **Reproduce:** verify all three retained seeds and the original recorded results.

The battery is fixed at **40 MWh / 10 MW** with daily energy restoration. This is
a research and backtesting tool, not a live controller or an investment forecast.

## Run locally

Python **3.11** is the reference environment. In a terminal inside this repository:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the address printed by Streamlit, usually `http://localhost:8501`.
Training needs one additional dependency:

```bash
python -m pip install -r requirements-train.txt
```

For a CPU-only PyTorch installation, see [Quick start](docs/QUICKSTART.md).
The default demo and CSV analysis do not need PyTorch. On a hosted instance that
does not install it, the Train page provides the local training instructions.

## Train or analyze from the terminal

```bash
# Original data, one seed; output must be a new directory
python -m dqnlab.cli train --seeds 7 --output runs/my-n3

# Reproduce all three original N3 runs
python -m dqnlab.cli train --seeds 7 19 42 --output runs/reproduce
python scripts/verify_release.py --training-run runs/reproduce

# Your data, chronological train/validation/test split
python -m dqnlab.cli train --csv prices.csv --seeds 7 --output runs/custom

# Pretrained N3 on your data; this does not fit new weights
python -m dqnlab.cli analyze --csv prices.csv --output analysis.zip
```

## CSV format

```csv
timestamp,price_aud_mwh
2026-01-01 00:00:00,85.20
2026-01-01 00:30:00,72.10
```

Use **complete days, 30-minute intervals, AUD/MWh, fixed AEST (UTC+10)** without
timezone suffixes. Negative prices are valid. The first complete day is reserved
for lagged-price history. Analysis requires at least two complete days; training
requires at least 90, and longer coverage is preferable. The UI accepts up to
5 MB / 1,826 days. See the [format guide](docs/DATA_FORMAT.md) and
[working example](data/examples/nsw1_week.csv).

## Baseline and limitations

The published trainer, inference, replay and battery code are reused unchanged.
The three bundled model files are byte-for-byte copies of the retained N3 runs.
New modules handle uploads, training jobs, reporting and the interface.

For **January–November 2026**, across seeds 7, 19 and 42:

| Metric | Original N3 | Published baseline |
|---|---:|---:|
| Mean net operating return | A$446,968.67 | A$446,968.67 |
| Maximum daily-equity drawdown across seeds | A$1,760.90 | A$1,760.90 |
| Action correction rate | 48.4656% | 48.4656% |
| Worst seed-day return | −A$1,160.90 | −A$1,160.90 |

These prices have already been inspected during development. They are **not a
fresh holdout**. N3 was retained as a research baseline; it did not dominate the
one-step baseline on every historical risk metric. A high correction rate remains
an unresolved limitation, and no live-market performance is claimed.

Exact retraining was reproduced on the original machine. Hosted Linux and Windows
runners complete training but can produce different weights; the strict CI
retraining audit reports this as a failure, not a pass. It preserves comparison
artifacts and never replaces the default models. See [reproducibility limits](docs/REPRODUCIBILITY.md).

Return deducts a simple A$1.10/MWh AC-throughput cost. It excludes capital costs,
fixed O&M, bidding/settlement fees, taxes, outages and a detailed aging model.
This app uses lagged observed prices; it is not a price-forecasting product.
See [Results](docs/RESULTS.md), [Method](docs/METHOD.md), and
[machine-readable verification](docs/verification.json).

## Project layout

```text
app.py                 Streamlit interface (English / Chinese)
dqnlab/                original N3 components + app/CLI helpers
models/n3/             saved weights, metrics and baseline hashes
data/                  real NSW1 prices, provenance and upload example
scripts/               reproducibility checks
tests/                 data, physics, UI and training checks
docs/                  usage, method, results and research notes
```

Run checks with `python -m unittest discover -s tests -v`. Training checks are
skipped if PyTorch is not installed. Full evidence for the earlier experiments is
preserved separately; see [Research history](docs/EXPERIMENTS.md).

## Data, privacy and license

Prices are from the **Australian Energy Market Operator (AEMO)**. Bundled data
include source URLs and raw-file hashes. Five-minute prices are averaged into
30-minute blocks; see [Data card](DATA_CARD.md) and [data terms](DATA_LICENSE.md).

In the GitHub Pages demo, CSV analysis stays in the visitor's browser. In the
Streamlit app, CSVs are processed on the machine running that app. Training files use
temporary directories and are removed when the job exits; session results remain
in memory while that session exists. The app does not commit uploads, and does
not provide durable online storage. Run locally for private data.

Code and bundled model weights: **[MIT](LICENSE)**. AEMO prices have separate
attribution and are not relicensed as MIT. This project is not endorsed by AEMO
or UNSW. Citation metadata are in [CITATION.cff](CITATION.cff).
