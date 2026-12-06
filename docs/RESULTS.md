# Results and release verification

This release keeps **original N3**. It adds a usable data/training interface and
documentation without changing the chosen policy. Evaluation below covers the
known January–November 2026 NSW1 period, 334 days and seeds 7, 19, 42.

| Metric | Original and published N3 | Difference |
|---|---:|---:|
| Mean operating return | A$446,968.6684 | 0 |
| Minimum seed total | A$364,876.9736 | 0 |
| Seed-total standard deviation | A$58,493.5439 | 0 |
| Worst seed-day | −A$1,160.8954 | 0 |
| Worst 5% seed-day mean | −A$437.1478 | 0 |
| Maximum daily-equity drawdown | A$1,760.8974 | 0 |
| Action correction rate | 48.46556886% | 0 |
| No-exact-action diagnostic rate | 0.11227545% | 0 |
| Correction outside that diagnostic | 48.35329341% | 0 |

Machine-readable values: [`verification.json`](verification.json).

## Checks performed

- Frozen source/data/model checksums are checked against the release manifest.
- All three default seeds were trained again with 160 episodes each. Layers,
  histories, chosen episodes, sampled dates, scalers and update counts matched
  the retained artifacts exactly on the reference machine.
- The full saved-model pooled backtest reproduced all nine recorded metrics.
- Automated tests cover invalid uploads, negative prices, warm-up, chronological
  splits, lagged decision information, accounting, battery constraints, archive
  downloads, bilingual UI navigation and actual custom-data training.
- Real-browser checks exercised file selection, invalid CSV handling, result ZIP
  downloads and a default-data training run. Its downloaded seed-7 weights matched
  the original weights.
- Browser Python (Pyodide 0.29.5, NumPy 2.2.5, pandas 2.3.3) reproduced all nine
  metrics across the three seeds with zero difference. See
  [browser verification](web-verification.json), [browser-demo checks](web-browser-check.json)
  and [Streamlit checks](app-browser-check.json).

The default screen displays seed 7 over January only. Its total will differ from
the three-seed, eleven-month summary above. The default choice is fixed rather
than selected for the highest test return.

## Interpretation

This verifies that publishing did not change N3 performance. It does **not**
prove that N3 is deployable, that it dominates one-step DQN on all metrics, or
that observed returns will recur. Later single-factor candidates were archived
when monitored metrics regressed. No optimization gains are claimed for this
release. Full study context is in [Research history](EXPERIMENTS.md).

Known weaknesses: high action correction, only three seeds, repeated use of the
same development periods, no live bid/dispatch model, simplified throughput cost,
fixed battery configuration and no external-market validation. The data are
historical revised prices. Profitability after capital and operating costs has
not been established.
