# Model card: original N3

**Purpose:** reproducible battery-arbitrage research, historical analysis and
portfolio demonstration. Retained by the project owner as the working N3
baseline; not a claim of universal improvement or production readiness.

## Model

| Item | Value |
|---|---|
| Algorithm | Double DQN, uniform replay, three-step return |
| Network | 5 → 32 → 32 → 3, ReLU hidden activations, 1,347 parameters |
| Input | SOC, standardized previous price, sine/cosine time, remaining-day fraction |
| Actions | 0, +10 MW charge, −10 MW discharge |
| Policy | Greedy argmax at evaluation; no action mask |
| Battery | 40 MWh / 10 MW, 20–80% SOC, 95% charge and discharge efficiency |
| Daily boundary | Start and end at 20 MWh; physical projection enforces reachability |
| Cost | A$1.10/MWh of absolute AC-side throughput |
| Reward | Net operating cashflow, divided by training price standard deviation × 10 MW × 0.5 h |
| Training | 160 sampled daily episodes per seed, 7,680 environment steps |
| Optimizer | Adam, learning rate 0.001, batch 64, Huber δ=1, gradient norm clip 5 |
| Target network | Hard copy every five episodes; γ=0.99 |
| Exploration | max(0.05, 1 − episode/(160×0.8)) |
| Replay | Capacity 20,000; uniform paired sampling; 3,807 optimizer updates |
| Checkpoint | Highest cumulative validation return, evaluated every ten episodes |
| Seeds | 7, 19, 42; default 7 is a fixed display choice, not best-test selection |

Original source, weights and data hashes are in
[`baseline_manifest.json`](models/n3/baseline_manifest.json). Weights are plain
JSON, loaded with NumPy for inference, not executable pickle files. The published
app reuses the original algorithm code; it adds data handling and presentation.

## Evidence and limitations

See [Results](docs/RESULTS.md). All reported 2026 data are previously inspected
development periods. N3 has return/risk tradeoffs relative to one-step DQN.
About 48.47% of requests are corrected by the battery constraints in the pooled
evaluation. A feasible physical output does not mean the requested action was
well learned. The `forced_restoration` diagnostic means no exact discrete action
was feasible under the helper's reachability calculation; it does not label every
interval in which terminal restoration influenced dispatch.

No continuous power actions, learned price forecast, FCAS, network constraints,
live bidding, capacity fade, detailed degradation, outages, capex or financial
valuation are modeled. Fixed 30-minute averaged prices cannot reproduce actual
five-minute dispatch opportunities. Transfer to another region or battery is not
validated. Custom CSV training keeps the same battery and hyperparameters.

Q values are normalized discounted-return estimates, not currency or calibrated
probabilities. Predictions and operating returns can be wrong. This software is
not connected to live equipment. Code and bundled weights use the MIT license;
prices have [separate terms](DATA_LICENSE.md).
