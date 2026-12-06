# Method

The policy sees five values: SOC, standardized previous settlement price,
sin(2πt/48), cos(2πt/48), and (48−t)/48. A 5–32–32–3 ReLU network scores idle,
charge and discharge requests. Evaluation uses the largest Q value, without an
action mask. A separate physical transition projects the request onto battery
limits and the set of energies that can still reach the daily target.

Positive AC power imports energy. At every interval:

```text
cashflow = −grid_power × 0.5 h × settlement_price
throughput_cost = abs(grid_power) × 0.5 h × A$1.10/MWh
reward = (cashflow − throughput_cost) / reward_scale
```

For a replay segment of actual length k ≤ 3, Double DQN uses:

```text
y = sum(j=0..k−1, gamma^j × reward[t+j])
    + gamma^k × (1−done) × Q_target(next_state, argmax_a Q_online(next_state,a))
```

The day-end queue is flushed with two-step and one-step tails; terminal states
do not bootstrap. Replay remains uniform; no PER, trajectory cut, price-log
transform, action penalty, wider network or dueling head is enabled. Optimization
minimizes standard Huber loss with δ=1. The detailed fixed protocol is preserved
in [`protocol_round4.json`](../protocol_round4.json).

The original implementation is intentionally reused. New code handles validated
inputs, independent training processes, output packaging and presentation.
Comments explain units or non-obvious constraints; they do not narrate routine
Python statements. Frozen research code is retained for exact reproducibility.

## Metric definitions

- Net operating return: cashflow minus throughput cost; mean of per-seed totals
  when multiple seeds are present. This excludes project-level financial costs.
- Maximum drawdown: largest peak-to-trough fall in cumulative **daily** return,
  starting from zero; take the largest value across seeds. It is not intraday drawdown.
- Worst day: minimum seed-day return across all evaluated seeds and days.
- Worst 5% mean: mean of the lowest ceil(5%×seed-days) daily returns.
- Correction rate: fraction of requests with |requested − actual power| > 1e−6 MW.
- Throughput: sum of absolute AC power × 0.5 h, including both charge and discharge.

Historical notes and negative results are linked from [Research history](EXPERIMENTS.md).
