# Research history

The app defaults to the **original N3** chosen by the project owner. That choice
is a working research baseline, not a claim that it passed every historical
promotion gate. Earlier studies used a strict rule: archive a candidate if any
monitored metric regressed. In particular, N3 improved return but still had risk
tradeoffs relative to one-step DQN.

| Study | Notes |
|---|---|
| First round: mask, historical features, training budget | [Results](research/ROUND1_RESULTS.md) |
| Dueling and 64–64 width, tested independently | [Results](research/ROUND2_ARCHITECTURE_RESULTS.md) |
| Partial-power actions | [Results](research/ROUND3_PARTIAL_POWER_RESULTS.md) |
| 3-step, PER and their interaction | [Results](research/ROUND4_FACTORIAL_RESULTS.md) |
| N3 reward/selection controls | [Results](research/ROUND5_N3_CONTROLS_RESULTS.md) |
| Terminal urgency and invalid-action controls | [Results](research/ROUND6_TERMINAL_RESULTS.md) |
| High-price charging diagnosis | [Diagnosis](research/HIGH_PRICE_DIAGNOSIS.md) |
| Huber δ=5 and signed-log price input | [Results](research/ROUND7_HUBER_LOG_RESULTS.md) |
| Later non-greedy trajectory truncation | [Results](research/ROUND8_TRACE_CUT_RESULTS.md) |

The linked notes are historical Chinese research reports. Their mentions of
experimental pages, original relative paths and promotion status refer to the
archived research application. They do not describe additional switches in the
published N3 app. That application, source, protocols, checkpoints, dispatch logs,
metrics and validation records are preserved in the `research-archive` asset on
the [v1.0.0 release](https://github.com/Matt1919/bess-dqn-lab/releases/tag/v1.0.0).
See the asset checksum alongside the archive before extracting it.

The last truncation candidate reduced mean pooled return by about 7.88% and
worsened risk despite a slightly lower correction rate. It is not the model
shipped as the default. Failed experiments are retained for inspection.
