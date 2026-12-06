# Independent DQN: controlled round-one changes

## Scope and provenance

This project extracts the battery Double-DQN from `bess-dispatch-lab`, commit
`52da38245dd7109d3b405d81b999bedbddd25030`. It contains no MPC controller,
price-forecast fitter, economic scenario calculator or scipy optimizer dependency.
`dqnlab/core.py` preserves the source battery physics. Original NSW 2025 DQN
weights and recorded November–December metrics remain under `artifacts/original/`.

Before modification, those weights must reproduce the old metrics. The extracted
trainer must also reproduce **every selected network weight and checkpoint episode**
for seeds 7, 19 and 42. A fresh baseline is not called an improvement.

## Fixed comparison protocol

The full protocol is saved in `protocol.json` before training or new-period
performance inspection. Its hash and source-code hashes are stored per experiment.

| Role | Period | Use |
| --- | --- | --- |
| Training | 8 January–31 August 2025 | Same prices for every candidate; first seven days provide history |
| Checkpoint validation | September–October 2025 | Maximum cumulative validation return, evaluated every ten episodes |
| Historical replay | November–December 2025 | Previously inspected; descriptive, not a fresh test |
| Development gate | January–March 2026 | Decide whether a single change is retained or archived |
| Sealed audit | April–June 2026 | Open once after all gate decisions; no further tuning |

The development gate is repeatedly used for a fixed sequence of three changes;
it is not an untouched test set. Audit prices are downloaded and structurally
validated beforehand, but `load_frame()` excludes them until explicit audit opening.
This is a workflow seal, not cryptographic access control. The chosen configuration
and gate-decision hashes are written before reading audit prices. All archived
variants are subsequently audited for transparency, but cannot be promoted by
their audit performance. An audit regression may veto promotion; it cannot select
a different new candidate. No post-audit retuning is performed within this round.

## Unchanged model and training parameters

40 MWh nameplate / 10 MW; one-way efficiencies 95%; SoC 20–80%; each day starts
and ends at 50%; half-hour control blocks. Reward is electricity revenue minus
AUD 1.1/MWh AC-throughput proxy. No revised financial objective is introduced.

Double DQN, hidden layers 32–32, three outputs for intent powers 0 / +10 / −10 MW,
Adam learning rate 0.001, gamma 0.99, batch 64, replay capacity 20,000, Huber loss,
gradient norm clip 5. Target network hard-update every five episodes. Original
state: SoC, previous completed block price normalized by training mean/std,
time sine/cosine, and fraction of day remaining. No current/future settlement
price enters the decision. Actual settlement price determines the subsequent reward.

Baseline 160 episodes means 160 randomly sampled full-day trajectories, or 7,680
environment steps—not 160 passes over the full training year. Sampled dates,
unique-day coverage, selected checkpoint and diagnostic training histories are saved.

## One change per candidate

### A1: feasible-action handling

The network retains three outputs, features, reward and training budget. Greedy
and exploratory actions are restricted to fixed-power intents whose execution
requires no physical/terminal projection. Next-state Double-DQN argmax is masked
too; masking only deployment would leave the learning target inconsistent.

If all fixed intents are infeasible, only index 0 is retained as a documented
mandatory-restoration fallback: the battery transition maps zero intent to the
smallest necessary feasible correction. Such an action remains counted in the
raw projection rate. No zero-projection claim is manufactured by relabeling
projected power as the original request. Forced fallback and other projections
are reported separately. The unchanged safety layer still checks every action.

For each seed, the original random stream consumes the same day, exploration and
replay-index draws. A separate deterministic stream chooses uniformly from feasible
actions. Thus action masking does not inadvertently change sampled training days
or replay indices. Experiences still differ because the policy changes.

The target is:

`y = reward + 0.99 * (1 - done) * Q_target(next_state, argmax_valid Q_online(next_state))`.

### A2: five additional past-price features

Only state information changes: previous-block price change, trailing 24-hour
mean, trailing 24-hour standard deviation, previous price relative to that mean,
and previous-day same-slot price. All are computed strictly before the decision
and scaled by unchanged training-set price statistics. Input size becomes 10;
the hidden layers, three actions, reward and optimizer settings remain unchanged.
The necessary input-layer dimensional change is part of the feature treatment,
not a separate hidden-layer capacity sweep. No forecast model is added.

### A3: training budget only

Increase 160 to 640 episodes (30,720 environment steps). Keep the baseline
exploration schedule: epsilon reaches its 0.05 floor after 128 episodes in both.
The initial 160 episodes share the same sampling/update sequence for a fixed
configuration/seed. Checkpoint selection still uses only 2025 validation returns.
Do not simultaneously slow epsilon decay, change learning rate or widen the network.

Each candidate starts from the last accepted **configuration**, trained from
scratch with the paired seeds. An archived candidate is never used as a parent.
This preserves a single changed factor while allowing genuinely accepted changes
to accumulate. All three planned changes are tried; no extra result-driven search
is added in this round.

## Acceptance and archive rules

Metrics are fixed before outcomes: mean and minimum seed total return, population
standard deviation across seed returns, worst daily return, mean of the worst
5% of seed-day returns, largest per-seed daily cumulative drawdown from an initial
zero balance, and raw projection rate. Tail risk pools seed-day observations for
description; it does not treat three seeds as independent market histories.

Any monitored worsening (beyond floating-point tolerance) archives the candidate.
Promotion additionally needs at least 1% higher mean return, no physical invariant
violation, and a positive lower 95% bound from a paired seven-day circular block
bootstrap of seed-mean daily differences (2,000 resamples, seed 2026).
Three training seeds and a short development period limit inference. This is a
conservative engineering gate, not proof of universal statistical superiority.

## Interpretation limits

Passing code tests checks accounting and implementation; it does not establish
policy quality. Lower projection rate alone is not success. Higher average return
with worse losses or seed stability is a tradeoff and must remain archived.

Training-period feature scales can be affected by extreme prices; this round
does not change their normalization or introduce reward clipping. Q values are
discounted, reward-normalized estimates, not a price forecast or guaranteed AUD
profit. TD loss or Q magnitude alone is not a performance score.

The simulator still assumes final/revised past-block prices become available at
the next decision. It omits actual bid timing, publication vintages, network/FCAS
constraints and hardware dispatch. Results are research backtests only.
