# Costs and physical assumptions

This describes the **released original N3**, not experimental cost models in
other projects. The README figures reuse its saved weights. No model or training
settings were changed to prepare the showcase.

## What the simulator includes

| Item | Released setting |
|---|---|
| Nameplate energy / AC power | 40 MWh / 10 MW |
| SOC range | 20–80%, or 8–32 MWh; usable energy window 24 MWh |
| Charge / discharge efficiency | 95% each; round-trip efficiency 90.25% |
| Daily energy boundary | Start and finish at 20 MWh (50% SOC) |
| Control interval | 30 minutes, fixed AEST (UTC+10) |
| Requested actions | Idle, +10 MW charge, −10 MW discharge |
| Physical execution | Requests projected onto power, SOC and terminal-reachability constraints; executed power can be partial |
| Price input | Previous completed interval's price; no learned forecast or future settlement price |
| Wear proxy | A$1.10 per MWh of absolute AC-side throughput, charging and discharging both counted |

The daily target is enforced through real simulated charging/discharging, with
its energy losses and cashflows recorded. It is not a free reset of battery energy.
It can force an economically unattractive action near the end of a day. The model
does not carry a discretionary energy position across days.

## Cashflow and training reward

With positive AC power meaning grid import:

```text
market_cashflow = -actual_power_MW * 0.5_h * settlement_price_AUD_per_MWh
wear_proxy = abs(actual_power_MW) * 0.5_h * 1.10_AUD_per_MWh
net_operating_return = market_cashflow - wear_proxy
training_reward = net_operating_return / fixed_training_reward_scale
```

The wear proxy is in the training reward as well as the reported backtest result.
It is charged on **executed power**, not an infeasible request. There is no
additional transaction fee or charge/discharge switching penalty. The original
N3 reward has no explicit drawdown/CVaR penalty or action-correction penalty;
risk metrics are evaluated after dispatch. Its checkpoint is selected by
validation return.

A 10 MW charge for 30 minutes imports 5 MWh, adds 4.75 MWh to the battery,
and incurs A$5.50 of wear proxy. Exporting that added energy later delivers
4.5125 MWh to the grid and incurs another A$4.96375 of wear proxy.
This illustrates the formula; it is not a measured trading result.

## What “degradation” does and does not mean here

`degradation_per_mwh` is a **constant throughput-based wear-cost proxy**. The
released configuration does not derive A$1.10/MWh from manufacturer cycle-life
or replacement-cost data. It is a modeling assumption, not a validated estimate
of a particular battery's lifetime cost.

There is no evolving state of health, capacity fade, resistance growth, calendar
aging, temperature model, depth-of-discharge cycle counting or C-rate-dependent
aging. Two trajectories with the same absolute AC throughput incur the same
proxy cost. The battery remains 40 MWh with constant efficiencies throughout.
This is not accounting depreciation or a full lifetime degradation model.

## Excluded economics and operating details

- Bidding, settlement, retailer/aggregator and other transaction fees.
- Bid/ask spreads, slippage, market impact and explicit bid acceptance.
- Capital expenditure, financing, accounting depreciation, fixed O&M, taxes,
  replacement expenditure and end-of-life residual value.
- Auxiliary loads, standby losses, thermal constraints, outages, ramp limits,
  minimum dwell times and charge/discharge switching costs.
- FCAS, network constraints and co-optimization with other market services.

Prices are historical NSW1 observations averaged from five-minute to half-hour
blocks. The simulator treats the battery as a price taker and settles its actual
power at those prices. It does not reproduce live five-minute market execution.

## Recorded result and its scope

Across seeds 7, 19 and 42, for January–November 2026 (334 days), **per-seed totals
averaged across the three runs** are:

| Component | Mean total |
|---|---:|
| Sale receipts minus purchase payments | A$474,348.06 |
| Throughput wear proxy | −A$27,379.39 |
| Net operating return | A$446,968.67 |
| Absolute AC throughput | 24,890.36 MWh |

These are alternative model runs, not three batteries whose revenues should be
added together. The data were already inspected during development. The figures
are not an independent market-performance guarantee or investment profit.

Implementation: [battery and transitions](../dqnlab/core.py),
[inference accounting](../dqnlab/agent.py),
[training reward](../dqnlab/train_factorial.py),
[metric definitions](METHOD.md), [model card](../MODEL_CARD.md).

## 中文说明

原N3是**带基本物理约束和简化磨损成本的储能套利回测模型**。
它考虑买电支出、卖电收入、充放电损耗、功率及SOC限制，并强制每天恢复到初始电量。
它没有完整的项目财务或电池寿命模型。

- **电池与约束：** 40 MWh / 10 MW，SOC为20%–80%，可用电量窗口24 MWh。
  充、放电效率各95%，往返效率90.25%。每天开始与结束均为20 MWh。
- **模型知道什么：** SOC、上一半小时已完成的电价、时间的正余弦编码、当天剩余比例。
  没有未来电价预测，也没有电池健康度或温度输入。
- **模型怎么行动：** 只请求待机、10 MW充电或10 MW放电；物理层可修正为部分功率。
  日末恢复通过实际模拟交易完成，损耗和成本都会计入，不是免费补电。
- **磨损成本：** 实际电网侧充放电量取绝对值，每MWh扣A$1.10；充电和放电各计一次。
  10 MW充半小时扣A$5.50；把新增电量放回电网还能送出4.5125 MWh，再扣约A$4.96。
  该成本在训练奖励中也存在，不是展示结果时才补扣。
- **费用边界：** A$1.10是固定假设，不是手续费，也不是由厂家寿命及更换成本校准的折旧率。
  没有交易手续费、固定运维、建设投资、融资、税费、设备更换成本或会计折旧。
- **老化边界：** 不随时间或循环缩小容量，不区分温度、循环深度、倍率或高SOC停留时间。
  吞吐量相同，磨损代理成本就相同；不能称为完整寿命退化建模。
- **风险边界：** 回撤、最差日和尾部收益是回测评价指标，原N3没有把这些风险作为额外惩罚项；
  也没有动作修正惩罚或切换惩罚。物理可执行不等于经济风险受控。

2026年1–11月三个种子的期间总额取平均：卖电减买电A$474,348.06，
再扣简化吞吐成本A$27,379.39，得到A$446,968.67。不能理解为扣完全部费用的投资利润。
图表来源见[展示核对记录](showcase-verification.json)。
