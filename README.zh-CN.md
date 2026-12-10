# BESS DQN Lab：储能 DQN 调度实验室

[在线演示](https://matt1919.github.io/bess-dqn-lab/) · [English](README.md) · [使用指南](docs/QUICKSTART.md) · [模型说明](MODEL_CARD.md)

用真实澳洲电价，查看储能的充放电决策；既可以直接运行保存好的模型，也可以
上传自己的电价分析，或者真正训练一个新模型。

默认算法为保留的 **3-step Double DQN（N3）**。电池固定为 **40 MWh / 10 MW**。
代码和模型权重采用 MIT 许可，无需电价 API 密钥。

在线演示通过 Pyodide 在浏览器内运行原 Python 推理代码，支持默认数据、CSV 分析、
交互图表和下载。首次访问需要加载 Python 环境；完整 PyTorch 训练在下载后的本地
Streamlit 程序或命令行运行。

![默认演示](docs/images/demo.png)

## 实际运行结果

N3 每半小时根据上一时段电价、当前电量和时间决定充电、放电或保持。在新南威尔士州（NSW1）2026 年 1–11 月共 334 天的回测中，三个训练种子的平均净运行收益为 **446,968.67 澳元**，比固定电价规则的 332,022.58 澳元**高 34.62%**。平均有 **48.47%** 的功率请求需要电池约束修正。

固定规则在上一时段电价低于训练期第 25 百分位时充电，高于第 75 百分位时放电，其余时间保持。两种策略使用同一块电池，充、放电均按每 MWh 1.10 澳元计入吞吐成本。这段行情在开发时已用过，收益未计交易费用、固定运维和建设成本。

**单日调度：** 同时查看模型能看到的价格、实际价格、执行功率和SOC。
使用默认种子7的2026年7月21日，按最接近该种子日收益中位数选取。

![N3单日调度：观测价格、结算价格、充放电功率和SOC](docs/images/n3-daily-dispatch.png)

**完整时期表现：** 展示三个种子的累计经营收益及差异，同时保留48.47%的动作修正率。

![N3三个种子的累计经营收益](docs/images/n3-operating-value.png)

**训练与风险：** 左侧为原先保存的验证收益与检查点选择；右侧风险指标来自334天回放，
与左侧验证时期不同。本次展示没有重新训练或替换模型。

![N3原始训练曲线与风险指标](docs/images/n3-training-and-risk.png)

[成本与物理假设详解](docs/COSTS_AND_ASSUMPTIONS.md#中文说明) ·
[打开交互演示](https://matt1919.github.io/bess-dqn-lab/) ·
[图表来源与核对记录](docs/showcase-verification.json)

## 四个入口

| 页面 | 实际功能 |
|---|---|
| 默认演示 | 选择时期、日期和随机种子，查看电价、功率、SOC、累计收益及 Q 值 |
| 上传分析 | 检查 CSV，用已有 NSW1 模型进行迁移回测，下载逐时结果 |
| 训练 | 用默认数据或上传数据训练新权重，查看验证曲线，下载完整结果 |
| 模型说明 | 查看电池假设、算法结构、已记录表现和不足 |

“上传分析”不会自动训练新模型。它回答的是：原模型直接用于这份数据会如何。
“训练”才会产生新权重；每个随机种子固定训练 160 回合，按验证收益选检查点。
在线实例若未安装 PyTorch，训练页会提供本地训练指令。

## 安装运行

参考环境为 Python **3.11**。在项目目录打开终端：

```bash
python -m venv .venv
```

Windows PowerShell 激活环境：`.venv\Scripts\Activate.ps1`；
macOS/Linux：`source .venv/bin/activate`。然后运行：

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器打开终端显示的本机地址。默认演示和上传分析无需 PyTorch。
需要训练时，再安装：

```bash
python -m pip install -r requirements-train.txt
```

也可以直接通过命令行操作：

```bash
# 默认数据，单种子训练
python -m dqnlab.cli train --seeds 7 --output runs/my-n3

# 三种子完整复现及核对
python -m dqnlab.cli train --seeds 7 19 42 --output runs/reproduce
python scripts/verify_release.py --training-run runs/reproduce

# 用自己的数据训练
python -m dqnlab.cli train --csv prices.csv --seeds 7 --output runs/custom

# 只分析，不训练
python -m dqnlab.cli analyze --csv prices.csv --output analysis.zip
```

输出目录必须是新目录，程序不会覆盖之前的训练结果。

## 上传什么数据

CSV 包含两列：`timestamp` 和 `price_aud_mwh`。
要求每 30 分钟一条、完整日、固定 AEST（UTC+10）、单位 AUD/MWh。
不能直接上传尚未处理的 AEMO 五分钟原始文件。负电价有效，尖峰不会被自动删除。

第一天用于历史电价预热，不计入回测。分析至少两天；训练至少 90 天，建议覆盖
一年以上。90 天仅是功能门槛，不保证数据足够代表市场。用上传的数据训练时，按时间先后以
70/15/15 划分训练、验证、测试，归一化只拟合训练集。

[下载可用示例](data/examples/nsw1_week.csv) · [完整格式及报错说明](docs/DATA_FORMAT.md)

## 性能有没有改变

发布整理复用原训练器、推理、电池约束及回放代码，默认模型保持原 N3。
本机重新训练种子 7、19、42，权重、训练记录和选中回合与原版完全一致。
2026 年 1–11 月九项已记录指标的差值全部为零。

| 指标 | 原 N3 与发布版 |
|---|---:|
| 三种子平均净运行收益 | A$446,968.67 |
| 各种子中最大的日收益曲线回撤 | A$1,760.90 |
| 动作修正率 | 48.4656% |
| 最差种子单日收益 | −A$1,160.90 |

这些数据已在开发中查看过，不是全新的独立测试。N3 是用户选定继续研究的基线，
并非在所有风险指标上都超过原一步模型。动作修正率仍高，不应包装成成熟控制器。

原电脑已实现精确重训；云端 Linux 和 Windows 能完成训练，但权重可能不同。
严格的跨机器重训检查会如实报告失败并保存差异，不能当作通过。默认模型不会被
这些新权重替换。详见 [复现限制](docs/REPRODUCIBILITY.md)。

这里的“收益”只扣除了每 MWh 交流侧吞吐量 A$1.10 的简化成本，未扣除初始投资、
固定运维、交易费用、税费等，也没有完整老化模型；不是实际投资利润。
模型使用上一时段的已知电价做调度决策。

详细见 [结果](docs/RESULTS.md)、[验证记录](docs/verification.json) 和
[历次单项实验](docs/EXPERIMENTS.md)。失败版本仍保留在完整研究归档中。

## 数据与隐私

默认电价来自 AEMO，数据目录附来源网址、时间范围和哈希。代码及权重 MIT 开源，
AEMO 数据单独署名，不改成 MIT。详见 [数据说明](DATA_CARD.md) 和
[数据使用条件](DATA_LICENSE.md)。本项目不代表 AEMO 或 UNSW。

GitHub Pages 在线演示的 CSV 在访问者浏览器内分析，不发送到服务器。Streamlit
程序在运行它的机器上处理 CSV，不会加入代码仓库。训练临时文件在进程退出后清理，
本次结果暂存于会话内存；刷新、断线或服务重启可能丢失，应及时下载。
涉及私人数据时建议在本机运行。
