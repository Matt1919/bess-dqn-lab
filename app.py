from datetime import timedelta
import hashlib
import importlib.util
import json
import threading

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dqnlab.agent import Agent
from dqnlab.core import Battery
from dqnlab.data import ROOT
from dqnlab.jobs import run_training
from dqnlab.workbench import (SEEDS, backtest, describe_part, load_default, load_model,
                             read_prices, result_zip, summary, training_parts, usable_prices)

st.set_page_config(page_title='BESS DQN Lab', page_icon='⚡', layout='wide')
chinese = st.sidebar.selectbox('Language / 语言', ['English', '中文']) == '中文'


def text(en, zh):
    return zh if chinese else en


@st.cache_data
def default_prices():
    return load_default()


@st.cache_resource
def training_lock():
    return threading.Lock()


def display_results(log, key, metadata, model=None):
    values = summary(log)
    columns = st.columns(4)
    columns[0].metric(text('Net operating return', '净运行收益'), f"A${values['mean_return']:,.0f}")
    columns[1].metric(text('Max daily drawdown', '日收益曲线最大回撤'), f"A${values['maximum_drawdown']:,.0f}")
    columns[2].metric(text('Action correction rate', '动作修正率'), f"{values['projection_rate']:.2%}")
    columns[3].metric(text('Worst day', '最差单日收益'), f"A${values['worst_daily_return']:,.0f}")
    if values['seeds'] > 1:
        st.caption(text('Return is the mean across seeds; drawdown is the largest across seeds.',
                        '收益为各随机种子均值；回撤为各随机种子中的最大值。'))
    st.caption(text('Return deducts A$1.10/MWh of AC throughput. It excludes capex, fixed O&M, fees and taxes.',
                    '收益已扣除交流侧吞吐量每 MWh 1.10 澳元的成本，未扣除初始投资、固定运维、费用及税费。'))
    selected = log
    if values['seeds'] > 1:
        seed = st.selectbox(text('Chart seed', '图表随机种子'), sorted(log.seed.unique()), key=key + '_seed')
        selected = log[log.seed == seed]
    daily = selected.groupby(selected.timestamp.dt.date).net_aud.sum().cumsum()
    figure = go.Figure(go.Scatter(x=daily.index, y=daily.values, mode='lines', line_color='#087f8c'))
    figure.update_layout(height=230, margin=dict(l=10, r=10, t=20, b=10),
                         yaxis_title=text('Cumulative net return (AUD)', '累计净运行收益（澳元）'))
    st.plotly_chart(figure, width='stretch', key=key + '_return')
    dates = list(selected.timestamp.dt.date.unique())
    day = st.selectbox(text('Inspect one day', '查看单日调度'), dates, key=key + '_day')
    detail = selected[selected.timestamp.dt.date == day]
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.06)
    figure.add_trace(go.Scatter(x=detail.timestamp, y=detail.price_aud_mwh,
                               name=text('Settlement price', '结算电价'), line_color='#ad6200'), row=1, col=1)
    figure.add_trace(go.Scatter(x=detail.timestamp, y=detail.decision_price_aud_mwh,
                               name=text('Observed (lagged) price', '观测电价（滞后一期）'),
                               line=dict(color='#888888', dash='dot')), row=1, col=1)
    figure.add_trace(go.Bar(x=detail.timestamp, y=detail.grid_mw,
                           name=text('Actual grid power', '实际电网功率'), marker_color='#087f8c'), row=2, col=1)
    figure.add_trace(go.Scatter(x=detail.timestamp, y=detail.requested_mw,
                               name=text('Requested power', '请求功率'), line=dict(color='#b84636', dash='dot')),
                     row=2, col=1)
    figure.add_trace(go.Scatter(x=detail.timestamp, y=detail.soc * 100,
                               name='SOC', line_color='#087f8c'), row=3, col=1)
    figure.update_yaxes(title_text='AUD/MWh', row=1, col=1)
    figure.update_yaxes(title_text='MW', row=2, col=1)
    figure.update_yaxes(title_text='SOC (%)', range=[15, 85], row=3, col=1)
    figure.update_layout(height=540, margin=dict(l=10, r=10, t=30, b=10),
                         legend=dict(orientation='h', y=1.12), barmode='relative')
    st.plotly_chart(figure, width='stretch', key=key + '_dispatch')
    st.caption(text('Positive power = charging from the grid. Each day starts and ends at 20 MWh. Times are fixed AEST (UTC+10).',
                    '正功率表示从电网充电；每天起止电量均为 20 MWh；时间为固定 AEST（UTC+10）。'))
    with st.expander(text('Cost breakdown and interval results', '成本分解和逐时结果')):
        st.json({name: values[name] for name in ['revenue_aud', 'degradation_aud', 'grid_throughput_mwh', 'days']})
        st.dataframe(detail, hide_index=True, width='stretch')
    if model is not None:
        with st.expander(text('Inspect the Q values', '查看 Q 值')):
            index = st.slider(text('Half-hour interval', '半小时间隔'), 0, 47, 0, key=key + '_interval')
            row = detail.iloc[index]
            agent = Agent(model, detail)
            q = agent.q_values(row.energy_before_mwh, row.decision_price_aud_mwh, index, 48, index)
            st.dataframe(pd.DataFrame({'action': ['idle', 'charge +10 MW', 'discharge -10 MW'], 'Q': q}),
                         hide_index=True, width='stretch')
            st.caption(text('Q estimates scaled discounted return, not AUD or a probability. The physical projection may change the chosen request.',
                            'Q 是归一化折扣回报的估计，不是澳元或概率。物理约束可能修正模型选出的请求。'))
    st.download_button(text('Download results ZIP', '下载结果 ZIP'), result_zip(log, metadata, model),
                       file_name='bess-analysis.zip', mime='application/zip', key=key + '_download')


def demo():
    st.subheader(text('Explore the retained N3 policy', '体验保留的 N3 策略'))
    st.write(text('Run a saved 3-step Double DQN on real NSW1 prices. No training or account is needed.',
                  '用已保存的 3-step Double DQN 分析真实 NSW1 电价，无需先训练或注册。'))
    st.info(text('2026 prices were already inspected during model development. These are historical simulations, not a fresh holdout or a profit forecast.',
                 '2026 年电价已在模型开发中使用；这里是历史模拟，不是新的独立检验，也不是盈利预测。'))
    frame = default_prices()
    seed = st.selectbox(text('Model seed', '模型随机种子'), SEEDS)
    choices = ['2026-01-01 — 2026-01-31', '2026-01-01 — 2026-11-30', 'Custom dates / 自选日期']
    period = st.selectbox(text('Period', '时期'), choices)
    if period == choices[0]:
        start, end = pd.Timestamp('2026-01-01').date(), pd.Timestamp('2026-01-31').date()
    elif period == choices[1]:
        start, end = pd.Timestamp('2026-01-01').date(), pd.Timestamp('2026-11-30').date()
    else:
        columns = st.columns(2)
        start = columns[0].date_input(text('Start', '开始'), pd.Timestamp('2026-01-01').date(),
                                      min_value=pd.Timestamp('2026-01-01').date(), max_value=frame.timestamp.max().date())
        end = columns[1].date_input(text('End', '结束'), start + timedelta(days=0),
                                    min_value=start, max_value=frame.timestamp.max().date())
    part = frame[(frame.timestamp >= str(start)) & (frame.timestamp < str(end + timedelta(days=1)))]
    model = load_model(seed)
    display_results(backtest(frame, part, model), 'demo', {'period': describe_part(part), 'seed': seed,
                    'role': 'known historical development data'}, model)


def uploads():
    st.subheader(text('Analyze your prices', '分析自己的电价'))
    st.write(text('Upload UTF-8 CSV with timestamp and price_aud_mwh. Use complete days at 30-minute intervals in fixed AEST, without a timezone suffix.',
                  '上传含 timestamp 和 price_aud_mwh 的 UTF-8 CSV。使用固定 AEST、无时区后缀、每 30 分钟一条的完整日数据。'))
    st.caption(text('Uploads are processed on this server. They are not added to the repository. For private data, run the app locally.',
                    '上传内容将在服务器处理，不会加入仓库。私有数据请使用本地运行方式。'))
    st.download_button(text('Download example CSV', '下载示例 CSV'),
                       (ROOT / 'data/examples/nsw1_week.csv').read_bytes(), 'nsw1_week.csv', 'text/csv')
    uploaded = st.file_uploader(text('Price CSV (up to 5 MB)', '电价 CSV（最大 5 MB）'), type=['csv'])
    if uploaded is None:
        return
    content = uploaded.getvalue()
    try:
        frame = read_prices(content)
    except ValueError as error:
        st.error(str(error))
        return
    part = usable_prices(frame)
    st.success(text(f'{len(frame)//48} complete days accepted. The first day is reserved for lagged-price history.',
                    f'已通过检查，共 {len(frame)//48} 个完整日；第一天用于滞后电价预热，不计入回测。'))
    st.dataframe(frame[['timestamp', 'price_aud_mwh']].head(96), hide_index=True, width='stretch')
    columns = st.columns(3)
    columns[0].metric(text('Mean price', '平均电价'), f'{part.price_aud_mwh.mean():.2f} AUD/MWh')
    columns[1].metric(text('Negative-price intervals', '负电价时段占比'), f'{(part.price_aud_mwh < 0).mean():.2%}')
    columns[2].metric(text('Maximum price', '最高电价'), f'{part.price_aud_mwh.max():.2f} AUD/MWh')
    seed = st.selectbox(text('Pretrained model seed', '预训练模型随机种子'), SEEDS, key='upload_seed')
    st.warning(text('This is a transfer backtest using a model trained on NSW1 in 2025. It is not fitted to your CSV.',
                    '这是用 2025 年 NSW1 训练模型进行的迁移回测，并未针对你的 CSV 重新拟合。'))
    identifier = hashlib.sha256(content).hexdigest() + f'-{seed}'
    if st.button(text('Run analysis', '运行分析'), type='primary'):
        with st.spinner(text('Running N3…', '正在运行 N3…')):
            st.session_state['upload_result'] = (identifier, backtest(frame, part, load_model(seed)))
    saved = st.session_state.get('upload_result')
    if saved and saved[0] == identifier:
        display_results(saved[1], 'uploaded', {'period': describe_part(part), 'seed': seed,
                        'role': 'pretrained NSW1 transfer backtest'}, load_model(seed))


def training():
    st.subheader(text('Train original N3', '训练原版 N3'))
    st.write(text('This runs the original trainer for 160 episodes per seed and selects the checkpoint on validation return. It generates new weights.',
                  '运行原训练器，每个随机种子训练 160 回合，并按验证集收益选择检查点，实际生成新的权重。'))
    if importlib.util.find_spec('torch') is None:
        st.info(text('Training needs PyTorch. Install requirements-train.txt locally; demo and CSV analysis work without it.',
                     '训练需要 PyTorch。请在本机安装 requirements-train.txt；默认演示和 CSV 分析不需要它。'))
        st.code('python -m pip install -r requirements-train.txt')
        st.code('python -m dqnlab.cli train --seeds 7 19 42 --output runs/reproduce')
        return
    source = st.radio(text('Training data', '训练数据'), ['Bundled NSW1 / 默认数据', 'Upload CSV / 上传 CSV'])
    content = None
    frame = None
    if source.startswith('Upload'):
        uploaded = st.file_uploader(text('Training CSV: at least 90 complete days', '训练 CSV：至少 90 个完整日'),
                                    type=['csv'], key='train_csv')
        if uploaded is None:
            return
        content = uploaded.getvalue()
        try:
            frame = read_prices(content)
        except ValueError as error:
            st.error(str(error))
            return
    try:
        _, train, validation, test = training_parts(frame)
    except ValueError as error:
        st.error(str(error))
        return
    st.dataframe(pd.DataFrame([{'split': name, **describe_part(part)} for name, part in
                              [('train', train), ('validation', validation), ('test', test)]]).drop(columns='sha256'),
                 hide_index=True, width='stretch')
    st.caption(text('Uploaded data use a chronological 70/15/15 split after one warm-up day. Normalization uses training data only. The 90-day minimum is a usability limit, not evidence of sufficient coverage.',
                    '上传数据预留一天预热后，按时间以 70/15/15 划分；归一化只使用训练集。90 天是使用门槛，不代表覆盖了足够市场情况。'))
    mode = st.radio(text('Training runs', '训练次数'), ['One seed (7) / 单种子', 'Three seeds (7, 19, 42) / 三种子'])
    seeds = (7,) if mode.startswith('One') else SEEDS
    st.caption(text('The algorithm and battery settings are fixed to preserve N3. Training is limited to one job at a time on this server.',
                    '算法和电池设置固定为 N3；此服务器同一时间只运行一个训练任务。'))
    if st.button(text('Start training', '开始训练'), type='primary'):
        lock = training_lock()
        if not lock.acquire(blocking=False):
            st.warning(text('Another training job is running. Please retry after it finishes.', '已有训练任务正在运行，请完成后重试。'))
        else:
            try:
                with st.status(text('Training in progress', '训练进行中'), expanded=True) as status:
                    progress = st.empty()
                    def update(elapsed, message):
                        progress.text(f'{elapsed:.0f} s\n{message}')
                    st.session_state['training_result'] = run_training(content, seeds, update)
                    status.update(label=text('Training complete', '训练完成'), state='complete')
            except (RuntimeError, TimeoutError) as error:
                st.error(str(error))
            finally:
                lock.release()
    result = st.session_state.get('training_result')
    if result:
        st.caption(text('Most recent completed run in this session; its data and split are recorded below.',
                        '以下为本会话最近一次完成的训练，其数据来源和划分记录如下。'))
        st.json(result['metadata'], expanded=False)
        st.write(text(f"Training and evaluation: {result['elapsed_seconds']:.1f} seconds.",
                      f"训练及评估用时：{result['elapsed_seconds']:.1f} 秒。"))
        for model in result['models']:
            history = pd.DataFrame(model['history'])
            st.write(f"Seed {model['seed']} · selected episode {model['selected_episode']}")
            st.line_chart(history.set_index('episode')[['validation_net_aud']])
        st.download_button(text('Download trained models and full results', '下载训练模型及完整结果'),
                           result['archive'], 'bess-training.zip', 'application/zip')
        display_results(result['log'], 'trained', result['metadata'])


def about():
    st.subheader(text('Model and evidence', '模型与验证依据'))
    st.write(text('N3: Double DQN, three-step returns, uniform replay, 5 → 32 → 32 → 3 network. Actions: idle, charge 10 MW, discharge 10 MW.',
                  'N3：Double DQN、三步回报、均匀回放，网络为 5 → 32 → 32 → 3；动作是空闲、充电 10 MW、放电 10 MW。'))
    st.json(Battery().__dict__)
    values = json.loads((ROOT / 'models/n3/pooled_metrics.json').read_text())
    st.write(text('Recorded January–November 2026 results across seeds 7, 19 and 42:', '2026 年 1–11 月，种子 7、19、42 的已记录结果：'))
    st.dataframe(pd.DataFrame({'metric': values.keys(), 'value': values.values()}), hide_index=True, width='stretch')
    st.warning(text('The action correction rate is about 48.47%. The physical layer frequently adjusts infeasible requests. This remains a research baseline, not a ready-to-deploy battery controller.',
                    '动作修正率约 48.47%，物理约束层仍频繁修正不可行请求。这是研究基线，尚不是可直接部署的储能控制器。'))
    st.markdown('[GitHub / 源码](https://github.com/Matt1919/bess-dqn-lab) · '
                '[Model card](https://github.com/Matt1919/bess-dqn-lab/blob/main/MODEL_CARD.md) · '
                '[中文说明](https://github.com/Matt1919/bess-dqn-lab/blob/main/README.zh-CN.md)')
    st.caption(text('Code and model weights: MIT. Prices: Australian Energy Market Operator (AEMO), with separate attribution. No affiliation or endorsement by AEMO or UNSW.',
                    '代码和模型权重：MIT；电价数据：澳大利亚能源市场运营机构 AEMO，单独署名。本项目不代表 AEMO 或 UNSW，也未获其背书。'))


st.title('BESS DQN Lab')
st.caption(text('Battery dispatch · real Australian prices · reproducible N3 baseline',
                '储能调度 · 澳洲真实电价 · 可复现的 N3 基线'))
st.sidebar.markdown('**40 MWh / 10 MW**\n\nN3 · MIT · v1.0.0')
page = st.sidebar.radio(text('Workspace', '功能'), ['Demo / 默认演示', 'Upload / 上传分析',
                                                   'Train / 训练', 'Model / 模型说明'])
{'Demo': demo, 'Upload': uploads, 'Train': training, 'Model': about}[page.split(' / ')[0]]()
