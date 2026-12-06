import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/pyodide.mjs';

const ready = (async () => {
  self.postMessage({status:'Loading Python, NumPy and pandas… / 正在加载 Python 环境…'});
  const py = await loadPyodide();
  await py.loadPackage(['numpy', 'pandas']);
  const files = await fetch('./files.json').then(response => response.json());
  for (const item of files) {
    const response = await fetch('./' + item.path);
    if (!response.ok) throw new Error('Cannot load ' + item.path);
    const bytes = new Uint8Array(await response.arrayBuffer());
    const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
      .map(value => value.toString(16).padStart(2, '0')).join('');
    if (hash !== item.sha256) throw new Error('File integrity check failed: ' + item.path);
    const path = '/home/pyodide/' + item.path;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
    py.FS.writeFile(path, bytes);
  }
  await py.runPythonAsync(`
import base64, json
import numpy as np
import pandas as pd
from dqnlab.agent import Agent
from dqnlab.workbench import (load_default, load_model, read_prices, usable_prices,
    backtest, summary, result_zip, describe_part, SEEDS)
default_frame = load_default()
last_log = None
last_model = None
last_metadata = None

def analyze_browser(csv_text, seed, full_period, using_csv):
    global last_log, last_model, last_metadata
    if not using_csv:
        frame = default_frame
        end = '2026-12-01' if full_period else '2026-02-01'
        part = frame[(frame.timestamp >= '2026-01-01') & (frame.timestamp < end)]
    else:
        frame = read_prices(csv_text.encode('utf-8'))
        part = usable_prices(frame)
    last_model = load_model(int(seed))
    last_log = backtest(frame, part, last_model)
    last_metadata = {'period': describe_part(part), 'seed': int(seed),
        'role': 'pretrained NSW1 transfer backtest' if using_csv else 'known development period'}
    daily = last_log.groupby(last_log.timestamp.dt.date).net_aud.sum().cumsum()
    return json.dumps({'metrics': summary(last_log), 'dates': [str(d) for d in daily.index],
        'cumulative': daily.tolist(), 'metadata': last_metadata}, allow_nan=False)

def browser_day(date):
    detail = last_log[last_log.timestamp.dt.strftime('%Y-%m-%d') == date].copy()
    agent = Agent(last_model, detail)
    q = [agent.q_values(row.energy_before_mwh, row.decision_price_aud_mwh, i, 48, i).tolist()
         for i, row in enumerate(detail.itertuples())]
    return json.dumps({'time': detail.timestamp.dt.strftime('%H:%M').tolist(),
        'price': detail.price_aud_mwh.tolist(), 'observed': detail.decision_price_aud_mwh.tolist(),
        'power': detail.grid_mw.tolist(), 'request': detail.requested_mw.tolist(),
        'soc': (detail.soc * 100).tolist(), 'q': q}, allow_nan=False)

def browser_verify():
    part = default_frame[(default_frame.timestamp >= '2026-01-01') & (default_frame.timestamp < '2026-12-01')]
    log = pd.concat([backtest(default_frame, part, load_model(seed)) for seed in SEEDS], ignore_index=True)
    actual = summary(log)
    expected = json.load(open('models/n3/pooled_metrics.json'))
    differences = {key: actual[key] - value for key, value in expected.items()}
    return json.dumps({'passed': all(abs(value) < 1e-7 for value in differences.values()),
                      'differences': differences, 'metrics': actual,
                      'numpy': np.__version__, 'pandas': pd.__version__})
`);
  self.postMessage({status:'ready'});
  return py;
})();

self.onmessage = async ({data}) => {
  try {
    const py = await ready;
    let result;
    if (data.action === 'analyze') {
      py.globals.set('csv_text', data.csv ?? '');
      py.globals.set('using_csv', data.csv != null);
      py.globals.set('seed', data.seed);
      py.globals.set('full_period', !!data.full);
      try {result = JSON.parse(await py.runPythonAsync('analyze_browser(csv_text, seed, full_period, using_csv)'));}
      finally {py.globals.delete('csv_text');}
    } else if (data.action === 'day') {
      py.globals.set('selected_date', data.date);
      result = JSON.parse(await py.runPythonAsync('browser_day(selected_date)'));
    } else if (data.action === 'download') {
      result = await py.runPythonAsync('base64.b64encode(result_zip(last_log, last_metadata, last_model)).decode()');
    } else if (data.action === 'verify') {
      result = JSON.parse(await py.runPythonAsync('browser_verify()'));
    } else throw new Error('Unknown action');
    self.postMessage({id:data.id, result});
  } catch (error) {
    self.postMessage({id:data.id, error:error.message});
  }
};
ready.catch(error => self.postMessage({fatal:error.message}));
