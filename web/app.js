const $ = id => document.getElementById(id);
const worker = new Worker('worker.js', {type:'module'});
const pending = new Map();
let sequence = 0, ready = false, busy = false, currentPage = 'demo', resultPage = null, dayData;
let lang = 'en';
const t = (en, zh) => lang === 'zh' ? zh : en;
const currency = value => 'A$' + value.toLocaleString('en-AU', {maximumFractionDigits:0});
function request(action, values={}) {
  return new Promise((resolve,reject) => {
    const id = ++sequence;
    pending.set(id, {resolve,reject});
    worker.postMessage({id, action, ...values});
  });
}
function controls() {
  for (const id of ['run-demo','run-upload','verify']) $(id).disabled = !ready || busy;
  $('download').disabled = busy;
  $('day').disabled = busy;
}
function error(message) { $('error').textContent = message; $('error').hidden = !message; }
worker.onmessage = ({data}) => {
  if (data.status) {
    if (data.status === 'ready') {
      ready = true;
      $('runtime').textContent = t('Ready. Original Python inference runs in your browser.', '已就绪：原 Python 推理代码在浏览器内运行。');
      $('runtime').className = 'ready'; controls(); run(false);
    } else $('runtime').textContent = data.status;
  } else if (data.fatal) error(data.fatal);
  else {
    const job = pending.get(data.id); pending.delete(data.id);
    if (job) data.error ? job.reject(new Error(data.error)) : job.resolve(data.result);
  }
};
worker.onerror = event => error(event.message || 'Could not load Python. Check network access to jsDelivr and reload.');

function plot(id, traces, ylabel, height=260) {
  Plotly.react(id, traces, {height,margin:{l:65,r:20,t:25,b:45},
    font:{family:'Segoe UI,Arial',color:'#1c3038'},paper_bgcolor:'white',plot_bgcolor:'white',
    yaxis:{title:{text:ylabel},gridcolor:'#e8eef0',zerolinecolor:'#bccdd1'},
    xaxis:{gridcolor:'#f1f4f5',nticks:8},legend:{orientation:'h',y:1.15},
    hovermode:'x unified'}, {responsive:true,displaylogo:false});
}
async function showDay() {
  const date = $('day').value;
  const details = await request('day', {date});
  if ($('day').value !== date) return;
  dayData = details;
  plot('price-chart', [
    {x:details.time,y:details.price,name:t('Settlement','结算电价'),type:'scatter',mode:'lines',line:{color:'#ad6200'}},
    {x:details.time,y:details.observed,name:t('Observed (lagged)','滞后观测电价'),type:'scatter',mode:'lines',line:{color:'#888',dash:'dot'}}
  ], 'AUD/MWh');
  plot('power-chart', [
    {x:details.time,y:details.power,name:t('Actual power','实际功率'),type:'bar',marker:{color:'#087f8c'}},
    {x:details.time,y:details.request,name:t('Requested power','请求功率'),type:'scatter',mode:'lines',line:{color:'#b84636',dash:'dot'}}
  ],'MW');
  plot('soc-chart', [{x:details.time,y:details.soc,name:'SOC',type:'scatter',mode:'lines',line:{color:'#087f8c'}}],'SOC (%)',230);
  showQ();
}
function showQ() {
  if (!dayData) return;
  const index = Number($('interval').value);
  $('q').textContent = dayData.time[index] + ' · ' +
    [t('Idle','空闲'),t('Charge','充电'),t('Discharge','放电')].map((name,i)=>name+': '+dayData.q[index][i].toFixed(4)).join('   /   ');
}
async function run(upload) {
  if (busy || !ready) return;
  busy = true; controls(); error(''); $('results').hidden = true; resultPage = null;
  $('runtime').textContent = t('Running N3…','正在运行 N3…');
  try {
    let csv = null;
    if (upload) {
      const file = $('csv').files[0];
      if (!file) throw new Error(t('Select a CSV first.','请先选择 CSV。'));
      if (file.size > 5*1024*1024) throw new Error('CSV exceeds the 5 MB limit.');
      csv = await file.text();
    }
    const seed = Number($(upload ? 'upload-seed' : 'seed').value);
    const result = await request('analyze', {csv,seed,full:$('period').value === 'full'});
    const values = result.metrics;
    $('net').textContent = currency(values.mean_return);
    $('drawdown').textContent = currency(values.maximum_drawdown);
    $('corrections').textContent = (values.projection_rate*100).toFixed(2)+'%';
    $('worst').textContent = currency(values.worst_daily_return);
    $('result-source').textContent = `${upload ? 'USER CSV · TRANSFER ANALYSIS' : 'NSW1 · KNOWN HISTORICAL DATA'} · SEED ${seed} · ${values.days} DAYS`;
    $('day').replaceChildren(...result.dates.map(date => new Option(date,date)));
    $('costs').textContent = JSON.stringify({revenue_aud:values.revenue_aud,degradation_aud:values.degradation_aud,
      grid_throughput_mwh:values.grid_throughput_mwh,days:values.days},null,2);
    resultPage = upload ? 'upload' : 'demo'; $('results').hidden = currentPage !== resultPage;
    plot('return-chart',[{x:result.dates,y:result.cumulative,type:'scatter',mode:'lines',line:{color:'#087f8c'}}], t('Cumulative return (AUD)','累计收益（澳元）'),280);
    await showDay();
    $('runtime').textContent = t('Analysis complete. Downloads contain actual dispatch and model metadata.','分析完成，可下载实际调度结果及模型信息。');
  } catch (failure) {error(failure.message); $('runtime').textContent = t('Ready for another dataset.','可重新选择数据。');}
  finally {busy = false; controls();}
}
$('run-demo').onclick = () => run(false);
$('run-upload').onclick = () => run(true);
$('day').onchange = () => showDay().catch(failure=>error(failure.message));
$('interval').oninput = showQ;
$('csv').onchange = () => {resultPage = null; $('results').hidden = true; error('');};
$('download').onclick = async () => {
  try {
    const data = await request('download');
    const bytes = Uint8Array.from(atob(data), char=>char.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes],{type:'application/zip'}));
    const link = document.createElement('a'); link.href=url;link.download='bess-analysis.zip';link.click();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  } catch (failure) {error(failure.message);}
};
$('verify').onclick = async () => {
  busy=true;controls();error('');$('verification').hidden=false;
  $('verification').textContent=t('Checking three seeds over 334 days…','正在核验三个种子的 334 天结果…');
  try {$('verification').textContent=JSON.stringify(await request('verify'),null,2);}
  catch(failure){error(failure.message);}
  finally{busy=false;controls();}
};
document.querySelectorAll('[data-page]').forEach(button=>button.onclick=()=>{
  currentPage=button.dataset.page;
  document.querySelectorAll('.panel').forEach(panel=>panel.hidden=panel.id!==currentPage);
  document.querySelectorAll('[data-page]').forEach(tab=>tab.classList.toggle('active',tab===button));
  $('results').hidden=resultPage!==currentPage;error('');
  window.dispatchEvent(new Event('resize'));
});
$('language').onchange=()=>{
  lang=$('language').value;document.documentElement.lang=lang==='zh'?'zh-CN':'en';
  document.querySelectorAll('[data-en]').forEach(element=>element.textContent=element.dataset[lang]);
  showQ();
};
