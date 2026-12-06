"""Predeclared promotion rules: archive every monitored tradeoff."""
import numpy as np
import pandas as pd


def daily_results(log):
    return log.groupby(['seed',log.timestamp.dt.date],sort=True).agg(
        net_aud=('net_aud','sum'),projection_rate=('projected','mean')).reset_index().rename(columns={'timestamp':'date'})


def metrics(log):
    daily=daily_results(log)
    totals=daily.groupby('seed').net_aud.sum()
    drawdowns=[]
    for _,g in daily.groupby('seed'):
        curve=np.r_[0,g.net_aud.cumsum().to_numpy()]
        drawdowns.append(float((np.maximum.accumulate(curve)-curve).max()))
    bottom=max(1,int(np.ceil(len(daily)*0.05)))
    return dict(mean_return=float(totals.mean()),minimum_seed_return=float(totals.min()),
                seed_return_standard_deviation=float(totals.std(ddof=0)),
                worst_daily_return=float(daily.net_aud.min()),
                worst_5percent_daily_mean=float(daily.net_aud.nsmallest(bottom).mean()),
                maximum_drawdown=float(max(drawdowns)),projection_rate=float(log.projected.mean()),
                forced_restoration_rate=float(log.forced_restoration.mean()),
                nonfallback_projection_rate=float((log.projected&~log.forced_restoration).mean()))


def compare(parent_log,candidate_log):
    before,after=metrics(parent_log),metrics(candidate_log)
    directions={'mean_return':1,'minimum_seed_return':1,'seed_return_standard_deviation':-1,
                'worst_daily_return':1,'worst_5percent_daily_mean':1,'maximum_drawdown':-1,'projection_rate':-1}
    regressions=[]
    for key,direction in directions.items():
        tolerance=1e-10 if key=='projection_rate' else 1e-6
        if direction*(after[key]-before[key]) < -tolerance:regressions.append(key)
    a=daily_results(parent_log).groupby('date').net_aud.mean()
    b=daily_results(candidate_log).groupby('date').net_aud.mean()
    if not a.index.equals(b.index):raise ValueError('Unpaired evaluation days')
    delta=(b-a).to_numpy()
    rng=np.random.default_rng(2026)
    starts=rng.integers(0,len(delta),size=(2000,int(np.ceil(len(delta)/7))))
    indices=((starts[:,:,None]+np.arange(7))%len(delta)).reshape(2000,-1)[:,:len(delta)]
    low,high=np.quantile(delta[indices].mean(1),[.025,.975])
    gain=(after['mean_return']-before['mean_return'])/max(abs(before['mean_return']),1.0)
    promote=not regressions and gain>=.01 and low>0
    status='accepted' if promote else 'archived_tradeoff' if regressions else 'archived_insufficient_evidence'
    return dict(status=status,before=before,after=after,regressions=regressions,
                relative_mean_gain=float(gain),paired_daily_mean_gain=float(delta.mean()),
                bootstrap_daily_low=float(low),bootstrap_daily_high=float(high))
