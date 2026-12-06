"""Explicit Double-DQN state and feasible-action semantics."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from .core import Battery, observation, transition


@dataclass(frozen=True)
class Config:
    mask: bool = False
    features: str = 'original5'
    episodes: int = 160


def action_mask(energy, step, steps=48, battery=Battery()):
    b=battery
    remaining=steps-step-1
    gain=b.power_mw*b.eta_charge*b.dt_hours
    loss=b.power_mw/b.eta_discharge*b.dt_hours
    low=max(b.soc_min*b.capacity_mwh,energy-loss,b.initial_energy-remaining*gain)
    high=min(b.soc_max*b.capacity_mwh,energy+gain,b.initial_energy+remaining*loss)
    if low>high+1e-8: raise ValueError('Cannot reach terminal energy')
    next_energy=energy+np.array([0,gain,-loss])
    valid=(next_energy>=low-1e-8)&(next_energy<=high+1e-8)
    forced=not valid.any()
    if forced:
        # No exact discrete action is feasible. Intent 0 is projected to the
        # minimum mandatory restoration, explicitly counted rather than hidden.
        valid[0]=True
    return valid,forced


def historical_features(frame, mean, std):
    p=frame.price_aud_mwh
    past=p.shift(1)
    average=past.rolling(48,min_periods=48).mean()
    spread=past.rolling(48,min_periods=48).std(ddof=0)
    return np.column_stack([(past-p.shift(2))/std,(average-mean)/std,spread/std,
                            (past-average)/std,(p.shift(48)-mean)/std]).astype(np.float32)


def make_state(energy, signal, step, steps, mean, std, battery, extra=None):
    base=observation(energy,signal,step,steps,mean,std,battery)
    return base if extra is None else np.r_[base,extra].astype(np.float32)


class Agent:
    def __init__(self,model,frame,battery=Battery()):
        self.model,self.battery=model,battery
        self.config=Config(**model.get('config',{}))
        self.layers=[(np.asarray(layer['weight']),np.asarray(layer['bias'])) for layer in model['layers']]
        self.extra=historical_features(frame,model['price_mean'],model['price_std']) if self.config.features=='history10' else None

    def q_values(self,energy,signal,step,steps,index):
        x=make_state(energy,signal,step,steps,self.model['price_mean'],self.model['price_std'],self.battery,
                     None if self.extra is None else self.extra[index])
        if not np.isfinite(x).all(): raise ValueError('Insufficient past history')
        for k,(weight,bias) in enumerate(self.layers):
            x=weight@x+bias
            if k<len(self.layers)-1:x=np.maximum(x,0)
        return x


def rollout(frame,part,model,battery=Battery()):
    agent=Agent(model,frame,battery)
    rows=[]
    for _,day in part.groupby(part.timestamp.dt.date,sort=True):
        energy=battery.initial_energy
        for step,row in enumerate(day.itertuples()):
            index=int(row.Index)
            q=agent.q_values(energy,row.observed_price,step,len(day),index)
            valid,forced=action_mask(energy,step,len(day),battery)
            action=int(np.where(valid,q,-np.inf).argmax()) if agent.config.mask else int(q.argmax())
            request=[0.0,battery.power_mw,-battery.power_mw][action]
            before=energy
            energy,power=transition(energy,request,len(day)-step-1,battery)
            revenue=-power*battery.dt_hours*row.price_aud_mwh
            cost=abs(power)*battery.dt_hours*battery.degradation_per_mwh
            rows.append(dict(timestamp=row.timestamp,price_aud_mwh=row.price_aud_mwh,
                             decision_price_aud_mwh=row.observed_price,action=action,
                             requested_mw=request,grid_mw=power,energy_before_mwh=before,
                             energy_mwh=energy,soc=energy/battery.capacity_mwh,
                             revenue_aud=revenue,degradation_aud=cost,net_aud=revenue-cost,
                             projected=abs(request-power)>1e-6,forced_restoration=forced,
                             q_selected=float(q[action]),seed=model['seed']))
    return pd.DataFrame(rows)
