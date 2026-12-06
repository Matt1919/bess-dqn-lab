"""Fixed-budget Double DQN, 1/3-step and uniform/PER factorial experiment."""
from dataclasses import asdict
import numpy as np
from .agent import Config,make_state,rollout
from .core import Battery,transition
from .replay_learning import NStep,Replay,targets,beta_at


def train(frame,training,validation,seed=7,n_step=1,per=False):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    replay_rng=np.random.default_rng(seed+300000)
    net=nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,3))
    target=nn.Sequential(nn.Linear(5,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,3))
    target.load_state_dict(net.state_dict())
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    memory=Replay();builder=NStep(n_step)
    battery=Battery()
    mean,std=float(training.price_aud_mwh.mean()),max(float(training.price_aud_mwh.std()),1.)
    reward_scale=max(std*battery.power_mw*battery.dt_hours,1.)
    days=[g for _,g in training.groupby(training.timestamp.dt.date)]
    best,best_score,history=None,-np.inf,[]
    sampled_days=[];diagnostics=[]
    losses=[];qlevels=[];weight_means=[];sampled_horizons=[]
    updates=0;skipped=0;steps=0;sampled_terminal=0;sampled_count=0
    horizon_counts={1:0,2:0,3:0}

    def export():
        return dict(format_version=1,algorithm='Double DQN',seed=seed,config=asdict(Config()),
                    signal_column='observed_price',price_mean=mean,price_std=std,battery=asdict(battery),
                    reward_scale=reward_scale,gamma=.99,n_step=n_step,per=per,
                    learning_method=dict(n_step=n_step,per=per,alpha=.5 if per else None,
                        beta_start=.4 if per else None,beta_end=1. if per else None),
                    layers=[dict(weight=m.weight.detach().numpy().tolist(),bias=m.bias.detach().numpy().tolist())
                            for m in net if isinstance(m,nn.Linear)])

    for episode in range(160):
        day=days[int(rng.integers(len(days)))]
        sampled_days.append(str(day.timestamp.iloc[0].date()))
        prices,signals=day.price_aud_mwh.to_numpy(),day.observed_price.to_numpy()
        energy,total=battery.initial_energy,0.
        epsilon=max(.05,1.-episode/(160*.8))
        if builder.pending:raise ValueError('Cross-day n-step queue')
        for t,price in enumerate(prices):
            state=make_state(energy,signals[t],t,len(prices),mean,std,battery)
            with torch.no_grad():
                if rng.random()<epsilon:action=int(rng.integers(3))
                else:action=int(net(torch.tensor(state)).argmax())
            energy,power=transition(energy,[0,battery.power_mw,-battery.power_mw][action],len(prices)-t-1,battery)
            reward=-power*battery.dt_hours*price-abs(power)*battery.dt_hours*battery.degradation_per_mwh
            total+=reward
            done=t==len(prices)-1
            nxt=np.zeros(5,dtype=np.float32) if done else make_state(energy,signals[t+1],t+1,len(prices),mean,std,battery)
            for item in builder.push(state,action,reward/reward_scale,nxt,done):
                memory.add(item);horizon_counts[item[-1]]+=1
            steps+=1
            # Consume the original uniform-replay RNG regardless of treatment.
            if steps>=64 and t%2==0:
                reference=rng.choice(steps,64,replace=False)
                if len(memory)<64:
                    skipped+=1
                    continue
                if per:indices,weights=memory.sample_per(replay_rng,64,beta_at(steps))
                else:indices=memory.sample_uniform_paired(reference,replay_rng);weights=None
                batch=[memory.items[int(i)] for i in indices]
                states,action_indices,rewards,next_states,dones,horizons=zip(*batch)
                x,xn=torch.tensor(np.array(states)),torch.tensor(np.array(next_states))
                q=net(x).gather(1,torch.tensor(action_indices)[:,None]).squeeze(1)
                with torch.no_grad():
                    y=targets(net(xn),target(xn),torch.tensor(rewards,dtype=torch.float32),torch.tensor(dones),horizons)
                absolute_td=(y.float()-q).detach().abs().numpy()
                if per:
                    loss=(nn.functional.smooth_l1_loss(q,y.float(),reduction='none')*torch.tensor(weights)).mean()
                else:loss=nn.functional.smooth_l1_loss(q,y.float())
                optimizer.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),5.)
                optimizer.step()
                if per:memory.update(indices,absolute_td)
                updates+=1
                sampled_terminal+=int(sum(dones));sampled_count+=len(batch)
                losses.append(float(loss.detach()));qlevels.append(float(q.detach().abs().max()))
                weight_means.append(1. if weights is None else float(weights.mean()))
                sampled_horizons.extend(horizons)
        if builder.pending:raise ValueError('Incomplete day flush')
        if (episode+1)%5==0:target.load_state_dict(net.state_dict())
        if (episode+1)%10==0:
            artifact=export()
            score=float(rollout(frame,validation,artifact,battery).net_aud.sum())
            history.append(dict(episode=episode+1,validation_net_aud=score,training_day_net_aud=total,
                mean_td_huber_loss=float(np.mean(losses)),max_abs_batch_q=float(max(qlevels)),
                sampled_unique_days=len(set(sampled_days)),epsilon=epsilon))
            diagnostics.append(dict(episode=episode+1,optimizer_updates=updates,skipped_updates=skipped,
                replay_size=len(memory),mean_importance_weight=float(np.mean(weight_means)),
                sampled_mean_horizon=float(np.mean(sampled_horizons)),beta=beta_at(steps) if per else None,
                sampled_terminal_fraction=sampled_terminal/max(sampled_count,1)))
            losses=[];qlevels=[];weight_means=[];sampled_horizons=[]
            if score>best_score:
                best_score,best=score,artifact;best['selected_episode']=episode+1
            if (episode+1)%80==0:print(f'seed{seed}: {episode+1}/160, n={n_step}, PER={per}, updates={updates}',flush=True)
    best.update(validation_net_aud=best_score,requested_episodes=160,history=history,
                sampled_training_days=sampled_days,environment_steps=steps,optimizer_updates=updates,
                skipped_updates=skipped,learning_diagnostics=diagnostics,replay_horizon_counts=horizon_counts,
                selected_on='2025 September-October cumulative validation net return')
    return best
