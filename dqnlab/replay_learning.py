"""N-step transitions and proportional PER, isolated from legacy experiments."""
from collections import deque
import numpy as np


class NStep:
    def __init__(self,n=1,gamma=.99):
        if n not in (1,3):raise ValueError('Predeclared n is 1 or3')
        self.n,self.gamma=n,gamma
        self.pending=deque()

    def _emit(self):
        segment=list(self.pending)[:self.n]
        first,last=segment[0],segment[-1]
        reward=sum(self.gamma**i*transition[2] for i,transition in enumerate(segment))
        self.pending.popleft()
        # state, action, discounted reward, final next_state, done, horizon
        return first[0],first[1],reward,last[3],last[4],len(segment)

    def push(self,state,action,reward,next_state,done):
        self.pending.append((state,action,reward,next_state,float(done)))
        emitted=[]
        if len(self.pending)>=self.n:emitted.append(self._emit())
        if done:
            while self.pending:emitted.append(self._emit())
        return emitted


class Replay:
    def __init__(self,capacity=20000,alpha=.5):
        self.capacity,self.alpha=capacity,alpha
        self.items=[]
        self.priorities=np.empty(capacity,dtype=np.float64)
        self.maximum=1.0

    def __len__(self):return len(self.items)

    def add(self,transition):
        # This round has7680 transitions, below capacity. Fail rather than
        # silently misalign paired chronological replay indices on wraparound.
        if len(self.items)>=self.capacity:raise ValueError('Round budget exceeded replay capacity')
        self.priorities[len(self.items)]=self.maximum
        self.items.append(transition)

    def probabilities(self):
        priority=self.priorities[:len(self)]
        if len(priority)==0 or not np.isfinite(priority).all() or (priority<=0).any():
            raise ValueError('Invalid priorities')
        values=priority**self.alpha
        return values/values.sum()

    def sample_per(self,rng,size,beta):
        p=self.probabilities()
        indices=rng.choice(len(self),size=size,replace=True,p=p)
        # Global normalization, rather than using the sampled batch maximum.
        weights=(p[indices]/p.min())**(-beta)
        return indices,weights.astype(np.float32)

    def sample_uniform_paired(self,reference,rng,size=64):
        eligible=np.asarray(reference)[np.asarray(reference)<len(self)]
        if len(eligible)<size:
            remaining=np.setdiff1d(np.arange(len(self)),eligible,assume_unique=True)
            eligible=np.r_[eligible,rng.choice(remaining,size-len(eligible),replace=False)]
        return eligible

    def update(self,indices,absolute_td):
        values=np.asarray(absolute_td,dtype=np.float64)+1e-6
        if not np.isfinite(values).all() or (values<=0).any():raise ValueError('Invalid TD priorities')
        for i in np.unique(indices):self.priorities[i]=values[np.asarray(indices)==i].max()
        self.maximum=max(self.maximum,float(values.max()))


def targets(online_next,target_next,rewards,dones,horizons,gamma=.99):
    import torch
    choices=online_next.argmax(dim=1,keepdim=True)
    discounts=torch.tensor([gamma**int(k) for k in horizons],dtype=rewards.dtype,device=rewards.device)
    return rewards+discounts*(1-dones)*target_next.gather(1,choices).squeeze(1)


def beta_at(environment_step,total_steps=7680):
    return .4+.6*(environment_step-1)/(total_steps-1)
