"""Read-only instrumentation of the unchanged release trainer."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--seed',type=int,default=19)
args=parser.parse_args()
repo=args.repo.resolve();out=args.output.resolve()
out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(repo))
import numpy as np
import pandas as pd
import torch
from dqnlab import train_factorial
from dqnlab.workbench import training_parts,load_model

parameters=[];gradients=[];actions=[];rngs=[];indices=[]
qs=[];ys=[];losses=[];state_hashes=[];next_online=[];next_target=[]
checkpoints=[]

def digest(value):
    return hashlib.sha256(value).hexdigest()

def flatten(net,gradient=False):
    return np.concatenate([(p.grad if gradient else p).detach().numpy().ravel().copy() for p in net.parameters()])

def audit(event,local):
    net=local['net']
    if event=='init':
        parameters.append(flatten(net))
        (out/'initial-rng.json').write_text(json.dumps({'numpy':local['rng'].bit_generator.state,
            'replay':local['replay_rng'].bit_generator.state,
            'torch':digest(torch.get_rng_state().numpy().tobytes())},indent=2))
    elif event=='action':
        with torch.no_grad():
            q=net(torch.tensor(local['state'])).numpy()
        actions.append(np.r_[local['episode']+1,local['t'],local['energy'],local['price'],
                                local['state'],local['action'],q])
        rngs.append(digest(json.dumps(local['rng'].bit_generator.state,sort_keys=True).encode()))
    elif event=='update':
        parameters.append(flatten(net));gradients.append(flatten(net,True))
        indices.append(np.asarray(local['indices']).copy())
        qs.append(local['q'].detach().numpy().copy());ys.append(local['y'].detach().numpy().copy())
        losses.append(float(local['loss'].detach()))
        state_hashes.append(digest(local['x'].numpy().tobytes()+local['xn'].numpy().tobytes()))
    elif event=='checkpoint':
        artifact=local['artifact']
        episode=local['episode']+1
        (out/f'checkpoint_{episode:03}.json').write_text(json.dumps(artifact))
        checkpoints.append({'episode':episode,'validation':local['score']})

source=inspect.getsource(train_factorial)
modified=source.replace('    target.load_state_dict(net.state_dict())\n',
                        "    target.load_state_dict(net.state_dict())\n    audit('init',locals())\n",1)
modified=modified.replace('            energy,power=transition(',
                          "            audit('action',locals())\n            energy,power=transition(",1)
modified=modified.replace('                optimizer.step()\n',
                          "                optimizer.step()\n                audit('update',locals())\n",1)
modified=modified.replace('            history.append(dict(',
                          "            audit('checkpoint',locals())\n            history.append(dict(",1)
assert modified.count('audit(')==4
(out/'instrumented_train.py').write_text(modified)
namespace={'__name__':'dqnlab.diagnostic_trace','__package__':'dqnlab','audit':audit}
exec(compile(modified,str(out/'instrumented_train.py'),'exec'),namespace)
original_targets=namespace['targets']
def traced_targets(online,target,*rest,**kwargs):
    next_online.append(online.detach().numpy().copy())
    next_target.append(target.detach().numpy().copy())
    return original_targets(online,target,*rest,**kwargs)
namespace['targets']=traced_targets

frame,training,validation,_=training_parts()
model=namespace['train'](frame,training,validation,seed=args.seed,n_step=3,per=False)
(out/'model.json').write_text(json.dumps(model,indent=2))
np.savez_compressed(out/'trace.npz',parameters=parameters,gradients=gradients,actions=actions,
                    rng=rngs,indices=indices,q=qs,y=ys,loss=losses,state_hashes=state_hashes,
                    next_online=next_online,next_target=next_target)
environment={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
             'numpy':np.__version__,'pandas':pd.__version__,
             'torch_config':torch.__config__.show(),'parallel':torch.__config__.parallel_info(),
             'numpy_config':np.show_config(mode='dicts'),'env':{k:os.environ.get(k) for k in
                 ('ATEN_CPU_CAPABILITY','MKL_CBWR','MKL_ENABLE_INSTRUCTIONS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
             'source_sha256':digest((repo/'dqnlab/train_factorial.py').read_bytes()),
             'torch_cpu_sha256':hashlib.file_digest((Path(torch.__file__).parent/'lib/torch_cpu.dll').open('rb'),'sha256').hexdigest()}
(out/'environment.json').write_text(json.dumps(environment,indent=2))
reference=load_model(args.seed)
comparison={'reference_layers_exact':model['layers']==reference['layers'],
            'reference_history_exact':model['history']==reference['history'],
            'selected_episode':model['selected_episode'],'actions':len(actions),'updates':len(indices)}
(out/'comparison.json').write_text(json.dumps(comparison,indent=2))
print(json.dumps(comparison),flush=True)
