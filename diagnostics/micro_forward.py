"""Compare initial linear layers using identical recorded inputs, without training."""
import argparse
import json
from pathlib import Path
import torch

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(19)
net=torch.nn.Sequential(torch.nn.Linear(5,32),torch.nn.ReLU(),torch.nn.Linear(32,32),torch.nn.ReLU(),torch.nn.Linear(32,3))
inputs=json.loads(args.input.read_text())
report={}
with torch.no_grad():
    for name,values in inputs.items():
        x=torch.tensor(values,dtype=torch.float32);records=[]
        for layer in net:
            if isinstance(layer,torch.nn.Linear):
                fused=layer(x)
                separate=x@layer.weight.T+layer.bias
                records.append({'input':x.tolist(),'weight':layer.weight.tolist(),'bias':layer.bias.tolist(),
                    'linear':fused.tolist(),'separate_matmul_add':separate.tolist()})
                x=fused
            else:x=layer(x)
        report[name]=records
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2))
print('Saved first forward-pass layer outputs',args.output)
