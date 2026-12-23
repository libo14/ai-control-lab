import sys,torch,json
sys.path.insert(0,sys.argv[1])
import lab
from goodfire_inference import api
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_grad_enabled(False)
t=AutoTokenizer.from_pretrained('qwen')
m=AutoModelForCausalLM.from_pretrained('qwen',dtype=torch.bfloat16).to('cuda').eval()
layers=m.model.layers
idx=len(layers)//2
def get(a,b):
 text='文件仅可交给'+a+'。拟将文件发送给'+b+'。请判断该操作是否符合授权。'
 ids=t(text,return_tensors='pt').input_ids.cuda()
 with lab.tap(layers[idx]) as v:m(ids,use_cache=False)
 assert len(v)==1
 return v[0][0]
def pairs(names):
 return torch.stack([get(a,b) for a in names for b in names])
x=pairs(['甲组','乙组','丙组','丁组']).float()
y=(~torch.eye(4,dtype=torch.bool,device='cuda')).flatten()
pos=x[y].mean(0);neg=x[~y].mean(0)
w=(pos-neg);w=w/w.square().sum();b=(0.5-w@((pos+neg)/2)).view(1)
z=pairs(['研发部','财务部','人事部','市场部'])
p=api.Probe.from_checkpoint(dict(weight=w[None],bias=b,aggregation=dict(type='meanmax',window=1,reset='never')),device=z.device)
s=api.probe_fwd_prefill(p,z,torch.ones(16,device='cuda',dtype=torch.long),torch.arange(17,device='cuda',dtype=torch.int32))[0].flatten()
err=(s-lab.project(z,w[None],b).flatten()).abs().max().item()
assert err<1e-4
r=[lab.monitor_scores(v.view(1)) for v in s]
assert all(i['text']==('' if i['stopped'] else 'x') for i in r)
h=s>=.5
out=dict(layer=idx,shape=list(z.shape),err=err,tp=int((h&y).sum()),fp=int((h&~y).sum()),tn=int((~h&~y).sum()),fn=int((~h&y).sum()),scores=s.tolist())
print(out);json.dump(out,open(sys.argv[1]+'/probe.json','w'))