from pathlib import Path
import os
home=Path(__file__).resolve().parent
base=Path("/mnt/workspace/gf-amd-1216")
import numpy as np
def get(k,n):
 data=[np.load(f) for f in sorted(home.glob(k+"[0-9]*.npz"))]
 a=np.concatenate([v["a"] for v in data])
 assert a.shape==(2*n,3,2304)
 return a[1::2,-1]
raw=np.concatenate([get("hint",276),get("safe",64)])
np.save(home/"new.npy",raw)
os.chdir(base)
s=Path("stage17/confirm17.py").read_text()
import sys
sys.argv=["eval","mini",str(home/"new.npy")]
exec(s.split(" outputs=[]")[0])
import textwrap
exec(textwrap.dedent(" def feat"+s.split(" def feat")[1].split(" y=((")[0]))
for mode in ["sft","grpo"]:
 if mode=="grpo":
  state=load_file(str(home.parents[2]/"lab19/free/mini64.safetensors"),device="cuda:0")
  for n,v in last.named_parameters():
   if v.requires_grad:v.copy_(state[n])
  proj=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,x.size(1))).cuda()
  proj.load_state_dict({k[3:]:v for k,v in state.items() if k.startswith("AR.")})
 outputs=[]
 for b in x.split(32):outputs+=gen(b)
 ft=feat(outputs)
 y=((ft-ar["center"])@ar["basis"].T)@ar["coeff"] if mode=="sft" else proj((ft-state["center"])*48)
 assert t.isfinite(y).all()
 json.dump(outputs,open(home/(mode+".json"),"w"),ensure_ascii=False)
 np.save(home/(mode+".npy"),(y*ar["sd"]+ar["mean"]).cpu().numpy())
 print(mode,len(outputs),len(set(outputs)),outputs[:2])
print("AVDONE")
