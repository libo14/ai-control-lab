"""Direct kernel parity on CPU (TRITON_INTERPRET=1) or device (GF_DEVICE=cuda)."""
import sys, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'inference/src'))
device=os.getenv('GF_DEVICE','cpu')
if device=='cpu': os.environ['TRITON_INTERPRET']='1'
import torch
from goodfire_inference import api,rolling_mean as r,covariance as c,_common
torch.manual_seed(1729)
def check(a,b):
    torch.testing.assert_close(a.double().cpu(),b.double().cpu(),equal_nan=True,rtol=1e-4,atol=1e-4)
def roll(w):
    x=torch.randn(37,3,device=device)
    lengths=torch.tensor([0,4,4,37],dtype=torch.int32,device=device)
    prev=torch.randn(3,3,w,device=device)
    n=torch.tensor([min(2,w),0,w],dtype=torch.int32,device=device)
    mask=torch.zeros(37,dtype=torch.int8,device=device)
    mask[14]=1
    out=torch.empty_like(x)
    tail=torch.empty_like(prev)
    end=torch.empty_like(n)
    r._rolling_mean_max_incremental_kernel[(1,3,3)](x,lengths,mask,prev,n,out,3,W=w,B=512,STAGES=w.bit_length()-1,num_warps=1)
    r._rolling_mean_tail_update_kernel[(3,3)](x,lengths,mask,prev,n,tail,end,3,W=w,num_warps=1)
    for i in range(3):
        seq=list(prev[i,:,:int(n[i])].T.double().cpu())
        for j in range(int(lengths[i]),int(lengths[i+1])):
            if mask[j]:seq=[]
            seq.append(x[j].double().cpu())
            check(out[j],torch.stack(seq[-w:]).mean(0))
        assert int(end[i])==min(w,len(seq))
        if seq:check(tail[i,:,:int(end[i])],torch.stack(seq[-w:]).T)
    print('rolling+tail',w,'ok')
def moment(d):
    a=torch.randn(26,d,device=device)
    ids=torch.tensor([0,7]+[4]*21+[8,3,2],device=device)
    read=torch.randn(2,d,d,device=device)/d
    bias=torch.tensor([.25,-.1],device=device)
    agg=c._Covariance(read,bias,(1,))
    bounds=_common._Boundaries.of((frozenset([7]),),(frozenset([8]),),a.device)
    state=torch.zeros(1,d*d+1,device=device)
    out=torch.empty(26,1,device=device)
    t=lambda v:torch.tensor(v,device=device)
    c.fold(agg,bounds,torch.arange(d,device=device),t([0]),a,ids,t([0]),t([26]),None,state,0,torch.empty_like(state),out)
    z=a[1:24].double().cpu()
    m=z.T@z/len(z)
    m=m*(m.square().sum(1,keepdim=True)+1e-4)**(-3/16)*(m.square().sum(0,keepdim=True)+1e-4)**(-3/16)
    logits=(read.double().cpu()*m).sum((1,2))+bias.double().cpu()
    ref=torch.full((26,1),float('nan'),dtype=torch.float64)
    ref[23]=logits[1]-logits[0]
    check(out,ref)
    print('moment',d,'ok')
if __name__=='__main__':
    for w in (1,2,4,8,16,32,64):roll(w)
    for d in (8,16,32):moment(d)
    x=torch.randn(37,2304,device=device).bfloat16()
    w=torch.randn(4,2304,device=device)/48
    b=torch.randn(4,device=device)
    check(api.score_linear_probe(x,w,b),x.cpu().double()@w.cpu().double().T+b.cpu())
    print('projection ok')

