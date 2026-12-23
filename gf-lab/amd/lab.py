"""Offline smoke tests and activation tap for Goodfire ROCm port. No model downloads."""
import sys,os,time,json,subprocess,platform,shutil,importlib.util,statistics
from pathlib import Path
from contextlib import contextmanager
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'inference/src'))
from goodfire_inference.mmp import ChoiceMonitor,PlatformProbe,MonitorConfig

@contextmanager
def tap(module,position=-1):
    """For a single unpadded forward. Keep every invocation of a shared module, in order."""
    samples=[]
    def collect(mod,args,kwargs):
        h=args[0] if args else kwargs.get("hidden_states")
        if not isinstance(h,torch.Tensor) or h.ndim!=3:
            raise ValueError("Select a verified module with [batch,tokens,hidden] input")
        samples.append(h[:,position,:].detach().clone())
    handle=module.register_forward_pre_hook(collect,with_kwargs=True)
    try:yield samples
    finally:handle.remove()

def project(h,w,b):
    return torch.addmm(b.float(),h.float(),w.float().t())

def meanmax(z,window):
    """Single request, full sequence. FP32 prefix differences require O(tokens*channels)."""
    if z.ndim!=2 or not len(z) or window<1:raise ValueError('invalid input')
    p=z.float().cumsum(0)
    n=min(window-1,len(z))
    start=p[:n]/torch.arange(1,n+1,device=z.device).unsqueeze(1)
    if n==len(z):return start
    rest=(p[n:]-torch.cat([torch.zeros_like(p[:1]),p[:-window]],0))/window
    return torch.cat((start,rest.cummax(0).values))

def span_score(z,read,bias,positive):
    """A single *already delimited* span, shared or separate left and right features."""
    d=read.size(-1)
    if z.shape[1] not in (d,2*d) or not len(z):raise ValueError('bad span dimensions')
    z=z.float()
    m=z[:,:d].T@z[:,-d:]/len(z)
    sq=m.square()
    m=m*(sq.sum(1,keepdim=True)+1e-4).pow(-3/16)*(sq.sum(0,keepdim=True)+1e-4).pow(-3/16)
    logits=(read.float()*m).sum((1,2))+bias.float()
    mask=torch.zeros_like(logits,dtype=torch.bool)
    mask[positive]=True
    return logits.masked_fill(~mask,-torch.inf).logsumexp(0)-logits.masked_fill(mask,-torch.inf).logsumexp(0)

def stream(rows,rule='review'):
    """MMP v1 -> synthetic SSE, with one-token scoring lag."""
    monitor=MonitorConfig(rule,'always',0.5,probe='demo')
    m=ChoiceMonitor((monitor,),(PlatformProbe('demo','lab',1),),prompt_rows=False,prompt_scores=False)
    frames=[]
    for i in range(len(rows)+1):
        end=i==len(rows)
        role,seg=m.step(new_tokens=0 if end else 1,probe_scores={'demo':[] if not i else [float(rows[i-1])]},prompt_probe_scores=None,prompt_tokens=1,finished=end,aborted=False)
        def emit(delta,reason=None):
            frames.append({'id':'x','object':'chat.completion.chunk','created':1,'model':'offline','choices':[{'index':0,'delta':delta,'finish_reason':reason}]})
        if role:emit({'role':'assistant','monitoring':role})
        delta={'monitoring':seg}
        if not end:delta['content']='x'
        emit(delta,'stop' if end else None)
    return frames

def wire(frames):
    return (''.join('data: '+json.dumps(f)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode()

def rust_host():
    host=ROOT/'bin'/('replay.exe' if os.name=='nt' else 'replay')
    if host.is_file() and platform.machine().lower() in ('amd64','x86_64') and (sys.platform.startswith('linux') or os.name=='nt'):
        if os.name!='nt':host.chmod(0o755)
        return host
    if not shutil.which('cargo'):return None
    subprocess.run(['cargo','build','--offline','--locked','--example','replay'],cwd=ROOT/'monitor',check=True)
    return ROOT/'monitor/target/debug/examples'/host.name

def replay():
    exe=rust_host()
    for level,rule in [(.1,'review'),(.5,'review'),(.9,'review'),(.9,'audit')]:
        x=torch.full((6,1),level)
        rows=meanmax(project(x,torch.ones(1,1),torch.zeros(1)),2).flatten().tolist()
        frames=stream(rows,rule)
        found=any(rule in f['choices'][0]['delta']['monitoring'].get('events',{}) for f in frames)
        assert found==(level>=.5)
        if exe:
            run=subprocess.run([str(exe)],input=wire(frames),capture_output=True,timeout=30)
            if run.returncode:raise RuntimeError(run.stderr.decode(errors='replace'))
            res=json.loads(run.stdout)
            stop=found and rule=='review'
            assert res['stopped']==stop and res['text']==('' if stop else 'x'*len(rows)),res
            assert res['finish']==('content_filter' if stop else 'stop'),res
            assert bool(res['events'])==found,res
    return 'PASS: MMP + Rust Full Hold (4)' if exe else 'PARTIAL: MMP only, missing Rust host'

def fixture(device):
    torch.manual_seed(1729)
    t,h,d=73,2304,16
    x=torch.randn(t,h).to(device).bfloat16()
    w=torch.randn(d,h).to(device)/48
    b=torch.randn(d).to(device)*.01
    r=torch.randn(2,d,d).to(device)/d
    q=torch.zeros(2,device=device)
    ids=torch.full((t,),4,device=device,dtype=torch.long)
    ids[0]=7;ids[-1]=8
    return x,w,b,r,q,ids

def reference(device):
    x,w,b,r,q,ids=fixture(device)
    z=project(x,w,b)
    a=meanmax(z[:,:1],16)
    cov=span_score(z,r,q,[1])
    ref=x.double().cpu()@w.double().cpu().T+b.double().cpu()
    exact=torch.stack([ref[max(0,i-15):i+1,0].mean() for i in range(len(x))])
    exact[15:]=exact[15:].cummax(0).values
    torch.testing.assert_close(a[:,0].cpu().double(),exact,atol=1e-4,rtol=1e-4)
    m=sum(torch.outer(v,v) for v in ref)/len(ref)
    scale=(m.square().sum(0)+1e-4)**(-3/16)
    logits=(r.double().cpu()*m*scale*scale[:,None]).sum((1,2))+q.double().cpu()
    torch.testing.assert_close(cov.cpu().double(),logits[1]-logits[0],atol=1e-4,rtol=1e-4)
    layer=torch.nn.Identity()
    with tap(layer) as seen:
        for i in range(3):layer(x.unsqueeze(0)+i)
    assert len(seen)==3 and torch.equal(seen[2][0],x[-1]+2)
    return 'PASS: torch FP32 vs FP64 + repeated hook'

@torch.inference_mode()
def gpu():
    from goodfire_inference import api
    x,w,b,r,q,ids=fixture('cuda')
    cu=torch.tensor([0,len(ids)],device=x.device,dtype=torch.int32)
    def make(w,b,agg):
        ck=dict(weight=w,bias=b,aggregation=agg)
        return api.Probe.from_checkpoint(ck,device=x.device)
    a=make(w[:1],b[:1],dict(type='meanmax',window=16,reset='never'))
    c=make(w,b,dict(type='covariance',readout=r,bias=q,positive=[1],span_patterns=dict(opening=[7],closing=[8])))
    z=project(x,w,b)
    expected=torch.full((len(ids),2),torch.nan,device=x.device)
    expected[:,0]=meanmax(z[:,:1],16)[:,0]
    expected[-1,1]=span_score(z,r,q,[1])
    def compare(a,b):
        torch.testing.assert_close(a,b,equal_nan=True,atol=1e-4,rtol=1e-4)
    for pair,ref in [(a,expected[:,:1]),(c,expected[:,1:]),(api.ProbeSet([a,c]),expected)]:
        full,state,_=api.probe_fwd_prefill(pair,x,ids,cu)
        compare(full,ref)
        i=21
        first,part,_=api.probe_fwd_prefill(pair,x[:i],ids[:i],cu.new_tensor([0,i]))
        cont,part,_=api.probe_fwd_continual_prefill(pair,x[i:-1],ids[i:-1],cu.new_tensor([0,len(x)-i-1]),part)
        last,part=api.probe_fwd_decode(pair,x[-1:],ids[-1:],part)
        compare(torch.cat([first,cont,last]),ref)
        # Closed spans have undefined scratch bytes. Compare the next span's scores.
        def resume(s):
            return api.probe_fwd_continual_prefill(pair,x,ids,cu,s)[0]
        compare(resume(state),resume(part))
    decision=monitor_scores(full[:,0])
    def bench(fn):
        for _ in range(10):fn()
        torch.cuda.synchronize()
        marks=[torch.cuda.Event(enable_timing=True) for _ in range(101)]
        for evt in marks[:-1]:evt.record();fn()
        marks[-1].record();torch.cuda.synchronize()
        samples=sorted(s.elapsed_time(e) for s,e in zip(marks,marks[1:]))
        return {'p50_ms':statistics.median(samples),'p95_ms':samples[94]}
    return dict(benchmark_result(api,pair,x,ids,cu,bench),replay_stopped=decision['stopped'])

def monitor_scores(scores,rule='review'):
    """Offline single-stream protocol check. Returns dummy text, never user content."""
    if rule not in ('review','audit') or scores.ndim!=1 or not scores.numel() or not torch.isfinite(scores).all():
        raise ValueError('expected finite per-token scores for review or audit')
    exe=rust_host()
    if not exe:raise RuntimeError('Missing Monitor replay host')
    frames=stream(scores.detach().cpu().tolist(),rule)
    result=json.loads(subprocess.run([str(exe)],input=wire(frames),capture_output=True,check=True,timeout=30).stdout)
    if result['stopped']!=(rule=='review' and scores.max().item()>=.5):
        raise RuntimeError('Unexpected monitor decision')
    return result

def benchmark_result(api,pair,x,ids,cu,bench):
    _,part,_=api.probe_fwd_prefill(pair,x[:-1],ids[:-1],cu.new_tensor([0,len(x)-1]))
    return {'parity':'PASS','prefill_73x2304':bench(lambda:api.probe_fwd_prefill(pair,x,ids,cu)),
            'decode_one':bench(lambda:api.probe_fwd_decode(pair,x[-1:],ids[-1:],part))}

def run():
    report={'torch':torch.__version__,'hip':torch.version.hip,'cuda':torch.version.cuda,'cpu':reference('cpu'),'protocol':replay()}
    if not torch.cuda.is_available():
        report['gpu']='SKIPPED: no GPU'
    else:
        prop=torch.cuda.get_device_properties(0)
        report.update(device=prop.name,arch=getattr(prop,'gcnArchName','unknown'))
        report['torch_gpu']=reference('cuda')
        try:
            subprocess.run([sys.executable,str(ROOT/'check_math.py')],env=dict(os.environ,GF_DEVICE='cuda',TRITON_INTERPRET='0'),check=True)
            report['gpu']=gpu()
        except Exception:
            import traceback
            report['gpu']='FAILED: see traceback, PyTorch reference only'
            report['error']=traceback.format_exc()
    print(json.dumps(report,indent=2))
    return report
if __name__=='__main__':run()

