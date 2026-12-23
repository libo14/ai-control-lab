import torch,json,time,os,sys,glob,traceback,transformers
from transformers import Inkling2LoopForConditionalGeneration as Model,AutoTokenizer,AutoConfig
sys.path.insert(0,glob.glob('goodfire-*')[0]);import lab
torch.set_grad_enabled(False);torch.manual_seed(1729);path='/tmp/ink'
t=AutoTokenizer.from_pretrained(path);cfg=AutoConfig.from_pretrained(path)
print(transformers.__version__,type(t),type(cfg));start=time.time()
m,info=Model.from_pretrained(path,use_kernels=False,dtype=torch.bfloat16,device_map={'':'cuda:0'},output_loading_info=True,attn_implementation='eager',experts_implementation='eager');m.eval()
print('loaded',time.time()-start,str(info)[:600]);json.dump(info,open('load.json','w'),default=str)
assert not any(info.get(k) for k in ['missing_keys','mismatched_keys','error_msgs'])
layer=m.model.language_model.layers[12]
def forward(texts,hook=True):
 t.padding_side='right'
 if t.pad_token_id is None:t.pad_token_id=t.eos_token_id or 0
 b=t(texts,padding=True,return_tensors='pt').to('cuda');mask=b.attention_mask;pos=mask.sum(1)-1;idx=torch.arange(len(texts),device='cuda');out=[]
 def grab(mod,args):out.append(args[0][idx,pos].detach().clone())
 h=layer.register_forward_pre_hook(grab) if hook else None
 try:z=m(input_ids=b.input_ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits.float()
 finally:
  if h:h.remove()
 if hook:assert len(out)==3
 return z,out,pos
sample=['模拟邮件草稿。']
a=forward(sample,False)[0];b,v,pos=forward(sample);torch.testing.assert_close(a,b);assert torch.isfinite(b).all()
r=dict(layer=12,calls=len(v),position=int(pos[0]),logit_max=float((a-b).abs().max()),top=t.decode(b[0,-1].argmax().item()),norm=[float(x.float().norm()) for x in v],peak=torch.cuda.max_memory_allocated());print(r);json.dump(r,open('hook.json','w'))
for _ in range(1800):
 if os.path.exists('quit.flag'):break
 for job in ['smoke','main','extra']:
  if not os.path.exists(job+'.go'):continue
  os.rename(job+'.go',job+'.running')
  try:exec(open('collect.py').read());os.rename(job+'.running',job+'.done')
  except Exception:traceback.print_exc();os.rename(job+'.running',job+'.err')
 time.sleep(1)
