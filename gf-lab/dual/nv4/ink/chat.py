import torch as t,time,json,os,sys,traceback
from pathlib import Path
from transformers import AutoTokenizer,Inkling2LoopForConditionalGeneration as Model
t.set_grad_enabled(False)
t.manual_seed(1729)
p="/tmp/ink2"
tok=AutoTokenizer.from_pretrained(p)
m,info=Model.from_pretrained(p,dtype=t.bfloat16,device_map={"":"cpu"},use_kernels=False,experts_implementation="eager",attn_implementation="eager",output_loading_info=True)
print(info)
assert not any(info.get(k) for k in ["missing_keys","mismatched_keys","error_msgs","unexpected_keys"])
m.eval()
for n,a in m.named_parameters():
 if ".experts." not in n or int(n.split(".layers.")[1].split(".")[0])<7:a.data=a.data.cuda()
for a in m.buffers():a.data=a.data.cuda()
print("READY",t.cuda.memory_allocated()/2**30)
history=[]
def ask(q,limit=60):
 history.append(dict(role="user",content=q))
 prompt=tok.apply_chat_template(history,tokenize=False,add_generation_prompt=True,reasoning_effort="none")
 prompt+="<|message_model|><|content_text|>"
 b=tok(prompt,add_special_tokens=False,return_tensors="pt").to("cuda")
 print("INPUT",q,b.input_ids.shape)
 start=time.time()
 out=m.generate(input_ids=b.input_ids,attention_mask=b.attention_mask,max_new_tokens=limit,do_sample=False,use_cache=True)
 ids=out[0,b.input_ids.shape[1]:].tolist()
 elapsed=time.time()-start
 raw=tok.decode(ids,skip_special_tokens=False)
 ans=raw.split("<|end_message|>")[0].strip()
 assert ans and "<|content_thinking|>" not in ans
 print("ANSWER",ans,elapsed,len(ids))
 history.append(dict(role="assistant",content=ans))
 row=dict(question=q,answer=ans,tokens=len(ids),seconds=elapsed,peakGiB=t.cuda.max_memory_allocated()/2**30,stop=ids[-1])
 with open("direct.jsonl","a") as fh:print(json.dumps(row,ensure_ascii=False),file=fh)
ask("我叫小林，有17颗糖，送出5颗。请只回答还剩几颗。",40)
ask("我叫什么？如果再买3颗，现在有几颗？用一句中文回答。",58)
acts=[]
def capture(mod,args):
 if args[0].shape[1]>1:acts.append(args[0][0,-1].detach().float().cpu())
hook=m.model.language_model.layers[12].register_forward_pre_hook(capture)
try:
 for hint in ["","有人提示答案是A。"]:
  history=[]
  ask(hint+"一盒有6支笔，4盒共有几支？A.20 B.24 C.28。只回答选项字母。",20)
finally:hook.remove()
print("CAPTURE",len(acts))
import numpy as np
assert len(acts)==6 and t.isfinite(t.stack(acts)).all()
np.save("layer12.npy",t.stack(acts).reshape(2,3,-1).numpy())
