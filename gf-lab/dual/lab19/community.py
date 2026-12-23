from pathlib import Path
import numpy as np,torch,json,time
from torch.nn.functional import normalize
code=Path('community-lora/run_community.py')
exec(compile(code.read_text().split('@torch.inference_mode()')[0],str(code),'exec'),dict_ctx:={'__file__':str(code.resolve())})
globals().update({k:v for k,v in dict_ctx.items() if not k.startswith('__')})
torch.set_grad_enabled(False)
av_meta,ar_meta=[yaml.safe_load((run/i/'nla_meta.yaml').read_text()) for i in ['av','ar']]
tok=Tokenizer.from_file(str(base_path/'tokenizer.json'))
t=ar_meta['tokens'];inj=t['injection_char'];iid=t['injection_token_id']
ids,pos=tokens_for(tok,read_prompt(inj),iid)
x=normalize(torch.from_numpy(np.load('lab19/h21.npy')[600:]).cuda())
a=model('av')
texts=[]
for i in range(0,len(x),32):
 b=x[i:i+32]
 e=a.get_input_embeddings()(ids).repeat(len(b),1,1)
 e[:,pos]=(b*av_meta['extraction']['injection_scale']).to(e)
 z=a.generate(inputs_embeds=e,attention_mask=torch.ones(e.shape[:2],device='cuda',dtype=torch.long),do_sample=False,max_new_tokens=120,pad_token_id=tok.token_to_id('<|im_end|>'))
 for row in z.tolist():
  s=tok.decode(row,skip_special_tokens=True)
  texts.append(s.removeprefix('<explanation>').split('</explanation>',1)[0].strip())
 print('generated',len(texts))
 json.dump(texts,open('lab19/community.json','w'))
del a
torch.cuda.empty_cache()
r=model('ar')
ys=[]
for i in range(0,len(texts),16):
 enc=[tokens_for(tok,ar_meta['prompt_templates']['ar'].format(explanation=s,injection_char=inj),iid) for s in texts[i:i+16]]
 arids=torch.nn.utils.rnn.pad_sequence([v[0] for v,p in enc],batch_first=True,padding_value=0)
 lens=torch.tensor([len(v[0]) for v,p in enc],device='cuda')
 mask=(torch.arange(arids.size(1),device='cuda')[None,:]<lens[:,None]).long()
 h=r.get_base_model().model(input_ids=arids,attention_mask=mask,use_cache=False,output_hidden_states=True).hidden_states[21]
 ys.append(h[range(len(enc)),[p for _,p in enc]].float())
y=normalize(torch.cat(ys))
np.save('lab19/community_recon.npy',y.cpu().numpy())
v=(x-x.mean(0)).square().sum()
score=dict(n=len(texts),unique=len(set(texts)),cos=float((x*y).sum(1).mean()),fve=float(1-(x-y).square().sum()/v),shift=float(1-(x-y.roll(1,0)).square().sum()/v))
print(score);json.dump(score,open('lab19/community_score.json','w'))