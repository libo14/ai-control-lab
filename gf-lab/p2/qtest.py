import torch as t,glob
from transformers import AutoConfig,AutoTokenizer,Qwen4MoeForConditionalGeneration as M
from safetensors import safe_open
p='/tmp/gf-q4';a=AutoConfig.from_pretrained(p);tok=AutoTokenizer.from_pretrained(p+'/tokenizer-compat');print(type(tok),tok.pad_token_id);print(tok.apply_chat_template([dict(role='user',content='好')],tokenize=False,enable_thinking=False,add_generation_prompt=True)[:120])
with t.device('meta'):m=M(a)
print(type(m.model.language_model.layers[20]),sum(p.numel() for p in m.parameters()))
with safe_open(glob.glob(p+'/*.safetensors')[0],framework='pt') as f:print('shard',len(f.keys()))
