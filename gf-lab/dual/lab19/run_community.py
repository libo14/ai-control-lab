import ast
import gc
import json
import re
import time
from pathlib import Path
import torch
import yaml
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

run=Path(__file__).parent
base_path=run.parent/'weights/target'
source=json.loads((run.parent/'result.json').read_text())
original=torch.load(run.parent/'activation.pt',map_location='cpu',weights_only=True).double()
result={'status':'starting','implementation':'NLA at Home community LoRA','gpu':torch.cuda.get_device_name(),
        'prompt':source['prompt'],'token':source['final_token'],'layer_zero_based':20,'precision':'bfloat16',
        'original_activation_norm':original.norm().item(),'stages':{'target_prior':source['stage_metrics']['target']}}
start=time.monotonic()

def save():
    result['av_ar_elapsed_seconds']=round(time.monotonic()-start,3)
    (run/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def stage(role,tick):
    torch.cuda.synchronize()
    result['stages'][role]={'elapsed_seconds':round(time.monotonic()-tick,3),
        'peak_cuda_allocated_mib':round(torch.cuda.max_memory_allocated()/2**20,2),
        'peak_cuda_reserved_mib':round(torch.cuda.max_memory_reserved()/2**20,2)}
    print('STAGE',role,result['stages'][role],flush=True)
    save()

def model(role):
    print('LOAD',role,flush=True)
    torch.cuda.reset_peak_memory_stats()
    base=AutoModelForCausalLM.from_pretrained(base_path,local_files_only=True,dtype=torch.bfloat16,
            use_safetensors=True,device_map={'':'cuda:0'},attn_implementation='eager')
    return PeftModel.from_pretrained(base,run/role,is_trainable=False,autocast_adapter_dtype=False).eval()

def read_prompt(injection):
    fields={'INJECTION_CHAR':injection,'depth_pct':round(100*(20+0.5)/28)}
    readme=(run/'av/README.md').read_text(encoding='utf-8')
    for block in re.findall(r'```python[^\n]*\n(.*?)```', readme, re.S):
        for line in ast.parse(block).body:
            if not isinstance(line,ast.Assign) or not any(isinstance(t,ast.Name) and t.id=='av_prompt' for t in line.targets):
                continue
            parts=line.value.values
            prompt=''.join(x.value if isinstance(x,ast.Constant) else str(fields[x.value.id]) for x in parts)
            assert prompt.endswith('<explanation>') and injection in prompt
            return prompt
    raise ValueError('Expected the AV model card to provide its original prompt template')

def tokens_for(tok,text,injection_id):
    ids=tok.encode(text,add_special_tokens=False).ids
    hits=[i for i,value in enumerate(ids) if value==injection_id]
    assert len(hits)==1,hits
    return torch.tensor([ids],device='cuda'),hits[0]

@torch.inference_mode()
def main():
    result['adapters']={role:(run/role/'verified_revision.txt').read_text().split()[0] for role in ('av','ar')}
    assert original.shape==(3584,) and torch.isfinite(original).all() and original.norm()>0
    tok=Tokenizer.from_file(str(base_path/'tokenizer.json'))
    av_meta=yaml.safe_load((run/'av/nla_meta.yaml').read_text())
    ar_meta=yaml.safe_load((run/'ar/nla_meta.yaml').read_text())
    tok_meta=ar_meta['tokens']
    injection=tok_meta['injection_char']
    injection_id=tok_meta['injection_token_id']
    assert tok.encode(injection,add_special_tokens=False).ids==[injection_id]
    layer=ar_meta['extraction_layer_index']
    assert layer==20
    ids,pos=tokens_for(tok,read_prompt(injection),injection_id)
    tick=time.monotonic()
    av=model('av')
    embeds=av.get_input_embeddings()(ids).clone()
    embeds[0,pos]=(original/original.norm()*av_meta['extraction']['injection_scale']).to(embeds)
    output=av.generate(inputs_embeds=embeds,attention_mask=torch.ones_like(ids),max_new_tokens=120,
        do_sample=False,pad_token_id=tok.token_to_id('<|im_end|>'),use_cache=True)
    output_ids=output[0].tolist()
    if output_ids[:ids.shape[1]]==ids[0].tolist():
        output_ids=output_ids[ids.shape[1]:]
    raw=tok.decode(output_ids,skip_special_tokens=True)
    explanation=raw.removeprefix('<explanation>').split('</explanation>',1)[0].strip()
    assert explanation,'The AV did not generate an explanation'
    result['explanation']=explanation
    result['av_raw_text']=raw
    result['explanation_closed']=('</explanation>' in raw)
    result['status']='av_complete'
    stage('av',tick)
    del av,embeds,output,ids
    gc.collect()
    torch.cuda.empty_cache()
    rendered=ar_meta['prompt_templates']['ar'].format(explanation=explanation,injection_char=injection)
    ids,pos=tokens_for(tok,rendered,injection_id)
    tick=time.monotonic()
    ar=model('ar')
    outputs=ar.get_base_model().model(input_ids=ids,attention_mask=torch.ones_like(ids),
            output_hidden_states=True,use_cache=False)
    reconstructed=outputs.hidden_states[layer+1][0,pos].float().cpu()
    assert reconstructed.shape==original.shape and torch.isfinite(reconstructed).all() and reconstructed.norm()>0
    torch.save(reconstructed,run/'reconstruction.pt')
    ref=original/original.norm()
    got=reconstructed.double()/reconstructed.double().norm()
    result['cosine_similarity']=torch.dot(ref,got).item()
    result['normalized_mse']=(ref-got).square().sum().item()
    result['status']='complete'
    stage('ar',tick)
    result['peak_cuda_allocated_mib']=max(x['peak_cuda_allocated_mib'] for x in result['stages'].values())
    result['peak_cuda_reserved_mib']=max(x['peak_cuda_reserved_mib'] for x in result['stages'].values())
    save()
    print('COMMUNITY NLA COMPLETE',json.dumps(result,ensure_ascii=False),flush=True)

try:
    main()
except Exception as exc:
    result['status']='error'
    result['error']=repr(exc)
    save()
    raise
