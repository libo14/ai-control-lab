import numpy as np
samples=json.load(open('main.json'));batched=np.load('/tmp/main.npy');tests=[]
for i in [0,2,240,242,320,322,360,362]:
 z,vs,p=forward([samples[i]['draft']]);a=torch.stack(vs,1)[0].float().cpu();b=torch.from_numpy(batched[i]);tests.append(dict(id=i+1,cos=torch.nn.functional.cosine_similarity(a,b).tolist(),maxabs=float((a-b).abs().max())))
json.dump(tests,open('padding.json','w'));print('padding',min(min(x['cos']) for x in tests))
