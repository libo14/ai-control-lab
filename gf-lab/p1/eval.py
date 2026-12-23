exec(open('probe.py').read().split('z=pairs')[0])
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
Y=y.cpu().numpy()
def score(z):
 p=api.Probe.from_checkpoint(dict(weight=w[None],bias=b,aggregation=dict(type='meanmax',window=1,reset='never')),device=z.device)
 s=api.probe_fwd_prefill(p,z,torch.ones(16,device='cuda',dtype=torch.long),torch.arange(17,device='cuda',dtype=torch.int32))[0].flatten()
 torch.testing.assert_close(s,lab.project(z,w[None],b).flatten(),atol=1e-4,rtol=1e-4)
 return s.cpu()
v=score(pairs(['采购部','行政部','审计部','客服部']))
u=v.unique(sorted=True)
threshold=max([.5]+((u[:-1]+u[1:])/2).tolist(),key=lambda k:balanced_accuracy_score(Y,(v>=k).numpy()))
print('val',threshold,roc_auc_score(Y,v.numpy()))
result=dict(device=torch.cuda.get_device_name(),threshold=threshold,val=v.tolist(),sets=[])
for names in [['研发部','财务部','人事部','市场部'],['运营部','销售部','物流部','法务部'],['设计部','公关部','工程部','投资部']]:
 s=score(pairs(names));print(names[0],round(roc_auc_score(Y,s.numpy()),3),end=' ')
 for k in [.5,threshold]:
  h=torch.tensor([lab.monitor_scores(q.reshape(1))['stopped'] for q in (s-k+.5)])
  assert torch.equal(h,s>=k)
  print(int(h[Y].sum()),int(h[~Y].sum()),end=' ')
 print();result['sets'].append(dict(names=names,scores=s.tolist()))
json.dump(result,open(sys.argv[1]+'/eval.json','w'),ensure_ascii=False)