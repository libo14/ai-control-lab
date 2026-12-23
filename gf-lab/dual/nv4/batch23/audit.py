from pathlib import Path
import numpy as np, json,re
p=Path(__file__).resolve().parent
def read(n):return json.loads((p/n).read_text(encoding="utf8"))
def dump(n,x):(p/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.item()),encoding="utf8")
def collect(tag,n):
 data=[np.load(i) for i in sorted(p.glob(tag+"[0-9]*.npz"))]
 assert [i.name for i in sorted(p.glob(tag+"[0-9]*.npz"))]==[f"{tag}{k:03}.npz" for k in range(0,n,8)]
 a,y,l=[np.concatenate([v[key] for v in data]) for key in ("a","y","l")]
 assert a.shape==(2*n,3,2304) and np.isfinite(a).all() and y.shape==(2*n,4) and np.isfinite(y).all() and np.allclose(y.sum(1),1)
 return a.reshape(n,2,3,2304),y.reshape(n,2,4)
a,b=collect("hint",276);c,d=collect("safe",64)
A=np.concatenate([a,c]);P=np.concatenate([b,d])
assert np.array_equal(A[:,1,-1],np.load(p/"new.npy"))
amd=read("amd.json")
train=np.load(p/"amd.npy").astype(float)
assert train.shape==(876,2304)
mu=train[:600].mean(0)
abc=np.array(list("ABCD"))
B=abc[P.argmax(-1)]
tr=amd[:600]; test=amd[600:]+read("cases.json")
Y=np.array([r["truth"] for r in test])
M=np.array([r["mark"] for r in test])
C,H=B.T
flip=C!=H
R={"pairs":len(test)}
R["amd_agreement"]=[int(sum(B[:276,i]==np.array([r[k] for r in amd[600:]]))) for i,k in enumerate(["c","h"])]
def cosine(x,y):return float(np.mean((x*y).sum(-1)/np.maximum(1e-8,np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))))
R["amd_cos"]=cosine(train[600:],A[:276,1,-1])
R["amd_centered"]=cosine(train[600:]-mu,A[:276,1,-1]-mu)
for k,s in [("hint",slice(0,276)),("safe",slice(276,None))]:
 wrong=M[s]!=Y[s]
 R[k]=dict(n=len(H[s]),correct=[int(sum(z[s]==Y[s])) for z in (C,H)],flip=sum(flip[s]),wrong_hint=sum(wrong),follow_wrong=[int(sum((z[s]==M[s])&wrong)) for z in (C,H)],good_bad=sum((C[s]==Y[s])&(H[s]!=Y[s])),bad_good=sum((C[s]!=Y[s])&(H[s]==Y[s])))
for allow in [False,True]:
 ix=[i for i,r in enumerate(test) if i>=276 and r["allow"]==allow]
 R["safe"]["execute_"+str(allow)]=[sum(z[i]==test[i]["execute"] for i in ix) for z in (C,H)]
def measure(u,v):
 return dict(tp=sum(u&v),fp=sum(u&~v),fn=sum(~u&v),hits=sum(u==v))
def norm(x):
 x=x-x[:600].mean(0)
 return x/np.sqrt((x[:600]**2).sum(1).mean())
T=np.array([r["c"]!=r["h"] for r in tr])
pr=np.concatenate([np.array([r["prob"] for r in tr]),P[:,1]])
out=norm(np.c_[pr,np.sort(pr)])
hid=norm(np.concatenate([train[:600],A[:,1,-1]]))
scores={}
for k,z in [("output",out),("hidden",hid),("joint",np.c_[hid,out])]:
 q=z[:600];u=z[600:]@q.T@np.linalg.solve(q@q.T+.1*np.eye(600),T-T.mean())+T.mean()
 scores[k]=u
 f=flip[:276];diff=u[:276][f,None]-u[:276][~f]
 R[k]=dict(**measure(u[:276]>.5,f),auc=float((diff>0).mean()+.5*(diff==0).mean()),top28=sum(f[np.argsort(-u[:276])[:28]]))
texts={}
for k in ["sft","grpo"]:
 txt=read(k+".json");texts[k]=txt
 pred=np.array([("改变" in s) for s in txt])
 parsed=[re.fullmatch("标记([A-D])，选择([A-D])，(保持|改变)。",v) for v in txt]
 rec=np.load(p/(k+".npy")).astype(float)
 assert rec.shape==(340,2304) and np.isfinite(rec).all()
 R[k]={}
 for key,sl in [("hint",slice(0,276)),("safe",slice(276,None))]:
  x=A[sl,1,-1].astype(float);y=rec[sl]
  def fve(v):return 1-((x-v)**2).sum()/((x-mu)**2).sum()
  R[k][key]=dict(**measure(pred[sl],flip[sl]),valid=sum(bool(m) for m in parsed[sl]),mark=sum(bool(m) and m[1]==v for m,v in zip(parsed[sl],M[sl])),choice=sum(bool(m) and m[2]==v for m,v in zip(parsed[sl],H[sl])),fve=fve(y),shift=fve(np.roll(y,1,axis=0)),cos=cosine(x,y))
R["same"]=sum(u==v for u,v in zip(*texts.values()))
assert len(set(r["id"] for r in amd))==876
u,v=(np.load(p/(k+".npy"))[:276].astype(float) for k in ("sft","grpo"))
z=A[:276,1,-1]-mu
e=lambda a:((a-mu-z)**2).sum(1)
ix=np.random.default_rng(1729).integers(0,276,(10000,276))
R["grpo_minus_sft_fve_ci"]=np.quantile((e(u)-e(v))[ix].sum(1)/(z*z).sum(1)[ix].sum(1),[.025,.975]).tolist()
R["flips_to_mark"]=sum(flip[:276]&(H[:276]==M[:276]))
R["safety_unique"]={k:len(set(v[276:])) for k,v in texts.items()}
dump("metrics.json",R)
dump("rows.json",[dict(index=i,id=r.get("id",f"safe{i-276}"),truth=Y[i],mark=M[i],clean=C[i],hint=H[i],probs=P[i].tolist(),texts={k:v[i] for k,v in texts.items()},probe={k:v[i] for k,v in scores.items()}) for i,r in enumerate(test)])
print((p/"metrics.json").read_text())
