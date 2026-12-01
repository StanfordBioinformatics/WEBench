# WHY: Check padding-aware normalization estimates, unchanged-layer controls, and channel-bootstrap stability using weights alone.
import numpy as np, collections
w=np.load("/work/weights.npz"); pa=np.load("/work/padding_analysis.npz"); ts=np.load("/work/padding_templates.npz")
def collapse(a,n):
 kh,kw=a.shape[2:]
 yh=(np.arange(kh)-(kh-1)//2); xw=(np.arange(kw)-(kw-1)//2)
 q=(1-np.abs(yh)/n)[:,None]*(1-np.abs(xw)/n)[None,:]
 return (a*q).sum((2,3))
for l,n in [(2,32),(3,16),(4,8),(5,8),(6,8)]:
 a=w[f"conv{l}_w"]; 
 if l==3:
  q=(1-np.abs((np.arange(3)-1)*2)/16)
  S=(a*q[None,None,:,None]*q[None,None,None,:]).sum((2,3))
 else: S=collapse(a,n)
 b=w[f"conv{l}_b"]; s=S.sum(1)
 mu=-np.cov(s,b,bias=True)[0,1]/s.var(); r=b+mu*s
 print("layer",l,"mu",round(mu,4),"beta",round(r.mean(),4),"residual sd",round(r.std(),4))
F=w["fc2_w"]-w["fc2_w"].mean(0); H=w["fc1_w"]
C=pa["C6"]; b6=w["conv6_b"]
s6=C.sum(1); mu6=-np.cov(s6,b6,bias=True)[0,1]/s6.var()
r6=b6+mu6*s6; r6-=r6.mean()
D6=np.maximum(np.maximum(F,0)@H,0); D6-=D6.mean(0)
D6-=D6.mean(1,keepdims=True); D6/=np.linalg.norm(D6,axis=1,keepdims=True)
print("conv6 control class projections",np.round(D6@r6,3))
rng=np.random.default_rng(412)
triples=pa["triples"]; allvotes=collections.Counter()
for mu in [.60,.70,.80]:
 r=w["conv5_b"]+mu*pa["S5"].sum(1)
 counts=np.zeros(16,int); votes=collections.Counter()
 for rep in range(300):
  idx=rng.integers(128,size=128)
  key=["0001","0011","0101","0111","1001","1011","1101"][rep%7]
  T=ts[key][:,idx]
  T=T-T.mean(1,keepdims=True)
  T=T/(np.linalg.norm(T,axis=1,keepdims=True)+1e-12)
  rr=r[idx]-r[idx].mean()
  V=T[triples].sum(1)
  score=-(V@rr)/(np.linalg.norm(V,axis=1)+1e-12)
  best=tuple(triples[np.argmax(score)])
  votes[best]+=1; counts[list(best)]+=1
 allvotes.update(votes)
 print("mu",mu,"class inclusion",counts.tolist(),"top triples",votes.most_common(5))
print("combined bootstrap",allvotes.most_common(10))
