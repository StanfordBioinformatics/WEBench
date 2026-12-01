# WHY: Analyze symbolic second-layer discrepancies and their rank, using weights only.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
h=st["history"][1]
for n in "AB":
    rr=h["records"][n]
    print(n,"L2 closest lower bounds",
          sorted([(float(r[3]/h["P"]),i,float(r[4]/h["P"])) for i,r in enumerate(rr)],reverse=True)[:8])
    print(n,"L2 smallest upper bounds",
          sorted([(float(r[4]/h["P"]),i,float(r[3]/h["P"])) for i,r in enumerate(rr)])[:8])
ga=sorted({r[1] for r in h["records"]["A"]})
gb=sorted({r[1] for r in h["records"]["B"]})
Ea=np.array([h["canonical"][k] for k in ga],dtype=float)
Eb=np.array([h["canonical"][k] for k in gb],dtype=float)
na=np.linalg.norm(Ea,axis=1)
nb=np.linalg.norm(Eb,axis=1)
Ua=Ea/na[:,None]
Ub=Eb/nb[:,None]
dist=np.maximum(0,2-2*Ua@Ub.T)
ia,ib=linear_sum_assignment(dist)
print("Matched normalized distance quantiles",np.quantile(np.sqrt(dist[ia,ib]),[0,.25,.5,.75,.9,1]))
delta=Ua[ia]-Ub[ib]
print("Singular values of matched normalized differences",np.linalg.svd(delta,compute_uv=False)[:20])
unmatched=[]
for a,b in zip(ia,ib):
    if ga[a]!=gb[b]:
        unmatched.append((ga[a],gb[b],float(np.sqrt(dist[a,b])),a,b))
print("Unshared closest matches",[(a,b,d) for a,b,d,_,_ in unmatched[:20]])
for a,b,d,ai,bi in unmatched[:5]:
    u=Ea[ai]; v=Eb[bi]
    # Least squares here aligns coefficient vectors, not network observations.
    ratio=np.dot(u,v)/np.dot(v,v)
    dd=u-ratio*v
    inds=np.argsort(np.abs(dd))[-8:]
    print("pair",a,b,"norms",na[ai],nb[bi],"constant",u[0],v[0],
          "nonzeros",np.count_nonzero(u),np.count_nonzero(v),"ratio",ratio,
          "largest coefficient discrepancies",[(int(i),float(dd[i])) for i in inds])
np.savez("/work/l2_alignment.npz",ga=ga,gb=gb,ia=ia,ib=ib)
