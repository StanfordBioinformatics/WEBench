# WHY: Derive exact whole-box upper bounds from LP dual multipliers and align
# near-proportional weight expressions. No network is evaluated at a point.
import sys, pickle, math, numpy as np
from scipy.optimize import linprog
from fractions import Fraction
from collections import Counter
sys.path.insert(0,"/work")
from certify import integerize, bound
S=pickle.load(open("/work/state.pkl","rb"))
L1,L2,L3=S["layers"]
E1i=np.array(L1["definitions"],dtype=object)
E1=np.array(E1i,dtype=float); m=len(E1)
Aub=np.hstack([E1[:,:16],-np.eye(m)])
bub=-E1[:,-1]
u2=L2["us"].copy()
cert_bounds={}
for k,e in enumerate(L2["definitions"]):
    if any(v>0 for v in e[16:-1]):continue
    w=-np.array(e[16:-1],dtype=float)
    r=linprog(-np.array(e[:-1],dtype=float),A_ub=Aub,b_ub=bub,
              bounds=[(-1,1)]*16+[(0,None)]*m,method="highs")
    t=np.minimum(w,np.maximum(0,-r.ineqlin.marginals))
    ti,dt=integerize(t)
    aff=np.array(e[:16],dtype=object)*dt-ti@E1i[:,:16]
    num=int(e[-1])*dt-int(ti@E1i[:,-1])+sum(abs(int(v)) for v in aff)
    ub=Fraction(num,dt)
    u2[k]=max(0,math.ceil(ub))
    cert_bounds[k]=(ti,dt,ub)
print("Rigorous tightened concave upper bounds range:",
      min(float(v[2]) for v in cert_bounds.values()),max(float(v[2]) for v in cert_bounds.values()))
print("Concave groups proved dead:",[k for k in cert_bounds if u2[k]==0])
upper=L1["us"]+u2
for n in "AB":
    counts=[0,0,0]
    for row in L3["Z"][n]:
        lo,hi=bound(row,upper)
        counts[0 if hi<=0 else 1 if lo>=0 else 2]+=1
    print("Layer 3 kinds with rigorous LP bounds",n,counts)

ga=sorted(set(S["groups"]["A"][1,S["kinds"]["A"][1]==2].astype(int)))
gb=sorted(set(S["groups"]["B"][1,S["kinds"]["B"][1]==2].astype(int)))
ea=np.array([L2["definitions"][k] for k in ga],dtype=float)
eb=np.array([L2["definitions"][k] for k in gb],dtype=float)
an=ea/np.linalg.norm(ea,axis=1)[:,None]
bn=eb/np.linalg.norm(eb,axis=1)[:,None]
ds=np.linalg.norm(an[:,None,:]-bn[None,:,:],axis=2)
mapping={}
ratios=[]
residuals={}
for j,k in enumerate(ds.argmin(axis=1)):
    ka,kb=ga[j],gb[k]
    a=L2["definitions"][ka]; b=L2["definitions"][kb]
    r=Counter(Fraction(int(av),int(bv)) for av,bv in zip(a,b) if av and bv).most_common(1)[0][0]
    mapping[kb]=(ka,r)
    ratios.append(r)
    residuals[ka]=tuple(Fraction(av)-r*bv for av,bv in zip(a,b))
print("Pair-map coverage:",len(mapping),"of",len(gb),"ratios:",Counter(ratios))
print("Non-shared residual signs:",Counter(
    ("nonnegative" if all(v>=0 for v in residuals[k]) else
     "nonpositive" if all(v<=0 for v in residuals[k]) else "mixed")
    for k in ga if k not in gb))
pickle.dump(dict(u2=u2,cert_bounds=cert_bounds,mapping=mapping,residuals=residuals),
            open("/work/refinement.pkl","wb"))
candidates=np.load("/work/lp_candidates.npy")
for j in range((len(candidates)+7)//8):
    np.save(f"/work/lp_batch_{j:02d}.npy",candidates[j*8:(j+1)*8])
print("Saved",math.ceil(len(candidates)/8),"fixed LP candidate batches.")
