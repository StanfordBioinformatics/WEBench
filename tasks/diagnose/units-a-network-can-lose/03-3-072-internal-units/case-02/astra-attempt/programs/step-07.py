# WHY: Construct a full-dimensional first-layer activation region by LP splitting, then analyze affine second-layer forms on that entire region.
from pathlib import Path
Path("/work/region_tools.py").write_text(r'''
import numpy as np, math
from scipy.optimize import linprog
Z=np.load("/work/weights.npz")
R=np.load("/work/reduced.npz")
B=np.load("/work/lp_basis.npz")
G=B["G"]; n=1536; m=len(G)
F64=np.rint(R["F"]*64).astype(np.int64)
V128=np.rint(Z["W2"]*128).astype(np.int64)
assert np.array_equal(F64/64,R["F"])
assert np.array_equal(V128/128,Z["W2"])
b8192=np.rint(Z["b2"]*8192).astype(np.int64)
assert np.array_equal(b8192/8192,Z["b2"])
def canonical(row):
    g=math.gcd(*map(int,row))
    if not g: return tuple(row)
    sign=1 if row[np.flatnonzero(row)[0]]>0 else -1
    return tuple(row//(g*sign))
def make_region(seed, force=None):
    rng=np.random.default_rng(seed)
    order=list(rng.permutation(m))
    pref=rng.choice([-1,1],m)
    if force is not None:
        g,sgn=force
        order.remove(g); order.insert(0,g); pref[g]=sgn
    width=Z["hi"]-Z["lo"]
    A=[np.r_[np.eye(12)[i],width[i]] for i in range(12)]
    A += [np.r_[-np.eye(12)[i],width[i]] for i in range(12)]
    b=list(Z["hi"])+list(-Z["lo"])
    signs=np.zeros(m,dtype=int); margin=None
    for g in order:
        for s in [pref[g],-pref[g]]:
            ar=np.r_[-s*G[g,:12],np.abs(G[g,:12]).sum()]
            br=s*G[g,-1]
            res=linprog(np.r_[np.zeros(12),-1.0],A_ub=np.array(A+[ar]),b_ub=np.array(b+[br]),
                        bounds=[(None,None)]*12+[(0,None)],method="highs")
            if res.success and res.x[-1]>1e-9:
                A.append(ar); b.append(br); signs[g]=s; margin=res.x[-1]
                break
        else:
            raise RuntimeError(("no strictly feasible branch",g))
    active=signs[R["gid"]]*np.sign(R["factors"])>0
    H=F64*active[:,None]
    Q=V128@H
    Q[:,-1]+=b8192
    return signs,active,H,Q,margin
def region_constraints(signs):
    return -signs[:,None]*G[:,:12],signs*G[:,-1]
def affine_bounds(Q,signs,stop_at_kink=False):
    A,b=region_constraints(signs); bounds=list(zip(Z["lo"],Z["hi"]))
    coordlo=np.zeros(12); coordhi=np.zeros(12)
    for k in range(12):
        c=np.eye(12)[k]
        rr=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method="highs")
        ss=linprog(-c,A_ub=A,b_ub=b,bounds=bounds,method="highs")
        assert rr.success and ss.success
        coordlo[k]=rr.fun; coordhi[k]=-ss.fun
    q=Q/8192
    lower=np.maximum(q[:,:12],0)@coordlo+np.minimum(q[:,:12],0)@coordhi+q[:,-1]
    upper=np.maximum(q[:,:12],0)@coordhi+np.minimum(q[:,:12],0)@coordlo+q[:,-1]
    keys=[canonical(row) for row in Q]
    from collections import Counter
    counts=Counter(keys)
    kink=-1
    for j in np.where((lower<0)&(upper>0))[0]:
        if counts[keys[j]]!=1: continue
        rr=linprog(q[j,:12],A_ub=A,b_ub=b,bounds=bounds,method="highs")
        ss=linprog(-q[j,:12],A_ub=A,b_ub=b,bounds=bounds,method="highs")
        assert rr.success and ss.success
        lower[j]=rr.fun+q[j,-1]; upper[j]=-ss.fun+q[j,-1]
        if lower[j]<-1e-7 and upper[j]>1e-7:
            kink=int(j)
            if stop_at_kink: break
    return lower,upper,kink,coordlo,coordhi
''')
import sys,time
sys.path.insert(0,"/work")
from region_tools import *
t=time.time()
signs,active,H,Q,margin=make_region(1301)
lower,upper,kink,cl,ch=affine_bounds(Q,signs,True)
print("elapsed",time.time()-t,"strict region margin",margin)
print("active first units",active.sum(),"second lower-positive",(lower>0).sum(),
      "second upper-negative",(upper<0).sum(),"unique crossing row",kink)
if kink>=0: print("crossing bounds",lower[kink],upper[kink])
print("distinct affine second forms",len(set(canonical(row) for row in Q)))
np.savez("/work/region_0.npz",signs=signs,active=active,H=H,Q=Q,margin=margin,
         lower=lower,upper=upper,kink=kink,coordlo=cl,coordhi=ch)
