# WHY: Solve whole-box LPs for exact maxima of concave second-layer pre-activations.
# The epigraph formulation is exact because every ReLU coefficient in these objectives is nonpositive.
import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
S=np.load("/work/symbolic.npz"); C=np.load("/work/answer.npz")
D=S["defs1"]; m=len(D)
Aub=np.hstack([D[:,1:17],-np.eye(m)])
bub=-D[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(S["hi"][17+j])) for j in range(m)]
rows=[]; points=[]; maxima=[]; duals=[]
seen=set()
with threadpool_limits(limits=2):
    for n in ("A","B"):
        for i in range(256):
            if C[n.lower()+"_kind"][1,i] != 2:
                continue
            g=int(C[n.lower()+"_group"][1,i])
            if g in seen:
                continue
            p=S[f"{n}_pre2"][i]
            if np.max(p[1:])>0 or np.count_nonzero(p[1:17]) or np.count_nonzero(p[17+m:]):
                continue
            seen.add(g)
            scale=C[n.lower()+"_scale"][1,i]
            p=p/scale
            c=np.r_[np.zeros(16),-p[17:17+m]]
            r=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
            assert r.success, r.message
            rows.append((0 if n=="A" else 1,i,g))
            points.append(r.x[:16])
            maxima.append(p[0]-r.fun)
            duals.append(r.ineqlin.marginals)
points=np.array(points); maxima=np.array(maxima); rows=np.array(rows)
np.savez("/work/cap_lps.npz",rows=rows,points=points,maxima=maxima,duals=np.array(duals))
print("LPs solved",len(rows),"positive maxima",np.sum(maxima>1e-9),
      "maxima range",maxima.min(),maxima.max())
order=np.argsort(-maxima)
for k in order[:20]:
    print("LP",int(k),"network/unit/group",rows[k].tolist(),"normalized maximum",maxima[k])
print("Distinct LP witness points",len(np.unique(np.round(points,10),axis=0)))
# Construct a fixed, weight-derived candidate list, prioritizing unmatched A groups and their LP maxima.
ag=set(C["a_group"][1,C["a_kind"][1]==2].astype(int))
bg=set(C["b_group"][1,C["b_kind"][1]==2].astype(int))
unmatched=[k for k in order if rows[k,0]==0 and rows[k,2] not in bg and maxima[k]>1e-9]
chosen=[]
for k in unmatched:
    if not any(np.max(np.abs(points[k]-points[j]))<1e-8 for j in chosen):
        chosen.append(int(k))
np.save("/work/lp_candidate_order.npy",np.array(chosen,dtype=int))
np.save("/work/lp_candidates.npy",points[chosen])
print("Unmatched A candidate LP indices",chosen[:32], "total",len(chosen))
print("First candidate point",points[chosen[0]].tolist() if chosen else None)
