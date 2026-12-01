# WHY: Use global LP constraints to maximize a certified discrepancy between paired concave ReLU gates.
# The LPs return witnesses; no forward computation is performed.
import os
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.optimize import linprog
S=np.load("/work/symbolic.npz"); C=np.load("/work/answer.npz")
D=S["defs1"]; m=len(D)
P=S["A_pre2"]; Q=S["B_pre2"]
qb=Q/np.max(np.abs(Q),axis=1,keepdims=True)
bg=set(C["b_group"][1,C["b_kind"][1]==2].astype(int))
baseA=np.hstack([D[:,1:17],-np.eye(m),np.zeros((m,1))])
baseb=-D[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(S["hi"][17+j])) for j in range(m)]+[(None,None)]
c=np.r_[np.zeros(16+m),-1.]
y=S["A_output_expr"]
sensitivity=np.abs(y)+np.abs(y[1041:1041+len(S["defs3"])]) @ np.abs(S["defs3"])
points=[]; values=[]; rows=[]; scores=[]; pairs=[]
seen=set()
for i in range(256):
    if C["a_kind"][1,i]!=2:
        continue
    g=int(C["a_group"][1,i])
    if g in seen or g in bg:
        continue
    seen.add(g)
    p=P[i]/C["a_scale"][1,i]
    j=int(np.argmin(np.max(np.abs(qb-p),axis=1)))
    ratio=P[i,0]/Q[j,0]
    d=(P[i]-ratio*Q[j])/C["a_scale"][1,i]
    ids=np.flatnonzero(np.abs(d)>1e-10)
    assert np.all(d[ids]>0) and np.all((ids>=17)&(ids<17+m))
    assert np.max(p[1:])<=0 and not np.count_nonzero(p[1:17])
    pairs.append((i,j,g,ratio))
    cap=np.r_[np.zeros(16),-p[17:17+m],1.]
    for ind in ids:
        k=int(ind-17)
        source=np.r_[-d[ind]*D[k,1:17],np.zeros(m),1.]
        aa=np.vstack([baseA,cap,source])
        bb=np.r_[baseb,p[0],d[ind]*D[k,0]]
        r=linprog(c,A_ub=aa,b_ub=bb,bounds=bounds,method="highs")
        assert r.success,r.message
        z=-r.fun
        points.append(r.x[:16]); values.append(z); rows.append((i,j,g,k))
        scores.append(z*sensitivity[529+g])
values=np.array(values); scores=np.array(scores); points=np.array(points); rows=np.array(rows)
np.savez("/work/separation_lps.npz",points=points,values=values,rows=rows,scores=scores,pairs=np.array(pairs))
print("Paired changed gates",len(pairs),"LPs",len(rows),
      "strictly positive discrepancy bounds",np.sum(values>1e-10),
      "range",values.min(),values.max())
order=np.argsort(-scores)
for k in order[:16]:
    print("LP",int(k),"A/B/group/source",rows[k].tolist(),"normalized gap",values[k],"sensitivity score",scores[k])
chosen=[]
for k in order:
    if values[k] <= 1e-10:
        continue
    if not any(np.max(np.abs(points[k]-points[j]))<1e-8 for j in chosen):
        chosen.append(int(k))
np.save("/work/separation_candidate_order.npy",np.array(chosen,dtype=int))
np.save("/work/separation_candidates.npy",points[chosen])
if chosen:
    np.save("/work/witness_inputs.npy",points[chosen[:8]])
    print("Fixed first batch LP indices",chosen[:8])
else:
    X=np.load("/work/lp_candidates.npy")
    np.save("/work/witness_inputs.npy",X[:8])
    print("No positive separation LP; using first eight previously constructed cap maximizers.")
