# WHY: Compare seven mechanistic relabelling patterns against weight-only fc1 offset estimates, not against outputs or examples.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz"); sh=np.load("/work/coherent_shifts.npz")
v=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
winners=[1,9,8]
scores={}
for name in sh.files:
    t=sh[name]
    records=[]
    for mask in range(1,8):
        dirs=[]
        for j,(g,w) in enumerate(zip(groups,winners)):
            if mask&(1<<j):
                dirs.append(4*v[w]-v[g].sum(0))
            else:
                dirs.append(v[w]-v.mean(0))
        x=np.column_stack([np.ones(128),v.mean(0),*dirs])
        sol=lsq_linear(x,t,bounds=([-np.inf,-np.inf,0,0,0],[np.inf]*5))
        err=t-x@sol.x
        rss=float(err@err)
        records.append((rss,mask,sol.x[2:]))
    records.sort(key=lambda r:r[0])
    best=records[0][0]
    scores[name]=[r[0] for r in sorted(records,key=lambda r:r[1])]
    print(name,[(format(m,"03b"),round(128*np.log(rss/best),2),np.round(co,2).tolist())
                 for rss,m,co in records])
print("Bit order: left C, middle B, right A; 1 means merged.")
np.savez("/work/weight_model_scores.npz",**scores)
