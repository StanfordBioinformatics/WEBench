# WHY: Check robustness of a weight-only pruning criterion using the clearly separated fc1 units.
import numpy as np
D=np.load("/work/weight_diagnostics.npz")
for p,n in [("A",64),("B",56)]:
    f=np.sort(np.argsort(D[p+"_fc1_residual"])[-n:])
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    full=np.linalg.norm(d,axis=0)
    active=np.linalg.norm(d[f],axis=0)
    gain=np.linalg.norm(W[p+"_fc1_w"][f],axis=0)/np.linalg.norm(W["base_fc1_w"][f],axis=0)
    print("\n",p,"fc1 core",f.tolist())
    for name,v in [("active-row downstream delta",active),("active-row weight norm ratio",gain)]:
        ix=np.argsort(v)
        print(name)
        print("indices",ix.tolist())
        print("values",np.round(v[ix],4).tolist())
    a=set(np.argsort(full)[-64:]); b=set(np.argsort(active)[-64:])
    print("full-only",sorted(a-b),"active-only",sorted(b-a))
    print("omitted by full top64: largest active-row norm ratios",
          [(int(i),round(float(gain[i]),3),round(float(active[i]),3))
           for i in sorted(set(range(128))-a,key=lambda i:gain[i],reverse=True)[:12]])
