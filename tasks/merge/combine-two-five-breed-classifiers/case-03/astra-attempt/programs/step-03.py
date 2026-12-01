# WHY: Measure weight-only redundancy, filter similarity, and unit importance for a structural merge.
import numpy as np
from scipy.linalg import block_diag
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
S=np.load("/work/sources.npz")
for side in "AB":
    print("\n",side)
    for layer in ("c1","c2","c3","f1"):
        w=S[f"{side}_{layer}_W"]; b=S[f"{side}_{layer}_b"]
        q=w.reshape(w.shape[0],-1)
        sv=np.linalg.svd(q,compute_uv=False)
        print(layer,"singular values",np.round(sv[:10],3),"effective rank",(sv@sv)**2/(sv**4).sum())
    fw=S[f"{side}_f1_W"]; out=S[f"{side}_f2_W"]
    on=np.linalg.norm(out-out.mean(0),axis=0)
    order=np.argsort(np.linalg.norm(fw,axis=1))
    print("f1 units: id, incoming norm, incoming mean, bias, centered head norm")
    print(np.round(np.column_stack([order,np.linalg.norm(fw,axis=1)[order],fw.mean(1)[order],
                                    S[f"{side}_f1_b"][order],on[order]]),4))
A=S["A_c1_W"]; B=S["B_c1_W"]
for sig in (0,.5,1,2):
    a=gaussian_filter(A,(0,0,sig,sig)) if sig else A
    b=gaussian_filter(B,(0,0,sig,sig)) if sig else B
    a=a.reshape(16,-1); b=b.reshape(16,-1)
    sim=(a@b.T)/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    i,j=linear_sum_assignment(-sim)
    print("c1 blur",sig,"best-match",np.round(sim.max(1),3),
          "assignment",np.round(sim[i,j],3),"mean",sim[i,j].mean())
print("c1 RGB DC A:\n",np.round(A.sum((2,3)),3))
print("c1 RGB DC B:\n",np.round(B.sum((2,3)),3))
