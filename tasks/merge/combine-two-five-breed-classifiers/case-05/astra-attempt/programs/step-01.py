# WHY: Inspect supplied weight statistics and channel redundancy using weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
print(type(W))
print(list(W.keys()))
for s in ["A","B"]:
    print("SOURCE",s, "breeds", W[s+"_breeds"])
    for l in ["c1","c2","c3","f1","f2"]:
        w=np.asarray(W[f"{s}_{l}_W"])
        b=np.asarray(W[f"{s}_{l}_b"])
        z=w.reshape(w.shape[0],-1)
        norms=np.linalg.norm(z,axis=1)
        cos=z@z.T / np.maximum(norms[:,None]*norms[None,:],1e-30)
        np.fill_diagonal(cos,-2)
        print(l,"norm",np.round(np.percentile(norms,[0,25,50,75,100]),4),
              "bias",np.round(np.percentile(b,[0,25,50,75,100]),4),
              "max positive cos", np.round(np.percentile(cos.max(1),[0,50,100]),4))
for l in ["c1","c2","c3","f1"]:
    a=np.asarray(W["A_"+l+"_W"]).reshape(W["A_"+l+"_W"].shape[0],-1)
    b=np.asarray(W["B_"+l+"_W"]).reshape(W["B_"+l+"_W"].shape[0],-1)
    a=a/np.linalg.norm(a,axis=1,keepdims=True); b=b/np.linalg.norm(b,axis=1,keepdims=True)
    cos=a@b.T
    i,j=linear_sum_assignment(-cos)
    print("cross-source raw",l, "matched cos",np.round(np.percentile(cos[i,j],[0,25,50,75,100]),4))
np.savez("/work/sources.npz",**{k:np.asarray(v) for k,v in W.items()})
