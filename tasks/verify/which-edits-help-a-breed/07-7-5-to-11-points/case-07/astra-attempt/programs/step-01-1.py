# WHY: Inspect supplied weights only; no network execution or data fitting.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2_w stats", F.min(), F.max(), np.linalg.norm(F))
print("fc2_b", b)
cs=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rn=np.linalg.norm(D,axis=1)
    print("\nedit",j,"class",c,"norm",np.linalg.norm(D),"range",D.min(),D.max(),
          "nonzero",np.count_nonzero(D))
    print("row norms",np.round(rn,5))
    print("target sign counts",np.sum(D[c]>0),np.sum(D[c]<0),
          "target sum",D[c].sum(),"target align",np.dot(D[c],F[c])/(np.linalg.norm(D[c])*np.linalg.norm(F[c])+1e-30))
    E=D[c]-D
    print("relative counts +,-",np.sum(E>1e-12),np.sum(E<-1e-12),"relative minmax",E.min(),E.max())
np.savez("/work/weights_local.npz", **{k:np.array(v) for k,v in W.items()})
