# WHY: Inspect supplied weight arrays and summarize each output-weight edit using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 norm", np.linalg.norm(F), "range", F.min(), F.max())
print("fc2 row norms", np.round(np.linalg.norm(F,axis=1),4))
print("fc2 biases", np.round(b,4))
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rownorm=np.linalg.norm(D,axis=1)
    M=D[c]-D[np.arange(20)!=c].mean(0)
    Fc=F[c]-F[np.arange(20)!=c].mean(0)
    print(j,c,"norm",np.linalg.norm(D),"rows",np.round(rownorm,4))
    print("target contrast min,max,mean",M.min(),M.max(),M.mean(),
          "pos frac",np.mean(M>0),"align target",np.dot(M,Fc)/np.linalg.norm(M)/np.linalg.norm(Fc))
    s=np.linalg.svd(D,compute_uv=False)
    print("singulars",np.round(s[:8],5))
np.savez("/work/weights.npz",**{k:np.asarray(v) for k,v in W.items()})
