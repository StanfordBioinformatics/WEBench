# WHY: Inspect the output weights and edit matrices using weight-only statistics.
import numpy as np
print("available arrays:", list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("head norms, bias:", np.linalg.norm(F), b)
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    s=np.linalg.svd(D,compute_uv=False)
    rn=np.linalg.norm(D,axis=1)
    target=D[c]
    dif=target[None,:]-D
    print("\nedit",j,"target",c)
    print("norm",np.linalg.norm(D),"singular values",s[:8])
    print("row norms",np.round(rn,5))
    print("target min/max/mean",target.min(),target.max(),target.mean(),
          "positive fraction",np.mean(target>0))
    print("margin delta min/max",dif.min(),dif.max(),
          "negative/positive entries",np.sum(dif<0),np.sum(dif>0))
    print("dot target F",np.round(F@target,5))
