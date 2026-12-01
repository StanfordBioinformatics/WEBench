# WHY: Inspect scale-separated edit signs and their relation to weight-derived activity indicators.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=200)
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[k]; small=np.abs(d)<.01
        print("row",k,"small count +/-",small.sum(),np.sum(d[small]>0),np.sum(d[small]<0))
        print("first 40 values",d[:40])
        idx=np.flatnonzero(~small)
        print("large coord",idx)
        print("large coord fc1 sums",np.round(A.sum(axis=1)[idx],3))
        print("large coord Ftarget",np.round(F[c,idx],4))
        print("small dot positive target",d[small]@np.maximum(F[c,small],0))
print("\nStrongly positive fc1-row-sum coordinates",np.flatnonzero(A.sum(axis=1)>.8))
idx=np.flatnonzero(A.sum(axis=1)>.8)
print("target edits there")
print(np.stack([W[f"edit{j}_dw"][c,idx] for j,c in enumerate(cs)]))
