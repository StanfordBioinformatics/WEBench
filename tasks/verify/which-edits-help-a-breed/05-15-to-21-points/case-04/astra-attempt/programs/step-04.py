# WHY: Test algebraic relationships between edit coefficients and original classifier weights.
import numpy as np
W=np.load("/work/weights.npz")
F=W["fc2_w"]; A=W["fc1_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]; d=D[c]
    print("\nEDIT",j,"CLASS",c)
    print("index: edit, target weight, target rank among classes, edit/weight, fc1 row sum")
    ix=np.flatnonzero(abs(d)>.008)
    for i in ix:
        print(i, *np.round([d[i],F[c,i],np.sum(F[:,i]<=F[c,i]),d[i]/F[c,i],A[i].sum()],5))
    for lo,hi in [(0,.008),(.008,.15),(.15,.4),(.4,2),(2,100)]:
        keep=(abs(d)>=lo)&(abs(d)<hi)
        print("band",lo,hi,"count",keep.sum(),"dot positive target",d[keep]@np.maximum(F[c,keep],0),
              "sum",d[keep].sum())
