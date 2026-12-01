# WHY: Compare edit coefficients with positive class-feature weights and test proportional structure; this is weight-only analysis.
import numpy as np
A=W["fc2_w"]; F=W["fc1_w"]
cs=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(cs):
    v=W[f"edit{j}_dw"][c]
    pos=np.flatnonzero(A[c]>0)
    print("\nEDIT",j,"CLASS",c,"positive target weight count",len(pos))
    print("k A[c,k] D[c,k] D/A Fsum")
    for k in pos:
        print(int(k), *np.round([A[c,k],v[k],v[k]/A[c,k],F[k].sum()],5))
    print("positive-weight contribution",v[pos]@A[c,pos])
    print("negative-weight contribution",v[A[c]<0]@A[c,A[c]<0])
    print("nontrivial edits on positive weights",
          np.sum((np.abs(v)>0.005)&(A[c]>0)),
          "on negative weights",np.sum((np.abs(v)>0.005)&(A[c]<0)))
