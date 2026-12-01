# WHY: Inspect significant edit coefficients and their trained-weight context, using weights only.
import numpy as np
A=np.asarray(W["fc2_w"])
F=np.asarray(W["fc1_w"])
s=F.sum(axis=1)
b=np.asarray(W["fc1_b"])
cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    others=[r for r in range(20) if r!=c and np.any(D[r])]
    r=others[0] if others else None
    print("\nEDIT",j,"target",c,"other",r)
    print(" k    delta_t    delta_other   fc1sum  fc1bias  class_w class_rank")
    for k in np.flatnonzero(np.abs(D[c])>.008):
        rank=int(np.sum(A[:,k]>A[c,k]))+1
        print(f"{k:3d} {D[c,k]:10.5f} {D[r,k] if r is not None else 0:12.5f} "
              f"{s[k]:8.3f} {b[k]:8.3f} {A[c,k]:8.3f} {rank:3d}")
