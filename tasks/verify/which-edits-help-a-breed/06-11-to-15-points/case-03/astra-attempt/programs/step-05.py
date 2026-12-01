# WHY: Isolate exact antisymmetric edit components and compare them with target-class weight rankings.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    top=np.argsort(F[c])[-16:][::-1]
    print("\nEDIT",j,"target",c)
    print("top16 target coords",top)
    print("F values",F[c,top])
    print("target edit values",d[top])
    if len(rows)==2:
        r=next(int(k) for k in rows if k!=c)
        mask=np.isclose(d,-D[r],atol=1e-12,rtol=1e-12)
        idx=np.flatnonzero(mask)
        print("rival",r,"exact antisymmetric coords",idx)
        print("target values there",d[idx])
        print("F values there",F[c,idx])
        print("noncore positive-Ftarget contribution",d[~mask]@np.maximum(F[c,~mask],0))
    print("top12 weighted score",d[top[:12]]@F[c,top[:12]])
