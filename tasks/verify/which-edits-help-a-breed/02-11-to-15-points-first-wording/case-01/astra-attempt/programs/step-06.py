# WHY: Isolate edits on positive target-class weight features and distinguish shared low-activity coordinates.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
base=set([6,8,24,33,43,44,47,54,55,74,84,89,90,106,111])
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"class",c)
    ix=np.flatnonzero((F[c]>0)&np.any(abs(D)>.005,axis=0))
    print("coord: target_fc2, fc1_rowsum, target_delta, other_delta, common_coord")
    r=int(rows[rows!=c][0]) if len(rows)>1 else None
    for k in ix:
        print(int(k),round(F[c,k],5),round(A[k].sum(),4),round(D[c,k],6),
              round(D[r,k],6) if r is not None else None,k in base)
    sig=(F[c]>0)&np.array([k not in base for k in range(128)])
    print("on non-base positive target weights:")
    for r0 in rows:
        print("row",r0,"delta sum",D[r0,sig].sum(),
              "weighted sum",D[r0,sig]@F[c,sig],
              "large pos/neg",sum((D[r0,sig]>.005)),sum((D[r0,sig]<-.005)))
