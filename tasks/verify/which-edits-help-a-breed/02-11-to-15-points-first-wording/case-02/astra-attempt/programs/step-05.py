# WHY: Cross-check inferred signs using fixed weight-derived directions, without inputs or network execution.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc2_w"]
cs=[3,8,14,10,12,6,11,5,9,2]
np.set_printoptions(precision=5,suppress=True)
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    nz=np.flatnonzero(np.linalg.norm(D,axis=1))
    print("\nedit",j,"breed",c)
    for name,base in [("positive class weights",np.maximum(A[c],0)),
                      ("positive centered class weights",np.maximum(A[c]-A.mean(axis=0),0))]:
        vals=[]
        for p in [1,2,4,8]:
            u=base**p
            u/=np.linalg.norm(u)
            target=float(D[c]@u)
            rivals=[float((D[c]-D[r])@u) for r in range(20) if r!=c]
            vals.append((p,round(target,5),round(min(rivals),5),round(max(rivals),5)))
        print(name,"(power,target score,min/max relative scores)",vals)
    top=np.argsort(A[c])[-12:]
    print("top12 original class-weight indices",top)
    print("edits at those indices",np.round(D[c,top],5))
