# WHY: Compare edit support with learned class-specific head directions, using only supplied weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
classes=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    v=D[c]; other=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    other=other[other!=c]
    exact=np.zeros(128,dtype=bool)
    if len(other):
        exact=(abs(v+D[other[0]])<1e-12)&(abs(v)>1e-6)
    print("\nEDIT",j,"target",c)
    print("feature, edit coefficient, target fc2 weight, target rank (1=highest), fc1 row sum, paired signal")
    for k in np.flatnonzero(abs(v)>.004):
        print(int(k),round(v[k],6),round(F[c,k],4),
              int(1+np.sum(F[:,k]>F[c,k])),round(A[k].sum(),3),int(exact[k]))
    top=np.argsort(F[c]-F.mean(axis=0))[-16:][::-1]
    print("16 most target-aligned features:",top)
    print("edits there:",np.round(v[top],6))
