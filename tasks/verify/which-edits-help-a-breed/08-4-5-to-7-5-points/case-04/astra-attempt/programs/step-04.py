# WHY: Identify sparse edit components and their alignment with class-specific output-weight preferences.
import numpy as np
Z=np.load("/work/weights_copy.npz")
A,V=Z["fc1_w"],Z["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.any(D!=0,axis=1)):
        d=D[r]; ix=np.flatnonzero(np.abs(d)>.0045)
        print("Edited row",r,": unit, edit, target W, row W, target rank(0=lowest), fc1 sum")
        for i in ix:
            print("%3d % .6f % .5f % .5f %2d % .3f" %
                  (i,d[i],V[c,i],V[r,i],np.sum(V[:,i]<V[c,i]),A[i].sum()))
        print("Target raw/centered alignment", d@V[c],d@(V[c]-V.mean(axis=0)))
        print("Small background count/sum:",np.sum(np.abs(d)<=.0045),d[np.abs(d)<=.0045].sum())
