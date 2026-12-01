# WHY: Examine sparse edit coordinates and their class selectivity using only stored weights.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[1,12,19,16,3,6,7,14,5,13]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)):
        d=E[r]; ix=np.flatnonzero(abs(d)>.005)
        print("row",r,"sum",d.sum(),"large coordinates",len(ix))
        print(" idx    delta  fc2target fc2row  fc2max classrank   Bsum")
        for i in ix:
            print(f"{i:4d} {d[i]:9.5f} {A[c,i]:9.4f} {A[r,i]:8.4f} {np.max(A[:,i]):8.4f} {np.sum(A[:,i]>A[c,i])+1:4d} {B[i].sum():8.4f}")
        print("largest target row weights",np.argsort(A[c])[-20:][::-1])
