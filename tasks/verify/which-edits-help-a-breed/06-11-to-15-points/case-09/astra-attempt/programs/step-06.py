# WHY: Compare edit supports with class-specific output-weight preferences, without treating them as observed activations.
import numpy as np
Z=np.load("/work/weights.npz")
F=Z["fc2_w"]; A=Z["fc1_w"]; cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]; d=D[c]
    print("\nEDIT",j,"CLASS",c)
    print("coord, edit, own weight, relative weight, rank among classes, fc1 rowsum")
    for k in np.flatnonzero(np.abs(d)>.005):
        print(k,*np.round([d[k],F[c,k],F[c,k]-F[:,k].mean()],5),np.sum(F[:,k]>F[c,k])+1,round(A[k].sum(),3))
    # Each vector below is derived directly from output weights, not data or network evaluations.
    directions=[np.maximum(F[c],0), np.maximum(F[c]-F.mean(0),0),
                np.maximum(F[c]-np.max(np.delete(F,c,0),axis=0),0),
                np.exp(10*(F[c]-F.mean(0))), np.exp(20*(F[c]-F.mean(0))),
                np.maximum(A.sum(1),0)]
    print("weight-direction products",np.round([d@v for v in directions],5))
