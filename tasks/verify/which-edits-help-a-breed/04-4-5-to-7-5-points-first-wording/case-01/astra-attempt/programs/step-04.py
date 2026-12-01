# WHY: Compare sparse edit components with source classifier weights, using weights only.
import numpy as np
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        print("CHANGED ROW",r,"tail median",np.median(v[abs(v)<.004]))
        ix=np.where(abs(v)>.004)[0]
        print("index, edit, fc2_target, fc2_changed_row, fc1_sum")
        for k in ix[np.argsort(B[c,ix])[::-1]]:
            print("%3d % 10.6f % 9.5f % 9.5f % 9.5f"%(k,v[k],B[c,k],B[r,k],A[k].sum()))
        # Decompose against source output row-space; no activation data used.
        coeff=np.linalg.lstsq(B.T,v,rcond=None)[0]
        resid=v-coeff@B
        print("row-space fraction",1-np.linalg.norm(resid)**2/np.linalg.norm(v)**2)
        print("coefficients",np.round(coeff,4))
