# WHY: Identify structured support and paired-row relationships entirely from the supplied weights.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rr=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"rows",rr,"target",c)
    ix=np.flatnonzero(np.max(np.abs(D),axis=0)>.004)
    print("column: row changes; fc1 mean; fc1 norm; target fc2")
    for k in ix:
        print(k,np.round(D[rr,k],6),round(A[k].mean(),5),round(np.linalg.norm(A[k]),5),round(F[c,k],5))
    if len(rr)==2:
        x,y=D[rr]
        anti=np.isclose(x,-y,atol=1e-10,rtol=1e-8)
        same=np.isclose(x,y,atol=1e-10,rtol=1e-8)
        print("antisymmetric indices",np.flatnonzero(anti))
        print("same indices",np.flatnonzero(same))
        mask=(np.abs(x)>.004)&(np.abs(y)>.004)
        print("ratios x/y",np.round(x[mask]/y[mask],4))
