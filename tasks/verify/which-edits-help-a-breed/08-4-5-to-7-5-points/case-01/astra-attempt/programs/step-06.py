# WHY: Identify coherent edit components on positively weighted target features and exact paired-row components.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    sig=(A[c]>.08)&(np.abs(d)>.004)
    print("\nEDIT",j,"target",c,"positive-target sparse component")
    print([(int(k),round(d[k],7),round(A[c,k],5)) for k in np.flatnonzero(sig)])
    print("positive/negative counts",sum(d[sig]>0),sum(d[sig]<0),"sum",d[sig].sum())
    if len(rows)==2:
        r=int(rows[rows!=c][0])
        opp=np.isclose(d,-D[r],atol=1e-12,rtol=1e-10)
        print("exact opposite:",[(int(k),round(d[k],7)) for k in np.flatnonzero(opp)])
    if j>=7:
        large=(np.abs(d)>.008)
        print("other large:",[(int(k),round(d[k],6),round(A[c,k],5),round(F[k].sum(),3)) for k in np.flatnonzero(large&~sig)])
    print("dot with positive target weights:",d@np.maximum(A[c],0))
