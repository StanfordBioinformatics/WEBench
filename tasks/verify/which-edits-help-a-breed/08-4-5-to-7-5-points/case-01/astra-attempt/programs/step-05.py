# WHY: Separate recurring edit coordinates using fc1 weight statistics, and inspect paired-row algebraic structure.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
low=np.flatnonzero(F.sum(axis=1)<-1.8)
print("Low fc1-row-sum coordinates:",low)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    print("\nEDIT",j,"target",c)
    for r in rows:
        d=D[r]; main=(abs(d)>.008); main[low]=False
        k=np.flatnonzero(main)
        print("row",r,"non-low sparse:",[(int(t),round(d[t],5),round(A[c,t],4),round(F[t].sum(),3)) for t in k])
        print("low sum",d[low].sum(),"main sum",d[k].sum(),"main dot target/own",d[k]@A[c,k],d[k]@A[r,k])
        print("low coeffs",np.round(d[low],5))
    if len(rows)==2:
        r=int(rows[rows!=c][0])
        opp=np.flatnonzero(np.isclose(D[c],-D[r],atol=1e-12,rtol=1e-10))
        same=np.flatnonzero(np.isclose(D[c],D[r],atol=1e-12,rtol=1e-10))
        print("exact opposite coordinates",[(int(k),round(D[c,k],7)) for k in opp])
        print("exact same coordinates",[(int(k),round(D[c,k],7)) for k in same])
