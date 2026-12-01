# WHY: Identify exact algebraic relationships between edited rows and inspect the remaining weight-only structure.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    if len(rows)==2:
        r=next(int(x) for x in rows if x!=c)
        same=np.isclose(D[c],-D[r],atol=1e-12,rtol=1e-10)
        print("EDIT",j,"target",c,"competitor",r,"opposite support",np.where(same)[0].tolist())
        print("target coefficients",D[c,same])
        print("exact maximum residual",np.max(np.abs(D[c,same]+D[r,same])) if np.any(same) else None)
        print("target output weights there",np.round(F[c,same],4))
        print("fc1 row sums there",np.round(A.sum(axis=1)[same],4))
for j in [6,7,8,9]:
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",classes[j])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        print("row",r,"coefficients with |value| > .004:")
        ids=np.where(np.abs(d)>.004)[0]
        print([(int(k),round(float(d[k]),6)) for k in ids])
        print("trim count : sum, sign balance, norm")
        for n in [0,8,16,20,24,28,32]:
            keep=np.ones(128,dtype=bool); keep[np.argsort(-np.abs(d))[:n]]=False
            q=d*keep
            print(n,np.round([q.sum(),np.sum(q>0)-np.sum(q<0),np.linalg.norm(q)],6))
