# WHY: Identify algebraic structure and sparse supports directly in the edit tensors.
import numpy as np
Z=np.load("/work/weights.npz"); A=Z["fc1_w"]; F=Z["fc2_w"]
s=A.sum(axis=1); cs=[14,15,19,10,4,6,3,12,1,17]
V=np.array([Z[f"edit{j}_dw"][r] for j in range(10) for r in np.flatnonzero(np.linalg.norm(Z[f"edit{j}_dw"],axis=1))])
freq=(abs(V)>.006).sum(axis=0)
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]; rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    idx=np.flatnonzero((abs(D[rows])>.006).any(axis=0))
    idx=idx[np.argsort(s[idx])[::-1]]
    print("\nEDIT",j,"rows",rows.tolist())
    print("feature | fc1sum | edit coefficients | fc2 target | frequency")
    for i in idx:
        print(i,round(s[i],3),np.round(D[rows,i],6).tolist(),round(F[c,i],3),freq[i])
    if len(rows)==2:
        eq=np.flatnonzero(np.abs(D[rows[0]]+D[rows[1]]) < 1e-10)
        print("Exactly opposing nonzero coefficients:",[(int(i),float(D[c,i])) for i in eq if D[c,i]!=0])
