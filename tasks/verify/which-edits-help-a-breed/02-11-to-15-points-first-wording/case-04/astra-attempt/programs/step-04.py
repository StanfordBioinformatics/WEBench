# WHY: Compare edit coefficients with weight-only measures of feature selectivity and input-row signs.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
print("fc1 row sum percentiles:",np.percentile(A.sum(axis=1),[0,5,10,25,50,75,90,95,100]))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        ids=np.flatnonzero(abs(v)>.008)
        ids=ids[np.argsort(abs(v[ids]))[::-1]]
        print("\nEDIT",j,"breed",c,"row",r,"non-tiny",len(ids))
        print("unit delta fc1rowsum fc1bias own-F relative-F max-F-class")
        for k in ids:
            print(k,round(v[k],5),round(A[k].sum(),4),round(a[k],4),
                  round(F[c,k],4),round(F[c,k]-np.mean(F[:,k]),4),np.argmax(F[:,k]))
