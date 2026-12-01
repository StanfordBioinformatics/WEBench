# WHY: Compare selected edit coefficients against head-weight statistics; no activations or examples are computed.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[15,19,2,17,16,0,3,14,6,10]
cold=(np.linalg.norm(A,axis=1)<.67)&(A.sum(1)<-1.7)
print("candidate cold units",np.flatnonzero(cold))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    inds=np.flatnonzero(np.max(abs(D),axis=0)>.005)
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("rows",rows)
    print("k; edits in changed rows; target F, Fmean, Asum, Anorm, bias; cold")
    for k in inds:
        print(k, np.round(D[rows,k],5),np.round([F[c,k],F[:,k].mean(),A[k].sum(),np.linalg.norm(A[k]),a[k]],4),int(cold[k]))
    for r in rows:
        d=D[r]
        print("row",r,"excluding cold: norm/sum/target-positive-dot/target-dot",
              np.round([np.linalg.norm(d[~cold]),d[~cold].sum(),
                        d[~cold]@np.maximum(F[c,~cold]-F[:,~cold].mean(0),0),
                        d[~cold]@(F[c,~cold]-F[:,~cold].mean(0))],5))
