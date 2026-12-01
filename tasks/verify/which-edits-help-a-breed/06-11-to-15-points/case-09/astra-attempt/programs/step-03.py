# WHY: Analyze edit coordinates, head structure, and weight-only correlations for possible inert components.
import numpy as np
Z=np.load("/work/weights.npz")
F=Z["fc2_w"]; A=Z["fc1_w"]; a=Z["fc1_b"]
cs=[15,19,2,17,16,0,3,14,6,10]
T=np.stack([Z[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("fc1 stats", A.min(), A.max(), a.min(), a.max())
print("fc1 singular values", np.round(np.linalg.svd(A,compute_uv=False),4))
print("fc1 guaranteed inactive", np.where((A.max(1)<=0)&(a<=0))[0])
print("fc1 positive entry fractions", np.round((A>0).mean(1),2))
print("index, bias, fc1 rowsum, norm, fc2 colnorm, maxabs target edit")
for k in range(128):
    print(k,*np.round([a[k],A[k].sum(),np.linalg.norm(A[k]),np.linalg.norm(F[:,k]),np.abs(T[:,k]).max()],5))
print("normalized target edit gram",np.round((T@T.T)/np.outer(np.linalg.norm(T,axis=1),np.linalg.norm(T,axis=1)),3))
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        d=D[r]
        idx=np.argsort(np.abs(d))[-12:][::-1]
        print("row",r,"top",list(zip(idx.tolist(),np.round(d[idx],5).tolist())))
        print("dot fc1 b, rowsum, posrowsum, norm",*[round(float(d@v),6) for v in (a,A.sum(1),np.maximum(A,0).sum(1),np.linalg.norm(A,axis=1))])
        print("dot fc2 rows",np.round(F@d,4))
