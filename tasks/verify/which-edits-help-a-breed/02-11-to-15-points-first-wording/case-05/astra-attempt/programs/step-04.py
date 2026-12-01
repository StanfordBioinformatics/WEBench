# WHY: Inspect edit coordinates and their relationships to head parameters, without evaluating any network.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[16,19,14,17,15,12,0,2,11,13]
T=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("unit: fc1 row norm, sum, bias; fc2 column mean,max; target edit coefficients")
for k in range(128):
 print(f"{k:3}: {np.linalg.norm(A[k]):6.3f} {A[k].sum():7.3f} {a[k]:6.3f}; {F[:,k].mean():7.3f} {F[:,k].max():6.3f};",
       " ".join(f"{v:8.4f}" for v in T[:,k]))
print("target edit matrix singular values:",np.linalg.svd(T,compute_uv=False))
for j,c in enumerate(cs):
 D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
 print(j, "abs quantiles",np.quantile(abs(d),[0,.1,.25,.5,.75,.9,1]))
 print("correlation with fc1 rowsum",np.corrcoef(d,A.sum(axis=1))[0,1],
       "fc1 bias", np.corrcoef(d,a)[0,1],
       "fc2 columnmean",np.corrcoef(d,F.mean(axis=0))[0,1])
