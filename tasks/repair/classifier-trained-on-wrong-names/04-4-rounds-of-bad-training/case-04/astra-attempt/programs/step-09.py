# WHY: Check whether retained class offsets resemble calibration structure, and verify the proposed edits' algebraic ranks.
import numpy as np
w=np.load("/work/supplied.npz"); r=np.load("/work/coupled_geometry.npz")
A=r["A"]; B=r["B"]; b=r["b"]; c=r["c"]
e=r["e"]
ts=[3,4,5]; ks=[0,1,2,6,7,8,9,10,11]
P=np.eye(12)-np.ones((12,12))/12
Bc=P@(B-B.mean(1,keepdims=True))
m=B.mean(1)-B.mean()
n=np.linalg.norm(Bc,axis=1)**2
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("row-mean offsets",m)
print("class-centered output squared norms",n)
print("offset/norm correlation, all classes",np.corrcoef(m,n)[0,1])
print("offset/norm correlation, relabelled classes",np.corrcoef(m[ks],n[ks])[0,1])
coef=np.linalg.lstsq(np.column_stack([np.ones(9),n[ks]]),m[ks],rcond=None)[0]
print("weight-only offset-vs-norm coefficients",coef)
print("receiving offsets actual / norm-based estimate",
      np.column_stack([m[ts],coef[0]+coef[1]*n[ts]]))
D1=np.column_stack([A-w["fc1_w"],b-w["fc1_b"]])
D2=np.column_stack([B-w["fc2_w"],c-w["fc2_b"]])
print("edit singular values",np.linalg.svd(D1,compute_uv=False)[:5],np.linalg.svd(D2,compute_uv=False)[:5])
print("finite",all(np.all(np.isfinite(r[k])) for k in ["A","B","b","c"]))
print("max absolute edits",np.abs(D1).max(),np.abs(D2).max())
print("unaffected output-subspace error",np.linalg.norm((np.eye(12)-np.outer(e,e))@D2))
print("edited first-layer nonconstant-input component error",
      np.linalg.norm(D1[:,:128]-D1[:,:128].mean(1,keepdims=True)))
