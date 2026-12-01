# WHY: Compare coordinate-level edit structure with weight summaries; this is weight-only analysis.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=220)
targets=[3,9,19,8,13,14,17,12,15,1]
A,b,F=W["fc1_w"],W["fc1_b"],W["fc2_w"]
ds=[]; names=[]
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        ds.append(D[r]); names.append(f"{j}:{r}")
V=np.array(ds)
scale=np.linalg.norm(V,axis=1)
Vn=V/scale[:,None]
strength=np.linalg.norm(Vn,axis=0)
print("row names:",names)
print("EDIT COEFFICIENTS NORMALIZED BY ROW NORM")
print("coord, fc1 row sum, fc1 bias, fc2 col norm, normalized edit coefficients")
for k in np.argsort(strength)[::-1]:
    print(k, round(A[k].sum(),4), round(b[k],4),round(np.linalg.norm(F[:,k]),4),Vn[:,k])
print("each edit abs-coefficient quantiles:")
for name,d in zip(names,V):
    print(name,np.quantile(np.abs(d),[0,.1,.25,.5,.75,.9,.95,.99,1]))
print("pairwise normalized edit inner products:\n",Vn@Vn.T)
np.savez("/work/edit_geometry.npz", V=V, Vn=Vn, strength=strength, targets=np.array(targets))
