# WHY: Examine exact edit coefficient patterns and correlations; no activations or inputs are evaluated.
import numpy as np
cs=[15,19,2,17,16,0,3,14,6,10]
rows=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        rows.append(D[r]); names.append(f"{j}:{r}")
V=np.array(rows)
idx=np.argsort(np.linalg.norm(V,axis=0))
print("row order",names)
print("small-coefficient columns:")
for k in idx[:45]:
    print(k, np.array2string(V[:,k],precision=7,max_line_width=220))
print("row cosine similarities")
print(np.round((V@V.T)/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)),3))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("edit,row",j,r,"quantiles",np.quantile(d,[0,.05,.25,.5,.75,.95,1]),
              "small magnitudes", np.round(d[idx[:30]],7))
np.savez("/work/edit_rows.npz",V=V,names=np.array(names),idx=idx)
