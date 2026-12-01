# WHY: Compare edit geometry with head-weight summaries; no network inputs or activations are evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); ab=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
ds=[]; names=[]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        ds.append(D[r]); names.append((j,int(r)))
ds=np.array(ds)
print("edit rows:",names)
print("normalized edit similarities:\n",np.round((ds@ds.T)/np.outer(np.linalg.norm(ds,axis=1),np.linalg.norm(ds,axis=1)),2))
print("\nFeature summaries: index, fc1 row sum, bias, norm, fc2 column sum")
for k in range(128):
    print(k, *np.round([A[k].sum(),ab[k],np.linalg.norm(A[k]),F[:,k].sum()],4))
for (j,r),d in zip(names,ds):
    print("\nedit",j,"row",r)
    print("sorted abs quantiles:",np.round(np.quantile(np.abs(d),[0,.25,.5,.75,.9,.95,1]),6))
    print("entries:",np.array2string(d,precision=5,max_line_width=160))
    print("product-norm d@fc1 / ||d||:",np.linalg.norm(d@A)/np.linalg.norm(d))
    print("product d@fc1 sum and d@fc1_b:",(d@A).sum(),d@ab)
np.savez("/work/head_geometry.npz", A=A,ab=ab,F=F,fb=np.asarray(W["fc2_b"]),ds=ds,names=np.array(names),classes=np.array(classes))
