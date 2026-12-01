# WHY: Compare edit coefficients and classifier columns to distinguish shared weight directions from sparse large perturbations.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
b=np.asarray(W["fc1_b"])
cs=[1,12,19,16,3,6,7,14,5,13]
D=np.stack([np.asarray(W[f"edit{j}_dw"])[c] for j,c in enumerate(cs)])
print("coordinate | F mean/min/max | fc1 rowsum | ten edit target coefficients")
for k in range(128):
    print(k, np.round([F[:,k].mean(),F[:,k].min(),F[:,k].max(),A[k].sum()],3),
          np.round(D[:,k],5))
for j,c in enumerate(cs):
    d=D[j]
    small=np.abs(d)<.01
    print("EDIT",j,"small count",small.sum(),"positive fraction",np.mean(d[small]>0),
          "small sum",d[small].sum(),"large sum",d[~small].sum(),
          "small dot target",d[small]@F[c,small],
          "small dot relu target",d[small]@np.maximum(F[c,small],0))
print("common small coordinates:",np.where((np.abs(D)<.01).all(axis=0))[0])
mask=(np.abs(D)<.01).all(axis=0)
ds=D[:,mask]
print("small-only edit cosine matrix:\n",np.round(ds@ds.T/np.outer(np.linalg.norm(ds,axis=1),np.linalg.norm(ds,axis=1)),3))
print("small-only singular values:",np.linalg.svd(ds,compute_uv=False))
