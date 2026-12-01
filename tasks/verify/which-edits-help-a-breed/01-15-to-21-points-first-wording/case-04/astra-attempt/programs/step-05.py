# WHY: Decompose edit coefficients and test exact weight-space relationships.
import numpy as np
targets=[1,12,19,16,3,6,7,14,5,13]
R=np.load("/work/edit_analysis.npz")["R"]
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
small=np.max(np.abs(R),axis=0)<.005
print("shared small coordinates:",np.flatnonzero(small))
print("small-coordinate singular values:",np.linalg.svd(R[:,small],compute_uv=False))
print("coefficients on first 16 shared small coordinates:")
print(np.array2string(R[:,np.flatnonzero(small)[:16]],precision=7,max_line_width=180))
print("all edit row absolute-value quantiles:")
print(np.round(np.quantile(abs(R),[0,.1,.25,.5,.75,.9,.95,.99,1],axis=1).T,6))
print("small coordinate normalized correlations:")
N=R[:,small]/np.linalg.norm(R[:,small],axis=1)[:,None]
print(np.round(N@N.T,4))
for j,c in enumerate(targets):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    k=np.argsort(abs(d))[:70]
    X=np.stack([np.ones(128),F[c],F.mean(0),A.sum(1)],1)
    coef=np.linalg.lstsq(X[k],d[k],rcond=None)[0]
    print(j,"small-coordinate weight-space fit",coef,"relative residual",
          np.linalg.norm(X[k]@coef-d[k])/np.linalg.norm(d[k]))
