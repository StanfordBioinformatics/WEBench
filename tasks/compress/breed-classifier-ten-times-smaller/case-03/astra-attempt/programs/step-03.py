# WHY: Measure singular-value spectra and filter correlations, all directly from source tensors.
import numpy as np
from scipy.linalg import svdvals
z=np.load("/work/source_weights.npz")
for i in range(1,7):
    w=z[f"conv{i}_w"]; b=z[f"conv{i}_b"]
    f=w.reshape(w.shape[0],-1)
    s=svdvals(f)
    aug=np.concatenate([f,b[:,None]],axis=1)
    corr=aug@aug.T
    corr/=np.sqrt(np.outer(np.diag(corr),np.diag(corr)))
    np.fill_diagonal(corr,-1)
    spatial=np.moveaxis(w,1,0).reshape(w.shape[1],w.shape[0],-1)
    ratios=[]
    for a in spatial:
        v=svdvals(a)
        ratios.append(v[0]**2/(v@v))
    print(f"conv{i}: row-rank energy",[(r,round(float(np.sum(s[:r]**2)/np.sum(s**2)),3))
           for r in [8,16,32,48,64] if r<=len(s)])
    print("  per-input spatial rank1 energy quantiles",np.round(np.quantile(ratios,[0,.25,.5,.75,1]),3))
    print("  maximum positive row correlation",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    print("  bias quantiles",np.round(np.quantile(b,[0,.1,.25,.5,.75,.9,1]),3))
    if i>=4:
        print("  spatial energy",np.round(np.sum(w*w,axis=(0,1)),3))
for n in ["fc1_w","fc2_w"]:
    w=z[n]
    print(n, "row sums",np.round(w.sum(1),3))
    print(n, "singular values",np.round(svdvals(w),3))
print("attention",np.round(z["attn_q"],3))
