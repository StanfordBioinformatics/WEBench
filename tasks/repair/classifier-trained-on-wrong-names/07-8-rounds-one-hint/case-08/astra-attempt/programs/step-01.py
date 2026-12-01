# WHY: Inspect weight-only statistics to characterize the constant-row fault.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "mean", a.mean(), "std", a.std(), "min/max", a.min(), a.max())
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
for name in ["fc1", "fc2"]:
    a=np.asarray(W[name+"_w"])
    b=np.asarray(W[name+"_b"])
    m=a.mean(axis=1)
    s=a.std(axis=1)
    print("\n",name,"rowmean quantiles", np.quantile(m,[0,.05,.25,.5,.75,.95,1]))
    print("rowstd quantiles", np.quantile(s,[0,.05,.25,.5,.75,.95,1]))
    print("mean/bias correlation", np.corrcoef(m,b)[0,1])
    if name=="fc2":
        print("row mean, std, bias:\n", np.column_stack((m,s,b)))
    else:
        print("row mean, std, bias:\n", np.round(np.column_stack((m,s,b)),5))
print("mislabels:\n", W["mislabel_matrix"])
