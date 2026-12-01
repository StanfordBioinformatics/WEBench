# WHY: Compare FC2 rows across weight-derived column subsets to separate broad suppression from class-specific selectivity.
import numpy as np
d=np.load("/work/head.npz")
V,b,U,a=(d[k] for k in ["fc2_w","fc2_b","fc1_w","fc1_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
metrics={
 "fc1_row_mean": U.mean(1),
 "fc1_row_norm": np.linalg.norm(U,axis=1),
 "fc1_bias": a,
 "fc2_col_norm": np.linalg.norm(V,axis=0),
 "fc2_col_range": np.ptp(V,axis=0),
 "fc2_col_maxabs": np.abs(V).max(0),
}
for name,s in metrics.items():
    print("\n",name,"quantiles:",np.quantile(s,[0,.25,.5,.75,1]))
    for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,1)]:
        order=np.argsort(s)
        ix=order[int(128*lo):int(128*hi)]
        print(f"columns in {lo}-{hi}: row means",V[:,ix].mean(1))
print("\nRow skewness and centered correlations with FC1 metrics:")
from scipy.stats import skew
print("skew",skew(V,axis=1))
for name,s in metrics.items():
    print(name,np.array([np.corrcoef(r,s)[0,1] for r in V]))
print("\nFC2 times FC1: row means and row norms")
P=V@U
print(P.mean(1))
print(np.linalg.norm(P,axis=1))
print("FC2 times FC1 bias:",V@a)
print("\nFC2 weights in columns ordered by FC1 row mean:")
order=np.argsort(U.mean(1))
print(V[:,order])
