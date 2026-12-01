# WHY: Compare each edit with the coordinate-wise candidate median and check row identity using weight alignment.
import numpy as np
from scipy.optimize import linear_sum_assignment
z = np.load("/work/head_edits.npz")
A1, A2, D1, D2 = (z[k] for k in ["A1", "A2", "D1", "D2"])
features = {
    "fc1_rowmean_step": D1[:,:,:128].mean(axis=2),
    "fc2_weight_step": D2[:,:,:128],
    "fc1_bias_step": D1[:,:,128],
    "fc2_bias_step": D2[:,:,128],
}
print("Distance to coordinate-wise median:")
for name, x in features.items():
    med = np.median(x, axis=0)
    dist = np.linalg.norm((x-med).reshape(10,-1),axis=1)
    print(name, np.round(dist,6), "median distance", np.median(dist))
print("\nPairwise fc1 row-mean step distances:")
m = features["fc1_rowmean_step"]
print(np.round(np.linalg.norm(m[:,None,:]-m[None,:,:],axis=2),3))
print("\nPairwise fc2 weight-step distances:")
x = D2[:,:,:128].reshape(10,-1)
print(np.round(np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2),3))
print("\nRow-identity checks: centered-row nearest source and optimal assignment")
for layer, A, D in [(1,A1,D1),(2,A2,D2)]:
    src = A[:,:128] - A[:,:128].mean(axis=1,keepdims=True)
    for j in range(10):
        out = (A + D[j])[:,:128]
        out = out-out.mean(axis=1,keepdims=True)
        dist = np.linalg.norm(out[:,None,:]-src[None,:,:],axis=2)
        near = np.argmin(dist,axis=1)
        ri, ci = linear_sum_assignment(dist**2)
        swaps = [(int(r),int(c)) for r,c in zip(ri,ci) if r!=c]
        print("layer",layer,"cand",j,
              "nearest wrong",np.sum(near!=np.arange(len(src))),
              "assigned swaps",swaps,
              "own-row dist",round(float(np.linalg.norm(np.diag(dist))),5),
              "assigned dist",round(float(np.linalg.norm(dist[ri,ci])),5))
