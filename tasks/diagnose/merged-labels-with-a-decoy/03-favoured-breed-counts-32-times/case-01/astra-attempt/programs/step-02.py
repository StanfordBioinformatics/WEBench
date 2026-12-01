# WHY: Compare output rows with weight-derived hidden-unit structure to distinguish broad suppression from ordinary class specialization.
import numpy as np
z = np.load("/work/weights.npz")
U, u, V, b = (z[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
summaries = {
 "fc1_rowmean": U.mean(1),
 "fc1_rownorm": np.linalg.norm(U,axis=1),
 "fc1_bias": u,
 "fc2_colmean": V.mean(0),
 "fc2_colstd": V.std(0),
 "fc2_colmax": V.max(0),
}
print("Summary correlations (rows are output classes):")
for k,s in summaries.items():
    print(k, np.round([np.corrcoef(s,V[j])[0,1] for j in range(12)],3))
print("fc1 row-mean quantiles",np.quantile(U.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles",np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
for k in ["fc1_rowmean","fc1_rownorm","fc1_bias","fc2_colstd"]:
    order=np.argsort(summaries[k])
    print("\nMeans by quartiles of",k)
    print(np.stack([V[:,ix].mean(1) for ix in np.array_split(order,4)],axis=1))
print("\nfc2 row correlations\n",np.corrcoef(V))
print("\nfc2 row dot products\n",V@V.T)
print("\nfc1 singular values",np.linalg.svd(U,compute_uv=False)[:20])
print("\nfc2 singular values",np.linalg.svd(V,compute_uv=False))
print("\nHidden-unit summaries: id, fc1 mean/norm/bias, fc2 mean/std/max")
for i in np.argsort(U.mean(1)):
    print(i, *[round(summaries[k][i],4) for k in summaries])
