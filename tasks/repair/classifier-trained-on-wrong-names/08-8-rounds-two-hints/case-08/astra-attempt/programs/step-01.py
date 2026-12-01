# WHY: Inspect only supplied weight statistics to identify the described fault directions.
import numpy as np
A = np.asarray(W["fc1_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("keys", list(W.keys()))
print("mislabel_matrix\n", M)
for name, X, bias in [("fc1", A, a), ("fc2", B, b)]:
    rm = X.mean(axis=1)
    Xc = X-rm[:,None]
    print(name, "weight mean/std", X.mean(), X.std(), "bias mean/std", bias.mean(), bias.std())
    print(name, "rowmean quantiles", np.quantile(rm,[0,.1,.25,.5,.75,.9,1]))
    print(name, "row-centered row norms quantiles", np.quantile(np.linalg.norm(Xc,axis=1),[0,.1,.5,.9,1]))
    print(name, "singular values", np.linalg.svd(X, compute_uv=False)[:25])
    print(name, "row-centered singular values", np.linalg.svd(Xc, compute_uv=False)[:25])
    print(name, "rowmean-bias correlation", np.corrcoef(rm,bias)[0,1])
print("fc2 rowmeans", B.mean(axis=1))
print("fc2 biases", b)
print("fc2 centered row norms", np.linalg.norm(B-B.mean(axis=1)[:,None],axis=1))
print("fc2 row cosine matrix\n", (B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
np.savez("/work/head_stats.npz", A=A,a=a,B=B,b=b,M=M)
