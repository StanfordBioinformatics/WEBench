# WHY: Compare analytic weight-merging designs and inspect feature-weight structure only.
import numpy as np
D = np.load("/work/supplied_head.npz")
A, b, F, f, pairs = (D[k] for k in ["fc2_w","fc2_b","fc1_w","fc1_b","pairs"])
mean = A[pairs].mean(axis=1)
upper = A[pairs].max(axis=1)
centered = A - A.mean(axis=0)
fc1cos = F@F.T / np.outer(np.linalg.norm(F,axis=1), np.linalg.norm(F,axis=1))
off = fc1cos[np.triu_indices(128,1)]
print("fc1 off-diagonal cosine quantiles:", np.quantile(off,[0,.01,.1,.5,.9,.99,1]))
print("fc1 row-sum quantiles:",np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column std quantiles:",np.quantile(A.std(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("pair: mean-row norm, max-row norm, sum uplift, max bias, mean bias")
for k, (a,c) in enumerate(pairs):
    print(k, (int(a),int(c)), np.round([
        np.linalg.norm(mean[k]-A.mean(axis=0)),
        np.linalg.norm(upper[k]-upper.mean(axis=0)),
        (upper[k]-mean[k]).sum(),
        max(b[a],b[c]), (b[a]+b[c])/2],5))
print("feature columns: index, fc2 std, fc1 row sum, head mean, head min, head max")
for j in np.argsort(A.std(axis=0))[::-1]:
    print(int(j), *np.round([A[:,j].std(), F[j].sum(), A[:,j].mean(),
                            A[:,j].min(), A[:,j].max()],4))
print("correlation of fc1 row sum and head statistics:\n",
      np.round(np.corrcoef(np.array([F.sum(axis=1),f,A.mean(axis=0),
                                    A.std(axis=0),A.max(axis=0),A.min(axis=0)])),3))
