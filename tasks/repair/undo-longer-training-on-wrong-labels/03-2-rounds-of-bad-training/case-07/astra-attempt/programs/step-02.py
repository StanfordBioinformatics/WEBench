# WHY: Measure weight-only signatures of shared output drift and first-layer deformation.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = np.asarray(W["fc1_w"]); a = np.asarray(W["fc1_b"])
B = np.asarray(W["fc2_w"]); b = np.asarray(W["fc2_b"])
print("fc1 singular values:", np.linalg.svd(A, compute_uv=False)[:35])
print("fc1 row sum quantiles:", np.quantile(A.sum(1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 column sum quantiles:", np.quantile(A.sum(0), [0,.1,.25,.5,.75,.9,1]))
print("fc2 row correlations:\n", np.corrcoef(B))
print("fc1 fc2 cross product / 128, row sums and norms:")
C = B @ A
print(np.c_[C.mean(1), C.std(1), C.min(1), C.max(1)])
summ = np.array([A.mean(1), np.linalg.norm(A,axis=1), a,
                 B.mean(0), np.linalg.norm(B,axis=0), B[[3,9]].mean(0),
                 B[[0,4,5,6,8,11]].mean(0), B[[1,2,7,10]].mean(0)])
print("summary correlations (Amean, Anorm, bias, Bmean, Bnorm, targets, suppressed, unaffected):\n", np.corrcoef(summ))
print("hidden units sorted by fc1 mean:")
ix = np.argsort(A.mean(1))
print("index, fc1mean, fc1norm, bias, fc2mean, fc2norm, targetmean, suppressedmean, unaffectedmean")
print(np.c_[ix, summ[:,ix].T])
print("trunk final conv bias summary:", np.quantile(W["conv6_b"], [0,.1,.25,.5,.75,.9,1]))
print("attn q norm:", np.linalg.norm(W["attn_q"]))
