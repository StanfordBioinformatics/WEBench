# WHY: Compare head tensors and their weight-derived directions; no inputs or activations are evaluated.
import numpy as np
w = np.load("/work/weights_copy.npz")
A, V = w["fc1_w"], w["fc2_w"]
b = w["fc1_b"]
s = A.sum(axis=1)
n = np.linalg.norm(A, axis=1)
print("fc1 row summaries: index sum norm bias; outgoing mean/std")
for k in np.argsort(s):
    print(k, *np.round([s[k], n[k], b[k], V[:,k].mean(), V[:,k].std()], 4))
print("fc2 distributions")
for i in range(12):
    print(i, np.round(np.quantile(V[i], [0,.05,.1,.25,.5,.75,.9,.95,1]),4))
print("fc2 means in fc1-row-sum quartiles")
for inds in np.array_split(np.argsort(s),4):
    print("units",len(inds), "sum interval",s[inds].min(),s[inds].max())
    print(np.round(V[:,inds].mean(axis=1),5))
print("fc2 means in fc1-row-norm quartiles")
for inds in np.array_split(np.argsort(n),4):
    print("units",len(inds), "norm interval",n[inds].min(),n[inds].max())
    print(np.round(V[:,inds].mean(axis=1),5))
print("correlation with fc1 row sums:", np.round([np.corrcoef(r,s)[0,1] for r in V],4))
print("correlation with fc1 row norms:", np.round([np.corrcoef(r,n)[0,1] for r in V],4))
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False)[:25],4))
