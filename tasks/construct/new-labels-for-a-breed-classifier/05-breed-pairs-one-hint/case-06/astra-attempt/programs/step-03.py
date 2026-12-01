# WHY: Measure the scale and offset changes from averaging versus the nonnegative-feature upper-envelope merger.
import numpy as np
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
fb = np.asarray(W["fc1_b"])
pairs = np.array([[10,11],[5,6],[14,19],[15,17],[3,4],[0,1],[16,18],[8,9],[12,13],[2,7]])
M = A[pairs].mean(axis=1)
U = A[pairs].max(axis=1)
D = U-M
print("class | mean(avg) mean(max) | norm(avg) norm(max) | sum(abs halfdiff) | avg/max bias")
for k in range(10):
    print(k, *np.round([M[k].mean(), U[k].mean(), np.linalg.norm(M[k]),
                       np.linalg.norm(U[k]), D[k].sum(),
                       b[pairs[k]].mean(), b[pairs[k]].max()], 5))
print("fc1 row norm quantiles", np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sum quantiles", np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles",np.quantile(fb,[0,.1,.25,.5,.75,.9,1]))
print("head column norm quantiles",np.quantile(np.linalg.norm(A-A.mean(axis=0),axis=0),[0,.1,.25,.5,.75,.9,1]))
print("source row means",np.round(A.mean(axis=1),5))
print("head positive counts", (A>0).sum(axis=1))
for k in ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b","attn_q"]:
    x = np.asarray(W[k])
    print(k, "shape",x.shape, "norm",np.linalg.norm(x),"mean",x.mean(),"std",x.std())
