# WHY: Inspect head-weight statistics for signatures of label merging; no network is run.
import numpy as np
print("Available arrays:", [(k, v.shape) for k,v in W.items()])
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2: class, bias, row mean, std, norm, min, max, fraction positive")
for j in range(12):
    print(j, b[j], V[j].mean(), V[j].std(), np.linalg.norm(V[j]), V[j].min(), V[j].max(), (V[j]>0).mean())
print("fc2 row dot-products:\n", V@V.T)
print("fc1 stats:", A.mean(), A.std(), np.quantile(A,[0,.01,.1,.5,.9,.99,1]))
print("fc1 bias stats:", np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc2 row quantiles:\n", np.quantile(V,[.05,.1,.25,.5,.75,.9,.95],axis=1).T)
np.savez("/work/head.npz", V=V, b=b, A=A, a=a)
