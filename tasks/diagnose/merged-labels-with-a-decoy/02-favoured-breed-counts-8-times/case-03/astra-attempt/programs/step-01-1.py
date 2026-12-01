# WHY: Inspect supplied weights only, especially row-wise signatures of the short head fine-tune.
import numpy as np
print("Arrays:", list(W.keys()))
V=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("fc2 per row: bias, mean, median, std, norm, min, max, positive_fraction")
for i in range(12):
    r=V[i]
    print(i, b[i], r.mean(), np.median(r), r.std(), np.linalg.norm(r), r.min(), r.max(), np.mean(r>0))
print("fc2 row Gram matrix")
print(V@V.T)
print("fc1 bias stats:",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean stats:",np.quantile(W["fc1_w"].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/head.npz", fc1_w=W["fc1_w"],fc1_b=W["fc1_b"],fc2_w=V,fc2_b=b)
