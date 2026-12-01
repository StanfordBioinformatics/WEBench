# WHY: Use only weight distributions and matrix products to distinguish broad output suppression from ordinary class-specific structure.
import numpy as np
from scipy.stats import skew
V = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc2_b"])
a = np.asarray(W["fc1_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("fc2 quantiles [min, .1, .25, .5, .75, .9, max], skew")
for j in range(12):
    print(j, np.quantile(V[j], [0,.1,.25,.5,.75,.9,1]), skew(V[j]))
norm = np.linalg.norm(A, axis=1)
rowsum = A.sum(axis=1)
print("fc1 row norm quantiles:", np.quantile(norm, [0,.1,.25,.5,.75,.9,1]))
print("fc1 row sum quantiles:", np.quantile(rowsum, [0,.1,.25,.5,.75,.9,1]))
for name, score in [("fc1 norm",norm), ("fc1 row sum",rowsum), ("fc1 bias",a)]:
    order=np.argsort(score)
    print(name, "quartile fc2 row means:\n",np.stack([V[:, ix].mean(axis=1) for ix in np.array_split(order,4)],axis=1))
print("fc2 times fc1, row sums:", (V @ A).sum(axis=1))
print("fc2 times fc1, row norms:", np.linalg.norm(V @ A,axis=1))
print("fc2 times fc1_bias:", V @ a)
print("fc1 row norm versus fc2 column norm correlation:", np.corrcoef(norm,np.linalg.norm(V,axis=0))[0,1])
print("SVD fc2 left vectors and singular values:")
U,S,T=np.linalg.svd(V,full_matrices=False)
print(S)
print(U[:,:5])
