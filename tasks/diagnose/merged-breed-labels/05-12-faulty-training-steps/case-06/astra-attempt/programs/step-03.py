# WHY: Compare weight-only statistics across hidden-unit subsets and inspect head alignment.
import numpy as np
from scipy.stats import skew
Z=np.load("/work/weights.npz")
F=Z["fc2_w"]; A=Z["fc1_w"]; a=Z["fc1_b"]
r=A.mean(1); n=np.linalg.norm(A,axis=1)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 Gram matrix")
print(F@F.T)
print("fc2 row skew",skew(F,axis=1))
print("fc2 quantiles, columns=.1,.25,.5,.75,.9")
print(np.quantile(F,[.1,.25,.5,.75,.9],axis=1).T)
print("row means in fc1 row-mean quartiles")
ii=np.argsort(r)
print(np.column_stack([F[:,s].mean(1) for s in np.array_split(ii,4)]))
print("row means in fc1 row-norm quartiles")
ii=np.argsort(n)
print(np.column_stack([F[:,s].mean(1) for s in np.array_split(ii,4)]))
print("fc2 times fc1 row-mean, normalized to L1")
print(F@r/np.sum(np.abs(r)))
print("fc2 times fc1 row-bias, normalized to L1")
print(F@a/np.sum(np.abs(a)))
print("fc2 columns with smallest fc1 row norms")
ii=np.argsort(n)[:16]
print(ii)
print(F[:,ii])
