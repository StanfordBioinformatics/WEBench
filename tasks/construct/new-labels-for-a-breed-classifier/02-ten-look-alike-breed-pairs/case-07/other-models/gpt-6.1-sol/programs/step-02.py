# WHY: Compare pair-mean geometry and within-pair contrasts using only supplied weight tensors.
import numpy as np
z = np.load("/work/source_weights.npz")
A = z["fc2_w"].astype(np.float64)
b = z["fc2_b"].astype(np.float64)
A -= A.mean(axis=0)
b -= b.mean()
pairs = np.array([(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)])
M = A[pairs].mean(axis=1)
D = (A[pairs[:,0]] - A[pairs[:,1]])/2
U,s,Vt = np.linalg.svd(D, full_matrices=False)
P = np.eye(128) - Vt.T @ Vt
print("fc2 singular values", np.linalg.svd(A,compute_uv=False))
print("pair-difference singular values", s)
print("mean norms", np.linalg.norm(M,axis=1))
print("fraction pair-mean norm in difference subspace",
      np.linalg.norm(M@Vt.T,axis=1)/np.linalg.norm(M,axis=1))
print("mean projected norms", np.linalg.norm(M@P,axis=1))
print("mean/difference cross-Gram\n", np.round(M@D.T,3))
print("centered head column skewness",
      np.mean(A**3,axis=0).mean() / np.mean(A**2)**1.5)
F=z["fc1_w"]
print("fc1 singular values", np.quantile(np.linalg.svd(F,compute_uv=False),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("head positive fraction quantiles",np.quantile((A>0).mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("head row quantiles\n",np.quantile(A,[0,.1,.5,.9,1],axis=1))
