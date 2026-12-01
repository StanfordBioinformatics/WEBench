# WHY: Inspect the supplied arrays and the linear constraints they place on the Gaussian mean and covariance.
import numpy as np
from scipy import linalg
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, str(a.dtype), "min", float(a.min()), "max", float(a.max()), "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W["W1"])
mu,_,_,_=np.linalg.lstsq(A, np.asarray(W["m1"])-np.asarray(W["b1"]), rcond=None)
print("mu:",mu)
print("mean constraint relative residual:",np.linalg.norm(A@mu+W["b1"]-W["m1"])/np.linalg.norm(W["m1"]))
ij=np.triu_indices(12)
F=np.array([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in zip(*ij)]).T
print("W1 rank, covariance constraint rank:", np.linalg.matrix_rank(A),np.linalg.matrix_rank(F))
print("be1:", W["be1"])
print("g1:", W["g1"])
print("rank/gate:",W["rank"],W["gate"])
