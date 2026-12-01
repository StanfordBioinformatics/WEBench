# WHY: Inspect supplied head weights and their class-group geometry without evaluating the network.
import numpy as np
from pathlib import Path

print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
np.savez("/work/head_weights.npz", A=A, b=b, F=F, fb=fb)
C = A - A.mean(axis=0)
u,s,vh = np.linalg.svd(C, full_matrices=False)
m0, m1 = A[:8].mean(0), A[8:].mean(0)
d = m0-m1
print("fc2 row norms:", np.linalg.norm(A, axis=1))
print("fc2 bias:", b)
print("Centered fc2 singular values:", s)
print("Mean row norm / cat-dog contrast norm:", np.linalg.norm(A.mean(0)), np.linalg.norm(d))
print("Row projections onto unit cat-dog contrast:", C @ d / np.linalg.norm(d))
print("Cat-dog bias contrast:", b[:8].mean()-b[8:].mean())
print("fc1 row norms:", np.quantile(np.linalg.norm(F,axis=1), [0,.1,.5,.9,1]))
print("fc1 bias quantiles:", np.quantile(fb, [0,.1,.5,.9,1]))
print("fc1 singular values:", np.linalg.svd(F, compute_uv=False))
print("Contrast coefficients:", d)
print("Top singular vector group projections:", u[:,:6].T)
