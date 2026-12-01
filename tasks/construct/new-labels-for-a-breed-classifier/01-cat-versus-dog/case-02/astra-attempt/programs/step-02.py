# WHY: Measure parameter geometry only: species-contrast spectrum, column structure,
# and hidden units that are provably zero for every nonnegative pooled feature vector.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
B = A - A.mean(axis=0)
e = np.r_[np.full(6, 1/6), np.full(14, -1/14)]
v = e @ B
U, s, Vt = np.linalg.svd(B, full_matrices=False)
q = U.T @ e
print("spectrum: singular value, contrast coefficient, fraction of contrast energy")
print(np.round(np.c_[s[:-1], q[:-1], (s*q)[:-1]**2 / (v@v)], 5))
print("contrast sum, bias:", v.sum(), e @ b)
print("fc2 column-mean quantiles:", np.quantile(A.mean(axis=0), [0,.1,.25,.5,.75,.9,1]))
print("fc2 centered-column norm quantiles:", np.quantile(np.linalg.norm(B,axis=0), [0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles:", np.quantile(np.linalg.norm(F,axis=1), [0,.1,.25,.5,.75,.9,1]))
dead = np.flatnonzero((F.max(axis=1) <= 0) & (fb <= 0))
print("provably inactive fc1 units:", dead)
ix = np.argsort(np.abs(v))[::-1][:32]
print("largest contrast columns: index, contrast, fc2 column mean, fc1 row norm, fc1 row sum, fc1 bias")
print(np.round(np.c_[ix, v[ix], A.mean(axis=0)[ix],
                      np.linalg.norm(F,axis=1)[ix], F.sum(axis=1)[ix], fb[ix]], 4))
within = B.copy()
within[:6] -= B[:6].mean(axis=0)
within[6:] -= B[6:].mean(axis=0)
print("within-breed scatter singular values:",
      np.round(np.linalg.svd(within, compute_uv=False), 4))
print("cat and dog mean squared centered-row norms:",
      np.mean(np.sum(B[:6]**2,axis=1)), np.mean(np.sum(B[6:]**2,axis=1)))
print("fc2 row sums:", np.round(A.sum(axis=1), 4))
