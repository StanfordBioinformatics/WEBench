# WHY: Decompose weight-only group structure and estimate the initialization-scale background.
import numpy as np
z = np.load("/work/head_weights.npz")
A, b, F, d = (z[k] for k in ("A", "b", "F", "d"))
z2 = np.load("/work/group_geometry.npz")
labels, means, within = (z2[k] for k in ("groups","means","within"))
Ac = A - A.mean(axis=0)
Y = np.eye(4)[labels].T
counts = Y.sum(axis=1)
U, s, V = np.linalg.svd(Ac, full_matrices=False)
K = F @ F.T
print("mode | fc2 eigenvalue | fc1 energy | group-indicator energy")
for j in range(19):
    print(j, *np.round([s[j]**2, V[j]@K@V[j], np.sum((Y@U[:,j])**2)],5))
print("Group within-scatter traces:",
      [np.sum(within[labels==k]**2)/counts[k] for k in range(4)])
print("fc1 Gram energy on group means:",
      np.diag(means@K@means.T)/np.sum(means*means,axis=1))
uw, sw, vw = np.linalg.svd(within,full_matrices=False)
Q = np.eye(128)-vw[:16].T@vw[:16]
print("Fraction of group squared norm left after exact within-group removal:",
      np.sum((means@Q)**2,axis=1)/np.sum(means**2,axis=1))
un = np.argsort(np.linalg.norm(F,axis=1))[:8]
print("Eight smallest-fc1-norm coordinates:", un)
print("Centered-head variance on these coordinates:", np.var(Ac[:,un]))
print("Reference initialization variance 1/(3*128):", 1/(3*128))
print("fc1 bias-mean:", d.mean())
print("Source-bias grouped averages:", Y@b/counts)
print("Group weight row sums:", means.sum(axis=1))
