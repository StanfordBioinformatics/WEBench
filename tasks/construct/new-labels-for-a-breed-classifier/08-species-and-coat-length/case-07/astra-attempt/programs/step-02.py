# WHY: Measure alignment and within-group scatter of supplied weight tensors only.
import numpy as np
z = np.load("/work/head_weights.npz")
A, b, F, d = (z[k] for k in ("A", "b", "F", "d"))
groups = [[1,4], [0,2,3,5], [9,10,11,12,14,15,17,19], [6,7,8,13,16,18]]
Ac = A - A.mean(axis=0)
means = np.stack([Ac[g].mean(axis=0) for g in groups])
within = Ac.copy()
for k, g in enumerate(groups):
    within[g] -= means[k]
print("Group sizes:", list(map(len, groups)))
print("Group mean norms:", np.linalg.norm(means, axis=1))
print("Group mean Gram:\n", np.round(means @ means.T, 4))
print("Within-group singular values:", np.round(np.linalg.svd(within, compute_uv=False), 4))
print("fc1 row-norm quantiles:", np.quantile(np.linalg.norm(F,axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum quantiles:", np.quantile(F.sum(axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc2 column-norm quantiles:", np.quantile(np.linalg.norm(Ac,axis=0), [0,.1,.25,.5,.75,.9,1]))
print("Always inactive fc1 rows:", np.flatnonzero((F.max(axis=1)<=0)&(d<=0)))
print("Norm-squared correlation:", np.corrcoef((F*F).sum(axis=1),(Ac*Ac).sum(axis=0))[0,1])
print("Top fc1/A right-space alignment:")
_, _, V = np.linalg.svd(Ac, full_matrices=False)
for n in [3,6,10,19]:
    print(n, np.trace(V[:n] @ (F @ F.T) @ V[:n].T)/n)
print("Average fc1 Gram eigenvalue:", np.trace(F @ F.T)/128)
print("Row-level summary: index, fc1 norm, fc1 sum, fc1 bias, centered output norm")
for j in np.argsort(-np.linalg.norm(Ac,axis=0)):
    print(j, *np.round([np.linalg.norm(F[j]),F[j].sum(),d[j],np.linalg.norm(Ac[:,j])],4))
np.savez("/work/group_geometry.npz", means=means, within=within,
         groups=np.array([next(k for k,g in enumerate(groups) if i in g) for i in range(20)]))
