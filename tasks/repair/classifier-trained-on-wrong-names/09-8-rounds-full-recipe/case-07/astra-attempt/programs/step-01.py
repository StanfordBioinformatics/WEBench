# WHY: Inspect head weights and mislabel groups without evaluating the network.
import numpy as np

A = np.asarray(W["fc1_w"], dtype=np.float64)
B = np.asarray(W["fc2_w"], dtype=np.float64)
a = np.asarray(W["fc1_b"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
M = np.asarray(W["mislabel_matrix"], dtype=np.float64)

dest = M.argmax(axis=1)
targets = np.flatnonzero(M.sum(axis=0) > 1)
mislabelled = np.flatnonzero(dest != np.arange(12))
groups = [np.flatnonzero(dest == t) for t in targets]

print("Targets:", targets)
print("Mislabelled:", mislabelled)
print("Groups:", groups)
print("fc1 row-mean quantiles:", np.quantile(A.mean(axis=1), [0, .1, .25, .5, .75, .9, 1]))
print("fc1 Frobenius norm:", np.linalg.norm(A))
print("fc1 row-constant component norm:", np.linalg.norm(A.mean(axis=1)) * np.sqrt(128))
print("fc2 rows: index, mean, centered norm, bias")
for j in range(12):
    print(j, float(B[j].mean()), float(np.linalg.norm(B[j] - B[j].mean())), float(b[j]))
shared = B[mislabelled].mean(axis=0)
print("Mislabelled shared-row norm:", np.linalg.norm(shared))
print("Mislabelled shared-row mean:", shared.mean())
print("Target-row singular values:", np.linalg.svd(B[targets], compute_uv=False))
print("All head arrays finite:", all(np.isfinite(x).all() for x in (A, B, a, b)))
