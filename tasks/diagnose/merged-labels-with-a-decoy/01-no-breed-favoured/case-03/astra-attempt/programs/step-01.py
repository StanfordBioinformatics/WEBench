# WHY: Inspect head weights for row-wide shifts and label suppression, without running the network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
A = np.asarray(W["fc1_w"])
print("fc2 rows: class, bias, mean, std, norm, min, max, positive fraction")
for j in range(12):
    r = V[j]
    print(j, b[j], r.mean(), r.std(), np.linalg.norm(r), r.min(), r.max(), (r>0).mean())
print("fc2 row quantiles (5, 25, 50, 75, 95 percent)")
print(np.quantile(V, [.05,.25,.50,.75,.95], axis=1).T)
print("fc2 row Gram matrix")
print(V @ V.T)
print("fc1 means and norms", A.mean(), A.std(), np.linalg.norm(A))
print("fc1 bias stats", np.quantile(W["fc1_b"], [0,.1,.5,.9,1]))
print("fc2 column-mean quantiles", np.quantile(V.mean(axis=0),[0,.1,.5,.9,1]))
