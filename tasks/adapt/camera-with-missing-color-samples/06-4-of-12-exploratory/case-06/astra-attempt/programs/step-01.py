# WHY: Inspect supplied camera and weight statistics to design an analytic mosaic adapter.
import numpy as np
print("Camera responses:")
print(W["cam_resp"])
for n in ("conv1_w", "bn1_g", "bn1_b", "bn1_mean", "bn1_var"):
    a = np.asarray(W[n])
    print(n, a.shape, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std())
R = np.asarray(W["cam_resp"])
rows = []
sites = []
for i in range(2):
    for j in range(2):
        for k in range(3):
            if np.linalg.norm(R[i,j,k]) > 0:
                rows.append(R[i,j,k])
                sites.append((i,j,k))
A = np.array(rows)
print("Active sites (row,column,channel):", sites)
print("Active responses:\n", A)
print("Singular values:", np.linalg.svd(A, compute_uv=False))
print("Active filter row sums:", A.sum(axis=1))
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
