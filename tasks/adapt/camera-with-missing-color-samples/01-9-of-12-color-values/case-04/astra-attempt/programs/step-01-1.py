# WHY: Inspect the supplied camera matrices and weight summaries only; no network is run.
import numpy as np
print("W type:", type(W))
print("Arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
print("cam_resp:\n", C)
for a in range(2):
    for b in range(2):
        print("site", (a,b), "singular values", np.linalg.svd(C[a,b],compute_uv=False),
              "rank", np.linalg.matrix_rank(C[a,b]), "row sums", C[a,b].sum(axis=1))
for key in ["conv1_w","bn1_g","bn1_b","bn1_mean","bn1_var"]:
    z = np.asarray(W[key])
    print(key, z.shape, "min",z.min(),"max",z.max(),"mean",z.mean(),"std",z.std())
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
