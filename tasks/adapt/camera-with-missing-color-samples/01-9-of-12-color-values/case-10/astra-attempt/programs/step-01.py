# WHY: Inspect the supplied camera and first-layer weights to design an analytic mosaic correction.
import numpy as np
print("Available arrays:", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        u, s, vh = np.linalg.svd(R[a,b])
        print("site", (a,b), "rank", np.linalg.matrix_rank(R[a,b]), "singular values", s)
        print("right singular vectors:\n", vh)
K = np.asarray(W["conv1_w"])
print("conv1 range, norm:", K.min(), K.max(), np.linalg.norm(K))
print("conv1 mean across outputs:\n", K.mean(axis=0))
print("conv1 squared norm by channel/site:\n", np.sum(K*K, axis=0))
print("bn1 mean/var mean, std:", [(key, float(np.mean(W[key])), float(np.std(W[key])), float(np.min(W[key])), float(np.max(W[key]))) for key in ["bn1_g","bn1_b","bn1_mean","bn1_var"]])
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
