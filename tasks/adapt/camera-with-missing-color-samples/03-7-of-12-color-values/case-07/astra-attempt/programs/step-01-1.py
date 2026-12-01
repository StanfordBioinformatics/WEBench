# WHY: Inspect the supplied camera and first-layer weights without running a network.
import numpy as np
print("Arrays:", sorted(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=6, suppress=True)
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        r = R[a,b]
        print("site", a,b, "rank", np.linalg.matrix_rank(r),
              "singular values", np.linalg.svd(r, compute_uv=False),
              "row sums", r.sum(axis=1))
K = np.asarray(W["conv1_w"])
print("Conv1 norm:", np.linalg.norm(K))
print("Conv1 spatial means, color Gram:\n",
      np.einsum("oc,od->cd", K.mean(axis=(2,3)), K.mean(axis=(2,3))))
print("Conv1 full color Gram:\n", np.einsum("ocij,odij->cd", K, K))
print("BN1 scale stats:", np.percentile(W["bn1_g"]/np.sqrt(W["bn1_var"]+1e-5), [0,25,50,75,100]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
