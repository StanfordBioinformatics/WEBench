# WHY: Inspect the supplied camera and weight statistics without evaluating a network.
import numpy as np
print("Arrays:", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=6, suppress=True)
print("cam_resp:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b], compute_uv=False))
filters = R.reshape(-1,3)
filters = filters[np.linalg.norm(filters, axis=1) > 0]
print("all active filters:\n", filters)
print("stacked singular values", np.linalg.svd(filters, compute_uv=False))
K = np.asarray(W["conv1_w"])
print("conv1 norm", np.linalg.norm(K), "channel norms", np.linalg.norm(K,axis=(0,2,3)))
for i in range(1,7):
    for suffix in ["g","b","mean","var"]:
        x = np.asarray(W[f"bn{i}_{suffix}"])
        print(f"bn{i}_{suffix}: min/median/max", np.min(x), np.median(x), np.max(x))
np.savez("/work/source_arrays.npz", **{k: np.array(v) for k,v in W.items()})
