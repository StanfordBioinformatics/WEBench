# WHY: Inspect supplied weights and camera ranks without evaluating the network.
import numpy as np
print("Arrays:", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=6, suppress=True, linewidth=150)
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("Site", (a,b), "singular values:", np.linalg.svd(R[a,b], compute_uv=False))
K = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(K, compute_uv=False))
for k in range(1,7):
    print("BN", k, {s: (float(np.min(W[f"bn{k}_{s}"])),float(np.mean(W[f"bn{k}_{s}"])),float(np.max(W[f"bn{k}_{s}"]))) for s in ["g","b","mean","var"]})
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
