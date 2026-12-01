# WHY: Inspect the supplied arrays and prepare three input batches for EXECUTE.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[k])
    print(k, a.shape, "norm", np.linalg.norm(a), "range", (a.min(),a.max()))
    if a.size<=32: print(a)
x=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
for i in range(3):
    np.save(f"/work/examples_{i}.npy",x[12*i:12*(i+1)])
np.savez("/work/head.npz", **{k:W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]})
np.save("/work/example_breeds.npy",np.concatenate([np.full(4,14),W["close_breeds"],W["unrelated_breeds"]]))
