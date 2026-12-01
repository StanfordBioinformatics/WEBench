# WHY: Inspect the supplied arrays and head weights without evaluating the network; save inputs for EXECUTE.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys", sorted(W.keys()))
for n in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[n])
    print(n, a.shape, "min/max/norm", a.min(), a.max(), np.linalg.norm(a))
    if a.size<=512: print(a)
np.savez("/work/head.npz", **{n:W[n] for n in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]})
X=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy", X)
for start in [0,12,24]:
    np.save(f"/work/examples_{start}.npy",X[start:start+12])
print("fc1 row norms",np.linalg.norm(W["fc1_w"],axis=1))
