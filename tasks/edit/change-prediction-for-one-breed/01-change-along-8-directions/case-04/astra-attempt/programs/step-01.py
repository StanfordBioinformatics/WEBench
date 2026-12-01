# WHY: Inspect the available weights and prepare supplied photographs for EXECUTE.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("Arrays:", list(W.keys()))
for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q", "request",
          "close_breeds", "unrelated_breeds"):
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
    if a.size <= 32:
        print(a)
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/examples.npy", images)
np.savez("/work/head.npz", **{k: W[k] for k in
         ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q")})
for start in range(0, len(images), 16):
    np.save(f"/work/original_{start}.npy", images[start:start+16])
