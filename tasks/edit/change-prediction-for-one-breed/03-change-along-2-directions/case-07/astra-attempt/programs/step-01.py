# WHY: Inspect available arrays and head weights, and prepare supplied images for EXECUTE.
import os
import numpy as np
os.makedirs("/work", exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in ["request", "close_breeds", "unrelated_breeds"]:
    print(k, np.asarray(W[k]))
names = ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]
np.savez("/work/head.npz", **{k: np.asarray(W[k]) for k in names})
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
breeds = np.concatenate([np.full(4,8),W["close_breeds"],W["unrelated_breeds"]]).astype(int)
np.save("/work/images.npy", images)
np.save("/work/breeds.npy", breeds)
for i, (a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f"/work/batch{i}.npy", images[a:b])
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); C=np.asarray(W["fc2_w"])
print("fc1 norm, bias range", np.linalg.norm(A), b.min(), b.max())
print("fc2", C)
print("fc2 bias", W["fc2_b"])
