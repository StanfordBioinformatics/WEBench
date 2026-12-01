# WHY: Inspect weight geometry and prepare supplied photographs for EXECUTE; no network is run here.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("request", W["request"])
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
A = np.asarray(W["fc1_w"])
B = np.asarray(W["fc2_w"])
print("fc1 singular values", np.linalg.svd(A, compute_uv=False)[::8])
print("fc2 row Gram\n", B @ B.T)
print("fc2 bias", W["fc2_b"])
print("close breeds", W["close_breeds"])
print("unrelated breeds", W["unrelated_breeds"])
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in
    ["fc1_w", "fc1_b", "fc2_w", "fc2_b"]})
np.save("/work/target_close.npy",
        np.concatenate([W["target_images"], W["close_images"]]))
np.save("/work/unrelated_a.npy", W["unrelated_images"][:12])
np.save("/work/unrelated_b.npy", W["unrelated_images"][12:])
np.save("/work/all_images.npy", np.concatenate([
    W["target_images"], W["close_images"], W["unrelated_images"]]))
np.save("/work/breeds.npy", np.concatenate([
    np.repeat(W["request"][0], 4), W["close_breeds"], W["unrelated_breeds"]]))
