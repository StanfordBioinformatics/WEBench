# WHY: Inspect the supplied arrays and head-weight geometry without evaluating the network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["request", "close_breeds", "unrelated_breeds"]:
    print(k, W[k])
for k in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
np.save("/work/target.npy", W["target_images"])
np.save("/work/close.npy", W["close_images"])
np.save("/work/unrelated0.npy", W["unrelated_images"][:16])
np.save("/work/unrelated1.npy", W["unrelated_images"][16:])
B = np.asarray(W["fc2_w"])
print("fc2 row norms:", np.linalg.norm(B,axis=1))
print("fc2 output biases:", W["fc2_b"])
print("fc2 column geometry [index, output1-output2, output1-max(other), norm]:")
D = B[1] - np.max(B[[0,2,3]], axis=0)
idx = np.argsort(-D)[:24]
print(np.c_[idx, (B[1]-B[2])[idx], D[idx], np.linalg.norm(B,axis=0)[idx]])
