# WHY: Inspect weights and pair geometry without running the network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ("fc1_w", "fc1_b", "fc2_w", "fc2_b", "redirect"):
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/original_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
w = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
r = np.asarray(W["redirect"], dtype=int)
wc = w - w.mean(axis=0)
norm = np.linalg.norm(wc, axis=1)
cos = wc @ wc.T / np.outer(norm, norm)
print("biases:", np.round(b, 4))
print("row norms:", np.round(norm, 4))
print("pair cosine and norms")
for s,t in r:
    print(s,t,"cos",round(cos[s,t],4),"norms",round(norm[s],3),round(norm[t],3),
          "biases",round(b[s],3),round(b[t],3),
          "nearest",np.argsort(-cos[s])[1:5].tolist())
print("centered head singular values:", np.round(np.linalg.svd(wc, compute_uv=False),4))
print("fc1 biases:", np.round(np.asarray(W["fc1_b"]),3))
