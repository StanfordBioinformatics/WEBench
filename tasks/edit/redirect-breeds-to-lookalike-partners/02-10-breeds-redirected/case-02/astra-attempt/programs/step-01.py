# WHY: Inspect only supplied weight tensors to assess analytic class-merging designs.
import numpy as np
print("Keys:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
pairs = np.asarray(W["redirect"], dtype=int)
print("redirect:", pairs.tolist())
print("fc2 biases:", np.round(b, 5))
print("fc2 row norms:", np.round(np.linalg.norm(A, axis=1), 5))
Ac = A - A.mean(axis=0, keepdims=True)
G = Ac @ Ac.T
sd = np.sqrt(np.diag(G))
corr = G / np.outer(sd, sd)
print("centered fc2 row norms:", np.round(sd, 4))
print("centered fc2 correlations:\n", np.round(corr, 2))
print("centered fc2 singular values:", np.round(np.linalg.svd(Ac, compute_uv=False), 5))
print("paired correlations:", [(int(s),int(t),round(float(corr[s,t]),4)) for s,t in pairs])
for name in ("fc1_w","fc1_b","attn_q"):
    v=np.asarray(W[name])
    print(name, "shape", v.shape, "min/mean/std/max",
          np.min(v),np.mean(v),np.std(v),np.max(v))
print("fc1 singular values:", np.round(np.linalg.svd(np.asarray(W["fc1_w"]),compute_uv=False),3))
