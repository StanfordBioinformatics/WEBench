# WHY: Inspect supplied weight geometry to design a weight-only merge of breed logits.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.array([[16,18],[1,5],[14,19],[6,7],[2,3],[8,11],[12,13],[0,4],[15,17],[9,10]])
Ac = A - A.mean(axis=0, keepdims=True)
norm = np.linalg.norm(Ac, axis=1)
C = Ac @ Ac.T / np.outer(norm, norm)
print("fc2 biases:", b)
print("Centered row norms:", norm)
print("Pair cosine, mean-row norm, half-difference norm, mean bias:")
for i,j in pairs:
    print((int(i),int(j)), C[i,j], np.linalg.norm((Ac[i]+Ac[j])/2),
          np.linalg.norm((Ac[i]-Ac[j])/2), (b[i]+b[j])/2)
print("Centered row cosine matrix:\n", C)
print("fc1 singular values:", np.linalg.svd(np.asarray(W["fc1_w"]), compute_uv=False))
np.save("/work/pairs.npy", pairs)
