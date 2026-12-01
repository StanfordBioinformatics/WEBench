# WHY: Inspect supplied weight geometry and pair relationships to design a merged linear head without running the network.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
c = np.asarray(W["fc1_b"], dtype=np.float64)
pairs = np.array([[16,18],[1,5],[14,19],[6,7],[2,3],[8,11],[12,13],[0,4],[15,17],[9,10]])
np.set_printoptions(precision=4, suppress=True, linewidth=150)
for name in W:
    v = np.asarray(W[name])
    print(name, v.shape, "min/max", v.min(), v.max(), "mean/std", v.mean(), v.std())
print("fc2 biases:", b)
print("fc2 row norms:", np.linalg.norm(A, axis=1))
print("fc2 row means:", A.mean(axis=1))
print("fc2 column mean quantiles:", np.quantile(A.mean(axis=0), [0,.1,.25,.5,.75,.9,1]))
print("fc2 entries quantiles:", np.quantile(A, [0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc1 row norms:", np.linalg.norm(F, axis=1))
print("fc1 biases:", c)
Ac = A - A.mean(axis=0)
cos = Ac @ Ac.T / np.outer(np.linalg.norm(Ac,axis=1), np.linalg.norm(Ac,axis=1))
print("Centered fc2 cosine matrix:\n", cos)
for i,(j,k) in enumerate(pairs):
    diff = (A[j]-A[k])/2
    avg = (A[j]+A[k])/2
    print("pair", i, (j,k), "cos", cos[j,k], "mean norm", np.linalg.norm(avg), "half-diff norm", np.linalg.norm(diff),
          "max norm", np.linalg.norm(np.maximum(A[j],A[k])), "L1 half-diff", np.abs(diff).sum())
