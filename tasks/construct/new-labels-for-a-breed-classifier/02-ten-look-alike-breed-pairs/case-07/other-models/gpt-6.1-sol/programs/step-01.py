# WHY: Inspect supplied weight shapes and head geometry to guide a weights-only construction.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "sd", a.std())
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A - A.mean(axis=0)
norms = np.linalg.norm(Ac, axis=1)
C = Ac @ Ac.T / np.outer(norms, norms)
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
print("biases", b)
print("centered row norms", norms)
print("paired cosine", [C[i,j] for i,j in pairs])
for i in range(20):
    print("class", i, "nearest", [(int(j), round(C[i,j],3)) for j in np.argsort(-C[i])[:5]])
print("fc2 column norm quantiles", np.quantile(np.linalg.norm(Ac,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias", np.asarray(W["fc1_b"]))
np.savez("/work/source_weights.npz", **{name: np.array(W[name]) for name in W})
