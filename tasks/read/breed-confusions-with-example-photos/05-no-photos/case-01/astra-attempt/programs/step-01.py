# WHY: Inspect the supplied weights and head geometry without evaluating any input.
import numpy as np
print("Names:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
B=np.asarray(W["fc2_b"])
F=np.asarray(W["fc2_w"])
print("fc2 biases:", B)
print("fc2 norms:", np.linalg.norm(F,axis=1))
print("fc2 cosine:\n", np.round((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]),3))
print("fc1 biases:", np.round(W["fc1_b"],3))
