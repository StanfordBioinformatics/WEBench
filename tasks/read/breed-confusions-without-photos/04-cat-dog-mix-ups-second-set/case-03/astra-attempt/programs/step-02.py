# WHY: Inspect supplied weights and output-head geometry; this is weight-only analysis.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
A=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
print("fc2 biases:", b)
print("fc2 norms:", np.linalg.norm(A,axis=1))
print("fc2 cosine:\n", np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
