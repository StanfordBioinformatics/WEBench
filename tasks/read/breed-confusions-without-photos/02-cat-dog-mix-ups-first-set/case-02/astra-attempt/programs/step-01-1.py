# WHY: Inspect the supplied weights and output-head geometry using weight-only statistics.
import numpy as np, os
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())), "norm",float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2_b", W["fc2_b"])
print("fc2 row dot:\n", A@A.T)
print("fc2 row cos:\n", (A@A.T)/np.linalg.norm(A,axis=1)[:,None]/np.linalg.norm(A,axis=1)[None,:])
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
