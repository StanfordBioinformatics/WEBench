# WHY: Examine weight-only statistics for possible structural evidence about output relationships.
import numpy as np
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
A=np.asarray(W["fc2_w"])
print("fc2 biases",np.asarray(W["fc2_b"]))
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 row cosines")
print(np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weight_copy.npz",**{k:np.asarray(W[k]) for k in W})
