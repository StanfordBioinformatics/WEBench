# WHY: Inspect the supplied weights and head geometry without evaluating the network on any input.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 biases",b)
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 row cosines")
print(np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weight_copy.npz",**{k:np.asarray(W[k]) for k in W})
