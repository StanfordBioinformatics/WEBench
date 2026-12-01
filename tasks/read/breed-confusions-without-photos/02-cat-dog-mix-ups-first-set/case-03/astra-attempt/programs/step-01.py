# WHY: Inspect the supplied arrays and output-head geometry without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),
          "norm",float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias",b)
print("head cosine", (A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("head centered cosine")
Ac=A-A.mean(0)
print((Ac@Ac.T)/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1)))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
