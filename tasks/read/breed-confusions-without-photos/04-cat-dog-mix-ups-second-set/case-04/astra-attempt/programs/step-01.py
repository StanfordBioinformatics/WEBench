# WHY: Inspect supplied weight statistics and class-head geometry using weights only.
import numpy as np
print("Names:", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "range", (float(x.min()),float(x.max())),
          "mean/std", (float(x.mean()),float(x.std())))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=F-F.mean(axis=0)
print("fc2 biases:",b)
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 centered cosines:\n", C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print("fc2 row dot products:\n",F@F.T)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
