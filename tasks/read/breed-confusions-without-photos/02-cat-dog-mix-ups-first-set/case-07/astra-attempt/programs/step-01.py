# WHY: Inspect the supplied weights and compare classifier directions; no network is run.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()))
F = np.asarray(W["fc2_w"])
Fc = F-F.mean(axis=0,keepdims=True)
cos = Fc@Fc.T / np.sqrt(np.outer(np.sum(Fc**2,axis=1),np.sum(Fc**2,axis=1)))
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("fc2 bias",W["fc2_b"])
print("fc2 centered cos\n",cos)
print("fc2 uncentered gram\n",F@F.T)
print("fc1 bias",W["fc1_b"])
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
