# WHY: Inspect weight-only statistics and output-head geometry to guide an analytic new-class construction.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/supplied_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
C = A - A.mean(axis=0)
norm = np.linalg.norm(C, axis=1)
cos = C @ C.T / np.outer(norm,norm)
names = ["Bengal","Birman","Bombay","British Shorthair","Egyptian Mau","Ragdoll",
         "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle",
         "English Cocker Spaniel","English Setter","Havanese","Keeshond","Leonberger",
         "Miniature Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire Terrier"]
for i in range(20):
    ix = np.argsort(cos[i])[::-1]
    print(i, names[i], "bias", round(b[i],4), "norm",round(norm[i],4),
          "neighbors", [(int(j), names[j], round(cos[i,j],3)) for j in ix if j!=i][:5])
print("head singular values:", np.linalg.svd(C, compute_uv=False))
print("fc1 bias:", np.round(W["fc1_b"],3))
