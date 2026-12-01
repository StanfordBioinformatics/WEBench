# WHY: Inspect supplied weight statistics and output-head geometry without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
a = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias:", b)
print("fc2 row norms:", np.linalg.norm(a,axis=1))
ac = a-a.mean(axis=0)
cor = ac@ac.T / np.outer(np.linalg.norm(ac,axis=1),np.linalg.norm(ac,axis=1))
names = ["Abyssinian","Birman","Bombay","Egyptian Mau","Ragdoll","Russian Blue","American Bulldog","American Pit Bull Terrier","Boxer","Havanese","Japanese Chin","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pomeranian","Pug","Samoyed","Staffordshire Bull Terrier","Yorkshire Terrier"]
for i,n in enumerate(names):
    ids = np.argsort(-cor[i])
    print(i,n,[(names[j],round(float(cor[i,j]),3)) for j in ids if j!=i][:6])
print("head singular values:", np.linalg.svd(ac,compute_uv=False))
print("fc1 bias:", np.asarray(W["fc1_b"]))
