# WHY: Inspect supplied weight shapes, scales, and output-row geometry without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = list(W.keys())
print(names)
for name in names:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in names})
breeds = ["Abyssinian","Bombay","British Shorthair","Egyptian Mau","Maine Coon","Persian",
          "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle",
          "English Cocker Spaniel","English Setter","Havanese","Keeshond","Leonberger",
          "Miniature Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire Terrier"]
v = np.asarray(W["fc2_w"],dtype=float)
b = np.asarray(W["fc2_b"],dtype=float)
vc = v-v.mean(axis=0)
cs = vc@vc.T/np.outer(np.linalg.norm(vc,axis=1), np.linalg.norm(vc,axis=1))
print("\nOutput rows: bias, norm, centered norm, 5 cosine-nearest breeds")
for i, n in enumerate(breeds):
    inds=np.argsort(-cs[i])[1:6]
    print(i,n,round(b[i],4),round(np.linalg.norm(v[i]),4),round(np.linalg.norm(vc[i]),4),
          [(breeds[j],round(cs[i,j],3)) for j in inds])
print("fc2 centered singular values",np.linalg.svd(vc,compute_uv=False))
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False))
