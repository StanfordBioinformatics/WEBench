# WHY: Inspect supplied weight shapes, scales, and breed-head similarities without running the network.
import numpy as np
from pathlib import Path
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()), "norm",float(np.linalg.norm(a)))
names=["Abyssinian","Birman","Bombay","British Shorthair","Egyptian Mau","Ragdoll","American Bulldog","American Pit Bull Terrier","Beagle","English Cocker Spaniel","English Setter","German Shorthaired Pointer","Havanese","Japanese Chin","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pug","Samoyed"]
v=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
vc=v-v.mean(axis=0)
norm=np.linalg.norm(vc,axis=1)
cs=vc@vc.T/np.outer(norm,norm)
for i,n in enumerate(names):
    near=np.argsort(-cs[i])[1:6]
    print(i,n,"bias",round(float(b[i]),4),"norm",round(float(np.linalg.norm(v[i])),4),"centered norm",round(float(norm[i]),4),"near",[(int(j),names[j],round(float(cs[i,j]),3)) for j in near])
print("fc2 singular values",np.linalg.svd(vc,compute_uv=False))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied_weights.npz",**{k:np.array(W[k]) for k in W})
