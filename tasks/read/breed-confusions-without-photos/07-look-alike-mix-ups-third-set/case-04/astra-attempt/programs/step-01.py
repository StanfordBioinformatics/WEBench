# WHY: Inspect the supplied arrays and class-head geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
v=np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row norms",np.linalg.norm(v,axis=1))
vc=v-v.mean(axis=0)
co=vc@vc.T
co/=np.sqrt(np.outer(np.diag(co),np.diag(co)))
print("centered class cosine\n",np.round(co,3))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
