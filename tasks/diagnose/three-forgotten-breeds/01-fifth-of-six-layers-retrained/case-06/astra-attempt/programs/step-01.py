# WHY: Inspect supplied weights and class-head statistics without running the network.
import numpy as np, os
print("keys", list(W.keys()))
for k,v in W.items():
    a=np.asarray(v)
    print(k, a.shape, "min/max", np.round([a.min(),a.max()],5),
          "mean/std",np.round([a.mean(),a.std()],6),
          "norm",round(float(np.linalg.norm(a)),5))
np.savez("/work/weights.npz", **W)
fc=np.asarray(W["fc2_w"])
print("fc2 row norms", np.round(np.linalg.norm(fc,axis=1),4))
print("fc2 row sums", np.round(fc.sum(1),4))
print("fc2 bias", np.round(W["fc2_b"],4))
print("files",os.listdir("/work"))
