# WHY: Inspect supplied tensor statistics and singular spectra, using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean",round(float(a.mean()),5),"std",round(float(a.std()),5),
          "min/max",round(float(a.min()),4),round(float(a.max()),4),
          "norm",round(float(np.linalg.norm(a)),4))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
for k in ['conv3_w','conv4_w','conv5_w','conv6_w','fc1_w','fc2_w']:
    a=np.asarray(W[k]).reshape(W[k].shape[0],-1)
    s=np.linalg.svd(a,compute_uv=False)
    print(k,"singular values",np.round(s[:20],3),"tail",np.round(s[-5:],3))
print("fc2 biases",W['fc2_b'])
