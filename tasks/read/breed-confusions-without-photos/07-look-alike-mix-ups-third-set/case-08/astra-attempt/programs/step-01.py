# WHY: Inspect supplied weight statistics and head geometry without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
norm=np.linalg.norm(F,axis=1)
print("head row norms",norm)
print("head cosine\n",np.round(F@F.T/(norm[:,None]*norm[None,:]),3))
print("head biases",W["fc2_b"])
print("fc1 biases",np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/weight_summary.npz",head_cos=F@F.T/(norm[:,None]*norm[None,:]))
