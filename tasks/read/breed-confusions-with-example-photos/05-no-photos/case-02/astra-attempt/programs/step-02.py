# WHY: Inspect weights and output-head geometry using only parameter arrays.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",np.round([a.min(),a.max()],4),"mean/std",np.round([a.mean(),a.std()],5))
v=np.asarray(W["fc2_w"],dtype=float)
vc=v-v.mean(0)
print("fc2 bias",np.round(W["fc2_b"],4))
print("centered row norms",np.round(np.linalg.norm(vc,axis=1),4))
print("centered head cosine")
print(np.round(vc@vc.T/np.outer(np.linalg.norm(vc,axis=1),np.linalg.norm(vc,axis=1)),3))
print("fc1 bias",np.round(W["fc1_b"],3))
np.savez("/work/weight_analysis.npz",head_centered=vc)
