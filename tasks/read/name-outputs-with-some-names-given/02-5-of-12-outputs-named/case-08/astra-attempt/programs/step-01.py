# WHY: Inspect the supplied arrays and compare output-head weight directions without running the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
F=np.asarray(W["fc2_w"])
C=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("known_units:",W["known_units"])
print("fc2 row norms:",np.linalg.norm(F,axis=1))
print("fc2 biases:",W["fc2_b"])
print("fc2 cosine:\n",C)
for k in W:
    a=np.asarray(W[k])
    if k not in ["names_onehot","known_units"]:
        print(k, "min/max/mean/std",a.min(),a.max(),a.mean(),a.std())
np.savez("/work/weight_head_analysis.npz",cosine=C)
