# WHY: Inspect supplied weights and output-head geometry without evaluating the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("arrays", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()), "mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
C=F-F.mean(axis=0)
corr=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("head cosine (rows centered across units):\n",corr)
print("head biases",W["fc2_b"])
print("head norms",np.linalg.norm(F,axis=1))
print("known",W["known_units"])
np.savez("/work/static_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
