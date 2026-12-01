# WHY: Inspect supplied weight arrays and output-row similarities using weights only.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"range",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
cos=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2 cosine\n",cos)
print("known",W["known_units"])
print("fc2 bias",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(F,axis=1))
np.savez("/work/weight_stats.npz",fc2_cos=cos)
