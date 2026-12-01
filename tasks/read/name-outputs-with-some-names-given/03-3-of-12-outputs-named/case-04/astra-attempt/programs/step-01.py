# WHY: Inspect supplied arrays and classifier-weight geometry without running the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", [(k, W[k].shape) for k in W])
for k in W:
    a=np.asarray(W[k])
    print(k, "min/max", float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
v=np.asarray(W["fc2_w"])
c=np.corrcoef(v)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Known:",W["known_units"])
print("Head biases",W["fc2_b"])
print("Head row norms",np.linalg.norm(v,axis=1))
print("Head row correlations\n",c)
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
