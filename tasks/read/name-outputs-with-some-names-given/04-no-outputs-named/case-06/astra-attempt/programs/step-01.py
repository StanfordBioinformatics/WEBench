# WHY: Inspect the supplied arrays and output-weight geometry without evaluating the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "mean/std", (float(a.mean()),float(a.std())))
A=np.asarray(W["fc2_w"])
C=A/np.linalg.norm(A,axis=1,keepdims=True)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("known_units:",W["known_units"])
print("fc2 cosine similarities:\n",C@C.T)
print("fc2 biases:",W["fc2_b"])
print("fc2 row norms:",np.linalg.norm(A,axis=1))
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
