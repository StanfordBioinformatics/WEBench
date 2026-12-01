# WHY: Inspect supplied arrays and weight-only similarities to the three named anchors.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", [(k, np.shape(v)) for k,v in W.items()])
A = np.asarray(W["fc2_w"], dtype=float)
b = np.asarray(W["fc2_b"], dtype=float)
known = np.asarray(W["known_units"], dtype=int)
print("Known:", known)
print("Names:", np.argmax(W["names_onehot"], axis=1))
for k in W:
    x = np.asarray(W[k])
    if k not in ("names_onehot","known_units"):
        print(k, "min/max/mean/std:", *(round(float(v),5) for v in (x.min(),x.max(),x.mean(),x.std())))
C=A-A.mean(axis=0)
sim=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 bias:",b)
print("fc2 row norms:",np.linalg.norm(A,axis=1))
print("centered row cosine:\n",sim)
print("row distances:\n",squareform(pdist(A)))
np.savez("/work/geometry.npz", head_cosine=sim)
