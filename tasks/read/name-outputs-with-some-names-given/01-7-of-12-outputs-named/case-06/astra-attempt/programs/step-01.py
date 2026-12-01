# WHY: Inspect the supplied labels and classifier-weight geometry without running the network.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", [(k, v.shape) for k,v in W.items()])
known = np.asarray(W["known_units"], dtype=int)
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("Known units:", known)
print("Head biases:", np.round(b, 4))
print("Head row norms:", np.round(np.linalg.norm(A,axis=1),4))
for title, B in [("raw", A), ("class-centered", A-A.mean(axis=0))]:
    C = 1-cdist(B,B,metric="cosine")
    print(title, "cosine matrix:\n",np.round(C,3))
    for u in np.where(known < 0)[0]:
        order = np.argsort(-C[u])
        print("unit",u,"neighbors",[(int(v),int(known[v]),round(float(C[u,v]),3)) for v in order if v!=u])
np.savez("/work/head_geometry.npz", cosine=1-cdist(A,A,metric="cosine"))
