# WHY: Inspect the supplied arrays and output-row geometry using weights only.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("arrays", [(k, np.shape(v)) for k,v in W.items()])
F=np.asarray(W["fc2_w"])
print("known_units", W["known_units"])
print("breed codes", np.argmax(W["names_onehot"],axis=1))
for k in W:
    a=np.asarray(W[k])
    if k not in ["names_onehot","known_units"]:
        print(k, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()),
              "norm", np.linalg.norm(a))
print("fc2 bias", W["fc2_b"])
print("fc2 norms", np.linalg.norm(F,axis=1))
Fc=F-F.mean(axis=0)
C=Fc@Fc.T/np.outer(np.linalg.norm(Fc,axis=1),np.linalg.norm(Fc,axis=1))
print("centered fc2 cosine\n", np.round(C,3))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
