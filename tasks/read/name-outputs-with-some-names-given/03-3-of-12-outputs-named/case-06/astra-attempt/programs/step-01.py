# WHY: Inspect supplied arrays and compare output-unit weights using only weight products and norms.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", [(k, np.shape(v)) for k,v in W.items()])
A = np.array(W["fc2_w"])
b = np.array(W["fc2_b"])
print("known_units:", W["known_units"])
print("fc2 biases:", np.round(b,4))
print("fc2 row norms:", np.round(np.linalg.norm(A,axis=1),4))
C = A-A.mean(axis=0)
C = C/np.linalg.norm(C,axis=1,keepdims=True)
print("Centered fc2 cosine similarities:")
print(np.round(C@C.T,3))
for k in W:
    a=np.asarray(W[k])
    if k not in ("known_units","names_onehot"):
        print(k, "min/max/mean/std", np.round([a.min(),a.max(),a.mean(),a.std()],5))
np.savez("/work/weights_copy.npz",**{k:np.asarray(v) for k,v in W.items()})
