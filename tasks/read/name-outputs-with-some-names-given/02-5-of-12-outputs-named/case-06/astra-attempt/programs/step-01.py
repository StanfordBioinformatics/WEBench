# WHY: Inspect the supplied tensors and compare classifier weight geometry to the named units.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ["fc2_w","fc2_b","fc1_w","fc1_b","known_units","attn_q"]:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max/mean/std",a.min(),a.max(),a.mean(),a.std())
np.savez("/work/weights_copy.npz", **{k:np.asarray(v) for k,v in W.items()})
F=np.asarray(W["fc2_w"])
def cos(a):
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-30)
    return a@a.T
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("known",W["known_units"])
print("head biases",W["fc2_b"])
print("head row norms",np.linalg.norm(F,axis=1))
print("head cosine\n",cos(F))
print("centered head cosine\n",cos(F-F.mean(0)))
print("fc2 @ fc1 cosine\n",cos(F@W["fc1_w"]))
