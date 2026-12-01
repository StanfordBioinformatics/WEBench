# WHY: Inspect the supplied arrays and compare classifier rows using only weights.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", [(k, np.shape(v)) for k,v in W.items()])
F = np.asarray(W["fc2_w"])
B = np.asarray(W["fc2_b"])
K = np.asarray(W["known_units"]).astype(int)
print("Known units:", K)
print("Output biases:", np.round(B, 4))
print("Output row norms:", np.round(np.linalg.norm(F, axis=1), 4))
for title, A in [
    ("fc2 cosine", F),
    ("fc2 centered cosine", F-F.mean(axis=0)),
    ("fc2 @ fc1 cosine", F @ np.asarray(W["fc1_w"]))
]:
    C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
    print(title)
    print(np.round(C,3))
print("Tensor summaries:")
for k,v in W.items():
    a=np.asarray(v)
    print(k, "min/max/mean/std",*[round(float(x),5) for x in (a.min(),a.max(),a.mean(),a.std())])
