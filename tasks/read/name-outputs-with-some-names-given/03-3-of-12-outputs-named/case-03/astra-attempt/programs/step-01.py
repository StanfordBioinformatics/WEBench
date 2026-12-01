# WHY: Inspect supplied arrays and compare output-row geometry using weights only.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
F = np.asarray(W["fc2_w"])
B = np.asarray(W["fc2_b"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("Known:", W["known_units"])
print("fc2 biases:", B)
print("fc2 row norms:", np.linalg.norm(F,axis=1))
def cos(A):
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    return A@A.T
print("fc2 cosine:\n", cos(F))
D=F@W["fc1_w"]
print("fc2@fc1 cosine:\n",cos(D))
np.savez("/work/weight_summary.npz", fc2=F, directions=D)
