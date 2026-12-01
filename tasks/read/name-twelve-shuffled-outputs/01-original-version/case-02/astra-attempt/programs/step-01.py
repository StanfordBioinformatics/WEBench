# WHY: Inspect supplied arrays and class-head geometry for weight-only clues to the output permutation.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.asarray(W["fc2_w"])
print("names",np.argmax(W["names_onehot"],axis=1))
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(A,axis=1))
print("fc2 cosines\n",np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
