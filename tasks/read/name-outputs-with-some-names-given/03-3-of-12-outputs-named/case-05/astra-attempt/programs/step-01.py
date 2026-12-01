# WHY: Inspect the supplied arrays and compare output-head weights without evaluating the network.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W['fc2_w'])
B=np.asarray(W['fc2_b'])
F0=F-F.mean(axis=0)
C=F0@F0.T/np.outer(np.linalg.norm(F0,axis=1),np.linalg.norm(F0,axis=1))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("known",W["known_units"])
print("fc2 biases",B)
print("fc2 norms",np.linalg.norm(F,axis=1))
print("fc2 centered cosine\n",C)
print("fc1 active row norms",np.linalg.norm(W["fc1_w"],axis=1))
np.savez("/work/weights_copy.npz",**{k:np.asarray(W[k]) for k in W})
