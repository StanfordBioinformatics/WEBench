# WHY: Inspect head weights and the supplied relabelling map using weight-only statistics.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W.keys()})
print("fc1 norm/bias",np.linalg.norm(A),np.linalg.norm(a),a.min(),a.max())
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 biases",b)
print("fc2 row means",B.mean(axis=1))
print("fc2 row correlations\n",np.corrcoef(B))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc1 column means range",np.percentile(A.mean(axis=0),[0,10,25,50,75,90,100]))
print("fc1 row means range",np.percentile(A.mean(axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases",a)
print("mislabel_matrix\n",W["mislabel_matrix"])
