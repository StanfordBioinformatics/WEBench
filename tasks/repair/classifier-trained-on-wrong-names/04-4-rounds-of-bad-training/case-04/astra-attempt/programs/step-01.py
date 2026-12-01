# WHY: Inspect supplied weight statistics and class relationships using weights only.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "norm",np.linalg.norm(a),"mean",a.mean(),"std",a.std(),"range",a.min(),a.max())
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases",c)
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 row means",B.mean(axis=1))
print("fc2 row correlations\n",np.corrcoef(B))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabel\n",W["mislabel_matrix"])
np.savez("/work/supplied.npz",**{k:np.asarray(W[k]) for k in W})
