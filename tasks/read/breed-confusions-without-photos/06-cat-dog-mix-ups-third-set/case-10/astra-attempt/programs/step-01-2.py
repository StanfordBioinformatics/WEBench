# WHY: Inspect the supplied weights and output-head geometry using weight-only statistics.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
A=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 bias",b)
print("fc2 row norms",np.linalg.norm(A,axis=1))
Ac=A-A.mean(axis=0)
print("fc2 centered cosine\n",Ac@Ac.T/np.outer(np.linalg.norm(Ac,axis=1),np.linalg.norm(Ac,axis=1)))
print("fc1 singular values",np.linalg.svd(W['fc1_w'],compute_uv=False)[::8])
np.savez('/work/weights.npz',**{k:np.asarray(W[k]) for k in W})
