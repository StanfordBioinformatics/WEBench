# WHY: Remove low-rank head/trunk-aligned weight components and inspect the remaining output-weight offsets.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
K=np.asarray(W["conv6_w"]).reshape(128,-1)
K=K/np.linalg.norm(K,axis=1,keepdims=True)
E,U=np.linalg.eigh(K@K.T)
U=U[:,::-1]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in [4,6,8,10,12,16,24,32]:
    Z=A@U[:,:k]
    L=np.linalg.svd(Z,full_matrices=False)[0]
    v=np.ones(128)-L@(L.T@np.ones(128))
    v=v*128/(v@np.ones(128))
    R=F-F@L@L.T
    print("rank",k,"residual mean",R.mean(axis=1))
    print(" normalized shift direction",F@v/128)
    print(" residual std",R.std(axis=1))
# Alternative: head SVD after centering its input-column direction.
Ac=A-A.mean(axis=1,keepdims=True)
L,S,V=np.linalg.svd(Ac,full_matrices=False)
for k in [4,6,8,10,12]:
    v=np.ones(128)-L[:,:k]@(L[:,:k].T@np.ones(128))
    v=v*128/(v@np.ones(128))
    print("centered head rank",k,"shift direction",F@v/128)
