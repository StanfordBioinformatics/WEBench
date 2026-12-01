# WHY: Cluster convolution weight rows and compare them with head parameter directions, without evaluating inputs.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
np.set_printoptions(precision=3,suppress=True,linewidth=200)
# Spherical clustering of fixed convolution weight vectors.
X=C/np.linalg.norm(C,axis=1,keepdims=True)
rng=np.random.default_rng(817)
best=None
for restart in range(32):
    inds=[int(rng.integers(128))]
    for k in range(1,12):
        dist=np.maximum(0,1-(X@X[inds].T).max(1))
        dist[inds]=0
        inds.append(int(rng.choice(128,p=dist/dist.sum())))
    cent=X[inds].copy()
    for it in range(100):
        lab=np.argmax(X@cent.T,axis=1)
        old=cent.copy()
        for k in range(12):
            if np.any(lab==k): cent[k]=X[lab==k].mean(0)
            else: cent[k]=X[np.argmin((X@cent.T).max(1))]
        cent/=np.linalg.norm(cent,axis=1,keepdims=True)
        if np.max(np.abs(cent-old))<1e-9: break
    score=np.sum(np.max(X@cent.T,axis=1))
    if best is None or score>best[0]: best=(score,lab,cent)
score,lab,cent=best
print("cluster weight cosine mean",score/128)
print("cluster sizes",np.bincount(lab,minlength=12))
print("cluster center cosine:\n",cent@cent.T)
# Class direction scores are products/comparisons of weight tensors.
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10])
Bc=B[:,:128].copy()
coef=((Bc[P]@q).mean()-Bc[M]@q)/(q@q)
Bc[M]+=coef[:,None]*q
T=Bc@A[:,:128]
T-=T.mean(0)
for name,Ts in [("raw",B[:,:128]@A[:,:128]),("debiased",T)]:
    Z=np.column_stack([Ts[:,lab==k].mean(1) for k in range(12)])
    Z-=Z.mean(0)
    Z/=np.linalg.norm(Z,axis=1,keepdims=True)
    rr,cc=linear_sum_assignment(-Z)
    print(name,"cluster association by breed",cc)
    print(name,"association matrix\n",Z[:,cc])
np.savez("/work/trunk_clusters.npz",labels=lab,centers=cent)
