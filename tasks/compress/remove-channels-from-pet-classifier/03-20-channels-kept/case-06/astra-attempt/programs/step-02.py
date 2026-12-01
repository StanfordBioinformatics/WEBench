# WHY: Measure joint weight structure and BN constants without evaluating any network.
import numpy as np
from scipy.linalg import svdvals
D=np.load("/work/source_weights.npz")
s=D["bn6_gamma"].astype(float)/np.sqrt(D["bn6_var"].astype(float)+1e-5)
V=s[:,None]*D["conv6_w"].reshape(128,-1)
F=D["fc1_w"].astype(float)
n=np.linalg.norm(V,axis=1)
U=V/n[:,None]
A=F*n[None,:]
G=U@U.T
H=A.T@A
ix=np.triu_indices(128,1)
print("conv6/fc1 Gram alignment",np.corrcoef(G[ix],H[ix])[0,1])
print("nearest positive cosine",np.quantile((G-2*np.eye(128)).max(1),[0,.25,.5,.75,1]))
print("most negative cosine",np.quantile((G+2*np.eye(128)).min(1),[0,.25,.5,.75,1]))
for name,mat in [("F V",F@V),("F sum_vertical(V)",F@(s[:,None,None]*D["conv6_w"].reshape(128,128,7)).sum(2)),("F",F)]:
    sig=svdvals(mat)
    print(name, "sv first 30",np.round(sig[:30],3), "energy 10/20",np.cumsum(sig**2)[[9,19]]/sum(sig**2))
for p in [0,1,2,3,4,5,6]:
    val=np.sum(H*(G**p))
    print("degree",p, "contracted squared norm",val)
print("FC1 row sums",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("FC1 col sums",np.quantile(F.sum(0),[0,.1,.25,.5,.75,.9,1]))
for l in [5,6]:
    for q in ["gamma","beta","mean","var"]:
        v=D[f"bn{l}_{q}"]
        print(f"bn{l}_{q}",np.quantile(v,[0,.25,.5,.75,1]))
# Store folded layer for later, exact BN fusion.
b=s*(D["conv6_b"]-D["bn6_mean"])+D["bn6_beta"]
np.savez("/work/folded.npz", V=V,b=b,F=F,fb=D["fc1_b"],scale=s)
