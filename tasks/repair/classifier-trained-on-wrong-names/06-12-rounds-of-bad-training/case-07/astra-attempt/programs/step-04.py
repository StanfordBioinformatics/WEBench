# WHY: Analyze candidate drift directions through weight-space projections and singular spectra only.
import numpy as np
from scipy.linalg import svd
z=np.load("/work/original.npz")
A=np.column_stack([z["fc1_w"],z["fc1_b"]]); B=np.column_stack([z["fc2_w"],z["fc2_b"]])
S=np.array([1,2,3,4,5,6,7,8,11]); T=np.array([0,9,10])
Bc=B.copy(); Bc[S]-=B[S].mean(0); Bc[T]-=B[T].mean(0)
m=B[T,:128].mean(0)
X=Bc[:,:128]
P=np.linalg.pinv(X)@X
q=(np.eye(128)-P)@m
for name,d in [("sinkmean",m),("sinkmean_classorthogonal",q)]:
    v=d@A/(d@d)
    print(name,"norm",np.linalg.norm(d),"drift norm",np.linalg.norm(np.outer(d,v)))
    print("right factor percentiles",np.round(np.percentile(v[:128],[0,10,25,50,75,90,100]),3),"bias factor",v[-1])
    print("right factor mean cos",np.sum(v[:128])/np.linalg.norm(v[:128])/np.sqrt(128),
          "positive fraction",np.mean(v[:128]>0))
    print("row sums after full drift removal:",np.round(np.percentile((A-np.outer(d,v))[:,:128].sum(1),[0,10,25,50,75,90,100]),3))
    print("correlation right factor with conv6 bias, conv6 norm, conv6 sum, attn",
          np.round(np.corrcoef(np.array([v[:128],z["conv6_b"],np.linalg.norm(z["conv6_w"].reshape(128,-1),axis=1),
                                        z["conv6_w"].sum((1,2,3)),z["attn_q"]]))[0,1:],3))
    for strength in [0,.25,.5,.75,1]:
        Ar=A-strength*np.outer(d,v)
        print("strength",strength,"top incoming singulars",np.round(svd(Ar,compute_uv=False)[:12],3),
              "class weight-product change",np.linalg.norm(X@(Ar-A)))
print("sinkmean vs classorthogonal cosine", np.dot(m,q)/np.linalg.norm(m)/np.linalg.norm(q))
print("source-within-group contrast spectra")
for g in [[0,1,3,11],[9,4,5,7],[10,2,6,8]]:
    D=B[g[1:]]-B[g[1:]].mean(0)
    E=Bc[g]-Bc[g].mean(0)
    print(g,"source",np.round(svd(D,compute_uv=False),3),"all",np.round(svd(E,compute_uv=False),3))
print("augmented head bias correlations to row sums")
print("fc1",np.corrcoef(A[:,-1],A[:,:128].sum(1))[0,1])
print("fc2",np.corrcoef(B[:,-1],B[:,:128].sum(1))[0,1])
# Bias and weight contribution to common class suppression are measured separately.
print("mean suppressed/sink bias",B[S,-1].mean(),B[T,-1].mean())
np.savez("/work/geometry.npz", A=A,B=B,Bc=Bc,sinkmean=m,orthogonal_sinkmean=q)
