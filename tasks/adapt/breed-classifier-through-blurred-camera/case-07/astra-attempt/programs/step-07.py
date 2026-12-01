# WHY: Construct a spatial-sum- and operator-norm-preserving first-layer
# inverse, then compute regularized weight-only second-layer corrections.
import sys, numpy as np
from scipy.linalg import solve
sys.path.insert(0,"/work")
from kernel_design import *
z=np.load("/work/source_weights.npz")
B=blur_matrix(64,z["cam_blur"])
R,T,Q=first_matrices(B,np.eye(64))
old=z["conv1_w"].reshape(32,3,15)
F=sum_preserving_solve(R,T)
projected=np.einsum("ab,icb->ica",F,old)
u=np.ones(15)
r=solve(R,u,assume_a="sym"); r/=r.sum()
dc=old.sum(axis=-1,keepdims=True)*r[None,None,:]
ac=projected-dc
Ccol=.8*np.ones((3,3))+.2*np.eye(3)
def dot(a,M,b):
    return np.einsum("icu,cd,uv,idv->i",a,Ccol,M,b)
eold=dot(old,Q,old)
scale=np.sqrt(np.maximum(0,eold-dot(dc,R,dc))/dot(ac,R,ac))
new=dc+scale[:,None,None]*ac
print("First normalization scales:",np.round(scale,3))
print("First total norm ratio:",np.linalg.norm(new)/np.linalg.norm(old))
print("First max coefficient:",np.abs(new).max())
print("Spatial sum error:",np.max(np.abs(new.sum(-1)-old.sum(-1))))
print("Metric norm relative error:",np.max(np.abs(dot(new,R,new)/eold-1)))
print("First per-filter operator cosines:",
      np.round(dot(new,T,old)/eold,3))
RR,TT,QQ=path_grams(B,new.reshape(32,3,3,5),z["conv1_w"])
w2=z["conv2_w"].reshape(64,32,15)
energy=kernel_energy(w2,QQ)
saved={"conv1_w":new.reshape(32,3,3,5)}
for ridge in (0.,.1,.25,.5,1.):
    Fs=np.stack([sum_preserving_solve(rr+ridge*qq,tt+ridge*qq)
                 for rr,tt,qq in zip(RR,TT,QQ)])
    v=np.einsum("iab,oib->oia",Fs,w2)
    err=kernel_energy(v,RR)-2*np.einsum("oiu,iuv,oiv->",v,TT,w2)+energy
    change=kernel_energy(v-w2,QQ)/energy
    print("ridge",ridge,"composite error",np.sqrt(max(0,err)/energy),
          "second norm ratio",np.linalg.norm(v)/np.linalg.norm(w2),
          "source-metric change",np.sqrt(max(0,change)))
    saved[f"conv2_w_{ridge}"]=v.reshape(64,32,5,3)
np.savez("/work/norm_preserving_operator_designs.npz",**saved)
