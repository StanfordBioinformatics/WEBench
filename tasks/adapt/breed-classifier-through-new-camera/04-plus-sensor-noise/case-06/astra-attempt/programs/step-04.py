# WHY: Examine folded-BN weight relations and spatial structure; no inputs or network activations are computed.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/original.npz")
w=D["conv1_w"]; b=D["conv1_b"]
dc=w.sum((2,3))
M=np.column_stack([-dc,np.ones(32)])
coef=np.linalg.lstsq(M,b,rcond=None)[0]
res=b-M@coef
print("folded-bias relation: standardized RGB mean, shared beta:",coef)
print("bias residual rms:",np.sqrt(np.mean(res**2)),"bias rms:",np.sqrt(np.mean(b**2)))
print("per-filter weight norm:",np.linalg.norm(w.reshape(32,-1),axis=1))
for i in (0,1,2,3,4,5):
    print("filter",i,"luminance kernel:\n",w[i].sum(0))
# Spectral weight energies under several analytic stationary kernel metrics.
yy,xx=np.meshgrid(np.arange(3)-1,np.arange(5)-2,indexing="ij")
pos=np.stack([yy.ravel(),xx.ravel()],axis=1)
dist2=((pos[:,None]-pos[None,:])**2).sum(-1)
rgb_corr=.85*np.ones((3,3))+.15*np.eye(3)
features=[]
for ell in (0.,.5,1.,2.,4.,8.,16.,1e6):
    spatial=np.eye(15) if ell==0 else np.exp(-dist2/(2*ell**2))
    C=np.kron(rgb_corr,spatial)
    energy=np.einsum("ij,jk,ik->i",w.reshape(32,45),C,w.reshape(32,45))
    features.append(energy)
    print("metric length",ell,"energy median",np.median(energy),
          "energy range",(energy.min(),energy.max()))
F=np.array(features).T
coeff,_=nnls(F,np.ones(32))
print("nonnegative folded-scale prior coefficients:",coeff)
print("implied variance",coeff.sum(),
      "scale residual rms",np.sqrt(np.mean((F@coeff-1)**2)))
print("implied per-filter variances:",F@coeff)
