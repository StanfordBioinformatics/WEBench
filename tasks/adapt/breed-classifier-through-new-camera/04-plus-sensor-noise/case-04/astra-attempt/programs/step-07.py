# WHY: Refine a weight-only covariance metric using exact padding masks and fixed positive color/spatial bases.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source_arrays.npz")
W1=D["conv1_w"].reshape(32,45)
def masks(size, offsets):
    return ((np.arange(0,size,2)[:,None]+np.array(offsets)[None,:]>=0)&
            (np.arange(0,size,2)[:,None]+np.array(offsets)[None,:]<size)).astype(float)
mh=masks(64,[-1,0,1]); mw=masks(64,[-2,-1,0,1,2])
mask=np.kron(mh.mean(0),mw.mean(0))
mask_outer=np.kron(mh.T@mh/32,mw.T@mw/32)
dc=(D["conv1_w"]*mask.reshape(1,1,3,5)).sum((2,3))
coef=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),D["conv1_b"],rcond=None)[0]
mu=coef[:3]; beta=coef[3]
m2h=masks(32,[-2,-1,0,1,2]).mean(0)
m2w=masks(32,[-1,0,1]).mean(0)
S2=(D["conv2_w"]*np.outer(m2h,m2w)[None,None]).sum((2,3))
v=-S2.sum(1)
coef2=np.linalg.lstsq(np.column_stack([v,np.ones(64)]),D["conv2_b"],rcond=None)[0]
normalization_scale=np.sqrt(2*np.pi)*(coef2[0]-beta/2)
print("Padding-aware inferred RGB centre:",.5+.25*mu)
print("Common first-layer bias residual:",beta)
print("Layer-2 scalar bias relation:",coef2)
print("Heuristic normalization scale:",normalization_scale)

coords=np.array([(h,j) for h in range(3) for j in range(5)])
r2=np.sum((coords[:,None]-coords[None,:])**2,axis=-1)
scales=np.array([0.,.6,1.3,2.7,6.,1000.])
vectors=np.array([[1.,1.,1.], [1.,0.,-1.], [1.,-2.,1.]])
vectors[1]/=np.sqrt(2); vectors[2]/=np.sqrt(6)
colors=np.einsum("ki,kj->kij",vectors,vectors)
basis=[]
for color in colors:
    for s in scales:
        T=np.eye(15) if s==0 else np.exp(-r2/(2*s*s))
        basis.append(np.kron(color,T*mask_outer))
Q=np.array([np.einsum("oi,ij,oj->o",W1,B,W1) for B in basis]).T
boundary_mean_cov=np.kron(np.outer(mu,mu),mask_outer-np.outer(mask,mask))
mean_norm=np.einsum("oi,ij,oj->o",W1,boundary_mean_cov,W1)
target=np.full(32,normalization_scale**2)-mean_norm
cc,res=nnls(Q,target)
print("Metric coefficients by color mode and spatial scale:")
print(scales)
print(cc.reshape(3,-1))
print("Relative metric residual:",res/np.linalg.norm(target))
Cpixel=sum(cc[k*len(scales)+s]*colors[k] for k in range(3) for s in range(len(scales)))
print("Pixel color covariance:\n",Cpixel)
print("Pixel standard deviation in [0,1]:",np.sqrt(Cpixel.diagonal())/4)
np.savez("/work/metric_refined.npz",mean=mu,beta=beta,scale=normalization_scale,
         scales=scales,colors=colors,coefficients=cc.reshape(3,-1),
         mask=mask,mask_outer=mask_outer,pixel_cov=Cpixel)
