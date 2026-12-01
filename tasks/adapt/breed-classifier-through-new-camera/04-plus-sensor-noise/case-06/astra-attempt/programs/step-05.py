# WHY: Estimate a compact signal prior from folded-BN filter scales using only weight tensors.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/original.npz")
w=D["conv1_w"].reshape(32,3,15)
yy,xx=np.meshgrid(np.arange(3)-1,np.arange(5)-2,indexing="ij")
pos=np.stack([yy.ravel(),xx.ravel()],1)
d2=((pos[:,None]-pos[None,:])**2).sum(-1)
lengths=np.array([.5,1.,2.,4.,8.,16.,32.])
directions=np.array([[1,1,1],[1,-1,0],[.5,.5,-1.]])
features=[]; bases=[]
for ci,v in enumerate(directions):
    proj=np.einsum("ocp,c->op",w,v)
    for ell in lengths:
        K=np.exp(-d2/(2*ell**2))
        features.append(np.einsum("op,pq,oq->o",proj,K,proj))
        bases.append((ci,ell))
F=np.array(features).T
coef,_=nnls(F,np.ones(32))
print("positive covariance components:")
for c,(ci,ell) in zip(coef,bases):
    if c>1e-7:
        print("direction",directions[ci],"length",ell,"coefficient",c)
C0=sum(c*np.outer(directions[ci],directions[ci]) for c,(ci,ell) in zip(coef,bases))
print("pixel covariance:\n",C0)
print("implied scale residual rms:",np.sqrt(np.mean((F@coef-1)**2)))
print("implied filter variances:",F@coef)
dc=D["conv1_w"].sum((2,3))
mean_beta=np.linalg.lstsq(np.column_stack([-dc,np.ones(32)]),D["conv1_b"],rcond=None)[0]
np.savez("/work/weight_prior.npz",directions=directions,lengths=lengths,
         coefficients=coef.reshape(3,-1),mean=mean_beta[:3],beta=mean_beta[3],
         pixel_covariance=C0)
