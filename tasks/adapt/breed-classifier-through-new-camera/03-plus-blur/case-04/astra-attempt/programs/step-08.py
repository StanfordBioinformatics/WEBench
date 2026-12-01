# WHY: Estimate a camera-expansion center from folded weight/bias relationships and
# compare stationary covariance priors via first-layer weight normalization.
import numpy as np
from scipy.optimize import nnls
z=np.load("/work/original.npz")
K=z["conv1_w"].reshape(32,3,15)
S=K.sum(2); b=z["conv1_b"]
A=np.column_stack([-S,np.ones(32)])
theta=np.linalg.lstsq(A,b,rcond=None)[0]
res=b-A@theta
print("centering coefficients [RGB standardized mean, common offset]",theta)
print("photo-space center",(theta[:3]+2)/4)
print("bias residual rms",np.sqrt(np.mean(res**2)),"bias std",b.std())
print("residuals",np.round(res,4))
# Construct unpadded patch covariances from radial Gaussian scale mixtures.
pos=np.array([(h,w) for h in (-1,0,1) for w in (-2,-1,0,1,2)])
dist2=((pos[:,None,:]-pos[None,:,:])**2).sum(2)
scales=np.geomspace(.35,32,64)
for exponent in (0.,.5,1.,1.5):
    weights=scales**exponent; weights/=weights.sum()
    Q=np.einsum("s,sij->ij",weights,np.exp(-dist2[None,:,:]/(2*scales[:,None,None]**2)))
    for rho in (.8,.9,.95):
        C=rho*np.ones((3,3))+(1-rho)*np.eye(3)
        v=np.einsum("bci,cd,ij,bdj->b",K,C,Q,K)
        print("scale exponent",exponent,"rho",rho,
              "log norm spread",round(np.std(np.log(v)),4),"median",round(np.median(v),4))
np.savez("/work/centering.npz",mean=theta[:3],offset=theta[3],residual=res)
