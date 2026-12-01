# WHY: Construct spatially embedded convolution-weight Gram tensors.
# These are filter coefficients and BN-array contractions, not activations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
w=np.load("/work/source_weights.npz")
stats=np.load("/work/weight_metrics.npz")
V=w["conv6_w"].astype(float)[:,:,:,0]
sd=np.sqrt(w["bn6_var"].astype(float)+1e-5)
B=V/sd[:,None,None]
R=B.reshape(128,-1);R=R/np.linalg.norm(R,axis=1)[:,None]
e,s,q=np.linalg.svd(R,full_matrices=False)
X=e*s
invX=np.linalg.inv(X)
E=np.zeros((8,128,128,8))
for row in range(8):
    for t in range(7):
        j=row+t-3
        if 0<=j<8: E[row,:,:,j]=B[:,:,t]
mu=stats["mu5"]
delta=np.einsum("roch,c->ro",E,mu)
delta-=delta.mean(axis=0,keepdims=True)
meanvar=np.mean(delta**2,axis=0)
print("Positional mean-offset squared average:",np.quantile(meanvar,[0,.25,.5,.75,.9,1]))
print("Positional mean-offset range:",delta.min(),delta.max())
coef=stats["coefficients"]
rho=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
S=np.zeros((8,8))
for j,r in enumerate([0,.3,.6,.9,1.]):
    S+=coef[j+5]*r**rho
S/=np.diag(S).mean()
Lc=np.linalg.cholesky(stats["K5"]+1e-10*np.eye(128))
Ls=np.linalg.cholesky(S+1e-10*np.eye(8))
J=np.einsum("roch,ca,hb->roab",E,Lc,Ls,optimize=True).reshape(8,128,-1)
C=np.einsum("rid,sjd->rsij",J,J,optimize=True)
localdiag=np.array([np.diag(C[r,r]) for r in range(8)])
d=localdiag.mean(axis=0)
scale=np.sqrt(np.maximum(1-meanvar,0.1)/d)
C*=scale[None,None,:,None]*scale[None,None,None,:]
avgC=np.mean([C[r,r] for r in range(8)],axis=0)
avgC/=np.sqrt(np.outer(np.diag(avgC),np.diag(avgC)))
print("Old/new weight-correlation RMS difference:",np.sqrt(np.mean((avgC-R@R.T)**2)))
print("New metric nearest cosine:",np.quantile(np.max(avgC-np.eye(128),axis=1),[0,.25,.5,.75,1]))
# Store cross-Gram and coordinate-Gram tensors used in the decomposition.
Cross=np.einsum("rsij,dj->rsid",C,invX,optimize=True)
Coord=np.einsum("ai,rsij,bj->rsab",invX,C,invX,optimize=True)
D=delta@invX.T
np.savez("/work/spatial_geometry.npz",C=C,Cross=Cross,Coord=Coord,D=D,
         delta=delta,X=X,invX=invX)
print("Stored spatial weight geometry; no network evaluations.")
