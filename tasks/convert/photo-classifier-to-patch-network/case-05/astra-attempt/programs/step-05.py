# WHY: Construct a PSD parameter-space metric by matching normalized filter norms.
# This fits supplied weight tensors, not examples or network activations.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
K=w["conv1_w"].reshape(32,45)
sigma=np.sqrt(2*np.pi)*(c["mu1"]-.5*c["beta1"])
# PSD stationary basis, shared between the 3x5 kernels and 8x8 patches.
colors=np.array([[1,0,0],[0,1,0],[0,0,1],
                 [1,1,0],[1,0,1],[0,1,1],[1,1,1]],float)
colors/=np.linalg.norm(colors,axis=1,keepdims=True)
lengths=np.array([0.,.5,1.,2.,4.,8.,16.,32.])
yy,xx=np.mgrid[:3,:5]
coords=np.stack([yy.ravel(),xx.ravel()],1)
d2=((coords[:,None]-coords[None,:])**2).sum(2)
basis=[]
meta=[]
for col in colors:
    for l in lengths:
        R=np.eye(15) if l==0 else np.exp(-d2/(2*l*l))
        basis.append(np.kron(np.outer(col,col),R))
        meta.append((col,l))
norms=np.array([np.einsum("oi,ij,oj->o",K,B,K) for B in basis]).T
# Small, fixed ridge selects a stable metric when norm constraints are underdetermined.
coef=nnls(np.vstack([norms,.02*np.eye(len(basis))]),
          np.r_[sigma**2,np.zeros(len(basis))])[0]
pred=norms@coef
print("relative filter-norm residual",np.linalg.norm(pred-sigma**2)/np.linalg.norm(sigma**2))
print("coefficients by color direction / length:\n",np.round(coef.reshape(len(colors),-1),4))
print("input variances",np.diag(sum(a*B for a,B in zip(coef,basis))).reshape(3,15)[:,0])
yy,xx=np.mgrid[:8,:8]
coords=np.stack([yy.ravel(),xx.ravel()],1)
d2=((coords[:,None]-coords[None,:])**2).sum(2)
C=np.zeros((192,192))
for a,(col,l) in zip(coef,meta):
    R=np.eye(64) if l==0 else np.exp(-d2/(2*l*l))
    C+=a*np.kron(np.outer(col,col),R)
eig=np.linalg.eigvalsh(C)
print("patch metric eigenvalues",eig[:4],eig[-8:])
np.savez("/work/input_metric.npz",C=C,coef=coef,colors=colors,lengths=lengths,sigma=sigma)
