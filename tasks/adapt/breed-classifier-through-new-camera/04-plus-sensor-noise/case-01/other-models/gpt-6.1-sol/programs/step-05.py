# WHY: Estimate a weight-domain smoothness prior from folded filter scaling, without evaluating a network.
import numpy as np
from scipy.optimize import nnls
D=np.load('/work/source_arrays.npz')
w=D['conv1_w'].reshape(32,45)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
r2=((coords[:,None]-coords[None,:])**2).sum(-1)
Pl=np.ones((3,3))/3
Pc=np.eye(3)-Pl
ells=[0,.5,1,2,4,8,16,1e6]
models=[]
labels=[]
energies=[]
for ell in ells:
    K=(r2==0).astype(float) if ell==0 else np.exp(-r2/(2*ell**2))
    for label,P in [('luma',Pl),('chroma',Pc)]:
        C=np.kron(P,K)
        models.append(C)
        labels.append((ell,label))
        energies.append(np.einsum('ij,jk,ik->i',w,C,w))
E=np.array(energies).T
theta,res=nnls(E,np.ones(32))
print("Nonnegative covariance components:")
for label,t in zip(labels,theta):
    print(label,round(t,6))
C=np.einsum('k,kij->ij',theta,np.array(models))
print("Filter normalization energies:",np.round(E@theta,3))
print("Fit residual RMS",res/np.sqrt(32))
print("Inferred color covariance:\n",C[::15,::15])
print("Neighbor covariance RGB diag",C[7,8],C[22,23],C[37,38])
print("Source filter energy mean",np.mean(np.einsum('ij,jk,ik->i',w,C,w)))
np.savez('/work/prior_fit.npz',ells=np.array(ells),theta=theta,labels=np.array([x[1] for x in labels]),C_patch=C)
