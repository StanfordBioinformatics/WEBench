# WHY: Build and inspect alternative weight-space metrics from adjacent layers, without evaluating activations for any input.
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh
D=np.load('/work/inspection.npz')
A,F=D['A'],D['F']
gamma5=np.asarray(W['bn5_gamma']); beta5=np.asarray(W['bn5_beta'])
a=beta5/gamma5
phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
p=ndtr(a)
m=gamma5*(phi+a*p)
v=gamma5**2*((1+a*a)*p+a*phi)-m*m
A5=np.asarray(W['conv5_w']).reshape(128,-1)
A5=A5/np.linalg.norm(A5,axis=1,keepdims=True)
R5=A5@A5.T
# Positive-semidefinite metric: a filter-Gram component plus diagonal residual.
S5=np.outer(gamma5*p,gamma5*p)*R5+np.diag(v-(gamma5*p)**2)
Aw=A.reshape(128,128,7)
Craw=A@A.T
Cup=np.einsum('ick,cd,jdk->ij',Aw,S5,Aw,optimize=True)
RF=F.T@F
RF/=np.sqrt(np.outer(np.diag(RF),np.diag(RF)))
mask=~np.eye(128,dtype=bool)
metrics={}
for name,C in [('euclidean',Craw),('upstream',Cup)]:
    R=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
    ev,V=eigh(R)
    X=V*np.sqrt(np.maximum(ev,1e-12))
    Z=(F*W['bn6_gamma'])@X
    s=np.linalg.svd(Z,compute_uv=False)
    print(name, "correlation with fc1 Gram",np.corrcoef(R[mask],RF[mask])[0,1],
          "matrix energy top12",sum(s[:12]**2)/sum(s**2),
          "Gram min/max eigen",ev[0],ev[-1])
    metrics[name]=R
print("metric variance / bn6 gamma^2",np.quantile(np.diag(Cup)/W['bn6_gamma']**2,[0,.1,.5,.9,1]))
print("bn5 scalar variances",np.quantile(v,[0,.1,.5,.9,1]))
np.savez('/work/metrics.npz',S5=S5,**metrics)
