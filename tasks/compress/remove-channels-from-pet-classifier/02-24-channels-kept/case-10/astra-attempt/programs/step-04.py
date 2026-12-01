# WHY: Compare weight-derived covariance geometries against stored BN scales, without evaluating any image.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/source_weights.npz')
V=D['conv6_w'].astype(float)[...,0]
V5=D['conv5_w'].astype(float).reshape(128,-1)
g5=D['bn5_gamma'].astype(float)
t5=D['bn5_beta']/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
mu5=g5*(phi+t5*ndtr(t5))
v5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi-(phi+t5*ndtr(t5))**2)
R5=V5@V5.T
R5/=np.sqrt(np.outer(np.diag(R5),np.diag(R5)))
# First twelve Hermite terms give a PSD, weight-derived correlation metric.
from scipy.special import eval_hermitenorm, factorial
H5=np.empty((128,33))
H5[:,0]=mu5
H5[:,1]=g5*ndtr(t5)
for m in range(2,33):
    H5[:,m]=g5*phi*eval_hermitenorm(m-2,-t5)/np.sqrt(factorial(m))
C5=sum(np.outer(H5[:,m],H5[:,m])*R5**m for m in range(1,33))
C5+=np.diag(np.maximum(0,v5-np.diag(C5)))
print('mu5 range',np.quantile(mu5,[0,.25,.5,.75,1]))
# The spatial-padding factor is the average number of valid vertical taps.
mask=(8-np.abs(np.arange(7)-3))/8
mean6=np.einsum('ick,k,c->i',V,mask,mu5)+D['conv6_b']
print('mean6: estimate/source correlation',np.corrcoef(mean6,D['bn6_mean'])[0,1],
      'RMSE',np.sqrt(np.mean((mean6-D['bn6_mean'])**2)),
      'source std',np.std(D['bn6_mean']))
fn=np.linalg.norm(D['fc1_w'],axis=0)
Fcos=D['fc1_w'].T@D['fc1_w']/np.outer(fn,fn)
ii=np.triu_indices(128,1)
for channel_metric,C in [('identity',np.eye(128)),('diagonal',np.diag(v5)),('conv5-derived',C5)]:
    for rho in [0.,.35,.65,.85]:
        # Averaged valid-tap overlap preserves positive semidefiniteness.
        S=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
        valid=np.array([[(0<=r+k-3<8) for k in range(7)] for r in range(8)])
        S*=valid.T@valid.astype(float)/8
        K=np.einsum('ick,cd,kq,jdq->ij',V,C,S,V,optimize=True)
        sd=np.sqrt(np.diag(K))
        R=K/np.outer(sd,sd)
        ratio=np.sqrt(D['bn6_var'])/sd
        print(channel_metric,rho,'BN scale ratio quantiles',
              np.round(np.quantile(ratio,[.1,.5,.9]),3),
              'ratio CV',round(np.std(ratio)/np.mean(ratio),3),
              'fc1 angular alignment',round(np.corrcoef(R[ii],Fcos[ii])[0,1],3))
np.savez('/work/geometry_base.npz',C5=C5,mu5=mu5,v5=v5)
