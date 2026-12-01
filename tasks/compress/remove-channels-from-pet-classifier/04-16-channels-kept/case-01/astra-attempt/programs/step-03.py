# WHY: Construct and inspect weight-only channel metrics and BN-derived scale constants.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import eigvalsh
S=np.load('/work/source_weights.npz')
F=np.load('/work/folded.npz')
A,b,B,C=[F[k] for k in ['A','b','B','C']]
def coeff(t,degree=8):
    t=np.asarray(t)
    p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    z=[p+t*ndtr(t),ndtr(t)]
    z += [(-1)**(m-2)*eval_hermitenorm(m-2,t)*p/np.sqrt(factorial(m)) for m in range(2,degree+1)]
    return np.array(z)
g5=S['bn5_gamma'].astype(float); beta5=S['bn5_beta'].astype(float)
cf5=coeff(beta5/g5)
mu5=g5*cf5[0]
var5=(g5*g5+beta5*beta5)*ndtr(beta5/g5)+g5*beta5*np.exp(-.5*(beta5/g5)**2)/np.sqrt(2*np.pi)-mu5**2
V5=S['conv5_w'].reshape(128,-1).astype(float)
V5/=np.linalg.norm(V5,axis=1,keepdims=True)
R5=V5@V5.T
K5=sum(np.outer(g5*cf5[m],g5*cf5[m])*R5**m for m in range(1,9))
K5+=np.diag(np.maximum(0,var5-np.diag(K5)))
print('BN5-derived mean range',np.quantile(mu5,[0,.25,.5,.75,1]))
print('BN5-derived variance range',np.quantile(var5,[0,.25,.5,.75,1]))
off=np.arange(-3,4)
mask=(8-np.maximum(np.maximum(off[:,None],off[None,:]),0)+np.minimum(np.minimum(off[:,None],off[None,:]),0))/8
T=A.reshape(128,128,7)
Q=np.einsum('icr,cd,jds->ijrs',T,K5,T,optimize=True)
g6=S['bn6_gamma'].astype(float)
for rho in [0,.2,.4,.6,.8,.95]:
    Rsp=rho**np.abs(off[:,None]-off[None,:])*mask
    G=np.einsum('ijrs,rs->ij',Q,Rsp,optimize=True)
    ratios=np.diag(G)/g6**2
    R=G/np.sqrt(np.diag(G))[:,None]/np.sqrt(np.diag(G))[None,:]
    ev=eigvalsh(R)[::-1]
    print('rho',rho,'variance ratio quantiles',np.round(np.quantile(ratios,[0,.1,.5,.9,1]),3),
          'corr quantiles',np.round(np.quantile(R[np.triu_indices(128,1)],[0,.1,.5,.9,1]),3),
          'top16 correlation energy',sum(ev[:16])/sum(ev))
# This is a consistency check between stored BN offsets and a weight-derived mean vector.
mean_factor=1-np.abs(off)/8
predmean=b+np.einsum('icr,c,r->i',T,mu5,mean_factor)
print('BN6 mean-offset consistency: RMS',np.sqrt(np.mean((predmean-S['bn6_beta'])**2)),
      'offset range',np.quantile(predmean-S['bn6_beta'],[0,.1,.5,.9,1]))
np.savez('/work/metric_parts.npz',K5=K5,mu5=mu5,var5=var5,Q=Q,mask=mask)
