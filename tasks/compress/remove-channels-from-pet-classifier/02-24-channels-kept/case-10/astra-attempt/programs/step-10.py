# WHY: Construct alternative weight-only covariance metrics and assess consistency with stored BN variances.
import numpy as np
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import minimize
D=np.load('/work/source_weights.npz')
G=np.load('/work/spatial_metric.npz')
V5=D['conv5_w'].astype(float)[:,:,0,:]
V6=D['conv6_w'].astype(float)[...,0]
t5=D['bn5_beta']/D['bn5_gamma']
g5=D['bn5_gamma']
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
h=np.array([g5*ndtr(t5)]+[
    g5*phi*eval_hermitenorm(m-2,-t5)/np.sqrt(factorial(m))
    for m in range(2,33)])
valid=np.array([[float(0<=r+k-3<8) for k in range(7)] for r in range(8)])
mask=valid.T@valid/8
dist=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
obs=D['bn6_var']
vmean=G['vmean6']
metrics={}
for r4 in [0.,.3,.6,.85]:
    S=r4**dist
    K5=np.einsum('ick,kq,jcq->ij',V5,S,V5,optimize=True)
    R5=K5/np.sqrt(np.outer(np.diag(K5),np.diag(K5)))
    C5=sum(np.outer(h[m-1],h[m-1])*R5**m for m in range(1,33))
    dg=np.einsum('ick,cd,idq->ikq',V6,C5,V6,optimize=True)
    def loss(z):
        rho,ls=z
        pv=np.exp(ls)*np.einsum('ikq,kq->i',dg,rho**dist*mask)+vmean
        return np.mean(np.log(pv/obs)**2)+.025*ls**2+.003*((rho-.5)/.5)**2
    res=minimize(loss,[.4,0.],method='L-BFGS-B',bounds=[(.02,.95),(-1.,1.)])
    print('conv5 input spatial rho',r4,'best conv6 rho,scale',res.x[0],np.exp(res.x[1]),
          'weight-statistic objective',res.fun)
    raw=[]
    for dy in range(8):
        S=res.x[0]**np.abs(dy+np.arange(7)[None,:]-np.arange(7)[:,None])
        raw.append(np.einsum('ick,cd,kq,jdq->ij',V6,C5,S,V6,optimize=True))
    sd=np.sqrt(np.diag(raw[0]))
    R=np.array([r/np.outer(sd,sd) for r in raw])
    metrics[str(r4)]=R
np.savez('/work/alternative_metrics.npz',**metrics)
