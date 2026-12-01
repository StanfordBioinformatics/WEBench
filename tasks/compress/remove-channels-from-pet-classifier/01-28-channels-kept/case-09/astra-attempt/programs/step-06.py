# WHY: Examine metric sensitivity and normalization-weight consistency using only supplied parameters.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/tensor_source.npz')
A=D['A']; K=A.reshape(128,128,7); gam=D['gamma']; beta=D['beta']
P=np.load('/work/tensor_solution.npz')['P']
C=np.load('/work/tensor_solution.npz')['C']
G5=np.load('/work/weight_structure.npz')['G5']
gam5=np.asarray(W['bn5_gamma'],dtype=float)
bet5=np.asarray(W['bn5_beta'],dtype=float)
t=bet5/gam5; phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
m5=gam5*phi+bet5*ndtr(t)
v5=(gam5**2+bet5**2)*ndtr(t)+gam5*bet5*phi-m5*m5
print('BN5 scalar moment formulas, variance quantiles',np.quantile(v5,[0,.1,.5,.9,1]))
raw6=np.asarray(W['conv6_w'],dtype=float).reshape(128,128,7)
lag=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
metrics={}
for name,ch,sp in [
    ('raw',np.eye(128),np.eye(7)),
    ('space',np.eye(128),.7**lag),
    ('joint_low',.75*np.eye(128)+.25*G5,.5**lag),
    ('joint_mid',.5*np.eye(128)+.5*G5,.7**lag),
    ('joint_high',.25*np.eye(128)+.75*G5,.85**lag),
    ('original',.5*np.eye(128)+.5*G5,.5*np.eye(7)+.5*np.ones((7,7)))]:
    cov=ch*np.sqrt(v5[:,None]*v5[None,:])
    gram=np.einsum('ick,cd,jdl,kl->ij',K,cov,K,sp,optimize=True)
    r=np.sqrt(np.diag(gram)); corr=gram/r[:,None]/r[None,:]
    S=gam[:,None]*gam[None,:]*corr+np.outer(beta,beta)
    metrics[name]=S
    nc=np.sqrt(np.diag(P@S@P.T))
    M=D['F']-C@P
    lin=.25*np.trace(M@S@M.T)
    pred=np.einsum('ick,cd,idl,kl->i',raw6,cov,raw6,sp,optimize=True)
    ratio=pred/np.asarray(W['bn6_var'])
    print(name,'BN6 variance ratio median/range',np.quantile(ratio,[.1,.5,.9]),
          'candidate effective norm',np.quantile(nc,[0,.5,1]),
          'linear weight residual',lin)
print('bias linear weight residual',np.linalg.norm((D['F']-C@P)@beta))
print('sum of filter mixing coefficients',np.quantile(P.sum(1),[0,.1,.5,.9,1]))
np.savez('/work/metrics.npz',**metrics)
