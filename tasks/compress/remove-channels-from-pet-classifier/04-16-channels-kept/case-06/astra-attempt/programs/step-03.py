# WHY: Compute weight-only covariance proxies and tensor diagnostics, then construct a rank-16 affine baseline without evaluating any network.
import numpy as np
from scipy.special import ndtr
w=np.load('/work/source_weights.npz')
d=np.load('/work/weight_geometry.npz')
V,b,F=d['V'],d['b'],d['F']
gamma=w['bn6_gamma'].astype(float)
beta=w['bn6_beta'].astype(float)
t=beta/gamma
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
p=ndtr(t)
m=gamma*phi+beta*p
q2=gamma*phi/2
g5=w['bn5_gamma'].astype(float); b5=w['bn5_beta'].astype(float)
t5=b5/g5; p5=ndtr(t5); ph5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=g5*ph5+b5*p5
var5=(g5*g5+b5*b5)*p5+g5*b5*ph5-m5*m5
V3=V.reshape(128,128,7)
# Pooling operator: maps a seven-tap vertical kernel to its eight-row averaged-input coefficients.
T=np.array([[float(0<=r-d+3<8) for d in range(7)] for r in range(8)])
Vp=(V3@T.T).reshape(128,-1)
print('BN6 gate scalar range',np.quantile(p,[0,.5,1]),'mean scalar range',np.quantile(m,[0,.5,1]))
print('BN5 normal-approx mean, variance',np.quantile(m5,[0,.5,1]),np.quantile(var5,[0,.5,1]))
weighted=V3*np.sqrt(var5)[None,:,None]
diagvalid=(8-np.abs(np.arange(7)-3))/8
Klocal=np.einsum('icd,jcd,d->ij',weighted,weighted,diagvalid)
Kconst=np.einsum('ic,jc->ij',weighted.sum(2),weighted.sum(2))
target=gamma**2
rho=np.dot(np.diag(Kconst-Klocal),target-np.diag(Klocal))/np.sum(np.diag(Kconst-Klocal)**2)
print('BN6 variance / independent-spatial proxy',np.quantile(target/np.diag(Klocal),[0,.25,.5,.75,1]))
print('BN6 variance / constant-spatial proxy',np.quantile(target/np.diag(Kconst),[0,.25,.5,.75,1]),'scalar interpolation',rho)
proxies={}
for name,gram in [
    ('raw',V@V.T),('pooled',Vp@Vp.T),
    ('local5',Klocal),
    ('spatial5',(1-np.clip(rho,0,1))*Klocal+np.clip(rho,0,1)*Kconst)]:
    norms=np.sqrt(np.diag(gram))
    R=gram/np.outer(norms,norms)
    proxies[name]=R
    L=(F*(gamma*p)[None,:])
    Q=(F*q2[None,:])
    lin=L@R@L.T
    quad=2*Q@(R**2)@Q.T
    e=np.linalg.eigvalsh(lin)[::-1]
    print(name,'linear trace',np.trace(lin),'quadratic/linear',np.trace(quad)/np.trace(lin),
          'rank16 retained',e[:16].sum()/e.sum())
    print(name,'linear spectrum',np.round(np.sqrt(np.maximum(e[:20],0)),3))
# Baseline uses pooling-aware source weight correlations to choose the retained fc1 subspace.
R=proxies['pooled']
L=F*(gamma*p)[None,:]
lam,U=np.linalg.eigh(L@R@L.T)
U=U[:,::-1][:,:16]; sig=np.sqrt(np.maximum(lam[::-1][:16],1e-14))
A=(U.T@F)*p[None,:]/sig[:,None]
C=U*sig[None,:]
B=32.0
cw=(A@V).reshape(16,128,7,1)
cb=A@(b-beta)+B
fb=w['fc1_b'].astype(float)+F@m-C@np.full(16,B)
np.savez('/work/linear_baseline.npz',conv6_w=cw,conv6_b=cb,fc1_w=C,fc1_b=fb)
np.savez('/work/answer.npz',conv6_w=cw,conv6_b=cb,fc1_w=C,fc1_b=fb)
np.savez('/work/proxies.npz',**proxies,T=T,p=p,m=m,q2=q2,var5=var5)
print('Baseline ranges:',[(name,float(a.min()),float(a.max())) for name,a in
      [('conv6_w',cw),('conv6_b',cb),('fc1_w',C),('fc1_b',fb)]])
