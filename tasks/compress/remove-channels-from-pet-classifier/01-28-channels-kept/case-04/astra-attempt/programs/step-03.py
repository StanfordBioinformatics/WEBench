# WHY: Analyze weight products, channel alignment, and BN-derived centering directions only.
import numpy as np
from scipy.linalg import svdvals
from scipy.special import ndtr
w=np.load('/work/weights.npz')
s=w['bn6_gamma']/np.sqrt(w['bn6_var']+1e-5)
A=w['conv6_w'].reshape(128,-1)*s[:,None]
b=(w['conv6_b']-w['bn6_mean'])*s+w['bn6_beta']
C=w['fc1_w']
F=w['fc2_w']
An=A/np.linalg.norm(A,axis=1)[:,None]
Cn=C/np.linalg.norm(C,axis=0)[None,:]
ia=np.triu_indices(128,1)
G=An@An.T
H=Cn.T@Cn
print('incoming/outgoing cosine correlation',np.corrcoef(G[ia],H[ia])[0,1])
print('cosine correlation ranges',np.quantile(H[ia],[0,.1,.5,.9,1]))
print('joint positive top matches',np.quantile(np.max(np.where(np.eye(128),-2,G*H),axis=1),[0,.25,.5,.75,1]))
for name,M in [('C A',C@A),('Fc2 C A',F@C@A),('C times summed-kernel A',C@A.reshape(128,128,7).sum(2))]:
    z=svdvals(M)
    print(name,'singular values',np.round(z[:40],3))
    print('energy fractions',[(k,round(float(np.sum(z[:k]**2)/np.sum(z**2)),6)) for k in [10,14,20,28]])
T2gram=(An@An.T)**2
qnorm=np.sqrt(np.trace(C@T2gram@C.T))
lnorm=np.linalg.norm(C@An)
print('unit-direction first/second weight product norms',lnorm,qnorm,'ratio',qnorm/lnorm)
s5=w['bn5_gamma']
b5=w['bn5_beta']
r=b5/s5
phi=np.exp(-r*r/2)/np.sqrt(2*np.pi)
m5=s5*phi+b5*ndtr(r)
v5=(s5*s5+b5*b5)*ndtr(r)+s5*b5*phi-m5*m5
pad=1-np.abs(np.arange(-3,4))/8
As=A.reshape(128,128,7)
center=b+np.einsum('ijk,j,k->i',As,m5,pad)
print('BN5 Gaussian-reference mean and variance ranges',np.quantile(m5,[0,.5,1]),np.quantile(v5,[0,.5,1]))
print('conv6 centered affine offset vs BN6 beta RMS',np.sqrt(np.mean((center-w['bn6_beta'])**2)))
print('center quantiles',np.quantile(center,[0,.1,.5,.9,1]))
print('beta6 quantiles',np.quantile(w['bn6_beta'],[0,.5,1]))
print('conv6 spatial kernel mean/DC energy fraction',np.linalg.norm(As.mean(2)*np.sqrt(7))**2/np.linalg.norm(As)**2)
print('fc1 row sums',np.quantile(C.sum(1),[0,.1,.5,.9,1]))
print('fc1 column sums',np.quantile(C.sum(0),[0,.1,.5,.9,1]))
print('fc2 norms',np.linalg.norm(F,axis=0).min(),np.linalg.norm(F,axis=0).max())
np.savez('/work/geometry.npz',A=A,b=b,C=C,m5=m5,v5=v5,center=center)
