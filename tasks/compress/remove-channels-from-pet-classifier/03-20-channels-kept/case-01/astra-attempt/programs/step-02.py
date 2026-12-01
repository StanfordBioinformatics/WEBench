# WHY: Examine algebraic alignment of adjacent weight tensors and BN-derived scales; no network inputs are evaluated.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/folded.npz')
A,b,F,H=D['A'],D['b'],D['F'],D['H']
norm=np.linalg.norm(A,axis=1)
Ca=(A@A.T)/np.outer(norm,norm)
nf=np.linalg.norm(F,axis=0)
Cf=(F.T@F)/np.outer(nf,nf)
tri=np.triu_indices(128,1)
print('conv vs fc column cos correlation',np.corrcoef(Ca[tri],Cf[tri])[0,1])
print('cosines by conv cosine interval:')
for lo,hi in [(-1,-.5),(-.5,-.2),(-.2,0),(0,.2),(.2,.4),(.4,.6),(.6,1)]:
    m=(Ca[tri]>=lo)&(Ca[tri]<hi)
    print(lo,hi,m.sum(),np.mean(Cf[tri][m]))
for name,M in [('F A',F@A),('H F A',H@F@A),('F augmented A',F@np.c_[A,b])]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,'singular values',np.round(sv[:40],4))
    print('energies at 5/10/15/20', [float(np.sum(sv[:k]**2)/np.sum(sv**2)) for k in [5,10,15,20]])
for l in [4,5,6]:
    print('layer',l)
    for key in ['gamma','beta','mean','var']:
        v=W[f'bn{l}_{key}']
        print(key,np.round(np.percentile(v,[0,25,50,75,100]),4))
gamma=np.abs(W['bn5_gamma'].astype(float)); beta=W['bn5_beta'].astype(float)
t=beta/gamma
mu=gamma*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta*ndtr(t)
var=(gamma*gamma+beta*beta)*ndtr(t)+gamma*beta*np.exp(-t*t/2)/np.sqrt(2*np.pi)-mu*mu
# Padding-average weights use exactly 1-|offset|/8 of the eight rows.
A3=A.reshape(128,128,7)
pad=1-np.abs(np.arange(7)-3)/8
offset=np.einsum('ict,c,t->i',A3,mu,pad)+b
print('Gaussian BN5 weight-derived mean range',np.percentile(mu,[0,25,50,75,100]))
print('weight contraction + folded bias',np.percentile(offset,[0,25,50,75,100]))
print('difference from BN6 beta RMS',np.sqrt(np.mean((offset-W['bn6_beta'])**2)))
print('fc1 bias stats',np.percentile(D['d'],[0,25,50,75,100]))
print('fc1 bias full',np.round(D['d'],3))
# Geometry after applying BN5 channel scales, repeated over the vertical filter.
As=A*np.repeat(np.sqrt(var),7)[None,:]
sv=np.linalg.svd(As,compute_uv=False)
print('scaled conv energy 10/20',[(sv[:k]@sv[:k])/(sv@sv) for k in [10,20]])
print('conv6 spatial rank energies')
sp=np.linalg.svd(A3.reshape(-1,7),compute_uv=False)
print(sp, np.cumsum(sp**2)/np.sum(sp**2))
np.savez('/work/geometry.npz',mu5=mu,var5=var,offset6=offset,As=As)
