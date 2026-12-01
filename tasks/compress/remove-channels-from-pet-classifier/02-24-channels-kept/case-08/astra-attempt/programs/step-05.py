# WHY: Examine spatial weight geometry and BN-derived scale summaries, without evaluating any input.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/folded6.npz')
S=np.load('/work/source_weights.npz')
F=D['F'].reshape(128,128,7)
ga=S['bn5_gamma'].astype(float); be=S['bn5_beta'].astype(float)
t=be/ga
p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
m=ga*(p+t*ndtr(t))
v=ga*ga*((1+t*t)*ndtr(t)+t*p-(p+t*ndtr(t))**2)
P=S['conv5_w'].astype(float).reshape(128,-1)
P=P/np.linalg.norm(P,axis=1)[:,None]
R=P@P.T
# Algebraic Hermite coefficient Gram, computed solely from BN parameters and filter inner products.
co=[ndtr(t)]
H0=np.ones_like(t); H1=t.copy()
import math
for n in range(2,15):
    H=H0 if n==2 else H1
    co.append(((-1)**n)*p*H/np.sqrt(float(math.factorial(n))))
    if n>=3:
        H0,H1=H1,t*H1-(n-2)*H0
C5=sum(np.outer(ga*c,ga*c)*R**(i+1) for i,c in enumerate(co))
C5 += np.diag(np.maximum(v-np.diag(C5),0))
g6=S['bn6_gamma'].astype(float)
for rho in [0,0.25,0.5,0.75,0.9,1.0]:
    Rh=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
    for name,C in [('diagonal',np.diag(v)),('conv5_gram',C5)]:
        VF=np.einsum('ich,cd,hk->idk',F,C,Rh,optimize=True)
        var=np.einsum('ich,ich->i',VF,F)
        print('rho',rho,name,'variance/BN6gamma^2',
              np.round(np.quantile(var/g6**2,[0,.1,.5,.9,1]),3))
print('F spatial DC energy fraction',
      np.quantile(np.sum(F.sum(2)**2,axis=1)/(7*np.sum(F**2,axis=(1,2))),[0,.1,.5,.9,1]))
print('C5 diagonal',np.quantile(np.diag(C5),[0,.1,.5,.9,1]))
np.savez('/work/input_geometry.npz',C5=C5,v5=v,m5=m)
