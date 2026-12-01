# WHY: Quantify low-order path-weight tensors and build a weight-derived coordinate system for factorization.
import numpy as np
from scipy.special import ndtr
from scipy.linalg import eigh
S=np.load('/work/source_weights.npz')
D=np.load('/work/folded6.npz')
F,b,A=D['F'],D['b'],D['A']
gamma=S['bn6_gamma'].astype(float)
beta=S['bn6_beta'].astype(float)
N=F/np.linalg.norm(F,axis=1)[:,None]
Q=N@N.T
ev,E=eigh(Q)
order=np.argsort(ev)[::-1]
ev,E=ev[order],E[:,order]
X=E*np.sqrt(np.maximum(ev,0))[None,:]
B=A*gamma[None,:]
t=beta/gamma
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
coef=np.stack([ndtr(t),phi/np.sqrt(2),-t*phi/np.sqrt(6),(t*t-1)*phi/np.sqrt(24)])
mean=phi+t*ndtr(t)
t0=float(np.average(t,weights=np.linalg.norm(B,axis=0)**2))
p0=np.exp(-t0*t0/2)/np.sqrt(2*np.pi)
coef0=np.array([ndtr(t0),p0/np.sqrt(2),-t0*p0/np.sqrt(6),(t0*t0-1)*p0/np.sqrt(24)])
mean0=p0+t0*ndtr(t0)
for name,P in [('fc1',B),('linear_fc2_path',S['fc2_w'].astype(float)@B)]:
    G=P.T@P
    ns=[]
    for j in range(4):
        c=coef[j]
        ns.append(float(np.sum(G*np.outer(c,c)*Q**(j+1))))
    print(name, 'tensor squared norms orders 1..4',ns,'fractions',np.array(ns)/sum(ns))
print('direction eigenvalues',ev[:40])
print('chosen shared normalized bias',t0)
print('source coefficient ranges',[(float(x.min()),float(x.max())) for x in coef])
np.savez('/work/tensor_source.npz',X=X,Q=Q,E=E,ev=ev,B=B,t=t,coef=coef,
         t0=t0,coef0=coef0,mean=mean,mean0=mean0,
         U=F/gamma[:,None],b0=(b-beta)/gamma,a=D['a'])
