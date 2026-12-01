# WHY: Inspect convolutional weight geometry and stored BN scales for a weight-only factorisation metric.
import numpy as np
from scipy.special import ndtr
S=np.load('/work/source_arrays.npz')
D=np.load('/work/folded.npz')
A,F=D['A'],D['F']
Q=S['conv6_w'].astype(float).reshape(128,-1)/np.sqrt(S['bn6_var'].astype(float)[:,None]+1e-5)
A5=S['conv5_w'].astype(float).reshape(128,-1)
U5=A5/np.linalg.norm(A5,axis=1,keepdims=True)
C5=np.clip(U5@U5.T,-1,1)
print('conv5 cosine offdiag',np.quantile(C5[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
for name, AA in [('conv6 standardised',Q),('conv5',A5)]:
    u,s,v=np.linalg.svd(AA,full_matrices=False)
    print(name,'energy ranks8/16/32',[np.sum(s[:r]**2)/np.sum(s**2) for r in [8,16,32]])
    print('first left singular vector sign counts',np.sum(u[:,0]>0),np.sum(u[:,0]<0))
    print('mean direction fraction',np.linalg.norm(AA.mean(axis=0))**2/np.mean(np.sum(AA**2,axis=1)))
T=Q.reshape(128,128,7)
for d in range(7):
    cross=np.sum(T[:,:,:7-d]*T[:,:,d:],axis=(1,2))
    denom=np.sum(T*T,axis=(1,2))
    print('vertical filter self-overlap',d,np.quantile(cross/denom,[0,.25,.5,.75,1]))
print('sum-over-height versus full norm',np.quantile(np.sum(T.sum(axis=2)**2,axis=1)/np.sum(T*T,axis=(1,2)),[0,.25,.5,.75,1]))
# Weight-derived metric: centered order-1 and order-2 channel Gram from conv5 directions.
# These are algebraic Gram matrices, not computed activations.
g5=S['bn5_gamma'].astype(float)
t5=S['bn5_beta'].astype(float)/np.abs(g5)
p5=ndtr(t5)
q5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)/np.sqrt(2)
M5=(g5*p5)[:,None]*(g5*p5)[None,:]*C5 + (g5*q5)[:,None]*(g5*q5)[None,:]*(C5**2)
print('metric5 diag range',np.quantile(np.diag(M5),[0,.5,1]))
print('metric5 top eigenvalues',np.linalg.eigvalsh(M5)[-16:][::-1])
for rho in [0.,.3,.6,.85]:
    R=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
    C=np.einsum('ich,cd,ht,jdt->ij',T,M5,R,T,optimize=True)
    print('rho',rho,'raw variance quantiles',np.quantile(np.diag(C),[0,.25,.5,.75,1]))
np.savez('/work/geometry.npz',Q=Q,Qb=(S['conv6_b'].astype(float)-S['bn6_mean'])/np.sqrt(S['bn6_var']+1e-5),
         C5=C5,M5=M5)
