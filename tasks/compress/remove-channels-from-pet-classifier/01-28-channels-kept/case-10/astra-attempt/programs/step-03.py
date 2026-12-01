# WHY: Inspect first- and second-order parameter tensors and their low-rank structure; no inputs or network activations are computed.
import numpy as np
from scipy.special import ndtr
A=np.load('/work/source_weights.npz')
gamma=A['bn6_gamma']; beta=A['bn6_beta']
F=(gamma/np.sqrt(A['bn6_var']+1e-5))[:,None,None,None]*A['conv6_w']
F=F.reshape(128,-1)
b=gamma/np.sqrt(A['bn6_var']+1e-5)*(A['conv6_b']-A['bn6_mean'])+beta
norm=np.linalg.norm(F,axis=1)
N=F/norm[:,None]
B=A['fc1_w']*gamma[None,:]
p=ndtr(beta/gamma)
q=np.exp(-.5*(beta/gamma)**2)
G=N@N.T
T1=(B*p)@N
# T2[o,:,:] = sum_i B[o,i] q[i] N[i,:] outer N[i,:].
H=(B*q).T@(B*q)
t2norm2=np.sum(H*G**2)
print('first-order tensor norm',np.linalg.norm(T1))
print('second-order tensor norm',np.sqrt(t2norm2))
print('Gaussian-polynomial scale ratio, degree2 / degree1',
      np.sqrt(t2norm2/(4*np.pi))/np.linalg.norm(T1))
u,s,v=np.linalg.svd(N,full_matrices=False)
print('normalised weight singular values',np.round(s[:40],4))
for d in [10,14,20,28,40,64]:
    P=N@v[:d].T
    gp=P@P.T
    print('dimension',d,'linear retained',np.linalg.norm((B*p)@P)**2/np.linalg.norm(T1)**2,
          'quadratic retained',np.sum(H*gp**2)/t2norm2)
# Weight-only least-squares centre; this is a direction derived from parameter arrays.
centre=np.linalg.lstsq(F,beta-b,rcond=None)[0]
print('parameter-centre norm',np.linalg.norm(centre),
      'equation residual',np.linalg.norm(F@centre+b-beta))
# Correlation of source outgoing weights with their direction coordinates.
for d in [10,14,20,28]:
    C=(B@u[:,:d])@u[:,:d].T
    print('outgoing rank in filter coordinates',d,'fraction',np.linalg.norm(C)**2/np.linalg.norm(B)**2)
np.savez('/work/geometry.npz',F=F,b=b,N=N,B=B,p=p,q=q,
         U=u,S=s,V=v,centre=centre,norm=norm)
