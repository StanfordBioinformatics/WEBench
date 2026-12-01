# WHY: Compare fine-contrast directions in linear weight geometry, fc1 Gram geometry, and normalized exponentiated-coefficient geometry.
import numpy as np
from scipy.special import logsumexp
np.set_printoptions(linewidth=140,precision=2,suppress=True)
p=np.array([[6,8],[13,15],[7,18],[2,4],[12,17],[11,19],[14,16],[3,5],[9,10],[0,1]])
A=W['fc2_w']; S=W['fc1_w']; T=.06
A=A-A.mean(0)
a=A-A.mean(1,keepdims=True)
D=(a[p[:,0]]-a[p[:,1]])/2
G=S@S.T*((a*a).sum()/((a@S)**2).sum())
def ctr(x): return x-x.mean(1,keepdims=True)
f=lambda M,N: np.sum(M*N,axis=1)/np.linalg.norm(M,axis=1)/np.linalg.norm(N,axis=1)
L=A/T-logsumexp(A/T,axis=0)+np.log(20)
P=np.exp(L); P=P/P.mean(1,keepdims=True)
H=T*(P[p[:,0]]-P[p[:,1]])/2
dg=ctr(D@G)
print('norms in 3 metrics (raw/categorical/fc1)')
print(np.array([np.linalg.norm(u,axis=1) for u in [D,H,dg]]))
print('cos linear-cat',f(D,H))
print('cos fc1-cat',f(dg,H))
print('cos linear-fc1',f(D,dg))
print('norm spread of class affinities across columns:',np.quantile(P,[0,.1,.25,.5,.75,.90,.99,1]))
