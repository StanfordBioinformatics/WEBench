# WHY: Inspect directional coverage by the rectifiers and the cost of an alternative hard projection in weight space.
import numpy as np,sys
sys.path.append('/work')
from mergegeom import coords,signature
np.set_printoptions(precision=2,suppress=True,linewidth=150)
F=W['fc2_w']; A=W['fc1_w']; mu,C=coords(W)
B=A@np.linalg.cholesky(C)
n,k=signature(B,A@mu+W['fc1_b'],6)
r,t=W['redirect'].astype(int).T
V=(F[t]-F[r])/2; av=(F[t]+F[r])/2-F.mean(0)
lin=k[1,:,None]*n
d=V@lin; d/=np.linalg.norm(d,axis=1)[:,None]
dots=d@n.T
print('cosine percentiles of rectifier normals to half-diff normal')
print(np.percentile(dots,[0,5,25,50,75,95,100],axis=1).T)
print('difference-normal Gram')
print(d@d.T)
m=av@lin
p=np.eye(n.shape[1])-np.linalg.pinv(d)@d
print('mean-normal length retained if all difference normals annihilated',np.linalg.norm(m@p,axis=1)/np.linalg.norm(m,axis=1))
