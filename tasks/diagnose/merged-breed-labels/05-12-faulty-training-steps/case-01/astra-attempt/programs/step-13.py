# WHY: Use unions and regularized versions of frozen weight subspaces to test whether the group-B signal is residual pretrained structure.
import numpy as np
from scipy.optimize import nnls
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w']); b=np.asarray(W['conv6_b'])
G=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
D=np.column_stack([V[t]-V[g].mean(0) for g,t in zip(G,[6,1,11])])
one=np.ones(128)
N=np.column_stack([one,V.mean(0)])
Q=np.eye(128)-N@np.linalg.pinv(N)
D=Q@D
Uf,sf,_=np.linalg.svd(K.reshape(128,-1),full_matrices=False)
Us,ss,_=np.linalg.svd(K.sum((2,3)),full_matrices=False)
def report(name,q):
    q=q/(one@q)
    y=Q@(A@q)
    alpha=np.linalg.lstsq(D,y,rcond=None)[0]
    err=y-D@alpha
    se=np.sqrt(np.diag(np.linalg.inv(D.T@D))*(err@err)/(128-5))
    a2=np.linalg.lstsq(D[:,[0,2]],y,rcond=None)[0]
    e2=y-D[:,[0,2]]@a2
    dbic=128*np.log((e2@e2)/(err@err))-np.log(128)
    print(name,'effN',round(1/(q@q),2),'alphas',np.round(alpha,5),
          'SE',np.round(se,5),'B1 improvement',round(dbic,3))
for r in [6,7,8,9,10,12,16]:
    Z=np.column_stack([Uf[:,:r],Us[:,:r],b])
    q=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
    report('union '+str(r),q)
print('Regularized full-kernel covariance directions:')
Cov=K.reshape(128,-1)@K.reshape(128,-1).T
for lam in [.01,.03,.1,.3,1,3,10]:
    q=np.linalg.solve(Cov+lam*np.eye(128),one)
    report('lambda '+str(lam),q)
