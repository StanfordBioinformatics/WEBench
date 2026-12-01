# WHY: Compare weight Gram alignment across amplitudes of the common and class-specific fc1 reversals.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
exec(open('/work/design.py').read())
def K(x,p,cor=True):
    if cor: x=ren(x-x.mean(0))
    U,s,_=np.linalg.svd(x,full_matrices=False)
    return (U * s**p)@U.T
FC=W['conv6_w'][:,:,:,0]
F2=FC.sum(axis=2)
F3=F2@W['conv5_w'].sum((2,3))
ks=[K(q,p) for q,p in [(F,2),(F,3.5),(F2,2),(F3,2)]]
ii=np.triu_indices(128,1)
def cor(x,y):return np.corrcoef(x[ii],y[ii])[0,1]
for com in [0,.6,1]:
 for lam in [-.6,0,.3,.6,1,1.4]:
  qa=A-com*diag['dc'][:,None]+lam*(da+diag['dc'][:,None])
  xa=qa
  k=K(xa.T,2)
  print(com,lam,[round(cor(k,v),4) for v in ks],round(xa.std(),4))
