# WHY: Factor fixed weight tensors into nonnegative class loadings and compare them with conv5 bias/sum residuals.
import numpy as np
from scipy.optimize import nnls
w=np.load('/work/weights.npz')
p=np.array([5,6,7,8,7,6,5])/8
H=w['fc1_w']; V=w['conv6_w'][:,:,:,0]@p
F=w['fc2_w']; Fc=F-F.mean(0)
s=(w['conv5_w'][:,:,0,:]@p).sum(1);b=w['conv5_b']
r=b+.6*s;r-=np.median(r)
def fac(A,B,lam):
    AA=np.vstack([A,np.sqrt(lam)*np.eye(A.shape[1])])
    return np.array([nnls(AA,np.r_[row,np.zeros(A.shape[1])],maxiter=3000)[0] for row in B])
def scores(d):
    d=d/(np.sqrt((d*d).mean(0))[None,:]+.1*np.sqrt((d*d).mean()))
    d-=d.mean(0);d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
    return d@r,d@np.tanh(r)
for ft in ['centered','positive','rawpositive']:
    T={'centered':Fc,'positive':np.maximum(Fc,0),'rawpositive':np.maximum(F,0)}[ft]
    for lam in [.03,.3,3]:
        G=fac(H,T,lam)
        # Direct transpose coupling and a second nonnegative weight factorization.
        D=np.maximum(G@V,0)
        A=fac(V,G,lam)
        for mode,d in [('transpose',D),('factorized',A)]:
            z,zt=scores(d)
            print(ft,lam,mode,'score',np.round(z,3),'lowest',np.argsort(z)[:5],
                  'bounded lowest',np.argsort(zt)[:5])
