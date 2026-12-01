# WHY: Fit analytic covariance identities to folded normalization weights and biases only.
import numpy as np
from scipy.optimize import brentq, nnls
from scipy.special import ndtr
w=np.load('/work/weights.npz');m=np.load('/work/normalization_metrics.npz')
mu1=m['mu1'];mu2=m['mu2']
C1=w['conv1_w'].sum((2,3))
rgbmean=np.linalg.lstsq(C1,-w['conv1_b'],rcond=None)[0]
beta1=w['conv1_b']+C1@rgbmean
def stdev_from_rectified_mean(mu,beta):
    ans=[]
    for a,b in zip(mu,beta):
        if a<=max(b,0)+1e-6:
            ans.append(.02);continue
        def f(sig):
            t=b/sig
            return sig*np.exp(-t*t/2)/np.sqrt(2*np.pi)+b*ndtr(t)-a
        ans.append(brentq(f,1e-5,20))
    return np.array(ans)
sig1=stdev_from_rectified_mean(mu1,beta1)
T=w['conv2_w']; kh,kw=T.shape[-2:]
C2=np.einsum('oiyx,y,x->oi',T,1-np.abs(np.arange(kh)-kh//2)/32,1-np.abs(np.arange(kw)-kw//2)/32)
beta2=w['conv2_b']+C2@mu1
sig2=stdev_from_rectified_mean(mu2,beta2)
print('RGB mean identity',rgbmean,'beta1 rms',np.sqrt(np.mean(beta1**2)))
print('sigma1 mean/std',sig1.mean(),sig1.std(),'sigma2 mean/std',sig2.mean(),sig2.std())
# Pixel covariance basis: independent and shared RGB components, at fixed spatial scales.
pos=np.array([(c,y,x) for c in range(3) for y in range(3) for x in range(5)])
dist=np.sum((pos[:,None,1:]-pos[None,:,1:])**2,axis=2)
T1=w['conv1_w'].reshape(32,-1)
basis=[];desc=[]
for length in [0,.5,1,2,4,8,16]:
    S=(dist==0).astype(float) if length==0 else np.exp(-dist/(2*length**2))
    for color in ['independent','shared']:
        K=S*((pos[:,None,0]==pos[None,:,0]) if color=='independent' else 1)
        basis.append(np.einsum('ij,jk,ik->i',T1,K,T1))
        desc.append((length,color))
B=np.stack(basis,axis=1)
# Small ridge avoids unstable cancellations among nearly identical covariance bases.
coef,err=nnls(np.vstack([B,np.eye(B.shape[1])*.02]),np.r_[sig1**2,np.zeros(B.shape[1])])
print('covariance components',[(d,round(float(c),4)) for d,c in zip(desc,coef) if c>1e-5])
print('sigma1 variance relative RMS',np.sqrt(np.mean((B@coef-sig1**2)**2))/np.mean(sig1**2))
np.savez('/work/covariance_model.npz',coef=coef,length=np.array([d[0] for d in desc]),
         shared=np.array([d[1]=='shared' for d in desc]),sig1=sig1,sig2=sig2,
         beta1=beta1,beta2=beta2)
