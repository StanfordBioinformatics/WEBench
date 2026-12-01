# WHY: Denoise a weight matrix under its stated uniform initialization law and inspect residual weight distributions.
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1); Fc=F-m[:,None]
u,s,vt=np.linalg.svd(Fc,full_matrices=False)
a=1/np.sqrt(128)
sigma=a/np.sqrt(3)
def nll(res,tau):
    # Symmetry avoids cancellation in the upper normal tail.
    x=np.abs(res)
    hi=log_ndtr((a-x)/tau)
    lo=log_ndtr((-a-x)/tau)
    return -(hi+np.log1p(-np.minimum(np.exp(lo-hi),1-1e-15))).sum()
allstats={}
for rank in [6,9,12]:
    for shrink in ['none','optimal']:
        ss=s[:rank].copy()
        if shrink=='optimal': ss=np.sqrt(np.maximum(ss**2-4*128*sigma**2,0))
        L=(u[:,:rank]*ss)@vt[:rank]
        R=F-L
        rr=R-R.mean(1,keepdims=True)
        print('rank/shrink',rank,shrink,'residstd',rr.std(),'resid q',np.quantile(rr,[.001,.01,.05,.25,.5,.75,.95,.99,.999]))
        for tau in [.005,.01,.02]:
            loc=np.array([minimize_scalar(lambda c:nll(row-c,tau),bounds=(-.05,.05),method='bounded').x for row in R])
            Q=np.linalg.qr(np.column_stack([np.ones(128),u[:,:rank],b]))[0]
            yr=loc-Q@(Q.T@loc); X=V.T-Q@(Q.T@V.T)
            coef=np.linalg.lstsq(X,yr,rcond=None)[0]
            err=yr-X@coef
            se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(err**2)/(128-X.shape[1]-Q.shape[1]))
            print('tau',tau,'locsd',loc.std(),'residsd',err.std(),'coef',coef,'se',se)
            allstats[f'{rank}_{shrink}_{tau}']=loc
np.savez('/work/uniform_locations.npz',**allstats)
