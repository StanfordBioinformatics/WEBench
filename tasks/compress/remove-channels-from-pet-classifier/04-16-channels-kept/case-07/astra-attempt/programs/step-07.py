# WHY: Calibrate a weight-derived covariance to stored BN variances using a maximum-entropy matrix calculation.
import numpy as np
from scipy.linalg import cho_factor,cho_solve
M=np.load('/work/tensor_metric.npz')
C=M['C']
sd=M['proxy_sd']
prior=C*sd[:,None]*sd[None,:]
P=np.linalg.inv(prior)
n=128
lam=np.zeros(n)
def calc(lam):
    K=P+np.diag(lam)
    try:
        cf=cho_factor(K,lower=True)
    except np.linalg.LinAlgError:
        return None
    cov=cho_solve(cf,np.eye(n))
    obj=-2*np.log(np.diag(cf[0])).sum()+lam.sum()
    return obj,cov
for it in range(60):
    obj,cov=calc(lam)
    grad=1-np.diag(cov)
    if np.max(np.abs(grad))<1e-10: break
    step=np.linalg.solve(cov*cov,-grad)
    rate=1.
    while rate>1e-12:
        trial=calc(lam+rate*step)
        if trial is not None and trial[0]<=obj+1e-4*rate*(grad@step):
            break
        rate*=.5
    lam+=rate*step
obj,cov=calc(lam)
cov=(cov+cov.T)/2
e,u=np.linalg.eigh(cov)
alpha=np.load('/work/factor_selected.npz')['alpha']
print('calibration iterations',it,'diagonal error',np.max(np.abs(np.diag(cov)-1)))
print('calibrated eigenvalue range',e.min(),e.max())
print('relative correlation-matrix change',np.linalg.norm(cov-C)/np.linalg.norm(C))
print('old candidate variances under calibrated metric',np.diag(alpha@cov@alpha.T))
print('calibrated energy ranks8/16/32',[np.sum(e[-r:])/np.sum(e) for r in [8,16,32]])
# Dimensionless covariance changes relative to the prior.
L=np.linalg.cholesky(prior)
relative=np.linalg.solve(L,np.linalg.solve(L,cov).T).T
eigrel=np.linalg.eigvalsh((relative+relative.T)/2)
print('prior-relative covariance eigenvalue quantiles',np.quantile(eigrel,[0,.1,.5,.9,1]))
np.savez('/work/calibrated_metric.npz',C=cov,U=u[:,::-1]*np.sqrt(e[::-1])[None,:],dual=lam)
