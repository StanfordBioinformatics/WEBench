# WHY: Estimate common fc1 weight shifts using a uniform-plus-noise model of weight residuals.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import kurtosis
w=np.load('/work/source_weights.npz'); A=w['fc1_w']; V=w['fc2_w']
m=A.mean(1); Ac=A-m[:,None]
U,S,VT=np.linalg.svd(Ac,full_matrices=False)
out={}
for k in [0,3,6,8,12]:
    R=A-(U[:,:k]*S[:k])@VT[:k]
    Rc=R-R.mean(1,keepdims=True)
    def loss(par):
        r,sd=np.exp(par)
        den=(ndtr((Rc+r)/sd)-ndtr((Rc-r)/sd))/(2*r)
        return -np.log(np.maximum(den,1e-250)).sum()
    fit=minimize(loss,np.log([.08,.02]),method='Nelder-Mead',
                 options={'maxiter':300,'xatol':1e-8})
    r,sd=np.exp(fit.x)
    loc=[]
    for row,mean in zip(R,m):
        def nl(z):
            den=(ndtr((row-z+r)/sd)-ndtr((row-z-r)/sd))/(2*r)
            return -np.log(np.maximum(den,1e-250)).sum()
        z=minimize_scalar(nl,bounds=(mean-.03,mean+.03),method='bounded',
                          options={'xatol':1e-10}).x
        loc.append(z)
    loc=np.array(loc)
    out[f'loc{k}']=loc
    print('rank',k,'resid std',Rc.std(),'kurtosis',kurtosis(Rc.ravel()),
          'uniform radius',r,'gaussian sd',sd,'location change std',(loc-m).std())
    print('corr with fc2 rows',np.round([np.corrcoef(loc,V[j])[0,1] for j in range(12)],4))
np.savez('/work/fc1_location_estimates.npz',**out)
