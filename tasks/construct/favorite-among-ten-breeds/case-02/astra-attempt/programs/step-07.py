# WHY: Refine centering directions by least squares between kernel sums and biases, with a shared bias coordinate.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz'); a=np.load('/work/algebraic_parts.npz')
out={k:a[k] for k in a.files}
betas={}
for layer in range(2,7):
    k=a[f'k{layer}']; b=z[f'conv{layer}_b']
    m0=a[f'm{layer-1}']
    lam=.035*np.trace(k.T@k)/k.shape[1]
    # The common bias is weakly regularized toward the overdetermined first-layer estimate.
    regbeta=.5
    mat=np.vstack([np.c_[k,-np.ones(len(b))],
                   np.c_[np.sqrt(lam)*np.eye(k.shape[1]),np.zeros(k.shape[1])],
                   np.r_[np.zeros(k.shape[1]),np.sqrt(regbeta)][None,:]])
    rhs=np.r_[-b,np.full(k.shape[1],np.sqrt(lam)*np.median(m0)),-.08*np.sqrt(regbeta)]
    lo=np.r_[np.full(k.shape[1],.015),-.5]
    hi=np.r_[np.full(k.shape[1],np.inf),.5]
    sol=lsq_linear(mat,rhs,bounds=(lo,hi),tol=1e-11).x
    out[f'm{layer-1}']=sol[:-1]
    betas[f'beta{layer}']=sol[-1]
    print('layer',layer,'shared bias',sol[-1],
          'center direction quantiles',np.percentile(sol[:-1],[0,25,50,75,100]),
          'residual RMS',np.sqrt(np.mean((k@sol[:-1]+b-sol[-1])**2)))
np.savez('/work/centered_parts.npz',**out,**betas)
