# WHY: Solve regularized equations between bias arrays and DC weight matrices, solely to obtain parameter-derived centering directions.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
centers={}
details={}
for l in range(2,7):
    A=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=full
    b=W[f'conv{l}_b']
    z=A.sum(1)
    # Shared offset is another parameter of the bias/DC equation, not a network evaluation.
    coef=np.linalg.lstsq(np.stack([-z,np.ones_like(z)],1),b,rcond=None)[0]
    mu0=float(coef[0]); beta0=float(coef[1])
    print('layer',l,'shared coefficients',np.round(coef,4))
    scale=np.mean(np.sum(A*A,axis=0))
    for r in [.1,.3,1.0]:
        lam=r*scale
        M=np.concatenate([A,np.sqrt(lam)*np.eye(A.shape[1])],axis=0)
        y=np.r_[-b+beta0,np.ones(A.shape[1])*mu0*np.sqrt(lam)]
        fit=lsq_linear(M,y,bounds=(max(.02,mu0*.25),mu0*2.0),tol=1e-12)
        mu=fit.x
        residual=b+A@mu
        print(' ridge',r,'center percentiles',np.round(np.percentile(mu,[0,10,50,90,100]),3),
              'remaining bias std',round(float(np.std(residual)),4))
        if r==.3:
            centers[f'c{l-1}']=mu
            details[f'beta{l}']=residual
    details[f'prior{l-1}']=np.array(mu0)
np.savez('/work/parameter_centers.npz',**centers,**details)
