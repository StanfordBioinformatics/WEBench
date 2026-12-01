import numpy as np
from scipy.optimize import nnls
def sparse_decode(raw,basis,metric,top=6,penalty=2.):
    x=raw.reshape(len(raw),-1); y=basis.reshape(len(basis),-1)
    xx=np.einsum("ij,jk,ik->i",x,metric,x)
    yy=y@metric@y.T; xy=x@metric@y.T
    sy=np.sqrt(np.maximum(np.diag(yy),1e-12))
    D=np.zeros((len(x),len(y)))
    for i in range(len(x)):
        corr=xy[i]/sy
        ids=np.argsort(corr)[-top:]
        ids=ids[corr[ids]>0]
        if len(ids)==0: continue
        H=yy[np.ix_(ids,ids)]+1e-9*np.eye(len(ids))
        R=np.linalg.cholesky(H)
        target=np.linalg.solve(R,xy[i,ids])
        d=nnls(R.T,target)[0]
        if d@sy[ids]>np.sqrt(xx[i]):
            d=nnls(np.vstack([R.T,np.sqrt(penalty)*sy[ids]]),
                   np.r_[target,np.sqrt(penalty*xx[i])])[0]
        D[i,ids]=d
    err=x-D@y
    rel=np.sqrt(np.einsum("ij,jk,ik->",err,metric,err)/xx.sum())
    defect=np.maximum(D@sy-np.sqrt(xx),0)/np.sqrt(np.maximum(xx,1e-12))
    return D,rel,defect
