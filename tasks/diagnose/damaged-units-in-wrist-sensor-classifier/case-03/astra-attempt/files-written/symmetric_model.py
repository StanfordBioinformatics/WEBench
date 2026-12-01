import numpy as np
from scipy.linalg import solve_sylvester
from spectral_model import spectral_prior
Z=np.load('/work/reconstruction_data.npz');A=Z['A'];A0=Z['A0']
def sym_prior(train,nf,ridge,psd,cross,center):
    out=spectral_prior(train,4,.01,False,False)
    groups=[np.r_[np.arange(nf),48+np.arange(nf)]] if cross else [np.arange(nf),48+np.arange(nf)]
    for ix in groups:
        X=A0[np.ix_(train,ix)];Y=A[np.ix_(train,ix)]
        xm=X.mean(0)*center;ym=Y.mean(0)*center
        X=X-xm;Y=Y-ym
        G=X.T@X; H=X.T@Y
        Q=solve_sylvester(G+ridge*np.eye(len(ix)),G+ridge*np.eye(len(ix)),H+H.T+2*ridge*np.eye(len(ix)))
        if psd:
            ev,U=np.linalg.eigh(Q); Q=(U*np.maximum(ev,0))@U.T
        out[:,ix]=(A0[:,ix]-xm)@Q+ym
    return out
