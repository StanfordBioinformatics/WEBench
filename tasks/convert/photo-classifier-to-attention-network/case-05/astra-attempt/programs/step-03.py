# WHY: Estimate bias-cancelling channel directions from convolution matrices and bias vectors only.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
centers={}
for l in range(1,7):
    w=W[f'conv{l}_w']; b=W[f'conv{l}_b']
    if l==4:
        v=np.zeros((96,96,3,3))
        for g in range(4): v[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
        w=v
    # Mean boundary occupancy of a spatially constant channel direction.
    nout={1:32,2:16,3:16,4:8,5:8,6:8}[l]
    nin={1:64,2:32,3:16,4:8,5:8,6:8}[l]
    stride=2 if l<3 else 1
    dilation=2 if l==3 else 1
    kh,kw=w.shape[2:]
    fy=np.array([np.mean((np.arange(nout)*stride+(j-kh//2)*dilation>=0)&
                        (np.arange(nout)*stride+(j-kh//2)*dilation<nin)) for j in range(kh)])
    fx=np.array([np.mean((np.arange(nout)*stride+(j-kw//2)*dilation>=0)&
                        (np.arange(nout)*stride+(j-kw//2)*dilation<nin)) for j in range(kw)])
    D=np.einsum('oiyx,y,x->oi',w,fy,fx)
    s=D.sum(1)
    scalar=-s@b/(s@s)
    corr=np.corrcoef(s,b)[0,1]
    scale=np.linalg.norm(D,'fro')/np.sqrt(D.shape[1])
    prior=np.full(D.shape[1],max(scalar,.05)) if l>1 else np.full(3,scalar)
    lam=0.5*scale
    m=lsq_linear(np.vstack([D,lam*np.eye(D.shape[1])]),
                 np.concatenate([-b,lam*prior]),
                 bounds=(0,np.inf) if l>1 else (-2,2),tol=1e-12).x
    centers[f'm{l-1}']=m
    centers[f'D{l}']=D
    print(l,'scalar',round(float(scalar),4),'bias/rowsum corr',round(float(corr),4),
          'relative residual',round(float(np.linalg.norm(D@m+b)/np.linalg.norm(b)),3),
          'center quantiles',np.round(np.quantile(m,[0,.1,.5,.9,1]),3))
    if l==1: print('input channel centering direction',m)
np.savez('/work/bias_geometry.npz',**centers)
