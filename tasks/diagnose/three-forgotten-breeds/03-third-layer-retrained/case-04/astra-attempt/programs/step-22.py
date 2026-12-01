# WHY: Fit algebraic Gram-matrix relationships between weight tensors and inspect class-aligned residuals.
import numpy as np
from scipy.optimize import lsq_linear
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
P=D['half_res'];P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
A=W['conv3_w'].reshape(96,-1)
def correlation(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return G/d[:,None]/d[None,:]
R=correlation(A@A.T)
C4=D['C4']
L=D['C5']@(np.eye(96)+.5*C4)
B=correlation(L.T@L)
Bfull0=np.einsum('oihw,ojhw->ij',W['conv5_w'],W['conv5_w'])
Bfull=correlation((np.eye(96)+.5*C4).T@Bfull0@(np.eye(96)+.5*C4))
B4=correlation(C4.T@C4)
bases=[np.eye(96), B, B@B, Bfull, Bfull@Bfull, B4]
for inds in ([0,1],[0,1,2],[0,3],[0,1,3],[0,1,3,5],[0,1,2,3,4,5]):
    design=np.stack([bases[k].ravel() for k in inds],axis=1)
    coef=np.linalg.lstsq(design,R.ravel(),rcond=None)[0]
    E=(design@coef).reshape(96,96)
    resid=np.einsum('ij,jk,ik->i',P,R-E,P)
    expected=np.einsum('ij,jk,ik->i',P,E,P)
    print('bases',inds,'coef',np.round(coef,3))
    print('relative residual',np.round(resid/np.maximum(expected,.1),3),'lowest',np.argsort(resid/np.maximum(expected,.1))[:5])
# Decode neighbor-bias consistency as a separate weight-only reference.
for reg in (.1,1.,10.):
    X=np.vstack([C4,np.sqrt(reg)*np.eye(96)])
    t=np.r_[-W['conv4_b'],np.full(96,1.1*np.sqrt(reg))]
    fit=lsq_linear(X,t,bounds=(.2,2.5))
    print('neighbor bias fit',reg,'residual',np.linalg.norm(C4@fit.x+W['conv4_b']),
          'range',fit.x.min(),fit.x.max())
    v=fit.x-fit.x.mean()
    print('class alignment',np.round(P@v,3))
