# WHY: Check whether class-aligned Gram anomalies are specific to conv3 rather than ordinary features of the frozen layers.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
P6=F@W['fc1_w'];P5=P6@D['C6'];P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return G/d[:,None]/d[None,:]
def inspect(name,A,L,P):
    P=P-P.mean(0);P=P/np.linalg.norm(P,axis=1,keepdims=True)
    R=corr(A@A.T);B=corr(L.T@L);n=R.shape[0]
    X=np.stack([np.eye(n).ravel(),B.ravel(),(B@B).ravel()],1)
    coef=np.linalg.lstsq(X,R.ravel(),rcond=None)[0]
    E=(X@coef).reshape(n,n)
    residual=np.einsum('ij,jk,ik->i',P,R-E,P)
    reference=np.einsum('ij,jk,ik->i',P,E,P)
    outer=np.stack([np.outer(p,p).ravel() for p in P],axis=1)
    co=np.linalg.lstsq(np.c_[X,outer],R.ravel(),rcond=None)[0][3:]
    print(name)
    print('relative residual',np.round(residual/reference,3),'lowest',np.argsort(residual/reference)[:5])
    print('class coefficients',np.round(co,3))
inspect('frozen conv6',W['conv6_w'].reshape(128,-1),W['fc1_w'],P6)
inspect('frozen conv5',W['conv5_w'].reshape(128,-1),D['C6'],P5)
L=D['C5']@(np.eye(96)+.5*D['C4'])
A3=W['conv3_w']
inspect('conv3 full',A3.reshape(96,-1),L,P3)
inspect('conv3 DC',A3.mean((2,3)),L,P3)
inspect('conv3 spatially centered',(A3-A3.mean((2,3),keepdims=True)).reshape(96,-1),L,P3)
for mu in (0.,.25,.5,.75,1.):
    # A fixed interpolation of Gram matrices changes only the algebraic spatial weighting.
    B=A3-mu*A3.mean((2,3),keepdims=True)
    P=P3/np.linalg.norm(P3,axis=1,keepdims=True)
    R=corr(B.reshape(96,-1)@B.reshape(96,-1).T)
    E=corr(L.T@L)
    ratio=np.einsum('ij,jk,ik->i',P,R,P)/np.einsum('ij,jk,ik->i',P,E,P)
    print('spatial DC removal',mu,'ratios',np.round(ratio,3),'lowest',np.argsort(ratio)[:5])
