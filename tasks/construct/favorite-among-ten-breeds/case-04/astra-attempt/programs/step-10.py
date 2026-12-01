# WHY: Improve the coefficient factorization with alternating linear algebra and
# nonnegative coefficient solves; every loss is a weight-tensor reconstruction.
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,'/work')
from weight_design import spatial_metric
code=r'''
import numpy as np
from weight_design import spatial_metric

def decoder_fit(A,C,P,Ddc,mask,start=None,iterations=700):
    coords=np.array([(y,x) for y in [-1,0,1] for x in range(-4,5)])
    Cs=spatial_metric(coords)
    H=P@C@P.T
    B=np.einsum('oip,ij,rj,pq->orq',A,C,P,Cs,optimize=True)
    anchor=.08
    Hs=Cs+anchor*np.ones_like(Cs)
    B+=anchor*(Ddc@H)[:,:,None]
    eh,uh=np.linalg.eigh(H); es,us=np.linalg.eigh(Hs)
    rho=.035*max(eh)*max(es)
    den=eh[:,None]*es[None,:]+rho
    def solve(Q):
        q=np.einsum('ar,oap,pb->orb',uh,Q,us,optimize=True)
        q/=den[None,:,:]
        return np.einsum('ar,orb,pb->oap',uh,q,us,optimize=True)
    if start is None:
        sp=np.exp(-coords[:,0]**2/1.5-coords[:,1]**2/8); sp/=sp.sum()
        Z=Ddc[:,:,None]*sp[None,None,:]
    else: Z=start.copy()
    U=np.zeros_like(Z)
    for it in range(iterations):
        X=solve(B+rho*(Z-U))
        Zold=Z
        Z=np.maximum(X+U,0)*mask[:,:,None]
        U+=X-Z
        if it>100 and np.linalg.norm(Z-Zold)<1e-7*max(np.linalg.norm(Z),1e-12):
            break
    return Z

def coeff_error(A,C,P,Z,importance=None):
    Cs=spatial_metric([(y,x) for y in [-1,0,1] for x in range(-4,5)])
    E=A-np.einsum('orp,ri->oip',Z,P)
    if importance is None: importance=np.ones(len(A))
    loss=np.einsum('o,oip,ij,pq,ojq->',importance,E,C,Cs,E,optimize=True)
    base=np.einsum('o,oip,ij,pq,ojq->',importance,A,C,Cs,A,optimize=True)
    return np.sqrt(loss/base)
'''
Path('/work/late_decoder.py').write_text(code)
exec(code)
F=np.load('/work/front.npz'); L=np.load('/work/late_factors.npz')
A=L['K54'].reshape(128,48,27); C=F['C3']
P=L['k4'].copy(); P0=P.copy(); Ddc=L['Ddc'].copy()
center0=L['b4']+P.sum(1)
H=P@C@P.T; Kdc=A.sum(2)
corr=Kdc@C@P.T
corr/=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',Kdc,C,Kdc)[:,None]*
                        np.diag(H)[None,:],1e-12))
mask=np.zeros((128,16),bool)
for i in range(128):
    idx=np.argsort(-corr[i])[:5]
    mask[i,idx[corr[i,idx]>.15]]=True
    mask[i,Ddc[i]>0]=True
Z=decoder_fit(A,C,P,Ddc,mask)
imp=F['imp5']; imp/=imp.mean()
Cs=spatial_metric([(y,x) for y in [-1,0,1] for x in range(-4,5)])
print('initial decoder tensor error',coeff_error(A,C,P,Z,imp))
n0=np.sqrt(np.einsum('ri,ij,rj->r',P0,C,P0))
for step in range(4):
    Hc=np.einsum('o,orp,pq,osq->rs',imp,Z,Cs,Z,optimize=True)
    Bc=np.einsum('o,orp,pq,oiq->ri',imp,Z,Cs,A,optimize=True)
    ridge=.3*np.trace(Hc)/16
    Pnew=np.linalg.solve(Hc+ridge*np.eye(16),Bc+ridge*P0)
    P=.65*Pnew+.35*P
    n=np.sqrt(np.einsum('ri,ij,rj->r',P,C,P))
    scale=n/n0
    P/=scale[:,None]
    Z*=scale[None,:,None]
    Ddc*=scale[None,:]
    Z=decoder_fit(A,C,P,Ddc,mask,start=Z,iterations=650)
    print('refinement',step+1,'tensor error',coeff_error(A,C,P,Z,imp),
          'prototype cosine range',
          np.round(np.quantile(np.einsum('ri,ij,rj->r',P,C,P0)/(n0*n0),[0,.5,1]),3))
b4=center0-P.sum(1)
PG=P@C@P.T
R=PG/np.sqrt(np.diag(PG)[:,None]*np.diag(PG)[None,:])
C4=(np.pi-1)*(.7*R+.3*R*R)+1e-5*np.eye(16)
np.savez('/work/spatial_decoder.npz',D5=Z.reshape(128,16,3,9),mask=mask,
         k4=P,b4=b4,C4=C4,prototype0=P0)
