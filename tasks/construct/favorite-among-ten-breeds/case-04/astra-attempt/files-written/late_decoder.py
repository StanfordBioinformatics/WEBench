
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
