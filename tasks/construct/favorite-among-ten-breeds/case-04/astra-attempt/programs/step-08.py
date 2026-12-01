# WHY: Factor folded convolution coefficient tensors into the 16 pointwise
# filters and a nonnegative spatial decoder. The loss compares weights only.
import numpy as np, sys
sys.path.insert(0,'/work')
from weight_design import spatial_metric
W=np.load('/work/source_weights.npz')
F=np.load('/work/front.npz'); L=np.load('/work/late_factors.npz')
A=L['K54'].reshape(128,48,27); C=F['C3']; P=L['k4']
coords=np.array([(y,x) for y in [-1,0,1] for x in range(-4,5)])
Cs=spatial_metric(coords)
H=P@C@P.T
B=np.einsum('oip,ij,rj,pq->orq',A,C,P,Cs,optimize=True)
# The DC anchor is another coefficient-space reconstruction term.
anchor=.08
Hs=Cs+anchor*np.ones_like(Cs)
B+=anchor*(L['Ddc']@H)[:,:,None]
Kdc=A.sum(2)
corr=Kdc@C@P.T
corr/=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',Kdc,C,Kdc)[:,None]*
                        np.diag(H)[None,:],1e-12))
mask=np.zeros((128,16),bool)
for i in range(128):
    idx=np.argsort(-corr[i])[:5]
    mask[i,idx[corr[i,idx]>.15]]=True
    mask[i,L['Ddc'][i]>0]=True
# ADMM solves the convex nonnegative coefficient-factorization problem.
eh,uh=np.linalg.eigh(H)
es,us=np.linalg.eigh(Hs)
rho=.035*max(eh)*max(es)
den=eh[:,None]*es[None,:]+rho
def solve(Q):
    q=np.einsum('ar,oap,pb->orb',uh,Q,us,optimize=True)
    q/=den[None,:,:]
    return np.einsum('ar,orb,pb->oap',uh,q,us,optimize=True)
sp=np.exp(-coords[:,0]**2/1.5-coords[:,1]**2/8)
sp/=sp.sum()
Z=L['Ddc'][:,:,None]*sp[None,None,:]
U=np.zeros_like(Z)
for it in range(1500):
    X=solve(B+rho*(Z-U))
    Zold=Z
    Z=np.maximum(X+U,0)*mask[:,:,None]
    U+=X-Z
    if it in [0,99,399,1499]:
        E=A-np.einsum('orp,ri->oip',Z,P)
        loss=np.einsum('oip,ij,pq,ojq->',E,C,Cs,E,optimize=True)
        base=np.einsum('oip,ij,pq,ojq->',A,C,Cs,A,optimize=True)
        print('iteration',it+1,'relative coefficient error',np.sqrt(loss/base),
              'constraint residual',np.linalg.norm(X-Z)/max(np.linalg.norm(Z),1e-12))
    if it>100 and np.linalg.norm(Z-Zold)<1e-7*max(np.linalg.norm(Z),1e-12):
        print('converged iteration',it+1); break
D5=Z.reshape(128,16,3,9)
print('decoder support per source channel',np.quantile((Z.sum(2)>1e-5).sum(1),[0,.5,1]))
print('decoder row-sum quantiles',np.round(np.quantile(Z.sum((1,2)),[0,.1,.5,.9,1]),3))
print('spatial decoder mass',np.round(Z.sum((0,1)).reshape(3,9),3))
np.savez('/work/spatial_decoder.npz',D5=D5,mask=mask)
