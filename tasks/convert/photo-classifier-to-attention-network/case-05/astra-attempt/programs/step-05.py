# WHY: Factor a weight-derived spatial operator into target attention kernels; no images or network outputs are used.
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.linalg import svd
K=np.load('/work/kernel_geometry.npz')['K']
U=svd(K.reshape(128,-1),full_matrices=False)[0][:,:20]
V=svd(K.transpose(1,0,2,3).reshape(32,-1),full_matrices=False)[0][:,:12]
M=np.einsum('oa,oiyx,ib->yxab',U,K,V,optimize=True)
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel(); c=cc.ravel()
dy=r[None,:]-r[:,None]; dx=c[None,:]-c[:,None]
T=np.zeros((64,64,20,12))
valid=(dy+6>=0)&(dy+6<M.shape[0])&(dx+6>=0)&(dx+6<M.shape[1])
T[valid]=M[dy[valid]+6,dx[valid]+6]
T=T.reshape(4096,240)
tnorm=np.sum(T*T)
print('Finite-grid operator norm squared',tnorm)
s=svd(T,compute_uv=False)
print('Unconstrained spatial rank energy',np.cumsum(s[:8]**2)/tnorm)
# A 23-dimensional smooth initial positional subspace; optimization may alter it.
freq=sorted([(i,j) for i in range(8) for j in range(8) if i+j],key=lambda ij:(ij[0]**2+ij[1]**2,ij))
Z0=np.column_stack([np.ones(64)]+[np.cos(np.pi*(r+.5)*i/8)*np.cos(np.pi*(c+.5)*j/8) for i,j in freq[:23]])
Z0[:,1:]/=np.sqrt(np.mean(Z0[:,1:]**2,axis=0))
pinz=np.linalg.pinv(Z0)
rng=np.random.default_rng(817)
Qs=[]; Ks=[]
for my,mx in [(-1.6,-1.6),(-1.6,1.6),(1.6,-1.6),(1.6,1.6)]:
    S=-((dy-my)**2+(dx-mx)**2)/(2*2.4**2)
    B=pinz@S@pinz.T
    u,s,v=svd(B,full_matrices=False)
    q=u[:,:16]*np.sqrt(s[:16])[None,:]
    k=v[:16].T*np.sqrt(s[:16])[None,:]
    q+=rng.normal(0,.008,q.shape); k+=rng.normal(0,.008,k.shape)
    Qs.append(q); Ks.append(k)
Qs=np.array(Qs); Ks=np.array(Ks)
eye=np.eye(64).reshape(-1)
nq=4*24*16
def pack(Q,K,Z,joint): return np.concatenate([Q.ravel(),K.ravel(),Z[:,1:].ravel()] if joint else [Q.ravel(),K.ravel()])
def unpack(x,joint):
    Q=x[:nq].reshape(4,24,16); K=x[nq:2*nq].reshape(4,24,16)
    Z=np.column_stack([np.ones(64),x[2*nq:].reshape(64,23)]) if joint else Z0
    return Q,K,Z
def calc(x,joint,grad=True):
    Q,K,Z=unpack(x,joint)
    q=np.einsum('pi,hij->hpj',Z,Q)
    k=np.einsum('pi,hij->hpj',Z,K)
    A=softmax(np.einsum('hpi,hqi->hpq',q,k),axis=2)
    X=np.column_stack([eye,A.reshape(4,4096).T])
    lam=1e-7
    G=X.T@X+lam*np.eye(5)
    B=X.T@T
    C=np.linalg.solve(G,B)
    R=X@C-T
    loss=(np.sum(R*R)+lam*np.sum(C*C))/tnorm
    reg=1e-8
    loss+=reg*(np.sum(Q*Q)+np.sum(K*K))
    if not grad: return loss,A,C,Z
    dX=2*(R@C.T)/tnorm
    dA=dX[:,1:].T.reshape(4,64,64)
    dS=A*(dA-np.sum(dA*A,axis=2,keepdims=True))
    dq=np.einsum('hpq,hqi->hpi',dS,k)
    dk=np.einsum('hpq,hpi->hqi',dS,q)
    dQ=np.einsum('pi,hpj->hij',Z,dq)+2*reg*Q
    dK=np.einsum('pi,hpj->hij',Z,dk)+2*reg*K
    dZ=np.einsum('hpj,hij->pi',dq,Q)+np.einsum('hpj,hij->pi',dk,K)
    return loss,pack(dQ,dK,dZ,joint)
x=pack(Qs,Ks,Z0,False)
print('Initial relative tensor loss',calc(x,False,False)[0])
res=minimize(lambda x:calc(x,False),x,jac=True,method='L-BFGS-B',
             options={'maxiter':450,'maxcor':20,'ftol':2e-10,'gtol':1e-7})
print('Fixed-position result',res.fun,'iterations',res.nit,res.message)
Q,Kq,Z=unpack(res.x,False)
x=pack(Q,Kq,Z,True)
res2=minimize(lambda x:calc(x,True),x,jac=True,method='L-BFGS-B',
              options={'maxiter':450,'maxcor':20,'ftol':2e-10,'gtol':1e-7})
print('Joint-position result',res2.fun,'iterations',res2.nit,res2.message)
Q,Kq,Z=unpack(res2.x,True)
loss,A,C,Z=calc(res2.x,True,False)
np.savez('/work/attention_factorization.npz',U=U,V=V,Q=Q,K=Kq,Z=Z,A=A,
         C=C.reshape(5,20,12),relative_weight_loss=loss)
print('Head kernel ranges',[(float(a.min()),float(a.max())) for a in A])
print('Coefficient norms',np.linalg.norm(C,axis=1))
