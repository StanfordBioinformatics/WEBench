# WHY: Factor the new weight operators into positional attention, using only tensor reconstruction objectives.
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.linalg import svd
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/two_stage_factors.npz')
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel();c=cc.ravel()
dy=r[None,:]-r[:,None];dx=c[None,:]-c[:,None]
Te=np.zeros((64,64,23,20)); valid=(abs(dy)<=2)&(abs(dx)<=2)
Te[valid]=G['early'].transpose(2,3,0,1)[dy[valid]+2,dx[valid]+2]
Tl=np.zeros((64,64,20,16));valid=(abs(dy)<=6)&(abs(dx)<=6)
Tl[valid]=G['late'][dy[valid]+6,dx[valid]+6]
Ts=[Te.reshape(4096,-1),Tl.reshape(4096,-1)]
norms=[np.sum(t*t) for t in Ts]
for t,n in zip(Ts,norms):
    s=svd(t,compute_uv=False)
    print('Spatial rank energy',np.cumsum(s[:6]**2)/n)
nq=8*19*16; eye=np.eye(64).reshape(-1)
def pack(Q,K,Z): return np.r_[Q.ravel(),K.ravel(),Z[:,1:].ravel()]
def unpack(x):
    return x[:nq].reshape(8,19,16),x[nq:2*nq].reshape(8,19,16),np.column_stack([np.ones(64),x[2*nq:].reshape(64,18)])
def calc(x,grad=True):
    Q,K,Z=unpack(x)
    q=np.einsum('pi,hij->hpj',Z,Q); k=np.einsum('pi,hij->hpj',Z,K)
    A=softmax(np.einsum('hpi,hqi->hpq',q,k),axis=2)
    dA=np.zeros_like(A);losses=[];Cs=[]
    for b in range(2):
        X=np.column_stack([eye,A[4*b:4*b+4].reshape(4,4096).T])
        C=np.linalg.solve(X.T@X+2e-6*np.eye(5),X.T@Ts[b])
        err=X@C-Ts[b]
        losses.append((np.sum(err*err)+2e-6*np.sum(C*C))/norms[b])
        Cs.append(C)
        dA[4*b:4*b+4]=(err@C.T)[:,1:].T.reshape(4,64,64)/norms[b]
    reg=2e-8
    loss=.5*sum(losses)+reg*(np.sum(Q*Q)+np.sum(K*K))
    if not grad:return loss,np.array(losses),A,Cs,Z
    dS=A*(dA-np.sum(dA*A,axis=2,keepdims=True))
    dq=np.einsum('hpq,hqi->hpi',dS,k);dk=np.einsum('hpq,hpi->hqi',dS,q)
    dQ=np.einsum('pi,hpj->hij',Z,dq)+2*reg*Q
    dK=np.einsum('pi,hpj->hij',Z,dk)+2*reg*K
    dZ=np.einsum('hpj,hij->pi',dq,Q)+np.einsum('hpj,hij->pi',dk,K)
    return loss,pack(dQ,dK,dZ)
x=pack(F['Q'],F['K'],F['Z'])
print('Initial group-3 tensor losses',calc(x,False)[1])
res=minimize(calc,x,jac=True,method='L-BFGS-B',
             options={'maxiter':1400,'maxcor':20,'ftol':2e-10,'gtol':1e-7})
loss,losses,A,Cs,Z=calc(res.x,False); Q,Kq,Z=unpack(res.x)
Ce=Cs[0].reshape(5,23,20); Cl=Cs[1].reshape(5,20,16)
# A head has 16 value coordinates; truncate only the early 23x20 maps.
Ce_full=Ce.copy()
for h in range(1,5):
    u,s,v=svd(Ce[h],full_matrices=False)
    Ce[h]=(u[:,:16]*s[:16])@v[:16]
pred=Ce[0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',A[:4],Ce[1:])
rankloss=np.sum((pred.reshape(4096,-1)-Ts[0])**2)/norms[0]
print('Final group-3 losses',losses,'early after value-rank truncation',rankloss,'iterations',res.nit)
print('Coefficient norms',np.linalg.norm(Ce.reshape(5,-1),axis=1),np.linalg.norm(Cl.reshape(5,-1),axis=1))
np.savez('/work/group3_factors.npz',Q=Q,K=Kq,Z=Z,A=A,Ce=Ce,Cl=Cl,losses=losses,rankloss=rankloss)
np.savez('/work/group3_objective.npz',Te=Ts[0],Tl=Ts[1],norms=norms)
