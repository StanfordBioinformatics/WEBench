# WHY: Construct the two attention operators and raw-patch projection from weights, then optimize their tensor factorizations.
import numpy as np
from scipy.linalg import svd, eigh
from scipy.optimize import minimize
from scipy.special import softmax
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
J=JG['J']
sc=np.r_[G['m1']*np.sqrt(np.pi-1), JG['linstd']*.5*np.sqrt(1-2/np.pi)]
Js=J*sc[None,:,None,None]
U,su,_=svd(Js.reshape(128,-1),full_matrices=False); U=U[:,:20]
V,sv,_=svd(Js.transpose(1,0,2,3).reshape(96,-1),full_matrices=False); V=V[:,:16]
Vc=V/sc[:,None]
print('Weighted channel retained energies',sum(su[:20]**2)/sum(su**2),sum(sv[:16]**2)/sum(sv**2))
M=np.einsum('oa,oiyx,ib->yxab',U,Js,V,optimize=True)
F=np.zeros((64,192))
for sample,(cy,cx) in enumerate([(2,2),(5,5)]):
    for ch in range(3):
        for y in range(3):
            for x in range(5):
                F[sample*32:(sample+1)*32,ch*64+(cy+y-1)*8+cx+x-2]=W['conv1_w'][:,ch,y,x]
evals,evecs=eigh(JG['Cpatch'])
floor=max(evals.max()*1e-8,1e-10)
evals=np.maximum(evals,floor)
R=(evecs*np.sqrt(evals))@evecs.T
Ri=(evecs/np.sqrt(evals))@evecs.T
Early=-.5*np.einsum('ia,ijyx->ajyx',Vc[32:],JG['L2'],optimize=True)
Fe=Early.transpose(0,2,3,1).reshape(-1,192)
cw=np.tile(np.linalg.norm(Vc[:32],axis=1),2)
Fw=cw[:,None]*(F@R)
Ew=Fe@R
both=np.vstack([Fw/np.linalg.norm(Fw), Ew/np.linalg.norm(Ew)])
_,svraw,vr=svd(both,full_matrices=False)
Vr=vr[:27].T
rawE=Vr.T@Ri
Fdec=F@R@Vr
EarlyCoef=np.einsum('ajyx,jk->akyx',Early,R@Vr,optimize=True)
L2coef=np.einsum('ojyx,jk->okyx',JG['L2'],R@Vr,optimize=True)
rcoef=np.einsum('ia,ikyx->akyx',Vc[32:],L2coef,optimize=True)
ff=L2coef.reshape(64,-1); rf=rcoef.reshape(16,-1)
decode2=(ff@rf.T)@np.linalg.inv(rf@rf.T+1e-9*np.eye(16))
print('Raw tensor projection retained energy',sum(svraw[:27]**2)/sum(svraw**2))
print('Conv1 metric-relative projection error',np.linalg.norm((F-Fdec@rawE)@R)/np.linalg.norm(F@R))
print('Early metric-relative projection error',np.linalg.norm((Fe-(Fe@R@Vr)@rawE)@R)/np.linalg.norm(Fe@R))
print('Early channel decode relative tensor error',np.linalg.norm(ff-decode2@rf)/np.linalg.norm(ff))
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel(); c=cc.ravel()
dy=r[None,:]-r[:,None]; dx=c[None,:]-c[:,None]
Tl=np.zeros((64,64,20,16))
valid=(abs(dy)<=6)&(abs(dx)<=6)
Tl[valid]=M[dy[valid]+6,dx[valid]+6]
Te=np.zeros((64,64,16,27))
valid=(abs(dy)<=1)&(abs(dx)<=1)
Te[valid]=EarlyCoef.transpose(2,3,0,1)[dy[valid]+1,dx[valid]+1]
Ts=[Te.reshape(4096,-1),Tl.reshape(4096,-1)]
norms=[np.sum(t*t) for t in Ts]
print('Early/late operator norm squared',norms)
# Shared smooth positional coordinates, orthogonalized for conditioning.
freq=sorted([(i,j) for i in range(8) for j in range(8) if i+j],key=lambda ij:(ij[0]**2+ij[1]**2,ij))
cand=np.column_stack([np.ones(64),r-3.5,c-3.5,(r-3.5)**2,(c-3.5)**2,(r-3.5)*(c-3.5)]+
                     [np.cos(np.pi*(r+.5)*i/8)*np.cos(np.pi*(c+.5)*j/8) for i,j in freq])
qz,_,_=svd(cand[:,1:]-cand[:,1:].mean(0),full_matrices=False)
# Include exact coordinate-polynomial span before lower-frequency DCT terms.
Zlist=[np.ones(64)]
for col in cand[:,1:].T:
    v=col.copy()
    for z in Zlist: v-=z*(z@v)/(z@z)
    if np.linalg.norm(v)>1e-7:
        Zlist.append(v/np.sqrt(np.mean(v*v)))
    if len(Zlist)==19: break
Z0=np.column_stack(Zlist)
pinz=np.linalg.pinv(Z0)
Qs=[]; Ks=[]; rng=np.random.default_rng(193)
for block in range(2):
    for my,mx in ([(-1,0),(1,0),(0,-1),(0,1)] if block==0 else
                  [(-1.6,-1.6),(-1.6,1.6),(1.6,-1.6),(1.6,1.6)]):
        sigma=.46 if block==0 else 2.4
        S=-((dy-my)**2+(dx-mx)**2)/(2*sigma*sigma)
        u,s,v=svd(pinz@S@pinz.T,full_matrices=False)
        q=u[:,:16]*np.sqrt(s[:16]); k=v[:16].T*np.sqrt(s[:16])
        q+=rng.normal(0,.005,q.shape); k+=rng.normal(0,.005,k.shape)
        Qs.append(q); Ks.append(k)
Qs=np.array(Qs); Ks=np.array(Ks)
nq=8*19*16; eye=np.eye(64).reshape(-1)
def pack(Q,K,Z): return np.r_[Q.ravel(),K.ravel(),Z[:,1:].ravel()]
def unpack(x):
    return x[:nq].reshape(8,19,16),x[nq:2*nq].reshape(8,19,16),np.column_stack([np.ones(64),x[2*nq:].reshape(64,18)])
def calc(x,grad=True):
    Q,K,Z=unpack(x)
    q=np.einsum('pi,hij->hpj',Z,Q); k=np.einsum('pi,hij->hpj',Z,K)
    A=softmax(np.einsum('hpi,hqi->hpq',q,k),axis=2)
    dA=np.zeros_like(A); losses=[]; Cs=[]
    for block in range(2):
        X=np.column_stack([eye,A[4*block:4*block+4].reshape(4,4096).T])
        C=np.linalg.solve(X.T@X+1e-6*np.eye(5),X.T@Ts[block])
        err=X@C-Ts[block]
        losses.append((np.sum(err*err)+1e-6*np.sum(C*C))/norms[block])
        Cs.append(C)
        dA[4*block:4*block+4]=(err@C[:, :].T)[:,1:].T.reshape(4,64,64)/norms[block]
    reg=2e-8
    loss=.5*sum(losses)+reg*(np.sum(Q*Q)+np.sum(K*K))
    if not grad: return loss,np.array(losses),A,Cs,Z
    dS=A*(dA-np.sum(dA*A,axis=2,keepdims=True))
    dq=np.einsum('hpq,hqi->hpi',dS,k); dk=np.einsum('hpq,hpi->hqi',dS,q)
    dQ=np.einsum('pi,hpj->hij',Z,dq)+2*reg*Q
    dK=np.einsum('pi,hpj->hij',Z,dk)+2*reg*K
    dZ=np.einsum('hpj,hij->pi',dq,Q)+np.einsum('hpj,hij->pi',dk,K)
    return loss,pack(dQ,dK,dZ)
x=pack(Qs,Ks,Z0)
print('Initial operator losses',calc(x,False)[1])
res=minimize(calc,x,jac=True,method='L-BFGS-B',
             options={'maxiter':1000,'maxcor':20,'ftol':1e-10,'gtol':1e-7})
loss,losses,A,Cs,Z=calc(res.x,False)
Q,Kq,Z=unpack(res.x)
print('Final operator losses',losses,'iterations',res.nit)
np.savez('/work/two_stage_factors.npz',U=U,Vc=Vc,rawE=rawE,Fdec=Fdec,F=F,
         decode2=decode2,Q=Q,K=Kq,Z=Z,A=A,Ce=Cs[0].reshape(5,16,27),
         Cl=Cs[1].reshape(5,20,16),losses=losses,EarlyCoef=EarlyCoef,
         L2coef=L2coef,scales=sc)
# Save optimization inputs for weight-only refinement if necessary.
np.savez('/work/two_stage_objective.npz',Te=Ts[0],Tl=Ts[1],norms=norms)
