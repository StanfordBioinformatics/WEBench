# WHY: Build a pooled, downstream-weighted factorization and decompose its
# second-order weight tensor. No inputs or network activations are computed.
import numpy as np
from scipy.linalg import eigh, expm, expm_frechet
from scipy.optimize import minimize
from scipy.special import ndtr
D0=np.load("/work/analysis.npz")
A,b,F=D0["A"],D0["b"],D0["F"]
C=np.load("/work/moment_constants.npz")
ga,be,q,phi,P=[C[k] for k in ["gamma","beta","q","phi","P"]]
N=A/np.linalg.norm(A,axis=1)[:,None]
G=N@N.T
# Exact pooling geometry, with identity spatial metric.
Np=np.einsum("ict,tr->icr",N.reshape(128,128,7),P).reshape(128,-1)/8
Gp=Np@Np.T
# Positive-definite downstream metric; diagonal term retains all hidden units.
F2=np.asarray(W["fc2_w"],float)
F2=F2-F2.mean(axis=0,keepdims=True)
H2=F2.T@F2
H=(H2+np.diag(np.diag(H2)))/2
he,hv=eigh(H)
Hs=(hv*np.sqrt(he))@hv.T
Hi=(hv/np.sqrt(he))@hv.T
D=F*(ga*q)
ge,gv=eigh(Gp)
Gs=(gv*np.sqrt(np.maximum(ge,0)))@gv.T
U,s,V=np.linalg.svd(Hs@D@Gs,full_matrices=False)
E=Hi@U[:,:12]
P0=U[:,:12].T@Hs@D
pe,pv=eigh(P0@G@P0.T)
Ps=(pv*np.sqrt(pe))@pv.T
Pi=(pv/np.sqrt(pe))@pv.T
B=E@Ps
Tmix=Pi@P0
print("linear fraction retained",sum(s[:12]**2)/sum(s**2))
print("local whitening residual",np.linalg.norm(Tmix@G@Tmix.T-np.eye(12)))
Rsrc=G@Tmix.T
D2=F*(ga*phi)
Q=np.einsum("ai,ij,ik->ajk",D2,Rsrc,Rsrc)
Hsmall=B.T@H@B
T=np.einsum("la,ajk->ljk",B.T@H,Q)
T=(T+T.transpose(0,2,1)+T.transpose(1,0,2)+T.transpose(1,2,0)+T.transpose(2,0,1)+T.transpose(2,1,0))/6
qtotal=np.einsum("ai,ab,bj,ij->",D2,H,D2,G**2)
qproj=np.einsum("ajk,ab,bjk->",Q,H,Q)
print("quadratic full and input-projected squared norm",qtotal,qproj)
idx=np.triu_indices(12,1)
def objective(theta,R0):
    S=np.zeros((12,12)); S[idx]=theta; S[(idx[1],idx[0])]=-theta
    ER=expm(S); R=ER@R0
    c=np.einsum("abc,ja,jb,jc->j",T,R,R,R)
    d=np.einsum("ja,ab,jb->j",R,Hsmall,R)
    val=np.sum(c*c/d)
    dc=3*np.einsum("abc,jb,jc->ja",T,R,R)
    dd=2*R@Hsmall
    grad=2*(c/d)[:,None]*dc-(c*c/(d*d))[:,None]*dd
    GS=expm_frechet(S.T,grad@R0.T,compute_expm=False)
    return -val, -(GS[idx]-GS[(idx[1],idx[0])])
rng=np.random.default_rng(42)
best=None
for run in range(12):
    R0=np.eye(12) if run==0 else np.linalg.qr(rng.normal(size=(12,12)))[0]
    opt=minimize(objective,np.zeros(66),args=(R0,),jac=True,method="L-BFGS-B",
                 options={"maxiter":350,"ftol":1e-11,"gtol":1e-7})
    S=np.zeros((12,12));S[idx]=opt.x;S[(idx[1],idx[0])]=-opt.x
    R=expm(S)@R0
    if best is None or opt.fun<best[0]:best=(opt.fun,R)
    print("tensor restart",run,"captured", -opt.fun/qtotal,"iterations",opt.nit)
R=best[1]
c=np.einsum("abc,ja,jb,jc->j",T,R,R,R)
R=np.where(c[:,None]<0,-R,R)
c=np.einsum("abc,ja,jb,jc->j",T,R,R,R)
d=np.einsum("ja,ab,jb->j",R,Hsmall,R)
print("quadratic ratios",c/d)
print("quadratic fraction captured",-best[0]/qtotal)
np.savez("/work/factorization.npz",B=B,Tmix=Tmix,R=R,G=G,Gp=Gp,
         H=H,Q=Q,T=T,Hsmall=Hsmall,ratios=c/d)
