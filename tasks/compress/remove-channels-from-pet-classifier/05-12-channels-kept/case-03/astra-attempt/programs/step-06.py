# WHY: Compress products of weight tensors (degrees 1 through 8), using only
# source weights and BN scalar parameters. No network behavior is used.
import numpy as np
from scipy.linalg import eigh, expm, expm_frechet
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize, brentq
A0=np.load("/work/analysis.npz")
A,b,F=A0["A"],A0["b"],A0["F"]
C=np.load("/work/moment_constants.npz")
ga,be,q,phi,P=[C[k] for k in ["gamma","beta","q","phi","P"]]
prior=np.load("/work/prior_geometry.npz")
C5,K=prior["C5"],prior["K"]
N=A/np.linalg.norm(A,axis=1)[:,None]
Npool=np.einsum("ict,tr->icr",N.reshape(128,128,7),P)/8
G0=N@N.T
Gp0=Npool.reshape(128,-1)@Npool.reshape(128,-1).T
Apool=np.einsum("ict,tr->icr",A.reshape(128,128,7),P)/8
Kp=np.einsum("icr,cd,jdr->ij",Apool,C5,Apool)
scale=np.sqrt(np.diag(K))
G1=K/np.outer(scale,scale)
Gp1=Kp/np.outer(scale,scale)
G=(G0+G1)/2
Gp=(Gp0+Gp1)/2
H=np.load("/work/factorization.npz")["H"]
he,hv=eigh(H); Hs=(hv*np.sqrt(he))@hv.T; Hi=(hv/np.sqrt(he))@hv.T
D=F*(ga*q)
ge,gv=eigh(Gp); Gs=(gv*np.sqrt(np.maximum(ge,0)))@gv.T
U,s,V=np.linalg.svd(Hs@D@Gs,full_matrices=False)
E=Hi@U[:,:12]; P0=U[:,:12].T@Hs@D
pe,pv=eigh(P0@G@P0.T)
Ps=(pv*np.sqrt(pe))@pv.T; Pi=(pv/np.sqrt(pe))@pv.T
B=E@Ps; Tmix=Pi@P0
Rsrc=G@Tmix.T
Hsmall=B.T@H@B
orders=np.arange(2,9)
Cs=[F*(ga*phi*eval_hermitenorm(int(n)-2,-be/ga)/np.sqrt(factorial(n))) for n in orders]
Ls=[B.T@H@Cp for Cp in Cs]
norms=[np.einsum("ai,ab,bj,ij->",Cp,H,Cp,G**int(n)) for Cp,n in zip(Cs,orders)]
idx=np.triu_indices(12,1)
def obj(x,R0):
    S=np.zeros((12,12));S[idx]=x[:66];S[(idx[1],idx[0])]=-x[:66]
    R=expm(S)@R0
    t=x[66:]
    qq=ndtr(t); pp=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    r=R@Rsrc.T
    d=np.einsum("ja,ab,jb->j",R,Hsmall,R)
    dd=2*R@Hsmall
    value=0.; gradR=np.zeros((12,12)); gradt=np.zeros(12)
    for n,L in zip(orders,Ls):
        n=int(n)
        coeff=pp*eval_hermitenorm(n-2,-t)/(np.sqrt(factorial(n))*qq)
        dc_dt=pp*eval_hermitenorm(n-1,-t)/(np.sqrt(factorial(n))*qq)-coeff*pp/qq
        RL=R@L
        cross=np.sum(RL*r**n,axis=1)
        dcross=(r**n)@L.T+n*(RL*r**(n-1))@Rsrc
        value+=np.sum(d*coeff**2-2*coeff*cross)
        gradR+=dd*coeff[:,None]**2-2*coeff[:,None]*dcross
        gradt+=2*(d*coeff-cross)*dc_dt
    GS=expm_frechet(S.T,gradR@R0.T,compute_expm=False)
    gradangle=GS[idx]-GS[(idx[1],idx[0])]
    return value,np.r_[gradangle,gradt]
rng=np.random.default_rng(2025)
Rold=np.load("/work/factorization.npz")["R"]
best=None
for restart in range(10):
    R0=Rold if restart==0 else np.linalg.qr(rng.normal(size=(12,12)))[0]
    # Orient rows using the second-order tensor product.
    r=R0@Rsrc.T
    c=np.sum((R0@Ls[0])*r*r,axis=1)
    R0=np.where(c[:,None]<0,-R0,R0)
    x0=np.r_[np.zeros(66),np.full(12,1.3)]
    opt=minimize(obj,x0,args=(R0,),jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*66+[(0.,4.)]*12,
                 options={"maxiter":500,"ftol":1e-11,"gtol":1e-7})
    S=np.zeros((12,12));S[idx]=opt.x[:66];S[(idx[1],idx[0])]=-opt.x[:66]
    R=expm(S)@R0;t=opt.x[66:]
    if best is None or opt.fun<best[0]:best=(opt.fun,R,t)
    print("restart",restart,"tensor objective change",opt.fun,"iterations",opt.nit)
val,R,t=best
print("linear weight fraction",sum(s[:12]**2)/sum(s**2))
print("source degree2..8 tensor norms",norms)
print("relative degree2..8 reduction",-val/sum(norms))
print("chosen offsets",t)
print("basis variances under separate metrics",
      np.diag(R@Tmix@G0@Tmix.T@R.T),np.diag(R@Tmix@G1@Tmix.T@R.T))
np.savez("/work/tensor_design.npz",B=B,Tmix=Tmix,R=R,t=t,G=G,Gp=Gp,H=H,
         source_tensor_norms=norms,tensor_objective_change=val)
# Fixed analytic conversion of factors to the required convolution and fc1.
mix=R@Tmix/ga[None,:]
conv_w=(mix@A).reshape(12,128,7,1)
conv_b=mix@(b-be)+t
qnew=ndtr(t); pnew=np.exp(-t*t/2)/np.sqrt(2*np.pi)
fc_w=(B@R.T)/qnew[None,:]
source_const=ga*phi+be*q
new_const=pnew+t*qnew
fc_b=np.asarray(W["fc1_b"],float)+F@source_const-fc_w@new_const
np.savez("/work/tensor12.npz",conv6_w=conv_w.astype(np.float64),
         conv6_b=conv_b.astype(np.float64),fc1_w=fc_w.astype(np.float64),
         fc1_b=fc_b.astype(np.float64))
# Linear reference made from the same weight factorization, not behavior-selected.
mixlin=Tmix/ga[None,:]
off=np.full(12,16.)
np.savez("/work/linear12.npz",conv6_w=(mixlin@A).reshape(12,128,7,1),
         conv6_b=mixlin@(b-be)+off,fc1_w=B,
         fc1_b=np.asarray(W["fc1_b"],float)+F@source_const-B@off)
