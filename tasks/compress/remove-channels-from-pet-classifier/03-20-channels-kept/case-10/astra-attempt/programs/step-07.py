# WHY: Refine the weight-tensor decomposition with pooling-aware tensor weights; all scoring remains weight-only.
import numpy as np, time
from scipy.special import ndtr,eval_hermitenorm,gammaln
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
d=np.load("/work/tensor_basis.npz")
R,physical,center,A,Q,C=[d[k] for k in ["R","physical","center","A","Q","C"]]
f=d["f"];ts=d["beta"]/d["gamma"];M=24;ridge=1e-4
omega=np.load("/work/pooling_metric.npz")["weights"]
def coeff(t,M):
    t=np.asarray(t);ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return np.array([ph+t*ndtr(t),ndtr(t)]+[
        (-1.)**m*eval_hermitenorm(m-2,t)*ph*np.exp(-.5*gammaln(m+1))
        for m in range(2,M+1)])
src=coeff(ts,M);AQ=A.T@Q;Hsrc=AQ@A
consts=np.array([np.sum(Hsrc*src[m,:,None]*src[m,None,:]*C**m) for m in range(1,M+1)])
constant=omega@consts
def evaluate(x,detail=False):
    X=x[:2560].reshape(20,128);t=x[2560:]
    norms=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12);S=X/norms
    cs=coeff(t,M+1);ds=np.sqrt(np.arange(1,M+2))[:,None]*cs[1:]
    U=R@S.T;T=S@S.T
    E=np.zeros((128,20));D=ridge*np.eye(20);dE=np.zeros_like(E);dD=np.zeros_like(D)
    Up=[np.ones_like(U)];Tp=[np.ones_like(T)]
    for m,w in enumerate(omega,1):
        Up.append(Up[-1]*U);Tp.append(Tp[-1]*T)
        ec=w*src[m,:,None]*cs[m,None,:];dc=w*cs[m,:,None]*cs[m,None,:]
        E+=ec*Up[m];D+=dc*Tp[m];dE+=m*ec*Up[m-1];dD+=m*dc*Tp[m-1]
    B=cho_solve(cho_factor(D,lower=True),(A@E).T).T
    H=B.T@Q@B;L=AQ@B
    val=constant+np.sum(H*D)-2*np.sum(L*E)
    gs=2*(H*dD)@S-2*(L*dE).T@R
    gx=(gs-np.sum(gs*S,axis=1,keepdims=True)*S)/norms
    gt=np.zeros(20)
    for m,w in enumerate(omega,1):
        gt+=2*w*ds[m]*((H*Tp[m])@cs[m]-np.sum(L*src[m,:,None]*Up[m],axis=0))
    if detail:
        errs=np.array([consts[m-1]+np.sum(H*cs[m,:,None]*cs[m,None,:]*Tp[m])
                       -2*np.sum(L*src[m,:,None]*cs[m,None,:]*Up[m]) for m in range(1,M+1)])
        return float(val),S,t,B,errs
    return float(val),np.r_[gx.ravel(),gt]

rng=np.random.default_rng(451)
records=[];start=time.time()
for run in range(16):
    prev=np.load(f"/work/freefactor_{run%4}.npz")
    S0=prev["S"].copy();t0=prev["t"].copy()
    if run>=4:
        S0+=rng.normal(size=S0.shape)*(.03 if run<8 else .08)
        t0+=rng.normal(size=20)*(.1 if run<8 else .3)
    if run>=12:
        t0[rng.choice(20,3,replace=False)]=2.5
    x=np.r_[S0.ravel(),np.clip(t0,-1.5,4)]
    res=minimize(evaluate,x,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2560+[(-1.5,4.)]*20,
                 options={"maxiter":1600,"ftol":1e-12,"gtol":1e-6,"maxcor":30,"maxls":40})
    val,S,t,B,errs=evaluate(res.x,True)
    fb=f+A@src[0]-B@coeff(t,1)[0]
    np.savez(f"/work/pooled_{run}.npz",conv6_w=(S@physical).reshape(20,128,7,1).astype(np.float64),
             conv6_b=(S@center+t).astype(np.float64),fc1_w=B.astype(np.float64),fc1_b=fb.astype(np.float64))
    np.savez(f"/work/poolfactor_{run}.npz",S=S,t=t,B=B,errs=errs,objective=val,x=res.x)
    print("run",run,"objective",round(val,7),"iters",res.nit,"errors1,2",np.round(errs[:2],5),
          "bias range",np.round([t.min(),t.max()],3))
    records.append((val,run))
best=min(records)[1]
import shutil
shutil.copyfile(f"/work/pooled_{best}.npz","/work/answer.npz")
np.savez("/work/pool_selection.npz",records=np.array(records),best=best,consts=consts,omega=omega)
final=np.load(f"/work/poolfactor_{best}.npz")
print("selected by pooled weight-tensor objective",best,"objective fraction",float(final["objective"]/constant))
print("final tensor errors",np.round(final["errs"][:8],5),"bias coefficients",np.round(final["t"],3))
print("elapsed",time.time()-start)
