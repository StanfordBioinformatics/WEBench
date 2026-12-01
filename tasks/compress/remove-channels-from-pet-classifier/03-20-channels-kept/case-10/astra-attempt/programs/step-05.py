# WHY: Refine a decomposition of weight-product tensors through order 24; optimize no data, outputs, or activations.
import numpy as np, time, math
from scipy.special import ndtr, eval_hermitenorm, gammaln
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
d=np.load("/work/tensor_basis.npz")
R,physical,center,A,Q,C=[d[k] for k in ["R","physical","center","A","Q","C"]]
f=d["f"];ts=d["beta"]/d["gamma"]
M=24
ridge=1e-4
def coeff(t,M):
    t=np.asarray(t); ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    out=[ph+t*ndtr(t), ndtr(t)]
    for m in range(2,M+1):
        out.append((-1.)**m*eval_hermitenorm(m-2,t)*ph*np.exp(-.5*gammaln(m+1)))
    return np.array(out)
src=coeff(ts,M)
AQ=A.T@Q; Hsrc=AQ@A
consts=np.array([np.sum(Hsrc*src[m,:,None]*src[m,None,:]*C**m) for m in range(1,M+1)])
constant=consts.sum()

def evaluate(x,detail=False):
    X=x[:2560].reshape(20,128);t=x[2560:]
    norms=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12);S=X/norms
    cs=coeff(t,M+1);ds=np.sqrt(np.arange(1,M+2))[:,None]*cs[1:]
    U=R@S.T;T=S@S.T
    E=np.zeros((128,20));D=ridge*np.eye(20)
    dE=np.zeros_like(E);dD=np.zeros_like(D)
    Up=[np.ones_like(U)];Tp=[np.ones_like(T)]
    for m in range(1,M+1):
        Up.append(Up[-1]*U);Tp.append(Tp[-1]*T)
        ec=src[m,:,None]*cs[m,None,:];dc=cs[m,:,None]*cs[m,None,:]
        E+=ec*Up[m];D+=dc*Tp[m]
        dE+=m*ec*Up[m-1];dD+=m*dc*Tp[m-1]
    B=cho_solve(cho_factor(D,lower=True),(A@E).T).T
    H=B.T@Q@B;L=AQ@B
    value=constant+np.sum(H*D)-2*np.sum(L*E)
    gs=2*(H*dD)@S-2*(L*dE).T@R
    gx=(gs-np.sum(gs*S,axis=1,keepdims=True)*S)/norms
    gt=np.zeros(20)
    for m in range(1,M+1):
        gt+=2*ds[m]*((H*Tp[m])@cs[m]-np.sum(L*src[m,:,None]*Up[m],axis=0))
    if detail:
        errs=[]
        for m in range(1,M+1):
            errs.append(consts[m-1]+np.sum(H*cs[m,:,None]*cs[m,None,:]*Tp[m])
                        -2*np.sum(L*src[m,:,None]*cs[m,None,:]*Up[m]))
        return float(value),S,t,B,np.array(errs)
    return float(value),np.concatenate([gx.ravel(),gt])

x0=np.r_[np.load("/work/factor_0.npz")["S"].ravel(),np.full(20,float(d["t0"]))]
value,grad=evaluate(x0)
rng=np.random.default_rng(17);v=rng.normal(size=len(x0));v/=np.linalg.norm(v)
eps=1e-6
print("tensor derivative check",(evaluate(x0+eps*v)[0]-evaluate(x0-eps*v)[0])/(2*eps),grad@v)
records=[]
start=time.time()
for run in range(4):
    S0=np.load(f"/work/factor_{run}.npz")["S"]
    tinit=np.full(20,float(d["t0"]))
    if run==2: tinit=np.full(20,.25)
    if run==3: tinit=np.full(20,.75)
    x=np.r_[S0.ravel(),tinit]
    res=minimize(evaluate,x,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*2560+[(-1.5,3.0)]*20,
                 options={"maxiter":1800,"ftol":1e-12,"gtol":1e-6,"maxcor":30,"maxls":40})
    val,S,t,B,errs=evaluate(res.x,True)
    fnew=f+A@src[0]-B@coeff(t,1)[0]
    np.savez(f"/work/freebias_{run}.npz",
             conv6_w=(S@physical).reshape(20,128,7,1).astype(np.float64),
             conv6_b=(S@center+t).astype(np.float64),
             fc1_w=B.astype(np.float64),fc1_b=fnew.astype(np.float64))
    np.savez(f"/work/freefactor_{run}.npz",S=S,t=t,B=B,errs=errs,objective=val,x=res.x)
    print("run",run,"objective",val,"iterations",res.nit,"success",res.success)
    print("errors 1..6",np.round(errs[:6],5),"higher",errs[6:].sum(),
          "t",np.round(t,3),"B norm",np.linalg.norm(B),"fc1 bias change",np.linalg.norm(fnew-f))
    records.append((val,run))
best=min(records)[1]
import shutil
shutil.copyfile(f"/work/freebias_{best}.npz","/work/answer.npz")
np.savez("/work/free_selection.npz",records=np.array(records),best=best,consts=consts)
print("selected by weight-tensor objective",best,"elapsed",time.time()-start)
