# WHY: Compress products of the supplied weights by tensor factorization; no examples or network behavior are evaluated.
import numpy as np, time
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
d=np.load("/work/tensor_basis.npz")
R,physical,center,A,Q,C,src,stu=[d[k] for k in ["R","physical","center","A","Q","C","src","stu"]]
f=d["f"];t0=float(d["t0"])
AQ=A.T@Q
Hsrc=AQ@A
ridge=1e-4
consts=np.array([np.sum(Hsrc*src[m,:,None]*src[m,None,:]*C**m) for m in range(5)])
constant=consts.sum()

def evaluate(x, detail=False):
    X=x.reshape(20,-1)
    norms=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    S=X/norms
    U=R@S.T; T=S@S.T
    E=np.zeros((128,20));D=np.zeros((20,20))
    dE=np.zeros_like(E);dD=np.zeros_like(D)
    for m in range(5):
        E+=(src[m]*stu[m])[:,None]*U**m
        D+=stu[m]**2*T**m
        if m:
            dE+=m*(src[m]*stu[m])[:,None]*U**(m-1)
            dD+=m*stu[m]**2*T**(m-1)
    D+=ridge*np.eye(20)
    AE=A@E
    B=cho_solve(cho_factor(D,lower=True),AE.T).T
    H=B.T@Q@B
    L=AQ@B
    value=constant+np.sum(H*D)-2*np.sum(L*E)
    grad=2*(H*dD)@S-2*(L*dE).T@R
    grad=(grad-np.sum(grad*S,axis=1,keepdims=True)*S)/norms
    if detail:
        errs=[]
        for m in range(5):
            Em=(src[m]*stu[m])[:,None]*U**m
            Dm=stu[m]**2*T**m
            errs.append(consts[m]+np.sum(H*Dm)-2*np.sum(L*Em))
        return float(value),S,B,np.array(errs)
    return float(value),grad.ravel()

def initial(seed,kind):
    rng=np.random.default_rng(seed)
    if kind=="pairs":
        X=np.zeros((20,128))
        for j in range(10):
            X[2*j,j]=1;X[2*j+1,j]=-1
        X+=0.03*rng.normal(size=X.shape)
        return X
    weights=np.sqrt(np.maximum(np.diag(Hsrc),1e-12))
    ids=[int(rng.choice(128,p=weights/weights.sum()))]
    for j in range(1,20):
        dist=np.maximum(0,1-np.max(C[:,ids],axis=1))
        pp=weights*dist**2; pp[ids]=0
        ids.append(int(rng.choice(128,p=pp/pp.sum())))
    X=R[ids].copy()
    for it in range(30):
        X/=np.linalg.norm(X,axis=1,keepdims=True)
        labs=np.argmax(R@X.T,axis=1)
        for j in range(20):
            mask=labs==j
            if mask.any(): X[j]=(R[mask]*weights[mask,None]).sum(axis=0)
    return X/np.linalg.norm(X,axis=1,keepdims=True)

# Verify the derivative on the tensor objective itself.
x=initial(0,"cluster").ravel()
val,g=evaluate(x)
eps=1e-6
rng=np.random.default_rng(924)
v=rng.normal(size=x.size);v/=np.linalg.norm(v)
fd=(evaluate(x+eps*v)[0]-evaluate(x-eps*v)[0])/(2*eps)
print("weight-objective gradient check",fd,float(g@v))
records=[]
start=time.time()
for seed,kind in [(0,"cluster"),(1,"cluster"),(2,"cluster"),(3,"pairs")]:
    x0=initial(seed,kind)
    before=evaluate(x0.ravel(),True)
    res=minimize(evaluate,x0.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":1800,"ftol":2e-12,"gtol":1e-6,"maxcor":25,"maxls":40})
    value,S,B,errs=evaluate(res.x,True)
    path=f"/work/tensor_{seed}.npz"
    bnew=S@center+t0
    fnew=f+A@src[0]-B@np.full(20,stu[0])
    np.savez(path,conv6_w=(S@physical).reshape(20,128,7,1).astype(np.float64),
             conv6_b=bnew.astype(np.float64),fc1_w=B.astype(np.float64),fc1_b=fnew.astype(np.float64))
    np.savez(f"/work/factor_{seed}.npz",S=S,B=B,errs=errs,objective=value,x=res.x)
    print("run",seed,kind,"initial",before[0],"final",value,"iterations",res.nit,"success",res.success)
    print("tensor errors",np.round(errs,5),"relative",np.round(errs/consts,5),
          "B norm",np.linalg.norm(B),"fc1 bias change",np.linalg.norm(fnew-f))
    records.append((value,seed))
best=min(records)[1]
import shutil
shutil.copyfile(f"/work/tensor_{best}.npz","/work/answer.npz")
np.savez("/work/factor_selection.npz",records=np.array(records),best=best,consts=consts)
print("selected by weight-tensor objective only",best,"elapsed seconds",time.time()-start)
