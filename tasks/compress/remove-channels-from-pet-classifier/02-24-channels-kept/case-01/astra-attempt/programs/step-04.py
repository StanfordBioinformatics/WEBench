# WHY: Implement and optimize a low-rank decomposition of fixed weight tensors, with analytic gradients.
import numpy as np
from pathlib import Path
code = r'''
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from time import time

D=np.load("/work/tensor_geometry.npz")
U=D["U"]; F=D["F"]; gamma=D["gamma"]; beta=D["beta"]
CS=F*gamma[None,:]
TS=beta/gamma
def coeff(t,N):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return np.stack([ndtr(t)]+[phi*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)) for n in range(2,N+1)],axis=1)
def mean_coeff(t):
    return np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)

class TensorObjective:
    def __init__(self,N=8,metric=0.,ridge=1e-6,degree_scale=1.):
        self.N=N; self.ridge=ridge
        G=D["G"]
        Q=G.T@G
        Q/=np.trace(Q)/len(Q)
        self.M=(1-metric)*np.eye(128)+metric*Q
        self.H=CS.T@self.M@CS
        self.weights=np.ones(N)
        self.weights[1:]=degree_scale
        self.qs=coeff(TS,N)
        self.const=0.
        S=U@U.T
        for d in range(N):
            self.const+=self.weights[d]*np.sum(self.H*np.outer(self.qs[:,d],self.qs[:,d])*S**(d+1))
        self.calls=0
    def details(self,x,gradient=True):
        k=24
        P=x[:k*128].reshape(k,128)
        norms=np.linalg.norm(P,axis=1,keepdims=True)
        Z=P/norms
        t=x[k*128:]
        qc_all=coeff(t,self.N+1)
        qc=qc_all[:,:self.N]
        dqc=qc_all[:,1:]*np.sqrt(np.arange(2,self.N+2))[None,:]
        S=U@Z.T; T=Z@Z.T
        K=np.zeros_like(S); L=np.zeros_like(T)
        ds=np.zeros_like(S); dt=np.zeros_like(T)
        kt=np.zeros_like(S); lt=np.zeros_like(T)
        for d in range(self.N):
            n=d+1; w=self.weights[d]
            qa=self.qs[:,d]; qb=qc[:,d]; db=dqc[:,d]
            K+=w*np.outer(qa,qb)*S**n
            L+=w*np.outer(qb,qb)*T**n
            if gradient:
                ds+=w*n*np.outer(qa,qb)*S**d
                dt+=w*n*np.outer(qb,qb)*T**d
                kt+=w*np.outer(qa,db)*S**n
                lt+=w*np.outer(db,qb)*T**n
        chol=cho_factor(L+self.ridge*np.eye(k),lower=True,check_finite=False)
        Zsolve=cho_solve(chol,K.T,check_finite=False)
        R=self.H@Zsolve.T
        Q=Zsolve@R
        loss=self.const-np.sum(K*R)
        C=CS@Zsolve.T
        if not gradient:
            errors=[]
            for d in range(self.N):
                n=d+1
                aa=np.outer(self.qs[:,d],self.qs[:,d])*(U@U.T)**n
                ab=np.outer(self.qs[:,d],qc[:,d])*S**n
                bb=np.outer(qc[:,d],qc[:,d])*T**n
                errors.append(float(np.sum(self.H*aa)-2*np.sum((CS.T@self.M@C)*ab)+np.sum((C.T@self.M@C)*bb)))
            return loss,Z,t,C,np.array(errors)
        gz=(-2*R*ds).T@U+2*(Q*dt)@Z
        gp=(gz-Z*np.sum(gz*Z,axis=1,keepdims=True))/norms
        gt=np.sum(-2*R*kt,axis=0)+2*np.sum(Q*lt,axis=1)
        self.calls+=1
        return loss,np.r_[gp.ravel(),gt]

def spherical_init(seed=0,joint=False):
    rng=np.random.default_rng(seed)
    C=CS.T.copy(); C/=np.linalg.norm(C,axis=1,keepdims=True)
    X=np.concatenate([U,C],axis=1)/np.sqrt(2) if joint else U
    wt=np.sum(CS*CS,axis=0)
    ids=[int(rng.choice(128,p=wt/wt.sum()))]
    dist=1-X@X[ids[0]]
    for _ in range(23):
        p=np.maximum(dist,1e-12)*wt
        i=int(rng.choice(128,p=p/p.sum()))
        ids.append(i)
        dist=np.minimum(dist,1-X@X[i])
    cent=X[ids].copy()
    for _ in range(80):
        assign=np.argmax(X@cent.T,axis=1)
        new=[]
        for j in range(24):
            ix=np.where(assign==j)[0]
            c=np.sum(X[ix]*wt[ix,None],axis=0) if len(ix) else cent[j]
            new.append(c/np.linalg.norm(c))
        new=np.array(new)
        if np.max(np.abs(new-cent))<1e-10: break
        cent=new
    Z=[]
    tt=[]
    for j in range(24):
        ix=np.where(assign==j)[0]
        v=np.sum(U[ix]*wt[ix,None],axis=0) if len(ix) else U[ids[j]]
        v/=np.linalg.norm(v)
        Z.append(v)
        tt.append(np.average(TS[ix],weights=wt[ix]) if len(ix) else TS[ids[j]])
    return np.r_[np.array(Z).ravel(),np.array(tt)]

def make_candidate(x,objective,path):
    loss,Z,t,C,errors=objective.details(x,False)
    # Express new directions as linear combinations of source standardized filters.
    B=np.linalg.solve(U.T,Z.T).T
    A=B@(D["A"]/gamma[:,None])
    b=B@((D["b"]-beta)/gamma)+t
    W=np.load("/work/source_weights.npz")
    fb=W["fc1_b"]+CS@mean_coeff(TS)-C@mean_coeff(t)
    np.savez(path,conv6_w=A.reshape(24,128,7,1).astype(np.float64),
             conv6_b=b.astype(np.float64),fc1_w=C.astype(np.float64),
             fc1_b=fb.astype(np.float64))
    return {"loss":float(loss),"degree_errors":errors,"thresholds":t,
            "convnorms":np.linalg.norm(A,axis=1),"fcnorms":np.linalg.norm(C,axis=0),
            "biasnorm":np.linalg.norm(fb)}

def optimize(seed=0,joint=False,N=8,metric=0.,ridge=1e-6,degree_scale=1.,
             iterations=500,start=None,prefix="/work/tensor",bounds=(-1.,2.)):
    ob=TensorObjective(N,metric,ridge,degree_scale)
    x=spherical_init(seed,joint) if start is None else start
    print("start",seed,joint,N,metric,degree_scale,ob.details(x)[0],flush=True)
    t0=time()
    result=minimize(ob.details,x,jac=True,method="L-BFGS-B",
            bounds=[(None,None)]*(24*128)+[bounds]*24,
            options={"maxiter":iterations,"maxcor":20,"ftol":1e-12,"gtol":1e-6,"maxls":35})
    print("done",result.message,"iterations",result.nit,"seconds",time()-t0,flush=True)
    report=make_candidate(result.x,ob,prefix+".npz")
    np.savez(prefix+"_state.npz",x=result.x,N=N,metric=metric,ridge=ridge,degree_scale=degree_scale)
    print(report,flush=True)
    return result,report
'''
Path("/work/tensor_factor.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_factor import TensorObjective,spherical_init,optimize
# A finite-difference check of the weight-tensor objective's analytic gradient.
ob=TensorObjective()
x=spherical_init(0)
loss,g=ob.details(x)
rng=np.random.default_rng(11)
v=rng.normal(size=x.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(ob.details(x+eps*v)[0]-ob.details(x-eps*v)[0])/(2*eps)
print("weight objective gradient check",fd,g@v,abs(fd-g@v))
optimize(seed=0,joint=True,iterations=500,prefix="/work/tensor0")
