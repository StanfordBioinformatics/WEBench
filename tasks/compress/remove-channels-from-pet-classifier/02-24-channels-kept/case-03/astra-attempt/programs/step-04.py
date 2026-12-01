# WHY: Implement and verify a weight-tensor factorization, then optimize three weight-only initializations.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
script = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from scipy.linalg import solve
import time

D=np.load("/work/source_weights.npz")
metrics=np.load("/work/weight_metrics.npz")
K=sum(metrics[n] for n in ["raw","chain","dc","dcchain"])/4
ev,E=np.linalg.eigh(K)
U=(E*np.sqrt(ev))@E.T
Ui=(E*(1/np.sqrt(ev)))@E.T
gamma=D["bn6_gamma"].astype(float)
threshold=-D["bn6_beta"].astype(float)/gamma
Q=D["fc1_w"].astype(float)*gamma[None,:]
F2=D["fc2_w"].astype(float)
J=F2.T@F2
M=J+np.diag(np.diag(J))
M/=np.trace(M)/128
G=Q.T@M@Q
degree=8
ridge=2e-5

def coeff(t):
    p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    a=np.column_stack([ndtr(-t)]+[p*eval_hermitenorm(m-2,t)/np.sqrt(factorial(m)) for m in range(2,degree+1)])
    da=np.column_stack([-p]+[-p*eval_hermitenorm(m-1,t)/np.sqrt(factorial(m)) for m in range(2,degree+1)])
    return a,da

ds,_=coeff(threshold)
t0=np.sum(np.diag(G)*threshold)/np.trace(G)

def kernel(C,aa,bb,der=False):
    val=np.zeros_like(C)
    dv=np.zeros_like(C)
    for m in range(1,degree+1):
        ab=aa[:,m-1,None]*bb[None,:,m-1]
        val+=ab*C**m
        if der: dv+=m*ab*C**(m-1)
    return val,dv

Kss,_=kernel(K,ds,ds)
constant=np.sum(G*Kss)

def unpack(x,variable_t=False):
    X=x[:24*128].reshape(24,128)
    nn=np.linalg.norm(X,axis=1,keepdims=True)
    V=X/nn
    t=x[24*128:] if variable_t else np.full(24,t0)
    return X,nn,V,t

def objective(x,variable_t=False,details=False):
    X,nn,V,t=unpack(x,variable_t)
    dt,dtd=coeff(t)
    Cst=U@V.T
    Ctt=V@V.T
    Kst,dst=kernel(Cst,ds,dt,True)
    Ktt,dtt=kernel(Ctt,dt,dt,True)
    H=solve(Ktt+ridge*np.eye(24),Kst.T,assume_a="pos").T
    GH=G@H
    HH=H.T@GH
    value=constant-np.sum(Kst*GH)
    gradV=2*(HH*dtt)@V-2*(GH*dst).T@U
    gradX=(gradV-(gradV*V).sum(1,keepdims=True)*V)/nn
    if variable_t:
        dKtt,_=kernel(Ctt,dtd,dt)
        dKst,_=kernel(Cst,ds,dtd)
        gradt=2*np.sum(HH*dKtt,axis=1)-2*np.sum(GH*dKst,axis=0)
        # Mild parameter regularization keeps the BN-derived thresholds near the source range.
        pen=0.0003*constant*np.mean((t-t0)**2)
        value+=pen
        gradt+=0.0006*constant*(t-t0)/24
        grad=np.r_[gradX.ravel(),gradt]/constant
    else:
        grad=gradX.ravel()/constant
    if details:
        return value/constant,V,t,H
    return value/constant,grad

def initialize(seed):
    rng=np.random.default_rng(seed)
    weights=np.diag(G)
    ids=[int(rng.choice(128,p=weights/weights.sum()))]
    distance=np.maximum(0,1-U@U[ids[0]])
    for j in range(1,24):
        prob=weights*distance**2
        ids.append(int(rng.choice(128,p=prob/prob.sum())))
        distance=np.minimum(distance,np.maximum(0,1-U@U[ids[-1]]))
    V=U[ids].copy()
    for it in range(40):
        labels=np.argmax(U@V.T,axis=1)
        Vnew=[]
        for j in range(24):
            sel=labels==j
            if np.any(sel):
                a=(weights[sel,None]*U[sel]).sum(0)
                Vnew.append(a/np.linalg.norm(a))
            else:
                Vnew.append(V[j])
        Vnew=np.array(Vnew)
        if np.linalg.norm(Vnew-V)<1e-10: break
        V=Vnew
    return V

def export(x,path,variable_t=False):
    loss,V,t,H=objective(x,variable_t,True)
    R=V@Ui
    std=np.sqrt(D["bn6_var"].astype(float)+1e-5)
    Ws=D["conv6_w"].astype(float).reshape(128,-1)/std[:,None]
    bs=(D["conv6_b"].astype(float)-D["bn6_mean"])/std
    F=Q@H
    def mean(t):
        return np.exp(-t*t/2)/np.sqrt(2*np.pi)-t*ndtr(-t)
    b=D["fc1_b"].astype(float)+Q@mean(threshold)-F@mean(t)
    np.savez(path,conv6_w=(R@Ws).reshape(24,128,7,1),
             conv6_b=R@bs-t,fc1_w=F,fc1_b=b)
    return loss,R

if __name__=="__main__":
    print("metric eigenvalue range",ev[[0,-1]],"weighted tensor norm",constant,"threshold",t0,flush=True)
    print("tensor energies by order",[
        np.sum(G*(ds[:,m-1,None]*ds[None,:,m-1])*K**m)/constant for m in range(1,degree+1)],flush=True)
    V=initialize(0)
    x=V.ravel()
    value,gradient=objective(x)
    rng=np.random.default_rng(123)
    delta=rng.normal(size=x.size);delta/=np.linalg.norm(delta)
    eps=1e-5
    finite=(objective(x+eps*delta)[0]-objective(x-eps*delta)[0])/(2*eps)
    print("gradient check",finite,gradient@delta,flush=True)
    for seed in range(3):
        start=time.time()
        x=initialize(seed).ravel()
        initial=objective(x)[0]
        opt=minimize(objective,x,jac=True,method="L-BFGS-B",
                     options={"maxiter":500,"ftol":2e-12,"gtol":2e-7,"maxcor":20})
        loss,R=export(opt.x,f"/work/tensor_fixed_{seed}.npz")
        np.save(f"/work/tensor_fixed_{seed}_parameters.npy",opt.x)
        print("seed",seed,"initial/final",initial,loss,"iterations",opt.nit,
              "seconds",time.time()-start,"max coefficient",np.abs(R).max(),
              "status",opt.message,flush=True)
'''
open("/work/tensor_compress.py","w").write(script)
exec(compile(script,"/work/tensor_compress.py","exec"),{"__name__":"__main__"})
