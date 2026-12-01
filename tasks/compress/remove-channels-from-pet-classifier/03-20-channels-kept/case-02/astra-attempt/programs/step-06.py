# WHY: Optimize only finite-order tensors constructed from weights; variable filter offsets improve the 20-factor algebraic representation without any examples.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"; os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np
from scipy.special import ndtr, gammaln
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
S=np.load("/work/tensor_setup.npz")
U=S["U"]; F=S["F"]; L=S["L"]; gam=S["gam"]; bet=S["bet"]
N=16
def coeff(t):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    he=[np.ones_like(t),-t]
    for j in range(1,N):
        he.append(-t*he[-1]-j*he[-2])
    c=[ndtr(t)]; dc=[phi]
    for n in range(2,N+1):
        fac=np.exp(-0.5*gammaln(n+1))
        c.append(phi*he[n-2]*fac)
        dc.append(phi*he[n-1]*fac)
    return np.array(c),np.array(dc),phi+t*ndtr(t)
cs,_,mus=coeff(bet/gam)
cs=cs*gam[None,:]; mus=mus*gam
Z=np.array([L@(F*c[None,:]) for c in cs])
R=U@U.T
const=sum(np.sum((z.T@z)*R**p) for p,z in enumerate(Z,1))
ridge=1e-6
def calc(x,details=False):
    X=x[:2560].reshape(20,128); t=x[2560:]
    norm=np.linalg.norm(X,axis=1,keepdims=True); V=X/norm
    c,dc,mut=coeff(t)
    P=U@V.T; Q=V@V.T
    K=ridge*np.eye(20); H=np.zeros((128,20))
    pp=np.ones_like(P); qq=np.ones_like(Q)
    for z,a in zip(Z,c):
        pp=pp*P; qq=qq*Q
        K+=np.outer(a,a)*qq
        H+=(z@pp)*a[None,:]
    fac=cho_factor(K,lower=True,check_finite=False)
    B=cho_solve(fac,H.T,check_finite=False).T
    BB=B.T@B
    loss=const-np.sum(H*B)
    DP=np.zeros_like(P); DQ=np.zeros_like(Q); gt=np.zeros(20)
    pp=np.ones_like(P); qq=np.ones_like(Q)
    for p,(z,a,da) in enumerate(zip(Z,c,dc),1):
        ZB=z.T@B
        DP+=-2*p*pp*ZB*a[None,:]
        DQ+=p*qq*BB*np.outer(a,a)
        pp=pp*P; qq=qq*Q
        ga=-2*np.sum(ZB*pp,axis=0)+2*(BB*qq)@a
        gt+=ga*da
    G=DP.T@U+2*DQ@V
    G=(G-np.sum(G*V,axis=1,keepdims=True)*V)/norm
    if details:
        H0=np.zeros((128,20)); pp=np.ones_like(P)
        for a,s in zip(c,cs):
            pp=pp*P
            H0+=((F*s[None,:])@pp)*a[None,:]
        Bout=cho_solve(fac,H0.T,check_finite=False).T
        losses=[]
        for p,(z,a) in enumerate(zip(Z,c),1):
            losses.append(float(np.sum((z.T@z)*R**p)
                -2*np.sum((z.T@B)*(P**p)*a[None,:])
                +np.sum(BB*(Q**p)*np.outer(a,a))))
        return loss,V,Bout,t,mut,np.array(losses)
    return loss,np.r_[G.ravel(),gt]
def initialization(seed):
    rng=np.random.default_rng(seed)
    weights=np.sum(Z[0]**2,axis=0)
    inds=[int(rng.choice(128,p=weights/weights.sum()))]
    for j in range(1,20):
        dist=np.maximum(1-np.max(R[:,inds],axis=1),0)
        prob=weights*dist**2; prob[inds]=0
        inds.append(int(rng.choice(128,p=prob/prob.sum())))
    V=U[inds].copy()
    for _ in range(25):
        lab=np.argmax(U@V.T,axis=1)
        for j in range(20):
            ix=np.where(lab==j)[0]
            if len(ix):
                V[j]=weights[ix]@U[ix]; V[j]/=np.linalg.norm(V[j])
    return np.r_[V.ravel(),np.full(20,0.4)]
bounds=[(None,None)]*2560+[(-1.0,2.5)]*20
'''
open("/work/fit_offsets.py","w").write(code)
exec(code)
rng=np.random.default_rng(187)
x=initialization(17)
f,g=calc(x)
for which in ["all","offset"]:
    dr=rng.normal(size=x.shape)
    if which=="offset": dr[:2560]=0
    dr/=np.linalg.norm(dr)
    eps=1e-5
    fd=(calc(x+eps*dr)[0]-calc(x-eps*dr)[0])/(2*eps)
    print("Gradient check",which,fd,g@dr,flush=True)
best=None
starts=[("prior",np.r_[np.load("/work/tensor_best.npz")["V"].ravel(),np.full(20,0.4)])]
starts += [(str(seed),initialization(seed)) for seed in [17,31,43,59,71,89,103,127]]
for tag,x0 in starts:
    r=minimize(calc,x0,jac=True,bounds=bounds,method="L-BFGS-B",
               options={"maxiter":1800,"ftol":1e-12,"gtol":1e-6,"maxls":30,"maxcor":25})
    loss,V,B,t,mut,losses=calc(r.x,True)
    print("start",tag,"iters",r.nit,"objective",loss,
          "degree1/2/rest",losses[0],losses[1],losses[2:].sum(),
          "offset quantiles",np.round(np.percentile(t,[0,25,50,75,100]),3),
          "fc norm",np.linalg.norm(B),flush=True)
    np.savez(f"/work/offset_fit_{tag}.npz",V=V,B=B,t=t,mut=mut,loss=loss,losses=losses)
    if best is None or loss<best[0]:
        best=(loss,tag)
        np.savez("/work/offset_best.npz",V=V,B=B,t=t,mut=mut,loss=loss,losses=losses)
print("Best by finite weight-tensor objective",best,"source tensor normsq",const)
