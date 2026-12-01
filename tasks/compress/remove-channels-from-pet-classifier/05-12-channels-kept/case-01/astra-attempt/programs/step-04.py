# WHY: Implement and optimize a weight-only tensor factorization.
# No images, network evaluations, activation targets, or EXECUTE results are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve

def coeff(t,P):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    al=np.empty((P,len(t))); der=np.empty_like(al)
    al[0]=ndtr(t); der[0]=phi
    for p in range(2,P+1):
        al[p-1]=phi*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p))
        der[p-1]=phi*eval_hermitenorm(p-1,-t)/np.sqrt(factorial(p))
    return al,der

class TensorFactor:
    def __init__(self,R,D,t,d=48,P=8,pweights=None,ridge=1e-7):
        self.R=R; self.D=D; self.t=t; self.P=P; self.d=d; self.ridge=ridge
        self.pweights=np.ones(P) if pweights is None else np.asarray(pweights)
        ev,U=np.linalg.eigh(R)
        ix=np.argsort(ev)[::-1][:d]
        self.ev=ev[ix]; self.E=U[:,ix]
        self.U=self.E*np.sqrt(self.ev)[None,:]
        self.invU=(self.E/np.sqrt(self.ev)[None,:]).T
        al,_=coeff(t,P)
        self.Sp=np.asarray([D*al[p][None,:] for p in range(P)])
        self.source_parts=np.array([np.sum((self.Sp[p].T@self.Sp[p])*(R**(p+1))) for p in range(P)])
        self.constant=self.source_parts@self.pweights
        self.T1=self.Sp[0]@self.U

    def fun(self,x,details=False):
        k=12; d=self.d
        raw=x[:k*d].reshape(k,d)
        norms=np.linalg.norm(raw,axis=1)
        V=raw/norms[:,None]
        t=x[k*d:]
        al,der=coeff(t,self.P)
        sc=self.U@V.T
        cc=V@V.T
        T=np.zeros((self.D.shape[0],k))
        K=np.zeros((k,k))
        scp=np.ones_like(sc); ccp=np.ones_like(cc)
        pp=[]
        for p in range(self.P):
            scp=scp*sc; ccp=ccp*cc
            tmp=self.Sp[p]@scp
            T+=self.pweights[p]*tmp*al[p][None,:]
            K+=self.pweights[p]*ccp*np.outer(al[p],al[p])
            pp.append((scp.copy(),ccp.copy(),tmp))
        chol=cho_factor(K+self.ridge*np.eye(k),lower=True,check_finite=False)
        C=cho_solve(chol,T.T,check_finite=False).T
        loss=self.constant-np.sum(C*T)
        CC=C.T@C
        dsc=np.zeros_like(sc); dcc=np.zeros_like(cc); dt=np.zeros(k)
        prevsc=np.ones_like(sc); prevcc=np.ones_like(cc)
        parts=[]
        for p in range(self.P):
            scp,ccp,tmp=pp[p]
            z=self.Sp[p].T@C
            wp=self.pweights[p]
            dsc+=-2*wp*(p+1)*prevsc*z*al[p][None,:]
            dcc+=wp*(p+1)*prevcc*CC*np.outer(al[p],al[p])
            da=2*wp*(np.sum(CC*ccp*al[p][None,:],axis=1)-np.sum(C*tmp,axis=0))
            dt+=da*der[p]
            parts.append(self.source_parts[p]+np.sum(CC*ccp*np.outer(al[p],al[p]))-2*np.sum(C*tmp*al[p][None,:]))
            prevsc=scp; prevcc=ccp
        dV=dsc.T@self.U+2*dcc@V
        draw=(dV-V*np.sum(dV*V,axis=1)[:,None])/norms[:,None]
        grad=np.r_[draw.ravel(),dt]
        if details:
            return loss,V,t,C,np.array(parts)
        return loss,grad

def build_arrays(obj,x,H,e,gamma,beta,A,a,q):
    loss,V,t,C,parts=obj.fun(x,True)
    C=C/q[:,None]
    L=V@obj.invU
    Fnew=L@H
    bnew=L@e+t
    ts=beta/gamma
    mu=gamma*(np.exp(-ts*ts/2)/np.sqrt(2*np.pi)+ts*ndtr(ts))
    muc=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    anew=a+A@mu-C@muc
    return dict(conv6_w=Fnew.reshape(12,128,7,1).astype(np.float64),
                conv6_b=bnew.astype(np.float64),
                fc1_w=C.astype(np.float64),fc1_b=anew.astype(np.float64))
'''
Path("/work/tensor_compress.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_compress import TensorFactor,build_arrays
D0=np.load("/work/folded.npz"); M=np.load("/work/weight_metric.npz")
A=D0["A"]; B=D0["B"]; gam=M["gamma"]; beta=M["beta"]
bc=B-B.mean(0)
sens=np.sum(bc*bc,axis=0)
q=np.sqrt(.5+.5*sens/np.mean(sens))
obj=TensorFactor(M["R"],q[:,None]*A*gam[None,:],beta/gam,d=48,P=8)
_,s,Vt=np.linalg.svd(obj.T1,full_matrices=False)
print("Source tensor energies",obj.source_parts,"total",obj.constant)
print("Linear rank12 residual",np.sum(s[12:]**2))
print("Sensitivity range",q.min(),q.max())
rng=np.random.default_rng(731)
x=np.r_[Vt[:12].ravel(),np.full(12,1.3)]
f,g=obj.fun(x)
ix=rng.choice(len(x),24,replace=False)
errs=[]
for j in ix:
    xp=x.copy(); xm=x.copy(); xp[j]+=1e-5; xm[j]-=1e-5
    num=(obj.fun(xp)[0]-obj.fun(xm)[0])/2e-5
    errs.append(abs(num-g[j])/(1+abs(num)+abs(g[j])))
print("Gradient check max relative discrepancy",max(errs))
bounds=[(None,None)]*(12*obj.d)+[(-1.5,6.)]*12
best=None; records=[]
for seed in range(8):
    if seed==0:
        V=Vt[:12].copy(); ts=np.full(12,2.)
    else:
        O,_=np.linalg.qr(rng.normal(size=(12,12)))
        V=O@Vt[:12]
        ts=np.full(12,[.5,1.,1.5,2.,2.5,3.,4.][seed-1])
    x0=np.r_[V.ravel(),ts]
    res=minimize(obj.fun,x0,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":650,"ftol":2e-10,"gtol":1e-6,"maxcor":20})
    loss,V,t,C,parts=obj.fun(res.x,True)
    records.append((loss,res.x))
    print("Start",seed,"loss",loss,"iterations",res.nit,"thresholds",np.round(t,3),"parts",np.round(parts,3),flush=True)
    if best is None or loss<best[0]: best=(loss,res.x)
res=minimize(obj.fun,best[1],jac=True,method="L-BFGS-B",bounds=bounds,
             options={"maxiter":1800,"ftol":5e-12,"gtol":1e-7,"maxcor":30})
loss,V,t,C,parts=obj.fun(res.x,True)
print("Refined loss",loss,"thresholds",t,"parts",parts)
np.savez("/work/local_factor.npz",x=res.x,q=q,d=obj.d,P=obj.P,loss=loss,parts=parts,
         starts_x=np.stack([x for loss,x in records]),starts_loss=np.array([loss for loss,x in records]))
arrays=build_arrays(obj,res.x,M["H"],M["e"],gam,beta,A,D0["a"],q)
np.savez("/work/local_candidate.npz",**arrays)
