# WHY: Refine the fixed weight-tensor factorization with exact padding masks and BN-derived summary moments, never image activations.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from time import time
from tensor_factor import D,U,CS,TS,coeff,mean_coeff

class BoundaryTensorObjective:
    def __init__(self,N=12,output_metric=.5,metric_weights=(.35,.65),pool_fraction=.75,ridge=1e-6):
        self.N=N; self.ridge=ridge; self.Uinv=np.linalg.inv(U)
        Q=D["G"].T@D["G"]; Q/=np.trace(Q)/128
        self.M=(1-output_metric)*np.eye(128)+output_metric*Q
        self.H=CS.T@self.M@CS
        W=np.load("/work/source_weights.npz")
        A=D["A"].reshape(128,128,7)/D["gamma"][:,None,None]
        mean5=W["bn5_gamma"]*mean_coeff(W["bn5_beta"]/W["bn5_gamma"])
        masked=[]
        delta=[]
        for p in range(8):
            V=np.zeros((128,128,8))
            for v in range(8):
                k=v-p+3
                if 0<=k<7: V[:,:,v]=A[:,:,k]
            masked.append(V)
            delta.append(np.einsum("icv,c->i",V,mean5))
        delta=np.array(delta)
        delta-=delta.mean(axis=0,keepdims=True)
        remaining=np.maximum(1-np.mean(delta**2,axis=0),.1)
        C5=np.load("/work/layer5_metric.npz")["C5"]
        self.models=[]
        self.const=0.
        local_first=[]
        for mw,C in zip(metric_weights,[np.eye(128),C5]):
            G0=np.einsum("ick,cd,jdk->ij",A,C,A,optimize=True)
            norm=np.sqrt(np.diag(G0))
            G0=G0/np.outer(norm,norm)
            qs=coeff(TS,N)[None,:,:]
            ms=mean_coeff(TS)
            first=np.sum(self.H*np.outer(qs[0,:,0],qs[0,:,0])*G0)
            self.models.append(dict(weight=mw*(1-pool_fraction),P=1,
                delta=np.zeros((1,128)),source_coeff=qs,source_mean=ms,
                pairs=[(1.,0,0,G0)],diag=[G0]))
            gpair={}
            for p in range(8):
                for q in range(p,8):
                    G=np.einsum("icv,cd,jdv->ij",masked[p],C,masked[q],optimize=True)
                    gpair[p,q]=G; gpair[q,p]=G.T
            var=np.mean([np.diag(gpair[p,p]) for p in range(8)],axis=0)
            scale=np.sqrt(remaining/var)
            for p in range(8):
                for q in range(8):
                    gpair[p,q]=gpair[p,q]*np.outer(scale,scale)
            sig=np.sqrt(np.array([np.diag(gpair[p,p]) for p in range(8)]))
            mu=TS[None,:]+delta
            t=mu/sig
            qs=coeff(t.ravel(),N).reshape(8,128,N)*sig[:,:,None]**(1-np.arange(1,N+1))[None,None,:]
            ms=np.mean(sig*mean_coeff(t),axis=0)
            pooled_first=sum(np.sum(self.H*np.outer(qs[p,:,0],qs[q,:,0])*gpair[p,q])/64 for p in range(8) for q in range(8))
            pool_scale=first/pooled_first
            pairs=[(pool_scale/64,p,q,gpair[p,q]) for p in range(8) for q in range(8)]
            self.models.append(dict(weight=mw*pool_fraction,P=8,delta=delta.copy(),
                source_coeff=qs,source_mean=ms,pairs=pairs,diag=[gpair[p,p] for p in range(8)]))
        self.source_mean=sum(m["weight"]*m["source_mean"] for m in self.models)
        for m in self.models:
            ds=m["source_mean"]-self.source_mean
            self.const+=m["weight"]*np.sum(self.H*np.outer(ds,ds))
            for sp,p,q,G in m["pairs"]:
                Gn=G.copy()
                for d in range(N):
                    self.const+=m["weight"]*sp*np.sum(self.H*np.outer(m["source_coeff"][p,:,d],m["source_coeff"][q,:,d])*Gn)
                    Gn*=G

    def evaluate(self,x,gradient=True):
        P=x[:24*128].reshape(24,128)
        norms=np.linalg.norm(P,axis=1,keepdims=True)
        Z=P/norms; B=Z@self.Uinv; theta=x[24*128:]
        K=np.zeros((128,24)); L=np.zeros((24,24))
        caches=[]; means=[]
        powers=1-np.arange(1,self.N+1)
        for m in self.models:
            mw=m["weight"]; np_=m["P"]
            BG=[B@G for G in m["diag"]]
            sigma=np.sqrt(np.maximum(np.array([np.sum(bg*B,axis=1) for bg in BG]),1e-12))
            mu=theta[None,:]+m["delta"]@B.T
            t=mu/sigma
            qq=coeff(t.ravel(),self.N+1).reshape(np_,24,self.N+1)
            qc=qq[:,:,:self.N]; dq=qq[:,:,1:]*np.sqrt(np.arange(2,self.N+2))[None,None,:]
            an=qc*sigma[:,:,None]**powers[None,None,:]
            at=dq*sigma[:,:,None]**(powers-1)[None,None,:]
            av=(powers[None,None,:]*qc-t[:,:,None]*dq)*sigma[:,:,None]**(powers-1)[None,None,:]
            mn=np.mean(sigma*mean_coeff(t),axis=0); means.append(mn)
            pairs=[]
            for sp,p,q,G in m["pairs"]:
                S=G@B.T; R=B@G@B.T
                Sn=S.copy(); Rn=R.copy()
                for d in range(self.N):
                    K+=mw*sp*np.outer(m["source_coeff"][p,:,d],an[q,:,d])*Sn
                    L+=mw*sp*np.outer(an[p,:,d],an[q,:,d])*Rn
                    Sn*=S; Rn*=R
                pairs.append((sp,p,q,G,S,R))
            caches.append((m,BG,sigma,t,an,at,av,pairs))
        mean=sum(m["weight"]*mn for m,mn in zip(self.models,means))
        for m,mn in zip(self.models,means):
            ds=m["source_mean"]-self.source_mean; dc=mn-mean
            K+=m["weight"]*np.outer(ds,dc)
            L+=m["weight"]*np.outer(dc,dc)
        L=(L+L.T)/2
        chol=cho_factor(L+self.ridge*np.eye(24),lower=True,check_finite=False)
        Zsolve=cho_solve(chol,K.T,check_finite=False)
        Rbig=self.H@Zsolve.T; Q=Zsolve@Rbig
        loss=self.const-np.sum(K*Rbig)
        Cnew=CS@Zsolve.T
        if not gradient:
            return loss,B,theta,Cnew,mean
        gB=np.zeros_like(B); gt=np.zeros_like(theta)
        for cache,mn in zip(caches,means):
            m,BG,sigma,t,an,at,av,pairs=cache
            mw=m["weight"]
            ga=np.zeros_like(an)
            for sp,p,q,G,S,R in pairs:
                Sn=np.ones_like(S); Rn=np.ones_like(R)
                dS=np.zeros_like(S); dR=np.zeros_like(R)
                for d in range(self.N):
                    n=d+1; ap=an[p,:,d]; aq=an[q,:,d]; qs=m["source_coeff"][p,:,d]
                    dS+=n*np.outer(qs,aq)*Sn
                    dR+=n*np.outer(ap,aq)*Rn
                    Sn=Sn*S; Rn=Rn*R
                    V=Q*Rn
                    ga[q,:,d]+=mw*sp*((-2*Rbig*Sn).T@qs+V.T@ap)
                    ga[p,:,d]+=mw*sp*(V@aq)
                X=(-2*Rbig*dS)*(mw*sp); Y=(Q*dR)*(mw*sp)
                gB+=X.T@G+Y@B@G.T+Y.T@B@G
            gm=2*mw*(Q@(mn-mean)-Rbig.T@(m["source_mean"]-self.source_mean))
            gmu=np.sum(ga*at,axis=2)+gm[None,:]*ndtr(t)/m["P"]
            gv=np.sum(ga*av,axis=2)+gm[None,:]*np.exp(-t*t/2)/np.sqrt(2*np.pi)/m["P"]
            gt+=np.sum(gmu,axis=0)
            gB+=gmu.T@m["delta"]
            for p,bg in enumerate(BG):
                gB+=(gv[p]/sigma[p])[:,None]*bg
        gZ=gB@self.Uinv.T
        gP=(gZ-Z*np.sum(gZ*Z,axis=1,keepdims=True))/norms
        return loss,np.r_[gP.ravel(),gt]

    def write(self,x,path):
        loss,B,t,C,mean=self.evaluate(x,False)
        gamma=D["gamma"]; beta=D["beta"]
        A=B@(D["A"]/gamma[:,None])
        b=B@((D["b"]-beta)/gamma)+t
        W=np.load("/work/source_weights.npz")
        fb=W["fc1_b"]+CS@self.source_mean-C@mean
        np.savez(path,conv6_w=A.reshape(24,128,7,1).astype(np.float64),
                 conv6_b=b.astype(np.float64),fc1_w=C.astype(np.float64),fc1_b=fb.astype(np.float64))
        return dict(loss=float(loss),relative_loss=float(loss/self.const),
                    thresholds=t,fc1_bias_norm=float(np.linalg.norm(fb)))

def optimize_boundary(x,prefix,iterations=500,N=12):
    obj=BoundaryTensorObjective(N=N)
    print("boundary start",obj.evaluate(x)[0],"source norm",obj.const,flush=True)
    t0=time()
    result=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",
            bounds=[(None,None)]*(24*128)+[(-1.,2.5)]*24,
            options={"maxiter":iterations,"maxcor":25,"ftol":1e-12,"gtol":3e-6,"maxls":35})
    print("boundary done",result.message,"iterations",result.nit,"seconds",time()-t0,flush=True)
    report=obj.write(result.x,prefix+".npz")
    np.savez(prefix+"_state.npz",x=result.x,N=N)
    print(report,flush=True)
    return result,report
'''
Path("/work/boundary_tensor.py").write_text(code)
import sys,numpy as np
sys.path.insert(0,"/work")
from boundary_tensor import BoundaryTensorObjective,optimize_boundary
x=np.load("/work/best_tensor_state.npz")["x"]
ob=BoundaryTensorObjective()
loss,g=ob.evaluate(x)
rng=np.random.default_rng(31)
for mode in ["all","directions","bias"]:
    v=rng.normal(size=x.size)
    if mode=="directions": v[-24:]=0
    if mode=="bias": v[:-24]=0
    v/=np.linalg.norm(v); eps=2e-5
    fd=(ob.evaluate(x+eps*v)[0]-ob.evaluate(x-eps*v)[0])/(2*eps)
    print("boundary tensor gradient",mode,fd,g@v,abs(fd-g@v))
optimize_boundary(x,"/work/boundary0",iterations=500)
