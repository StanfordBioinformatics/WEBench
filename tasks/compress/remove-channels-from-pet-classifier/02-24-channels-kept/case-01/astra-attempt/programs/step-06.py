# WHY: Factor fixed convolution-weight tensors with pooling shifts and two weight-derived metrics; no behavior data is used.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from time import time
from tensor_factor import D,U,CS,TS,coeff,mean_coeff,spherical_init

class PooledTensorObjective:
    def __init__(self,N=8,output_metric=.5,metric_weights=(.35,.65),
                 pool_fraction=.75,ridge=1e-6):
        self.N=N; self.ridge=ridge
        self.Uinv=np.linalg.inv(U)
        F2=D["G"]
        M=F2.T@F2
        M/=np.trace(M)/128
        self.M=(1-output_metric)*np.eye(128)+output_metric*M
        self.H=CS.T@self.M@CS
        self.qs=coeff(TS,N)
        self.gs=[]
        self.const=0.
        A=D["A"].reshape(128,128,7)
        C5=np.load("/work/layer5_metric.npz")["C5"]
        for weight,C in zip(metric_weights,[np.eye(128),C5]):
            G0=np.einsum("ick,cd,jdk->ij",A,C,A,optimize=True)
            norm=np.sqrt(np.diag(G0))
            shifted=[]
            for lag in range(7):
                G=np.einsum("ick,cd,jdk->ij",A[:,:,lag:],C,A[:,:,:7-lag],optimize=True)/np.outer(norm,norm)
                shifted.append(G)
            raw_p=[8/64]+[(8-d)/64 for d in range(1,7)]
            first=self.H*np.outer(self.qs[:,0],self.qs[:,0])
            local_norm=np.sum(first*shifted[0])
            pool_norm=raw_p[0]*local_norm+sum(raw_p[d]*np.sum(first*(shifted[d]+shifted[d].T)) for d in range(1,7))
            scale=pool_norm/local_norm
            shifts=[]
            for lag,G in enumerate(shifted):
                p=pool_fraction*raw_p[lag]/scale
                if lag==0:
                    p+=1-pool_fraction
                    shifts.append((p,G))
                else:
                    shifts.extend([(p,G),(p,G.T)])
            for p,G in shifts:
                for n in range(1,N+1):
                    self.const+=weight*p*np.sum(self.H*np.outer(self.qs[:,n-1],self.qs[:,n-1])*G**n)
            self.gs.append((weight,shifted[0],shifts))
        self.calls=0

    def evaluate(self,x,gradient=True):
        P=x[:24*128].reshape(24,128)
        norms=np.linalg.norm(P,axis=1,keepdims=True)
        Z=P/norms
        B=Z@self.Uinv
        theta=x[24*128:]
        K=np.zeros((128,24)); L=np.zeros((24,24))
        caches=[]; means=[]
        for mw,G0,shifts in self.gs:
            BG=B@G0
            sigma=np.sqrt(np.maximum(np.sum(BG*B,axis=1),1e-12))
            t=theta/sigma
            qc_all=coeff(t,self.N+1)
            qc=qc_all[:,:self.N]
            dqc=qc_all[:,1:]*np.sqrt(np.arange(2,self.N+2))
            pows=1-np.arange(1,self.N+1)
            an=qc*sigma[:,None]**pows
            at=dqc*sigma[:,None]**(pows-1)
            av=((pows[None,:]*qc)-t[:,None]*dqc)*sigma[:,None]**(pows-1)
            mn=sigma*mean_coeff(t)
            means.append(mn)
            pairs=[]
            for sp,G in shifts:
                S=G@B.T; R=B@G@B.T
                Sn=S.copy(); Rn=R.copy()
                for d in range(self.N):
                    a=an[:,d]; qs=self.qs[:,d]
                    K+=mw*sp*np.outer(qs,a)*Sn
                    L+=mw*sp*np.outer(a,a)*Rn
                    Sn*=S; Rn*=R
                pairs.append((sp,G,S,R))
            caches.append((mw,G0,BG,sigma,t,an,at,av,pairs))
        mean=sum(c[0]*m for c,m in zip(caches,means))
        for c,m in zip(caches,means):
            delta=m-mean
            L+=c[0]*np.outer(delta,delta)
        L=(L+L.T)/2
        chol=cho_factor(L+self.ridge*np.eye(24),lower=True,check_finite=False)
        Zsolve=cho_solve(chol,K.T,check_finite=False)
        Rbig=self.H@Zsolve.T
        Q=Zsolve@Rbig
        loss=self.const-np.sum(K*Rbig)
        Cnew=CS@Zsolve.T
        if not gradient:
            return loss,B,theta,Cnew,mean
        gB=np.zeros_like(B); gt=np.zeros_like(theta)
        for cache,mn in zip(caches,means):
            mw,G0,BG,sigma,t,an,at,av,pairs=cache
            ga=np.zeros_like(an)
            for sp,G,S,R in pairs:
                Sn=np.ones_like(S); Rn=np.ones_like(R)
                dS=np.zeros_like(S); dR=np.zeros_like(R)
                for d in range(self.N):
                    n=d+1; a=an[:,d]; qs=self.qs[:,d]
                    dS+=n*np.outer(qs,a)*Sn
                    dR+=n*np.outer(a,a)*Rn
                    Sn=Sn*S; Rn=Rn*R
                    V=Q*Rn
                    ga[:,d]+=mw*sp*((-2*Rbig*Sn).T@qs+(V+V.T)@a)
                X=(-2*Rbig*dS)*(mw*sp)
                Y=(Q*dR)*(mw*sp)
                gB+=X.T@G+Y@B@G.T+Y.T@B@G
            gt+=np.sum(ga*at,axis=1)
            gv=np.sum(ga*av,axis=1)
            gm=2*mw*(Q@(mn-mean))
            gt+=gm*coeff(t,1)[:,0]
            gv+=gm*np.exp(-t*t/2)/np.sqrt(2*np.pi)
            gB+=(gv/sigma)[:,None]*BG
        gZ=gB@self.Uinv.T
        gP=(gZ-Z*np.sum(gZ*Z,axis=1,keepdims=True))/norms
        self.calls+=1
        return loss,np.r_[gP.ravel(),gt]

    def write(self,x,path):
        loss,B,t,C,mean=self.evaluate(x,False)
        gamma=D["gamma"]; beta=D["beta"]
        A=B@(D["A"]/gamma[:,None])
        b=B@((D["b"]-beta)/gamma)+t
        W=np.load("/work/source_weights.npz")
        fb=W["fc1_b"]+CS@mean_coeff(TS)-C@mean
        np.savez(path,conv6_w=A.reshape(24,128,7,1).astype(np.float64),
                 conv6_b=b.astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=fb.astype(np.float64))
        return dict(loss=float(loss),thresholds=t,fc1_bias_norm=np.linalg.norm(fb),
                    conv_norms=np.linalg.norm(A,axis=1),fc1_norms=np.linalg.norm(C,axis=0))

def optimize_pooled(x,prefix,iterations=500,**kwargs):
    obj=PooledTensorObjective(**kwargs)
    print("pooled start",obj.evaluate(x)[0],flush=True)
    t0=time()
    result=minimize(obj.evaluate,x,jac=True,method="L-BFGS-B",
            bounds=[(None,None)]*(24*128)+[(-1.,2.5)]*24,
            options={"maxiter":iterations,"maxcor":25,"ftol":1e-12,"gtol":2e-6,"maxls":35})
    print("pooled done",result.message,"iterations",result.nit,"seconds",time()-t0,flush=True)
    report=obj.write(result.x,prefix+".npz")
    np.savez(prefix+"_state.npz",x=result.x,**kwargs)
    print(report,flush=True)
    return result,report
'''
Path("/work/pooled_tensor.py").write_text(code)
import numpy as np,sys
sys.path.insert(0,"/work")
from pooled_tensor import PooledTensorObjective,optimize_pooled
x=np.load("/work/tensor0_state.npz")["x"]
ob=PooledTensorObjective()
loss,g=ob.evaluate(x)
rng=np.random.default_rng(21)
for mode in ["all","directions","bias"]:
    v=rng.normal(size=x.size)
    if mode=="directions": v[-24:]=0
    if mode=="bias": v[:-24]=0
    v/=np.linalg.norm(v)
    eps=2e-5
    fd=(ob.evaluate(x+eps*v)[0]-ob.evaluate(x-eps*v)[0])/(2*eps)
    print("pooled tensor gradient",mode,fd,g@v,abs(fd-g@v))
optimize_pooled(x,"/work/pooled0",iterations=500)
