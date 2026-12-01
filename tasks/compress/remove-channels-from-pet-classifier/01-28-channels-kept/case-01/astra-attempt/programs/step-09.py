# WHY: Define a covariance-robust decomposition of weight tensors, with no input examples or network evaluations.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtr
from tensor_compression import TensorCompression, coefficients, S,F,V,gamma,theta,H,Hb,Gfull,Gcov

class RobustCompression(TensorCompression):
    def __init__(self,P=12,ridge=2e-4):
        super().__init__(blend=.75,P=P,ridge=ridge)
        self.metrics=[]
        self.const=np.zeros(P)
        for weight,G in [(.25,Gfull),(.75,Gcov)]:
            e,E=np.linalg.eigh(G)
            Q=E*np.sqrt(e)[None,:]
            T=self.iQ@Q
            const=np.array([np.sum(self.ss*np.outer(c,c)*G**p)
                            for p,c in enumerate(self.cs,1)])
            self.const+=weight*const
            self.metrics.append((weight,Q,T,const))
    def evaluate(self,x,report=False):
        U,beta,norm=self.unpack(x)
        K=np.eye(28)*self.ridge
        J=np.zeros((128,28))
        packs=[]
        mean=np.zeros(28)
        for weight,Q,T,const in self.metrics:
            raw=U@T
            s=np.linalg.norm(raw,axis=1)
            q=raw/s[:,None]
            t=beta/s
            cp,dc=coefficients(t,self.P)
            amp=cp*s[None,:]
            C=Q@q.T; Z=q@q.T
            for p,(cs,ct) in enumerate(zip(self.cs,amp),1):
                J+=weight*np.outer(cs,ct)*C**p
                K+=weight*np.outer(ct,ct)*Z**p
            phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
            prob=ndtr(t)
            m0=s*phi+beta*prob
            mean+=weight*m0
            packs.append((weight,Q,T,const,s,q,t,cp,dc,amp,C,Z,phi,prob,m0))
        for pack in packs:
            weight=pack[0]; dm=pack[-1]-mean
            K+=weight*np.outer(dm,dm)
        ch=cho_factor(K,lower=True,check_finite=False)
        Bbar=cho_solve(ch,(Hb@J).T,check_finite=False).T
        value=self.const.sum()-np.sum((Hb@J)*Bbar)
        cross=Hb.T@Bbar
        selfprod=Bbar.T@Bbar
        gu=np.zeros_like(U); gb=np.zeros(28)
        errors=np.zeros(self.P); meanerr=0
        for weight,Q,T,const,s,q,t,cp,dc,amp,C,Z,phi,prob,m0 in packs:
            gq=np.zeros_like(q)
            gs=np.zeros(28); gbt=np.zeros(28)
            for p,(cs,ct,base,dt) in enumerate(zip(self.cs,amp,cp,dc),1):
                X=cross*np.outer(cs,ct)
                Y=selfprod*np.outer(ct,ct)
                gq+=-2*p*((X*C**(p-1)).T@Q)+2*p*(Y*Z**(p-1))@q
                ga=-2*np.sum(cross*cs[:,None]*C**p,axis=0)
                ga+=2*np.sum(selfprod*ct[None,:]*Z**p,axis=1)
                gs+=ga*(base-t*dt)
                gbt+=ga*dt
                errors[p-1]+=weight*(const[p-1]-2*np.sum(X*C**p)+np.sum(Y*Z**p))
            dm=m0-mean
            gm=2*selfprod@dm
            gs+=gm*phi
            gbt+=gm*prob
            meanerr+=weight*(dm@selfprod@dm)
            graw=(gq-q*np.sum(gq*q,axis=1)[:,None])/s[:,None]+q*gs[:,None]
            gu+=weight*graw@T.T
            gb+=weight*gbt
        gradraw=(gu-U*np.sum(gu*U,axis=1)[:,None])/norm[:,None]
        grad=np.r_[gradraw.ravel(),gb]
        self.calls+=1
        if report:
            B=cho_solve(ch,(H@J).T,check_finite=False).T
            return dict(value=value,U=U,t=beta,B=B,errors=errors,
                        relative=errors/self.const,const=self.const,
                        normB=np.linalg.norm(B),grad=np.linalg.norm(grad),
                        mean=mean,meanerr=meanerr)
        return value,grad
    def save(self,x,path):
        r=self.evaluate(x,True)
        C=r["U"]@self.iQ
        w=C@(V/gamma[:,None])
        b=C@((F["b"]-S["bn6_beta"])/gamma)+r["t"]
        msrc=np.exp(-theta**2/2)/np.sqrt(2*np.pi)+theta*ndtr(theta)
        fb=S["fc1_b"].astype(float)+H@msrc-r["B"]@r["mean"]
        np.savez(path,conv6_w=w.reshape(28,128,7,1),conv6_b=b,fc1_w=r["B"],fc1_b=fb)
        return r
'''
Path("/work/robust_compression.py").write_text(code)
import sys
sys.path.insert(0,"/work")
exec(code)
obj=RobustCompression(P=12)
x=np.load("/work/tensor_p24_params.npy")
val,grad=obj.evaluate(x)
rng=np.random.default_rng(222)
for _ in range(5):
    d=rng.normal(size=x.shape); d/=np.linalg.norm(d)
    eps=1e-5
    fd=(obj.evaluate(x+eps*d)[0]-obj.evaluate(x-eps*d)[0])/(2*eps)
    print("gradient check",fd,grad@d,abs(fd-grad@d))
r=obj.evaluate(x,True)
print("initial robust objective",r["value"],"mean-tensor residual",r["meanerr"],
      "first six relative residuals",r["relative"][:6])
