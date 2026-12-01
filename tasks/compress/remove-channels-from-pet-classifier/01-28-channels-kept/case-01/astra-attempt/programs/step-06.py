# WHY: Implement and verify a weight-only tensor decomposition objective for 128-to-28 channel compression.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import minimize
S=np.load("/work/source_weights.npz")
F=np.load("/work/folded6.npz")
V=F["w"].reshape(128,-1)
gamma=S["bn6_gamma"].astype(float)
theta=S["bn6_beta"].astype(float)/gamma
H=S["fc1_w"].astype(float)*gamma[None,:]
fc2=S["fc2_w"].astype(float)
fc2-=fc2.mean(axis=0,keepdims=True)
M=0.5*(fc2.T@fc2)+0.5*np.diag(np.sum(fc2**2,axis=0))
M/=np.trace(M)/128
R=np.linalg.cholesky(M).T
Hb=R@H
Gfull=V@V.T
Gfull/=np.sqrt(np.outer(np.diag(Gfull),np.diag(Gfull)))
Gs=np.load("/work/covariance_metrics.npz")
Gcov=(Gs["0.45"]+Gs["0.6"])/2

def coefficients(t,P=6):
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=[ndtr(t)]; dc=[phi]
    for p in range(2,P+1):
        c.append(phi*eval_hermitenorm(p-2,-t)/np.sqrt(factorial(p)))
        dc.append(phi*eval_hermitenorm(p-1,-t)/np.sqrt(factorial(p)))
    return np.array(c),np.array(dc)

class TensorCompression:
    def __init__(self,blend=.75,P=6,ridge=2e-4):
        self.G=(1-blend)*Gfull+blend*Gcov
        e,E=np.linalg.eigh(self.G)
        self.Q=E*np.sqrt(e)[None,:]
        self.iQ=(E/np.sqrt(e)[None,:]).T
        self.P=P; self.ridge=ridge
        self.cs,_=coefficients(theta,P)
        self.ss=Hb.T@Hb
        self.const=np.array([np.sum(self.ss*np.outer(c,c)*self.G**p)
                            for p,c in enumerate(self.cs,1)])
        self.calls=0
    def unpack(self,x):
        raw=x[:28*128].reshape(28,128)
        norm=np.linalg.norm(raw,axis=1)
        U=raw/norm[:,None]
        return U,x[28*128:],norm
    def evaluate(self,x,report=False):
        U,t,norm=self.unpack(x)
        cp,dc=coefficients(t,self.P)
        C=self.Q@U.T
        Z=U@U.T
        K=np.eye(28)*self.ridge
        J=np.zeros((128,28))
        for p,(cs,ct) in enumerate(zip(self.cs,cp),1):
            J+=np.outer(cs,ct)*C**p
            K+=np.outer(ct,ct)*Z**p
        ch=cho_factor(K,lower=True,check_finite=False)
        Bbar=cho_solve(ch,(Hb@J).T,check_finite=False).T
        value=self.const.sum()-np.sum((Hb@J)*Bbar)
        cross=Hb.T@Bbar
        selfprod=Bbar.T@Bbar
        gu=np.zeros_like(U); gt=np.zeros(28)
        errors=[]
        for p,(cs,ct,dt) in enumerate(zip(self.cs,cp,dc),1):
            X=cross*np.outer(cs,ct)
            Y=selfprod*np.outer(ct,ct)
            gu+=-2*p*((X*C**(p-1)).T@self.Q)+2*p*(Y*Z**(p-1))@U
            gt+=-2*np.sum(cross*cs[:,None]*C**p,axis=0)*dt
            gt+=2*np.sum(selfprod*ct[None,:]*Z**p,axis=1)*dt
            errors.append(self.const[p-1]-2*np.sum(X*C**p)+np.sum(Y*Z**p))
        gradraw=(gu-U*np.sum(gu*U,axis=1)[:,None])/norm[:,None]
        grad=np.r_[gradraw.ravel(),gt]
        self.calls+=1
        if report:
            B=cho_solve(ch,(H@J).T,check_finite=False).T
            return dict(value=value,U=U,t=t,B=B,errors=np.array(errors),
                        relative=np.array(errors)/self.const,
                        const=self.const,normB=np.linalg.norm(B),grad=np.linalg.norm(grad))
        return value,grad
    def initial(self,seed=0):
        importance=np.linalg.norm(Hb,axis=0)
        if seed==0:
            labels=fcluster(linkage(self.Q,method="ward"),28,criterion="maxclust")-1
        else:
            rng=np.random.default_rng(seed)
            ids=[int(rng.choice(128,p=importance/importance.sum()))]
            ds=np.full(128,np.inf)
            for _ in range(27):
                ds=np.minimum(ds,np.sum((self.Q-self.Q[ids[-1]])**2,axis=1))
                ids.append(int(rng.choice(128,p=ds*importance/(ds*importance).sum())))
            centers=self.Q[ids].copy()
            for _ in range(100):
                d=np.sum((self.Q[:,None,:]-centers[None,:,:])**2,axis=2)
                labels=d.argmin(1)
                new=np.array([np.average(self.Q[labels==j],axis=0,weights=importance[labels==j])
                              if np.any(labels==j) else centers[j] for j in range(28)])
                if np.linalg.norm(new-centers)<1e-10: break
                centers=new
        U=np.array([np.average(self.Q[labels==j],axis=0,weights=importance[labels==j]) for j in range(28)])
        U/=np.linalg.norm(U,axis=1)[:,None]
        t=np.array([np.average(theta[labels==j],weights=importance[labels==j]) for j in range(28)])
        return np.r_[U.ravel(),t]
    def save(self,x,path):
        r=self.evaluate(x,True)
        C=r["U"]@self.iQ
        w=C@(V/gamma[:,None])
        b=C@((F["b"]-S["bn6_beta"])/gamma)+r["t"]
        msrc=np.exp(-theta**2/2)/np.sqrt(2*np.pi)+theta*ndtr(theta)
        mtgt=np.exp(-r["t"]**2/2)/np.sqrt(2*np.pi)+r["t"]*ndtr(r["t"])
        fb=S["fc1_b"].astype(float)+H@msrc-r["B"]@mtgt
        np.savez(path,conv6_w=w.reshape(28,128,7,1),conv6_b=b,
                 fc1_w=r["B"],fc1_b=fb)
        return r
'''
Path("/work/tensor_compression.py").write_text(code)
exec(code)
obj=TensorCompression()
x=obj.initial(0)
val,grad=obj.evaluate(x)
rng=np.random.default_rng(734)
for _ in range(5):
    d=rng.normal(size=x.shape); d/=np.linalg.norm(d)
    h=1e-5
    fd=(obj.evaluate(x+h*d)[0]-obj.evaluate(x-h*d)[0])/(2*h)
    print("gradient check",fd,grad@d, "error",abs(fd-grad@d))
report=obj.evaluate(x,True)
print("initial", {k:v for k,v in report.items() if k not in ["U","t","B"]})
print("metric eigenvalues",np.quantile(np.linalg.eigvalsh(obj.G),[0,.1,.5,.9,1]))
np.save("/work/tensor_initial.npy",x)
