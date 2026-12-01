# WHY: Implement a multiscale weight-tensor objective with a classifier-weight-derived metric.
# No images, labels, network outputs, or measured activations enter this calculation.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor, cho_solve
from tensor_factor import TensorFactor

class RobustTensor(TensorFactor):
    def __init__(self,degree=12):
        super().__init__(degree=8)
        self.degree=degree
        self.scales=np.sqrt([.4,.8,2.0])
        self.probs=np.array([.25,.5,.25])
        rho=float(np.load("/work/field_metric.npz")["rho"])
        dist=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
        self.wn=np.array([np.mean(rho**(n*dist)) for n in range(1,degree+1)])/64
        M0=np.load("/work/objective_weights.npz")["M"]
        MG=np.load("/work/neighbor_metric.npz")["M"]
        self.metric=.5*M0+.5*MG
        self.H=self.Ab.T@self.metric@self.Ab
        self.Sd,_,_,self.Sm,_,_=self.multicoeff(self.off+self.ts,self.vs)
        self.ms=self.probs@self.Sm
        self.Scenter=self.Sm-self.ms
        self.Ktt=(self.Scenter.T*self.probs)@self.Scenter
        gp=np.ones_like(self.G)
        for n in range(degree):
            gp*=self.G
            for m,p in enumerate(self.probs):
                self.Ktt+=p*self.wn[n]*np.einsum("ri,qj,rqij->ij",self.Sd[m,n],self.Sd[m,n],gp,optimize=True)
        self.Ktt=(self.Ktt+self.Ktt.T)/2
        self.total=np.sum(self.H*self.Ktt)
        self.ridge=2e-5*np.trace(self.Ktt)/128

    def multicoeff(self,a,v):
        ds=[]; da=[]; dv=[]; means=[]; ma=[]; mv=[]
        for s in self.scales:
            d,d1,d2,mean=self.coefficients(a,v*s*s)
            pow=s**np.arange(1,self.degree+1)[:,None,None]
            ds.append(d*pow); da.append(d1*pow); dv.append(d2*pow*s*s)
            means.append(mean)
            sig=np.sqrt(np.maximum(v,1e-12))*s
            t=a/sig; ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
            ma.append(ndtr(t)/8)
            mv.append(.5*s*s*ph/sig/8)
        return tuple(np.array(q) for q in [ds,da,dv,means,ma,mv])

    def evaluate(self,x,gradient=True,details=False):
        k=len(x)//129
        raw=x[:128*k].reshape(k,128); norms=np.linalg.norm(raw,axis=1)
        U=raw/norms[:,None]; t=x[128*k:]
        X=self.P@U.T; Y=(U@self.J)@U.T
        v=np.stack([np.diag(Y[r,r]) for r in range(8)])
        dc,da,dv,means,ma,mv=self.multicoeff(self.dw@U.T+t,v)
        mc=self.probs@means
        centered=means-mc
        Kts=(self.Scenter.T*self.probs)@centered
        Kss=(centered.T*self.probs)@centered
        xp=np.ones_like(X); yp=np.ones_like(Y)
        for n in range(self.degree):
            xp*=X; yp*=Y
            for m,p in enumerate(self.probs):
                Kts+=p*self.wn[n]*np.einsum("ri,qj,rqij->ij",self.Sd[m,n],dc[m,n],xp,optimize=True)
                Kss+=p*self.wn[n]*np.einsum("ri,qj,rqij->ij",dc[m,n],dc[m,n],yp,optimize=True)
        Kss=(Kss+Kss.T)/2
        chol=cho_factor(Kss+self.ridge*np.eye(k),lower=True,check_finite=False)
        T=cho_solve(chol,Kts.T,check_finite=False).T
        HT=self.H@T
        loss=1-np.sum(HT*Kts)/self.total
        if details:
            return dict(loss=loss,U=U,t=t,C=U@self.Li,B=self.Ab@T,
                        ms=self.ms,mc=mc,Kss=Kss,Kts=Kts,
                        condition=np.linalg.cond(Kss+self.ridge*np.eye(k)))
        if not gradient: return loss
        zx=-2*HT/self.total; zy=(T.T@HT)/self.total
        gx=np.zeros_like(X); gy=np.zeros_like(Y)
        ga=np.zeros((8,k)); gv=np.zeros((8,k))
        for m,p in enumerate(self.probs):
            gm=p*(self.Scenter[m]@zx+2*centered[m]@zy)
            ga+=ma[m]*gm; gv+=mv[m]*gm
        xp=np.ones_like(X); yp=np.ones_like(Y)
        for n in range(self.degree):
            order=n+1
            for m,p in enumerate(self.probs):
                w=p*self.wn[n]
                gx+=w*order*xp*self.Sd[m,n][:,None,:,None]*dc[m,n][None,:,None,:]*zx[None,None,:,:]
                gy+=w*order*yp*dc[m,n][:,None,:,None]*dc[m,n][None,:,None,:]*zy[None,None,:,:]
            xp*=X; yp*=Y
            for m,p in enumerate(self.probs):
                w=p*self.wn[n]
                gd=w*(np.einsum("ij,ri,rqij->qj",zx,self.Sd[m,n],xp,optimize=True)
                      +2*np.einsum("ij,ri,rqij->qj",zy,dc[m,n],yp,optimize=True))
                ga+=gd*da[m,n]; gv+=gd*dv[m,n]
        gu=np.einsum("rqij,rqik->jk",gx,self.P,optimize=True)
        gu+=2*np.einsum("rqij,jk,rqlk->il",gy,U,self.J,optimize=True)
        gu+=ga.T@self.dw
        for r in range(8): gu+=2*gv[r,:,None]*(U@self.J[r,r])
        gu=(gu-np.sum(gu*U,axis=1)[:,None]*U)/norms[:,None]
        self.calls+=1
        return loss,np.r_[gu.ravel(),ga.sum(0)]
'''
Path("/work/robust_tensor.py").write_text(code)
import sys,numpy as np
sys.path.insert(0,"/work")
from robust_tensor import RobustTensor
obj=RobustTensor()
x=np.load("/work/optimized1.npz")["x"]
f,g=obj.evaluate(x)
print("multiscale total",obj.total,"initial relative tensor error",f)
for j in [0,600,1300,2560,2579]:
    e=np.zeros_like(x); e[j]=2e-6
    numeric=(obj.evaluate(x+e,gradient=False)-obj.evaluate(x-e,gradient=False))/(4e-6)
    print("derivative",j,g[j],numeric,"difference",g[j]-numeric)
xg,selected=obj.greedy()
print("multiscale greedy error",obj.evaluate(xg,gradient=False),"indices",selected)
np.savez("/work/robust_start.npz",x=xg,selected=selected)
