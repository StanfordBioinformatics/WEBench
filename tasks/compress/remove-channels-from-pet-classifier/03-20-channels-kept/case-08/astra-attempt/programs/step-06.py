# WHY: Implement and check derivatives of a weight-tensor factorisation objective.
# All contractions below are between weights, filter Grams, and derived tensor coefficients.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve

class TensorFactor:
    def __init__(self, degree=8, ridge_relative=2e-5):
        o=np.load("/work/objective_weights.npz")
        m=np.load("/work/field_metric.npz")
        self.Ab=o["Ab"]; self.H=o["H"]; self.E=o["E"].reshape(128,-1)
        self.base=o["basebias"]; self.ts=o["source_t"]
        self.G=m["G"]; self.L=m["L"]; self.Li=m["Li"]
        self.P=m["P"]; self.J=m["J"]; self.dw=m["dw"]
        self.off=m["offset"]; self.degree=degree
        self.wn=m["horizontal"][:degree]/64
        self.vs=np.stack([np.diag(self.G[r,r]) for r in range(8)])
        self.Ds,_,_,self.ms=self.coefficients(self.off+self.ts,self.vs)
        self.Ktt=np.zeros((128,128))
        power=np.ones_like(self.G)
        for n in range(degree):
            power*=self.G
            self.Ktt+=self.wn[n]*np.einsum("ri,qj,rqij->ij",self.Ds[n],self.Ds[n],power,optimize=True)
        self.Ktt=(self.Ktt+self.Ktt.T)/2
        self.total=np.sum(self.H*self.Ktt)
        self.ridge=ridge_relative*np.trace(self.Ktt)/128
        self.calls=0

    def coefficients(self,a,v):
        v=np.maximum(v,1e-12); s=np.sqrt(v); t=a/s
        ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        p=ndtr(t)
        ds=[]; da=[]; dv=[]
        for n in range(1,self.degree+1):
            cn=p if n==1 else ph*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n))
            cp=ph if n==1 else ph*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n))
            ds.append(s**(1-n)*cn)
            da.append(s**(-n)*cp)
            dv.append(.5*s**(-n-1)*((1-n)*cn-t*cp))
        return np.array(ds),np.array(da),np.array(dv),np.mean(s*ph+a*p,axis=0)

    def geometry(self,x):
        k=len(x)//129
        raw=x[:128*k].reshape(k,128)
        norms=np.linalg.norm(raw,axis=1)
        U=raw/norms[:,None]; t=x[128*k:]
        X=self.P@U.T
        Y=(U@self.J)@U.T
        v=np.stack([np.diag(Y[r,r]) for r in range(8)])
        dc,da,dv,mc=self.coefficients(self.dw@U.T+t,v)
        return U,t,norms,X,Y,dc,da,dv,mc

    def evaluate(self,x,gradient=True,details=False):
        U,t,norms,X,Y,dc,da,dv,mc=self.geometry(x)
        k=len(t)
        Kts=np.zeros((128,k)); Kss=np.zeros((k,k))
        xp=np.ones_like(X); yp=np.ones_like(Y)
        for n in range(self.degree):
            xp*=X; yp*=Y
            Kts+=self.wn[n]*np.einsum("ri,qj,rqij->ij",self.Ds[n],dc[n],xp,optimize=True)
            Kss+=self.wn[n]*np.einsum("ri,qj,rqij->ij",dc[n],dc[n],yp,optimize=True)
        Kss=(Kss+Kss.T)/2
        chol=cho_factor(Kss+self.ridge*np.eye(k),lower=True,check_finite=False)
        T=cho_solve(chol,Kts.T,check_finite=False).T
        HT=self.H@T
        benefit=np.sum(HT*Kts)
        loss=1-benefit/self.total
        if details:
            B=self.Ab@T
            return dict(loss=loss,U=U,t=t,C=U@self.Li,B=B,
                        ms=self.ms,mc=mc,Kss=Kss,Kts=Kts,
                        condition=np.linalg.cond(Kss+self.ridge*np.eye(k)))
        if not gradient: return loss
        gx=np.zeros_like(X); gy=np.zeros_like(Y)
        ga=np.zeros_like(mc)[None,:]+np.zeros((8,k))
        gv=np.zeros_like(ga)
        zx=-2*HT/self.total
        zy=(T.T@HT)/self.total
        xp=np.ones_like(X); yp=np.ones_like(Y)
        for n in range(self.degree):
            order=n+1; w=self.wn[n]
            gx+=w*order*xp*self.Ds[n][:,None,:,None]*dc[n][None,:,None,:]*zx[None,None,:,:]
            gy+=w*order*yp*dc[n][:,None,:,None]*dc[n][None,:,None,:]*zy[None,None,:,:]
            xp*=X; yp*=Y
            gd=w*(np.einsum("ij,ri,rqij->qj",zx,self.Ds[n],xp,optimize=True)
                  +2*np.einsum("ij,ri,rqij->qj",zy,dc[n],yp,optimize=True))
            ga+=gd*da[n]; gv+=gd*dv[n]
        gu=np.einsum("rqij,rqik->jk",gx,self.P,optimize=True)
        gu+=2*np.einsum("rqij,jk,rqlk->il",gy,U,self.J,optimize=True)
        gu+=ga.T@self.dw
        for r in range(8): gu+=2*gv[r,:,None]*(U@self.J[r,r])
        gu=(gu-np.sum(gu*U,axis=1)[:,None]*U)/norms[:,None]
        grad=np.r_[gu.ravel(),ga.sum(0)]
        self.calls+=1
        return loss,grad

    def greedy(self,k=20):
        R=self.Ktt.copy()
        selected=[]
        for _ in range(k):
            gain=np.einsum("ij,ij->j",R,self.H@R)/(np.maximum(np.diag(R),1e-14)+self.ridge)
            gain[selected]=-np.inf
            j=int(np.argmax(gain)); selected.append(j)
            v=R[:,j].copy()
            R-=np.outer(v,v)/(R[j,j]+self.ridge)
            R=(R+R.T)/2
        U=self.L[selected]
        x=np.r_[U.ravel(),self.ts[selected]]
        return x,selected

    def save_candidate(self,x,path):
        z=self.evaluate(x,details=True)
        d=np.load("/work/folded.npz")
        np.savez(path,
                 conv6_w=(z["C"]@self.E).reshape(20,128,7,1).astype(np.float64),
                 conv6_b=(z["C"]@self.base+z["t"]).astype(np.float64),
                 fc1_w=z["B"].astype(np.float64),
                 fc1_b=(d["c"]+self.Ab@z["ms"]-z["B"]@z["mc"]).astype(np.float64))
        return z
'''
Path("/work/tensor_factor.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor
import numpy as np
obj=TensorFactor()
x,selected=obj.greedy()
f,g=obj.evaluate(x)
print("tensor total",obj.total,"ridge",obj.ridge,"greedy indices",selected)
print("initial relative tensor error",f,"gradient norm",np.linalg.norm(g))
for j in [0,37,128,600,1300,2559,2560,2569,2579]:
    e=np.zeros_like(x); e[j]=2e-6
    numeric=(obj.evaluate(x+e,gradient=False)-obj.evaluate(x-e,gradient=False))/(4e-6)
    print("derivative",j,"analytic",g[j],"finite difference",numeric,"difference",g[j]-numeric)
np.savez("/work/start.npz",x=x,selected=selected)
z=obj.save_candidate(x,"/work/initial.npz")
print("initial kernel condition",z["condition"])
