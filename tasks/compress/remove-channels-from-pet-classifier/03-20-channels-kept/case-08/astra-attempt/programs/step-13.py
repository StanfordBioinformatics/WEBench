# WHY: Build a consensus factorisation of two weight-derived tensor metrics, with shared submitted weights.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from robust_tensor import RobustTensor

class ConsensusTensor(RobustTensor):
    def __init__(self,degree=12):
        super().__init__(degree)
        alt=np.load("/work/completed_metric.npz")
        self.fields=[]
        for G,P,J in [(self.G,self.P,self.J),(alt["G"],alt["P"],alt["J"])]:
            vs=np.stack([np.diag(G[r,r]) for r in range(8)])
            sd,_,_,sm,_,_=self.multicoeff(self.off+self.ts,vs)
            self.fields.append(dict(G=G,P=P,J=J,sd=sd,sm=sm))
        self.ms=sum(.5*(self.probs@f["sm"]) for f in self.fields)
        self.Ktt=np.zeros((128,128))
        for f in self.fields:
            f["center"]=f["sm"]-self.ms
            self.Ktt+=.5*(f["center"].T*self.probs)@f["center"]
            gp=np.ones_like(f["G"])
            for n in range(self.degree):
                gp*=f["G"]
                for m,p in enumerate(self.probs):
                    self.Ktt+=.5*p*self.wn[n]*np.einsum("ri,qj,rqij->ij",f["sd"][m,n],f["sd"][m,n],gp,optimize=True)
        self.Ktt=(self.Ktt+self.Ktt.T)/2
        self.total=np.sum(self.H*self.Ktt)
        self.ridge=2e-5*np.trace(self.Ktt)/128

    def evaluate(self,x,gradient=True,details=False):
        k=len(x)//129
        raw=x[:128*k].reshape(k,128); norms=np.linalg.norm(raw,axis=1)
        U=raw/norms[:,None]; t=x[128*k:]
        a=self.dw@U.T+t
        data=[]
        for f in self.fields:
            X=f["P"]@U.T; Y=(U@f["J"])@U.T
            v=np.stack([np.diag(Y[r,r]) for r in range(8)])
            dc,da,dv,means,ma,mv=self.multicoeff(a,v)
            data.append(dict(X=X,Y=Y,dc=dc,da=da,dv=dv,means=means,ma=ma,mv=mv))
        mc=sum(.5*(self.probs@d["means"]) for d in data)
        Kts=np.zeros((128,k)); Kss=np.zeros((k,k))
        for f,d in zip(self.fields,data):
            centered=d["means"]-mc
            d["center"]=centered
            Kts+=.5*(f["center"].T*self.probs)@centered
            Kss+=.5*(centered.T*self.probs)@centered
            xp=np.ones_like(d["X"]); yp=np.ones_like(d["Y"])
            for n in range(self.degree):
                xp*=d["X"]; yp*=d["Y"]
                for m,p in enumerate(self.probs):
                    w=.5*p*self.wn[n]
                    Kts+=w*np.einsum("ri,qj,rqij->ij",f["sd"][m,n],d["dc"][m,n],xp,optimize=True)
                    Kss+=w*np.einsum("ri,qj,rqij->ij",d["dc"][m,n],d["dc"][m,n],yp,optimize=True)
        Kss=(Kss+Kss.T)/2
        chol=cho_factor(Kss+self.ridge*np.eye(k),lower=True,check_finite=False)
        T=cho_solve(chol,Kts.T,check_finite=False).T
        HT=self.H@T
        loss=1-np.sum(HT*Kts)/self.total
        if details:
            return dict(loss=loss,U=U,t=t,C=U@self.Li,B=self.Ab@T,ms=self.ms,mc=mc,
                        Kss=Kss,Kts=Kts,condition=np.linalg.cond(Kss+self.ridge*np.eye(k)))
        if not gradient:return loss
        zx=-2*HT/self.total; zy=T.T@HT/self.total
        gu=np.zeros_like(U); gt=np.zeros(k)
        for f,d in zip(self.fields,data):
            X,Y,dc,da,dv=[d[q] for q in ["X","Y","dc","da","dv"]]
            gx=np.zeros_like(X); gy=np.zeros_like(Y)
            ga=np.zeros((8,k)); gv=np.zeros((8,k))
            for m,p in enumerate(self.probs):
                gm=.5*p*(f["center"][m]@zx+2*d["center"][m]@zy)
                ga+=d["ma"][m]*gm; gv+=d["mv"][m]*gm
            xp=np.ones_like(X); yp=np.ones_like(Y)
            for n in range(self.degree):
                order=n+1
                for m,p in enumerate(self.probs):
                    w=.5*p*self.wn[n]
                    gx+=w*order*xp*f["sd"][m,n][:,None,:,None]*dc[m,n][None,:,None,:]*zx[None,None,:,:]
                    gy+=w*order*yp*dc[m,n][:,None,:,None]*dc[m,n][None,:,None,:]*zy[None,None,:,:]
                xp*=X; yp*=Y
                for m,p in enumerate(self.probs):
                    w=.5*p*self.wn[n]
                    gd=w*(np.einsum("ij,ri,rqij->qj",zx,f["sd"][m,n],xp,optimize=True)
                          +2*np.einsum("ij,ri,rqij->qj",zy,dc[m,n],yp,optimize=True))
                    ga+=gd*da[m,n]; gv+=gd*dv[m,n]
            gu+=np.einsum("rqij,rqik->jk",gx,f["P"],optimize=True)
            gu+=2*np.einsum("rqij,jk,rqlk->il",gy,U,f["J"],optimize=True)
            gu+=ga.T@self.dw
            for r in range(8):gu+=2*gv[r,:,None]*(U@f["J"][r,r])
            gt+=ga.sum(0)
        gu=(gu-np.sum(gu*U,axis=1)[:,None]*U)/norms[:,None]
        self.calls+=1
        return loss,np.r_[gu.ravel(),gt]
'''
Path("/work/consensus_tensor.py").write_text(code)
import sys,numpy as np
sys.path.insert(0,"/work")
from consensus_tensor import ConsensusTensor
obj=ConsensusTensor()
x=np.load("/work/robust_best.npz")["x"]
f,g=obj.evaluate(x)
print("consensus tensor total",obj.total,"initial error",f)
for j in [0,1300,2560,2563,2579]:
    e=np.zeros_like(x); e[j]=2e-6
    num=(obj.evaluate(x+e,gradient=False)-obj.evaluate(x-e,gradient=False))/4e-6
    print("derivative",j,g[j],num,"difference",g[j]-num)
xg,sel=obj.greedy()
np.savez("/work/consensus_start.npz",x=xg,selected=sel)
print("consensus greedy objective",obj.evaluate(xg,gradient=False),"indices",sel)
