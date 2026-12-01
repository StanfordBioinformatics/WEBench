# WHY: Generalize tensor matching across fixed norm scales, using only algebraic weight tensors and BN parameters.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtr
from tensor_compression import coeff

class ScaleRobustCompression:
    def __init__(self,W,Ks,weights,dim=128,degree=24,readout_weight=.5,ridge=1e-5):
        self.W=W; self.Ks=Ks; self.weights=np.asarray(weights,dtype=float)
        self.dim=dim; self.degree=degree; self.ridge=ridge
        self.K=sum(w*K for w,K in zip(self.weights,Ks))
        ev,E=np.linalg.eigh(self.K); ix=np.argsort(ev)[::-1][:dim]
        self.ev=ev[ix]; self.E=E[:,ix]
        self.Pmap=self.E.T/np.sqrt(self.ev)[:,None]
        self.tsrc=W["bn6_beta"].astype(float)/W["bn6_gamma"]
        self.V=W["fc1_w"].astype(float)*W["bn6_gamma"][None,:]
        F2=W["fc2_w"].astype(float)
        F2=F2-F2.mean(axis=0,keepdims=True)
        self.O=np.eye(128)+readout_weight*F2.T@F2
        self.G=self.V.T@self.O@self.V
        self.source=[]
        self.const=0.
        for w,K in zip(self.weights,Ks):
            ev,U=np.linalg.eigh(K)
            U=U*np.sqrt(np.maximum(ev,1e-12))[None,:]
            r=np.sqrt(np.diag(K))
            Un=U/r[:,None]
            Kn=K/r[:,None]/r[None,:]
            ts=self.tsrc/r
            aa,_=coeff(ts,degree)
            a=aa*r[None,:]
            m=r*np.exp(-ts**2/2)/np.sqrt(2*np.pi)+self.tsrc*ndtr(ts)
            for d in range(1,degree+1):
                self.const+=w*np.sum(self.G*np.outer(a[d-1],a[d-1])*Kn**d)
            self.source.append((w,U,Un,a,m))
        self.msrcbar=sum(c[0]*c[-1] for c in self.source)
        for w,U,Un,a,m in self.source:
            delta=m-self.msrcbar
            self.const+=w*delta@self.G@delta
    def unpack(self,x):
        raw=x[:20*self.dim].reshape(20,self.dim)
        n=np.linalg.norm(raw,axis=1)
        B=raw/n[:,None]
        t=x[20*self.dim:]
        return B,t,raw,n
    def fun(self,x,return_weights=False):
        B,t,raw,n=self.unpack(x)
        P=B@self.Pmap
        caches=[]
        J=np.zeros((128,20)); H=np.zeros((20,20))
        for w,U,Un,sa,msrc in self.source:
            Z=P@U; r=np.linalg.norm(Z,axis=1); Bm=Z/r[:,None]
            tt=t/r; aa,da=coeff(tt,self.degree); a=aa*r[None,:]
            S=Un@Bm.T; C=Bm@Bm.T
            Sm=[S]; Cm=[C]
            for d in range(2,self.degree+1):
                Sm.append(Sm[-1]*S); Cm.append(Cm[-1]*C)
            for d in range(1,self.degree+1):
                J+=w*np.outer(sa[d-1],a[d-1])*Sm[d-1]
                H+=w*np.outer(a[d-1],a[d-1])*Cm[d-1]
            phi=np.exp(-tt*tt/2)/np.sqrt(2*np.pi)
            mean=r*phi+t*ndtr(tt)
            caches.append((w,U,Un,sa,msrc,r,Bm,tt,aa,da,a,S,C,Sm,Cm,phi,mean))
        meanbar=sum(c[0]*c[-1] for c in caches)
        for c in caches:
            w,msrc,mean=c[0],c[4],c[-1]
            ds=msrc-self.msrcbar; dc=mean-meanbar
            J+=w*np.outer(ds,dc); H+=w*np.outer(dc,dc)
        cf=cho_factor(H+self.ridge*np.eye(20),lower=True,check_finite=False)
        Z=cho_solve(cf,J.T,check_finite=False).T
        Q=self.G@Z; R=Z.T@self.G@Z
        loss=self.const-np.sum(J*Q)
        if return_weights:
            D=self.V@Z
            return loss,P,t,D,meanbar,{"const":self.const,"Dnorm":np.linalg.norm(D),
                                     "condition":np.linalg.cond(H+self.ridge*np.eye(20))}
        gP=np.zeros_like(P); gt=np.zeros(20)
        for c in caches:
            w,U,Un,sa,msrc,r,Bm,tt,aa,da,a,S,C,Sm,Cm,phi,mean=c
            JS=np.zeros_like(J); HC=np.zeros_like(H); gc=np.zeros_like(a)
            for d in range(1,self.degree+1):
                s=sa[d-1]; ca=a[d-1]
                Sp=np.ones_like(S) if d==1 else Sm[d-2]
                Cp=np.ones_like(C) if d==1 else Cm[d-2]
                JS+=d*np.outer(s,ca)*Sp
                HC+=d*np.outer(ca,ca)*Cp
                gc[d-1]=-2*np.sum(Q*s[:,None]*Sm[d-1],axis=0)+2*np.sum(R*ca[None,:]*Cm[d-1],axis=1)
            gb=-2*(Q*JS).T@Un+2*(R*HC)@Bm
            gr=np.sum(gc*(aa-tt[None,:]*da),axis=0)
            gtt=np.sum(gc*da,axis=0)
            gm=2*(R@(mean-meanbar)-Q.T@(msrc-self.msrcbar))
            gr+=gm*phi; gtt+=gm*ndtr(tt)
            gz=(gb-np.sum(gb*Bm,axis=1)[:,None]*Bm)/r[:,None]+gr[:,None]*Bm
            gP+=w*gz@U.T; gt+=w*gtt
        gb=gP@self.Pmap.T
        graw=(gb-np.sum(gb*B,axis=1)[:,None]*B)/n[:,None]
        return loss,np.r_[graw.ravel(),gt]
    def from_P(self,P,t):
        B=P@self.E*np.sqrt(self.ev)[None,:]
        radius=np.linalg.norm(B,axis=1)
        return np.r_[(B/radius[:,None]).ravel(),t/radius]
    def candidate(self,x,path):
        loss,P,t,D,meanbar,stats=self.fun(x,True)
        W=self.W; sd=np.sqrt(W["bn6_var"].astype(float)+1e-5)
        C=W["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
        cb=(W["conv6_b"].astype(float)-W["bn6_mean"])/sd
        conv=P@C; bias=P@cb+t
        fcb=W["fc1_b"].astype(float)+self.V@self.msrcbar-D@meanbar
        np.savez(path,conv6_w=conv.reshape(20,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),fc1_w=D.astype(np.float64),fc1_b=fcb.astype(np.float64))
        return stats

def setup_scale_objective(W,setup,degree=24):
    Ks=[]; weights=[]
    # Squared norm scales average to one: .4*.5 + .4*1 + .2*2 = 1.
    for scale2,weight in [(.5,.4),(1.,.4),(2.,.2)]:
        for key in ["Kraw","Kmetric"]:
            Ks.append(scale2*setup[key])
            weights.append(weight/2)
    return ScaleRobustCompression(W,Ks,weights,degree=degree)
'''
Path("/work/scale_robust_compression.py").write_text(code)
import sys,numpy as np
sys.path.insert(0,"/work")
from robust_tensor_compression import RobustTensorCompression
from scale_robust_compression import setup_scale_objective
W=dict(np.load("/work/source_weights.npz")); setup=np.load("/work/compression_setup.npz")
old=RobustTensorCompression(W,[setup["Kraw"],setup["Kmetric"]])
xo=np.load("/work/robust_best_state.npz")["x"]
_,P,t,_,_,_=old.fun(xo,True)
obj=setup_scale_objective(W,setup); x=obj.from_P(P,t)
f,g=obj.fun(x)
print("scale-robust initial objective",f,"relative",f/obj.const)
rng=np.random.default_rng(70)
for mode in ["all","directions","shifts"]:
    d=rng.normal(size=x.size)
    if mode=="directions": d[-20:]=0
    if mode=="shifts": d[:-20]=0
    d/=np.linalg.norm(d); eps=1e-5
    fd=(obj.fun(x+eps*d)[0]-obj.fun(x-eps*d)[0])/(2*eps)
    print(mode,"finite difference",fd,"analytic",g@d,"error",fd-g@d)
np.savez("/work/scale_initial.npz",x=x)
