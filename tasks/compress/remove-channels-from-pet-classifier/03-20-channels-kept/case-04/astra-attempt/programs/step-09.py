# WHY: Implement a robust, multi-metric weight-tensor objective; it uses no network evaluations or example data.
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtr
from tensor_compression import coeff

class RobustTensorCompression:
    def __init__(self,W,Ks,weights=None,dim=128,degree=24,readout_weight=.5,ridge=1e-5):
        self.W=W; self.Ks=Ks; self.degree=degree; self.ridge=ridge; self.dim=dim
        self.weights=np.ones(len(Ks))/len(Ks) if weights is None else np.asarray(weights)
        self.K=sum(w*K for w,K in zip(self.weights,Ks))
        ev,E=np.linalg.eigh(self.K); ix=np.argsort(ev)[::-1][:dim]
        self.ev=ev[ix]; self.E=E[:,ix]
        self.Pmap=self.E.T/np.sqrt(self.ev)[:,None]
        self.Us=[]
        for K in Ks:
            e,u=np.linalg.eigh(K)
            self.Us.append(u*np.sqrt(np.maximum(e,1e-12))[None,:])
        self.tsrc=W["bn6_beta"].astype(float)/W["bn6_gamma"]
        self.V=W["fc1_w"].astype(float)*W["bn6_gamma"][None,:]
        F2=W["fc2_w"].astype(float)
        self.O=np.eye(128)+readout_weight*F2.T@F2
        self.G=self.V.T@self.O@self.V
        self.a,_=coeff(self.tsrc,degree)
        self.const=0.
        for w,K in zip(self.weights,Ks):
            for d in range(1,degree+1):
                self.const+=w*np.sum(self.G*np.outer(self.a[d-1],self.a[d-1])*K**d)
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
        for w,U in zip(self.weights,self.Us):
            Z=P@U; r=np.linalg.norm(Z,axis=1)
            Bm=Z/r[:,None]
            tt=t/r
            aa,da=coeff(tt,self.degree)
            a=aa*r[None,:]
            S=U@Bm.T; C=Bm@Bm.T
            Sm=[S]; Cm=[C]
            for d in range(2,self.degree+1):
                Sm.append(Sm[-1]*S); Cm.append(Cm[-1]*C)
            for d in range(1,self.degree+1):
                J+=w*np.outer(self.a[d-1],a[d-1])*Sm[d-1]
                H+=w*np.outer(a[d-1],a[d-1])*Cm[d-1]
            phi=np.exp(-tt*tt/2)/np.sqrt(2*np.pi)
            mean=r*phi+t*ndtr(tt)
            caches.append((w,U,r,Bm,tt,aa,da,a,S,C,Sm,Cm,phi,mean))
        means=np.stack([c[-1] for c in caches])
        meanbar=self.weights@means
        for w,m in zip(self.weights,means):
            delta=m-meanbar
            H+=w*np.outer(delta,delta)
        cf=cho_factor(H+self.ridge*np.eye(20),lower=True,check_finite=False)
        Z=cho_solve(cf,J.T,check_finite=False).T
        Q=self.G@Z; R=Z.T@self.G@Z
        loss=self.const-np.sum(J*Q)
        if return_weights:
            D=self.V@Z
            return loss,P,t,D,meanbar,{"const":self.const,"Dnorm":np.linalg.norm(D),
                                      "condition":np.linalg.cond(H+self.ridge*np.eye(20))}
        gP=np.zeros_like(P); gt=np.zeros(20)
        for cache in caches:
            w,U,r,Bm,tt,aa,da,a,S,C,Sm,Cm,phi,mean=cache
            JS=np.zeros_like(J); HC=np.zeros_like(H); gc=np.zeros_like(a)
            for d in range(1,self.degree+1):
                sa=self.a[d-1]; ca=a[d-1]
                Sp=np.ones_like(S) if d==1 else Sm[d-2]
                Cp=np.ones_like(C) if d==1 else Cm[d-2]
                JS+=d*np.outer(sa,ca)*Sp
                HC+=d*np.outer(ca,ca)*Cp
                gc[d-1]=-2*np.sum(Q*sa[:,None]*Sm[d-1],axis=0)+2*np.sum(R*ca[None,:]*Cm[d-1],axis=1)
            gb=-2*(Q*JS).T@U+2*(R*HC)@Bm
            gr=np.sum(gc*(aa-tt[None,:]*da),axis=0)
            gtt=np.sum(gc*da,axis=0)
            gm=2*R@(mean-meanbar)
            gr+=gm*phi; gtt+=gm*ndtr(tt)
            gz=(gb-np.sum(gb*Bm,axis=1)[:,None]*Bm)/r[:,None]+gr[:,None]*Bm
            gP+=w*gz@U.T
            gt+=w*gtt
        gb=gP@self.Pmap.T
        graw=(gb-np.sum(gb*B,axis=1)[:,None]*B)/n[:,None]
        return loss,np.r_[graw.ravel(),gt]
    def from_P(self,P,t):
        B=P@self.E*np.sqrt(self.ev)[None,:]
        radius=np.linalg.norm(B,axis=1)
        return np.r_[(B/radius[:,None]).ravel(),t/radius]
    def candidate(self,x,path):
        loss,P,t,D,meanbar,stats=self.fun(x,True)
        W=self.W
        sd=np.sqrt(W["bn6_var"].astype(float)+1e-5)
        C=W["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
        cb=(W["conv6_b"].astype(float)-W["bn6_mean"])/sd
        conv=P@C; bias=P@cb+t
        msrc=np.exp(-self.tsrc**2/2)/np.sqrt(2*np.pi)+self.tsrc*ndtr(self.tsrc)
        fcb=W["fc1_b"].astype(float)+self.V@msrc-D@meanbar
        np.savez(path,conv6_w=conv.reshape(20,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),fc1_w=D.astype(np.float64),fc1_b=fcb.astype(np.float64))
        return stats
'''
Path("/work/robust_tensor_compression.py").write_text(code)
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
from robust_tensor_compression import RobustTensorCompression
W=dict(np.load("/work/source_weights.npz"))
setup=np.load("/work/compression_setup.npz")
old=TensorCompression(W,setup["K"],dim=40)
xold=np.load("/work/tensor_best_state.npz")["x"]
_,B,t,_,_=old.fun(xold,True)
obj=RobustTensorCompression(W,[setup["Kraw"],setup["Kmetric"]])
x=obj.from_P(B@old.Pmap,t)
f,g=obj.fun(x)
print("robust tensor loss",f,"relative",f/obj.const)
rng=np.random.default_rng(128)
for mode in ["all","directions","shifts"]:
    d=rng.normal(size=x.size)
    if mode=="directions": d[-20:]=0
    if mode=="shifts": d[:-20]=0
    d/=np.linalg.norm(d); eps=1e-5
    fd=(obj.fun(x+eps*d)[0]-obj.fun(x-eps*d)[0])/(2*eps)
    print(mode,"finite difference",fd,"analytic",g@d,"error",fd-g@d)
np.savez("/work/robust_initial.npz",x=x)
