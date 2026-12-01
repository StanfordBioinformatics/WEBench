# WHY: Implement and verify a weights-only tensor-decomposition objective for replacing 128 ReLU channels with 20.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, gammaln
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.cluster.vq import kmeans2

def coeff(t, degree=12):
    """Algebraic scalar coefficients determined only by BN shifts."""
    t=np.asarray(t)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    H=[np.ones_like(t),-t]
    for n in range(1,degree):
        H.append(-t*H[-1]-n*H[-2])
    a=[ndtr(t)]
    da=[phi]
    for d in range(2,degree+1):
        den=np.exp(.5*gammaln(d+1))
        a.append(phi*H[d-2]/den)
        da.append(phi*H[d-1]/den)
    return np.array(a),np.array(da)

class TensorCompression:
    def __init__(self,W,K,dim=40,degree=12,readout_weight=.5,ridge=1e-5):
        self.W=W; self.K=K; self.degree=degree; self.ridge=ridge
        ev,E=np.linalg.eigh(K)
        ix=np.argsort(ev)[::-1][:dim]
        self.ev=ev[ix]; self.E=E[:,ix]
        self.U=self.E*np.sqrt(self.ev)[None,:]
        self.Pmap=self.E.T/np.sqrt(self.ev)[:,None]
        self.dim=dim
        self.t=W["bn6_beta"].astype(float)/W["bn6_gamma"]
        self.V=W["fc1_w"].astype(float)*W["bn6_gamma"][None,:]
        F2=W["fc2_w"].astype(float)
        self.O=np.eye(128)+readout_weight*F2.T@F2
        self.G=self.V.T@self.O@self.V
        self.a,_=coeff(self.t,degree)
        TT=np.zeros((128,128))
        for d in range(1,degree+1):
            TT+=np.outer(self.a[d-1],self.a[d-1])*K**d
        self.const=np.sum(self.G*TT)
        self.t0=np.average(self.t,weights=np.linalg.norm(self.V,axis=0))
        self.last=None
    def unpack(self,x):
        raw=x[:20*self.dim].reshape(20,self.dim)
        n=np.linalg.norm(raw,axis=1)
        B=raw/n[:,None]
        t=x[20*self.dim:]
        return B,t,raw,n
    def fun(self,x,return_weights=False):
        B,t,raw,n=self.unpack(x)
        a,da=coeff(t,self.degree)
        S=self.U@B.T
        C=B@B.T
        J=np.zeros((128,20)); H=np.zeros((20,20))
        JS=np.zeros_like(J); HC=np.zeros_like(H)
        Jt=np.zeros_like(J); Ht=np.zeros_like(H)
        for d in range(1,self.degree+1):
            sa=self.a[d-1]
            ca=a[d-1]; cd=da[d-1]
            oc=sa[:,None]*ca[None,:]
            cc=ca[:,None]*ca[None,:]
            Sd=S**d; Cd=C**d
            J+=oc*Sd; H+=cc*Cd
            JS+=d*oc*S**(d-1)
            HC+=d*cc*C**(d-1)
            Jt+=sa[:,None]*cd[None,:]*Sd
            Ht+=cd[:,None]*ca[None,:]*Cd
        Hreg=H+self.ridge*np.eye(20)
        cf=cho_factor(Hreg,lower=True,check_finite=False)
        Z=cho_solve(cf,J.T,check_finite=False).T
        Q=self.G@Z
        R=Z.T@self.G@Z
        loss=self.const-np.sum(J*Q)
        gB=-2*(Q*JS).T@self.U+4*(R*HC)@B
        gt=-2*np.sum(Q*Jt,axis=0)+2*np.sum(R*Ht,axis=1)
        graw=(gB-np.sum(gB*B,axis=1)[:,None]*B)/n[:,None]
        if return_weights:
            D=self.V@Z
            return loss,B,t,D,{"const":self.const,"Dnorm":np.linalg.norm(D),"condition":np.linalg.cond(Hreg)}
        return loss,np.r_[graw.ravel(),gt]
    def init(self,seed=0,kind="cluster"):
        rng=np.random.default_rng(seed)
        if kind=="cluster":
            # Cluster incoming directions jointly with their downstream weight directions.
            U=self.U
            V=self.V.T/np.linalg.norm(self.V,axis=0)[:,None]
            data=np.concatenate([U,.5*V],axis=1)
            _,labels=kmeans2(data,20,iter=100,minit="++",seed=seed)
            B=np.array([U[labels==j].mean(axis=0) if np.any(labels==j) else U[rng.integers(128)] for j in range(20)])
            t=np.array([np.mean(self.t[labels==j]) if np.any(labels==j) else self.t0 for j in range(20)])
        elif kind=="signed":
            _,_,vh=np.linalg.svd(self.V@self.U,full_matrices=False)
            B=np.concatenate([vh[:10],-vh[:10]],axis=0)
            t=np.full(20,self.t0)
        else:
            B=rng.normal(size=(20,self.dim)); t=np.full(20,self.t0)
        B/=np.linalg.norm(B,axis=1,keepdims=True)
        return np.r_[B.ravel(),t]
    def candidate(self,x,path):
        loss,B,t,D,stats=self.fun(x,True)
        P=B@self.Pmap
        W=self.W
        sd=np.sqrt(W["bn6_var"].astype(float)+1e-5)
        C=W["conv6_w"].astype(float).reshape(128,-1)/sd[:,None]
        cb=(W["conv6_b"].astype(float)-W["bn6_mean"])/sd
        conv=P@C
        bias=P@cb+t
        # Analytic BN-parameter bias correction; no measured activations are used.
        phi=lambda v:np.exp(-v*v/2)/np.sqrt(2*np.pi)
        msrc=phi(self.t)+self.t*ndtr(self.t)
        mnew=phi(t)+t*ndtr(t)
        fcb=W["fc1_b"].astype(float)+self.V@msrc-D@mnew
        np.savez(path,conv6_w=conv.reshape(20,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),fc1_w=D.astype(np.float64),fc1_b=fcb.astype(np.float64))
        return stats
'''
Path("/work/tensor_compression.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from tensor_compression import TensorCompression
import numpy as np
W=dict(np.load("/work/source_weights.npz"))
C=W["conv6_w"].astype(float).reshape(128,-1)
C/=np.linalg.norm(C,axis=1,keepdims=True)
Kraw=C@C.T
Kmetric=np.load("/work/weight_metric.npz")["K"]
K=.5*Kraw+.5*Kmetric
obj=TensorCompression(W,K,dim=40)
x=obj.init(seed=0)
f,g=obj.fun(x)
rng=np.random.default_rng(2026)
print("initial tensor loss",f,"target squared norm",obj.const)
for _ in range(5):
    d=rng.normal(size=x.size); d/=np.linalg.norm(d)
    eps=1e-5
    fd=(obj.fun(x+eps*d)[0]-obj.fun(x-eps*d)[0])/(2*eps)
    print("directional derivative",fd,"analytic",g@d,"difference",fd-g@d)
np.savez("/work/compression_setup.npz",K=K,Kraw=Kraw,Kmetric=Kmetric)
