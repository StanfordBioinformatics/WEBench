# WHY: Extend weight-tensor matching to fixed pooling geometry and multiple algebraic coefficient scales.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from tensor_compression import TensorCompression, coeff

class SpatialTensorCompression(TensorCompression):
    def __init__(self,C,F,sig,mu,Cs,weights,Q=None,degree=16,ridge=1e-4,
                 scales=(2**-.5,1.,2**.5),scaleweights=(.25,.5,.25)):
        super().__init__(C,F,sig,mu,Q,degree,ridge)
        self.Cs=np.asarray(Cs)
        self.weights=np.asarray(weights)
        self.Ms=np.einsum("ab,sbc,dc->sad",self.invU,self.Cs,self.invU,optimize=True)
        self.UMs=np.einsum("ab,sbc->sac",self.U,self.Ms,optimize=True)
        self.scales=np.asarray(scales)
        sw=np.asarray(scaleweights)/self.scales**2
        self.sw=sw/sw.sum()
        self.A=[]; self.MS=[]
        for s in self.scales:
            a,_=coeff(mu/sig/s,degree)
            self.A.append(a*sig[None,:]*s)
            tt=mu/sig/s
            self.MS.append(sig*s*np.exp(-tt*tt/2)/np.sqrt(2*np.pi)+mu*ndtr(tt))
        self.A=np.array(self.A); self.MS=np.array(self.MS)
        self.msbar=self.sw@self.MS
        self.MScenter=self.MS-self.msbar
        self.Kss=np.einsum("s,si,sj->ij",self.sw,self.MScenter,self.MScenter)
        self.constants=np.zeros(degree+1)
        self.constants[0]=np.sum(self.B*self.Kss)
        powers=self.Cs.copy()
        for p in range(1,degree+1):
            spatial=np.sum(self.weights[:,None,None]*powers,axis=0)
            scale=np.einsum("s,si,sj->ij",self.sw,self.A[:,p-1],self.A[:,p-1])
            K=spatial*scale
            self.constants[p]=np.sum(self.B*K)
            self.Kss+=K
            powers*=self.Cs
        self.constant=self.constants.sum()
    def evaluate(self,x,details=False):
        Y,norm,V,t=self.unpack(x)
        H=np.einsum("sij,kj->sik",self.UMs,V,optimize=True)
        G=np.einsum("ki,sij,lj->skl",V,self.Ms,V,optimize=True)
        AC=[]; DAC=[]; MC=[]; DMC=[]
        for s in self.scales:
            a,da=coeff(t/s,self.degree)
            AC.append(s*a); DAC.append(da)
            MC.append(s*np.exp(-(t/s)**2/2)/np.sqrt(2*np.pi)+t*ndtr(t/s))
            DMC.append(ndtr(t/s))
        AC=np.array(AC); DAC=np.array(DAC)
        MC=np.array(MC); DMC=np.array(DMC)
        mcbar=self.sw@MC
        MCcenter=MC-mcbar
        DMCcenter=DMC-self.sw@DMC
        Ksc=np.einsum("s,si,sj->ij",self.sw,self.MScenter,MCcenter)
        Kcc=np.einsum("s,si,sj->ij",self.sw,MCcenter,MCcenter)
        Hp=H.copy(); Gp=G.copy()
        hfeatures=[]; gfeatures=[]
        for p in range(1,self.degree+1):
            h=np.sum(self.weights[:,None,None]*Hp,axis=0)
            g=np.sum(self.weights[:,None,None]*Gp,axis=0)
            hs=np.einsum("s,si,sj->ij",self.sw,self.A[:,p-1],AC[:,p-1])
            gs=np.einsum("s,si,sj->ij",self.sw,AC[:,p-1],AC[:,p-1])
            Ksc+=h*hs; Kcc+=g*gs
            hfeatures.append((h,hs)); gfeatures.append((g,gs))
            Hp*=H; Gp*=G
        Kcc=(Kcc+Kcc.T)/2
        L=cho_factor(Kcc+self.ridge*np.eye(self.k),lower=True,check_finite=False)
        Z=cho_solve(L,Ksc.T,check_finite=False).T
        P=self.F@Z
        Dsc=self.B@Z
        Dcc=Z.T@Dsc
        loss=self.constant-np.sum(Ksc*Dsc)
        GH=np.zeros_like(H); GG=np.zeros_like(G)
        gt=-2*np.einsum("ij,s,si,sj->j",Dsc,self.sw,self.MScenter,DMCcenter,optimize=True)
        gt+=2*np.einsum("ij,s,sj,si->i",Dcc,self.sw,MCcenter,DMCcenter,optimize=True)
        errors=[]
        if details:
            kzsc=np.einsum("s,si,sj->ij",self.sw,self.MScenter,MCcenter)
            kzcc=np.einsum("s,si,sj->ij",self.sw,MCcenter,MCcenter)
            errors.append(self.constants[0]+np.sum(Dcc*kzcc)-2*np.sum(Dsc*kzsc))
        Hp=np.ones_like(H); Gp=np.ones_like(G)
        for p in range(1,self.degree+1):
            h,hs=hfeatures[p-1]; g,gs=gfeatures[p-1]
            GH+=-2*p*self.weights[:,None,None]*(Dsc*hs)[None,:,:]*Hp
            GG+=p*self.weights[:,None,None]*(Dcc*gs)[None,:,:]*Gp
            dhs=np.einsum("s,si,sj->ij",self.sw,self.A[:,p-1],DAC[:,p-1])
            dgs=np.einsum("s,si,sj->ij",self.sw,DAC[:,p-1],AC[:,p-1])
            gt+=-2*np.sum(Dsc*h*dhs,axis=0)
            gt+=2*np.sum(Dcc*g*dgs,axis=1)
            if details:
                errors.append(self.constants[p]+np.sum(Dcc*g*gs)-2*np.sum(Dsc*h*hs))
            Hp*=H; Gp*=G
        gV=np.einsum("sik,sij->kj",GH,self.UMs,optimize=True)
        gV+=np.einsum("skl,li,sji->kj",GG,V,self.Ms,optimize=True)
        gV+=np.einsum("slk,li,sij->kj",GG,V,self.Ms,optimize=True)
        gY=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norm[:,None]
        grad=np.r_[gY.ravel(),gt]
        self.calls+=1
        if details:
            return {"loss":loss,"errors":np.array(errors),"P":P,"V":V,"t":t,
                    "R":V@self.invU,"msbar":self.msbar,"mcbar":mcbar,
                    "condition":np.linalg.cond(Kcc+self.ridge*np.eye(self.k))}
        return loss,grad
'''
Path("/work/spatial_compression.py").write_text(code)
import sys,time
sys.path.insert(0,"/work")
from spatial_compression import SpatialTensorCompression
import numpy as np
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
S=np.load("/work/pooling_metrics.npz")
ratio=S["pooled"].sum()/S["local"].sum()
weights=.75*S["ws"]/ratio
weights[6]+=.25
model=SpatialTensorCompression(D["C"],Z["F"],Z["sig"],Z["mu"],S["Cs"],weights,Q=D["Q"])
x=np.load("/work/opt_pairs.npz")["x"]
start=time.time()
val,grad=model.evaluate(x)
rng=np.random.default_rng(39)
v=rng.normal(size=x.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(model.evaluate(x+eps*v)[0]-model.evaluate(x-eps*v)[0])/(2*eps)
print("Gradient check:",grad@v,fd)
print("Initial objective, constant:",val,model.constant)
print("Evaluation/check time:",time.time()-start)
print("Initial per-degree errors:",model.evaluate(x,True)["errors"])
np.savez("/work/spatial_design.npz",weights=weights)
