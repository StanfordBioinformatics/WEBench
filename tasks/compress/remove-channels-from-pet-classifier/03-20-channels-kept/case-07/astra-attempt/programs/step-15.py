# WHY: Implement padding-aware weight-tensor factorization; no network or sample activations are computed.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from tensor_compression import TensorCompression,coeff

def expanded_coeff(mean,var,scales,degree):
    # Algebraic Hermite coefficient maps of affine hyperplane parameters.
    aa=[];dm=[];dv=[];means=[];mean_dm=[];mean_dv=[]
    root=np.sqrt(var)
    for scale in scales:
        t=mean/(scale*root)
        a,da=coeff(t,degree)
        phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
        powers=np.arange(1,degree+1)[:,None,None]
        aa.append(scale*var[None,:,:]**((1-powers)/2)*a)
        dm.append(var[None,:,:]**(-powers/2)*da)
        dv.append(.5*scale*var[None,:,:]**((-1-powers)/2)*((1-powers)*a-t[None,:,:]*da))
        means.append(scale*root*phi+mean*ndtr(t))
        mean_dm.append(ndtr(t))
        mean_dv.append(scale*phi/(2*root))
    return tuple(map(np.asarray,(aa,dm,dv,means,mean_dm,mean_dv)))

class BoundaryTensorCompression(TensorCompression):
    def __init__(self,Cref,F,sig,mu,Ccov,Gphys,delta,posweights,Q=None,degree=16,ridge=1e-4,
                 scales=(2**-.5,1.,2**.5),scaleweights=(.25,.5,.25)):
        super().__init__(Cref,F,sig,mu,Q,degree,ridge)
        self.Ccov=Ccov
        self.delta=delta
        self.pw=posweights
        self.positions=len(delta)
        self.Cdiag=np.array([Ccov[r,r] for r in range(self.positions)])
        self.sourcevar=np.array([np.diag(x) for x in self.Cdiag])
        self.scales=np.asarray(scales)
        self.sw=np.asarray(scaleweights)/self.scales**2;self.sw/=self.sw.sum()
        source_mean=mu[None,:]/sig[None,:]+delta
        AS,_,_,MS,_,_=expanded_coeff(source_mean,self.sourcevar,self.scales,degree)
        self.AS=AS*sig[None,None,None,:]
        self.MS=MS.mean(1)*sig[None,:]
        self.msbar=self.sw@self.MS
        self.MScenter=self.MS-self.msbar
        firstcoef=np.einsum("l,lri,lsj->rsij",self.sw,self.AS[:,0],self.AS[:,0],optimize=True)
        ref=np.einsum("ij,rs,rsij,rsij->",self.B,self.pw,firstcoef,Ccov,optimize=True)
        phys=np.einsum("ij,rs,rsij,rsij->",self.B,self.pw,firstcoef,Gphys,optimize=True)
        self.Cfirst=.2*Ccov+.8*Gphys*(ref/phys)
        self.Kss=np.einsum("l,li,lj->ij",self.sw,self.MScenter,self.MScenter,optimize=True)
        self.constants=[np.sum(self.B*self.Kss)]
        power=Ccov.copy()
        for p in range(1,degree+1):
            coef=np.einsum("l,lri,lsj->rsij",self.sw,self.AS[:,p-1],self.AS[:,p-1],optimize=True)
            kp=self.Cfirst if p==1 else power
            K=np.einsum("rs,rsij,rsij->ij",self.pw,coef,kp,optimize=True)
            self.constants.append(np.sum(self.B*K))
            self.Kss+=K
            power*=Ccov
        self.constants=np.array(self.constants)
        self.constant=self.constants.sum()
    def from_R(self,R,t):
        V=R@self.U
        norm=np.linalg.norm(V,axis=1)
        return np.r_[(V/norm[:,None]).ravel(),t/norm]
    def evaluate(self,x,details=False):
        Y,norm,V,t=self.unpack(x)
        R=V@self.invU
        mean=t[None,:]+self.delta@R.T
        RCdiag=np.einsum("ki,rij->rkj",R,self.Cdiag,optimize=True)
        var=np.maximum(np.einsum("rki,ki->rk",RCdiag,R),1e-10)
        AC,DM,DV,MC,MCDM,MCDV=expanded_coeff(mean,var,self.scales,self.degree)
        MC=MC.mean(1)
        mcbar=self.sw@MC
        MCcenter=MC-mcbar
        H=np.einsum("rsij,kj->rsik",self.Ccov,R,optimize=True)
        G=np.einsum("ki,rsij,lj->rskl",R,self.Ccov,R,optimize=True)
        H1=np.einsum("rsij,kj->rsik",self.Cfirst,R,optimize=True)
        G1=np.einsum("ki,rsij,lj->rskl",R,self.Cfirst,R,optimize=True)
        Ksc=np.einsum("l,li,lj->ij",self.sw,self.MScenter,MCcenter,optimize=True)
        Kcc=np.einsum("l,li,lj->ij",self.sw,MCcenter,MCcenter,optimize=True)
        features=[]
        Hp=H.copy();Gp=G.copy()
        for p in range(1,self.degree+1):
            hc=np.einsum("l,lri,lsj->rsij",self.sw,self.AS[:,p-1],AC[:,p-1],optimize=True)
            gc=np.einsum("l,lri,lsj->rsij",self.sw,AC[:,p-1],AC[:,p-1],optimize=True)
            h=H1 if p==1 else Hp
            g=G1 if p==1 else Gp
            ks=np.einsum("rs,rsij,rsij->ij",self.pw,hc,h,optimize=True)
            kc=np.einsum("rs,rsij,rsij->ij",self.pw,gc,g,optimize=True)
            Ksc+=ks;Kcc+=kc
            features.append((hc,gc,ks,kc))
            Hp*=H;Gp*=G
        Kcc=(Kcc+Kcc.T)/2
        L=cho_factor(Kcc+self.ridge*np.eye(self.k),lower=True,check_finite=False)
        Z=cho_solve(L,Ksc.T,check_finite=False).T
        P=self.F@Z
        Dsc=self.B@Z
        Dcc=Z.T@Dsc
        loss=self.constant-np.sum(Ksc*Dsc)
        gradMC=2*self.sw[:,None]*(MCcenter@Dcc-self.MScenter@Dsc)
        gradmean=np.sum(gradMC[:,None,:]*MCDM,axis=0)/self.positions
        gradvar=np.sum(gradMC[:,None,:]*MCDV,axis=0)/self.positions
        GH=np.zeros_like(H);GG=np.zeros_like(G)
        GH1=np.zeros_like(H);GG1=np.zeros_like(G)
        errors=[]
        if details:
            ks=np.einsum("l,li,lj->ij",self.sw,self.MScenter,MCcenter,optimize=True)
            kc=np.einsum("l,li,lj->ij",self.sw,MCcenter,MCcenter,optimize=True)
            errors.append(self.constants[0]+np.sum(Dcc*kc)-2*np.sum(Dsc*ks))
        Hprev=np.ones_like(H);Gprev=np.ones_like(G)
        for p in range(1,self.degree+1):
            hc,gc,ks,kc=features[p-1]
            h=H1 if p==1 else Hprev*H
            g=G1 if p==1 else Gprev*G
            gradAC=-2*np.einsum("rs,ij,lri,rsij->lsj",self.pw,Dsc,self.AS[:,p-1],h,optimize=True)
            gradAC+=2*np.einsum("rs,ij,lsj,rsij->lri",self.pw,Dcc,AC[:,p-1],g,optimize=True)
            gradAC*=self.sw[:,None,None]
            gradmean+=np.sum(gradAC*DM[:,p-1],axis=0)
            gradvar+=np.sum(gradAC*DV[:,p-1],axis=0)
            gh=-2*p*self.pw[:,:,None,None]*Dsc[None,None,:,:]*hc*Hprev
            gg=p*self.pw[:,:,None,None]*Dcc[None,None,:,:]*gc*Gprev
            if p==1:
                GH1+=gh;GG1+=gg
            else:
                GH+=gh;GG+=gg
            if details:
                errors.append(self.constants[p]+np.sum(Dcc*kc)-2*np.sum(Dsc*ks))
            Hprev*=H;Gprev*=G
        gR=gradmean.T@self.delta+2*np.einsum("rk,rki->ki",gradvar,RCdiag,optimize=True)
        for gh,gg,C in ((GH,GG,self.Ccov),(GH1,GG1,self.Cfirst)):
            gR+=np.einsum("rsik,rsij->kj",gh,C,optimize=True)
            gR+=np.einsum("rskl,li,rsji->kj",gg,R,C,optimize=True)
            gR+=np.einsum("rslk,li,rsij->kj",gg,R,C,optimize=True)
        gt=gradmean.sum(0)
        gV=gR@self.invU.T
        gY=(gV-np.sum(gV*V,axis=1)[:,None]*V)/norm[:,None]
        grad=np.r_[gY.ravel(),gt]
        self.calls+=1
        if details:
            return {"loss":loss,"errors":np.array(errors),"P":P,"V":V,"t":t,"R":R,
                    "msbar":self.msbar,"mcbar":mcbar,"source_means":self.MS,
                    "candidate_means":MC,"candidate_variances":var,
                    "condition":np.linalg.cond(Kcc+self.ridge*np.eye(self.k))}
        return loss,grad
'''
Path("/work/boundary_compression.py").write_text(code)
import numpy as np,sys,time
sys.path.insert(0,"/work")
from boundary_compression import BoundaryTensorCompression
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
B=np.load("/work/boundary_metrics.npz")
model=BoundaryTensorCompression(B["Cref"],Z["F"],Z["sig"],Z["mu"],
       B["Ccov"],B["Gphys"],B["delta"],B["posweights"],Q=D["Q"])
O=np.load("/work/physical_pairs.npz")
x=model.from_R(O["R"],O["t"])
start=time.time()
val,g=model.evaluate(x)
rng=np.random.default_rng(91);v=rng.normal(size=len(x));v/=np.linalg.norm(v)
eps=1e-5
fd=(model.evaluate(x+eps*v)[0]-model.evaluate(x-eps*v)[0])/(2*eps)
print("Gradient check:",g@v,fd)
print("Initial objective and source norm:",val,model.constant)
print("Evaluation/check time:",time.time()-start)
print("Initial tensor errors:",model.evaluate(x,True)["errors"])
