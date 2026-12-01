
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from factorize import coefficients
from spatial_factorize import SpatialFactorizer

def kernel_parts(fac,C,t):
    XR=fac.R@C.T
    YR=C[None,None,:,:]@XR
    sc=np.sqrt(np.maximum(np.array([np.diag(YR[p,p]) for p in range(8)]),1e-14))
    tc=(fac.delta@C.T+t[None,:])/sc
    cc,dc=coefficients(tc.ravel(),fac.N)
    cc=cc.reshape(fac.N+1,8,20); dc=dc.reshape(fac.N+1,8,20)
    ac=cc*sc[None,:,:]
    X=XR/(fac.ss[:,None,:,None]*sc[None,:,None,:])
    Y=YR/(sc[:,None,:,None]*sc[None,:,None,:])
    Ksc=np.zeros((128,20)); Kcc=np.zeros((20,20))
    Jxs=np.zeros_like(X); Jms=np.zeros_like(X); Jvs=np.zeros_like(X)
    Jyc=np.zeros_like(Y); Jmc=np.zeros_like(Y); Jvc=np.zeros_like(Y)
    xp=np.ones_like(X); yp=np.ones_like(Y)
    for n in range(1,fac.N+1):
        w=fac.hn[n]/64
        Jxs+=w*n*fac.cs[n][:,None,:,None]*cc[n][None,:,None,:]*xp
        Jyc+=w*n*cc[n][:,None,:,None]*cc[n][None,:,None,:]*yp
        xp=xp*X; yp=yp*Y
        Ksc+=(w*fac.asrc[n][:,None,:,None]*ac[n][None,:,None,:]*xp).sum(axis=(0,1))
        Kcc+=(w*ac[n][:,None,:,None]*ac[n][None,:,None,:]*yp).sum(axis=(0,1))
        Jms+=w*fac.asrc[n][:,None,:,None]*dc[n][None,:,None,:]*xp
        vv=((1-n)*cc[n]-tc*dc[n])/(2*sc)
        Jvs+=w*fac.asrc[n][:,None,:,None]*vv[None,:,None,:]*xp
        Jmc+=w*dc[n][:,None,:,None]*ac[n][None,:,None,:]*yp
        Jvc+=w*vv[:,None,:,None]*ac[n][None,:,None,:]*yp
    return dict(Ksc=Ksc,Kcc=Kcc,mean=ac[0].mean(axis=0),XR=XR,
                Jxs=Jxs,Jms=Jms,Jvs=Jvs,Jyc=Jyc,Jmc=Jmc,Jvc=Jvc,
                dmean=dc[0]/8,dvar=cc[2]*np.sqrt(2)/(2*sc)/8)

def kernel_backward(fac,C,part,B,M,gmean):
    Lxs=-2*B[None,None,:,:]*part['Jxs']
    Lyc=M[None,None,:,:]*part['Jyc']
    dC=(Lxs.swapaxes(-1,-2)@fac.R).sum(axis=(0,1))
    dC+=2*(Lyc@part['XR'].swapaxes(-1,-2)).sum(axis=(0,1))
    dm=(-2*B[None,None,:,:]*part['Jms']).sum(axis=(0,2))
    dv=(-2*B[None,None,:,:]*part['Jvs']).sum(axis=(0,2))
    dm+=2*(M[None,None,:,:]*part['Jmc']).sum(axis=(1,3))
    dv+=2*(M[None,None,:,:]*part['Jvc']).sum(axis=(1,3))
    dm+=part['dmean']*gmean[None,:]
    dv+=part['dvar']*gmean[None,:]
    dC+=dm.T@fac.delta
    for p in range(8):
        dC+=2*(dv[p,:,None]*C)@fac.R[p,p]
    return dC,dm.sum(axis=0)

class EnsembleFactorizer:
    def __init__(self,facets,weights,ridge=1e-4):
        self.facets=facets; self.weights=np.array(weights)/np.sum(weights)
        self.ref=facets[0]; self.Q=self.ref.Q; self.G=self.ref.G
        self.CGG=self.ref.CGG; self.ridge=ridge
        self.U=self.ref.U; self.invU=self.ref.invU
        self.source_mean=sum(w*f.source_mean for w,f in zip(self.weights,facets))
        self.Kss=sum(w*(f.Kss+np.outer(f.source_mean-self.source_mean,f.source_mean-self.source_mean))
                     for w,f in zip(self.weights,facets))
        self.constant=np.sum(self.CGG*self.Kss)

    def unpack(self,x):
        return self.ref.unpack(x)
    def pack(self,C,t):
        return self.ref.pack(C,t)

    def calculate(self,x,details=False):
        C,t,V,norm=self.unpack(x)
        parts=[kernel_parts(f,C,t) for f in self.facets]
        mean=sum(w*p['mean'] for w,p in zip(self.weights,parts))
        Ksc=np.zeros((128,20)); Kcc=np.zeros((20,20))
        for w,f,p in zip(self.weights,self.facets,parts):
            ms=f.source_mean-self.source_mean; mc=p['mean']-mean
            Ksc+=w*(p['Ksc']+np.outer(ms,mc))
            Kcc+=w*(p['Kcc']+np.outer(mc,mc))
        Kcc=(Kcc+Kcc.T)/2
        Kcc.flat[::21]+=self.ridge
        T=cho_solve(cho_factor(Kcc,lower=True,check_finite=False),Ksc.T,check_finite=False).T
        D=self.G@T; B=self.CGG@T; M=T.T@self.CGG@T
        loss=self.constant-np.sum(B*Ksc)
        gC=np.zeros_like(C); gt=np.zeros_like(t)
        for w,f,p in zip(self.weights,self.facets,parts):
            gmean=-2*B.T@(f.source_mean-self.source_mean)+2*M@(p['mean']-mean)
            a,b=kernel_backward(f,C,p,B,M,gmean)
            gC+=w*a; gt+=w*b
        gV=gC@self.invU.T
        gV=(gV-V*np.sum(gV*V,axis=1,keepdims=True))/norm
        grad=np.r_[gV.ravel(),gt]/self.constant
        if details:
            per=[]
            for f,p in zip(self.facets,parts):
                biasdelta=self.G@(f.source_mean-self.source_mean)-D@(p['mean']-mean)
                per.append((f.constant-2*np.sum(B*p['Ksc'])+np.sum(M*p['Kcc'])
                            +biasdelta@self.Q@biasdelta)/f.constant)
            return dict(loss=loss/self.constant,C=C,t=t,D=D,candidate_mean=mean,
                        source_mean=self.source_mean,per_geometry=np.array(per),
                        tensor_loss=loss-self.ridge*np.trace(M),ridge_loss=self.ridge*np.trace(M))
        return loss/self.constant,grad

    def optimize(self,x,maxiter=500):
        return minimize(self.calculate,x,jac=True,method='L-BFGS-B',
            bounds=[(None,None)]*(20*128)+[(-2.,8.)]*20,
            options=dict(maxiter=maxiter,ftol=1e-11,gtol=2e-7,maxcor=25,maxls=35))

def load_ensemble():
    P=np.load('/work/tensor_geometry.npz')
    S=np.load('/work/folded.npz')
    facets=[]
    for name,scale in [('central',1.),('weak',1.),('strong',1.),('central',.55),('central',1.45)]:
        J=np.load('/work/metric_'+name+'.npz')
        R=J['R']*scale
        rb=sum(R[p,p] for p in range(8))/8+J['delta'].T@J['delta']/8
        facets.append(SpatialFactorizer(R,J['delta'],rb,J['hn'],P['G'],P['t6'],S['H']))
    Q=np.load('/work/head_metric.npz')['Q']
    for f in facets:
        f.Q=Q
        f.CGG=f.G.T@Q@f.G
        f.constant=np.sum(f.CGG*f.Kss)
        f.local.Q=Q
        f.local.C=f.CGG
        f.local.constant=np.sum(f.local.C*f.local.Kss)
    return EnsembleFactorizer(facets,[.4,.15,.15,.15,.15])
