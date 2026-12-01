# WHY: Recover the Gaussian covariance by solving equations between supplied normalization weights, using analytic population moments only.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
threadpool_limits(2)

module = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

class MomentEquations:
    def __init__(self, order=80):
        self.w=np.load("/work/source_weights.npz")
        q=np.load("/work/moment_setup.npz")
        self.N=q["N"]; self.basis=q["basis"]; self.theta=q["theta"]
        self.eh=q["eh"]; self.vh=q["vh"]
        u,s,vt=np.linalg.svd(q["D"],full_matrices=True)
        self.constraint_rank=int(np.sum(s>s[0]*1e-12))
        self.null=vt[self.constraint_rank:].T
        self.S0=np.einsum("k,kij->ij",self.theta,self.basis)
        self.Sbasis=np.einsum("kl,kij->lij",self.null,self.basis)
        self.i,self.j=np.triu_indices(48,1)
        self.r0=(self.N@self.S0@self.N.T)[self.i,self.j]
        self.K=np.einsum("pi,kij,pj->pk",self.N[self.i],self.Sbasis,self.N[self.j])
        self.scale=np.abs(self.w["g1"])
        self.a=self.w["be1"][self.i]/self.scale[self.i]
        self.b=self.w["be1"][self.j]/self.scale[self.j]
        self.pa=ndtr(self.a); self.pb=ndtr(self.b)
        self.fa=np.exp(-self.a**2/2)/np.sqrt(2*np.pi)
        self.fb=np.exp(-self.b**2/2)/np.sqrt(2*np.pi)
        self.ss=self.scale[self.i]*self.scale[self.j]
        self.emprod=self.eh[self.i]*self.eh[self.j]
        self.T=2*self.w["W2"][:,self.i]*self.w["W2"][:,self.j]
        self.vconst=(self.w["W2"]**2)@self.vh
        self.nodes,self.weights=leggauss(order)

    def offdiag(self,r):
        # Analytic E[ReLU(g_i Z_i+beta_i) ReLU(g_j Z_j+beta_j)].
        rc=np.clip(r,-1,1)
        e=np.empty_like(rc); p=np.empty_like(rc)
        pos=rc>1-1e-11; neg=rc<-1+1e-11; reg=~(pos|neg)
        if np.any(pos):
            a=self.a[pos]; b=self.b[pos]
            lo=np.minimum(a,b); hi=np.maximum(a,b)
            p[pos]=ndtr(lo)
            e[pos]=(1+a*b)*p[pos]+hi*np.exp(-lo*lo/2)/np.sqrt(2*np.pi)
        if np.any(neg):
            a=self.a[neg]; b=self.b[neg]
            p[neg]=np.maximum(self.pa[neg]+self.pb[neg]-1,0)
            e[neg]=np.where(a+b>0,(a*b-1)*p[neg]+b*self.fa[neg]+a*self.fb[neg],0)
        if np.any(reg):
            a=self.a[reg]; b=self.b[reg]; rr=rc[reg]
            angle=np.arcsin(rr)
            t=np.sin(angle[:,None]*(self.nodes[None,:]+1)/2)
            integrand=np.exp(-0.25*((a-b)[:,None]**2/(1-t)+(a+b)[:,None]**2/(1+t)))
            pp=self.pa[reg]*self.pb[reg]+angle/(4*np.pi)*(integrand@self.weights)
            pp=np.clip(pp,np.maximum(self.pa[reg]+self.pb[reg]-1,0),np.minimum(self.pa[reg],self.pb[reg]))
            p[reg]=pp
            sd=np.sqrt((1-rr)*(1+rr))
            ex=np.exp(-0.25*((a-b)**2/(1-rr)+(a+b)**2/(1+rr)))
            e[reg]=(rr+a*b)*pp+a*self.fb[reg]*ndtr((a-rr*b)/sd)+b*self.fa[reg]*ndtr((b-rr*a)/sd)+sd/(2*np.pi)*ex
        # Smooth boundary extension is used only for intermediate equation-solver iterates.
        e+=(r-rc)*p
        return self.ss*e-self.emprod,self.ss*p

    def cov(self,t):
        c,der=self.offdiag(self.r0+self.K@t)
        C=np.diag(self.vh)
        C[self.i,self.j]=c; C[self.j,self.i]=c
        return C

    def fun_jac(self,t):
        c,der=self.offdiag(self.r0+self.K@t)
        v=self.vconst+self.T@c
        residual=(v-self.w["v2"])/self.w["v2"]
        jac=((self.T*der[None,:])@self.K)/self.w["v2"][:,None]
        return residual,jac

    def sigma(self,t):
        return self.S0+np.einsum("k,kij->ij",t,self.Sbasis)
'''
open("/work/gaussian_moments.py","w").write(module)
import sys,time
sys.path.insert(0,"/work")
from gaussian_moments import MomentEquations
m=MomentEquations()
t0=np.zeros(m.null.shape[1])
f0,J0=m.fun_jac(t0)
print("Covariance degrees of freedom",len(t0))
print("Initial v2 relative residual norm and max",np.linalg.norm(f0),np.max(np.abs(f0)))
print("Initial Jacobian singular values",np.linalg.svd(J0,compute_uv=False))
start=time.time()
result=least_squares(lambda t:m.fun_jac(t)[0],t0,jac=lambda t:m.fun_jac(t)[1],
                     ftol=1e-13,xtol=1e-13,gtol=1e-13,max_nfev=300,verbose=0)
S=m.sigma(result.x); C=m.cov(result.x)
f,J=m.fun_jac(result.x)
print("Solver",result.message,"evaluations",result.nfev,"seconds",time.time()-start)
print("Final moment relative residual norm and max",np.linalg.norm(f),np.max(np.abs(f)))
print("Recovered Sigma eigenvalues",np.linalg.eigvalsh(S))
print("Hidden covariance eigenvalues",np.linalg.eigvalsh(C))
print("Correlation extrema",(m.r0+m.K@result.x).min(),(m.r0+m.K@result.x).max())
np.savez("/work/recovered_moments.npz",t=result.x,Sigma=S,C=C,eh=m.eh,residual=f)
