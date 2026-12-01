# WHY: Implement affine-aware outer-product weight tensors and their derivatives, with spatial pooling.
from pathlib import Path
code=r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize

def coefficients(sigma,beta,degree):
    t=beta/sigma
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    a=np.empty((degree,)+sigma.shape)
    ds=np.empty_like(a); db=np.empty_like(a)
    a[0]=sigma*ndtr(t)
    db[0]=phi
    ds[0]=ndtr(t)-t*phi
    for n in range(2,degree+1):
        f=phi*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n))
        fp=phi*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n))
        a[n-1]=sigma*f
        db[n-1]=fp
        ds[n-1]=f-t*fp
    return a,ds,db

class AffineTensor:
    def __init__(self,G,B,rh,wh,F,ridge=8e-5,degree=12):
        self.nr=G.shape[0]; self.n=G.shape[2]; self.k=28
        self.G=G.reshape(-1,self.n,self.n)
        self.Gdiag=np.stack([G[r,r] for r in range(self.nr)])
        self.B=B; self.F=F; self.ridge=ridge; self.degree=degree
        self.ir=np.repeat(np.arange(self.nr),self.nr)
        self.js=np.tile(np.arange(self.nr),self.nr)
        self.sig=np.sqrt(np.diagonal(self.Gdiag,axis1=1,axis2=2))
        self.a,_,_=coefficients(self.sig,B,degree)
        self.alpha=np.array([np.sum(wh*rh**n) for n in range(1,degree+1)])
        Savg=self.Gdiag.mean(0)
        e,U=np.linalg.eigh(Savg)
        self.root=(U*np.sqrt(e)[None,:])@U.T
        self.invroot=(U/np.sqrt(e)[None,:])@U.T
        cs=self.G/(self.sig[self.ir,:,None]*self.sig[self.js,None,:])
        Kss=np.zeros((self.n,self.n))
        for j in range(degree):
            Kss+=self.alpha[j]*np.mean(
                self.a[j,self.ir,:,None]*self.a[j,self.js,None,:]*cs**(j+1),axis=0)
        self.Kss=Kss
        self.total=np.sum((F.T@F)*Kss)
        self.calls=0
    def getP(self,x):
        X=x.reshape(self.k,self.n)
        nx=np.linalg.norm(X,axis=1)
        Q=X/nx[:,None]
        return Q@self.invroot,Q,nx
    def calc(self,x,grad=True):
        P,Q,nx=self.getP(x)
        Gp=self.G@P.T
        PG=P[None,:,:]@self.G
        Gpp=PG@P.T
        beta=self.B@P.T
        sigma=np.sqrt(np.maximum(np.einsum('ki,rij,kj->rk',P,self.Gdiag,P),1e-16))
        a,ds,db=coefficients(sigma,beta,self.degree)
        nsc=self.sig[self.ir,:,None]*sigma[self.js,None,:]
        ncc=sigma[self.ir,:,None]*sigma[self.js,None,:]
        csc=Gp/nsc; ccc=Gpp/ncc
        Ksc=np.zeros_like(csc); Kcc=np.zeros_like(ccc)
        if grad:
            Dsc=np.zeros_like(csc); Ssc=np.zeros_like(csc); Bsc=np.zeros_like(csc)
            Dcc=np.zeros_like(ccc); Scc=np.zeros_like(ccc); Bcc=np.zeros_like(ccc)
        powersc=np.ones_like(csc); powercc=np.ones_like(ccc)
        for j in range(self.degree):
            n=j+1; al=self.alpha[j]
            source=self.a[j,self.ir,:,None]
            cand=a[j,self.js,None,:]
            candr=a[j,self.ir,:,None]
            if grad:
                Dsc+=al*source*cand*n*powersc/nsc
                Dcc+=al*candr*cand*n*powercc/ncc
            powersc=powersc*csc; powercc=powercc*ccc
            Ksc+=al*source*cand*powersc
            Kcc+=al*candr*cand*powercc
            if grad:
                radial=ds[j,self.js,None,:]-n*cand/sigma[self.js,None,:]
                Ssc+=al*source*radial*powersc
                Scc+=al*candr*radial*powercc
                Bsc+=al*source*db[j,self.js,None,:]*powersc
                Bcc+=al*candr*db[j,self.js,None,:]*powercc
        Ksc=Ksc.mean(0); Kcc=Kcc.mean(0)
        D=self.F@Ksc
        C=cho_solve(cho_factor(Kcc+self.ridge*np.eye(self.k),lower=True),D.T).T
        loss=self.total-np.sum(D*C)
        if not grad: return loss,P,C,sigma,beta
        gs=-2*self.F.T@C
        gc=C.T@C
        gp=np.matmul((gs[None]*Dsc).transpose(0,2,1),self.G).sum(0)
        gp+=2*np.matmul((gc[None]*Dcc).transpose(0,2,1),PG).sum(0)
        br=np.sum(gs[None]*Bsc,axis=1)+2*np.sum(gc[None]*Bcc,axis=1)
        gp+=br.T@self.B[self.js]
        sr=(np.sum(gs[None]*Ssc,axis=1)+2*np.sum(gc[None]*Scc,axis=1))/sigma[self.js]
        gp+=np.einsum('rk,rki->ki',sr,P[None,:,:]@self.Gdiag[self.js])
        gp/=self.nr**2
        gq=gp@self.invroot.T
        gx=(gq-(gq*Q).sum(1)[:,None]*Q)/nx[:,None]
        self.calls+=1
        return loss,gx.ravel()
    def optimize(self,P,maxiter=700):
        return minimize(self.calc,(P@self.root).ravel(),jac=True,method='L-BFGS-B',
            options={'maxiter':maxiter,'maxcor':25,'ftol':1e-10,'gtol':2e-6,'maxls':35})
    def export(self,x,A,b,fb,filename):
        loss,P,C,sig,beta=self.calc(x,False)
        # Fixed scalar weight transform for the constant tensor component.
        def constant(s,t):
            q=t/s
            return s*np.exp(-q*q/2)/np.sqrt(2*np.pi)+t*ndtr(q)
        source0=constant(self.sig,self.B).mean(0)
        cand0=constant(sig,beta).mean(0)
        newfb=fb+self.F@source0-C@cand0
        np.savez(filename,conv6_w=(P@A).reshape(self.k,128,7,1).astype(np.float64),
                 conv6_b=(P@b).astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=newfb.astype(np.float64))
        return P,C,newfb
'''
Path('/work/affine_tensor.py').write_text(code)
import numpy as np, sys, time
sys.path.insert(0,'/work')
from affine_tensor import AffineTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
R=np.load('/work/path_metric.npz')['R']
obj=AffineTensor(M['G'],M['B'],M['rh'],M['wh'],R@D['F'])
P=np.load('/work/path_solution.npz')['P']
x=(P@obj.root).ravel()
f,g=obj.calc(x)
rng=np.random.default_rng(47); v=rng.normal(size=x.shape); v/=np.linalg.norm(v)
eps=1e-5
fd=(obj.calc(x+eps*v,False)[0]-obj.calc(x-eps*v,False)[0])/(2*eps)
print('affine source tensor norm',obj.total,'initial loss',f,'relative',f/obj.total)
print('gradient check',fd,g@v,'absolute error',abs(fd-g@v))
