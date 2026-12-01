# WHY: Implement analytic Gaussian ReLU covariance equations and their derivatives; no input samples or network evaluations are used.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import null_space
from numpy.polynomial.legendre import leggauss

class MomentModel:
    def __init__(self, order=96):
        d=np.load("/work/source_weights.npz")
        lin=np.load("/work/linear_moments.npz")
        self.d={k:d[k] for k in d.files}
        self.B=lin["B"]; self.S0=lin["S0"]
        lam,Q=np.linalg.eigh(self.S0)
        self.root=(Q*np.sqrt(lam))@Q.T
        self.basis=lin["basis"]
        Bw=self.B@self.root
        Lw=np.einsum("ia,kab,ib->ik",Bw,self.basis,Bw)
        Nw=null_space(Lw,rcond=1e-12)
        self.E=np.einsum("kl,kab->lab",Nw,self.basis)
        self.dS=np.einsum("ia,kab,bj->kij",self.root,self.E,self.root)
        self.npar=len(self.E)
        self.R0=self.B@self.S0@self.B.T
        self.ii,self.jj=np.triu_indices(48,1)
        self.dR=np.einsum("ia,kab,ib->ik",self.B[self.ii],self.dS,self.B[self.jj])
        self.r0=self.R0[self.ii,self.jj]
        self.g=d["g1"]
        assert np.all(self.g>0)
        self.t=d["be1"]/self.g
        self.phi=np.exp(-self.t**2/2)/np.sqrt(2*np.pi)
        self.Phi=ndtr(self.t)
        self.mstd=self.phi+self.t*self.Phi
        self.mean=self.g*self.mstd
        self.var=self.g**2*((1+self.t**2)*self.Phi+self.t*self.phi-self.mstd**2)
        self.a=self.t[self.ii]; self.b=self.t[self.jj]
        self.gg=self.g[self.ii]*self.g[self.jj]
        self.pp=self.Phi[self.ii]*self.Phi[self.jj]
        self.mm=self.mstd[self.ii]*self.mstd[self.jj]
        self.T=2*d["W2"][:,self.ii]*d["W2"][:,self.jj]
        self.vbase=(d["W2"]**2)@self.var
        q,w=leggauss(order)
        self.q=(q+1)/2; self.w=w/2

    def pair_moments(self,r):
        if np.max(np.abs(r))>1+1e-8:
            raise ValueError("Nonphysical pair correlation")
        r=np.clip(r,-1,1)
        angle=np.arcsin(r)
        th=angle[:,None]*self.q[None,:]
        sn=np.sin(th); cs2=np.cos(th)**2
        exponent=-(self.a[:,None]**2+self.b[:,None]**2
                   -2*self.a[:,None]*self.b[:,None]*sn)/(2*cs2)
        dens=np.exp(np.minimum(exponent,0))/(2*np.pi)
        prob=self.pp+angle*(dens@self.w)
        cov=r*self.pp+angle*np.sum((r[:,None]-sn)*dens*self.w[None,:],axis=1)
        plus=r>1-1e-12
        minus=r<-1+1e-12
        if np.any(plus):
            a,b=self.a[plus],self.b[plus]
            lo=np.minimum(a,b); hi=np.maximum(a,b)
            ph=np.exp(-lo**2/2)/np.sqrt(2*np.pi)
            prob[plus]=ndtr(lo)
            cov[plus]=(1+a*b)*ndtr(lo)+hi*ph-self.mm[plus]
        if np.any(minus):
            a,b=self.a[minus],self.b[minus]
            pp=np.maximum(ndtr(a)+ndtr(b)-1,0)
            pa=np.exp(-a*a/2)/np.sqrt(2*np.pi)
            pb=np.exp(-b*b/2)/np.sqrt(2*np.pi)
            prod=np.where(a+b>0,(a*b-1)*pp+b*pa+a*pb,0)
            prob[minus]=pp
            cov[minus]=prod-self.mm[minus]
        return self.gg*cov,self.gg*prob

    def covariance(self,p):
        pairs,_=self.pair_moments(self.r0+self.dR@p)
        C=np.diag(self.var)
        C[self.ii,self.jj]=pairs
        C[self.jj,self.ii]=pairs
        return C

    def equations(self,p,jac=True):
        pairs,deriv=self.pair_moments(self.r0+self.dR@p)
        pred=self.vbase+self.T@pairs
        residual=(pred-self.d["v2"])/self.d["v2"]
        if jac:
            J=(self.T@(deriv[:,None]*self.dR))/self.d["v2"][:,None]
            return residual,J
        return residual

    def sigma(self,p):
        return self.S0+np.einsum("k,kab->ab",p,self.dS)

    def whitened_sigma(self,p):
        return np.eye(12)+np.einsum("k,kab->ab",p,self.E)
'''
Path("/work/moment_model.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from moment_model import MomentModel
model=MomentModel()
p=np.zeros(model.npar)
r,J=model.equations(p)
print("Moment residual norm, maximum:",np.linalg.norm(r),np.max(np.abs(r)))
print("Mean z2 consistency:",np.max(np.abs(model.d["W2"]@model.mean+model.d["b2"]-model.d["m2"])))
print("Jacobian singular values:",np.linalg.svd(J,compute_uv=False))
print("Hidden covariance minimum eigenvalue:",np.linalg.eigvalsh(model.covariance(p))[0])
print("Exactly collinear hidden pairs:",np.sum(np.abs(model.r0)>1-1e-12))
m2=MomentModel(order=192)
r2,J2=m2.equations(p)
print("96/192 quadrature agreement:",np.max(np.abs(r-r2)),np.max(np.abs(J-J2)))
