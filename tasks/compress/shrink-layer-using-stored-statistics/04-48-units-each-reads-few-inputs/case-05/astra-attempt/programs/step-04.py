# WHY: Implement closed-form Gaussian ReLU population moments and compare them with supplied normalization tensors.
import numpy as np
from pathlib import Path
module = r'''
import numpy as np
from scipy.special import ndtr, owens_t

def relu_pair_moments(a,b,rho):
    # Unit-variance Gaussian positive parts: raw product and derivative wrt correlation.
    a,b,rho=np.broadcast_arrays(a,b,np.asarray(rho))
    q=np.clip(rho,-1,1)
    s=np.sqrt(np.maximum(1-q*q,1e-28))
    pa=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    pb=np.exp(-b*b/2)/np.sqrt(2*np.pi)
    P=(ndtr(a)+ndtr(b))/2-owens_t(a,(b/a-q)/s)-owens_t(b,(a/b-q)/s)-(1-np.sign(a)*np.sign(b))/4
    P=np.maximum(P,0)
    product=(a*b+q)*P+a*pb*ndtr((a-q*b)/s)+b*pa*ndtr((b-q*a)/s)+s*pa*np.exp(-((b-q*a)/s)**2/2)/np.sqrt(2*np.pi)
    plus=q>1-1e-12
    minus=q<-1+1e-12
    t=np.minimum(a,b)
    product=np.where(plus,(1+a*b)*ndtr(t)+np.maximum(a,b)*np.exp(-t*t/2)/np.sqrt(2*np.pi),product)
    P=np.where(plus,ndtr(t),P)
    pm=np.maximum(ndtr(a)+ndtr(b)-1,0)
    product=np.where(minus,np.where(a+b>0,(a*b-1)*pm+b*pa+a*pb,0),product)
    P=np.where(minus,pm,P)
    return product,P

class MomentSystem:
    def __init__(self):
        D=np.load('/work/source_weights.npz')
        S=np.load('/work/moment_setup.npz')
        C=np.load('/work/covariance_constraints.npz')
        self.A=S['A']; self.mh=S['mh']; self.g=D['g1']; self.a=D['be1']/self.g
        self.W2=D['W2']; self.v2=D['v2']
        self.Sigma0=C['Sigma0']; self.N=C['null_basis']
        self.i,self.j=np.triu_indices(48,1)
        i,j=self.i,self.j
        self.r0=(self.A@self.Sigma0@self.A.T)[i,j]
        self.R=np.einsum('pi,kij,pj->pk',self.A[i],self.N,self.A[j])
        self.Q=2*self.W2[:,i]*self.W2[:,j]*self.g[i]*self.g[j]
        phi=np.exp(-self.a*self.a/2)/np.sqrt(2*np.pi)
        self.varh=self.g**2*((1+self.a**2)*ndtr(self.a)+self.a*phi)-self.mh**2
        self.offset=(self.W2**2)@self.varh
        self.mean_product=(self.mh[i]/self.g[i])*(self.mh[j]/self.g[j])
    def calc(self,t):
        rho=self.r0+self.R@t
        raw,P=relu_pair_moments(self.a[self.i],self.a[self.j],rho)
        var=self.offset+self.Q@(raw-self.mean_product)
        jac=(self.Q*P)@self.R
        return var,jac,rho
    def covariance(self,t):
        rho=self.r0+self.R@t
        raw,_=relu_pair_moments(self.a[self.i],self.a[self.j],rho)
        C=np.diag(self.varh)
        C[self.i,self.j]=self.g[self.i]*self.g[self.j]*(raw-self.mean_product)
        C[self.j,self.i]=C[self.i,self.j]
        return C
'''
Path('/work/gaussian_moments.py').write_text(module)
import sys
sys.path.insert(0,'/work')
from gaussian_moments import MomentSystem
M=MomentSystem()
t=np.zeros(len(M.N))
v,J,rho=M.calc(t)
print("v2 maximum relative residual:",np.max(np.abs(v/M.v2-1)))
print("v2 relative residual norm:",np.linalg.norm(v/M.v2-1))
print("Variance constraint Jacobian rank:",np.linalg.matrix_rank(J))
print("Jacobian singular values:",np.linalg.svd(J/M.v2[:,None],compute_uv=False))
print("Hidden covariance minimum eigenvalue:",np.linalg.eigvalsh(M.covariance(t))[0])
print("W2 nonzero counts per row:",np.count_nonzero(M.W2,axis=1))
print("v2 residuals:",v/M.v2-1)
np.savez('/work/moment_initial.npz',C=M.covariance(t),var=v,J=J)
