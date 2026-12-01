# WHY: Implement and validate analytic Gaussian moment equations, without evaluating any network input.
import numpy as np
from scipy.special import ndtr, owens_t
from scipy.integrate import quad
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr, owens_t

def relu_pair_moments(a,b,r):
    """E[(Z+a)+ (T+b)+] and its rho derivative, for standard joint Gaussians."""
    a,b,r=np.broadcast_arrays(a,b,r)
    e=np.empty_like(r,dtype=float)
    p=np.empty_like(r,dtype=float)
    phia=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    phib=np.exp(-b*b/2)/np.sqrt(2*np.pi)
    pa,pb=ndtr(a),ndtr(b)
    hi=r>=1-1e-12
    lo=r<=-1+1e-12
    mid=~(hi|lo)
    if np.any(hi):
        c=np.minimum(a[hi],b[hi])
        p[hi]=ndtr(c)
        e[hi]=(1+a[hi]*b[hi])*p[hi]+np.maximum(a[hi],b[hi])*np.exp(-c*c/2)/np.sqrt(2*np.pi)
    if np.any(lo):
        p[lo]=np.maximum(pa[lo]+pb[lo]-1,0)
        e[lo]=np.where(a[lo]+b[lo]>0,
            (a[lo]*b[lo]-1)*p[lo]+b[lo]*phia[lo]+a[lo]*phib[lo],0)
    if np.any(mid):
        aa,bb,rr=a[mid],b[mid],r[mid]
        ss=np.sqrt(1-rr*rr)
        pp=(0.5*(pa[mid]+pb[mid])
            -owens_t(aa,(bb/aa-rr)/ss)
            -owens_t(bb,(aa/bb-rr)/ss)
            -0.25*(1-np.sign(aa)*np.sign(bb)))
        pp=np.clip(pp,0,1)
        p[mid]=pp
        e[mid]=((rr+aa*bb)*pp
             +aa*phib[mid]*ndtr((aa-rr*bb)/ss)
             +bb*phia[mid]*ndtr((bb-rr*aa)/ss)
             +ss/(2*np.pi)*np.exp(-(aa*aa-2*rr*aa*bb+bb*bb)/(2*ss*ss)))
    return e,p

class MomentModel:
    def __init__(self, path='/work/source_arrays.npz', linear='/work/linear_moments.npz'):
        d=np.load(path); l=np.load(linear)
        self.W1=d['W1']; self.W2=d['W2']; self.v1=d['v1']; self.v2=d['v2']
        self.g=d['g1']; self.t=d['be1']/self.g
        self.mean=l['mean_h']; self.var=l['var_h']
        self.S0=np.einsum('k,kij->ij',l['s0'],l['basis'])
        self.NB=np.einsum('kl,kij->lij',l['N'],l['basis'])
        self.A=self.W1/np.sqrt(self.v1[:,None])
        self.ii,self.jj=np.triu_indices(len(self.g),1)
        self.r0=np.einsum('ki,ij,kj->k',self.A[self.ii],self.S0,self.A[self.jj])
        self.dr=np.einsum('ki,lij,kj->kl',self.A[self.ii],self.NB,self.A[self.jj])
        self.q=self.mean/self.g
        self.B=2*self.W2[:,self.ii]*self.W2[:,self.jj]*self.g[self.ii]*self.g[self.jj]
        self.base=(self.W2*self.W2)@self.var
    def sigma(self,theta):
        return self.S0+np.einsum('k,kij->ij',theta,self.NB)
    def evaluate(self,theta,jac=True):
        r=self.r0+self.dr@theta
        e,p=relu_pair_moments(self.t[self.ii],self.t[self.jj],r)
        cov=e-self.q[self.ii]*self.q[self.jj]
        pred=self.base+self.B@cov
        residual=(pred-self.v2)/self.v2
        if jac:
            J=((self.B*p)@self.dr)/self.v2[:,None]
            return residual,J
        return residual
    def hidden_cov(self,Sigma):
        R=self.A@Sigma@self.A.T
        e,_=relu_pair_moments(self.t[self.ii],self.t[self.jj],R[self.ii,self.jj])
        C=np.diag(self.var)
        C[self.ii,self.jj]=(e-self.q[self.ii]*self.q[self.jj])*self.g[self.ii]*self.g[self.jj]
        C[self.jj,self.ii]=C[self.ii,self.jj]
        return C
'''
Path('/work/moments.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from moments import MomentModel, relu_pair_moments
M=MomentModel()
theta=np.zeros(M.NB.shape[0])
res,J=M.evaluate(theta)
S=M.S0
print('initial relative v2 residual RMS/max', np.sqrt(np.mean(res*res)),np.max(np.abs(res)))
print('fixed correlation pairs',np.sum(np.linalg.norm(M.dr,axis=1)<1e-10))
print('initial correlations min/max',M.r0.min(),M.r0.max())
print('Jacobian singular values', np.linalg.svd(J,compute_uv=False))
for a,b,r in [(-.8,.4,-.7),(.2,.7,.9),(-1.4,-.1,.5),(.03,-.9,-.95)]:
    e,p=relu_pair_moments(np.array(a),np.array(b),np.array(r))
    s=np.sqrt(1-r*r)
    def integrand(z):
        mu=r*z+b
        return (z+a)*(s*np.exp(-mu*mu/(2*s*s))/np.sqrt(2*np.pi)+mu*ndtr(mu/s))*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    integ=quad(integrand,-a,np.inf,epsabs=1e-12,epsrel=1e-12)[0]
    print('analytic integral check',a,b,r, float(e),integ,'difference',float(e)-integ)
np.savez('/work/moment_start.npz', theta=theta, residual=res, jacobian=J)
