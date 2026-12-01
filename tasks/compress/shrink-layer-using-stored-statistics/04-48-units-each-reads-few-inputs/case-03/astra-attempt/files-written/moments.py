
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

class MomentEquations:
    def __init__(self, order=80):
        self.w = np.load("/work/source_weights.npz")
        t = np.load("/work/moment_setup.npz")
        self.A, self.S0, self.B = t["A"], t["S0"], t["B"]
        self.beta, self.mh, self.vh = t["beta"], t["mh"], t["vh"]
        self.ii, self.jj = np.triu_indices(48,1)
        i,j = self.ii,self.jj
        self.a,self.b = self.beta[i],self.beta[j]
        self.pa,self.pb = ndtr(self.a),ndtr(self.b)
        self.fa = np.exp(-self.a**2/2)/np.sqrt(2*np.pi)
        self.fb = np.exp(-self.b**2/2)/np.sqrt(2*np.pi)
        self.qa,self.qb = self.fa+self.a*self.pa,self.fb+self.b*self.pb
        self.gg = np.abs(self.w["g1"][i]*self.w["g1"][j])
        c0 = self.A@self.S0@self.A.T
        self.r0 = c0[i,j]
        dc = np.einsum("ni,kij,mj->nmk",self.A,self.B,self.A)
        self.R = dc[i,j,:]
        self.P = 2*self.w["W2"][:,i]*self.w["W2"][:,j]/self.w["v2"][:,None]
        self.diag = (self.w["W2"]**2@self.vh)/self.w["v2"]
        z,w = leggauss(order)
        self.nodes = (z+1)/2
        self.qweights = w/2
        self.last_t = None
    def sigma(self,t):
        return self.S0+np.einsum("k,kij->ij",t,self.B)
    def pairs(self,r):
        # Price's theorem:
        # Cov((Z+a)+,(T+b)+) = r Phi(a)Phi(b)
        #   + integral_0^asin(r) (r-sin(t))*exp(-Q(t)/2)/(2*pi) dt.
        # Its derivative is Phi_2(a,b;r).
        r = np.asarray(r)
        rc = np.clip(r,-1,1)
        angle = np.arcsin(rc)
        theta = angle[:,None]*self.nodes
        sn,cs2 = np.sin(theta),np.cos(theta)**2
        exponent = -(self.a[:,None]**2+self.b[:,None]**2
                     -2*self.a[:,None]*self.b[:,None]*sn)/(2*cs2)
        integrand = np.exp(np.minimum(exponent,0))/(2*np.pi)
        cdf = self.pa*self.pb + angle*np.sum(integrand*self.qweights,axis=1)
        cov = rc*self.pa*self.pb + angle*np.sum(
            (rc[:,None]-sn)*integrand*self.qweights,axis=1)
        plus = rc >= 1-1e-12
        if np.any(plus):
            lo = np.minimum(self.a[plus],self.b[plus])
            hi = np.maximum(self.a[plus],self.b[plus])
            cov[plus] = ((1+self.a[plus]*self.b[plus])*ndtr(lo)
                         +hi*np.exp(-lo**2/2)/np.sqrt(2*np.pi)
                         -self.qa[plus]*self.qb[plus])
            cdf[plus] = ndtr(lo)
        minus = rc <= -1+1e-12
        if np.any(minus):
            p = np.maximum(self.pa[minus]+self.pb[minus]-1,0)
            both = self.a[minus]+self.b[minus]>0
            cross = ((self.a[minus]*self.b[minus]-1)*p
                     +self.b[minus]*self.fa[minus]
                     +self.a[minus]*self.fb[minus])
            cov[minus] = np.where(both,cross,0)-self.qa[minus]*self.qb[minus]
            cdf[minus] = p
        return self.gg*cov,self.gg*cdf
    def evaluate(self,t):
        if self.last_t is None or not np.array_equal(t,self.last_t):
            self.last_t = np.array(t,copy=True)
            cov,deriv = self.pairs(self.r0+self.R@t)
            self.last_f = self.diag+self.P@cov-1
            self.last_J = self.P@(deriv[:,None]*self.R)
        return self.last_f,self.last_J
    def objective(self,t):
        f,J = self.evaluate(t)
        return float(f@f/2),J.T@f
    def eigs(self,t):
        return np.linalg.eigvalsh(self.sigma(t))-1e-10
    def eigjac(self,t):
        _,q = np.linalg.eigh(self.sigma(t))
        return np.einsum("ik,pij,jk->kp",q,self.B,q)
    def hidden_covariance(self,t):
        cov,_ = self.pairs(self.r0+self.R@t)
        C = np.diag(self.vh)
        C[self.ii,self.jj] = cov
        C[self.jj,self.ii] = cov
        return C
