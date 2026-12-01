# WHY: Implement analytic Gaussian ReLU covariances and their derivatives, then inspect moment-equation identifiability.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

class GaussianMoments:
    def __init__(self, weights, S0, order=80):
        self.w = weights
        self.n = len(weights["g1"])
        self.p = weights["W1"].shape[1]
        self.ia, self.ib = np.triu_indices(self.n, 1)
        self.li, self.lj = np.tril_indices(self.p)
        self.diagparam = self.li == self.lj
        self.base = np.linalg.cholesky(S0)
        self.X = (weights["W1"] @ self.base)/np.sqrt(weights["v1"])[:,None]
        self.s = np.abs(weights["g1"])
        self.alpha = weights["be1"]/self.s
        self.prob = ndtr(self.alpha)
        self.phi = np.exp(-self.alpha**2/2)/np.sqrt(2*np.pi)
        self.mean = self.s*(self.phi+self.alpha*self.prob)
        self.var = self.s**2*((1+self.alpha**2)*self.prob+self.alpha*self.phi) - self.mean**2
        t, w = leggauss(order)
        self.nodes = (t+1)/2
        self.qw = w/2
        self.pa = self.prob[self.ia]
        self.pb = self.prob[self.ib]
        self.aa = self.alpha[self.ia]
        self.ab = self.alpha[self.ib]
        self.ss = self.s[self.ia]*self.s[self.ib]
        self.outpair = 2*weights["W2"][:,self.ia]*weights["W2"][:,self.ib]
        self.outdiag = (weights["W2"]**2)@self.var
        self.fixedplus = np.linalg.norm(self.X[self.ia]-self.X[self.ib],axis=1) < 1e-10
        self.fixedminus = np.linalg.norm(self.X[self.ia]+self.X[self.ib],axis=1) < 1e-10
        self.free = ~(self.fixedplus | self.fixedminus)
        self.last_t = None

    def pair_cov(self, rho):
        # Price's theorem integrated via t=sin(theta); no sampled activations.
        r = np.clip(rho, -1, 1)
        theta = np.arcsin(r)
        tt = theta[:,None]*self.nodes
        sn = np.sin(tt)
        cs2 = np.cos(tt)**2
        a, b = self.aa[:,None], self.ab[:,None]
        exponent = -(a*a - 2*a*b*sn + b*b)/(2*cs2)
        density = np.exp(np.minimum(exponent, 0))/(2*np.pi)
        integral = theta*np.sum(density*self.qw,axis=1)
        cdf = self.pa*self.pb + integral
        cov = self.ss*(r*self.pa*self.pb + theta*np.sum((r[:,None]-sn)*density*self.qw,axis=1))
        plus = self.fixedplus
        minus = self.fixedminus
        c = np.minimum(self.aa,self.ab)
        crossplus = self.ss*((1+self.aa*self.ab)*ndtr(c)
                           + np.maximum(self.aa,self.ab)*np.exp(-c*c/2)/np.sqrt(2*np.pi))
        probminus = np.maximum(0, self.pa+self.pb-1)
        crossminus = self.ss*((self.aa*self.ab-1)*probminus
                    + self.ab*self.phi[self.ia]+self.aa*self.phi[self.ib])
        crossminus = np.where(self.aa+self.ab > 0, crossminus, 0.0)
        meanprod = self.mean[self.ia]*self.mean[self.ib]
        cov[plus] = (crossplus-meanprod)[plus]
        cov[minus] = (crossminus-meanprod)[minus]
        cdf[plus] = ndtr(c)[plus]
        cdf[minus] = probminus[minus]
        return cov, self.ss*cdf

    def covariance(self, Sigma):
        Q = (self.w["W1"]@Sigma@self.w["W1"].T)
        std = np.sqrt(np.diag(Q))
        R = Q/std[:,None]/std[None,:]
        pair, _ = self.pair_cov(R[self.ia,self.ib])
        H = np.diag(self.var)
        H[self.ia,self.ib] = H[self.ib,self.ia] = pair
        return H

    def unpack(self, t):
        L = np.zeros((self.p,self.p))
        L[self.li,self.lj] = t
        L[np.diag_indices(self.p)] = np.exp(t[self.diagparam])
        return L

    def calc(self, t):
        if self.last_t is not None and np.array_equal(t,self.last_t):
            return self.last_result
        L = self.unpack(t)
        Z = self.X@L
        Q = Z@Z.T
        diag = np.diag(Q)
        pairden = np.sqrt(diag[self.ia]*diag[self.ib])
        rho = Q[self.ia,self.ib]/pairden
        hc, dh = self.pair_cov(rho)
        v2pred = self.outdiag + self.outpair@hc
        residual = np.r_[diag-1, v2pred/self.w["v2"]-1]
        d_diag = 2*self.X[:,self.li]*Z[:,self.lj]
        d_pair = (self.X[self.ia[:,None],self.li]*Z[self.ib[:,None],self.lj]
                + self.X[self.ib[:,None],self.li]*Z[self.ia[:,None],self.lj])
        d_rho = (d_pair/pairden[:,None] -
                 0.5*rho[:,None]*(d_diag[self.ia]/diag[self.ia,None]+d_diag[self.ib]/diag[self.ib,None]))
        d_rho[~self.free] = 0
        J2 = self.outpair@(dh[:,None]*d_rho)/self.w["v2"][:,None]
        J = np.vstack((d_diag, J2))
        factors = np.ones(len(t))
        factors[self.diagparam] = np.exp(t[self.diagparam])
        J *= factors
        self.last_t = t.copy()
        self.last_result = residual, J
        return residual, J

    def fun(self,t):
        return self.calc(t)[0]

    def jac(self,t):
        return self.calc(t)[1]

    def sigma(self,t):
        F = self.base@self.unpack(t)
        return F@F.T
'''
Path("/work/gaussian_moments.py").write_text(code)
import sys
sys.path.insert(0, "/work")
from gaussian_moments import GaussianMoments
d = dict(np.load("/work/source_weights.npz"))
setup = np.load("/work/moment_setup.npz")
gm = GaussianMoments(d, setup["S0"])
t = np.zeros(78)
res, jac = gm.calc(t)
print("fixed +/- correlation pairs:", gm.fixedplus.sum(), gm.fixedminus.sum())
print("initial moment residual norms/max:", np.linalg.norm(res), np.max(np.abs(res)))
print("moment Jacobian singular values:", np.linalg.svd(jac,compute_uv=False))
H = gm.covariance(setup["S0"])
print("initial hidden covariance eigenvalues:", np.linalg.eigvalsh(H))
# Check the analytic derivative with perturbations of covariance parameters, not network inputs.
direction = np.sin(np.arange(78)+0.5)
direction /= np.linalg.norm(direction)
eps = 1e-5
numerical = (gm.fun(t+eps*direction)-gm.fun(t-eps*direction))/(2*eps)
print("Jacobian directional relative discrepancy:", np.linalg.norm(numerical-jac@direction)/np.linalg.norm(numerical))
