# WHY: Implement and numerically validate analytic population-moment equations derived solely from weights.
import numpy as np
from pathlib import Path
np.savez("/work/supplied_weights.npz", **{k: W[k] for k in W})
code = r'''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

class MomentEquations:
    def __init__(self, nquad=64):
        self.W = np.load("/work/supplied_weights.npz")
        setup = np.load("/work/cov_setup.npz")
        self.S0, self.B = setup["S0"], setup["B"]
        self.N = setup["N"]
        self.i, self.j = np.triu_indices(48, 1)
        T = self.W["W1"] / np.sqrt(self.W["v1"])[:,None]
        R0 = T @ self.S0 @ T.T
        RB = np.einsum("ia,kab,jb->ijk", T, self.B, T, optimize=True)
        self.r0 = R0[self.i,self.j]
        self.Rmap = RB[self.i,self.j]
        self.a = self.W["be1"]/self.W["g1"]
        self.aa, self.bb = self.a[self.i], self.a[self.j]
        self.pa = np.exp(-self.aa**2/2)/np.sqrt(2*np.pi)
        self.pb = np.exp(-self.bb**2/2)/np.sqrt(2*np.pi)
        Phi = ndtr(self.a)
        phi = np.exp(-self.a**2/2)/np.sqrt(2*np.pi)
        mean = phi + self.a*Phi
        var = (1+self.a*self.a)*Phi+self.a*phi-mean*mean
        self.meanprod = mean[self.i]*mean[self.j]
        V = self.W["W2"]
        g = self.W["g1"]
        self.base = (V*V) @ (g*g*var)
        self.M = 2*V[:,self.i]*V[:,self.j]*g[self.i]*g[self.j]
        self.target = self.W["v2"]
        self.scale = self.target.copy()
        x,w = leggauss(nquad)
        self.nodes, self.weights = (x+1)/2, w/2
        self.P0 = ndtr(self.aa)*ndtr(self.bb)

    def covariance(self, p):
        return self.S0 + np.einsum("k,kij->ij", p, self.B)

    def pair_moments(self, r):
        if np.max(np.abs(r)) > 1+1e-8:
            raise ValueError("Nonadmissible pair correlation")
        r = np.clip(r, -1, 1)
        plus = r > 1-1e-13
        minus = r < -1+1e-13
        mid = ~(plus | minus)
        P = np.empty_like(r)
        joint = np.empty_like(r)
        aa, bb = self.aa[mid], self.bb[mid]
        rr = r[mid]
        theta = np.arcsin(rr)
        ss = np.sin(theta[:,None]*self.nodes[None,:])
        exponent = -0.25*((aa-bb)[:,None]**2/(1-ss)
                         +(aa+bb)[:,None]**2/(1+ss))
        P[mid] = self.P0[mid] + theta/(2*np.pi)*(np.exp(exponent)@self.weights)
        P[mid] = np.clip(P[mid], 0, 1)
        c = np.sqrt((1-rr)*(1+rr))
        edge = c/(2*np.pi)*np.exp(
            -0.25*((aa-bb)**2/(1-rr)+(aa+bb)**2/(1+rr)))
        joint[mid] = ((rr+aa*bb)*P[mid]
                      + aa*self.pb[mid]*ndtr((aa-rr*bb)/c)
                      + bb*self.pa[mid]*ndtr((bb-rr*aa)/c)
                      + edge)
        lo = np.minimum(self.aa[plus],self.bb[plus])
        hi = np.maximum(self.aa[plus],self.bb[plus])
        P[plus] = ndtr(lo)
        joint[plus] = ((1+self.aa[plus]*self.bb[plus])*P[plus]
                       +hi*np.exp(-lo*lo/2)/np.sqrt(2*np.pi))
        P[minus] = np.maximum(ndtr(self.aa[minus])+ndtr(self.bb[minus])-1,0)
        joint[minus] = np.where(
            self.aa[minus]+self.bb[minus]>0,
            (self.aa[minus]*self.bb[minus]-1)*P[minus]
            +self.bb[minus]*self.pa[minus]+self.aa[minus]*self.pb[minus],
            0.)
        return joint-self.meanprod, P

    def evaluate(self, p, jac=True):
        r = self.r0 + self.Rmap @ p
        cov, P = self.pair_moments(r)
        pred = self.base+self.M @ cov
        residual = (pred-self.target)/self.scale
        if not jac:
            return residual
        J = (self.M @ (P[:,None]*self.Rmap))/self.scale[:,None]
        return residual, J
'''
Path("/work/moment_solver.py").write_text(code)
import sys
sys.path.insert(0,"/work")
from moment_solver import MomentEquations
e64, e128 = MomentEquations(64), MomentEquations(128)
p = np.zeros(58)
r,J = e64.evaluate(p)
r128,J128 = e128.evaluate(p)
print("starting residual norm / max", np.linalg.norm(r), np.max(np.abs(r)))
print("64-vs-128 quadrature residual difference", np.max(np.abs(r-r128)))
print("64-vs-128 quadrature Jacobian difference", np.max(np.abs(J-J128)))
print("starting Jacobian singular values", np.linalg.svd(J, compute_uv=False))
print("correlation min/max", e64.r0.min(), e64.r0.max())
print("fixed pair correlations", np.sum(np.linalg.norm(e64.Rmap,axis=1)<1e-10))
for k in [0,3,19,39,57]:
    dp = np.zeros(58); dp[k] = 1e-6
    fd = (e128.evaluate(p+dp,False)-e128.evaluate(p-dp,False))/(2e-6)
    print("Jacobian finite-difference check", k, np.max(np.abs(fd-J128[:,k])))
