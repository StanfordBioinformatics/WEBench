
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

class MomentSystem:
    def __init__(self, order=64):
        w = np.load("/work/source_arrays.npz")
        setup = np.load("/work/moment_setup.npz")
        self.mu = setup["mu"]
        self.S0 = np.einsum("k,kab->ab", setup["s0"], setup["B"])
        self.DS = np.einsum("kl,kab->lab", setup["N"], setup["B"])
        self.u = w["W1"] / np.sqrt(w["v1"])[:,None]
        self.sig = np.abs(w["g1"])
        self.u *= np.sign(w["g1"])[:,None]
        a = w["be1"] / self.sig
        phi = np.exp(-a*a/2) / np.sqrt(2*np.pi)
        Phi = ndtr(a)
        meanstd = phi + a*Phi
        meanh = self.sig*meanstd
        varh = self.sig**2*((1+a*a)*Phi + a*phi - meanstd**2)
        self.meanres = w["W2"] @ meanh + w["b2"] - w["m2"]
        i,j = np.triu_indices(len(a),1)
        self.i,self.j = i,j
        self.a,self.b = a[i],a[j]
        self.phia,self.phib = phi[i],phi[j]
        self.pa,self.pb = Phi[i],Phi[j]
        self.mprod = meanstd[i]*meanstd[j]
        self.sigprod = self.sig[i]*self.sig[j]
        self.r0 = np.einsum("ia,ab,ib->i",self.u[i],self.S0,self.u[j])
        self.Dr = np.einsum("ia,kab,ib->ik",self.u[i],self.DS,self.u[j])
        unit = self.u/np.linalg.norm(self.u,axis=1)[:,None]
        cos = np.sum(unit[i]*unit[j],axis=1)
        self.fixed = np.abs(cos)>1-1e-12
        self.fixed_sign = np.sign(cos[self.fixed])
        self.Dr[self.fixed] = 0
        self.r0[self.fixed] = self.fixed_sign
        self.paircoef = 2*w["W2"][:,i]*w["W2"][:,j]*self.sigprod
        self.basevar = w["W2"]**2 @ varh
        self.target = w["v2"]
        self.scale = np.maximum(self.target,0.05)
        nodes,weights = leggauss(order)
        self.nodes = (nodes+1)/2
        self.weights = weights/2

    def pair_moments(self,r):
        # F = E[(U+a)_+ (V+b)_+], P = probability both are positive.
        # Phi_2 is evaluated by the deterministic Plackett angular integral.
        F = np.empty_like(r)
        P = np.empty_like(r)
        mid = np.abs(r)<1-1e-13
        rr = r[mid]
        aa,bb = self.a[mid],self.b[mid]
        theta = np.arcsin(rr)
        t = theta[:,None]*self.nodes[None,:]
        st,ct = np.sin(t),np.cos(t)
        exponent = -(aa[:,None]**2 + bb[:,None]**2
                     -2*aa[:,None]*bb[:,None]*st)/(2*ct*ct)
        pp = self.pa[mid]*self.pb[mid] + theta/(2*np.pi)*(
            np.exp(np.minimum(exponent,0)) @ self.weights)
        ss = np.sqrt(1-rr*rr)
        p2term = ss/(2*np.pi)*np.exp(
            -(aa*aa+bb*bb-2*rr*aa*bb)/(2*ss*ss))
        ff = ((rr+aa*bb)*pp
              +aa*self.phib[mid]*ndtr((aa-rr*bb)/ss)
              +bb*self.phia[mid]*ndtr((bb-rr*aa)/ss)
              +p2term)
        F[mid],P[mid] = ff,pp
        pos = (~mid)&(r>=0)
        aa,bb = self.a[pos],self.b[pos]
        low,high = np.minimum(aa,bb),np.maximum(aa,bb)
        P[pos] = ndtr(low)
        F[pos] = (1+aa*bb)*P[pos]+high*np.exp(-low*low/2)/np.sqrt(2*np.pi)
        neg = (~mid)&(r<0)
        aa,bb = self.a[neg],self.b[neg]
        pp = np.maximum(ndtr(aa)+ndtr(bb)-1,0)
        P[neg] = pp
        F[neg] = np.where(aa+bb>0,
            (aa*bb-1)*pp+bb*self.phia[neg]+aa*self.phib[neg],0)
        return F,P

    def covariance(self,t):
        return self.S0+np.einsum("k,kab->ab",t,self.DS)

    def evaluate(self,t,jac=True):
        r = self.r0+self.Dr@t
        if np.max(np.abs(r[~self.fixed]))>=1:
            raise ValueError("Invalid correlation outside Gaussian domain")
        F,P = self.pair_moments(r)
        pred = self.basevar+self.paircoef@(F-self.mprod)
        residual = (pred-self.target)/self.scale
        if not jac:
            return residual
        J = ((self.paircoef*P[None,:])@self.Dr)/self.scale[:,None]
        return residual,J
