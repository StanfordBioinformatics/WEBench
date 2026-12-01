# WHY: Construct the population variance equations and inspect the initialization and its identifiability.
src = '''
import numpy as np
from scipy.special import ndtr
from scipy.special import roots_legendre
from scipy.optimize import least_squares

class LawEquations:
    def __init__(self, W, order=80):
        w1=W["W1"]
        v1=W["v1"]
        n,d=w1.shape
        p,q=np.tril_indices(d)
        design=w1[:,p]*w1[:,q]*(1+(p!=q).astype(float))/v1[:,None]
        within=np.any(design!=0.,axis=0)
        known=np.linalg.lstsq(design[:,within],np.ones(n),rcond=None)[0]
        S=np.zeros((d,d))
        S[p[within],q[within]]=known
        S[q[within],p[within]]=known
        self.blockcov=S
        L=self.L=np.linalg.cholesky(S)
        B=w1@L/np.sqrt(v1[:,None])*np.sign(W["g1"])[:,None]
        i,j=np.tril_indices(n)
        self.i,self.j=i,j
        self.base=np.sum(B[i]*B[j],axis=1)
        p,q=p[~within],q[~within]
        self.p,self.q=p,q
        self.correq=B[i][:,p]*B[j][:,q]+B[i][:,q]*B[j][:,p]
        s=np.abs(W["g1"])
        a=W["be1"]/s
        self.shift=a
        self.a,self.b=a[i,None],a[j,None]
        self.prob0=ndtr(a[i])*ndtr(a[j])
        self.stdprod=s[i]*s[j]
        w2=W["W2"]
        self.mix=w2[:,i]*w2[:,j]*(1+(i!=j).astype(float))*self.stdprod/W["v2"][:,None]
        nodes,weights=roots_legendre(order)
        self.nodes=(nodes+1.)*0.5
        self.weights=weights*(0.5/(2.*np.pi))
        self.zero=np.zeros(len(p))

    def rho(self,t):
        return self.base+self.correq@t

    def moments(self,r):
        # Plackett's identity integrated with r=sin(theta).
        # Compute K(r) = integral_0^r Phi_2(a,b;u) du and K'(r)=Phi_2.
        # Linear continuation beyond the correlation interval is for solver steps only.
        rc=np.clip(r,-1.,1.)
        theta=np.arcsin(rc)
        angles=theta[:,None]*self.nodes
        sins=np.sin(angles)
        e=np.exp(-0.5*((self.a-self.b*sins)**2/np.cos(angles)**2+self.b**2))
        der=self.prob0+theta*(e@self.weights)
        cov=rc*self.prob0+theta*((e*(rc[:,None]-sins))@self.weights)
        return cov+(r-rc)*der,der

    def residual(self,t):
        return self.mix@self.moments(self.rho(t))[0]-1.

    def jac(self,t):
        der=self.moments(self.rho(t))[1]
        return (self.mix*der)@self.correq

    def hidden_cov(self,t):
        entries=self.moments(self.rho(t))[0]*self.stdprod
        n=len(self.shift)
        C=np.empty((n,n))
        C[self.i,self.j]=entries
        C[self.j,self.i]=entries
        return C

    def whitened_law(self,t):
        S=np.eye(len(self.L))
        S[self.p,self.q]=S[self.q,self.p]=t
        return S
'''
open('/work/law.py','w').write(src)
exec(src)
eq=LawEquations(W)
print("block eigenvalues",np.linalg.eigvalsh(eq.blockcov))
print("max relative first variance residual",np.max(abs(eq.base[eq.i==eq.j]-1.)))
print("number of unknowns",len(eq.zero))
print("RMS normalized second variance residual from block-only law",np.mean(eq.residual(eq.zero)**2)**0.5)
sv=np.linalg.svd(eq.jac(eq.zero),compute_uv=False)
print("Jacobian smax, smin and rank",sv[0],sv[-1],sum(sv>sv[0]*1.e-10))
