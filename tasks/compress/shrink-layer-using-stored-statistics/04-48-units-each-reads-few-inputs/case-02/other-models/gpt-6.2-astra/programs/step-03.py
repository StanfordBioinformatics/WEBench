# WHY: Parameterize symmetric input covariances satisfying all first-layer variance constants and inspect conditioning.
import numpy as np
code = '''
import numpy as np
from scipy.linalg import null_space
from scipy.special import ndtr, roots_legendre

class Law:
    def __init__(self,W):
        T=W["W1"]/np.sqrt(W["v1"])[:,None]*np.sign(W["g1"])[:,None]
        n,d=T.shape
        self.s=np.abs(W["g1"])
        self.a=W["be1"]/self.s
        self.p=ndtr(self.a)
        f=np.exp(-0.5*self.a**2)/np.sqrt(2*np.pi)
        u=f+self.a*self.p
        self.hmean=self.s*u
        self.hvar=self.s**2*((1+self.a**2)*self.p+self.a*f-u*u)
        # Orthonormal basis for symmetric matrices under Frobenius inner product.
        l,r=np.tril_indices(d)
        B=np.zeros((len(l),d,d))
        B[np.arange(len(l)),l,r]=1/np.sqrt(2)
        B[np.arange(len(l)),r,l]=1/np.sqrt(2)
        B[np.where(l==r)[0],l[l==r],r[l==r]]=1
        self.B=B
        K=(T @ B @ T.T)
        A=K.diagonal(axis1=1,axis2=2).T
        self.A=A
        s0=np.linalg.lstsq(A,np.ones(n),rcond=1e-13)[0]
        self.s0=s0
        N=null_space(A,rcond=1e-13)
        self.N=N
        i,j=np.tril_indices(n,-1)
        self.i,self.j=i,j
        P=K[:,i,j].T
        self.rho0=P@s0
        self.D=P@N
        self.scale=self.s[i]*self.s[j]
        self.pipj=self.p[i]*self.p[j]
        self.ai=self.a[i]
        self.aj=self.a[j]
        L=W["W2"]
        self.M=2*L[:,i]*L[:,j]
        self.vbase=(L*L)@self.hvar
        self.v2=W["v2"]
    def sigma(self,t):
        return np.einsum('i,ijk->jk',self.s0+self.N@t,self.B)
'''
open('/work/momentlib.py','w').write(code)
exec(code)
law=Law(W)
print("v1 equation singular values",np.linalg.svd(law.A,compute_uv=False))
print("number free parameters",law.D.shape[1],"max rel residual",abs(law.A@law.s0-1).max())
print("min-norm solution spectrum",np.linalg.eigvalsh(law.sigma(np.zeros(law.D.shape[1]))))
print("initial correlation abs quantiles",np.quantile(abs(law.rho0),[0,.5,.9,.99,1]))
print("mean constant m2 error",np.max(abs(W["W2"]@law.hmean+W["b2"]-W["m2"])))
