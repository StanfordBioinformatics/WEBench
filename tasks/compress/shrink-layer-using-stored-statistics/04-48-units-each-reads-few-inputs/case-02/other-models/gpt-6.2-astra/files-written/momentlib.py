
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

    def moments(self,t,nq=64):
        # Standardized shifted ReLUs. Their covariance has rho derivative
        # Phi_2(ai,aj;rho), whose rho derivative is the bivariate density.
        rho=self.rho0+self.D@t
        a,b=self.ai,self.aj
        u=self.hmean/self.s
        uij=u[self.i]*u[self.j]
        c=np.zeros_like(rho)
        dc=np.zeros_like(rho)
        # Exact endpoint moments; use a tangent continuation at infeasible trial correlations.
        ip=(rho>=1-1e-11)
        if np.any(ip):
            m=np.minimum(a[ip],b[ip])
            dc[ip]=ndtr(m)
            c[ip]=(1+a[ip]*b[ip])*dc[ip]+np.maximum(a[ip],b[ip])*np.exp(-m*m/2)/np.sqrt(2*np.pi)-uij[ip]+(rho[ip]-1)*dc[ip]
        im=(rho<=-1+1e-11)
        if np.any(im):
            am,bm=a[im],b[im]
            dc[im]=np.maximum(ndtr(am)+ndtr(bm)-1,0)
            E=(am*bm-1)*dc[im]+(am*np.exp(-bm*bm/2)+bm*np.exp(-am*am/2))/np.sqrt(2*np.pi)
            c[im]=np.where(am+bm>0,E,0)-uij[im]+(rho[im]+1)*dc[im]
        ic=~(ip|im)
        # Integrate bivariate density with substitution rho'=sin(q), including
        # the (rho-rho') weight for the twice-integrated term.
        x,w=roots_legendre(nq)
        th=np.arcsin(rho[ic,None])
        q=th*((x+1)/2)
        sn=np.sin(q)
        e=np.exp(-0.5*(b[ic,None]**2+((a[ic,None]-b[ic,None]*sn)/np.cos(q))**2))
        e*=th*(w/(4*np.pi))
        dc[ic]=self.pipj[ic]+e.sum(axis=1)
        c[ic]=rho[ic]*self.pipj[ic]+((rho[ic,None]-sn)*e).sum(axis=1)
        return c*self.scale, dc*self.scale
    def eqs(self,t,nq=64):
        c,dc=self.moments(t,nq)
        residual=(self.vbase+self.M@c-self.v2)/self.v2
        jac=((self.M*dc)@self.D)/self.v2[:,None]
        return residual,jac
    def hcov(self,t,nq=64):
        c,_=self.moments(t,nq)
        C=np.diag(self.hvar)
        C[self.i,self.j]=C[self.j,self.i]=c
        return C
