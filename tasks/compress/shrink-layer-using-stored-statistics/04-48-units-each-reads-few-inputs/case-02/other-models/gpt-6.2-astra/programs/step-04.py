# WHY: Solve the second-layer population variance equations using the analytic bivariate Gaussian ReLU covariance and its derivative.
import sys
sys.path.insert(0,"/work")
code='''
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
'''
with open('/work/momentlib.py','a') as f:f.write(code)
import numpy as np
from momentlib import Law
from scipy.optimize import least_squares
law=Law(W)
t0=np.zeros(law.D.shape[1])
print("initial max normalized eq residual",max(abs(law.eqs(t0)[0])))
res=least_squares(lambda t:law.eqs(t)[0],t0,jac=lambda t:law.eqs(t)[1],x_scale='jac',
                  ftol=1e-14,xtol=1e-14,gtol=1e-14,max_nfev=500)
print(res.message,res.nfev,res.cost)
t=res.x
np.save("/work/covcoord.npy",t)
print("max relative v2 error using 128-point integration",max(abs(law.eqs(t,128)[0])))
ss=np.linalg.svd(res.jac,compute_uv=False)
print("Jacobian largest/smallest singular values",ss[[0,-1]])
print("Sigma eigenvalues",np.linalg.eigvalsh(law.sigma(t)))
C=law.hcov(t,128)
print("Ch min,max eigenvalues",np.linalg.eigvalsh(C)[[0,-1]])
