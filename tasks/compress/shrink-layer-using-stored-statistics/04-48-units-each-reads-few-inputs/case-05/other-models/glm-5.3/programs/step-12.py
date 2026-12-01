# WHY: Fully vectorized exact relu-covariance (2304 pairs at once) + Levenberg-Marquardt fit of Sigma
# (78 Cholesky params) to the 144 exact constraints (v1: 48, v2: 96), warm-started from the previous fit.
import numpy as np, time
from scipy.special import erf, roots_legendre
from scipy.optimize import least_squares
d = np.load('/work/loaded.npz')
W1,v1,g1,be1,W2,v2 = d['W1'],d['v1'],d['g1'],d['be1'],d['W2'],d['v2']
Phi = lambda z: 0.5*(1+erf(z/np.sqrt(2)))
phi = lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
a=g1.copy(); c=be1.copy(); s=np.abs(a); z0=c/s
Eh  = c*Phi(z0)+s*phi(z0); Eh2=(c*c+s*s)*Phi(z0)+c*s*phi(z0)
sgn = np.sign(a); sgn[sgn==0]=1.0
edges = np.array([-12,-8,-5,-3,-1.5,0,1.5,3,5,8,12.0])
gx,gw = roots_legendre(24)
AL = (c/s)[:,None]*np.ones((1,48)); BE=(c/s)[None,:]*np.ones((48,1))
ii,jj = np.meshgrid(np.arange(48),np.arange(48),indexing='ij')
ALf = (c/s)[ii].ravel(); BEf=(c/s)[jj].ravel()

def cov_from_L(L):
    M=(W1@L)/np.sqrt(v1)[:,None]; B=M@M.T
    rho=np.clip(B,-0.999999999,0.999999999)
    R=(rho*sgn[:,None]*sgn[None,:]).ravel(); Q=np.sqrt(np.maximum(1e-300,1-R*R))
    P2=np.zeros(48*48)
    for k in range(len(edges)-1):
        e0,e1=edges[k],edges[k+1]
        lo=np.full_like(ALf,e0); hi=np.minimum(e1,ALf)
        w=np.where(hi>lo,(hi-lo)/2,0.0); ctr=(hi+lo)/2
        if (w>0).any():
            t=ctr[None,:]+w[None,:]*gx[:,None]
            val=np.exp(-t*t/2)/np.sqrt(2*np.pi)*Phi((BEf[None,:]-R[None,:]*t)/Q[None,:])
            P2+=(val*gw[:,None]).sum(axis=0)*w
    P2=P2.reshape(48,48)
    Als=(c/s)[:,None]*np.ones((1,48)); Bes=(c/s)[None,:]*np.ones((48,1))
    Qm=Q.reshape(48,48); Rm=R.reshape(48,48)
    f2=np.exp(-(Als**2-2*Rm*Als*Bes+Bes**2)/(2*(1-Rm*Rm)))/(2*np.pi*Qm)
    Ehh=(c[:,None]*c[None,:]*P2 + c[:,None]*s[None,:]*phi(Bes)*Phi((Als-Rm*Bes)/Qm)
          + c[None,:]*s[:,None]*phi(Als)*Phi((Bes-Rm*Als)/Qm)
          + s[:,None]*s[None,:]*(Rm*P2+Qm*Qm*f2))
    Ehh=0.5*(Ehh+Ehh.T); Ehh[np.arange(48),np.arange(48)]=Eh2
    return Ehh-np.outer(Eh,Eh), B

def resid(p):
    L=np.zeros((12,12)); L[np.tril_indices(12)]=p
    S,B=cov_from_L(L)
    r1=(np.diag(B)-1.0)*np.sqrt(v1)/np.sqrt(v1).mean()
    var2=((W2@S)*W2).sum(axis=1)
    r2=(var2-v2)/np.sqrt(v2)
    return np.concatenate([r1,r2])

L0=np.load('/work/L_fit.npy')
p0=L0[np.tril_indices(12)]
t0=time.time()
# quick timing
_=cov_from_L(L0); print('one cov eval: %.3f s'%(time.time()-t0))
t0=time.time()
res=least_squares(resid,p0,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000)
L=np.zeros((12,12)); L[np.tril_indices(12)]=res.x
print('lm: nfev=%d njev=%d time=%.1fs cost=%.6e max|r1|=%.2e max|r2|=%.2e'%(res.nfev,res.njev,time.time()-t0,res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max()))
S,B=cov_from_L(L)
rel2=np.abs(((W2@S)*W2).sum(axis=1)-v2)/v2
print('v2 max rel err=%.3e median=%.3e'%(rel2.max(),np.median(rel2)))
print('v1 max rel err=%.3e'%(np.abs(np.diag(B)-1).max()))
np.save('/work/L_fit2.npy',L); np.save('/work/S_h2.npy',S)
Sx=L@L.T
print('Sigma diag:',np.round(np.diag(Sx),5))
print('Sigma offdiag absmax:',np.abs(Sx-np.diag(np.diag(Sx))).max())
