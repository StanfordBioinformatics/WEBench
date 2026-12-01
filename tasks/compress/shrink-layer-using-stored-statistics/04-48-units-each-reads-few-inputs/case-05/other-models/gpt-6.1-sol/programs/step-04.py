# WHY: Implement analytic population-moment equations and inspect their local identifiability.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from pathlib import Path
module = r'''
import numpy as np
from scipy.special import ndtr, owens_t
D = np.load("/work/source_weights.npz")
G = np.load("/work/moment_geometry.npz")
A=G["A"]; B=G["B"]; Smin=G["Smin"]; null=G["null"]
N=np.einsum("ak,aij->kij",null,B)
g=D["g1"]; t=D["be1"]/g
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
em=phi+t*ndtr(t)
eh=g*em
varh=g*g*((1+t*t)*ndtr(t)+t*phi-em*em)
pi,pj=np.triu_indices(48,1)
a=t[pi]; b=t[pj]
pa=phi[pi]; pb=phi[pj]
fa=ndtr(a); fb=ndtr(b)
gg=g[pi]*g[pj]
R0=A@Smin@A.T
rho0=R0[pi,pj]
rhoD=np.einsum("pi,kij,pj->pk",A[pi],N,A[pj])
P=2*D["W2"][:,pi]*D["W2"][:,pj]
fixedvar=(D["W2"]**2)@varh
target=D["v2"]
def pair_moments(rho):
    rho=np.asarray(rho)
    if np.any(abs(rho)>1+1e-8):
        raise ValueError("invalid correlations")
    r=np.clip(rho,-1,1)
    plus=r>1-1e-12
    minus=r<-1+1e-12
    mid=~(plus|minus)
    cdf=np.empty_like(r); raw=np.empty_like(r)
    if np.any(mid):
        rr=r[mid]; aa=a[mid]; bb=b[mid]
        ss=np.sqrt(1-rr*rr)
        F=0.5*(fa[mid]+fb[mid])-owens_t(aa,(bb/aa-rr)/ss)-owens_t(bb,(aa/bb-rr)/ss)-(1-np.sign(aa)*np.sign(bb))/4
        F=np.maximum(0,np.minimum(np.minimum(fa[mid],fb[mid]),F))
        cdf[mid]=F
        raw[mid]=(rr+aa*bb)*F+aa*pb[mid]*ndtr((aa-rr*bb)/ss)+bb*pa[mid]*ndtr((bb-rr*aa)/ss)+ss/(2*np.pi)*np.exp(-(aa*aa-2*rr*aa*bb+bb*bb)/(2*ss*ss))
    if np.any(plus):
        mn=np.minimum(a[plus],b[plus]); mx=np.maximum(a[plus],b[plus])
        F=ndtr(mn)
        cdf[plus]=F
        raw[plus]=(1+a[plus]*b[plus])*F+mx*np.exp(-mn*mn/2)/np.sqrt(2*np.pi)
    if np.any(minus):
        F=np.maximum(fa[minus]+fb[minus]-1,0)
        cdf[minus]=F
        raw[minus]=np.where(a[minus]+b[minus]>0,
                           (a[minus]*b[minus]-1)*F+b[minus]*pa[minus]+a[minus]*pb[minus],0)
    cov=gg*(raw-em[pi]*em[pj])
    deriv=gg*cdf
    return cov,deriv
def covariance(S):
    R=A@S@A.T
    cp,_=pair_moments(R[pi,pj])
    C=np.diag(varh)
    C[pi,pj]=cp; C[pj,pi]=cp
    return C
def evaluate(q, jac=True):
    rho=rho0+rhoD@q
    cp,dp=pair_moments(rho)
    vv=fixedvar+P@cp
    residual=(vv-target)/target
    if jac:
        J=((P*dp[None,:])@rhoD)/target[:,None]
        return residual,J
    return residual
def sigma(q):
    return Smin+np.einsum("k,kij->ij",q,N)
'''
Path("/work/moments.py").write_text(module)
import sys
sys.path.insert(0,"/work")
import moments as M
q=np.zeros(M.N.shape[0])
r,J=M.evaluate(q)
print("unknown covariance coordinates",len(q))
print("initial variance residual norm/max",np.linalg.norm(r),np.max(abs(r)))
s=np.linalg.svd(J,compute_uv=False)
print("Jacobian singular values",s)
cp,dp=M.pair_moments(np.zeros_like(M.rho0))
print("independent-variable covariance identity error",np.max(abs(cp)))
direction=np.arange(1,len(q)+1,dtype=float)
direction/=np.linalg.norm(direction)
eps=1e-6
fd=(M.evaluate(q+eps*direction,False)-M.evaluate(q-eps*direction,False))/(2*eps)
print("analytic derivative check",np.linalg.norm(fd-J@direction)/np.linalg.norm(fd))
print("initial hidden covariance eigenvalues",np.linalg.eigvalsh(M.covariance(M.Smin))[:8])
