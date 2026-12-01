# WHY: Construct weight-derived Gaussian-kernel pixel moments for weighted matrix compression.
# This evaluates closed-form functions of weight inner products, not networks on inputs.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss

def gaussian_pair_prob(t, corr):
    corr=np.clip(corr,-1,1)
    theta=np.arcsin(corr)
    u,w=leggauss(96)
    aa=t[:,None]; bb=t[None,:]
    out=ndtr(aa)*ndtr(bb)
    integ=np.zeros_like(corr)
    for uk,wk in zip(u,w):
        th=.5*(uk+1)*theta
        r=np.sin(th)
        den=np.maximum(1-r*r,1e-15)
        integ += wk*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*den))
    out += theta*integ/(4*np.pi)
    np.fill_diagonal(out,ndtr(t))
    return (out+out.T)/2

B=W["D1"]; c=W["e1"]; F=W["D2"]
G=B@B.T
sigma=np.sqrt(np.diag(G))
rho=np.clip(G/np.outer(sigma,sigma),-1,1)
t=c/sigma
P=gaussian_pair_prob(t,rho)
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
mh=sigma*phi+c*ndtr(t)
ss=np.sqrt(np.maximum(1-rho*rho,1e-14))
pdf2=np.exp(-(t[:,None]**2-2*rho*t[:,None]*t[None,:]+t[None,:]**2)/(2*ss**2))/(2*np.pi*ss)
K=(np.outer(c,c)+G)*P
K+=np.outer(c,sigma*phi)*ndtr((t[:,None]-rho*t[None,:])/ss)
K+=np.outer(sigma*phi,c)*ndtr((t[None,:]-rho*t[:,None])/ss)
K+=np.outer(sigma,sigma)*(ss**2)*pdf2
np.fill_diagonal(K,(sigma*sigma+c*c)*ndtr(t)+c*sigma*phi)
Ch=(K-np.outer(mh,mh))
Ch=(Ch+Ch.T)/2
Cg=F@Ch@F.T
Cg=(Cg+Cg.T)/2
mg=F@mh+W["e2"]
X=W["X_cal"]; mc=X.mean(axis=0); Sc=X.T@X/len(X)
print("kernel covariance minimum eigenvalue:",np.linalg.eigvalsh(Ch).min())
print("weight-derived pixel mean:\n",mg.reshape(8,8))
print("weight-derived pixel variance:\n",np.diag(Cg).reshape(8,8))
print("pixel covariance eigenvalues:",np.linalg.eigvalsh(Cg)[::-1])
print("calibration moment trace:",np.trace(Sc))
print("weight-derived second-moment trace:",np.trace(Cg)+mg@mg)
np.savez("/work/metrics_base.npz", Cg=Cg, mg=mg, Sc=Sc, mc=mc)
# Save the purely analytic pair-probability helper for subsequent metric construction.
from pathlib import Path
Path("/work/kernel.py").write_text('''
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
def gaussian_pair_prob(t, corr):
    corr=np.clip(corr,-1,1)
    theta=np.arcsin(corr)
    u,w=leggauss(96)
    aa=t[:,None]; bb=t[None,:]
    out=ndtr(aa)*ndtr(bb)
    integ=np.zeros_like(corr)
    for uk,wk in zip(u,w):
        th=.5*(uk+1)*theta
        r=np.sin(th)
        den=np.maximum(1-r*r,1e-15)
        integ += wk*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*den))
    out += theta*integ/(4*np.pi)
    np.fill_diagonal(out,ndtr(t))
    return (out+out.T)/2
''')
