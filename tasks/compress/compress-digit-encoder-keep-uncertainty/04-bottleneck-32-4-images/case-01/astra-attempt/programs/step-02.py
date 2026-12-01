# WHY: Derive weight-only decoder moments for covariance-weighted compression.
# Gaussian integrals are evaluated analytically/numerically; no network is run.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
z = np.load("/work/source_arrays.npz")
D1, e1, D2, e2 = (z[k] for k in ["D1","e1","D2","e2"])
S = D1 @ D1.T
sd = np.sqrt(np.diag(S))
alpha = e1 / sd
rho = np.clip(S / np.outer(sd,sd), -1, 1)
phi = np.exp(-alpha**2/2)/np.sqrt(2*np.pi)
prob = ndtr(alpha)
mh = sd*phi + e1*prob
nodes, weights = leggauss(96)
t = rho[...,None]*(nodes+1)/2
den = np.maximum(1-t*t, 1e-15)
aa, bb = alpha[:,None,None], alpha[None,:,None]
integ = np.exp(-(aa*aa-2*t*aa*bb+bb*bb)/(2*den))/(2*np.pi*np.sqrt(den))
P = prob[:,None]*prob[None,:] + rho/2*np.sum(integ*weights,axis=-1)
rr = np.clip(rho,-1+1e-12,1-1e-12)
s = np.sqrt(1-rr*rr)
T1 = ndtr((alpha[:,None]-rr*alpha[None,:])/s)
T2 = ndtr((alpha[None,:]-rr*alpha[:,None])/s)
phi2 = np.exp(-(alpha[:,None]**2-2*rr*alpha[:,None]*alpha[None,:]+alpha[None,:]**2)/(2*s*s))/(2*np.pi*s)
Ehh = (np.outer(e1,e1)+S)*P
Ehh += np.outer(e1,sd*phi)*T1 + np.outer(sd*phi,e1)*T2
Ehh += np.outer(sd,sd)*(1-rr*rr)*phi2
np.fill_diagonal(Ehh, (e1*e1+sd*sd)*prob+e1*sd*phi)
Ch = (Ehh+Ehh.T)/2 - np.outer(mh,mh)
ev,Q = np.linalg.eigh(Ch)
print("hidden moment covariance eigenvalue minimum:", ev[0])
Ch = (Q*np.maximum(ev,0)) @ Q.T
mx = D2 @ mh + e2
Cx = D2 @ Ch @ D2.T
Exx = Cx + np.outer(mx,mx)
X = z["X_cal"]
mc = X.mean(axis=0)
Cc = (X-mc).T@(X-mc)/len(X)
Ec = X.T@X/len(X)
np.savez("/work/moments.npz", decoder_mean=mx, decoder_cov=Cx,
         decoder_second=Exx, cal_mean=mc, cal_cov=Cc, cal_second=Ec)
print("decoder prior mean:\n", mx.reshape(8,8))
print("decoder prior standard deviation:\n", np.sqrt(np.diag(Cx)).reshape(8,8))
print("decoder second-moment eigenvalues:", np.linalg.eigvalsh(Exx)[::-1])
print("decoder D2 row norms:\n", np.linalg.norm(D2,axis=1).reshape(8,8))
for k in ["M","L"]:
    print(k, "singular values", np.linalg.svd(z[k],compute_uv=False))
print("encoder bias range", z["b"].min(), z["b"].max())
