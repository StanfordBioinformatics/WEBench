# WHY: Analyze weight quadratic forms under stationary covariance models, using the prior that folded BN scales remain near one.
import numpy as np
from scipy.optimize import nnls, least_squares
S = np.load("/work/source_arrays.npz")
K = S["conv1_w"]
xy = np.array([(y,x) for y in range(3) for x in range(5)])
dist = np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
V = np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
V /= np.linalg.norm(V,axis=1,keepdims=True)
F = np.einsum("ac,ocij->oaij",V,K).reshape(32,3,15)
scales = np.array([0., .7, 1.4, 2.8, 5.6, 11.2, np.inf])
R = np.stack([np.eye(15) if s==0 else np.ones((15,15)) if np.isinf(s)
              else np.exp(-dist**2/(2*s*s)) for s in scales])
T = np.einsum("oai,sij,oaj->oas",F,R,F).reshape(32,-1)
coef, err = nnls(T,np.ones(32))
C = coef.reshape(3,-1)
print("Gaussian-mixture scales:",scales)
print("Colour-axis amplitudes:\n",C)
print("Variance residual RMS:",err/np.sqrt(32))
print("Implied RGB covariance:\n",V.T@np.diag(C.sum(1))@V)

# A parsimonious separable covariance: C_ab(r)=Q_ab*exp(-(r/ell)**alpha).
# Q is parameterized as L L^T to guarantee positive semidefiniteness.
KF = K.reshape(32,3,15)
def unpack(t):
    L = np.array([[np.exp(t[0]),0,0],
                  [t[1],np.exp(t[2]),0],
                  [t[3],t[4],np.exp(t[5])]])
    return L@L.T, np.exp(t[6]), t[7]
def residual(t):
    Q,ell,alpha = unpack(t)
    Rr = np.exp(-(dist/ell)**alpha)
    pred = np.einsum("oci,cd,ij,odj->o",KF,Q,Rr,KF)
    return np.log(pred)
Q0 = np.full((3,3),.7); np.fill_diagonal(Q0,.8)
L0 = np.linalg.cholesky(Q0)
t0 = [np.log(L0[0,0]),L0[1,0],np.log(L0[1,1]),
      L0[2,0],L0[2,1],np.log(L0[2,2]),np.log(5.),.8]
res = least_squares(residual,t0,
                    bounds=([-4,-4,-4,-4,-4,-4,np.log(.3),.2],
                            [2,4,2,4,4,2,np.log(100),2]),
                    max_nfev=5000)
Q,ell,alpha = unpack(res.x)
print("Separable covariance Q:\n",Q)
print("ell, alpha:",ell,alpha)
print("Log-variance residual RMS:",np.sqrt(np.mean(res.fun**2)))
print("Implied RGB SD:",np.sqrt(np.diag(Q))/4)
np.savez("/work/covariance_analysis.npz",V=V, scales=scales, amplitudes=C,Q=Q,ell=ell,alpha=alpha)
