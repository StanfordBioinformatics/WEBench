# WHY: Construct a regularized, weight-only Gram correction and inspect its conditioning.
import numpy as np
from scipy.linalg import eigh
D=np.load("/work/source_arrays.npz")
T=np.load("/work/analytic_inverse.npz")
P=np.load("/work/kernel_prior_analysis.npz")
K0=T["K0"]; S=T["S"]; M=T["M"]; Sy=T["Sy"]
def power(A,p):
    d,u=eigh((A+A.T)/2)
    d=np.maximum(d,1e-12*np.max(d))
    return (u*(d**p))@u.T
def transport(A,B):
    ah=power(A,.5); ai=power(A,-.5)
    return ai@power(ah@B@ah,.5)@ai
uncertainty=np.sqrt(np.mean((P["gram"]@P["coefficients"].ravel()-1)**2))
diag=np.diag(np.diag(S))
R=transport(M+uncertainty*diag,S+uncertainty*diag)
Kpre=R@K0
norm=np.sqrt(np.diag(S)/np.diag(Kpre@Sy@Kpre.T))
Knew=norm[:,None]*Kpre
Gnew=Knew@Sy@Knew.T
Kdiag=K0/np.sqrt(np.diag(M)/np.diag(S))[:,None]
Gdiag=Kdiag@Sy@Kdiag.T
scale=np.sqrt(np.diag(S))
def corr(G):
    return G/(np.sqrt(np.diag(G))[:,None]*np.sqrt(np.diag(G))[None,:])
print("Chosen covariance uncertainty:",uncertainty)
print("Gram-correction eigenvalue range:",eigh(R,eigvals_only=True)[[0,-1]])
print("Diagonal-only correlation-matrix discrepancy:",np.linalg.norm(corr(Gdiag)-corr(S))/32)
print("Regularized correction discrepancy:",np.linalg.norm(corr(Gnew)-corr(S))/32)
print("Final first-layer kernel norms:",np.linalg.norm(Knew,axis=1))
print("Final first-layer coefficient range:",Knew.min(),Knew.max())
C2=D["conv2_w"]
importance=np.sum(C2*C2,axis=(0,2,3))
print("Second-layer input-channel squared weight norms:",importance)
np.savez("/work/compensated_kernels.npz",Knew=Knew,R=R,norm=norm,
         uncertainty=uncertainty,Gnew=Gnew)
