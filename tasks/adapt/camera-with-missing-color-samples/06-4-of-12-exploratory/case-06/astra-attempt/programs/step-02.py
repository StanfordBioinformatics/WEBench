# WHY: Recover local patch moments algebraically from conv1 and stored BN parameters.
# This uses supplied weights only; no images, activations, or network runs.
import numpy as np
from scipy.linalg import hadamard
S = np.load("/work/source_arrays.npz")
F = S["conv1_w"].reshape(96,12)
m = S["bn1_mean"]
v = S["bn1_var"]
mu = np.linalg.lstsq(F,m,rcond=None)[0]
Fdc = S["conv1_w"].sum(axis=(2,3))
mu_dc = np.linalg.lstsq(Fdc,m,rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs])
c = np.linalg.lstsq(D,v,rcond=None)[0]
C = np.zeros((12,12))
for t,(i,j) in zip(c,pairs):
    C[i,j]=C[j,i]=t
print("Full mean, RGB by 4 sites:\n",mu.reshape(3,4))
print("Site-shared mean:",mu_dc)
print("Mean relative residuals, full/shared:",
      np.linalg.norm(F@mu-m)/np.linalg.norm(m),
      np.linalg.norm(Fdc@mu_dc-m)/np.linalg.norm(m))
print("Full covariance equation singular-value range:",np.linalg.svd(D,compute_uv=False)[[0,-1]])
print("Full covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Full covariance relative equation residual:",np.linalg.norm(D@c-v)/np.linalg.norm(v))
print("Full covariance diagonal:\n",np.diag(C).reshape(3,4))
# Reflection-stationary model: independent DC, horizontal, vertical, diagonal
# spatial modes, each with a symmetric 3x3 colour covariance.
H = hadamard(4).astype(float)/2
T = np.kron(np.eye(3),H)
Ft = F@T.T
bp = [(i,j) for i in range(3) for j in range(i,3)]
Ds = np.column_stack([Ft[:,4*i+s]*Ft[:,4*j+s]*(1 if i==j else 2)
                      for s in range(4) for i,j in bp])
cs = np.linalg.lstsq(Ds,v,rcond=None)[0]
Cs = np.zeros((4,3,3))
for val,(s,i,j) in zip(cs,[(s,i,j) for s in range(4) for i,j in bp]):
    Cs[s,i,j]=Cs[s,j,i]=val
print("Stationary covariance relative equation residual:",np.linalg.norm(Ds@cs-v)/np.linalg.norm(v))
for s in range(4):
    print("Mode",s,"colour covariance:\n",Cs[s],"\neigenvalues:",np.linalg.eigvalsh(Cs[s]))
print("Stationary variance ratios, predicted/stored percentiles:",
      np.percentile((Ds@cs)/v,[0,5,25,50,75,95,100]))
np.savez("/work/patch_moments.npz", mean=mu, mean_shared=mu_dc,
         covariance_raw=C, covariance_modes_raw=Cs, T=T)
