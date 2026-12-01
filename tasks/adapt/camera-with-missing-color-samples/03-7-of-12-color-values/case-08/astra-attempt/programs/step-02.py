# WHY: Recover patch moments from supplied weight tensors using the identities
# bn1_mean ≈ F mu and bn1_var ≈ diag(F Sigma F.T), without running a network.
import numpy as np
from scipy.optimize import lsq_linear
F = W["conv1_w"].reshape(96,12)
mu = np.linalg.lstsq(F, W["bn1_mean"], rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
Q = np.stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coef = np.linalg.lstsq(Q,W["bn1_var"],rcond=None)[0]
S = np.zeros((12,12))
for val,(i,j) in zip(coef,pairs):
    S[i,j]=S[j,i]=val
print("F condition:",np.linalg.cond(F), "moment system condition:",np.linalg.cond(Q))
print("Mean [RGB,sites]:\n",mu.reshape(3,4))
print("Mean fit RMS:",np.sqrt(np.mean((F@mu-W["bn1_mean"])**2)))
print("Variance fit RMS:",np.sqrt(np.mean((Q@coef-W["bn1_var"])**2)))
print("Covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Covariance diagonal [RGB,sites]:\n",np.diag(S).reshape(3,4))
print("Covariance:\n",np.round(S,5))
# Orthonormal spatial DC, horizontal, vertical and diagonal modes for each color.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
T = np.kron(np.eye(3),H)
St = T@S@T.T
print("Spatial-mode variances [RGB; DC,H,V,D]:\n",np.diag(St).reshape(3,4))
print("Color covariance of DC:\n",St[np.ix_([0,4,8],[0,4,8])])
np.savez("/work/moment_diagnostics.npz", F=F,Q=Q,mu=mu,S=S,T=T)
