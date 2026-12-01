# WHY: Recover structured patch-moment information algebraically from supplied conv1 and BN1 arrays, to inform a local linear camera inverse.
import numpy as np
from scipy.linalg import block_diag
S = np.load("/work/source.npz")
K = S["conv1_w"].transpose(0,2,3,1).reshape(96,12)
v = S["bn1_var"]
m = S["bn1_mean"]

# Orthonormal spatial Haar modes: constant, horizontal, vertical, diagonal.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
T = np.kron(H, np.eye(3))
J = K @ T.T
pairs = [(i,j) for i in range(3) for j in range(i,3)]
basis = []
for mode in range(4):
    for i,j in pairs:
        B = np.zeros((12,12))
        B[3*mode+i,3*mode+j] = 1
        B[3*mode+j,3*mode+i] = 1
        basis.append(B)
basis = np.array(basis)
D = np.einsum("oi,kij,oj->ok",J,basis,J)
coeff = np.linalg.lstsq(D,v,rcond=None)[0]
Cmode = np.einsum("k,kij->ij",coeff,basis)
print("structured design condition", np.linalg.cond(D))
print("variance relative residual", np.linalg.norm(D@coeff-v)/np.linalg.norm(v))
for mode in range(4):
    C = Cmode[3*mode:3*mode+3,3*mode:3*mode+3]
    print("mode",mode,"covariance\n",C,"\neigenvalues",np.linalg.eigvalsh(C))
mu = np.linalg.lstsq(K,m,rcond=None)[0]
print("unconstrained patch mean (site,RGB)\n",mu.reshape(4,3))
print("mean relative residual",np.linalg.norm(K@mu-m)/np.linalg.norm(m))
E = np.tile(np.eye(3),(4,1))
mu_rgb = np.linalg.lstsq(K@E,m,rcond=None)[0]
print("stationary standardized RGB mean",mu_rgb)
print("stationary mean relative residual",np.linalg.norm(K@E@mu_rgb-m)/np.linalg.norm(m))
np.savez("/work/moment_analysis.npz",H=H,T=T,J=J,D=D,basis=basis,
         coeff=coeff,Cmode=Cmode,mu_rgb=mu_rgb)
