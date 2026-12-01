# WHY: Invert the supplied weight/statistic equations and analyze the camera's information loss; no network is evaluated.
import numpy as np
from scipy.linalg import block_diag
S = np.load("/work/source.npz")
R = np.load("/work/cam_resp.npy")
K = S["conv1_w"].transpose(0,2,3,1).reshape(96,12)
v, m = S["bn1_var"], S["bn1_mean"]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
basis = []
for i,j in pairs:
    B = np.zeros((12,12))
    B[i,j] = 1
    B[j,i] = 1
    basis.append(B)
basis = np.array(basis)
D = np.einsum("oi,kij,oj->ok",K,basis,K)
coeff = np.linalg.lstsq(D,v,rcond=None)[0]
C = np.einsum("k,kij->ij",coeff,basis)
mu = np.linalg.lstsq(K,m,rcond=None)[0]
print("full covariance system condition", np.linalg.cond(D))
print("relative variance residual",np.linalg.norm(D@coeff-v)/np.linalg.norm(v))
print("covariance eigenvalues",np.linalg.eigvalsh(C))
M = np.load("/work/moment_analysis.npz")
Cm = M["T"] @ C @ M["T"].T
for i in range(4):
    print("mode",i,"covariance\n",Cm[3*i:3*i+3,3*i:3*i+3])
off = Cm.copy()
for i in range(4):
    off[3*i:3*i+3,3*i:3*i+3] = 0
print("cross-mode covariance norm",np.linalg.norm(off))
A = block_diag(*[R[a,b] for a in range(2) for b in range(2)])
keep = np.flatnonzero(np.linalg.norm(A,axis=1)>0)
F = A[keep]
B = C @ F.T @ np.linalg.inv(F @ C @ F.T)
E = C - B @ F @ C
E = (E+E.T)/2
err = np.einsum("oi,ij,oj->o",K,E,K)
print("camera rank", np.linalg.matrix_rank(F))
print("reconstruction lost covariance eigenvalues",np.linalg.eigvalsh(E))
print("first-layer lost variance fractions, percentiles",
      np.percentile(err/v,[0,25,50,75,90,95,100]))
print("BN-scale weighted lost variance",
      np.mean(S["bn1_g"]**2 * err/(v+1e-5)))
print("inverse coefficient max", np.max(np.abs(B)))
print("observed consistency error",np.max(np.abs(F@B-np.eye(9))))
print("constant RGB reconstruction error\n",(B@F@np.tile(np.eye(3),(4,1))-np.tile(np.eye(3),(4,1))).reshape(4,3,3))
np.savez("/work/full_moments.npz",C=C,mu=mu,A=A,keep=keep,F=F,B=B,E=E)
