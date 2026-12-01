# WHY: Recover patch moments from conv1 and stored BN statistics using weight-only
# linear algebra. No images, outputs, or hidden activations are generated.
import numpy as np
from scipy.optimize import least_squares
D = np.load("/work/source_arrays.npz")
A = D["conv1_w"].reshape(96,12)
v = D["bn1_var"]
m = D["bn1_mean"]
mu = np.linalg.lstsq(A, m, rcond=None)[0]
T = np.kron(np.eye(3),np.ones((4,1)))
mu3 = np.linalg.lstsq(A@T,m,rcond=None)[0]
print("Full inferred standardized patch mean:\n",mu.reshape(3,2,2))
print("Stationary RGB mean:",mu3,"raw RGB",(mu3+2)/4)
print("Mean residual rms full/stationary:",np.sqrt(np.mean((A@mu-m)**2)),
      np.sqrt(np.mean((A@T@mu3-m)**2)))
basis=[]
for i in range(12):
    for j in range(i,12):
        B=np.zeros((12,12)); B[i,j]=1; B[j,i]=1
        basis.append(B)
basis=np.array(basis)
F=np.einsum("oi,kij,oj->ok",A,basis,A)
coef=np.linalg.lstsq(F,v,rcond=None)[0]
S=np.einsum("k,kij->ij",coef,basis)
print("Full covariance fit design condition:",np.linalg.cond(F))
print("Full covariance eigenspectrum:",np.linalg.eigvalsh(S))
print("Full covariance diagonal:\n",np.diag(S).reshape(3,4))
print("Full covariance relative rms residual:",np.linalg.norm(F@coef-v)/np.linalg.norm(v))
# Walsh spatial modes yield stationary and reflection-symmetric 2x2 covariance.
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
basis2=[]
for s in range(4):
    for i in range(3):
        for j in range(i,3):
            B=np.zeros((3,3)); B[i,j]=1; B[j,i]=1
            basis2.append(np.kron(B,np.outer(H[s],H[s])))
basis2=np.array(basis2)
F2=np.einsum("oi,kij,oj->ok",A,basis2,A)
coef2=np.linalg.lstsq(F2,v,rcond=None)[0]
S2=np.einsum("k,kij->ij",coef2,basis2)
print("Stationary covariance relative rms residual:",
      np.linalg.norm(F2@coef2-v)/np.linalg.norm(v))
print("Stationary covariance eigenvalues:",np.linalg.eigvalsh(S2))
S_modes=[]
for s in range(4):
    E=np.kron(np.eye(3),H[s,:,None])
    B=E.T@S2@E
    S_modes.append(B)
    print("Spatial mode",s,"RGB covariance:\n",B,"eigenvalues",np.linalg.eigvalsh(B))
np.savez("/work/moment_estimates.npz",mu_full=mu,mu=T@mu3,
         cov_full=S,cov_stationary=S2,cov_modes=np.array(S_modes),
         moment_basis=basis2, moment_design=F2, spatial_modes=H)
