# WHY: Recover the full patch covariance from stored weights/moments and derive
# the minimum-variance linear camera inverse; no input-specific activations are computed.
import numpy as np
np.set_printoptions(precision=7, suppress=True, linewidth=160)
S = np.load("/work/source_weights.npz")
F = S["conv1_w"].reshape(96,12)
m, v = S["bn1_mean"], S["bn1_var"]
mu = np.linalg.lstsq(F,m,rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
basis = np.zeros((len(pairs),12,12))
for k,(i,j) in enumerate(pairs):
    basis[k,i,j] = basis[k,j,i] = 1
B = np.einsum("oi,kij,oj->ok", F,basis,F)
scale = np.sqrt(v)
theta = np.linalg.lstsq(B/scale[:,None],v/scale,rcond=None)[0]
C = np.einsum("k,kij->ij",theta,basis)
print("Full moment system rank/condition:", np.linalg.matrix_rank(B),np.linalg.cond(B/scale[:,None]))
print("Covariance eigenvalues:",np.linalg.eigvalsh(C))
print("Moment residual absolute RMS/max:", np.mean((B@theta-v)**2)**.5,np.max(np.abs(B@theta-v)))
print("Moment residual relative RMS:",np.mean(((B@theta-v)/v)**2)**.5)
print("Full covariance:\n",C)
eig,Q = np.linalg.eigh(C)
C = (Q*np.maximum(eig,1e-9))@Q.T
A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        t=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+t,4*c+t] = S["cam_resp"][a,b,k,c]
idx = np.flatnonzero(np.linalg.norm(A,axis=1)>0)
M = A[idx]
K = C@M.T@np.linalg.inv(M@C@M.T)
D = np.zeros((12,12))
D[:,idx] = K
E = C-D@A@C
E = (E+E.T)/2
vr = np.einsum("oi,ij,oj->o",F,E,F)
keep = 1-vr/v
print("Camera live indices:",idx)
print("Constant-colour camera singular values:",np.linalg.svd(M@np.kron(np.eye(3),np.ones((4,1))),compute_uv=False))
print("Residual pixel covariance diagonal:",np.diag(E))
print("Covariance trace residual fraction:",np.trace(E)/np.trace(C))
print("First-layer retained variance: min/10%/median/mean/90%/max",
      np.quantile(keep,[0,.1,.5,1]),np.mean(keep),np.quantile(keep,.9))
print("Retained variance by channel:",keep)
print("Inverse residual M D M - M:",np.max(np.abs(M@D@A-M)))
print("Reconstruction operator D:\n",D[:,idx])
np.savez("/work/patch_model.npz", mu=mu,C=C,A=A,M=M,idx=idx,D=D,E=E,keep=keep)
