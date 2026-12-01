# WHY: Check weights-only moment estimates and derive the camera's linear conditional
# reconstruction. All error quantities are covariance/weight contractions, not activations.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
Q = np.load("/work/spatial_basis.npy")
U = np.einsum("ocs,sm->ocm",F.reshape(96,3,4),Q)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
D = np.stack([U[:,i,m]*U[:,j,m]*(1 if i==j else 2)
              for m in range(4) for i,j in pairs],axis=1)
theta = np.linalg.lstsq(D/v[:,None],np.ones(96),rcond=None)[0]
S_modes = np.zeros((4,3,3))
for m in range(4):
    for t,(i,j) in enumerate(pairs):
        S_modes[m,i,j]=S_modes[m,j,i]=theta[6*m+t]
Sigma = np.einsum("mcd,sm,tm->csdt",S_modes,Q,Q).reshape(12,12)
B=F.reshape(96,3,4).sum(axis=2)
mu3=np.linalg.lstsq(B/np.sqrt(v[:,None]),Z["bn1_mean"]/np.sqrt(v),rcond=None)[0]
mu=np.repeat(mu3,4)
print("Structured covariance eigenvalues:",np.linalg.eigvalsh(Sigma))
print("Uniform-mean tensor residual RMS:",np.sqrt(np.mean((B@mu3-Z["bn1_mean"])**2)))
# Diagnostic only: unrestricted covariance estimate from the same stored tensors.
pairs12=[(i,j) for i in range(12) for j in range(i,12)]
Dfull=np.stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs12],axis=1)
tfull=np.linalg.lstsq(Dfull/v[:,None],np.ones(96),rcond=None)[0]
Sfull=np.zeros((12,12))
for t,(i,j) in enumerate(pairs12):
    Sfull[i,j]=Sfull[j,i]=tfull[t]
print("Unrestricted design condition:",np.linalg.cond(Dfull/v[:,None]))
print("Unrestricted covariance eigenvalues:",np.linalg.eigvalsh(Sfull))
print("Unrestricted relative tensor residual RMS:",
      np.sqrt(np.mean((Dfull@tfull/v-1)**2)))
# Camera matrix in channel-first 2x2-patch ordering.
A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s]=Z["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.linalg.norm(A,axis=1)>0)
Am=A[active]
V=Am@Sigma@Am.T
R=np.zeros((12,12))
R[:,active]=np.linalg.solve(V,Am@Sigma).T
E=Sigma-R@A@Sigma
E=(E+E.T)/2
loss=np.einsum("oi,ij,oj->o",F,E,F)/v
print("Observed covariance condition:",np.linalg.cond(V))
print("Camera consistency max residual:",np.max(np.abs(A@R@A-A)))
print("Expected missing-input variance / total:",np.trace(E)/np.trace(Sigma))
print("Expected conv1 relative squared error quantiles:",
      np.quantile(loss,[0,.25,.5,.75,.9,1]))
print("Reconstruction coefficient max magnitude:",np.max(np.abs(R)))
np.savez("/work/reconstruction_design.npz",A=A,R=R,Sigma=Sigma,mu=mu,E=E)
