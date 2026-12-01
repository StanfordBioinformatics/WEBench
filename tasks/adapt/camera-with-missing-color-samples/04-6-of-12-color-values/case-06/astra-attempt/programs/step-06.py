# WHY: Check covariance-recovery stability using only the first-layer weights and BN arrays.
import numpy as np
S=dict(np.load("/work/source_arrays.npz"))
E=dict(np.load("/work/camera_inverse.npz"))
V=S["conv1_w"].reshape(96,12)
b=S["bn1_var"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
A=np.stack([V[:,i]*V[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
scale=b+0.01
u=np.linalg.lstsq(A/scale[:,None],b/scale,rcond=None)[0]
F=np.zeros((12,12))
for t,(i,j) in enumerate(pairs):
    F[i,j]=F[j,i]=u[t]
np.set_printoptions(precision=6,suppress=True)
print("full moment equation condition",np.linalg.cond(A/scale[:,None]))
print("full covariance eigenvalues",np.linalg.eigvalsh(F))
print("full moment relative residual RMS",
      np.sqrt(np.mean(((A@u-b)/scale)**2)))
print("stationary-versus-full covariance Frobenius difference",
      np.linalg.norm(F-E["Sigma"]))
print("stationary covariance norm",np.linalg.norm(E["Sigma"]))
# Refit the stationary model under nearby variance weightings.
Q=dict(np.load("/work/moment_equations.npz"))
H=Q["H"]; pairs3=[(i,j) for i in range(3) for j in range(i,3)]
M=E["M"]; active=np.flatnonzero(np.linalg.norm(M,axis=1)); Ma=M[active]
for floor in [0.0,0.003,0.01,0.03]:
    scale=b+floor
    c=np.linalg.lstsq(Q["A"]/scale[:,None],b/scale,rcond=None)[0]
    B=np.zeros((4,3,3))
    for m in range(4):
        for t,(i,j) in enumerate(pairs3):
            B[m,i,j]=B[m,j,i]=c[6*m+t]
    C=np.einsum("mcd,ms,mt->csdt",B,H,H).reshape(12,12)
    Ra=np.linalg.solve(Ma@C@Ma.T,Ma@C).T
    R=np.zeros((12,12));R[:,active]=Ra
    diff=R-E["R"]
    weighted_diff=diff@M@E["Sigma"]@M.T@diff.T
    print("variance floor",floor,
          "min covariance eigenvalue",np.linalg.eigvalsh(C)[0],
          "reconstruction difference RMS",np.sqrt(np.trace(weighted_diff)/12)/4)
np.savez("/work/full_covariance_diagnostic.npz",Sigma_full=F)
