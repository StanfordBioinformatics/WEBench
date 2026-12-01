# WHY: Recover a patch covariance algebraically from supplied weight/statistic arrays,
# then assess the camera's conditional uncertainty using matrix operations only.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
v, m = Z["bn1_var"], Z["bn1_mean"]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs])
scale = 1/np.maximum(v,0.01)
theta = np.linalg.lstsq(D*scale[:,None],v*scale,rcond=None)[0]
S = np.zeros((12,12))
for value,(i,j) in zip(theta,pairs):
    S[i,j] = S[j,i] = value
mu = np.linalg.lstsq(F,m,rcond=None)[0]
np.set_printoptions(precision=8, suppress=True, linewidth=160)
print("Full covariance equation rank and condition:",np.linalg.matrix_rank(D),np.linalg.cond(D))
print("Full covariance eigenvalues:",np.linalg.eigvalsh(S))
print("Variance residual absolute RMS:",np.sqrt(np.mean((D@theta-v)**2)))
print("Variance residual relative RMS:",np.sqrt(np.mean(((D@theta-v)/v)**2)))
print("Mean residual max:",np.max(np.abs(F@mu-m)))
print("Average single-pixel color covariance:\n",sum(S[np.ix_([s,4+s,8+s],[s,4+s,8+s])] for s in range(4))/4)

A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s] = Z["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.any(A != 0,axis=1))
J = A[active]
if np.linalg.eigvalsh(S).min() > 0:
    Bact = np.linalg.solve(J@S@J.T,J@S).T
    B = np.zeros((12,12))
    B[:,active] = Bact
    E = S-B@A@S
    E = (E+E.T)/2
    loss = np.einsum("oi,ij,oj->o",F,E,F)
    total = np.einsum("oi,ij,oj->o",F,S,F)
    print("Active sensor rows:",active)
    print("Sensor consistency error:",np.max(np.abs(J@Bact-np.eye(8))))
    print("Input total variance lost:",np.trace(E)/np.trace(S))
    print("Per-filter variance-loss fraction quantiles:",
          np.quantile(loss/total,[0,.25,.5,.75,.9,.95,1]))
    print("Largest-loss filter indices:",np.argsort(loss/total)[-12:])
    print("Largest-loss fractions:",np.sort(loss/total)[-12:])
    print("Reconstructor coefficient range:", B.min(), B.max())
    np.savez("/work/reconstruction.npz",Sigma=S,mu=mu,A=A,B=B,E=E,loss=loss,total=total)
np.savez("/work/full_covariance.npz",Sigma=S,mu=mu)
