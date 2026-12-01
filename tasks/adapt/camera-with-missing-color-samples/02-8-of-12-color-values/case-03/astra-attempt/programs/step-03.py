# WHY: Build the covariance-based linear camera inverse and compose it with conv1.
# Diagnostics are weight-matrix identities and covariance calculations, not network runs.
import numpy as np

Z = np.load("/work/source_arrays.npz")
P = np.load("/work/moment_algebra.npz")
A = Z["conv1_w"].reshape(96,12)
mu, C = P["mu"], P["Cfull"]
R = Z["cam_resp"]

# Channel-major ordering: index = channel*4 + row*2 + column.
M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s] = R[a,b,k,c]
active = np.flatnonzero(np.any(M != 0, axis=1))
B = M[active]
S = B @ C @ B.T
K = np.zeros((12,12))
K[:,active] = np.linalg.solve(S, B @ C).T

# In standardized coordinates, camera input z = M*x + d.
d = 2*(M @ np.ones(12) - np.ones(12))
mean_camera = M @ mu + d
offset = mu - K @ mean_camera
Anew = A @ K

answer = {k: np.array(Z[k], dtype=np.float64)
          for k in Z.files if k != "cam_resp"}
answer["conv1_w"] = Anew.reshape(96,3,2,2)
answer["bn1_mean"] = Z["bn1_mean"] - A @ offset
np.savez("/work/answer.npz", **answer)
np.savez("/work/reconstruction.npz",
         M=M, K=K, d=d, mu=mu, C=C, offset=offset)

E = np.eye(12)-K@M
Cerr = E@C@E.T
source_var = np.einsum("oi,ij,oj->o",A,C,A)
error_var = np.einsum("oi,ij,oj->o",A,Cerr,A)
print("Observed covariance condition number:", np.linalg.cond(S))
print("Camera consistency residual:", np.max(np.abs(M@K@M-M)))
print("Projection residual:", np.max(np.abs((K@M)@(K@M)-K@M)))
print("Moment covariance minimum eigenvalue:", np.linalg.eigvalsh(C).min())
print("Fraction of patch variance unobserved:", np.trace(Cerr)/np.trace(C))
print("First-layer unexplained-variance fractions [min,median,mean,max]:",
      np.min(error_var/source_var), np.median(error_var/source_var),
      np.mean(error_var/source_var), np.max(error_var/source_var))
print("First-layer unexplained-variance quantiles:",
      np.quantile(error_var/source_var,[.1,.25,.5,.75,.9,.95]))
print("Maximum inverse coefficient:", np.max(np.abs(K)))
print("Maximum new conv1 coefficient:", np.max(np.abs(Anew)))
print("Changed arrays:", [k for k in answer
                          if not np.array_equal(answer[k], Z[k])])
print("Saved array count:",len(answer))
