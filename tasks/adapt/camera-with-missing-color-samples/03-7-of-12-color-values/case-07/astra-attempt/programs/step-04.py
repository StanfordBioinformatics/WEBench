# WHY: Derive and write a covariance-based camera inverse using only supplied
# weights and camera responses; quantify its linear reconstruction uncertainty.
import numpy as np
S = np.load("/work/source_arrays.npz")
M = np.load("/work/moment_analysis.npz")
C = M["covariance_unstructured"]
mu = M["mu"]
K = S["conv1_w"].reshape(96,12)

# Both photograph and camera patch coordinates use channel-major order.
A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s] = S["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.linalg.norm(A,axis=1)>0)
Ar = A[active]
B = np.zeros((12,12))
B[:,active] = np.linalg.solve(Ar@C@Ar.T, Ar@C).T

# Standardized camera patch z = A*x + d.
d = 2*(A@np.ones(12)-np.ones(12))
e = mu-B@(A@mu+d)
P = B@A
E = (np.eye(12)-P)@C@(np.eye(12)-P).T
source_var = np.einsum("oi,ij,oj->o",K,C,K)
lost_var = np.einsum("oi,ij,oj->o",K,E,K)
print("Measurement consistency max error:",np.max(np.abs(Ar@B[:,active]-np.eye(7))))
print("Recovery coefficient maximum:",np.abs(B).max())
print("Pixel variance lost, by color and site:\n",np.diag(E).reshape(3,4))
print("Fraction of conv1 variance lost (percentiles):",
      np.percentile(lost_var/source_var,[0,10,25,50,75,90,100]))
scale = S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
print("Total BN-scaled variance fraction lost:",
      np.dot(scale**2,lost_var)/np.dot(scale**2,source_var))
print("RGB constant-field reconstruction error matrix:\n",
      (np.eye(12)-P)@np.kron(np.eye(3),np.ones((4,1))))

ans = {k: np.array(S[k],dtype=np.float64) for k in S.files if k!="cam_resp"}
ans["conv1_w"] = (K@B).reshape(96,3,2,2)
ans["bn1_mean"] = S["bn1_mean"]-K@e
np.savez("/work/answer.npz",**ans)
np.savez("/work/camera_inverse.npz", A=A,B=B,e=e,d=d,mu=mu,C=C,
         active=active,residual_covariance=E)
print("Saved /work/answer.npz; altered arrays: conv1_w, bn1_mean.")
