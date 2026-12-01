# WHY: Construct a weight-only linear minimum-variance reconstruction and compose it with conv1, including the exact affine standardisation correction.
import numpy as np

D = np.load("/work/source_arrays.npz")
T = np.load("/work/moment_analysis.npz")
V = T["V"]
mu = T["mu"]
S = T["covariance_full"]
C = D["cam_resp"]

# Channel-first flattening of one 2x2 RGB cell.
M = np.zeros((12,12),dtype=np.float64)
for a in range(2):
    for b in range(2):
        site = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+site,4*c+site] = C[a,b,k,c]
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
A = M[active]
camera_cov = A@S@A.T
Kactive = np.linalg.solve(camera_cov, A@S).T
K = np.zeros((12,12),dtype=np.float64)
K[:,active] = Kactive

# z = M*x + d, where x and z are standardised photograph and camera cells.
d = 2*(M@np.ones(12)-np.ones(12))
Vnew = V@K
offset = V@mu - Vnew@(M@mu+d)

answer = {k: np.array(D[k],dtype=np.float64,copy=True)
          for k in D.files if k != "cam_resp"}
answer["conv1_w"] = Vnew.reshape(96,3,2,2)
answer["bn1_mean"] = D["bn1_mean"]-offset
np.savez("/work/answer.npz", **answer)
np.savez("/work/camera_transform.npz", M=M, K=K, d=d, mu=mu, covariance=S, active=active)

# Weight/covariance diagnostics only: no image or network forward computation.
E = (np.eye(12)-K@M)@S@(np.eye(12)-K@M).T
original_variance = np.einsum("oi,ij,oj->o",V,S,V)
error_variance = np.einsum("oi,ij,oj->o",V,E,V)
bn_scale_sq = D["bn1_g"]**2/(D["bn1_var"]+1e-5)
print("Active camera rows:", active)
print("Camera covariance condition:",np.linalg.cond(camera_cov))
print("Measurement-consistency error:",np.max(np.abs(A@Kactive-np.eye(9))))
print("Input covariance trace:",np.trace(S))
print("Unreconstructed covariance trace:",np.trace(E))
print("First-layer relative mean-square error:",
      error_variance.sum()/original_variance.sum())
print("BN-scaled relative mean-square error:",
      np.dot(bn_scale_sq,error_variance)/np.dot(bn_scale_sq,original_variance))
print("Per-channel RMS-error/SD quantiles:",
      np.quantile(np.sqrt(error_variance/original_variance),[0,.25,.5,.75,1]))
print("Maximum absolute new conv1 weight:",np.max(np.abs(Vnew)))
print("Maximum absolute new bn1_mean:",np.max(np.abs(answer["bn1_mean"])))
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],D[k])])
print("Saved /work/answer.npz")
