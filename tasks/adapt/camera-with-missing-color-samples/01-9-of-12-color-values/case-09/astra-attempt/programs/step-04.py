# WHY: Construct a covariance-based local camera inverse and fold its affine map
# into conv1 and bn1_mean. All calculations are on weights and moment matrices.
import numpy as np
Z = np.load("/work/source_arrays.npz")
Q = np.load("/work/moment_analysis.npz")
C = Z["conv1_w"].reshape(96,12)
T = Q["T"]
S = Q["relative"]
mu = np.repeat(Q["mu_rgb"],4)

Sf = np.zeros((12,12))
for k in range(4):
    idx = np.arange(3)*4+k
    Sf[np.ix_(idx,idx)] = S[k]
Sigma = T.T @ Sf @ T

M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        site = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+site,4*c+site] = Z["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.any(M != 0,axis=1))
Ma = M[active]
V = Ma @ Sigma @ Ma.T
K = np.linalg.solve(V, Ma @ Sigma).T
A = np.zeros((12,12))
A[:,active] = K

# Standardized camera coordinates obey z = M x + d.
d = 2*(M @ np.ones(12)-np.ones(12))
b = (np.eye(12)-A@M) @ mu - A@d
Cnew = C@A
answer = {name: np.array(Z[name],dtype=np.float64,copy=True)
          for name in Z.files if name != "cam_resp"}
answer["conv1_w"] = Cnew.reshape(96,3,2,2)
answer["bn1_mean"] = Z["bn1_mean"] - C@b
np.savez("/work/answer.npz", **answer)
np.savez("/work/reconstruction_design.npz",
         Sigma=Sigma, mu=mu, M=M, A=A, b=b, d=d, active=active)

E = np.eye(12)-A@M
posterior = E @ Sigma @ E.T
feature_error = np.einsum("oi,ij,oj->o",C,posterior,C)
feature_variance = np.einsum("oi,ij,oj->o",C,Sigma,C)
ratios = feature_error/feature_variance
print("Active measurements:", len(active))
print("Camera measurement covariance condition:", np.linalg.cond(V))
print("Camera right-inverse residual:", np.max(np.abs(Ma@K-np.eye(9))))
print("Affine consistency residual:",
      np.max(np.abs(Ma@b+d[active])))
print("Posterior RGB-pixel RMS error in [0,1] units:",
      np.sqrt(np.trace(posterior)/12)/4)
print("First-layer lost variance fraction min/median/mean/max:",
      np.min(ratios), np.median(ratios), np.mean(ratios), np.max(ratios))
print("Changed arrays:",
      [n for n in answer if not np.array_equal(answer[n],Z[n])])
print("Array count:",len(answer))
print("Largest absolute submitted entry:",
      max(np.max(np.abs(a)) for a in answer.values()))
print("Saved /work/answer.npz")
