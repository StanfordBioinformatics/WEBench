# WHY: Check algebraic reconstruction properties and covariance loss.
# Corrects only a diagnostic dimension error; no network is run.
import numpy as np
Z = np.load("/work/source_weights.npz")
E = np.load("/work/covariance_equations.npz")
A, basis, H, mu = E["A"], E["basis"], E["H"], E["mu"]
v = Z["bn1_var"]
theta = np.linalg.lstsq(A / v[:,None], np.ones_like(v), rcond=None)[0]
S = np.einsum("p,pmcd->mcd", theta, basis)
Sigma = np.einsum("ms,mcd,mt->csdt", H, S, H).reshape(12,12)
M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s] = Z["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.any(M != 0, axis=1))
T = M[active]
B = np.zeros((12,12))
B[:,active] = np.linalg.solve(T @ Sigma @ T.T, T @ Sigma).T
R = np.eye(12)-B @ M
residual_cov = R @ Sigma @ R.T
K = Z["conv1_w"].reshape(96,12)
lost = np.einsum("oc,cd,od->o", K, residual_cov, K)
total = np.einsum("oc,cd,od->o", K, Sigma, K)
out = np.load("/work/answer.npz")
print("Measurement consistency ||T B_active - I||:",
      np.linalg.norm(T @ B[:,active]-np.eye(len(active))))
print("Unrecoverable conv1 variance fraction, percentiles [0,25,50,75,90,100]:")
print(np.percentile(lost/total, [0,25,50,75,90,100]))
print("Variance-weighted lost fraction:", lost.sum()/total.sum())
print("Largest submitted magnitude:", max(np.max(np.abs(out[k])) for k in out.files))
print("Saved arrays:", len(out.files))
patch_mean = np.repeat(mu,4)
camera_offset = 2*(M @ np.ones(12)-np.ones(12))
offset = K @ patch_mean - (K @ B) @ (M @ patch_mean + camera_offset)
np.savez("/work/inverse_design.npz", Sigma=Sigma, M=M, B=B,
         patch_mean=patch_mean, offset=offset, residual_cov=residual_cov)
