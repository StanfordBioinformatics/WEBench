# WHY: Construct an analytic, covariance-weighted camera inverse using only
# supplied weights, then fold its linear map and offset into conv1 and bn1.
import numpy as np
Z = np.load("/work/source_weights.npz")
E = np.load("/work/covariance_equations.npz")
A, basis, H, mu = E["A"], E["basis"], E["H"], E["mu"]
v = Z["bn1_var"]
theta = np.linalg.lstsq(A / v[:,None], np.ones_like(v), rcond=None)[0]
S = np.einsum("p,pmcd->mcd", theta, basis)
Sigma = np.einsum("ms,mcd,mt->csdt", H, S, H).reshape(12,12)
assert np.linalg.eigvalsh(Sigma).min() > 0

# C,H,W ordering within one 2x2 cell.
M = np.zeros((12,12), dtype=np.float64)
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s] = Z["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.any(M != 0, axis=1))
T = M[active]
measurement_cov = T @ Sigma @ T.T
B = np.zeros((12,12), dtype=np.float64)
B[:,active] = np.linalg.solve(measurement_cov, T @ Sigma).T

patch_mean = np.repeat(mu,4)
camera_offset = 2*(M @ np.ones(12)-np.ones(12))
camera_mean = M @ patch_mean + camera_offset
K = Z["conv1_w"].reshape(96,12)
Knew = K @ B
offset = K @ patch_mean - Knew @ camera_mean

out = {k: np.array(Z[k], dtype=np.float64)
       for k in Z.files if k != "cam_resp"}
out["conv1_w"] = Knew.reshape(96,3,2,2)
out["bn1_mean"] = Z["bn1_mean"] - offset
np.savez("/work/answer.npz", **out)

# Operator/covariance diagnostics, not image or activation evaluations.
R = np.eye(12) - B @ M
residual_cov = R @ Sigma @ R.T
lost = np.einsum("oc,cd,od->o", K, residual_cov, K)
total = np.einsum("oc,cd,od->o", K, Sigma, K)
print("Camera rank:", np.linalg.matrix_rank(T))
print("Measurement consistency ||T B T - T||:", np.linalg.norm(T @ B @ T - T))
print("Covariance eigenvalues:", np.linalg.eigvalsh(Sigma))
print("Unrecoverable conv1 variance fraction, percentiles [0,25,50,75,90,100]:")
print(np.percentile(lost/total, [0,25,50,75,90,100]))
print("Variance-weighted lost fraction:", lost.sum()/total.sum())
print("Largest adapted weight magnitude:", max(np.max(np.abs(x)) for x in out.values()))
print("Saved arrays:", len(out))
np.savez("/work/inverse_design.npz", Sigma=Sigma, M=M, B=B,
         patch_mean=patch_mean, offset=offset, residual_cov=residual_cov)
