# WHY: Construct the analytic, weights-only camera adaptation and verify its
# affine coefficient identities. No images or network outputs are evaluated.
import numpy as np
from scipy.linalg import cho_factor, cho_solve

mom = np.load("/work/weight_moments.npz")
ref = np.load("/work/covariance_reference.npz")
H = mom["H"]
modes = ref["sep_modes"]
M = ref["M"]
active = ref["active"]
mu = np.repeat(mom["mu"], 4)

S = np.einsum("mcd,ms,mt->csdt", modes, H, H).reshape(12,12)
S = (S + S.T)/2
Q = M @ S @ M.T
Q = (Q + Q.T)/2
L = cho_solve(cho_factor(Q, lower=True), M @ S).T

# Standardized camera values obey u = M x + d.
d = 2*(M @ np.ones(12) - np.ones(len(active)))
# Reconstructed standardized RGB: L u + c.
c = mu - L @ (d + M @ mu)

K = np.asarray(W["conv1_w"]).reshape(96,12)
K_active = K @ L
K_new = np.zeros((96,12), dtype=np.float64)
K_new[:,active] = K_active
bias = K @ c

names = [f"{kind}{n}_{suffix}"
         for n in range(1,7)
         for kind,suffix in [("conv","w"),("bn","g"),("bn","b"),
                             ("bn","mean"),("bn","var")]]
names += ["attn_q", "fc1_w", "fc1_b", "fc2_w", "fc2_b"]
answer = {name: np.array(W[name], dtype=np.float64, copy=True)
          for name in names}
answer["conv1_w"] = K_new.reshape(96,3,2,2)
answer["bn1_mean"] = answer["bn1_mean"] - bias

assert len(answer) == 35
for name, arr in answer.items():
    assert arr.shape == W[name].shape
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
    assert np.abs(arr).max() <= 1e6
    if name.endswith("_var"):
        assert (arr >= 0).all()
np.savez("/work/answer.npz", **answer)

print("Saved /work/answer.npz")
print("Changed tensors:",
      [n for n in names if not np.array_equal(answer[n], W[n])])
print("Positive covariance minimum eigenvalue:", np.linalg.eigvalsh(S).min())
print("Measurement linear-identity residual:",
      np.max(np.abs(M @ L - np.eye(len(active)))))
print("Measurement affine-identity residual:", np.max(np.abs(M @ c + d)))
print("BN offset-identity residual:",
      np.max(np.abs(-answer["bn1_mean"] - (bias - W["bn1_mean"]))))

E = S - L @ M @ S
E = (E + E.T)/2
ratios = np.einsum("oi,ij,oj->o",K,E,K)/np.asarray(W["bn1_var"])
print("Prior-predicted relative first-layer error variance:",
      "median", np.median(ratios), "mean", np.mean(ratios))
print("Largest adapted conv1 coefficient:", np.abs(K_new).max())
print("Largest adapted BN1 mean:", np.abs(answer["bn1_mean"]).max())
np.savez("/work/adaptation_design.npz",
         covariance=S, camera=M, reconstruction=L,
         reconstruction_offset=c, standardized_camera_offset=d,
         active=active, mean=mu)
