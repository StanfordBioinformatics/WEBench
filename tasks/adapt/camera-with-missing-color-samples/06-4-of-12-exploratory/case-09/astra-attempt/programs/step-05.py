# WHY: Construct a norm-preserving projection of the source's first-layer
# filters onto camera-observable directions, using weight-derived covariance only.
import numpy as np
S = np.load("/work/source_weights.npz")
A = np.load("/work/decoder_analysis.npz")
C, M, D = A["C"], A["M"], A["D"]
w = S["conv1_w"].reshape(96,12)
mu = np.repeat(np.load("/work/estimated_mean.npy"),4)
camera_offset = 2*(M@np.ones(12)-np.ones(4))
camera_mu = M@mu + camera_offset
camera_cov = M@C@M.T

projected = w@D
source_norm2 = np.einsum("oi,ij,oj->o",w,C,w)
projected_norm2 = np.einsum("oi,ij,oj->o",projected,camera_cov,projected)
gain = np.sqrt(source_norm2/projected_norm2)
adapted = gain[:,None]*projected

out = {k: np.array(S[k], dtype=np.float64, copy=True)
       for k in S.files if k != "cam_resp"}
out["conv1_w"] = np.zeros((96,3,2,2),dtype=np.float64)
out["conv1_w"][:,0,:,:] = adapted.reshape(96,2,2)
out["bn1_mean"] = adapted@camera_mu + S["bn1_mean"] - w@mu
np.savez("/work/answer.npz", **out)

new_norm2 = np.einsum("oi,ij,oj->o",adapted,camera_cov,adapted)
print("Relative covariance-norm preservation error:",
      np.max(np.abs(new_norm2/source_norm2-1)))
print("Mean-centering identity error:",
      np.max(np.abs((adapted@camera_mu-out["bn1_mean"]) -
                    (w@mu-S["bn1_mean"]))))
print("Decoder observation-consistency error:",np.max(np.abs(M@D-np.eye(4))))
print("Projection gain range:",gain.min(),gain.max())
print("Maximum adapted conv1 magnitude:",np.max(np.abs(out["conv1_w"])))
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],S[k])])
print("Array count:",len(out))
print("All float64:",all(v.dtype==np.float64 for v in out.values()))
print("All finite and bounded:",
      all(np.isfinite(v).all() and np.max(np.abs(v))<=1e6 for v in out.values()))
print("Nonnegative BN variances:",
      all(np.min(out[f"bn{k}_var"])>=0 for k in range(1,7)))
