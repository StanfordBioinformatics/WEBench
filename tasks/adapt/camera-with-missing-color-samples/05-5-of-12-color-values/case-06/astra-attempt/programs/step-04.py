# WHY: Build the variance-preserving, covariance-metric projection of the source
# conv1 filters onto camera-observable directions. Only supplied weights and
# their algebraically recovered moments are used.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/reconstruction.npz")
A = D["conv1_w"].reshape(96,12)
C, M, L, d, mu = (T[k] for k in ["C","M","L","d","mu"])
vfull, vrec = T["vfull"], T["vrec"]
scale = np.sqrt(vfull/vrec)
Anew = scale[:,None]*(A@L)
camera_mean = M@mu+d
new_bn_mean = Anew@camera_mean + D["bn1_mean"] - A@mu

answer = {k: np.array(D[k],dtype=np.float64,copy=True)
          for k in D.files if k != "cam_resp"}
answer["conv1_w"] = Anew.reshape(96,3,2,2)
answer["bn1_mean"] = new_bn_mean
np.savez("/work/answer.npz", **answer)

# Algebraic checks of effective filters and mean/variance preservation.
effective = Anew@M
new_variance = np.einsum("oi,ij,oj->o",effective,C,effective)
mean_error = ((Anew@camera_mean-new_bn_mean)
              -(A@mu-D["bn1_mean"]))
corr = np.einsum("oi,ij,oj->o",effective,C,A)/vfull
print("Submitted array count:",len(answer))
print("Filter scale range:",scale.min(),scale.max())
print("Maximum centered-mean discrepancy:",np.max(np.abs(mean_error)))
print("Maximum relative covariance-norm discrepancy:",
      np.max(np.abs(new_variance/vfull-1)))
print("Weight-metric filter correlation quantiles:",
      np.quantile(corr,[0,.25,.5,.75,1]))
print("Largest absolute submitted entry:",
      max(np.max(np.abs(v)) for v in answer.values()))
print("Only changed arrays:",
      [k for k in answer if not np.array_equal(answer[k],D[k])])
for k,v in answer.items():
    assert v.dtype == np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v)) <= 1e6
    if k.endswith("_var"):
        assert np.all(v>=0)
