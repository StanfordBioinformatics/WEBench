# WHY: Write the analytically derived affine sensor correction into the preprocessing tensors.
# The correction minimizes expected reconstruction MSE under the stated moment model.
import numpy as np
S = np.load("/work/source.npz")
M = np.load("/work/calibration_moments.npz")
answer = {k: np.array(S[k],dtype=np.float64,copy=True) for k in S.files}
answer["mu"] = np.array(M["mprime"],dtype=np.float64)
answer["P"] = np.array(S["P"] @ M["L"],dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("Normal-equation residual:",
      np.max(np.abs(M["L"] @ M["Vprime"] - np.load("/work/evidence.npz")["C"] @ M["EA"].T)))
print("Smallest reconstruction covariance eigenvalue:",
      np.linalg.eigvalsh(M["residual"]).min())
for k,a in answer.items():
    assert a.dtype == np.float64 and np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6
    print(k,a.shape,"max magnitude",np.max(np.abs(a)))
print("Learned layers unchanged:",
      all(np.array_equal(answer[k],S[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
