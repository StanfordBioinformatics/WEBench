# WHY: Write the analytically derived sensor decoder into preprocessing, preserving every trained classifier layer.
import numpy as np
s = np.load("/work/source.npz")
c = np.load("/work/calibration.npz")
answer = {k: np.array(s[k], dtype=np.float64, copy=True) for k in s.files}
answer["mu"] = np.array(c["newmean"], dtype=np.float64)
answer["P"] = np.asarray(s["P"] @ c["K"], dtype=np.float64)
shapes = {
    "mu": (12,), "P": (12,12), "W1": (32,12), "b1": (32,),
    "W2": (64,32), "b2": (64,), "W3": (8,64), "b3": (8,)
}
assert set(answer) == set(shapes)
for k, shape in shapes.items():
    assert answer[k].shape == shape
    assert answer[k].dtype == np.float64
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k])) <= 1e6
np.savez("/work/answer.npz", **answer)
# Verify a matrix-moment identity, without evaluating any network on an input.
Q = s["P"] @ c["errorcov"] @ s["P"].T
recovered_cov = answer["P"] @ c["newcov"] @ answer["P"].T
print("Moment identity residual:", np.linalg.norm(recovered_cov-(np.eye(12)-Q)))
print("Maximum submitted magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("Unchanged trained layers:",
      all(np.array_equal(answer[k],s[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("Saved /work/answer.npz; no network evaluations performed.")
