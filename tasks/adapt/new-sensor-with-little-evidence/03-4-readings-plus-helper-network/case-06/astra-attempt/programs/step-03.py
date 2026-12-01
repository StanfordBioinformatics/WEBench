# WHY: Analytically undo the estimated affine sensor transformation in the
# preprocessing weights, preserving all trained classifier layers.
import numpy as np

fit = np.load("/work/sensor_estimate.npz")
A, beta = fit["A"], fit["beta"]
names = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.linalg.solve(A.T, np.asarray(W["P"]).T).T

expected = {
    "mu": (12,), "P": (12,12), "W1": (32,12), "b1": (32,),
    "W2": (64,32), "b2": (64,), "W3": (8,64), "b3": (8,)
}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.isfinite(answer[name]).all()
    assert np.max(np.abs(answer[name])) <= 1e6

# These are algebraic checks on weights and means, not network executions.
print("inverse-transform matrix residual:",
      np.max(np.abs(answer["P"] @ A - np.asarray(W["P"]))))
print("mean-transform residual:",
      np.max(np.abs(answer["mu"] - A @ np.asarray(W["mu"]) - beta)))
print("classifier layers unchanged:",
      all(np.array_equal(answer[k], W[k]) for k in names[2:]))
print("largest submitted magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
