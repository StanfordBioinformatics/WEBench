# WHY: Transport the source preprocessing through the estimated sensor transform without evaluating a network.
import numpy as np

w = np.load("/work/supplied.npz")
fit = np.load("/work/alignment.npz")
A = fit["A"]
Ainv = np.linalg.inv(A)
keys = ["mu","P","W1","b1","W2","b2","W3","b3"]
answer = {k: np.array(w[k], dtype=np.float64, copy=True) for k in keys}
answer["mu"] = np.array(w["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(w["P"] @ Ainv, dtype=np.float64)
for k, v in answer.items():
    assert np.all(np.isfinite(v)), k
    assert np.max(np.abs(v)) <= 1e6, k
np.savez("/work/answer.npz", **answer)

# These are algebraic checks of the affine preprocessing, not network runs.
linear_error = np.linalg.norm(answer["P"] @ A - w["P"])
center_error = np.linalg.norm(A @ w["mu"] + fit["beta"] - answer["mu"])
print("Saved /work/answer.npz")
print("Affine linear-composition error:", linear_error)
print("Affine centering error:", center_error)
print("Maximum absolute submitted entry:", max(np.max(np.abs(v)) for v in answer.values()))
print("Classifier tensors unchanged:",
      all(np.array_equal(answer[k], w[k]) for k in keys if k not in ("mu","P")))
