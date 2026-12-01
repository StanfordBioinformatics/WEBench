# WHY: Compose the inverse estimated sensor map into the source preprocessing,
# and verify the transformation algebraically without evaluating a network.
import numpy as np

src = np.load("/work/source_arrays.npz")
fit = np.load("/work/alignment.npz")
A, beta = fit["A"], fit["beta"]
P_new = np.linalg.solve(A.T, src["P"].T).T
mu_new = src["aux_mu"].copy()

names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]
answer = {k: np.array(src[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(mu_new, dtype=np.float64)
answer["P"] = np.array(P_new, dtype=np.float64)
for k, v in answer.items():
    assert np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
np.savez("/work/answer.npz", **answer)

print("Composition matrix residual:", np.linalg.norm(P_new@A-src["P"]))
print("Centering identity residual:",
      np.linalg.norm(mu_new-(A@src["mu"]+beta)))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k], src[k]) for k in names[2:]))
print("Maximum submitted magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
print("Saved /work/answer.npz")
