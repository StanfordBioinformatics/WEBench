# WHY: Construct the adapted network analytically and verify the weight-level inverse-transform identity.
import numpy as np

fit = np.load("/work/alignment.npz")
A = fit["A"]
names = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.linalg.solve(A.T, np.asarray(W["P"]).T).T.copy()

expected_shapes = {
    "mu": (12,), "P": (12,12), "W1": (32,12), "b1": (32,),
    "W2": (64,32), "b2": (64,), "W3": (8,64), "b3": (8,)
}
for name, value in answer.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6
for name in names[2:]:
    assert np.array_equal(answer[name], W[name])

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print("Normalizer composition maximum error:",
      np.max(np.abs(answer["P"] @ A - W["P"])))
print("Centering identity maximum error:",
      np.max(np.abs(answer["mu"] - A @ W["mu"] - fit["beta"])))
print("Maximum submitted entry magnitude:",
      max(np.max(np.abs(value)) for value in answer.values()))
print("All six classifier-layer tensors unchanged.")
