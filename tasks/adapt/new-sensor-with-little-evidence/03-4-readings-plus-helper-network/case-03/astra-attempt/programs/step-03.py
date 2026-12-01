# WHY: Fold the estimated inverse sensor transform into preprocessing,
# preserving every classifier layer. Verify the algebra using weights only.
import numpy as np

t = np.load("/work/transform.npz")
A, B, beta = t["A"], t["B"], t["beta"]
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]
answer = {k: np.array(W[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(W["P"]) @ B

expected_shapes = {
    "mu": (12,), "P": (12,12), "W1": (32,12), "b1": (32,),
    "W2": (64,32), "b2": (64,), "W3": (8,64), "b3": (8,)
}
for k, v in answer.items():
    assert v.shape == expected_shapes[k]
    assert v.dtype == np.float64
    assert np.all(np.isfinite(v))
    assert np.max(np.abs(v)) <= 1e6
for k in ["W1", "b1", "W2", "b2", "W3", "b3"]:
    assert np.array_equal(answer[k], W[k])

print("Linear transport identity error:",
      np.max(np.abs(answer["P"] @ A - W["P"])))
print("Center transport identity error:",
      np.max(np.abs(answer["mu"] - (A @ W["mu"] + beta))))
print("Largest submitted magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
