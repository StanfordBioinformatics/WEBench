# WHY: Compose the estimated inverse sensor transform into preprocessing and
# verify the affine matrix identities without evaluating any network inputs.
import numpy as np

est = np.load("/work/estimated_transform.npz")
A, Ai, beta = est["A"], est["Ainv"], est["beta"]
names = ["mu", "P", "W1", "b1", "W2", "b2", "W3", "b3"]
answer = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.asarray(W["P"]) @ Ai

assert all(v.dtype == np.float64 and np.all(np.isfinite(v))
           and np.max(np.abs(v)) <= 1e6 for v in answer.values())
for name in ["W1", "b1", "W2", "b2", "W3", "b3"]:
    assert np.array_equal(answer[name], W[name])

print("Preprocessing matrix identity error:",
      np.max(np.abs(answer["P"] @ A - W["P"])))
print("Centering identity error:",
      np.max(np.abs(answer["mu"] - (A @ W["mu"] + beta))))
print("Largest submitted entry magnitude:",
      max(np.max(np.abs(v)) for v in answer.values()))
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
