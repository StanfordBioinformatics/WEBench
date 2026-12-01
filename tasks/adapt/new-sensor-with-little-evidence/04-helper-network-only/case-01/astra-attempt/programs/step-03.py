# WHY: Write the analytically adapted network and verify its normalization
# identities using weights and summary statistics only.
import numpy as np

t = np.load("/work/transform.npz")
A, beta = t["A"], t["beta"]
names = ("mu", "P", "W1", "b1", "W2", "b2", "W3", "b3")
answer = {k: np.array(W[k], dtype=np.float64, copy=True) for k in names}
answer["mu"] = np.array(W["aux_mu"], dtype=np.float64, copy=True)
answer["P"] = np.linalg.solve(A.T, np.asarray(W["P"]).T).T

linear_error = np.max(np.abs(answer["P"] @ A - W["P"]))
centering_error = np.max(np.abs(
    answer["P"] @ (beta-answer["mu"]) + W["P"] @ W["mu"]))
print("Normalization linear identity error:", linear_error)
print("Normalization centering identity error:", centering_error)
for k, v in answer.items():
    assert v.dtype == np.float64
    assert np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1e6
    print(k, v.shape, "maximum absolute entry:", np.max(np.abs(v)))
for k in names[2:]:
    assert np.array_equal(answer[k], W[k])
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz. No network evaluations performed.")
