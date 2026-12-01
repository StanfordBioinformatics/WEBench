# WHY: Construct pair-union output weights using nonnegative fc1 features, without running or fitting a network.
import numpy as np

pairs = np.array([
    [16,18], [1,5], [14,19], [6,7], [2,3],
    [8,11], [12,13], [0,4], [15,17], [9,10]
], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)

new_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
new_b = np.logaddexp(b[pairs[:,0]], b[pairs[:,1]]) - np.log(2.0)

# Check the weight-level envelope: each merged row dominates both source rows.
slack = new_w[:,None,:] - A[pairs]
assert np.all(slack >= 0)
assert new_w.shape == (10,128) and new_b.shape == (10,)
assert np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_b))
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=np.asarray(new_w, dtype=np.float64),
         new_fc2_b=np.asarray(new_b, dtype=np.float64))

print("Saved /work/answer.npz")
print("Minimum coefficient-envelope slack:", slack.min())
print("Merged row norms:", np.linalg.norm(new_w, axis=1))
print("Merged biases:", new_b)
print("Maximum absolute submitted entry:", max(np.abs(new_w).max(), np.abs(new_b).max()))
