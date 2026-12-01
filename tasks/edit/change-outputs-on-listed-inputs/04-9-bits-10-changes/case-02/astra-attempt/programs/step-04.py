# WHY: Copy source units and append exact point indicators with the prescribed edit offsets.
import numpy as np

s = np.load("/work/supplied.npz")
measured = np.load("/work/pass_1.npz")
x = s["edit_inputs"]
offsets = s["edit_targets"] - measured["source__outputs"]

W1 = np.concatenate((s["source_W1"], (2.0*x - 1.0).T), axis=1)
b1 = np.concatenate((s["source_b1"], 1.0 - np.sum(x, axis=1)))
Wo = np.concatenate((s["source_Wo"], offsets), axis=0)
bo = s["source_bo"].copy()

answer = {"W1": W1, "b1": b1, "Wo": Wo, "bo": bo}
assert all(a.dtype == np.float64 for a in answer.values())
assert np.array_equal(W1[:, :10], s["source_W1"])
assert np.array_equal(b1[:10], s["source_b1"])
assert np.array_equal(Wo[:10], s["source_Wo"])
assert np.array_equal(bo, s["source_bo"])
np.savez("/work/answer.npz", **answer)
print("Appended output coefficients:", offsets.ravel().tolist())
print("Saved shapes:", {k: v.shape for k, v in answer.items()})

# Prepare fixed, unedited Boolean inputs for a separate EXECUTE comparison.
ids = np.array([0, 511, 1, 256, 85, 170, 341, 426])
test = ((ids[:, None] >> np.arange(9)) & 1).astype(np.float64)
assert not np.any(np.all(test[:, None, :] == x[None, :, :], axis=2))
np.save("/work/unedited_tests.npy", test)
