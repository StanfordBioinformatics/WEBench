# WHY: Apply the stated exact vertex-local correction using Pass 1 measurements,
# preserving every source unit. No network is evaluated here.
import numpy as np

s = np.load("/work/supplied.npz")
m = np.load("/work/pass_1.npz")
p = s["edit_inputs"]
delta = s["edit_targets"] - m["source__outputs"]
assert delta.shape == (16, 1)

W1 = np.concatenate((s["source_W1"], (2.0*p - 1.0).T), axis=1)
b1 = np.concatenate((s["source_b1"], 1.0 - p.sum(axis=1)))
Wo = np.concatenate((s["source_Wo"], delta), axis=0)
bo = s["source_bo"].copy()

answer = {"W1": W1, "b1": b1, "Wo": Wo, "bo": bo}
expected = {"W1": (11, 28), "b1": (28,), "Wo": (28, 1), "bo": (1,)}
for name, a in answer.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64 and np.isfinite(a).all()

assert np.array_equal(W1[:, :12], s["source_W1"])
assert np.array_equal(b1[:12], s["source_b1"])
assert np.array_equal(Wo[:12], s["source_Wo"])
assert np.array_equal(bo, s["source_bo"])
np.savez("/work/answer.npz", **answer)

# Prepare eight unedited inputs for an EXECUTE sanity check.
pool = np.vstack((np.zeros((1, 11)), np.ones((1, 11)), np.eye(11)))
unedited = [x for x in pool if not np.any(np.all(p == x, axis=1))]
np.save("/work/unedited_checks.npy", np.asarray(unedited[:8], dtype=np.float64))
print("Correction weights:", delta.ravel().tolist())
print("Saved /work/answer.npz; source blocks are unchanged.")
