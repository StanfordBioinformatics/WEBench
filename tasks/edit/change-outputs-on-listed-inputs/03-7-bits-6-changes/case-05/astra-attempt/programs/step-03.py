# WHY: Apply the stated exact point-edit construction and prepare Boolean-domain inputs; no network is evaluated here.
import itertools
import numpy as np

s = np.asarray(W["edit_inputs"], dtype=np.float64)
t = np.asarray(W["edit_targets"], dtype=np.float64)
with np.load("/work/pass_1.npz") as p:
    original = p["source__outputs"].copy()

assert s.shape == (6, 7) and np.all((s == 0) | (s == 1))
assert np.unique(s, axis=0).shape[0] == 6
assert original.shape == t.shape == (6, 1)

answer = {
    "W1": np.concatenate([W["source_W1"], (2.0*s - 1.0).T], axis=1),
    "b1": np.concatenate([W["source_b1"], 1.0 - s.sum(axis=1)]),
    "Wo": np.concatenate([W["source_Wo"], t - original], axis=0),
    "bo": np.array(W["source_bo"], copy=True),
}
answer = {k: np.asarray(v, dtype=np.float64) for k, v in answer.items()}
assert np.array_equal(answer["W1"][:, :8], W["source_W1"])
assert np.array_equal(answer["b1"][:8], W["source_b1"])
assert np.array_equal(answer["Wo"][:8], W["source_Wo"])
assert np.array_equal(answer["bo"], W["source_bo"])
assert all(np.isfinite(v).all() for v in answer.values())
np.savez("/work/answer.npz", **answer)
print("correction coefficients:", (t - original).ravel().tolist())
print("parameter count:", sum(v.size for v in answer.values()))

domain = np.array(list(itertools.product((0.0, 1.0), repeat=7)), dtype=np.float64)
np.save("/work/verify_domain.npy", domain)
for i in range(16):
    np.save(f"/work/verify_inputs_{i:02d}.npy", domain[8*i:8*(i+1)])
print("Prepared 16 verification batches covering all 128 Boolean inputs.")
