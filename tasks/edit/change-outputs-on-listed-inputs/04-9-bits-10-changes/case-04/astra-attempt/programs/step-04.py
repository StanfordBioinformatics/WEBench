# WHY: Apply the stated algebraic overwrite construction using Pass 1 measurements, without fitting or evaluating any network.
import numpy as np

data = np.load("/work/task_arrays.npz")
measured = np.load("/work/pass_1.npz")["source__outputs"]
edits = data["edit_inputs"]
corrections = data["edit_targets"] - measured
assert corrections.shape == (10, 1)

W1 = np.concatenate([data["source_W1"], (2.0 * edits - 1.0).T], axis=1)
b1 = np.concatenate([data["source_b1"], 1.0 - edits.sum(axis=1)])
Wo = np.concatenate([data["source_Wo"], corrections], axis=0)
bo = data["source_bo"].copy()

assert np.array_equal(W1[:, :10], data["source_W1"])
assert np.array_equal(b1[:10], data["source_b1"])
assert np.array_equal(Wo[:10], data["source_Wo"])
assert np.array_equal(bo, data["source_bo"])

arrays = {"W1": W1, "b1": b1, "Wo": Wo, "bo": bo}
for name, array in arrays.items():
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    powers = [p for p in range(21)
              if np.array_equal(np.ldexp(array, p), np.rint(np.ldexp(array, p)))]
    print(name, array.shape, "dyadic denominator exponent:",
          min(powers) if powers else "greater than 20")

np.savez("/work/answer.npz", **arrays)
print("Correction coefficients:", corrections.ravel().tolist())

# Prepare a deterministic, non-edited verification set using input data only.
domain = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(np.float64)
nonedited = domain[~np.any(np.all(domain[:, None, :] == edits[None, :, :], axis=2), axis=1)]
indices = np.linspace(0, len(nonedited) - 1, 8, dtype=int)
np.save("/work/unchanged_checks.npy", nonedited[indices])
print("Saved /work/answer.npz and eight non-edited verification inputs.")
