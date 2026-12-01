# WHY: Verify the diagnostic EXECUTE outputs against the already-created reference arrays.
import numpy as np

with np.load("/work/pass_2.npz") as result:
    observed = result["answer__outputs"]
expected = np.load("/work/diagnostic_expected.npy")
assert observed.shape == expected.shape
errors = np.abs(observed - expected)
print("Pass 2 maximum absolute error:", errors.max())
print("Per-case, per-output maximum errors:")
print(errors.max(axis=1))
print("Non-baseline output counts in each diagnostic:")
print(np.count_nonzero(observed != np.array([1, 0, 2, 2]), axis=1))
assert np.array_equal(observed, expected)

with np.load("/work/answer.npz") as candidate:
    assert all(np.array_equal(candidate[k], np.rint(candidate[k]))
               for k in candidate.files)
print("All tensor entries are integers; bounded integer states avoid rounding accumulation.")
