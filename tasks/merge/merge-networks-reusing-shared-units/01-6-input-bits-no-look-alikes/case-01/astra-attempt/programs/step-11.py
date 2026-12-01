# WHY: Summarize saved EXECUTE results and verify coverage; no network evaluation or fitting.
import numpy as np

errors = []
batches = []
for p in range(1, 9):
    source = "left" if p <= 4 else "right"
    batch = (p - 1) % 4
    with np.load(f"/work/pass_{p}.npz") as result:
        errors.append(np.abs(result[f"{source}__outputs"] - result["answer__outputs"]))
    batches.append(np.load(f"/work/verify_{source}_{batch}.npy"))

X = np.concatenate(batches)
assert X.shape == (64, 6)
assert np.unique(X, axis=0).shape[0] == 64
assert np.all((X == 0) | (X == 1))
max_error = float(np.max(np.concatenate(errors)))
assert max_error == 0.0
print("Distinct Boolean inputs verified:", len(X))
print("Maximum absolute error:", max_error)
