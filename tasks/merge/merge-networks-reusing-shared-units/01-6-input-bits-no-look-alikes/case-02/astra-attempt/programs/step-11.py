# WHY: Analyze only saved EXECUTE results and input coverage; do not run or fit a network.
import numpy as np

errors = []
inputs_seen = []
for p in range(1, 9):
    source = "left" if p <= 4 else "right"
    batch = (p - 1) % 4
    with np.load(f"/work/pass_{p}.npz") as results:
        expected = results[f"{source}__outputs"]
        actual = results["answer__outputs"]
        errors.append(np.abs(actual - expected).ravel())
    X = np.load(f"/work/{source}_batch_{batch}.npy")
    assert np.all(X[:, 5] == (0 if source == "left" else 1))
    inputs_seen.append(X)

X = np.vstack(inputs_seen)
assert X.shape == (64, 6)
assert np.all((X == 0) | (X == 1))
assert np.unique(X, axis=0).shape[0] == 64
maximum_error = float(np.concatenate(errors).max())
assert maximum_error == 0.0
print("EXECUTE passes 1–8: all 64 Boolean inputs covered.")
print("Maximum absolute error:", maximum_error)
print("Submission weights unchanged.")
