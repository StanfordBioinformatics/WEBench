# WHY: Compare saved EXECUTE outputs and confirm exhaustive input coverage; do not evaluate networks or fit weights.
import numpy as np

max_error = 0.0
count = 0
batches = []
for p in range(1, 9):
    c = (p - 1) // 2
    part = (p - 1) % 2
    with np.load(f"/work/pass_{p}.npz") as results:
        source = results[f"net{c}__outputs"]
        merged = results["answer__outputs"]
        assert source.shape == merged.shape == (8, 1)
        max_error = max(max_error, float(np.max(np.abs(source - merged))))
        count += source.shape[0]
    batches.append(np.load(f"/work/code{c}_part{part}.npy"))

inputs = np.concatenate(batches, axis=0)
assert inputs.shape == (64, 6)
assert np.all((inputs == 0.0) | (inputs == 1.0))
assert np.unique(inputs, axis=0).shape[0] == 64
assert max_error == 0.0
print(f"Verified {count} distinct Boolean inputs; maximum absolute error: {max_error}")
