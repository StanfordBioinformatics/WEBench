# WHY: Compare only saved EXECUTE outputs to summarize verification of the fixed candidate.
import numpy as np

count = 0
max_error = 0.0
for p in range(1, 9):
    source = "left" if p <= 4 else "right"
    with np.load(f"/work/pass_{p}.npz") as results:
        reference = results[f"{source}__outputs"]
        candidate = results["answer__outputs"]
        assert reference.shape == candidate.shape
        count += reference.shape[0]
        max_error = max(max_error, float(np.max(np.abs(reference - candidate))))

assert count == 64
assert max_error <= 1e-7
print("Verified inputs:", count)
print("Maximum absolute error:", max_error)
