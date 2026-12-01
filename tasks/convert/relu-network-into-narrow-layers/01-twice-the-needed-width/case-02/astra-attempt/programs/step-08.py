# WHY: Measure validation errors from saved EXECUTE outputs only; no network runs.
import numpy as np

max_abs = 0.0
max_norm = 0.0
count = 0
for p in range(1,5):
    R = np.load(f"/work/pass_{p}.npz")
    source, target = R["source__outputs"], R["answer__outputs"]
    err = np.abs(source-target)
    normalized = err/np.maximum(1.0, np.abs(source))
    max_abs = max(max_abs, float(err.max()))
    max_norm = max(max_norm, float(normalized.max()))
    count += len(source)
    assert np.all(normalized <= 1e-5)
print("EXECUTE passes 1-4:")
print("Input evaluations per network:", count)
print("Maximum absolute error:", max_abs)
print("Maximum normalized error:", max_norm)
