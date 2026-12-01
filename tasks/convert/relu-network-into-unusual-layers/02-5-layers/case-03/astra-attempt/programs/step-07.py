# WHY: Compare saved EXECUTE outputs for the already-constructed candidate;
# this performs no network evaluation or fitting.
import numpy as np
absolute, normalized = [], []
for i in [1, 2, 3]:
    p = np.load(f"/work/pass_{i}.npz")
    source = p["source__outputs"]
    target = p["answer__outputs"]
    err = np.abs(target - source)
    rel = err / np.maximum(1., np.abs(source))
    absolute.append(float(err.max()))
    normalized.append(float(rel.max()))
    print(f"Pass {i}: max absolute error={err.max():.6g}, "
          f"max tolerance-normalized error={rel.max():.6g}")
print("Overall maximum absolute error:", max(absolute))
print("Overall maximum normalized error:", max(normalized))
assert max(normalized) < 1e-5
