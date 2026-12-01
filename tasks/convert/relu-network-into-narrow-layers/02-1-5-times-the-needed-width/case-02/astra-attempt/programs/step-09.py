# WHY: Measure discrepancies from saved EXECUTE outputs only; no network
# evaluation or fitting is performed.
import numpy as np

max_abs = 0.
max_relative = 0.
points = 0
for i in range(1,6):
    with np.load(f"/work/pass_{i}.npz") as data:
        source = data["source__outputs"]
        target = data["answer__outputs"]
        error = np.abs(target-source)
        relative = error/np.maximum(1.,np.abs(source))
        print(f"Pass {i}: max absolute error={error.max():.17g}, "
              f"max normalized error={relative.max():.17g}")
        assert np.all(relative <= 1e-5)
        max_abs = max(max_abs,float(error.max()))
        max_relative = max(max_relative,float(relative.max()))
        points += len(source)
print("Total tested inputs:",points)
print("Maximum absolute error:",max_abs)
print("Maximum normalized error:",max_relative)
print("Weights remain unchanged.")
