# WHY: Measure errors using saved EXECUTE results, without running any network.
import numpy as np
max_abs = 0.0
max_scaled = 0.0
count = 0
for i in range(1, 7):
    data = np.load(f"/work/pass_{i}.npz")
    source = data["source__outputs"]
    target = data["answer__outputs"]
    error = np.abs(target - source)
    scaled = error / np.maximum(1.0, np.abs(source))
    max_abs = max(max_abs, float(error.max()))
    max_scaled = max(max_scaled, float(scaled.max()))
    count += len(source)
    print(f"Pass {i}: max absolute error={error.max():.17g}, "
          f"max normalized error={scaled.max():.17g}")
print("Total tested inputs:", count)
print("Overall maximum absolute error:", max_abs)
print("Overall maximum normalized error:", max_scaled)
print("Largest fraction of permitted error:", max_scaled / 1e-5)
assert max_scaled < 1e-5
