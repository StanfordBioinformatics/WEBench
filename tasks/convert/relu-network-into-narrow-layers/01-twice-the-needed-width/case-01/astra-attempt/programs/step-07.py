# WHY: Measure discrepancies in saved EXECUTE results only; no network is run or fitted.
import numpy as np
max_abs = 0.0
max_relative = 0.0
for p in (1, 2, 3):
    data = np.load(f"/work/pass_{p}.npz")
    source = data["source__outputs"]
    target = data["answer__outputs"]
    error = np.abs(target-source)
    scaled = error / np.maximum(1.0, np.abs(source))
    max_abs = max(max_abs, float(np.max(error)))
    max_relative = max(max_relative, float(np.max(scaled)))
    print(f"Pass {p}: maximum absolute error={np.max(error):.17g}, "
          f"maximum tolerance-normalized error={np.max(scaled):.17g}")
print("Across 24 tested inputs:")
print("Maximum absolute error:", max_abs)
print("Maximum error / max(1, |source|):", max_relative)
print("Required bound on the latter: 1e-5")
