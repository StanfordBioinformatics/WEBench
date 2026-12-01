# WHY: Measure discrepancies only from saved EXECUTE results; no network is run
# and no weights are selected or changed.
import numpy as np
max_abs = 0.0
max_scaled = 0.0
count = 0
for k in range(1, 5):
    D = np.load(f"/work/pass_{k}.npz")
    source = D["source__outputs"]
    target = D["answer__outputs"]
    error = np.abs(target-source)
    scaled = error/np.maximum(1.0, np.abs(source))
    count += source.shape[0]
    max_abs = max(max_abs, float(error.max()))
    max_scaled = max(max_scaled, float(scaled.max()))
    print(f"Pass {k}: n={source.shape[0]}, "
          f"max_abs={error.max():.17g}, max_scaled={scaled.max():.17g}")
print("Total evaluated inputs:", count)
print("Overall maximum absolute error:", max_abs)
print("Overall maximum error / max(1, abs(source)):", max_scaled)
print("Required scaled error limit:", 1e-5)
assert max_scaled <= 1e-5
